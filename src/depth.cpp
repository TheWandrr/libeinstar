#include "einstar/depth.hpp"

#include "sgbm.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "match_tiled.hpp"
#include "lone_spots.hpp"
#include "opening.hpp"
#include "refine.hpp"

namespace einstar {

cv::Mat camera_matrix(const CameraIntrinsics& in) {
  return cv::Mat(cv::Matx33d(in.fx, 0, in.cx, 0, in.fy, in.cy, 0, 0, 1));
}

cv::Mat distortion_coeffs(const CameraIntrinsics& in) {
  return cv::Mat(cv::Matx<double, 1, 5>(in.distortion[0], in.distortion[1], in.distortion[2],
                                        in.distortion[3], in.distortion[4]));
}

cv::Mat to_calibration_orientation(const cv::Mat& image, unsigned stream_camera) {
  if (stream_orientation(stream_camera) == StreamOrientation::AsCalibrated) return image;
  cv::Mat out;
  cv::rotate(image, out, cv::ROTATE_180);
  return out;
}

bool backend_available(MatchBackend backend) {
  switch (backend) {
    case MatchBackend::Metal: return detail::sgbm_metal_available();
    case MatchBackend::Cuda: return detail::cuda_matching_available();
    case MatchBackend::CudaSgbm: return detail::sgbm_cuda_available();
    default: return true;
  }
}

std::vector<MatchBackend> available_backends() {
  std::vector<MatchBackend> out;
  for (MatchBackend b : {MatchBackend::Cpu, MatchBackend::Metal, MatchBackend::Cuda, MatchBackend::CudaSgbm})
    if (backend_available(b)) out.push_back(b);
  return out;
}

const char* to_string(MatchBackend backend) {
  switch (backend) {
    case MatchBackend::Auto: return "auto";
    case MatchBackend::Cpu: return "cpu";
    case MatchBackend::Metal: return "metal";
    case MatchBackend::Cuda: return "cuda";
    case MatchBackend::CudaSgbm: return "cuda-sgbm";
  }
  return "?";
}

std::optional<MatchBackend> parse_match_backend(std::string_view name) {
  for (MatchBackend b : {MatchBackend::Auto, MatchBackend::Cpu, MatchBackend::Metal, MatchBackend::Cuda,
                         MatchBackend::CudaSgbm})
    if (name == to_string(b)) return b;
  return std::nullopt;
}

cv::Mat color_in_calibration_orientation(const cv::Mat& raw_bayer) {
  cv::Mat bgr;
  cv::cvtColor(raw_bayer, bgr, cv::COLOR_BayerRG2BGR);
  return to_calibration_orientation(bgr, 2);
}

namespace {

cv::Mat R_of(const Pose& p) { return cv::Mat(3, 3, CV_64F, const_cast<double*>(p.R.data())).clone(); }
cv::Mat T_of(const Pose& p) { return cv::Mat(3, 1, CV_64F, const_cast<double*>(p.T.data())).clone(); }

int floor16(double v) { return static_cast<int>(std::floor(v / 16.0)) * 16; }
int ceil16(double v) { return static_cast<int>(std::ceil(v / 16.0)) * 16; }

// Bounds of a camera's image border after rectification by R with focal
// length f and principal point (0, 0).
cv::Rect2d rectified_bounds(const CameraIntrinsics& in, const cv::Mat& R, double f, cv::Size size) {
  std::vector<cv::Point2f> border, rect;
  const int n = 32;
  for (int i = 0; i <= n; ++i) {
    const float x = static_cast<float>(i) * (size.width - 1) / n, y = static_cast<float>(i) * (size.height - 1) / n;
    border.insert(border.end(), {{x, 0.f}, {x, size.height - 1.f}, {0.f, y}, {size.width - 1.f, y}});
  }
  const cv::Matx33d P(f, 0, 0, 0, f, 0, 0, 0, 1);
  cv::undistortPoints(border, rect, camera_matrix(in), distortion_coeffs(in), R, P);
  return cv::boundingRect(rect);
}

detail::SgbmConfig sgbm_config(const DepthParams& p, int num_disp) {
  const int b = p.block_size;
  detail::SgbmConfig c;
  c.num_disparities = num_disp;
  c.block_size = b;
  c.p1 = p.p1_factor * b * b;
  c.p2 = p.p2_factor * b * b;
  c.uniqueness_ratio = p.uniqueness_ratio;
  c.speckle_window = p.speckle_window;
  c.speckle_range = p.speckle_range;
  return c;
}

// {start, size} of the disparity window searched against the right image
// stretched by k, for left columns up to last_u. Column u matching right
// column ur sits at k*ur in the stretched image, so the search runs over
// u - k*ur = (1 - k)*u + k*d for d in [min_disp, min_disp + num_disp).
std::pair<int, int> stretch_window(double k, double last_u, int min_disp, int num_disp) {
  const int min_k = floor16(std::min(0.0, (1 - k) * last_u) + k * min_disp);
  const int max_k = static_cast<int>(std::ceil(std::max(0.0, (1 - k) * last_u) + k * (min_disp + num_disp)));
  return {min_k, std::max(16, ceil16(max_k - min_k))};
}

// SGBM disparity u - ur for column u of `l` matching column ur of `r`,
// searched in [min_disp, min_disp + num_disp); unmatched pixels are -inf.
// SGBM searches [minDisparity, minDisparity + numDisparities) and leaves
// that many leftmost columns invalid. The window here starts far from zero
// (possibly below it), so pad the images instead: `l` by num_disp + pad_l
// and `r` by num_disp + pad_r columns on the left, with pad_l - pad_r =
// -min_disp, and search [0, num_disp). The SGBM border then falls in the
// padding.
cv::Mat match(const cv::Mat& l, const cv::Mat& r, int min_disp, int num_disp, const DepthParams& p) {
  const int pad_l = std::max(0, -min_disp), pad_r = std::max(0, min_disp);
  const int width = std::max(l.cols, r.cols) + num_disp + std::max(pad_l, pad_r);
  cv::Mat lpad, rpad;
  cv::copyMakeBorder(l, lpad, 0, 0, num_disp + pad_l, width - l.cols - num_disp - pad_l, cv::BORDER_CONSTANT,
                     cv::Scalar(0));
  cv::copyMakeBorder(r, rpad, 0, 0, num_disp + pad_r, width - r.cols - num_disp - pad_r, cv::BORDER_CONSTANT,
                     cv::Scalar(0));
  const detail::SgbmConfig c = sgbm_config(p, num_disp);
  cv::Mat d16, d;
  // Auto matches on the CPU where the GPU does not support the
  // configuration, and for good after a GPU failure (StereoDepth rejects
  // unsupported configurations for an explicit GPU backend).
  static std::atomic<bool> gpu_failed{false};
  const bool any = p.backend == MatchBackend::Auto;
  const auto use = [&](MatchBackend b, bool supported) {
    return p.backend == b || (any && !gpu_failed && supported && backend_available(b));
  };
  const auto gpu = use(MatchBackend::Metal, detail::sgbm_metal_supports(c))      ? detail::sgbm_metal
                   : use(MatchBackend::CudaSgbm, detail::sgbm_cuda_supports(c)) ? detail::sgbm_cuda
                                                                                : nullptr;
  if (gpu && any) {
    try {
      d16 = gpu(lpad, rpad, c);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "einstar: GPU matching failed, using the CPU: %s\n", e.what());
      gpu_failed = true;
    }
  } else if (gpu) {
    d16 = gpu(lpad, rpad, c);
  }
  if (d16.empty()) d16 = detail::sgbm_cpu(lpad, rpad, c);
  d16.colRange(num_disp + pad_l, num_disp + pad_l + l.cols).convertTo(d, CV_32F, 1.0 / 16.0);
  d.setTo(-std::numeric_limits<float>::infinity(), d < 0);
  d += min_disp;
  return d;
}

}  // namespace

StereoDepth::StereoDepth(const CameraModel& model, cv::Size size, DepthParams params)
    : size_(size), params_(params) {
  if (!backend_available(params.backend))
    throw std::invalid_argument(std::string("stereo matching backend not available: ") + to_string(params.backend));
  if (params.backend == MatchBackend::Cuda) tiled_ = detail::make_cuda_matcher();
  // Pick the geometric left IR camera: OpenCV's horizontal rectification
  // expects the second camera at negative x in the first camera's frame.
  const bool swap = model.relative(kIrLeftCamera, kIrRightCamera).T[0] > 0;
  left_ = swap ? kIrRightCamera : kIrLeftCamera;
  right_ = swap ? kIrLeftCamera : kIrRightCamera;
  const auto& l = model.cameras[left_].intrinsics;
  const auto& r = model.cameras[right_].intrinsics;
  const auto& c = model.cameras[kColorCamera].intrinsics;
  const Pose lr = model.relative(left_, right_);
  const Pose lc = model.relative(left_, kColorCamera);

  cv::Mat R1, R2, P1, P2, Q;
  // OpenCV's default scaling keeps roughly the native focal length (~1161 px
  // on hardware, the value EXStar's own rectification uses); alpha=1 would
  // shrink it to ~640 px to fit the verged pair's whole overlap in one shared
  // frame, halving the speckle resolution stereo matching sees.
  cv::stereoRectify(camera_matrix(l), distortion_coeffs(l), camera_matrix(r), distortion_coeffs(r), size_, R_of(lr), T_of(lr), R1, R2, P1, P2, Q,
                    cv::CALIB_ZERO_DISPARITY, -1);
  baseline_mm_ = -P2.at<double>(0, 3) / P2.at<double>(0, 0);
  // The verged views then look in different directions, so give each camera
  // its own principal point (as EXStar does) and size the rectified images to
  // hold each camera's whole view. Disparity then carries the constant
  // offset cx_l - cx_r.
  const double f = P1.at<double>(0, 0);
  const cv::Rect2d view_l = rectified_bounds(l, R1, f, size_), view_r = rectified_bounds(r, R2, f, size_);
  const double top = std::min(view_l.y, view_r.y);
  const double bottom = std::max(view_l.br().y, view_r.br().y);
  P1.at<double>(0, 2) = -view_l.x;
  P2.at<double>(0, 2) = -view_r.x;
  P1.at<double>(1, 2) = P2.at<double>(1, 2) = -top;
  P2.at<double>(1, 2) -= params.row_offset_px;
  P2.at<double>(0, 3) = -f * baseline_mm_;
  K_l_ = camera_matrix(l), D_l_ = distortion_coeffs(l), R1_ = R1.clone(), P1_ = P1.clone();
  K_r_ = camera_matrix(r), D_r_ = distortion_coeffs(r), R2_ = R2.clone(), P2_ = P2.clone();
  scaled_ = cv::Size(static_cast<int>(std::ceil(std::max(view_l.width, view_r.width) * params.scale)),
                     static_cast<int>(std::ceil((bottom - top) * params.scale)));
  // Rectify straight into the scaled image by scaling the projection rows.
  cv::Mat P1s = P1.clone(), P2s = P2.clone();
  P1s.rowRange(0, 2) *= params.scale;
  P2s.rowRange(0, 2) *= params.scale;
  cv::initUndistortRectifyMap(camera_matrix(l), distortion_coeffs(l), R1, P1s, scaled_, CV_32FC1, map_l1_, map_l2_);
  cv::initUndistortRectifyMap(camera_matrix(r), distortion_coeffs(r), R2, P2s, scaled_, CV_32FC1, map_r1_, map_r2_);
  if (params.refine) {
    const cv::Size full_view(static_cast<int>(std::ceil(std::max(view_l.width, view_r.width))),
                             static_cast<int>(std::ceil(bottom - top)));
    cv::initUndistortRectifyMap(K_l_, D_l_, R1, P1, full_view, CV_16SC2, full_l1_, full_l2_);
    cv::initUndistortRectifyMap(K_r_, D_r_, R2, P2, full_view, CV_16SC2, full_r1_, full_r2_);
  }
  // Pixels of the rectified views that sample outside the source images.
  const cv::Mat full(size_, CV_8U, cv::Scalar(255));
  const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, {params.block_size, params.block_size});
  cv::remap(full, mask_l_, map_l1_, map_l2_, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
  cv::remap(full, mask_r_, map_r1_, map_r2_, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));
  cv::erode(mask_l_, mask_l_, kernel);
  cv::erode(mask_r_, mask_r_, kernel);
  f_ = P1s.at<double>(0, 0);
  cx_ = P1s.at<double>(0, 2);
  cy_ = P1s.at<double>(1, 2);
  disp_offset_ = P1s.at<double>(0, 2) - P2s.at<double>(0, 2);

  // Rectified disparity u_l - u_r = f*B/Z + disp_offset_.
  min_disp_ = floor16(f_ * baseline_mm_ / params.max_depth_mm + disp_offset_);
  num_disp_ = std::max(16, ceil16(f_ * baseline_mm_ / params.min_depth_mm + disp_offset_ - min_disp_));
  if (params.backend == MatchBackend::Metal || params.backend == MatchBackend::CudaSgbm)
    for (const double k : params.stretches)
      if (k > 0 &&
          !detail::sgbm_metal_supports(sgbm_config(params, stretch_window(k, scaled_.width - 1, min_disp_, num_disp_).second)))
        throw std::invalid_argument(
            "GPU matching does not support these parameters (at most 1024 disparities: raise min_depth_mm or "
            "lower scale; block_size up to 15)");
  if (tiled_)
    for (const double k : params.stretches)
      if (k > 0 && stretch_window(k, scaled_.width - 1, min_disp_, num_disp_).second > detail::kMaxTiledDisparities)
        throw std::invalid_argument("depth range too wide for this matching backend; raise min_depth_mm or lower scale");

  color_K_ = camera_matrix(c);
  cv::initUndistortRectifyMap(color_K_, distortion_coeffs(c), cv::Mat(), color_K_, size_, CV_32FC1, map_c1_, map_c2_);

  // X_color = R_lc * X_left + T_lc and X_left = R1^T * X_rect.
  cv::Mat R_rc = R_of(lc) * R1.t();
  R_rect_to_color_ = cv::Matx33d(R_rc.ptr<double>());
  T_rect_to_color_ = cv::Vec3d(lc.T[0], lc.T[1], lc.T[2]);
}

void StereoDepth::rectify(const cv::Mat& left, const cv::Mat& right, cv::Mat& lr, cv::Mat& rr) const {
  cv::remap(left, lr, map_l1_, map_l2_, cv::INTER_LINEAR);
  cv::remap(right, rr, map_r1_, map_r2_, cv::INTER_LINEAR);
}

std::optional<double> StereoDepth::measure_row_offset(const cv::Mat& ir_left, const cv::Mat& ir_right) const {
  constexpr int kHalf = 10, kStep = 12;        // patches of 21 x 21 scaled pixels, on a grid
  constexpr double kMinContrast = 4;           // grey levels
  constexpr double kMinScore = 0.8;            // correlation of a match
  constexpr double kMaxOffset = 12;            // native pixels
  constexpr std::size_t kMinVotes = 25;        // patches that agree
  constexpr double kStretches[] = {1.0, 0.8, 0.64};  // of the right image, for slanted surfaces
  cv::Mat l, r;
  rectify(left_ == kIrLeftCamera ? ir_left : ir_right, left_ == kIrLeftCamera ? ir_right : ir_left, l, r);
  const int reach = static_cast<int>(std::ceil(kMaxOffset * params_.scale)) + 1;
  std::vector<cv::Mat> stretched;
  for (const double k : kStretches)
    cv::resize(r, stretched.emplace_back(), {static_cast<int>(std::lround(r.cols * k)), r.rows}, 0, 0, cv::INTER_AREA);
  std::vector<cv::Point> at;
  for (int v = kHalf + reach; v < l.rows - kHalf - reach; v += kStep)
    for (int u = kHalf; u < l.cols - kHalf; u += kStep)
      if (mask_l_.at<std::uint8_t>(v, u)) at.emplace_back(u, v);
  std::vector<double> offsets(at.size(), std::numeric_limits<double>::quiet_NaN());
  cv::parallel_for_({0, static_cast<int>(at.size())}, [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto [u, v] = at[i];
      const cv::Mat patch = l(cv::Rect(u - kHalf, v - kHalf, 2 * kHalf + 1, 2 * kHalf + 1));
      cv::Scalar mean, dev;
      cv::meanStdDev(patch, mean, dev);
      if (dev[0] < kMinContrast) continue;
      double found = kMinScore;
      for (std::size_t s = 0; s < stretched.size(); ++s) {
        const double k = kStretches[s];
        const int u0 = std::max(0, static_cast<int>(k * (u - min_disp_ - num_disp_)) - kHalf);
        const int u1 = std::min(stretched[s].cols, static_cast<int>(k * (u - min_disp_)) + kHalf + 1);
        if (u1 - u0 < 2 * kHalf + 1) continue;
        cv::Mat score;
        cv::matchTemplate(stretched[s](cv::Rect(u0, v - kHalf - reach, u1 - u0, 2 * (kHalf + reach) + 1)), patch, score,
                          cv::TM_CCOEFF_NORMED);
        double best = 0;
        cv::Point p;
        cv::minMaxLoc(score, nullptr, &best, nullptr, &p);
        if (best < found || p.y == 0 || p.y == score.rows - 1) continue;
        found = best;
        const double a = score.at<float>(p.y - 1, p.x), b = score.at<float>(p.y + 1, p.x);
        offsets[i] = p.y - reach + 0.5 * (a - b) / std::min(a - 2 * best + b, -1e-6);
      }
    }
  });
  offsets.erase(std::remove_if(offsets.begin(), offsets.end(), [](double x) { return std::isnan(x); }), offsets.end());
  // The scene may fill a small part of the view, and patches of the dark rest
  // match anywhere: take the row offset most of them share, if it stands out.
  std::sort(offsets.begin(), offsets.end());
  const double width = 1.0 * params_.scale;  // of a peak: 1 native pixel
  const auto count_from = [&](std::size_t i) {
    return std::lower_bound(offsets.begin() + i, offsets.end(), offsets[i] + width) - offsets.begin() - i;
  };
  std::size_t peak = 0, votes = 0, others = 0;
  for (std::size_t i = 0; i < offsets.size(); ++i)
    if (const std::size_t n = count_from(i); n > votes) votes = n, peak = i;
  for (std::size_t i = 0; i < offsets.size(); ++i)
    if (std::abs(offsets[i] - offsets[peak]) > 1.5 * width) others = std::max(others, count_from(i));
  if (votes < kMinVotes || votes < 3 * others) return std::nullopt;
  const double median = offsets[peak + votes / 2];
  return params_.row_offset_px + median / params_.scale;
}

std::optional<double> StereoDepth::near_distance(const cv::Mat& ir_left, const cv::Mat& ir_right, double least_mm) const {
  constexpr int kHalf = 10, kStep = 24;  // patches of 21 x 21 scaled pixels, on a grid
  constexpr double kMinContrast = 6, kMinScore = 0.8;
  constexpr double kStretches[] = {1.0, 0.8, 0.64};  // of the right image, for slanted surfaces
  constexpr std::size_t kMinPatches = 12;
  if (least_mm >= params_.min_depth_mm) return std::nullopt;
  cv::Mat l, r;
  rectify(left_ == kIrLeftCamera ? ir_left : ir_right, left_ == kIrLeftCamera ? ir_right : ir_left, l, r);
  const double d0 = f_ * baseline_mm_ / params_.min_depth_mm + disp_offset_, d1 = f_ * baseline_mm_ / least_mm + disp_offset_;
  std::vector<cv::Mat> stretched;
  for (const double k : kStretches)
    cv::resize(r, stretched.emplace_back(), {static_cast<int>(std::lround(r.cols * k)), r.rows}, 0, 0, cv::INTER_AREA);
  std::vector<cv::Point> at;
  for (int v = kHalf + 1; v < l.rows - kHalf - 1; v += kStep)
    for (int u = kHalf; u < l.cols - kHalf; u += kStep)
      if (mask_l_.at<std::uint8_t>(v, u)) at.emplace_back(u, v);
  std::vector<double> z(at.size(), 0);
  cv::parallel_for_({0, static_cast<int>(at.size())}, [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto [u, v] = at[static_cast<std::size_t>(i)];
      const cv::Mat patch = l(cv::Rect(u - kHalf, v - kHalf, 2 * kHalf + 1, 2 * kHalf + 1));
      cv::Scalar mean, dev;
      cv::meanStdDev(patch, mean, dev);
      if (dev[0] < kMinContrast) continue;
      double found = kMinScore;
      for (std::size_t s = 0; s < stretched.size(); ++s) {
        const double k = kStretches[s];
        const int u0 = std::max(0, static_cast<int>(k * (u - d1)) - kHalf);
        const int u1 = std::min(stretched[s].cols, static_cast<int>(k * (u - d0)) + kHalf + 1);
        if (u1 - u0 < 2 * kHalf + 1) continue;
        cv::Mat score;
        cv::matchTemplate(stretched[s](cv::Rect(u0, v - kHalf - 1, u1 - u0, 2 * kHalf + 3)), patch, score, cv::TM_CCOEFF_NORMED);
        double best = 0;
        cv::Point p;
        cv::minMaxLoc(score, nullptr, &best, nullptr, &p);
        if (best <= found) continue;
        found = best;
        z[static_cast<std::size_t>(i)] = f_ * baseline_mm_ / (u - (u0 + p.x + kHalf) / k - disp_offset_);
      }
    }
  });
  z.erase(std::remove_if(z.begin(), z.end(), [&](double x) { return !(x > 0); }), z.end());
  if (z.size() < kMinPatches) return std::nullopt;
  std::sort(z.begin(), z.end());
  // Chance finds lie anywhere, those on a surface close together.
  const double middle = z[z.size() / 2];
  const auto near = std::count_if(z.begin(), z.end(), [&](double x) { return std::abs(x - middle) < 0.15 * middle; });
  return static_cast<std::size_t>(near) >= std::max(kMinPatches, z.size() / 2) ? std::optional(middle) : std::nullopt;
}

cv::Mat StereoDepth::disparity(const cv::Mat& lr, const cv::Mat& rr, const Hurried& hurried) const {
  // Speckle brightness varies a lot across a frame (bright near faces, dim
  // far ones); equalising local contrast lets one cost scale fit both.
  cv::Mat le = lr, re = rr;
  if (params_.equalize) {
    auto clahe = cv::createCLAHE(3.0, {16, 16});
    clahe->apply(lr, le);
    clahe->apply(rr, re);
  }
  constexpr float invalid = -std::numeric_limits<float>::infinity();
  cv::Mat d(lr.size(), CV_32F, cv::Scalar(invalid));
  const double last_u = lr.cols - 1;
  bool first = true;
  for (const double k : params_.stretches) {
    if (k <= 0) continue;
    if (!first && hurried && hurried()) break;
    first = false;
    cv::Mat rk = re;
    if (k != 1.0)
      cv::resize(re, rk, {std::max(1, static_cast<int>(std::lround(re.cols * k))), re.rows}, 0, 0,
                 k < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    const auto [min_k, num_k] = stretch_window(k, last_u, min_disp_, num_disp_);
    const cv::Mat dk =
        tiled_ ? detail::match_tiled(*tiled_, le, rk, min_k, num_k, params_) : match(le, rk, min_k, num_k, params_);
    // Keep a match only where earlier stretches found nothing, both pixels
    // sample inside their source images, and the depth is in range.
    for (int v = 0; v < d.rows; ++v) {
      float* row = d.ptr<float>(v);
      const float* rowk = dk.ptr<float>(v);
      const std::uint8_t* ml = mask_l_.ptr<std::uint8_t>(v);
      const std::uint8_t* mr = mask_r_.ptr<std::uint8_t>(v);
      for (int u = 0; u < d.cols; ++u) {
        if (row[u] != invalid || rowk[u] == invalid || !ml[u]) continue;
        const double ur = (u - rowk[u]) / k;
        const int uri = static_cast<int>(std::lround(ur));
        const double du = u - ur;
        if (uri < 0 || uri >= rr.cols || !mr[uri] || du < min_disp_ || du >= min_disp_ + num_disp_) continue;
        row[u] = static_cast<float>(du);
      }
    }
  }
  return d;
}

cv::Mat StereoDepth::depth_in_color(const cv::Mat& ir_left, const cv::Mat& ir_right, const Hurried& hurried) const {
  const cv::Mat& l = left_ == kIrLeftCamera ? ir_left : ir_right;
  const cv::Mat& r = left_ == kIrLeftCamera ? ir_right : ir_left;
  cv::Mat lr, rr;
  rectify(l, r, lr, rr);
  cv::Mat disp = disparity(lr, rr, hurried);
  if (params_.refine) {
    cv::remap(l, lr, full_l1_, full_l2_, cv::INTER_LINEAR);
    cv::remap(r, rr, full_r1_, full_r2_, cv::INTER_LINEAR);
    detail::RefineConfig config;
    config.native = 1 / params_.scale;
    config.sharp_edges = params_.sharp_edges;
    constexpr double kNearMm = 350;  // tested on recordings at 230, 330 and 440 mm
    config.near_disparity = f_ * baseline_mm_ / kNearMm * config.native;
    config.offset = disp_offset_ * config.native;
    // On the GPU where there is one, with the same result.
    static std::atomic<bool> gpu_failed{false};
    const bool gpu = !gpu_failed && params_.backend != MatchBackend::Cpu && backend_available(MatchBackend::CudaSgbm);
    try {
      detail::refine_disparity(lr, rr, disp, config, gpu);
    } catch (const std::runtime_error& e) {
      if (!gpu) throw;
      std::fprintf(stderr, "einstar: GPU refinement failed, using the CPU: %s\n", e.what());
      gpu_failed = true;
      detail::refine_disparity(lr, rr, disp, config);
    }
  }

  cv::Mat depth(size_, CV_32F, cv::Scalar(0));
  const double fx = color_K_.at<double>(0, 0), fy = color_K_.at<double>(1, 1);
  const double ccx = color_K_.at<double>(0, 2), ccy = color_K_.at<double>(1, 2);
  const double fb = f_ * baseline_mm_;
  const auto& R = R_rect_to_color_;
  const auto& T = T_rect_to_color_;
  // Every match in the colour image: position and inverse depth, which is
  // linear in the position on a plane.
  cv::Mat seen(disp.size(), CV_32FC3, cv::Scalar(0, 0, 0));
  cv::parallel_for_({0, disp.rows}, [&](const cv::Range& range) {
    for (int v = range.start; v < range.end; ++v)
      for (int u = 0; u < disp.cols; ++u) {
        const float d = disp.at<float>(v, u) - static_cast<float>(disp_offset_);
        if (!(d > 0)) continue;
        const double Z = fb / d;
        const cv::Vec3d q = R * cv::Vec3d((u - cx_) * Z / f_, (v - cy_) * Z / f_, Z) + T;
        if (q[2] < params_.min_depth_mm || q[2] > params_.max_depth_mm) continue;
        seen.at<cv::Vec3f>(v, u) = cv::Vec3d(fx * q[0] / q[2] + ccx, fy * q[1] / q[2] + ccy, 1 / q[2]);
      }
  });
  // Each covers the colour pixels up to its neighbours: ~fx/f_ of them, more
  // where the surface faces the colour camera more than the left one. Give
  // those pixels the depth of the surface there, not at the match, which on a
  // tilted surface differs by more than the matching's error, and average the
  // matches that cover a pixel, by closeness. The nearest surface wins.
  const float reach = std::max(1.f, static_cast<float>(fx / f_));
  cv::Mat sum(size_, CV_32FC2, cv::Scalar(0, 0));  // of weight * inverse depth, and of weights
  const auto splat = [&](auto&& at_pixel) {
    for (int v = 0; v < seen.rows; ++v)
      for (int u = 0; u < seen.cols; ++u) {
        const cv::Vec3f& p = seen.at<cv::Vec3f>(v, u);
        if (p[2] == 0) continue;
        // The step to the next match on the surface, else none.
        const auto step = [&](int dv, int du) {
          const auto match = [&](int y, int x) {
            return y < 0 || x < 0 || y >= seen.rows || x >= seen.cols ? cv::Vec3f() : seen.at<cv::Vec3f>(y, x);
          };
          const cv::Vec3f a = match(v - dv, u - du), b = match(v + dv, u + du);
          if (a[2] > 0 && b[2] > 0 && std::abs(a[2] + b[2] - 2 * p[2]) < 0.01f * p[2]) return (b - a) * 0.5f;
          // Next to a gap or an edge: the side that goes on.
          const bool on_a = a[2] > 0 && std::abs(a[2] - p[2]) < 0.01f * p[2];
          const bool on_b = b[2] > 0 && std::abs(b[2] - p[2]) < 0.01f * p[2];
          if (on_a == on_b) return cv::Vec3f();
          return on_a ? p - a : b - p;
        };
        const cv::Vec3f a = step(0, 1), b = step(1, 0);
        const float det = a[0] * b[1] - a[1] * b[0];
        const float gx = det != 0 ? (a[2] * b[1] - b[2] * a[1]) / det : 0;
        const float gy = det != 0 ? (b[2] * a[0] - a[2] * b[0]) / det : 0;
        // Its sides, at least `reach` long. A surface seen nearly edge-on by
        // the left camera is not spread out without limit.
        cv::Vec2f e(a[0], a[1]), f(b[0], b[1]);
        const float el = std::hypot(e[0], e[1]), fl = std::hypot(f[0], f[1]);
        e = el > 0 && el < 4 * reach ? e * (std::max(el, reach) / el) : cv::Vec2f(reach, 0);
        f = fl > 0 && fl < 4 * reach ? f * (std::max(fl, reach) / fl) : cv::Vec2f(0, reach);
        float area = e[0] * f[1] - e[1] * f[0];
        if (area < 0.5f * reach * reach) {
          e = {reach, 0};
          f = {0, reach};
          area = reach * reach;
        }
        const float wide = std::abs(e[0]) + std::abs(f[0]), high = std::abs(e[1]) + std::abs(f[1]);
        const int x0 = std::max(0, static_cast<int>(std::ceil(p[0] - wide)));
        const int y0 = std::max(0, static_cast<int>(std::ceil(p[1] - high)));
        const int x1 = std::min(size_.width - 1, static_cast<int>(std::floor(p[0] + wide)));
        const int y1 = std::min(size_.height - 1, static_cast<int>(std::floor(p[1] + high)));
        for (int y = y0; y <= y1; ++y)
          for (int x = x0; x <= x1; ++x) {
            const float dx = x - p[0], dy = y - p[1];
            const float s = std::abs(dx * f[1] - dy * f[0]) / area, t = std::abs(dy * e[0] - dx * e[1]) / area;
            if (s < 1 && t < 1) at_pixel(y, x, p[2] + gx * dx + gy * dy, (1 - s) * (1 - t));
          }
      }
  };
  splat([&](int y, int x, float inverse, float) {
    float& nearest = depth.at<float>(y, x);
    nearest = std::max(nearest, inverse);
  });
  splat([&](int y, int x, float inverse, float weight) {
    if (inverse > 0.995f * depth.at<float>(y, x)) sum.at<cv::Vec2f>(y, x) += cv::Vec2f(weight * inverse, weight);
  });
  // Weights add up to about 1 inside a surface and fall to 0.5 at its edge.
  for (int y = 0; y < depth.rows; ++y)
    for (int x = 0; x < depth.cols; ++x) {
      const cv::Vec2f& s = sum.at<cv::Vec2f>(y, x);
      depth.at<float>(y, x) = s[1] > 0.5f ? s[1] / s[0] : 0;
    }
  return depth;
}

cv::Mat StereoDepth::undistort_color(const cv::Mat& bgr) const {
  cv::Mat out;
  cv::remap(bgr, out, map_c1_, map_c2_, cv::INTER_LINEAR);
  return out;
}

namespace {

// Centres of bright elliptical discs. Retro-reflective markers are bright
// only in the IR camera next to the flood LED, so the test is local contrast
// (white top-hat over a 51 px background) rather than a fixed level. At
// ~250 mm a marker is a ~20-30 px disc, an ellipse when seen at an angle;
// opening with a 7 px disc removes laser speckle dots, and the size and
// ellipse-fill tests drop glints and small print.
std::vector<cv::Point2f> bright_blobs(const cv::Mat& img) {
  cv::Mat top, bin;
  cv::subtract(img, detail::open_ellipse(img, 51), top);
  cv::threshold(top, bin, 70, 255, cv::THRESH_BINARY);
  cv::morphologyEx(bin, bin, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(bin, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
  std::vector<cv::Point2f> out;
  for (const auto& c : contours) {
    const double area = cv::contourArea(c);
    if (area < 80 || area > 2500 || c.size() < 8) continue;
    const cv::RotatedRect e = cv::fitEllipse(c);
    const double lo = std::min(e.size.width, e.size.height), hi = std::max(e.size.width, e.size.height);
    if (lo < 9 || hi > 3 * lo || area < 0.8 * CV_PI * lo * hi / 4) continue;
    out.push_back(e.center);
  }
  return out;
}

}  // namespace

std::vector<cv::Point3f> StereoDepth::markers_in_color(const cv::Mat& ir_left, const cv::Mat& ir_right) const {
  const cv::Mat& l = left_ == kIrLeftCamera ? ir_left : ir_right;
  const cv::Mat& r = left_ == kIrLeftCamera ? ir_right : ir_left;
  const double f = P1_.at<double>(0, 0), cx = P1_.at<double>(0, 2), cy = P1_.at<double>(1, 2);
  const double offset = P1_.at<double>(0, 2) - P2_.at<double>(0, 2);
  constexpr double kRowTolerance = 1.5;  // px; markers are matched by rectified row
  const auto rectify = [](const std::vector<cv::Point2f>& p, const cv::Mat& K, const cv::Mat& D, const cv::Mat& R, const cv::Mat& P) {
    std::vector<cv::Point2f> q;
    if (!p.empty()) cv::undistortPoints(p, q, K, D, R, P);
    return q;
  };
  // Depth if these two may be the same marker, else 0.
  const auto depth_of = [&](const cv::Point2f& p, const cv::Point2f& q) {
    const double d = p.x - q.x - offset;
    if (std::abs(q.y - p.y) > kRowTolerance || d <= 0) return 0.0;
    const double Z = f * baseline_mm_ / d;
    return Z < params_.min_depth_mm || Z > params_.max_depth_mm ? 0.0 : Z;
  };
  const auto in_color = [&](const cv::Point2f& p, double Z) {
    const cv::Vec3d q = R_rect_to_color_ * cv::Vec3d((p.x - cx) * Z / f, (p.y - cy) * Z / f, Z) + T_rect_to_color_;
    return cv::Point3f(static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]));
  };

  std::vector<cv::Point3f> out;
  const auto rl = rectify(bright_blobs(l), K_l_, D_l_, R1_, P1_), rr = rectify(bright_blobs(r), K_r_, D_r_, R2_, P2_);
  for (const auto& p : rl) {
    int match = -1, candidates = 0;
    double best = kRowTolerance;
    for (std::size_t j = 0; j < rr.size(); ++j) {
      if (depth_of(p, rr[j]) == 0) continue;
      ++candidates;
      if (const double dy = std::abs(rr[j].y - p.y); dy <= best) best = dy, match = static_cast<int>(j);
    }
    if (candidates == 1) out.push_back(in_color(p, depth_of(p, rr[match])));  // ambiguous rows are skipped rather than guessed
  }
  // A marker can split into two blobs (seen ~2.5 mm apart on hardware); real
  // markers are further apart, so points within 4 mm are averaged into one.
  std::vector<cv::Point3f> merged;
  std::vector<bool> used(out.size(), false);
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (used[i]) continue;
    cv::Point3f sum = out[i];
    int n = 1;
    for (std::size_t j = i + 1; j < out.size(); ++j)
      if (!used[j] && cv::norm(out[j] - out[i]) < 4.0f) sum += out[j], ++n, used[j] = true;
    merged.push_back(sum * (1.0f / static_cast<float>(n)));
  }
  if (!params_.faint_markers) return merged;

  // One camera has to see a marker well, the other just has to show a spot there.
  constexpr int kFaint = 9;
  const auto well = [](const detail::Spot& s) { return s.above >= 40 && s.narrow >= 5; };
  const auto sl = detail::lone_spots(l, kFaint), sr = detail::lone_spots(r, kFaint);
  const auto places = [](const std::vector<detail::Spot>& spots) {
    std::vector<cv::Point2f> p;
    for (const auto& s : spots) p.push_back(s.at);
    return p;
  };
  const auto pl = rectify(places(sl), K_l_, D_l_, R1_, P1_), pr = rectify(places(sr), K_r_, D_r_, R2_, P2_);
  std::vector<int> of_left(pl.size(), 0), of_right(pr.size(), 0);  // how many each may belong to
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (std::size_t i = 0; i < pl.size(); ++i)
    for (std::size_t j = 0; j < pr.size(); ++j) {
      if (!(well(sl[i]) || well(sr[j])) || std::max(sl[i].wide, sr[j].wide) > 2.2f * std::min(sl[i].wide, sr[j].wide)) continue;
      if (depth_of(pl[i], pr[j]) == 0) continue;
      ++of_left[i], ++of_right[j];
      pairs.emplace_back(i, j);
    }
  const std::size_t known = merged.size();
  for (const auto& [i, j] : pairs) {
    if (of_left[i] != 1 || of_right[j] != 1) continue;
    const cv::Point3f p = in_color(pl[i], depth_of(pl[i], pr[j]));
    const auto near = [&](const cv::Point3f& q) { return cv::norm(q - p) < 8; };
    if (std::none_of(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(known), near)) merged.push_back(p);
  }
  return merged;
}

}  // namespace einstar
