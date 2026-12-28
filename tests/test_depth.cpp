// Synthetic check of the IR-stereo -> colour depth pipeline.
//
// Renders a speckle-textured plane into an ideal (distortion-free) stereo
// pair with a known baseline, runs StereoDepth, and checks the recovered
// depth in the colour camera.
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "einstar/depth.hpp"
#include "refine.hpp"

using namespace einstar;

namespace {

constexpr int W = 1280, H = 1024;
constexpr double F = 1150, CX = 640, CY = 512;

CameraCalibration ideal_camera(double tx) {
  CameraCalibration c;
  c.intrinsics = {F, F, CX, CY, {}};
  c.world_to_camera.R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  c.world_to_camera.T = {tx, 0, 0};
  return c;
}

// Renders the plane Z = z_mm (world) into a camera at world x = -tx.
cv::Mat render(const cv::Mat& texture, double tx, double z_mm, double mm_per_texel) {
  cv::Mat mapx(H, W, CV_32F), mapy(H, W, CV_32F);
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      const double X = (u - CX) / F * z_mm - tx;
      const double Y = (v - CY) / F * z_mm;
      mapx.at<float>(v, u) = static_cast<float>(X / mm_per_texel + texture.cols / 2.0);
      mapy.at<float>(v, u) = static_cast<float>(Y / mm_per_texel + texture.rows / 2.0);
    }
  cv::Mat img;
  cv::remap(texture, img, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REFLECT);
  return img;
}

// Renders the slanted plane Z = z_mm + slope * X (world) into a camera at
// world x = -tx, textured by world X, Y. Pixels average 3x3 samples, as a
// camera's do: far parts of the plane have several texels per pixel, and
// single samples of them would not match between the views.
cv::Mat render_slanted(const cv::Mat& texture, double tx, double z_mm, double slope, double mm_per_texel) {
  constexpr int kSamples = 3;
  std::vector<cv::Mat> part(kSamples * kSamples);
  cv::parallel_for_({0, static_cast<int>(part.size())}, [&](const cv::Range& range) {
    for (int s = range.start; s < range.end; ++s) {
      const double du = (s % kSamples + 0.5) / kSamples - 0.5, dv = (s / kSamples + 0.5) / kSamples - 0.5;
      cv::Mat mapx(H, W, CV_32F), mapy(H, W, CV_32F), img;
      for (int v = 0; v < H; ++v)
        for (int u = 0; u < W; ++u) {
          const double a = (u + du - CX) / F, b = (v + dv - CY) / F;
          const double t = (z_mm - slope * tx) / (1 - slope * a);  // ray (-tx, 0, 0) + t * (a, b, 1)
          mapx.at<float>(v, u) = static_cast<float>((t * a - tx) / mm_per_texel + texture.cols / 2.0);
          mapy.at<float>(v, u) = static_cast<float>(t * b / mm_per_texel + texture.rows / 2.0);
        }
      cv::remap(texture, img, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REFLECT);
      img.convertTo(part[s], CV_32F, 1.0 / part.size());
    }
  });
  cv::Mat sum = part[0], out;
  for (std::size_t s = 1; s < part.size(); ++s) sum += part[s];
  sum.convertTo(out, CV_8U);
  return out;
}

// Coverage and median |error| of depth (seen from the camera at the world
// origin) on the slanted plane over the columns [u0, u1).
std::pair<double, double> slanted_stats(const cv::Mat& depth, double z_mm, double slope, int u0, int u1) {
  std::vector<double> err;
  int total = 0;
  for (int v = H / 4; v < 3 * H / 4; v += 2)
    for (int u = u0; u < u1; u += 2) {
      ++total;
      const float d = depth.at<float>(v, u);
      if (d > 0) err.push_back(std::abs(d - z_mm / (1 - slope * (u - CX) / F)));
    }
  std::nth_element(err.begin(), err.begin() + err.size() / 2, err.end());
  return {err.size() / double(total), err.empty() ? 1e9 : err[err.size() / 2]};
}


// Renders the plane Z_left = z_mm (IR-left camera frame) into camera `cam` of a
// real calibration, including lens distortion.
cv::Mat render_real(const cv::Mat& texture, const CameraModel& m, unsigned cam, double z_mm, double texel) {
  const auto& in = m.cameras[cam].intrinsics;
  const cv::Mat D = distortion_coeffs(in);
  std::vector<cv::Point2f> px, norm;
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) px.emplace_back(static_cast<float>(u), static_cast<float>(v));
  cv::undistortPoints(px, norm, camera_matrix(in), D);
  const Pose to_left = m.relative(cam, kIrLeftCamera);
  cv::Mat mapx(H, W, CV_32F), mapy(H, W, CV_32F);
  for (int i = 0; i < W * H; ++i) {
    const Vec3 c = to_left.apply({0, 0, 0});
    const Vec3 tip = to_left.apply({norm[i].x, norm[i].y, 1.0});
    const double dz = tip[2] - c[2];
    const double t = (z_mm - c[2]) / dz;
    const double X = c[0] + t * (tip[0] - c[0]), Y = c[1] + t * (tip[1] - c[1]);
    mapx.at<float>(i / W, i % W) = static_cast<float>(X / texel + texture.cols / 2.0);
    mapy.at<float>(i / W, i % W) = static_cast<float>(Y / texel + texture.rows / 2.0);
  }
  cv::Mat img;
  cv::remap(texture, img, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REFLECT);
  return img;
}

// Expected depth in the undistorted colour image for the plane Z_left = z_mm
// (Z in the IR-left camera frame).
double expected_color_depth(const CameraModel& m, const cv::Mat& Kc, int u, int v, double z_mm) {
  const double x = (u - Kc.at<double>(0, 2)) / Kc.at<double>(0, 0);
  const double y = (v - Kc.at<double>(1, 2)) / Kc.at<double>(1, 1);
  const Pose to_left = m.relative(kColorCamera, kIrLeftCamera);
  const Vec3 c = to_left.apply({0, 0, 0});
  const Vec3 tip = to_left.apply({x, y, 1.0});
  const double t = (z_mm - c[2]) / (tip[2] - c[2]);
  return t;  // ray parameter equals depth along the colour optical axis (ray z = 1)
}

// EINSTAR_BENCH=1: per-stage timings at several matching scales.
void bench(const CameraModel& m, const cv::Mat& left, const cv::Mat& right) {
  using clock = std::chrono::steady_clock;
  auto ms = [](clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  for (double scale : {1.0, 0.75, 0.5}) {
    DepthParams p;
    p.scale = scale;
    StereoDepth sd(m, {W, H}, p);
    cv::Mat lr, rr;
    double t_rect = 0, t_disp = 0, t_full = 0;
    const int runs = 5;
    for (int i = 0; i < runs; ++i) {
      auto a = clock::now();
      sd.rectify(left, right, lr, rr);
      auto b = clock::now();
      cv::Mat d = sd.disparity(lr, rr);
      auto c = clock::now();
      cv::Mat depth = sd.depth_in_color(left, right);
      auto e = clock::now();
      t_rect += ms(a, b);
      t_disp += ms(b, c);
      t_full += ms(c, e);
    }
    std::printf("bench scale %.2f: rectify %.1f ms, disparity %.1f ms (num %d), full depth %.1f ms\n", scale,
                t_rect / runs, t_disp / runs, sd.num_disparities(), t_full / runs);
  }
}

int real_calibration_case(const char* path, const cv::Mat& texture) {
  auto r = load_calibration(path);
  if (!r.model) {
    std::printf("FAIL cannot load %s\n", path);
    return 1;
  }
  const CameraModel& m = *r.model;
  const double z = 350.0;
  const cv::Mat left = render_real(texture, m, kIrLeftCamera, z, 0.25);
  const cv::Mat right = render_real(texture, m, kIrRightCamera, z, 0.25);
  if (std::getenv("EINSTAR_BENCH")) bench(m, left, right);
  DepthParams params;
  if (const char* scale = std::getenv("EINSTAR_DEPTH_SCALE")) params.scale = std::atof(scale);
  StereoDepth sd(m, {W, H}, params);
  const auto t0 = std::chrono::steady_clock::now();
  const cv::Mat depth = sd.depth_in_color(left, right);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (const char* dir = std::getenv("EINSTAR_DEBUG_DIR")) {
    cv::Mat lr, rr;
    sd.rectify(sd.left_index() == kIrLeftCamera ? left : right, sd.left_index() == kIrLeftCamera ? right : left, lr,
               rr);
    cv::Mat d = sd.disparity(lr, rr), d8;
    d.convertTo(d8, CV_8U, 255.0 / (sd.min_disparity() + sd.num_disparities()));
    cv::imwrite(std::string(dir) + "/rect_left.png", lr);
    cv::imwrite(std::string(dir) + "/rect_right.png", rr);
    cv::imwrite(std::string(dir) + "/disp.png", d8);
    cv::imwrite(std::string(dir) + "/ir0.png", left);
    cv::imwrite(std::string(dir) + "/ir1.png", right);
    double mn, mx;
    cv::minMaxLoc(d, &mn, &mx);
    std::printf("debug: min_disp %d num %d disparity %.1f..%.1f\n", sd.min_disparity(), sd.num_disparities(), mn, mx);
  }
  // A colour pixel is coverable when its plane point projects inside both
  // rectified IR images with the SGBM margin; measure coverage over those.
  const auto& lin = m.cameras[sd.left_index()].intrinsics;
  const auto& rin = m.cameras[sd.right_index()].intrinsics;
  const Pose c2l = m.relative(kColorCamera, sd.left_index()), c2r = m.relative(kColorCamera, sd.right_index());
  const double margin = 32;
  std::vector<double> err;
  int valid = 0, coverable = 0;
  for (int v = H / 8; v < 7 * H / 8; v += 2)
    for (int u = 16; u < W - 16; u += 2) {
      const double zc = expected_color_depth(m, sd.color_K(), u, v, z);
      const Vec3 pc{(u - sd.color_K().at<double>(0, 2)) / sd.color_K().at<double>(0, 0) * zc,
                    (v - sd.color_K().at<double>(1, 2)) / sd.color_K().at<double>(1, 1) * zc, zc};
      const Vec3 pl = c2l.apply(pc), pr = c2r.apply(pc);
      const double ul = lin.fx * pl[0] / pl[2] + lin.cx, vl = lin.fy * pl[1] / pl[2] + lin.cy;
      const double ur = rin.fx * pr[0] / pr[2] + rin.cx, vr = rin.fy * pr[1] / pr[2] + rin.cy;
      if (ul < margin || ul > W - 32 || ur < 32 || ur > W - 32 || vl < 32 || vl > H - 32 || vr < 32 ||
          vr > H - 32)
        continue;
      ++coverable;
      const float d = depth.at<float>(v, u);
      if (d <= 0) continue;
      ++valid;
      err.push_back(std::abs(d - zc));
    }
  const double cover = coverable ? valid / double(coverable) : 0;
  std::nth_element(err.begin(), err.begin() + err.size() / 2, err.end());
  const double med = err.empty() ? 1e9 : err[err.size() / 2];
  std::printf("real calibration: baseline %.1f mm, coverage %.1f%% of %d overlap samples, median |error| %.3f mm, "
              "%.0f ms/frame\n",
              sd.baseline_mm(), cover * 100, coverable, med, ms);
  return (cover > 0.8 && med < 1.0) ? 0 : 1;
}

}  // namespace

int main() {
  cv::Mat texture(1600, 1600, CV_8U);
  cv::randu(texture, 0, 255);
  cv::GaussianBlur(texture, texture, cv::Size(5, 5), 1.2);
  cv::normalize(texture, texture, 0, 255, cv::NORM_MINMAX);

  const double baseline = 120.0, z = 300.0, texel = 0.25;
  CameraModel m;
  m.cameras[kColorCamera] = ideal_camera(0);  // colour coincident with IR left
  m.cameras[kIrLeftCamera] = ideal_camera(0);
  m.cameras[kIrRightCamera] = ideal_camera(-baseline);  // sits at world x = +baseline

  StereoDepth sd(m, {W, H});
  DepthParams refined;
  refined.refine = true;
  int failures = 0;
  if (std::abs(sd.baseline_mm() - baseline) > 0.5) {
    std::printf("FAIL baseline %.3f\n", sd.baseline_mm());
    ++failures;
  }

  const cv::Mat left = render(texture, 0, z, texel);
  const cv::Mat right = render(texture, -baseline, z, texel);
  const cv::Mat depth = sd.depth_in_color(left, right);
  // In a hurry only the first stretch is matched, as if there were no other.
  {
    DepthParams one;
    one.stretches = {1.0};
    int asked = 0;
    const cv::Mat hurried = sd.depth_in_color(left, right, [&] { return ++asked > 0; });
    const cv::Mat calm = sd.depth_in_color(left, right, [&] { return ++asked < 0; });
    if (asked != 2 || cv::countNonZero(hurried != StereoDepth(m, {W, H}, one).depth_in_color(left, right)) ||
        cv::countNonZero(calm != depth)) {
      std::printf("FAIL hurried: asked %d times\n", asked);
      ++failures;
    }
  }
  if (std::getenv("EINSTAR_DEBUG")) {
    cv::Mat lr, rr;
    sd.rectify(left, right, lr, rr);
    cv::Mat d = sd.disparity(lr, rr);
    double mn, mx;
    cv::minMaxLoc(d, &mn, &mx);
    std::printf("min_disp %d num %d disp range %.1f..%.1f at centre %.1f, rect size %dx%d mean %.1f\n",
                sd.min_disparity(), sd.num_disparities(), mn, mx, d.at<float>(d.rows / 2, d.cols / 2), lr.cols,
                lr.rows, cv::mean(lr)[0]);
  }

  // Only the right part of the left/colour image is seen by both IR cameras:
  // at this depth the right camera misses the leftmost f*B/Z pixels.
  const int u0 = static_cast<int>(F * baseline / z) + 32, u1 = W - 16;
  std::vector<float> vals;
  for (int v = H / 4; v < 3 * H / 4; ++v)
    for (int u = u0; u < u1; ++u)
      if (float d = depth.at<float>(v, u); d > 0) vals.push_back(d);
  const double coverage = vals.size() / double((H / 2) * (u1 - u0));
  std::nth_element(vals.begin(), vals.begin() + vals.size() / 2, vals.end());
  const double median = vals.empty() ? 0 : vals[vals.size() / 2];
  std::printf("coverage %.1f%%, median depth %.2f mm (expected %.1f)\n", coverage * 100, median, z);
  if (coverage < 0.8) { std::printf("FAIL coverage\n"); ++failures; }
  if (std::abs(median - z) > 1.0) { std::printf("FAIL depth\n"); ++failures; }

  // Nearer than the depth range: no depth, but told how near.
  {
    DepthParams far;
    far.min_depth_mm = 400;
    const auto near = StereoDepth(m, {W, H}, far).near_distance(left, right);
    std::printf("nearer than the range: %.1f mm (expected %.1f)\n", near.value_or(0), z);
    if (!near || std::abs(*near - z) > 3) { std::printf("FAIL near distance\n"); ++failures; }
    far.min_depth_mm = 250;
    if (StereoDepth(m, {W, H}, far).near_distance(left, right)) { std::printf("FAIL near distance inside the range\n"); ++failures; }
  }

  // Refinement: closer than matching alone on a slanted plane, with nearly all
  // of its depth, and nothing kept where the images do not match.
  {
    // A surface that slants up or down: the disparity changes from row to row, as much one way as the other.
    cv::Mat pattern(H, W, CV_8U);
    cv::randu(pattern, 20, 235);
    cv::GaussianBlur(pattern, pattern, {}, 1.5);
    for (const double skew : {1.0, -1.0}) {
      // Column u of the left image is column u - d of the right one, d = 60 + skew * (row - H / 2).
      // The matches that it starts from come from pictures of half the size.
      cv::Mat right, disp(H / 2, W / 2, CV_32F);
      const cv::Matx23d to_left(1, skew, 60 - skew * (H / 2), 0, 1, 0);
      cv::warpAffine(pattern, right, to_left, pattern.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
      for (int v = 0; v < disp.rows; ++v) disp.row(v).setTo(30 + skew * (v + 0.25 - H / 4));
      const cv::Rect middle(W / 4 - 50, H / 4 - 10, 100, 20);
      detail::refine_disparity(pattern, right, disp, {});
      const int kept = cv::countNonZero(disp(middle) > 0);
      std::printf("refinement at %+.0f px per row: %d of %d matches kept\n", skew, kept, middle.area());
      if (kept < 0.9 * middle.area()) { std::printf("FAIL refinement of a surface that slants up or down\n"); ++failures; }
    }
  }
  {
    const double slope = 0.6;
    const cv::Mat sl = render_slanted(texture, 0, z, slope, texel);
    const cv::Mat sr = render_slanted(texture, -baseline, z, slope, texel);
    const auto [cov0, err0] = slanted_stats(sd.depth_in_color(sl, sr), z, slope, W / 2, W - 16);
    const auto [cov1, err1] =
        slanted_stats(StereoDepth(m, {W, H}, refined).depth_in_color(sl, sr), z, slope, W / 2, W - 16);
    std::printf("refinement: median |error| %.3f mm, %.3f mm without; coverage %.1f%%, %.1f%% without\n", err1, err0,
                cov1 * 100, cov0 * 100);
    if (err1 > 0.5 * err0 || cov1 < cov0 - 0.05) { std::printf("FAIL refinement\n"); ++failures; }
    if (backend_available(MatchBackend::CudaSgbm)) {
      cv::Mat lr, rr;
      sd.rectify(sl, sr, lr, rr);
      const cv::Mat found = sd.disparity(lr, rr);
      cv::Mat fl, fr, cpu = found.clone(), gpu = found.clone();
      cv::resize(lr, fl, {}, 2, 2, cv::INTER_CUBIC);
      cv::resize(rr, fr, {}, 2, 2, cv::INTER_CUBIC);
      detail::refine_disparity(fl, fr, cpu, {});
      detail::refine_disparity(fl, fr, gpu, {}, true);
      const int kept = cv::countNonZero(cpu > 0), differ = cv::countNonZero(cpu != gpu);
      std::printf("refinement on the GPU: %d of %d matches differ from the CPU's\n", differ, kept);
      if (kept < 10000 || differ > 0) { std::printf("FAIL refinement on the GPU\n"); ++failures; }
    }
    // Starts 3 full pixels off, as on slanted surfaces up close: too far, unless
    // there is so much disparity that this is little depth.
    {
      cv::Mat lr, rr, fl, fr;
      sd.rectify(sl, sr, lr, rr);
      cv::resize(lr, fl, {}, 2, 2, cv::INTER_CUBIC);
      cv::resize(rr, fr, {}, 2, 2, cv::INTER_CUBIC);
      const cv::Mat found = sd.disparity(lr, rr);
      cv::Mat right_there = found.clone(), far = found + 1.5, near = far.clone();
      detail::RefineConfig config;
      detail::refine_disparity(fl, fr, right_there, config);
      detail::refine_disparity(fl, fr, far, config);
      config.offset = 2 * sd.disparity_offset();
      config.near_disparity = 1161 * baseline / z / 1.6;
      cv::Mat start = found + 1.5;
      detail::refine_disparity(fl, fr, near, config);
      const int all = cv::countNonZero(right_there > 0), few = cv::countNonZero(far > 0);
      const int same = cv::countNonZero((right_there > 0) & (cv::abs(near - right_there) < 0.05));
      std::printf("refinement from 3 px off: %d of %d matches found, %d with the limit for far ones\n", same, all, few);
      if (all < 10000 || same < 0.6 * all || few > 0.05 * all) { std::printf("FAIL refinement up close\n"); ++failures; }
      if (backend_available(MatchBackend::CudaSgbm)) {
        detail::refine_disparity(fl, fr, start, config, true);
        if (cv::countNonZero(start != near) > 0) { std::printf("FAIL refinement up close on the GPU\n"); ++failures; }
      }
    }
    cv::Mat wrong(H, W, CV_8U), disp(H / 2, W / 2, CV_32F, cv::Scalar(20));
    cv::randu(wrong, 0, 255);
    detail::refine_disparity(left, wrong, disp, {});
    const int kept = cv::countNonZero(disp > 0);
    if (kept > disp.total() / 100) { std::printf("FAIL refinement kept %d wrong matches\n", kept); ++failures; }
  }

  // Images whose rows do not line up as the calibration says: measured from
  // the images, and matched as well as before once corrected.
  {
    cv::Mat shifted, noise(left.size(), CV_8U);
    cv::warpAffine(right, shifted, cv::Matx23d(1, 0, 0, 0, 1, 3), right.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    cv::randu(noise, 0, 255);
    const auto none = sd.measure_row_offset(left, right), three = sd.measure_row_offset(left, shifted);
    std::printf("row offset: %.3f px (expected 0), %.3f px (expected 3)\n", none.value_or(99), three.value_or(99));
    if (std::abs(none.value_or(99)) > 0.1 || std::abs(three.value_or(99) - 3) > 0.1) {
      std::printf("FAIL row offset\n");
      ++failures;
    }
    if (sd.measure_row_offset(left, noise)) { std::printf("FAIL row offset of unrelated images\n"); ++failures; }
    // A small object in front of a background that does not match.
    cv::Mat small_l(left.size(), CV_8U), small_r = noise.clone();
    cv::randu(small_l, 0, 255);
    const cv::Rect object(700, 400, 300, 240);
    left(object).copyTo(small_l(object));
    const cv::Rect seen(object.x - static_cast<int>(F * baseline / z), object.y, object.width, object.height);
    shifted(seen).copyTo(small_r(seen));
    const auto object_only = sd.measure_row_offset(small_l, small_r);
    std::printf("row offset of a small object: %.3f px (expected 3)\n", object_only.value_or(99));
    if (std::abs(object_only.value_or(99) - 3) > 0.1) { std::printf("FAIL row offset of a small object\n"); ++failures; }
    DepthParams p;
    p.row_offset_px = three.value_or(0);
    const StereoDepth corrected(m, {W, H}, p);
    if (std::abs(corrected.measure_row_offset(left, shifted).value_or(99) - 3) > 0.1) {
      std::printf("FAIL row offset measured with a correction\n");
      ++failures;
    }
    const cv::Mat d = corrected.depth_in_color(left, shifted);
    std::vector<float> got;
    for (int v = H / 4; v < 3 * H / 4; ++v)
      for (int u = u0; u < u1; ++u)
        if (float x = d.at<float>(v, u); x > 0) got.push_back(x);
    std::nth_element(got.begin(), got.begin() + got.size() / 2, got.end());
    if (got.size() < 0.98 * vals.size() || std::abs(got[got.size() / 2] - median) > 0.1) {
      std::printf("FAIL depth with a row offset\n");
      ++failures;
    }
  }

  // Seen from a colour camera elsewhere, the depth of a slanted plane is the
  // surface's at each pixel, not that of the match next to it.
  {
    const double slope = 0.6, side = 40;  // mm
    CameraModel apart = m;
    apart.cameras[kColorCamera] = ideal_camera(-side);
    const cv::Mat d = StereoDepth(apart, {W, H}).depth_in_color(render_slanted(texture, 0, z, slope, texel),
                                                                render_slanted(texture, -baseline, z, slope, texel));
    double sum = 0, rough = 0;
    int n = 0;
    for (int v = H / 4; v < 3 * H / 4; ++v)
      for (int u = W / 2; u < 3 * W / 4; ++u) {
        const float a = d.at<float>(v, u), b = d.at<float>(v, u + 1);
        if (a <= 0 || b <= 0) continue;
        const auto expected = [&](int c) { return (z + slope * side) / (1 - slope * (c - CX) / F); };
        sum += a - expected(u);
        rough += std::abs((b - a) - (expected(u + 1) - expected(u)));
        ++n;
      }
    std::printf("slanted plane from the side: bias %.3f mm, pixel-to-pixel error %.3f mm\n", sum / n, rough / n);
    if (std::abs(sum / n) > 0.1 || rough / n > 0.15) { std::printf("FAIL depth from the side\n"); ++failures; }
  }

  // Where the colour camera sees a surface more squarely than the left one,
  // the matches land apart in the colour image; no pixels between are lost.
  {
    const double slope = 1.2, side = 160;
    CameraModel apart = m;
    apart.cameras[kColorCamera] = ideal_camera(-side);
    const cv::Mat d = StereoDepth(apart, {W, H}, refined).depth_in_color(render_slanted(texture, 0, z, slope, texel),
                                                                         render_slanted(texture, -baseline, z, slope, texel));
    int holes = 0, seen = 0;
    double error = 0;
    for (int v = H / 4; v < 3 * H / 4; ++v)
      for (int u = 3; u < W - 3; ++u) {
        const auto any = [&](int from, int to) {
          for (int k = from; k <= to; ++k)
            if (d.at<float>(v, u + k) > 0) return true;
          return false;
        };
        if (d.at<float>(v, u) > 0) {
          ++seen;
          error += std::abs(d.at<float>(v, u) - (z + slope * side) / (1 - slope * (u - CX) / F));
        } else if (any(-3, -1) && any(1, 3)) {
          ++holes;
        }
      }
    std::printf("surface spread out in colour: %d of %d pixels lost between matches, mean |error| %.3f mm\n", holes,
                seen + holes, error / seen);
    if (seen < W * H / 20 || holes > seen / 50 || error / seen > 1.0) { std::printf("FAIL spread-out surface\n"); ++failures; }
  }

  // A plane slanted ~50 deg looks much wider in the right view than in the
  // left; the stretched matching pass recovers most of what plain matching
  // misses.
  {
    const double slope = 1.2;
    const cv::Mat sl = render_slanted(texture, 0, z, slope, texel);
    const cv::Mat sr = render_slanted(texture, -baseline, z, slope, texel);
    DepthParams plain;
    plain.stretches = {1.0};
    const auto [cov_plain, err_plain] =
        slanted_stats(StereoDepth(m, {W, H}, plain).depth_in_color(sl, sr), z, slope, W / 2, W - 16);
    const auto [cov, err] = slanted_stats(sd.depth_in_color(sl, sr), z, slope, W / 2, W - 16);
    std::printf("slanted plane: coverage %.1f%% (plain matching %.1f%%), median |error| %.2f mm\n", cov * 100,
                cov_plain * 100, err);
    if (cov < 0.85 || cov < cov_plain + 0.15) { std::printf("FAIL slanted coverage\n"); ++failures; }
    if (err > 1.0) { std::printf("FAIL slanted depth\n"); ++failures; }
  }
  // A window Metal does not support (over 1024 disparities at scale 1 down
  // to 100 mm): an explicit Metal backend is rejected up front, and Auto
  // matches it on the CPU, with the CPU's depth.
  if (backend_available(MatchBackend::Metal)) {
    DepthParams wide;
    wide.scale = 1.0;
    wide.min_depth_mm = 100;
    wide.stretches = {1.0};
    wide.backend = MatchBackend::Metal;
    bool rejected = false;
    try {
      StereoDepth(m, {W, H}, wide);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    wide.backend = MatchBackend::Auto;
    const StereoDepth sa(m, {W, H}, wide);
    wide.backend = MatchBackend::Cpu;
    const StereoDepth sc(m, {W, H}, wide);
    const int differ = cv::countNonZero(sa.depth_in_color(left, right) != sc.depth_in_color(left, right));
    std::printf("wide window (%d disparities): metal %s, auto vs cpu %d pixels differ\n", sa.num_disparities(),
                rejected ? "rejected" : "accepted", differ);
    if (sa.num_disparities() <= 1024 || !rejected) { std::printf("FAIL wide window not rejected for metal\n"); ++failures; }
    if (differ) { std::printf("FAIL wide window auto != cpu\n"); ++failures; }
  }
  // The same planes matched with libSGM (CUDA builds with a GPU), held to
  // the same limits.
  if (backend_available(MatchBackend::Cuda)) {
    DepthParams gp;
    gp.backend = MatchBackend::Cuda;
    const StereoDepth gsd(m, {W, H}, gp);
    const cv::Mat gdepth = gsd.depth_in_color(left, right);
    std::vector<float> gvals;
    for (int v = H / 4; v < 3 * H / 4; ++v)
      for (int u = u0; u < u1; ++u)
        if (float d = gdepth.at<float>(v, u); d > 0) gvals.push_back(d);
    const double gcov = gvals.size() / double((H / 2) * (u1 - u0));
    std::nth_element(gvals.begin(), gvals.begin() + gvals.size() / 2, gvals.end());
    const double gmed = gvals.empty() ? 0 : gvals[gvals.size() / 2];
    const double slope = 1.2;
    const auto [scov, serr] = slanted_stats(
        gsd.depth_in_color(render_slanted(texture, 0, z, slope, texel), render_slanted(texture, -baseline, z, slope, texel)),
        z, slope, W / 2, W - 16);
    std::printf("cuda: coverage %.1f%%, median depth %.2f mm; slanted plane coverage %.1f%%, median |error| %.2f mm\n",
                gcov * 100, gmed, scov * 100, serr);
    if (gcov < 0.8 || std::abs(gmed - z) > 1.0) { std::printf("FAIL cuda plane\n"); ++failures; }
    if (scov < 0.85 || serr > 1.0) { std::printf("FAIL cuda slanted plane\n"); ++failures; }
  }
  if (const char* path = std::getenv("EINSTAR_CAMERA_MODEL")) failures += real_calibration_case(path, texture);
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
