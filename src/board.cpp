#include "einstar/board.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace einstar {
namespace {

constexpr int kColumns = 5, kRows = 8;
constexpr int kExtraDot = kColumns * kRows;  // the large one between two others
const cv::Point2d kLarge[4] = {{3, 2}, {3, 4}, {3, 5}, {1, 3.5}};

cv::Point2d grid_point(int id) {
  if (id == kExtraDot) return kLarge[3];
  return {static_cast<double>(id % kColumns), static_cast<double>(id / kColumns)};
}

bool is_large(int id) {
  const cv::Point2d p = grid_point(id);
  return std::any_of(std::begin(kLarge), std::end(kLarge), [&](const cv::Point2d& q) { return q == p; });
}

struct Blob {
  cv::Point2d center;
  double diameter;
};

// Bright round spots against their surroundings, largest first.
std::vector<Blob> round_blobs(const cv::Mat& grey) {
  cv::Mat img, around, bin;
  cv::GaussianBlur(grey, img, {3, 3}, 0);
  cv::boxFilter(img, around, CV_32F, {81, 81});
  std::vector<Blob> found;
  for (const double contrast : {1.35, 1.7, 2.2, 3.0}) {
    cv::Mat limit = cv::max(around * contrast, 25.0);
    cv::Mat img32;
    img.convertTo(img32, CV_32F);
    bin = img32 > limit;
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(bin, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    for (std::size_t i = 0; i < contours.size(); ++i) {
      if (hierarchy[i][3] >= 0 || contours[i].size() < 8) continue;  // holes
      const cv::RotatedRect e = cv::fitEllipse(contours[i]);
      // Contours run through the outermost pixels: half a pixel more all round.
      const double lo = std::min(e.size.width, e.size.height) + 1, hi = std::max(e.size.width, e.size.height) + 1;
      if (lo < 3.5 || hi > 110 || lo < 0.35 * hi) continue;
      const double area = cv::contourArea(contours[i]) + 0.5 * static_cast<double>(contours[i].size()) + 1;
      if (std::abs(area / (CV_PI * lo * hi / 4) - 1) > 0.15) continue;
      found.push_back({e.center, std::sqrt(lo * hi)});
    }
  }
  std::sort(found.begin(), found.end(), [](const Blob& a, const Blob& b) { return a.diameter > b.diameter; });
  std::vector<Blob> out;
  for (const Blob& b : found)
    if (std::none_of(out.begin(), out.end(), [&](const Blob& o) {
          return cv::norm(o.center - b.center) < 0.8 * std::max(o.diameter, 4.0);
        }))
      out.push_back(b);
  return out;
}

// Centre and size of a spot from its grey values, to about 0.05 px.
std::optional<Blob> refine(const cv::Mat& grey, const Blob& b) {
  const int r = std::max(4, static_cast<int>(b.diameter * 0.95 + 2));
  const int x0 = cvRound(b.center.x), y0 = cvRound(b.center.y);
  if (x0 - r < 0 || y0 - r < 0 || x0 + r >= grey.cols || y0 + r >= grey.rows) return std::nullopt;
  const cv::Mat patch = grey(cv::Rect(x0 - r, y0 - r, 2 * r + 1, 2 * r + 1));
  std::vector<std::uint8_t> sorted;
  for (int y = 0; y < patch.rows; ++y) sorted.insert(sorted.end(), patch.ptr(y), patch.ptr(y) + patch.cols);
  std::sort(sorted.begin(), sorted.end());
  const double low = sorted[sorted.size() / 4], high = sorted.back();
  if (high - low < 15) return std::nullopt;
  const double floor = low + 0.35 * (high - low), limit = b.diameter * 0.8 + 1.5;
  double sum = 0, sx = 0, sy = 0;
  for (int y = -r; y <= r; ++y)
    for (int x = -r; x <= r; ++x) {
      if (std::hypot(x0 + x - b.center.x, y0 + y - b.center.y) > limit) continue;
      const double w = std::max(0.0, patch.at<std::uint8_t>(y + r, x + r) - floor);
      sum += w, sx += w * x, sy += w * y;
    }
  if (sum <= 0) return std::nullopt;
  return Blob{{x0 + sx / sum, y0 + sy / sum}, 2 * std::sqrt(sum / (high - floor) / CV_PI)};
}

struct Match {
  int id;
  std::size_t blob;
};

// Dots of the board near where `h` (board grid to image) puts them, starting
// with the nearest to its large dots; `h` is improved on the way.
std::vector<Match> follow_grid(const std::vector<Blob>& blobs, cv::Matx33d h, double step) {
  std::vector<int> order(kBoardDots);
  for (int i = 0; i < kBoardDots; ++i) order[static_cast<std::size_t>(i)] = i;
  const auto far = [](int id) { return cv::norm(grid_point(id) - cv::Point2d(2.5, 3.5)); };
  std::sort(order.begin(), order.end(), [&](int a, int b) { return far(a) < far(b); });
  std::vector<Match> matches;
  for (int count = 9; count <= kBoardDots + 8; count += 4) {
    matches.clear();
    std::vector<cv::Point2d> from, to;
    for (int k = 0; k < std::min(count, kBoardDots); ++k) {
      const int id = order[static_cast<std::size_t>(k)];
      const cv::Point2d g = grid_point(id);
      const cv::Vec3d q = h * cv::Vec3d(g.x, g.y, 1);
      if (q[2] <= 0) continue;
      const cv::Point2d p(q[0] / q[2], q[1] / q[2]);
      std::size_t best = blobs.size();
      double near = 0.33 * step;
      for (std::size_t i = 0; i < blobs.size(); ++i)
        if (const double d = cv::norm(blobs[i].center - p); d < near) near = d, best = i;
      if (best == blobs.size()) continue;
      matches.push_back({id, best});
      from.push_back(g);
      to.push_back(blobs[best].center);
    }
    if (matches.size() < 8) return {};
    const cv::Mat next = cv::findHomography(from, to, cv::RANSAC, 3);
    if (next.empty()) return {};
    h = next;
  }
  // One dot per spot.
  std::vector<int> uses(blobs.size(), 0);
  for (const Match& m : matches) ++uses[m.blob];
  matches.erase(std::remove_if(matches.begin(), matches.end(), [&](const Match& m) { return uses[m.blob] > 1; }),
                matches.end());
  return matches;
}

}  // namespace

cv::Point3d board_point(int id, double spacing_mm) {
  const cv::Point2d p = grid_point(id) * spacing_mm;
  return {p.x, p.y, 0};
}

BoardImage find_board(const cv::Mat& grey) {
  CV_Assert(grey.type() == CV_8UC1);
  const std::vector<Blob> blobs = round_blobs(grey);
  if (blobs.size() < 12) return {};
  // The large dots: well above the median size, which is that of a small one.
  const double median = blobs[blobs.size() / 2].diameter;
  std::vector<std::size_t> large;
  for (std::size_t i = 0; i < blobs.size() && large.size() < 8; ++i)
    if (blobs[i].diameter > 1.3 * median) large.push_back(i);
  std::vector<Match> best;
  for (const std::size_t a : large)
    for (const std::size_t c : large)
      for (const std::size_t b : large)
        for (const std::size_t e : large) {
          if (a == b || a == c || a == e || b == c || b == e || c == e) continue;
          // a, b, c = rows 2, 4, 5 of one column, in line; e to their left
          const cv::Point2d pa = blobs[a].center, v = blobs[c].center - pa, w = blobs[b].center - pa;
          const double length = cv::norm(v), along = w.dot(v) / (length * length);
          if (length < 20 || along < 0.55 || along > 0.78 || std::abs(v.cross(w)) > 0.04 * length * length) continue;
          const cv::Point2d right = (pa + v * 0.5 - blobs[e].center) * 0.5, down = v * (1.0 / 3);
          if (right.cross(down) <= 0) continue;  // mirrored
          const cv::Point2d origin = pa - right * 3 - down * 2;
          const auto matches =
              follow_grid(blobs, {right.x, down.x, origin.x, right.y, down.y, origin.y, 0, 0, 1}, cv::norm(down));
          if (matches.size() > best.size()) best = matches;
        }
  BoardImage out;
  for (const Match& m : best)
    if (const auto r = refine(grey, blobs[m.blob])) out.push_back({m.id, r->center, r->diameter});
  const auto found_large = std::count_if(out.begin(), out.end(), [](const BoardDot& d) { return is_large(d.id); });
  if (out.size() < 12 || found_large < 4) return {};
  return out;
}

namespace {

constexpr int kLens = 9;  // fx fy cx cy k1 k2 p1 p2 k3
struct Lens {
  std::array<double, kLens> v;
  cv::Matx33d K() const { return {v[0], 0, v[2], 0, v[1], v[3], 0, 0, 1}; }
  cv::Matx<double, 1, 5> D() const { return {v[4], v[5], v[6], v[7], v[8]}; }
};
struct Motion {
  cv::Vec3d r, t;
};

Lens lens_of(const CameraIntrinsics& c) {
  return {{c.fx, c.fy, c.cx, c.cy, c.distortion[0], c.distortion[1], c.distortion[2], c.distortion[3],
           c.distortion[4]}};
}
Motion motion_of(const Pose& p) {
  Motion m;
  cv::Rodrigues(cv::Matx33d(p.R.data()), m.r);
  m.t = {p.T[0], p.T[1], p.T[2]};
  return m;
}
Pose pose_of(const Motion& m) {
  cv::Matx33d R;
  cv::Rodrigues(m.r, R);
  Pose p;
  std::copy_n(R.val, 9, p.R.begin());
  std::copy_n(m.t.val, 3, p.T.begin());
  return p;
}

cv::Matx44d matrix_of(const Motion& m) {
  const Pose p = pose_of(m);
  return {p.R[0], p.R[1], p.R[2], p.T[0], p.R[3], p.R[4], p.R[5], p.T[1],
          p.R[6], p.R[7], p.R[8], p.T[2], 0,      0,      0,      1};
}

std::optional<Motion> place_board(const BoardImage& dots, const Lens& lens, double spacing_mm) {
  if (dots.size() < 6) return std::nullopt;
  std::vector<cv::Point3d> points;
  std::vector<cv::Point2d> image;
  for (const BoardDot& d : dots) {
    points.push_back(board_point(d.id, spacing_mm));
    image.push_back(d.center);
  }
  Motion m;
  if (!cv::solvePnP(points, image, lens.K(), lens.D(), m.r, m.t, false, cv::SOLVEPNP_IPPE)) return std::nullopt;
  return m;
}

// Everything that is solved for. The left IR camera is the origin.
struct State {
  std::array<Lens, 3> lens;
  std::array<Motion, 3> camera;  // from the left IR camera; that one's own stays 0
  std::vector<Motion> board;     // to the left IR camera, per view
  std::vector<cv::Point3d> dots;  // on the board; printed ones are up to 0.3 mm off the grid
};

constexpr int kCameraUnknowns = 3 * kLens + 2 * 6;
constexpr int kFixedUnknowns = kCameraUnknowns + 3 * kBoardDots;  // the views follow
int camera_column(unsigned camera) { return 3 * kLens + (camera == kColorCamera ? 0 : 6); }

class Solver {
 public:
  Solver(const std::vector<BoardView>& views, double spacing_mm) : views_(views), spacing_(spacing_mm) {}

  // Levenberg-Marquardt over all views and cameras; false if it fails.
  bool solve(State& s) {
    double lambda = 1e-3, cost = evaluate(s, nullptr, nullptr);
    for (int round = 0; round < 60; ++round) {
      const int n = kFixedUnknowns + 6 * static_cast<int>(s.board.size());
      cv::Mat H = cv::Mat::zeros(n, n, CV_64F), g = cv::Mat::zeros(n, 1, CV_64F);
      evaluate(s, &H, &g);
      bool better = false;
      double gain = 0;
      for (int tries = 0; tries < 10 && !better; ++tries) {
        cv::Mat damped = H.clone(), x;
        for (int i = 0; i < n; ++i) damped.at<double>(i, i) += lambda * H.at<double>(i, i) + 1e-12;
        if (cv::solve(damped, -g, x, cv::DECOMP_CHOLESKY)) {
          const State next = moved(s, x);
          if (const double c = evaluate(next, nullptr, nullptr); c < cost) {
            gain = (cost - c) / cost;
            s = next, cost = c, better = true;
          }
        }
        lambda = better ? std::max(lambda * 0.2, 1e-9) : lambda * 8;
      }
      if (!better || gain < 1e-9) return std::isfinite(cost);
    }
    return std::isfinite(cost);
  }

  std::array<double, 3> rms(const State& s) {
    std::array<double, 3> sum{}, n{};
    evaluate(s, nullptr, nullptr, &sum, &n);
    for (std::size_t c = 0; c < 3; ++c) sum[c] = n[c] > 0 ? std::sqrt(sum[c] / n[c]) : 0;
    return sum;
  }

  // Dot sizes as seen, which shift the middle of a tilted dot's image.
  void measure_dots(const State& s) {
    std::array<std::vector<double>, 2> d;
    for (std::size_t v = 0; v < views_.size(); ++v)
      for (const BoardDot& dot : views_[v][kIrLeftCamera]) {
        const cv::Matx33d R(pose_of(s.board[v]).R.data());
        const cv::Vec3d p = R * cv::Vec3d(s.dots[static_cast<std::size_t>(dot.id)]) + s.board[v].t;
        const double cosine = std::abs(cv::Vec3d(R(0, 2), R(1, 2), R(2, 2)).dot(p)) / cv::norm(p);
        d[is_large(dot.id)].push_back(dot.diameter * p[2] / s.lens[kIrLeftCamera].v[0] / std::sqrt(cosine));
      }
    for (std::size_t k = 0; k < 2; ++k)
      if (!d[k].empty()) {
        std::nth_element(d[k].begin(), d[k].begin() + static_cast<long>(d[k].size() / 2), d[k].end());
        diameter_[k] = d[k][d[k].size() / 2];
      }
  }

 private:
  static State moved(State s, const cv::Mat& x) {
    const double* p = x.ptr<double>();
    for (auto& l : s.lens)
      for (double& v : l.v) v += *p++;
    for (const unsigned c : {kColorCamera, kIrRightCamera}) {
      for (int i = 0; i < 3; ++i) s.camera[c].r[i] += *p++;
      for (int i = 0; i < 3; ++i) s.camera[c].t[i] += *p++;
    }
    for (cv::Point3d& d : s.dots) d.x += *p++, d.y += *p++, d.z += *p++;
    for (Motion& b : s.board) {
      for (int i = 0; i < 3; ++i) b.r[i] += *p++;
      for (int i = 0; i < 3; ++i) b.t[i] += *p++;
    }
    return s;
  }

  // Robust sum of squared errors (Huber, 0.3 px); fills the normal equations
  // H x = -g if asked to.
  double evaluate(const State& s, cv::Mat* H, cv::Mat* g, std::array<double, 3>* squares = nullptr,
                  std::array<double, 3>* counts = nullptr) const {
    constexpr double kHuber = 0.3;
    double cost = 0;
    // The dots stay near the grid: this decides nothing but the board's size
    // and place, which the images leave open.
    constexpr double kGrid = 0.1 / 0.2;  // px per mm
    for (int id = 0; id < kBoardDots; ++id) {
      const cv::Point3d off = s.dots[static_cast<std::size_t>(id)] - board_point(id, spacing_);
      const double e[3] = {off.x, off.y, off.z};
      for (int k = 0; k < 3; ++k) {
        cost += kGrid * kGrid * e[k] * e[k];
        if (!H) continue;
        const int column = kCameraUnknowns + 3 * id + k;
        g->at<double>(column, 0) += kGrid * kGrid * e[k];
        H->at<double>(column, column) += kGrid * kGrid;
      }
    }
    for (std::size_t v = 0; v < views_.size(); ++v)
      for (unsigned c = 0; c < 3; ++c) {
        const BoardImage& dots = views_[v][c];
        if (dots.empty()) continue;
        std::vector<cv::Point3d> points;
        for (const BoardDot& d : dots) points.push_back(s.dots[static_cast<std::size_t>(d.id)]);
        cv::Vec3d r, t;
        cv::Matx33d drdr1, drdt1, drdr2, drdt2, dtdr1, dtdt1, dtdr2, dtdt2;
        cv::composeRT(s.board[v].r, s.board[v].t, s.camera[c].r, s.camera[c].t, r, t, drdr1, drdt1, drdr2, drdt2,
                      dtdr1, dtdt1, dtdr2, dtdt2);
        std::vector<cv::Point2d> seen;
        cv::Mat J;  // columns: r t f c k1 k2 p1 p2 k3
        if (H) cv::projectPoints(points, r, t, s.lens[c].K(), s.lens[c].D(), seen, J);
        else cv::projectPoints(points, r, t, s.lens[c].K(), s.lens[c].D(), seen);
        const auto shift = middle_shift(dots, points, r, t, s.lens[c], seen);
        cv::Matx33d R;
        cv::Rodrigues(r, R);
        const int lens = static_cast<int>(c) * kLens, board = kFixedUnknowns + 6 * static_cast<int>(v);
        for (std::size_t i = 0; i < dots.size(); ++i) {
          const cv::Point2d e = seen[i] + shift[i] - dots[i].center;
          const double size = cv::norm(e), w = size > kHuber ? kHuber / size : 1;
          cost += size > kHuber ? 2 * kHuber * size - kHuber * kHuber : size * size;
          if (squares) (*squares)[c] += size * size, (*counts)[c] += 1;
          if (!H) continue;
          for (int axis = 0; axis < 2; ++axis) {
            const double* j = J.ptr<double>(2 * static_cast<int>(i) + axis);
            const cv::Matx13d jr(j[0], j[1], j[2]), jt(j[3], j[4], j[5]);
            const cv::Matx13d br = jr * drdr1 + jt * dtdr1, bt = jr * drdt1 + jt * dtdt1;
            const cv::Matx13d cr = jr * drdr2 + jt * dtdr2, ct = jr * drdt2 + jt * dtdt2;
            int column[kLens + 15], n = 0;
            double value[kLens + 15];
            for (int k = 0; k < kLens; ++k) column[n] = lens + k, value[n++] = j[6 + k];
            const cv::Matx13d dot = jt * R;
            for (int k = 0; k < 3; ++k) column[n] = kCameraUnknowns + 3 * dots[i].id + k, value[n++] = dot(k);
            for (int k = 0; k < 3; ++k) column[n] = board + k, value[n++] = br(k);
            for (int k = 0; k < 3; ++k) column[n] = board + 3 + k, value[n++] = bt(k);
            if (c != kIrLeftCamera) {
              for (int k = 0; k < 3; ++k) column[n] = camera_column(c) + k, value[n++] = cr(k);
              for (int k = 0; k < 3; ++k) column[n] = camera_column(c) + 3 + k, value[n++] = ct(k);
            }
            const double error = axis == 0 ? e.x : e.y;
            for (int a = 0; a < n; ++a) {
              g->at<double>(column[a], 0) += w * value[a] * error;
              for (int b = 0; b < n; ++b) H->at<double>(column[a], column[b]) += w * value[a] * value[b];
            }
          }
        }
      }
    return cost;
  }

  // From where a dot's centre appears to the middle of its image, which are
  // not the same when the board is tilted.
  std::vector<cv::Point2d> middle_shift(const BoardImage& dots, const std::vector<cv::Point3d>& points,
                                        const cv::Vec3d& r, const cv::Vec3d& t, const Lens& lens, const std::vector<cv::Point2d>& centers) const {
    std::vector<cv::Point2d> out(dots.size());
    if (diameter_[0] <= 0) return out;
    constexpr int kEdge = 12;
    std::vector<cv::Point3d> edge;
    for (std::size_t i = 0; i < dots.size(); ++i) {
      const double radius = diameter_[is_large(dots[i].id)] / 2;
      for (int k = 0; k < kEdge; ++k) {
        const double a = 2 * CV_PI * k / kEdge;
        edge.push_back(points[i] + cv::Point3d(radius * std::cos(a), radius * std::sin(a), 0));
      }
    }
    std::vector<cv::Point2d> image;
    cv::projectPoints(edge, r, t, lens.K(), lens.D(), image);
    for (std::size_t i = 0; i < dots.size(); ++i) {
      double area = 0;
      cv::Point2d sum;
      for (int k = 0; k < kEdge; ++k) {
        const cv::Point2d a = image[i * kEdge + static_cast<std::size_t>(k)] - centers[i];
        const cv::Point2d b = image[i * kEdge + static_cast<std::size_t>((k + 1) % kEdge)] - centers[i];
        const double cross = a.cross(b);
        area += cross;
        sum += (a + b) * cross;
      }
      if (std::abs(area) > 1e-9) out[i] = sum * (1 / (3 * area));
    }
    return out;
  }

  const std::vector<BoardView>& views_;
  double spacing_;
  std::array<double, 2> diameter_{};  // of small and large dots, mm
};

}  // namespace

std::optional<cv::Matx44d> board_pose(const BoardImage& dots, const CameraIntrinsics& camera, double spacing_mm) {
  const auto m = place_board(dots, lens_of(camera), spacing_mm);
  if (!m) return std::nullopt;
  return matrix_of(*m);
}

std::optional<BoardCalibration> calibrate_from_board(const std::vector<BoardView>& views, const CameraModel& start,
                                                     double spacing_mm) {
  State s;
  for (unsigned c = 0; c < 3; ++c) {
    s.lens[c] = lens_of(start.cameras[c].intrinsics);
    s.camera[c] = motion_of(start.relative(kIrLeftCamera, c));
  }
  s.camera[kIrLeftCamera] = {};
  for (int id = 0; id < kBoardDots; ++id) s.dots.push_back(board_point(id, spacing_mm));
  std::vector<BoardView> used;
  for (const BoardView& v : views) {
    if (v[kIrLeftCamera].size() < 12 || v[kIrRightCamera].size() < 12) continue;
    const auto m = place_board(v[kIrLeftCamera], s.lens[kIrLeftCamera], spacing_mm);
    if (!m) continue;
    used.push_back(v);
    s.board.push_back(*m);
  }
  if (used.size() < 6) return std::nullopt;
  Solver solver(used, spacing_mm);
  if (!solver.solve(s)) return std::nullopt;
  solver.measure_dots(s);
  if (!solver.solve(s)) return std::nullopt;

  BoardCalibration out;
  out.model = start;
  out.rms_px = solver.rms(s);
  // The colour camera keeps its pose, the others follow.
  const Pose left = pose_of(s.camera[kColorCamera]).inverse() * start.cameras[kColorCamera].world_to_camera;
  for (unsigned c = 0; c < 3; ++c) {
    CameraCalibration& k = out.model.cameras[c];
    const auto& l = s.lens[c].v;
    k.intrinsics = {l[0], l[1], l[2], l[3], {l[4], l[5], l[6], l[7], l[8], 0}};
    if (c != kColorCamera) k.world_to_camera = c == kIrLeftCamera ? left : pose_of(s.camera[c]) * left;
  }
  const Pose pair = out.model.relative(kIrLeftCamera, kColorCamera);
  out.model.pair_rotation_raw = pair.R;
  out.model.pair_translation = pair.T;
  out.dots = s.dots;
  for (const Motion& m : s.board) out.board_to_ir_left.push_back(matrix_of(m));
  return out;
}

DistanceChange distance_change(const CameraModel& from, const CameraModel& to, double distance_mm) {
  const Lens a1 = lens_of(from.cameras[kIrLeftCamera].intrinsics), a2 = lens_of(from.cameras[kIrRightCamera].intrinsics);
  const Lens b1 = lens_of(to.cameras[kIrLeftCamera].intrinsics), b2 = lens_of(to.cameras[kIrRightCamera].intrinsics);
  const Motion ma = motion_of(from.relative(kIrLeftCamera, kIrRightCamera));
  const Pose pb = to.relative(kIrLeftCamera, kIrRightCamera);
  std::vector<cv::Point2d> left, ray_a, ray_b;
  for (int y = 1; y <= 7; ++y)
    for (int x = 1; x <= 9; ++x) left.emplace_back(from.image_width * x / 10.0, from.image_height * y / 8.0);
  cv::undistortPoints(left, ray_a, a1.K(), a1.D());
  cv::undistortPoints(left, ray_b, b1.K(), b1.D());
  std::vector<cv::Point3d> points;
  for (const auto& p : ray_a) points.emplace_back(p.x * distance_mm, p.y * distance_mm, distance_mm);
  std::vector<cv::Point2d> right, right_b;
  cv::projectPoints(points, ma.r, ma.t, a2.K(), a2.D(), right);
  cv::undistortPoints(right, right_b, b2.K(), b2.D());
  DistanceChange out;
  int n = 0;
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (right[i].x < 0 || right[i].y < 0 || right[i].x >= from.image_width || right[i].y >= from.image_height) continue;
    // Nearest points of the two rays: z p + e n = q w + t, with n across both.
    const cv::Matx33d R(pb.R.data());
    const cv::Vec3d p(ray_b[i].x, ray_b[i].y, 1), t(pb.T[0], pb.T[1], pb.T[2]);
    const cv::Vec3d q = R.t() * cv::Vec3d(right_b[i].x, right_b[i].y, 1), o = R.t() * -t;
    cv::Vec3d across = p.cross(q);
    across *= 1 / cv::norm(across);
    const cv::Matx33d A(p[0], -q[0], across[0], p[1], -q[1], across[1], p[2], -q[2], across[2]);
    const cv::Vec3d x = A.solve(o, cv::DECOMP_LU);
    const double change = x[0] - distance_mm;
    out.mean_mm += change;
    out.largest_mm = std::max(out.largest_mm, std::abs(change));
    out.row_px += x[2] / x[0] * b1.v[0];
    ++n;
  }
  if (n) out.mean_mm /= n, out.row_px /= n;
  return out;
}

}  // namespace einstar
