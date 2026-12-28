// The dot board: finding it in images, and calibrating from views of it.
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "einstar/board.hpp"

using namespace einstar;

namespace {

int failures = 0;
void check(bool ok, const char* what, double value) {
  std::printf("%s %s (%.4g)\n", ok ? "PASS" : "FAIL", what, value);
  if (!ok) ++failures;
}

struct View {
  cv::Vec3d r, t;  // board to left IR camera
};

CameraCalibration camera(double f, double cx, double cy, const cv::Vec3d& r, const cv::Vec3d& t) {
  CameraCalibration c;
  c.intrinsics = {f, f, cx, cy, {-0.16, 0.18, 0.0005, -0.0003, 0.005, 0}};
  cv::Matx33d R;
  cv::Rodrigues(r, R);
  std::copy_n(R.val, 9, c.world_to_camera.R.begin());
  std::copy_n(t.val, 3, c.world_to_camera.T.begin());
  return c;
}

// Like the scanner: 160 mm between the IR cameras, turned in by 22 degrees.
CameraModel scanner() {
  CameraModel m;
  m.cameras[kColorCamera] = camera(1149, 639, 514, {0, 0.298, 0}, {-122, 0, 12.7});
  m.cameras[kIrLeftCamera] = camera(1164, 640, 540, {0, 0, 0}, {0, 0, 0});
  m.cameras[kIrRightCamera] = camera(1161, 642, 499, {-0.004, 0.386, -0.001}, {-157, -0.3, 30.7});
  return m;
}

std::vector<cv::Point2d> project(const std::vector<cv::Point3d>& p, const View& v, const CameraModel& m, unsigned c) {
  const Pose q = m.relative(kIrLeftCamera, c);
  cv::Vec3d r, t(q.T[0], q.T[1], q.T[2]), r2, t2;
  cv::Rodrigues(cv::Matx33d(q.R.data()), r);
  cv::composeRT(v.r, v.t, r, t, r2, t2);
  const CameraIntrinsics& k = m.cameras[c].intrinsics;
  std::vector<cv::Point2d> out;
  cv::projectPoints(p, r2, t2, cv::Matx33d(k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1),
                    std::vector<double>(k.distortion.begin(), k.distortion.begin() + 5), out);
  return out;
}

// The board's middle on the scanner's axis at `z` mm, tilted (deg).
View view(double z, double tilt_x, double tilt_y, double turn) {
  const auto rotation = [](double x, double y, double a) {
    cv::Matx33d R;
    cv::Rodrigues(cv::Vec3d(x, y, a), R);
    return R;
  };
  const double k = CV_PI / 180;
  const cv::Matx33d R = rotation(0, -11 * k, 0) * rotation(tilt_x * k, 0, 0) * rotation(0, tilt_y * k, 0) * rotation(0, 0, turn * k);
  const cv::Vec3d middle(80 * std::cos(11 * k) + z * std::sin(11 * k) - 15, 0, z * std::cos(11 * k));
  View v;
  cv::Rodrigues(R, v.r);
  v.t = middle - R * cv::Vec3d(56, 98, 0);
  return v;
}

// White dots in dark rings on a grey panel, drawn 4 times finer.
cv::Mat draw(const View& v, const CameraModel& m, unsigned c) {
  constexpr int kFine = 4;
  cv::Mat fine(1024 * kFine, 1280 * kFine, CV_8UC1, cv::Scalar(12));
  const auto fill = [&](const std::vector<cv::Point3d>& p, int grey) {
    std::vector<cv::Point> q;
    for (const auto& i : project(p, v, m, c)) q.emplace_back(cvRound((i.x + 0.5) * kFine * 16 - 8), cvRound((i.y + 0.5) * kFine * 16 - 8));
    cv::fillPoly(fine, std::vector<std::vector<cv::Point>>{q}, cv::Scalar(grey), cv::LINE_8, 4);
  };
  fill({{-25, -25, 0}, {137, -25, 0}, {137, 221, 0}, {-25, 221, 0}}, 100);
  for (const double ring : {1.8, 1.0})
    for (int id = 0; id < kBoardDots; ++id) {
      const bool large = id == 13 || id == 23 || id == 28 || id == 40;
      std::vector<cv::Point3d> circle;
      for (int k = 0; k < 40; ++k)
        circle.push_back(board_point(id) + cv::Point3d(std::cos(k * CV_PI / 20), std::sin(k * CV_PI / 20), 0) * (ring * (large ? 4.0 : 2.0)));
      fill(circle, ring > 1 ? 30 : 240);
    }
  cv::Mat out;
  cv::resize(fine, out, {1280, 1024}, 0, 0, cv::INTER_AREA);
  return out;
}

void finds_the_board() {
  const CameraModel m = scanner();
  std::vector<cv::Point3d> dots;
  for (int id = 0; id < kBoardDots; ++id) dots.push_back(board_point(id));
  double worst = 0;
  int found = 0, visible = 0, wrong = 0;
  for (const View& v : {view(300, 0, 0, 0), view(420, 25, 0, 8), view(560, 0, -25, 180), view(380, -20, 10, -85)}) {
    const auto want = project(dots, v, m, kIrLeftCamera);
    for (const auto& p : want) visible += p.x > 20 && p.y > 20 && p.x < 1260 && p.y < 1004;
    for (const BoardDot& d : find_board(draw(v, m, kIrLeftCamera))) {
      const double off = cv::norm(d.center - want[static_cast<std::size_t>(d.id)]);
      ++found;
      if (off > 1) ++wrong;
      else worst = std::max(worst, off);
    }
  }
  check(visible > 140, "dots in 4 views", visible);
  check(found >= visible, "dots found", found);
  check(wrong == 0, "dots mistaken for others", wrong);
  check(worst < 0.15, "largest error of a dot's place, px", worst);
  cv::Mat mirrored;
  cv::flip(draw(view(300, 0, 0, 0), m, kIrLeftCamera), mirrored, 1);
  check(find_board(mirrored).empty(), "mirrored board is not taken for one", 0);
  check(find_board(cv::Mat(1024, 1280, CV_8UC1, cv::Scalar(90))).empty(), "nothing found on a blank image", 0);
}

void calibrates() {
  const CameraModel truth = scanner();
  std::mt19937 rng(5);
  // The same on every system, which std::normal_distribution is not; and one
  // number per statement, as the order within one is the compiler's choice.
  const auto noise = [&rng](double size) {
    const double a = (rng() + 0.5) / 4294967296.0;
    const double b = (rng() + 0.5) / 4294967296.0;
    return size * std::sqrt(-2 * std::log(a)) * std::cos(2 * CV_PI * b);
  };
  const auto shift = [&noise](double size) {
    const double x = noise(size);
    const double y = noise(size);
    return cv::Point2d(x, y);
  };
  // As printed: the dots are a little off the grid.
  std::vector<cv::Point3d> dots;
  for (int id = 0; id < kBoardDots; ++id) {
    const cv::Point2d off = shift(0.1);
    dots.push_back(board_point(id) + cv::Point3d(off.x, off.y, 0));
  }
  std::vector<BoardView> views;
  for (const double z : {240.0, 350.0, 500.0})
    for (const auto& tilt : {cv::Point2d(0, 0), {25, 0}, {-25, 0}, {0, 25}, {0, -25}}) {
      const cv::Point2d more = shift(1);
      const View v = view(z, tilt.x + more.x, tilt.y + more.y, noise(5));
      BoardView seen;
      for (unsigned c = 0; c < 3; ++c) {
        const auto p = project(dots, v, truth, c);
        for (int id = 0; id < kBoardDots; ++id) {
          const cv::Point2d q = p[static_cast<std::size_t>(id)] + shift(0.05);
          if (q.x > 10 && q.y > 10 && q.x < 1270 && q.y < 1014) seen[c].push_back({id, q, 0});
        }
      }
      views.push_back(seen);
    }
  // After a knock: the right camera has turned by 0.2 degrees both ways.
  CameraModel start = truth;
  start.cameras[kIrRightCamera] = camera(1161, 642, 499, {-0.0005, 0.3895, -0.001}, {-157, -0.3, 30.7});
  const DistanceChange before = distance_change(start, truth, 400);
  check(std::abs(before.mean_mm) > 2, "distance error at 400 mm before, mm", before.mean_mm);
  const auto r = calibrate_from_board(views, start);
  check(r.has_value(), "calibration found", 0);
  if (!r) return;
  const DistanceChange after = distance_change(r->model, truth, 400);
  check(std::abs(after.mean_mm) < 0.2, "distance error at 400 mm after, mm", after.mean_mm);
  check(after.largest_mm < 0.6, "largest in the view, mm", after.largest_mm);
  check(std::abs(after.row_px) < 0.03, "rows apart after, px", after.row_px);
  check(r->rms_px[kIrLeftCamera] < 0.08 && r->rms_px[kColorCamera] < 0.08, "misfit, px", r->rms_px[kIrLeftCamera]);
  const Pose color = r->model.relative(kIrLeftCamera, kColorCamera), want = truth.relative(kIrLeftCamera, kColorCamera);
  check(std::hypot(color.T[0] - want.T[0], color.T[1] - want.T[1]) < 0.3, "colour camera's place, mm", color.T[0] - want.T[0]);
  check(!calibrate_from_board({views.begin(), views.begin() + 5}, start), "5 views are refused", 5);
}

}  // namespace

int main() {
  finds_the_board();
  calibrates();
  return failures ? 1 : 0;
}
