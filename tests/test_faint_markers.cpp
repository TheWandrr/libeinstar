// Reflective markers seen from the side: bright in one infrared camera, faint
// and thin in the other, next to a surface full of laser speckle.
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "einstar/depth.hpp"

using namespace einstar;

namespace {

constexpr int W = 1280, H = 1024;
constexpr double F = 1150, CX = 640, CY = 512, kBaseline = 90;

CameraCalibration ideal_camera(double tx) {
  CameraCalibration c;
  c.intrinsics = {F, F, CX, CY, {}};
  c.world_to_camera.R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  c.world_to_camera.T = {tx, 0, 0};
  return c;
}

// The camera at world x = -tx: markers of 6 mm on a board that is seen at 30
// degrees, and a surface of speckle at 280 mm.
cv::Mat render(const std::vector<cv::Point3d>& markers, double tx, double brightness, double narrowing, cv::RNG& rng) {
  constexpr int kFine = 4;  // parts of a pixel
  cv::Mat fine(H * kFine, W * kFine, CV_8U, cv::Scalar(6));
  for (const auto& p : markers) {
    const double r = 3 * F / p.z * kFine;
    cv::ellipse(fine, cv::Point(cvRound(((p.x + tx) * F / p.z + CX) * kFine), cvRound((p.y * F / p.z + CY) * kFine)),
                cv::Size(cvRound(r), cvRound(r * 0.5 * narrowing)), 0, 0, 360, cv::Scalar(6 + brightness), cv::FILLED);
  }
  cv::Mat img, noise(H, W, CV_16S);
  cv::resize(fine, img, {W, H}, 0, 0, cv::INTER_AREA);
  cv::RNG same(7);  // both cameras see the same speckle
  for (int i = 0; i < 9000; ++i) {
    const double x = same.uniform(-60., 60.), y = same.uniform(-100., 0.), z = 280;
    cv::circle(img, cv::Point(cvRound((x + tx) * F / z + CX), cvRound(y * F / z + CY)), 2, cv::Scalar(same.uniform(60, 250)), cv::FILLED);
  }
  cv::GaussianBlur(img, img, {}, 0.8);
  rng.fill(noise, cv::RNG::NORMAL, 0, 1.5);
  cv::Mat sum;
  cv::add(img, noise, sum, cv::noArray(), CV_8U);
  return sum;
}

}  // namespace

int main() {
  CameraModel m;
  m.cameras[kIrLeftCamera] = ideal_camera(0);
  m.cameras[kIrRightCamera] = ideal_camera(-kBaseline);
  m.cameras[kColorCamera] = ideal_camera(-kBaseline / 2);
  std::vector<cv::Point3d> markers;
  for (int i = 0; i < 10; ++i) markers.emplace_back(-100 + 25 * i, 40 + 11 * (i * 3 % 10), 480 - 1.7 * 11 * (i * 3 % 10));

  int failures = 0;
  cv::RNG rng(3);
  for (const bool left_faint : {true, false}) {
    const cv::Mat left = render(markers, 0, left_faint ? 28 : 200, left_faint ? 0.7 : 1, rng);
    const cv::Mat right = render(markers, -kBaseline, left_faint ? 200 : 28, left_faint ? 1 : 0.7, rng);
    int wrong_before = 0;  // the made-up speckle has clumps that pass for markers seen well
    for (const bool faint : {false, true}) {
      DepthParams p;
      p.min_depth_mm = 170, p.max_depth_mm = 600, p.backend = MatchBackend::Cpu;
      p.faint_markers = faint;
      int right_ones = 0, wrong = 0;
      double worst = 0;
      for (const auto& q : StereoDepth(m, {W, H}, p).markers_in_color(left, right)) {
        double least = 1e9;
        for (const auto& k : markers) least = std::min(least, std::hypot(q.x - (k.x - kBaseline / 2), q.y - k.y, q.z - k.z));
        if (least < 4) ++right_ones, worst = std::max(worst, least);
        else ++wrong;
      }
      std::printf("%s camera sees them faintly, faint_markers %s: %d of %zu found, up to %.2f mm off, %d false\n",
                  left_faint ? "left" : "right", faint ? "on" : "off", right_ones, markers.size(), worst, wrong);
      if (!faint) wrong_before = wrong;
      if (faint ? right_ones < 9 || wrong > wrong_before : right_ones > 0) {
        std::printf("FAIL: want %s\n", faint ? "9 or more, and no more false ones" : "none, as before");
        ++failures;
      }
    }
  }
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
