// How far measured surface goes past its edge: a speckled board in front of
// something dark that shows no speckle, with DepthParams::sharp_edges and without.
// And how much the edge between two faces is rounded off.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <vector>

#include "einstar/depth.hpp"

using namespace einstar;

namespace {

constexpr int W = 1280, H = 1024;
constexpr double F = 1150, CX = 640, CY = 512, kBaseline = 90, kZ = 300;
const cv::Rect2d kBoard(-60, -70, 95, 130);  // mm

CameraCalibration ideal_camera(double tx) {
  CameraCalibration c;
  c.intrinsics = {F, F, CX, CY, {}};
  c.world_to_camera.R = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  c.world_to_camera.T = {tx, 0, 0};
  return c;
}

// texture: 10 texels per mm, its middle at the world's.
cv::Mat render(const cv::Mat& texture, double tx, cv::RNG& rng) {
  constexpr int kFine = 3;
  cv::Mat mapx(H * kFine, W * kFine, CV_32F), mapy(mapx.size(), CV_32F), fine, img, noise(H, W, CV_16S), sum;
  for (int v = 0; v < mapx.rows; ++v)
    for (int u = 0; u < mapx.cols; ++u) {
      const double x = ((u + 0.5) / kFine - 0.5 - CX) / F * kZ - tx, y = ((v + 0.5) / kFine - 0.5 - CY) / F * kZ;
      const bool on = kBoard.contains(cv::Point2d(x, y));
      mapx.at<float>(v, u) = on ? static_cast<float>(x * 10 + texture.cols / 2.0) : -100;
      mapy.at<float>(v, u) = on ? static_cast<float>(y * 10 + texture.rows / 2.0) : -100;
    }
  cv::remap(texture, fine, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(8));
  cv::resize(fine, img, {W, H}, 0, 0, cv::INTER_AREA);
  rng.fill(noise, cv::RNG::NORMAL, 0, 1.5);
  cv::add(img, noise, sum, cv::noArray(), CV_8U);
  return sum;
}

// Two faces that meet in a vertical edge at x = 0, 90 degrees apart, nearest there.
// A point on them is s from the edge along its face, left or right.
cv::Mat render_faces(const cv::Mat& texture, double tx, cv::RNG& rng) {
  constexpr int kFine = 3;
  cv::Mat mapx(H * kFine, W * kFine, CV_32F), mapy(mapx.size(), CV_32F), fine, img, noise(H, W, CV_16S), sum;
  for (int v = 0; v < mapx.rows; ++v)
    for (int u = 0; u < mapx.cols; ++u) {
      const double a = ((u + 0.5) / kFine - 0.5 - CX) / F, b = ((v + 0.5) / kFine - 0.5 - CY) / F;
      // x = a z - tx, and z = kZ + |x|.
      double z = (kZ - tx) / (1 - a);
      if (a * z - tx < 0) z = (kZ + tx) / (1 + a);
      const double x = a * z - tx, y = b * z;
      mapx.at<float>(v, u) = static_cast<float>(x * std::sqrt(2.) * 10 + texture.cols / 2.0);
      mapy.at<float>(v, u) = static_cast<float>(y * 10 + texture.rows / 2.0);
    }
  cv::remap(texture, fine, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(8));
  cv::resize(fine, img, {W, H}, 0, 0, cv::INTER_AREA);
  rng.fill(noise, cv::RNG::NORMAL, 0, 1.5);
  cv::add(img, noise, sum, cv::noArray(), CV_8U);
  return sum;
}

}  // namespace

int main() {
  cv::RNG rng(5);
  cv::Mat texture(2000, 2000, CV_8U, cv::Scalar(30));
  for (int i = 0; i < 40000; ++i)  // dots of 0.8 mm, about 3 px
    cv::circle(texture, {rng.uniform(0, 2000), rng.uniform(0, 2000)}, 4, cv::Scalar(rng.uniform(90, 250)), cv::FILLED);
  cv::GaussianBlur(texture, texture, {}, 1.5);
  CameraModel m;
  m.cameras[kColorCamera] = ideal_camera(0);
  m.cameras[kIrLeftCamera] = ideal_camera(0);
  m.cameras[kIrRightCamera] = ideal_camera(-kBaseline);
  const cv::Mat left = render(texture, 0, rng), right = render(texture, -kBaseline, rng);

  int failures = 0;
  double plain = 0;
  cv::Mat on_cpu;
  std::vector<MatchBackend> backends = {MatchBackend::Cpu};
  if (backend_available(MatchBackend::CudaSgbm)) backends.push_back(MatchBackend::CudaSgbm);
  for (const auto backend : backends)
    for (const bool sharp : {false, true}) {
      DepthParams p;
      p.min_depth_mm = 170, p.max_depth_mm = 600, p.refine = true, p.sharp_edges = sharp, p.backend = backend;
      const StereoDepth sd(m, {W, H}, p);
      const cv::Mat depth = sd.depth_in_color(left, right);
      const double fx = sd.color_K().at<double>(0, 0), cx = sd.color_K().at<double>(0, 2);
      const double fy = sd.color_K().at<double>(1, 1), cy = sd.color_K().at<double>(1, 2);
      const auto col = [&](double x) { return x / kZ * fx + cx; };
      const auto row = [&](double y) { return y / kZ * fy + cy; };
      // The mean over the rows or columns away from the corners, on all four sides.
      double past = 0;
      int n = 0;
      const auto measure = [&](bool across, double edge, int way) {
        const int from = static_cast<int>(across ? row(kBoard.y + 10) : col(kBoard.x + 10));
        const int to = static_cast<int>(across ? row(kBoard.br().y - 10) : col(kBoard.br().x - 10));
        for (int k = from; k < to; ++k)
          for (int s = 20; s > -20; --s) {
            const int at = static_cast<int>(std::lround(edge)) + way * s;
            if ((across ? depth.at<float>(k, at) : depth.at<float>(at, k)) > 0) {
              past += way * (at - edge) + 0.5, ++n;
              break;
            }
          }
      };
      measure(true, col(kBoard.x), -1), measure(true, col(kBoard.br().x), 1);
      measure(false, row(kBoard.y), -1), measure(false, row(kBoard.br().y), 1);
      past /= std::max(n, 1);
      const cv::Rect inside(cv::Point(static_cast<int>(col(kBoard.x)) + 8, static_cast<int>(row(kBoard.y)) + 8),
                            cv::Point(static_cast<int>(col(kBoard.br().x)) - 8, static_cast<int>(row(kBoard.br().y)) - 8));
      const double covered = cv::countNonZero(depth(inside)) / static_cast<double>(inside.area());
      std::printf("%s, sharp_edges %s: %.2f px past the edge, %.1f%% of the board covered\n", to_string(backend),
                  sharp ? "on" : "off", past, 100 * covered);
      if (!sharp) plain = past;
      if (covered < (sharp ? 0.97 : 0.98)) std::printf("FAIL: gaps\n"), ++failures;
      if (sharp && past > plain - 1) std::printf("FAIL: want 1 px less than without\n"), ++failures;
      if (sharp && backend == MatchBackend::Cpu) on_cpu = depth;
      if (sharp && backend != MatchBackend::Cpu && cv::countNonZero(depth != on_cpu)) std::printf("FAIL: differs from the CPU\n"), ++failures;
    }

  const cv::Mat left_faces = render_faces(texture, 0, rng), right_faces = render_faces(texture, -kBaseline, rng);
  for (const auto backend : backends) {
    double off[2] = {}, flat[2] = {};
    for (const bool sharp : {false, true}) {
      DepthParams p;
      p.min_depth_mm = 170, p.max_depth_mm = 600, p.refine = true, p.sharp_edges = sharp, p.backend = backend;
      const StereoDepth sd(m, {W, H}, p);
      const cv::Mat depth = sd.depth_in_color(left_faces, right_faces);
      const double fx = sd.color_K().at<double>(0, 0), cx = sd.color_K().at<double>(0, 2);
      int n = 0, n_flat = 0;
      for (int v = depth.rows / 4; v < depth.rows * 3 / 4; ++v)
        for (int u = 0; u < depth.cols; ++u) {
          const double z = depth.at<float>(v, u), a = (u - cx) / fx, x = a * z;
          if (z <= 0 || std::abs(x) > 12) continue;
          const double true_z = kZ / (1 - std::abs(a));
          if (std::abs(x) < 1) off[sharp] += z - true_z, ++n;
          else if (std::abs(x) > 5) flat[sharp] += std::abs(z - true_z), ++n_flat;
        }
      off[sharp] /= std::max(n, 1), flat[sharp] /= std::max(n_flat, 1);
      std::printf("%s, sharp_edges %s: %.3f mm of the edge between two faces rounded off, %.3f mm off on them\n", to_string(backend),
                  sharp ? "on" : "off", off[sharp], flat[sharp]);
      if (n < 500 || n_flat < 5000) std::printf("FAIL: little depth at the edge\n"), ++failures;
      if (sharp && backend == MatchBackend::Cpu) on_cpu = depth;
      if (sharp && backend != MatchBackend::Cpu && cv::countNonZero(depth != on_cpu)) std::printf("FAIL: differs from the CPU\n"), ++failures;
    }
    if (!(off[1] < 0.7 * off[0])) std::printf("FAIL: want at least 30%% less rounded off\n"), ++failures;
  }
  std::printf(failures ? "FAIL\n" : "PASS\n");
  return failures ? 1 : 0;
}
