// Where the infrared light is too bright or too dark.
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdio>

#include "einstar/light.hpp"

namespace {

int failures = 0;
void check(bool ok, const char* what, double value = 0) {
  std::printf("%s %s (%.4g)\n", ok ? "PASS" : "FAIL", what, value);
  if (!ok) ++failures;
}

// Speckle: blurred dots on a dim ground, so bright in a part of the image.
cv::Mat speckle(double light) {
  cv::Mat dots(1024, 1280, CV_32F), out;
  cv::RNG rng(3);
  rng.fill(dots, cv::RNG::UNIFORM, 0, 1);
  dots = (dots > 0.93) / 255;
  dots.convertTo(dots, CV_32F);
  cv::GaussianBlur(dots, dots, {0, 0}, 1.5);
  cv::Mat(10 + light * (60 + 700 * dots)).convertTo(out, CV_8U);
  return out;
}

bool red(const cv::Vec3b& p) { return p[2] > 200 && p[0] < 100 && p[1] < 100; }
bool blue(const cv::Vec3b& p) { return p[0] > p[2] + 50; }

}  // namespace

int main() {
  cv::Mat ir = speckle(1);
  const cv::Rect hot(200, 100, 300, 300), cold(800, 500, 320, 400);
  speckle(6)(hot).copyTo(ir(hot));
  speckle(0.04)(cold).copyTo(ir(cold));
  const auto out = einstar::light_view(ir);
  const auto at = [&](int x, int y) { return out.picture.at<cv::Vec3b>(y / 4, x / 4); };
  check(out.picture.size() == cv::Size(320, 256), "a small picture", out.picture.cols);
  check(red(at(350, 250)) && !blue(at(350, 250)), "red where the speckle is saturated");
  check(blue(at(960, 700)) && !red(at(960, 700)), "blue where there is hardly any light");
  check(!red(at(600, 800)) && !blue(at(600, 800)), "grey where it is right");
  const double a = static_cast<double>(hot.area()) / ir.total(), b = static_cast<double>(cold.area()) / ir.total();
  check(std::abs(out.too_bright - a) < 0.01 && std::abs(out.too_dark - b) < 0.02, "says how much, of 1", out.too_bright);
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 50; ++i) einstar::light_view(ir);
  std::printf("%.2f ms per image\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 50);
  return failures ? 1 : 0;
}
