// open_ellipse() against OpenCV's opening with the same ellipse: every pixel
// must agree, at the image's borders and in images smaller than the ellipse too.
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cstdio>

#include "opening.hpp"

namespace {

// Noise with bright discs of many sizes, some cut off by the border.
cv::Mat scene(int cols, int rows, int seed) {
  cv::RNG rng(seed);
  cv::Mat img(rows, cols, CV_8U);
  rng.fill(img, cv::RNG::UNIFORM, 0, 120);
  for (int i = 0; i < 40; ++i)
    cv::circle(img, {rng.uniform(0, cols), rng.uniform(0, rows)}, rng.uniform(1, 40), cv::Scalar(rng.uniform(60, 256)), cv::FILLED);
  return img;
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main() {
  int failures = 0;
  const auto same = [&](const cv::Mat& img, int size) {
    cv::Mat want;
    auto t = std::chrono::steady_clock::now();
    cv::morphologyEx(img, want, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}), {-1, -1}, 1,
                     cv::BORDER_CONSTANT | cv::BORDER_ISOLATED);
    const double theirs = ms_since(t);
    t = std::chrono::steady_clock::now();
    const cv::Mat got = einstar::detail::open_ellipse(img, size);
    const double ours = ms_since(t);
    const int wrong = got.size() == want.size() && got.type() == want.type() ? cv::countNonZero(got != want) : -1;
    std::printf("%4d x %4d, ellipse %2d: %d pixels differ; %.1f ms, OpenCV %.1f ms\n", img.cols, img.rows, size, wrong, ours, theirs);
    if (wrong) ++failures, std::printf("FAIL\n");
  };
  for (int seed = 0; seed < 3; ++seed) same(scene(1280, 1024, seed), 51);
  for (const int size : {1, 3, 5, 7, 9, 15, 31, 33, 63}) same(scene(333, 217, size), size);
  same(scene(20, 100, 1), 51);
  same(scene(100, 20, 2), 51);
  same(scene(1, 1, 3), 51);
  same(scene(400, 300, 4)(cv::Rect(37, 21, 200, 150)), 51);  // not continuous in memory
  return failures ? 1 : 0;
}
