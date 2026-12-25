#include "einstar/light.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>

namespace einstar {

LightView light_view(const cv::Mat& ir) {
  CV_Assert(ir.type() == CV_8UC1);
  constexpr int kStep = 4;
  constexpr double kSaturated = 250, kTooMany = 0.5, kFaint = 30;
  const cv::Size size(ir.cols / kStep, ir.rows / kStep);
  const cv::Mat around = cv::getStructuringElement(cv::MORPH_RECT, {5, 5});  // 20 px, a few speckle dots
  cv::Mat grey, saturated, peak;
  cv::resize(ir, grey, size, 0, 0, cv::INTER_AREA);
  cv::threshold(ir, saturated, kSaturated - 1, 255, cv::THRESH_BINARY);
  cv::resize(saturated, saturated, size, 0, 0, cv::INTER_AREA);
  cv::blur(saturated, saturated, around.size());
  cv::dilate(ir, peak, cv::getStructuringElement(cv::MORPH_RECT, {kStep, kStep}));
  cv::resize(peak, peak, size, 0, 0, cv::INTER_NEAREST);
  cv::dilate(peak, peak, around);
  const cv::Mat bright = saturated > 255 * kTooMany, dark = peak < kFaint;

  static const cv::Mat brighter = [] {  // for a screen
    cv::Mat t(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) t.at<std::uint8_t>(i) = cv::saturate_cast<std::uint8_t>(255 * std::pow(i / 255., 1 / 2.2));
    return t;
  }();
  LightView out;
  cv::LUT(grey, brighter, grey);
  cv::cvtColor(grey, out.picture, cv::COLOR_GRAY2BGR);
  out.picture.setTo(cv::Scalar(40, 40, 255), bright);
  cv::add(out.picture, cv::Scalar(70, 15, 0), out.picture, dark);
  const double all = static_cast<double>(out.picture.total());
  out.too_bright = cv::countNonZero(bright) / all;
  out.too_dark = cv::countNonZero(dark) / all;
  return out;
}

}  // namespace einstar
