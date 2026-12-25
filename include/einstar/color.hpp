// Natural colours from the colour camera. Its images are what the sensor
// measured: they have a dark level, look green, since the sensor is less
// sensitive to red and blue, and are dark on a screen.
#pragma once

#include <opencv2/core.hpp>

#include <optional>
#include <string>

namespace einstar {

// All in the order red, green, blue; 1 = the brightest a pixel can be.
struct ColorCorrection {
  cv::Vec3d dark{0.0457, 0.0457, 0.0457};  // what a black image measures
  cv::Vec3d gain{1.8, 1, 1.6};             // white balance: these make white things grey
  // Purer colours, after the white balance. Not known without a colour chart
  // or EXStar's files, then colours are a little pale.
  cv::Matx33d matrix = cv::Matx33d::eye();
  cv::Vec3d offset{0, 0, 0};

  // Camera image (BGR, 8 bit, or float from 0 to 255) -> sRGB, as BGR, 8 bit.
  cv::Mat apply(const cv::Mat& bgr) const;
};

// The colour correction that belongs to a calibration: for EXStar's directory
// its ParaCCM_0.txt and ParaDark_0.txt, for a file the one next to it with
// the extension .colour (einstar-calibrate --white writes it). Without them,
// or if they make no sense, nothing.
std::optional<ColorCorrection> load_color_correction(const std::string& calibration);
std::string color_correction_path(const std::string& calibration);
bool save_color_correction(const std::string& path, const ColorCorrection& c);

// White balance by a plain white surface in the middle of the image, such as
// the back of SHINING's calibration board.
enum class WhiteCheck { Ok, TooDark, TooBright, NotPlain };
struct WhitePatch {
  WhiteCheck check = WhiteCheck::TooDark;
  cv::Vec3d rgb;  // mean over the middle, 0 to 255
};
cv::Rect white_area(cv::Size image);
WhitePatch white_patch(const cv::Mat& raw_bayer);
// Gains from the same surface with the scanner's white light on and off: the
// difference has neither the light of the room nor the dark level. Nothing if
// the scanner's light made no difference, or if the surface can't be white.
std::optional<cv::Vec3d> white_gain(const cv::Vec3d& lit, const cv::Vec3d& unlit);

}  // namespace einstar
