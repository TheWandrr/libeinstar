// How the scanner's infrared light falls on the scene: where it is too bright
// or too dark to find depth.
#pragma once

#include <opencv2/core.hpp>

namespace einstar {

struct LightView {
  // A quarter of the image's size, BGR: the infrared image in grey, red where
  // it is too bright, blue where it is too dark.
  cv::Mat picture;
  double too_bright = 0, too_dark = 0;  // share of the picture
};

// `ir`: 8-bit image of an infrared camera. Measured on a still scene taken
// with several exposures: with less than 30% of a neighbourhood saturated
// depth is found as often as anywhere, with 80% never; where the brightest
// speckle stays below 30 of 255 (the dark level is about 10), hardly ever.
LightView light_view(const cv::Mat& ir);

}  // namespace einstar
