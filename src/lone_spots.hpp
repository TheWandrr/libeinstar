// Bright spots with nothing bright around them, for StereoDepth::markers_in_color.
#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace einstar::detail {

struct Spot {
  cv::Point2f at;
  float narrow = 0, wide = 0;  // px, at half the brightness
  float above = 0;             // brighter than what is around it
};

// A retro-reflective marker seen at a shallow angle is a thin ellipse that may
// be faint, and as small as the dots of the laser speckle. But those have others
// next to them, and a marker is alone. least: how much brighter than its
// surroundings a spot must be (CV_8UC1 image).
std::vector<Spot> lone_spots(const cv::Mat& img, int least);

}  // namespace einstar::detail
