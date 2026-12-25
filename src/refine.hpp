// Sub-pixel refinement of block matching results (internal).
#pragma once

#include <opencv2/core.hpp>

#include "refine_match.hpp"

namespace einstar::detail {

// Refines disparity `disp` (CV_32F, u - ur in its own pixels; invalid is
// -infinity) in place on full-resolution rectified images (CV_8U). Matches
// that do not fit there become invalid.
void refine_disparity(const cv::Mat& left, const cv::Mat& right, cv::Mat& disp, const RefineConfig& config);

}  // namespace einstar::detail
