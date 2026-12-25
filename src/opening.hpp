// Morphological opening with an ellipse, for StereoDepth::markers_in_color.
#pragma once
#include <opencv2/core.hpp>

namespace einstar::detail {

// The same as cv::morphologyEx(img, out, cv::MORPH_OPEN, ellipse), where
// ellipse is cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}), for
// CV_8UC1 images and odd sizes. (Of an image cut out of a larger one, OpenCV
// also uses the pixels around it; this does not.) OpenCV looks at every pixel of the ellipse
// (~2000 for size 51); this looks at two per row of it.
cv::Mat open_ellipse(const cv::Mat& img, int size);

}  // namespace einstar::detail
