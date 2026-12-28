#include "lone_spots.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>  // cv::DIST_L2 in OpenCV 5
#include <opencv2/imgproc.hpp>

namespace einstar::detail {

namespace {

constexpr int kHalf = 26, kSide = 2 * kHalf + 1;  // of the part of the image looked at around a spot
constexpr int kRimPx = 4;      // around a spot, still lit by it
constexpr int kDarkPx = 9;     // further out, where nothing bright may be
constexpr float kDark = 0.4f;  // of the spot's brightness: brighter than this is bright

// Value of the sorted elements at the given share of their number.
float at_share(std::vector<uchar>& v, double share) {
  const auto k = v.begin() + static_cast<std::ptrdiff_t>(share * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), k, v.end());
  return *k;
}

bool measure(const cv::Mat& part, int least, Spot& out) {
  std::vector<uchar> values;
  values.reserve(kSide * kSide);
  for (int y = 0; y < kSide; ++y) values.insert(values.end(), part.ptr(y), part.ptr(y) + kSide);
  const float around = at_share(values, 0.5), above = part.at<uchar>(kHalf, kHalf) - around;
  if (above < static_cast<float>(least)) return false;

  // What is joined to the middle and at least half as bright.
  cv::Mat lit = part > around + above / 2;
  cv::Rect box;
  cv::floodFill(lit, {kHalf, kHalf}, 128, &box, 0, 0, 4);
  if (box.x <= kRimPx || box.y <= kRimPx || box.br().x >= kSide - kRimPx || box.br().y >= kSide - kRimPx) return false;
  cv::Mat away;
  cv::distanceTransform(lit != 128, away, cv::DIST_L2, 3);

  double n = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, w = 0, wx = 0, wy = 0;
  values.clear();
  for (int y = 0; y < kSide; ++y)
    for (int x = 0; x < kSide; ++x) {
      const float d = away.at<float>(y, x);
      if (d == 0) n += 1, sx += x, sy += y, sxx += x * x, syy += y * y, sxy += x * y;
      if (d <= kRimPx) {
        const double k = std::max(0.f, part.at<uchar>(y, x) - around - 0.15f * above);
        w += k, wx += k * x, wy += k * y;
      } else if (d <= kRimPx + kDarkPx) {
        values.push_back(part.at<uchar>(y, x));
      }
    }
  if (n < 5 || w <= 0 || values.empty() || at_share(values, 0.98) - around > kDark * above) return false;

  // Axes of the ellipse with the same moments.
  const double xx = sxx / n - sx * sx / (n * n), yy = syy / n - sy * sy / (n * n), xy = sxy / n - sx * sy / (n * n);
  const double mean = (xx + yy) / 2, off = std::hypot((xx - yy) / 2, xy);
  const double narrow = 4 * std::sqrt(std::max(mean - off, 0.05)), wide = 4 * std::sqrt(std::max(mean + off, 0.05));
  if (wide > 34 || wide > 5 * narrow || n < 0.7 * CV_PI * narrow * wide / 4) return false;
  out = {{static_cast<float>(wx / w), static_cast<float>(wy / w)}, static_cast<float>(narrow), static_cast<float>(wide), above};
  return true;
}

}  // namespace

std::vector<Spot> lone_spots(const cv::Mat& img, int least) {
  CV_Assert(img.type() == CV_8UC1);
  std::vector<Spot> out;
  if (img.cols < kSide || img.rows < kSide) return out;
  cv::Mat smooth, highest, mean, low;
  cv::GaussianBlur(img, smooth, {}, 1.2);
  cv::dilate(smooth, highest, cv::Mat::ones(17, 17, CV_8U));
  cv::blur(img, mean, {41, 41});
  cv::blur(img, low, {5, 5});
  cv::erode(low, low, cv::Mat::ones(41, 41, CV_8U));
  for (int y = kHalf; y < img.rows - kHalf; ++y) {
    const uchar *s = smooth.ptr(y), *h = highest.ptr(y), *m = mean.ptr(y), *l = low.ptr(y);
    for (int x = kHalf; x < img.cols - kHalf; ++x) {
      // Most of the speckle is out here: around it much is bright.
      if (s[x] != h[x] || s[x] - l[x] < least || m[x] - l[x] >= 0.16f * static_cast<float>(s[x] - l[x])) continue;
      Spot spot;
      if (!measure(smooth(cv::Rect(x - kHalf, y - kHalf, kSide, kSide)), least, spot)) continue;
      spot.at += cv::Point2f(static_cast<float>(x - kHalf), static_cast<float>(y - kHalf));
      const auto same = [&](const Spot& o) { return cv::norm(o.at - spot.at) < 4; };  // several pixels as bright
      if (std::none_of(out.begin(), out.end(), same)) out.push_back(spot);
    }
  }
  return out;
}

}  // namespace einstar::detail
