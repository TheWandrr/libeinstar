#include "opening.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace einstar::detail {
namespace {

struct Least {
  static constexpr std::uint8_t kNone = 255;  // of no pixels, as outside the image
  static std::uint8_t of(std::uint8_t a, std::uint8_t b) { return std::min(a, b); }
};
struct Greatest {
  static constexpr std::uint8_t kNone = 0;
  static std::uint8_t of(std::uint8_t a, std::uint8_t b) { return std::max(a, b); }
};

// The least or greatest pixel under the ellipse around each pixel. half[i] is
// the half width of the ellipse's row i above or below its middle.
template <class Op>
cv::Mat extreme(const cv::Mat& img, const std::vector<int>& half) {
  // In local constants: the compiler vectorizes the loops only if it is sure
  // that writing pixels does not change them.
  const int reach = static_cast<int>(half.size()) - 1, cols = img.cols, width = cols + 2 * reach;
  cv::Mat out(img.size(), CV_8U, cv::Scalar(Op::kNone));
  // runs[k][x]: of the 2^k pixels from x on, in the row with `reach` columns
  // added on both sides. Two of them make up a run of any length.
  std::vector<std::vector<std::uint8_t>> runs(1, std::vector<std::uint8_t>(width, Op::kNone));
  while ((2 << (runs.size() - 1)) <= 2 * reach + 1) runs.push_back(runs[0]);
  for (int y = 0; y < img.rows; ++y) {
    std::copy_n(img.ptr<std::uint8_t>(y), cols, runs[0].begin() + reach);
    for (std::size_t k = 1; k < runs.size(); ++k) {
      const int step = 1 << (k - 1), end = width - 2 * step;
      const std::uint8_t* from = runs[k - 1].data();
      std::uint8_t* to = runs[k].data();
      for (int x = 0; x <= end; ++x) to[x] = Op::of(from[x], from[x + step]);
    }
    for (int i = 0; i <= reach; ++i) {
      std::size_t k = 0;
      while ((2 << k) <= 2 * half[i] + 1) ++k;
      const std::uint8_t* a = runs[k].data() + reach - half[i];
      const std::uint8_t* b = runs[k].data() + reach + half[i] + 1 - (std::ptrdiff_t{1} << k);
      for (const int row : {y - i, y + i}) {
        if (row < 0 || row >= img.rows) continue;
        std::uint8_t* to = out.ptr<std::uint8_t>(row);
        for (int x = 0; x < cols; ++x) to[x] = Op::of(to[x], Op::of(a[x], b[x]));
      }
    }
  }
  return out;
}

}  // namespace

cv::Mat open_ellipse(const cv::Mat& img, int size) {
  CV_Assert(img.type() == CV_8UC1 && size > 0 && size % 2 == 1);
  const cv::Mat ellipse = cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size});
  std::vector<int> half;
  for (int i = size / 2; i < size; ++i) half.push_back((cv::countNonZero(ellipse.row(i)) - 1) / 2);
  return extreme<Greatest>(extreme<Least>(img, half), half);
}

}  // namespace einstar::detail
