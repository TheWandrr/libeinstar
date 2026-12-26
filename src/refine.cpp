#include "refine.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

#ifdef EINSTAR_WITH_CUDA
#include "refine_cuda.hpp"
#endif

namespace einstar::detail {

void refine_disparity(const cv::Mat& left, const cv::Mat& right, cv::Mat& disp, const RefineConfig& config,
                      bool gpu) {
  CV_Assert(left.type() == CV_8U && right.type() == CV_8U && disp.type() == CV_32F);
  const cv::Mat start = disp.clone();
  const ImageView<std::uint8_t> l{left.data, static_cast<int>(left.step1()), left.cols, left.rows};
  const ImageView<std::uint8_t> r{right.data, static_cast<int>(right.step1()), right.cols, right.rows};
  const ImageView<float> s{start.ptr<float>(), static_cast<int>(start.step1()), start.cols, start.rows};
  if (gpu) {
#ifdef EINSTAR_WITH_CUDA
    cuda_refine_run(l, r, s, config, disp.ptr<float>(), static_cast<int>(disp.step1()));
    return;
#else
    throw std::runtime_error("einstar: built without CUDA");
#endif
  }
  std::vector<RefinedMatch> matches[2];
  const auto match = [&](std::vector<RefinedMatch>& out, const RefineConfig& with) {
    out.resize(static_cast<std::size_t>(disp.cols) * disp.rows);
    cv::parallel_for_({0, disp.rows}, [&](const cv::Range& range) {
      for (int v = range.start; v < range.end; ++v)
        for (int u = 0; u < disp.cols; ++u) {
          RefinedMatch& m = out[static_cast<std::size_t>(v) * disp.cols + u];
          if (!refine_match(l, r, s, with, u, v, m)) m = {-std::numeric_limits<float>::infinity(), 0, 0, 0};
        }
    });
    return ImageView<RefinedMatch>{out.data(), disp.cols, disp.cols, disp.rows};
  };
  const auto full = match(matches[0], config);
  const auto smaller = config.sharp_edges ? match(matches[1], smaller_windows(config)) : full;
  cv::parallel_for_({0, disp.rows}, [&](const cv::Range& range) {
    for (int v = range.start; v < range.end; ++v)
      for (int u = 0; u < disp.cols; ++u)
        disp.at<float>(v, u) = config.sharp_edges ? best_around(full, smaller, config, u, v) : full.row(v)[u].disparity;
  });
}

}  // namespace einstar::detail
