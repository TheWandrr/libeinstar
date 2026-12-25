#include "refine.hpp"

#include <limits>
#include <stdexcept>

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
  cv::parallel_for_({0, disp.rows}, [&](const cv::Range& range) {
    for (int v = range.start; v < range.end; ++v) {
      float* out = disp.ptr<float>(v);
      for (int u = 0; u < disp.cols; ++u)
        if (!refine_match(l, r, s, config, u, v, out[u])) out[u] = -std::numeric_limits<float>::infinity();
    }
  });
}

}  // namespace einstar::detail
