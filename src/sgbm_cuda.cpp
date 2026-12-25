// OpenCV side of the CUDA SGBM (see sgbm_cuda.cu).
#include "sgbm_cuda.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include "sgbm.hpp"

namespace einstar::detail {

bool sgbm_cuda_available() {
  static const bool available = cuda_device_present();
  return available;
}

cv::Mat sgbm_cuda_raw(const cv::Mat& left, const cv::Mat& right, const SgbmConfig& c) {
  CV_Assert(left.type() == CV_8UC1 && right.type() == CV_8UC1 && left.size() == right.size());
  if (!sgbm_cuda_available()) throw std::runtime_error("einstar CUDA SGBM: no CUDA device");
  if (!sgbm_cuda_supports(c)) throw std::invalid_argument("einstar CUDA SGBM: unsupported configuration");
  if (left.cols <= c.num_disparities)
    throw std::invalid_argument("einstar CUDA SGBM: image narrower than the disparity range");
  const cv::Mat l = left.isContinuous() ? left : left.clone();
  const cv::Mat r = right.isContinuous() ? right : right.clone();
  CudaSgbmParams p;
  p.width = l.cols;
  p.height = l.rows;
  p.num_disparities = c.num_disparities;
  p.block_size = c.block_size;
  // OpenCV's handling of unset parameters.
  p.p1 = c.p1 > 0 ? c.p1 : 2;
  p.p2 = std::max(c.p2 > 0 ? c.p2 : 5, p.p1 + 1);
  p.uniqueness_ratio = c.uniqueness_ratio >= 0 ? c.uniqueness_ratio : 10;
  cv::Mat out(l.size(), CV_16S);
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  cuda_sgbm_run(l.data, r.data, p, out.ptr<std::int16_t>());
  return out;
}

cv::Mat sgbm_cuda(const cv::Mat& left, const cv::Mat& right, const SgbmConfig& c) {
  cv::Mat d = sgbm_cuda_raw(left, right, c);
  sgbm_postprocess(d, c);
  return d;
}

}  // namespace einstar::detail
