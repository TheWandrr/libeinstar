// refine_match for every pixel, on NVIDIA GPUs. Compiled without fused
// multiply-adds, so the arithmetic is the CPU's and so is the result.
#include <cuda_runtime.h>

#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

#include "refine_cuda.hpp"

namespace einstar::detail {
namespace {

__global__ void refine_kernel(ImageView<std::uint8_t> left, ImageView<std::uint8_t> right, ImageView<float> disp,
                              RefinedMatch* out, RefineConfig config) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x, v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= disp.cols || v >= disp.rows) return;
  RefinedMatch refined;
  if (!refine_match(left, right, disp, config, u, v, refined)) refined = {-INFINITY, 0, 0, 0};
  out[static_cast<size_t>(v) * disp.cols + u] = refined;
}

__global__ void pick_kernel(ImageView<RefinedMatch> matches, ImageView<RefinedMatch> smaller, float* out, RefineConfig config) {
  const int u = blockIdx.x * blockDim.x + threadIdx.x, v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= matches.cols || v >= matches.rows) return;
  out[static_cast<size_t>(v) * matches.cols + u] = config.sharp_edges ? best_around(matches, smaller, config, u, v) : matches.row(v)[u].disparity;
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("einstar CUDA refinement: ") + what + ": " + cudaGetErrorString(e));
}

// Grow-only device copy of an image, tightly packed. Kept for the life of
// the process: freeing it from a static destructor could run after the CUDA
// runtime's own shutdown.
template <class T>
struct DeviceImage {
  T* data = nullptr;
  size_t size = 0;

  ImageView<T> resize(int cols, int rows) {
    const size_t n = static_cast<size_t>(cols) * rows;
    if (n > size) {
      if (data) cudaFree(data);
      data = nullptr, size = 0;
      check(cudaMalloc(&data, n * sizeof(T)), "allocation");
      size = n;
    }
    return {data, cols, cols, rows};
  }
  ImageView<T> upload(const ImageView<T>& image) {
    const ImageView<T> view = resize(image.cols, image.rows);
    check(cudaMemcpy2D(data, image.cols * sizeof(T), image.data, image.step * sizeof(T), image.cols * sizeof(T),
                       image.rows, cudaMemcpyHostToDevice),
          "upload");
    return view;
  }
};

}  // namespace

void cuda_refine_run(const ImageView<std::uint8_t>& left, const ImageView<std::uint8_t>& right,
                     const ImageView<float>& disp, const RefineConfig& config, float* out, int out_step) {
  static std::mutex mutex;
  static DeviceImage<std::uint8_t> l, r;
  static DeviceImage<float> start, result;
  static DeviceImage<RefinedMatch> matches, small;
  std::lock_guard<std::mutex> lock(mutex);
  cudaGetLastError();  // forget errors of other CUDA users
  const auto lv = l.upload(left);
  const auto rv = r.upload(right);
  const auto sv = start.upload(disp);
  result.resize(disp.cols, disp.rows);
  const auto mv = matches.resize(disp.cols, disp.rows);
  const dim3 block(16, 8), grid((disp.cols + 15) / 16, (disp.rows + 7) / 8);
  refine_kernel<<<grid, block>>>(lv, rv, sv, matches.data, config);
  auto small_view = mv;
  if (config.sharp_edges) {
    small_view = small.resize(disp.cols, disp.rows);
    refine_kernel<<<grid, block>>>(lv, rv, sv, small.data, smaller_windows(config));
  }
  pick_kernel<<<grid, block>>>(mv, small_view, result.data, config);
  check(cudaGetLastError(), "launch");
  check(cudaMemcpy2D(out, out_step * sizeof(float), result.data, disp.cols * sizeof(float), disp.cols * sizeof(float),
                     disp.rows, cudaMemcpyDeviceToHost),
        "refinement");
}

}  // namespace einstar::detail
