// Interface between the CUDA SGBM kernels (sgbm_cuda.cu) and their OpenCV
// wrapper (sgbm_cuda.cpp); free of both OpenCV and CUDA types (internal).
#pragma once

#include <cstdint>

namespace einstar::detail {

struct CudaSgbmParams {
  int width = 0, height = 0;  // of both images, tightly packed 8-bit
  int num_disparities = 16;
  int block_size = 5;
  int p1 = 0, p2 = 0;
  int uniqueness_ratio = 0;
};

bool cuda_device_present();
// OpenCV's 3-way SGBM result before its median and speckle filters, into
// out[width * height]. Throws std::runtime_error on CUDA errors. Not
// reentrant: the caller serialises calls.
void cuda_sgbm_run(const std::uint8_t* left, const std::uint8_t* right, const CudaSgbmParams& params,
                   std::int16_t* out);

}  // namespace einstar::detail
