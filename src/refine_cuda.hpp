// Interface to the CUDA refinement (refine_cuda.cu); free of both OpenCV and
// CUDA types (internal).
#pragma once

#include "refine_match.hpp"

namespace einstar::detail {

// refine_match for every pixel of disp, into out (out_step elements per row),
// -infinity where it fails. Throws std::runtime_error on CUDA errors.
void cuda_refine_run(const ImageView<std::uint8_t>& left, const ImageView<std::uint8_t>& right,
                     const ImageView<float>& disp, const RefineConfig& config, float* out, int out_step);

}  // namespace einstar::detail
