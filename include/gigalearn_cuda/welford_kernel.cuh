#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace gigalearn_cuda {

void launch_scalar_welford_update(
    const float* d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_batched_welford_update(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_batched_welford_normalize(
    const float* d_in,
    float* d_out,
    int64_t num_rows,
    int64_t dim,
    int64_t count,
    const double* d_mean,
    const double* d_m2,
    float min_std,
    float max_mean_range,
    cudaStream_t stream);

} // namespace gigalearn_cuda
