#include "gigalearn_cuda/welford_kernel.cuh"
#include "gigalearn_cuda/common.cuh"

#include <math.h>
#include <stdexcept>

namespace gigalearn_cuda {
namespace {

__device__ __forceinline__ void chan_merge(
    int64_t& n_a,
    double& mean_a,
    double& m2_a,
    int64_t n_b,
    double mean_b,
    double m2_b)
{
    if (n_b <= 0) {
        return;
    }
    if (n_a <= 0) {
        n_a = n_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }
    const int64_t n_ab = n_a + n_b;
    const double n_ab_d = static_cast<double>(n_ab);
    const double delta = mean_b - mean_a;
    mean_a += delta * (static_cast<double>(n_b) / n_ab_d);
    m2_a += m2_b + delta * delta *
        (static_cast<double>(n_a) * static_cast<double>(n_b) / n_ab_d);
    n_a = n_ab;
}

template <int kBlockSize>
__global__ void scalar_welford_update_kernel(
    const float* __restrict__ d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < num_samples; i += kBlockSize) {
        const double x = static_cast<double>(d_samples[i]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[0] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[0] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[0] = merged_mean;
        d_m2[0] = merged_m2;
    }
}

template <int kBlockSize>
__global__ void batched_welford_update_kernel(
    const float* __restrict__ d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    const int64_t d = static_cast<int64_t>(blockIdx.x);
    if (d >= dim) {
        return;
    }

    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t r = static_cast<int64_t>(threadIdx.x); r < num_rows; r += kBlockSize) {
        const double x = static_cast<double>(d_batch[r * dim + d]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[d] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[d] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[d] = merged_mean;
        d_m2[d] = merged_m2;
    }
}

__global__ void batched_welford_normalize_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int64_t total_elems,
    int64_t dim,
    int64_t count,
    const double* __restrict__ d_mean,
    const double* __restrict__ d_m2,
    float min_std,
    float max_mean_range)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }

    if (count < 2) {
        d_out[idx] = d_in[idx];
        return;
    }

    const int64_t d = idx % dim;
    const double mean_d = d_mean[d];
    const float clamped_mean = fminf(
        fmaxf(static_cast<float>(mean_d), -max_mean_range),
        max_mean_range);
    const double var = d_m2[d] / static_cast<double>(count - 1);
    const float clamped_std =
        (var <= 1e-12) ? 1.0f : fmaxf(static_cast<float>(sqrt(var)), min_std);

    d_out[idx] = (d_in[idx] - clamped_mean) / clamped_std;
}

} // namespace

void launch_scalar_welford_update(
    const float* d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_samples <= 0) {
        return;
    }
    if (d_samples == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_scalar_welford_update received null pointer");
    }
    constexpr int kBlockSize = 512;
    scalar_welford_update_kernel<kBlockSize><<<1, kBlockSize, 0, stream>>>(
        d_samples, num_samples, old_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_batched_welford_update(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_batch == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_update received null pointer");
    }
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(dim);
    batched_welford_update_kernel<kBlockSize><<<grid_size, kBlockSize, 0, stream>>>(
        d_batch, num_rows, dim, old_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_in == nullptr || d_out == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_normalize received null pointer");
    }
    const int64_t total_elems = num_rows * dim;
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_elems + kBlockSize - 1) / kBlockSize);
    batched_welford_normalize_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        d_in,
        d_out,
        total_elems,
        dim,
        count,
        d_mean,
        d_m2,
        min_std,
        max_mean_range);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
