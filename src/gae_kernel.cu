#include "gigalearn_cuda/gae_kernel.cuh"
#include "gigalearn_cuda/common.cuh"

#include <math.h>
#include <stdexcept>

namespace gigalearn_cuda {
namespace {

__global__ void compute_gae_kernel(
    const float* __restrict__ d_rewards,
    const float* __restrict__ d_values,
    const uint8_t* __restrict__ d_terminated,
    const uint8_t* __restrict__ d_truncated,
    const float* __restrict__ d_bootstrap_values,
    const float* __restrict__ d_trunc_values,
    int64_t rollout_steps,
    int64_t num_trajectories,
    float gamma,
    float gae_lambda,
    float inv_return_std,
    float reward_clip_range,
    bool apply_reward_clip,
    float* __restrict__ d_advantages,
    float* __restrict__ d_returns,
    float* __restrict__ d_raw_returns)
{
    const int64_t b =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    if (b >= num_trajectories) {
        return;
    }

    float last_gae = 0.0f;
    float prev_ret = 0.0f;
    const bool clip_enabled = apply_reward_clip && (reward_clip_range > 0.0f);

    for (int64_t t = rollout_steps - 1; t >= 0; --t) {
        const int64_t idx = t * num_trajectories + b;

        const bool is_term = (d_terminated[idx] != 0);
        const bool is_trunc = (!is_term) && (d_truncated[idx] != 0);
        const float not_term = is_term ? 0.0f : 1.0f;
        const float not_done = (is_term || is_trunc) ? 0.0f : 1.0f;

        const float raw_rew = d_rewards[idx];
        float cur_rew = raw_rew * inv_return_std;
        if (clip_enabled) {
            cur_rew = fminf(fmaxf(cur_rew, -reward_clip_range), reward_clip_range);
        }

        const float val = d_values[idx];
        float next_val = 0.0f;
        if (is_trunc && d_trunc_values != nullptr) {
            next_val = d_trunc_values[idx];
        } else if (t + 1 < rollout_steps) {
            next_val = d_values[(t + 1) * num_trajectories + b];
        } else {
            next_val = d_bootstrap_values[b];
        }

        const float delta = cur_rew + gamma * next_val * not_term - val;
        last_gae = delta + gamma * gae_lambda * not_done * last_gae;

        d_advantages[idx] = last_gae;
        d_returns[idx] = last_gae + val;

        if (d_raw_returns != nullptr) {
            prev_ret = raw_rew + gamma * not_done * prev_ret;
            d_raw_returns[idx] = prev_ret;
        }
    }
}

} // namespace

void launch_compute_gae(
    const float* d_rewards,
    const float* d_values,
    const uint8_t* d_terminated,
    const uint8_t* d_truncated,
    const float* d_bootstrap_values,
    const float* d_trunc_values,
    int64_t rollout_steps,
    int64_t num_trajectories,
    float gamma,
    float gae_lambda,
    float inv_return_std,
    float reward_clip_range,
    bool apply_reward_clip,
    float* d_advantages,
    float* d_returns,
    float* d_raw_returns,
    cudaStream_t stream)
{
    if (rollout_steps <= 0 || num_trajectories <= 0) {
        throw std::invalid_argument(
            "launch_compute_gae requires rollout_steps > 0 and num_trajectories > 0");
    }
    if (d_rewards == nullptr || d_values == nullptr || d_terminated == nullptr ||
        d_truncated == nullptr || d_bootstrap_values == nullptr ||
        d_advantages == nullptr || d_returns == nullptr) {
        throw std::invalid_argument("launch_compute_gae received null required device pointer");
    }

    constexpr int kBlockSize = 128;
    const unsigned int grid_size = static_cast<unsigned int>(
        (num_trajectories + kBlockSize - 1) / kBlockSize);

    compute_gae_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        d_rewards,
        d_values,
        d_terminated,
        d_truncated,
        d_bootstrap_values,
        d_trunc_values,
        rollout_steps,
        num_trajectories,
        gamma,
        gae_lambda,
        inv_return_std,
        reward_clip_range,
        apply_reward_clip,
        d_advantages,
        d_returns,
        d_raw_returns);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
