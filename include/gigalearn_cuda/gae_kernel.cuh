#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace gigalearn_cuda {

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
    cudaStream_t stream);

} // namespace gigalearn_cuda
