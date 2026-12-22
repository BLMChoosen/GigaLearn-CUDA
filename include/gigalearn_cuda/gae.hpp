#pragma once

#include <cuda_runtime.h>
#include <torch/torch.h>

namespace gigalearn_cuda {

class GAE {
public:
    static void compute_cuda(
        const torch::Tensor& rewards,
        const torch::Tensor& values,
        const torch::Tensor& terminated,
        const torch::Tensor& truncated,
        const torch::Tensor& bootstrap_values,
        const torch::Tensor& trunc_values,
        torch::Tensor& out_advantages,
        torch::Tensor& out_returns,
        torch::Tensor* out_raw_returns,
        float gamma,
        float gae_lambda,
        float return_std,
        float reward_clip_range,
        bool apply_reward_clip,
        cudaStream_t stream);
};

} // namespace gigalearn_cuda
