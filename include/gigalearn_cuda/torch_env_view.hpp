#pragma once

#include "gigalearn_cuda/env_set.cuh"

#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

namespace gigalearn_cuda {

class TorchEnvView {
public:
    explicit TorchEnvView(GpuEnvSet& env);

    TorchEnvView(const TorchEnvView&) = delete;
    TorchEnvView& operator=(const TorchEnvView&) = delete;
    TorchEnvView(TorchEnvView&&) = delete;
    TorchEnvView& operator=(TorchEnvView&&) = delete;
    ~TorchEnvView() = default;

    [[nodiscard]] c10::cuda::CUDAStream cuda_stream() const noexcept { return stream_; }
    [[nodiscard]] torch::Device device() const noexcept { return device_; }
    [[nodiscard]] GpuEnvSet& env() noexcept { return env_; }
    [[nodiscard]] const GpuEnvSet& env() const noexcept { return env_; }

    // Zero-copy non-owning views over GpuEnvSet VRAM buffers (no custom deleter).
    [[nodiscard]] torch::Tensor obs() const;
    [[nodiscard]] torch::Tensor obs_3d() const;
    [[nodiscard]] torch::Tensor action_masks() const;
    [[nodiscard]] torch::Tensor parsed_actions() const;
    [[nodiscard]] torch::Tensor rewards() const;
    [[nodiscard]] torch::Tensor rewards_2d() const;
    [[nodiscard]] torch::Tensor terminated() const;
    [[nodiscard]] torch::Tensor truncated() const;
    [[nodiscard]] torch::Tensor reset_mask() const;

    // Read-only telemetry views.
    // delta_touches_i32() aliases uint32_t* as torch::kInt32 so ATen reductions
    // (.sum(torch::kInt64)) work across all LibTorch ops.
    [[nodiscard]] torch::Tensor delta_touches_i32() const;
    [[nodiscard]] torch::Tensor is_goal() const;

private:
    GpuEnvSet& env_;
    c10::cuda::CUDAStream stream_;
    torch::Device device_;
};

} // namespace gigalearn_cuda
