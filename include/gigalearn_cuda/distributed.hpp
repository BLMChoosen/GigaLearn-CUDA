#pragma once

#include "gigalearn_cuda/models.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace gigalearn_cuda {

struct DistributedConfig {
    int rank = 0;
    int local_rank = 0;
    int world_size = 1;
    std::filesystem::path nccl_id_file{};
};

class DistributedContext {
public:
    explicit DistributedContext(DistributedConfig config = {});
    ~DistributedContext() noexcept;

    DistributedContext(const DistributedContext&) = delete;
    DistributedContext& operator=(const DistributedContext&) = delete;
    DistributedContext(DistributedContext&&) noexcept;
    DistributedContext& operator=(DistributedContext&&) noexcept;

    [[nodiscard]] bool is_distributed() const noexcept { return distributed_; }
    [[nodiscard]] int rank() const noexcept { return rank_; }
    [[nodiscard]] int local_rank() const noexcept { return local_rank_; }
    [[nodiscard]] int world_size() const noexcept { return world_size_; }
    [[nodiscard]] const DistributedConfig& config() const noexcept { return config_; }

    void broadcast_models(ModelSet& models, cudaStream_t stream);
    void allreduce_gradients(const std::vector<torch::Tensor>& params, cudaStream_t stream);
    void broadcast_bytes(void* data, std::size_t bytes, cudaStream_t stream);
    void barrier(cudaStream_t stream);

    void shutdown(cudaStream_t stream = nullptr) noexcept;

private:
    struct Impl;

    DistributedConfig config_{};
    bool distributed_ = false;
    int rank_ = 0;
    int local_rank_ = 0;
    int world_size_ = 1;
    std::unique_ptr<Impl> impl_;
};

} // namespace gigalearn_cuda
