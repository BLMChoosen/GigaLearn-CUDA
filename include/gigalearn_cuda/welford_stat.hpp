#pragma once

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace gigalearn_cuda {

class WelfordStat {
public:
    explicit WelfordStat(torch::Device device = torch::Device(torch::kCUDA, 0));

    void update_async(const torch::Tensor& samples, cudaStream_t stream = nullptr);
    void update_devcount_async(const torch::Tensor& samples, cudaStream_t stream = nullptr);
    void reset(cudaStream_t stream = nullptr);

    void sync_count(cudaStream_t stream = nullptr, bool force = false) const;
    void sync_devcount_from_host(cudaStream_t stream = nullptr);
    void mark_devcount_dirty() const noexcept { devcount_dirty_ = true; }

    [[nodiscard]] int64_t count() const noexcept { return count_; }
    [[nodiscard]] int64_t count_sync(cudaStream_t stream = nullptr, bool force = false) const;
    [[nodiscard]] torch::Device device() const noexcept { return device_; }
    [[nodiscard]] const torch::Tensor& d_count() const noexcept { return d_count_; }

    [[nodiscard]] double mean_value_sync(cudaStream_t stream = nullptr) const;
    [[nodiscard]] float std_value_sync(cudaStream_t stream = nullptr) const;
    [[nodiscard]] torch::Tensor std_tensor(cudaStream_t stream = nullptr) const;

    [[nodiscard]] std::string to_json(cudaStream_t stream = nullptr) const;
    void from_json(const std::string& json_str, cudaStream_t stream = nullptr);

    void save(const std::filesystem::path& path, cudaStream_t stream = nullptr) const;
    void load(const std::filesystem::path& path, cudaStream_t stream = nullptr);

private:
    torch::Device device_;
    torch::Tensor d_mean_;
    torch::Tensor d_m2_;
    torch::Tensor d_count_;
    mutable int64_t count_ = 0;
    mutable bool devcount_dirty_ = false;
};

class BatchedWelfordStat {
public:
    explicit BatchedWelfordStat(
        int64_t dim,
        torch::Device device = torch::Device(torch::kCUDA, 0));

    void update_async(const torch::Tensor& obs_batch, cudaStream_t stream = nullptr);
    void update_devcount_async(const torch::Tensor& obs_batch, cudaStream_t stream = nullptr);
    void normalize_async(
        const torch::Tensor& obs_in,
        torch::Tensor& obs_out,
        float min_std = 0.1f,
        float max_mean_range = 3.0f,
        cudaStream_t stream = nullptr) const;
    void normalize_devcount_async(
        const torch::Tensor& obs_in,
        torch::Tensor& obs_out,
        float min_std = 0.1f,
        float max_mean_range = 3.0f,
        cudaStream_t stream = nullptr) const;
    void reset(cudaStream_t stream = nullptr);

    void sync_count(cudaStream_t stream = nullptr, bool force = false) const;
    void sync_devcount_from_host(cudaStream_t stream = nullptr);
    void mark_devcount_dirty() const noexcept { devcount_dirty_ = true; }

    [[nodiscard]] int64_t dim() const noexcept { return dim_; }
    [[nodiscard]] int64_t count() const noexcept { return count_; }
    [[nodiscard]] int64_t count_sync(cudaStream_t stream = nullptr, bool force = false) const;
    [[nodiscard]] torch::Device device() const noexcept { return device_; }
    [[nodiscard]] const torch::Tensor& d_count() const noexcept { return d_count_; }

    [[nodiscard]] std::vector<double> mean_values_sync(cudaStream_t stream = nullptr) const;
    [[nodiscard]] std::vector<double> std_values_sync(cudaStream_t stream = nullptr) const;

    [[nodiscard]] std::string to_json(cudaStream_t stream = nullptr) const;
    void from_json(const std::string& json_str, cudaStream_t stream = nullptr);

    void save(const std::filesystem::path& path, cudaStream_t stream = nullptr) const;
    void load(const std::filesystem::path& path, cudaStream_t stream = nullptr);

private:
    int64_t dim_ = 0;
    torch::Device device_;
    torch::Tensor d_mean_;
    torch::Tensor d_m2_;
    torch::Tensor d_count_;
    mutable int64_t count_ = 0;
    mutable bool devcount_dirty_ = false;
};

} // namespace gigalearn_cuda
