#pragma once

#include "gigalearn_cuda/common.cuh"

#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <rocketsim_cuda/sim_context.cuh>

#include <cstdint>
#include <filesystem>

namespace gigalearn_cuda {

enum class ReplayBucket : uint8_t {
    Ground = 0,
    Aerial = 1,
    Wall = 2,
    Save = 3,
    PreGoal = 4
};

inline constexpr uint32_t kNumReplayBuckets = 5;
inline constexpr uint32_t kReplayFloatsPerBall = 9;
inline constexpr uint32_t kReplayFloatsPerCar = 14;

// Binary file header ("GLR1", little-endian, exactly 64 bytes)
struct ReplayFileHeader {
    char magic[4];
    uint32_t version;
    uint32_t cars_per_env;
    uint32_t total_states;
    uint32_t floats_per_state;
    uint32_t bucket_offsets[kNumReplayBuckets];
    uint32_t bucket_counts[kNumReplayBuckets];
    uint32_t reserved;
};
static_assert(sizeof(ReplayFileHeader) == 64, "ReplayFileHeader must be exactly 64 bytes");

struct ReplayBucketWeights {
    float weights[kNumReplayBuckets] = {0.2f, 0.25f, 0.2f, 0.2f, 0.15f};
};

struct ReplayDeviceView {
    const float* d_states = nullptr;
    uint32_t cars_per_env = 0;
    uint32_t floats_per_state = 0;
    uint32_t total_states = 0;
    uint32_t bucket_offsets[kNumReplayBuckets] = {};
    uint32_t bucket_counts[kNumReplayBuckets] = {};
    const float* d_bucket_weights = nullptr;
};

class ReplayStateSetter {
public:
    explicit ReplayStateSetter(
        const std::filesystem::path& bin_path,
        uint32_t expected_cars_per_env,
        cudaStream_t stream = nullptr);

    ~ReplayStateSetter() noexcept = default;

    ReplayStateSetter(const ReplayStateSetter&) = delete;
    ReplayStateSetter& operator=(const ReplayStateSetter&) = delete;
    ReplayStateSetter(ReplayStateSetter&&) noexcept = default;
    ReplayStateSetter& operator=(ReplayStateSetter&&) noexcept = default;

    void update_bucket_weights(
        const ReplayBucketWeights& weights,
        cudaStream_t stream = nullptr);

    void apply_masked(
        rocketsim_cuda::SimContext& sim_ctx,
        const uint8_t* d_reset_mask,
        curandStatePhilox4_32_10_t* d_rng_states,
        uint32_t num_envs,
        uint32_t cars_per_env,
        cudaStream_t stream = nullptr) const;

    [[nodiscard]] ReplayDeviceView device_view() const noexcept;
    [[nodiscard]] const ReplayFileHeader& header() const noexcept { return header_; }
    [[nodiscard]] uint32_t total_states() const noexcept { return header_.total_states; }
    [[nodiscard]] uint32_t cars_per_env() const noexcept { return header_.cars_per_env; }
    [[nodiscard]] uint32_t floats_per_state() const noexcept { return header_.floats_per_state; }
    [[nodiscard]] bool empty() const noexcept {
        return header_.total_states == 0 || d_states_.data() == nullptr;
    }

private:
    ReplayFileHeader header_{};
    ReplayBucketWeights host_bucket_weights_{};
    DeviceBuffer<float> d_states_;
    DeviceBuffer<float> d_bucket_weights_;
};

} // namespace gigalearn_cuda
