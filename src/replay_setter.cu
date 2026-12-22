#include "gigalearn_cuda/replay_setter.cuh"

#include "gigalearn_cuda/state_setter.cuh"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gigalearn_cuda {

namespace {

inline constexpr uint32_t kExpectedReplayVersion = 1U;

void validate_header(
    const ReplayFileHeader& header,
    uint32_t expected_cars_per_env,
    uint64_t file_size_bytes)
{
    if (std::memcmp(header.magic, "GLR1", 4) != 0) {
        throw std::invalid_argument("Invalid replay file magic (expected GLR1)");
    }
    if (header.version != kExpectedReplayVersion) {
        throw std::invalid_argument(
            "Unsupported replay file version: " + std::to_string(header.version));
    }
    if (header.cars_per_env < 1U || header.cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "Invalid replay file cars_per_env: " + std::to_string(header.cars_per_env));
    }
    if (header.cars_per_env != expected_cars_per_env) {
        throw std::invalid_argument(
            "Replay file cars_per_env mismatch: file has " +
            std::to_string(header.cars_per_env) + ", expected " +
            std::to_string(expected_cars_per_env));
    }

    const uint32_t expected_floats_per_state =
        kReplayFloatsPerBall + header.cars_per_env * kReplayFloatsPerCar;
    if (header.floats_per_state != expected_floats_per_state) {
        throw std::invalid_argument(
            "Invalid replay file floats_per_state: got " +
            std::to_string(header.floats_per_state) + ", expected " +
            std::to_string(expected_floats_per_state));
    }

    const uint64_t total_states_u64 = static_cast<uint64_t>(header.total_states);
    const uint64_t floats_per_state_u64 = static_cast<uint64_t>(header.floats_per_state);
    if (total_states_u64 > (std::numeric_limits<uint64_t>::max)() / floats_per_state_u64) {
        throw std::overflow_error("Replay file float count overflow");
    }
    const uint64_t total_floats_u64 = total_states_u64 * floats_per_state_u64;
    if (total_floats_u64 >
        ((std::numeric_limits<uint64_t>::max)() - sizeof(ReplayFileHeader)) / sizeof(float)) {
        throw std::overflow_error("Replay file byte size overflow");
    }

    const uint64_t expected_file_bytes =
        sizeof(ReplayFileHeader) + total_floats_u64 * sizeof(float);
    if (file_size_bytes != expected_file_bytes) {
        throw std::invalid_argument(
            "Replay file size mismatch: got " + std::to_string(file_size_bytes) +
            " bytes, expected " + std::to_string(expected_file_bytes) + " bytes");
    }

    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        const uint64_t offset_u64 = static_cast<uint64_t>(header.bucket_offsets[b]);
        const uint64_t count_u64 = static_cast<uint64_t>(header.bucket_counts[b]);
        if (offset_u64 > total_states_u64 || count_u64 > total_states_u64 - offset_u64) {
            throw std::invalid_argument(
                "Replay file bucket " + std::to_string(b) +
                " bounds exceed total_states");
        }
    }
}

void validate_bucket_weights(const ReplayBucketWeights& weights) {
    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        const float w = weights.weights[b];
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::invalid_argument(
                "ReplayBucketWeights contains invalid weight at bucket " + std::to_string(b));
        }
    }
}

} // namespace

ReplayStateSetter::ReplayStateSetter(
    const std::filesystem::path& bin_path,
    uint32_t expected_cars_per_env,
    cudaStream_t stream)
{
    if (expected_cars_per_env < 1U || expected_cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument("ReplayStateSetter expected_cars_per_env must be in [1, 8]");
    }

    std::ifstream ifs(bin_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open replay file: " + bin_path.string());
    }

    const std::ifstream::pos_type end_pos = ifs.tellg();
    if (end_pos < static_cast<std::ifstream::pos_type>(sizeof(ReplayFileHeader))) {
        throw std::invalid_argument(
            "Replay file is smaller than 64-byte header: " + bin_path.string());
    }
    const uint64_t file_size_bytes = static_cast<uint64_t>(end_pos);

    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(&header_), sizeof(ReplayFileHeader));
    if (!ifs) {
        throw std::runtime_error("Failed to read replay file header: " + bin_path.string());
    }

    validate_header(header_, expected_cars_per_env, file_size_bytes);

    const std::size_t total_floats =
        static_cast<std::size_t>(header_.total_states) *
        static_cast<std::size_t>(header_.floats_per_state);

    std::vector<float> host_states;
    if (total_floats > 0) {
        host_states.resize(total_floats);
        const std::size_t payload_bytes = total_floats * sizeof(float);
        ifs.read(reinterpret_cast<char*>(host_states.data()),
                 static_cast<std::streamsize>(payload_bytes));
        if (!ifs) {
            throw std::runtime_error("Failed to read replay file payload: " + bin_path.string());
        }

        for (std::size_t i = 0; i < total_floats; ++i) {
            if (!std::isfinite(host_states[i])) {
                throw std::invalid_argument(
                    "Replay file contains non-finite float at payload index " +
                    std::to_string(i));
            }
        }

        d_states_.allocate(total_floats);
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_states_.data(),
            host_states.data(),
            payload_bytes,
            cudaMemcpyHostToDevice,
            stream));
    }

    d_bucket_weights_.allocate(kNumReplayBuckets);
    validate_bucket_weights(host_bucket_weights_);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_bucket_weights_.data(),
        host_bucket_weights_.weights,
        sizeof(float) * kNumReplayBuckets,
        cudaMemcpyHostToDevice,
        stream));

    // Synchronize so local host_states vector can be destroyed safely upon return.
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void ReplayStateSetter::update_bucket_weights(
    const ReplayBucketWeights& weights,
    cudaStream_t stream)
{
    validate_bucket_weights(weights);
    if (!d_bucket_weights_) {
        throw std::logic_error("ReplayStateSetter bucket weights buffer is not allocated");
    }
    host_bucket_weights_ = weights;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_bucket_weights_.data(),
        host_bucket_weights_.weights,
        sizeof(float) * kNumReplayBuckets,
        cudaMemcpyHostToDevice,
        stream));
}

void ReplayStateSetter::apply_masked(
    rocketsim_cuda::SimContext& sim_ctx,
    const uint8_t* d_reset_mask,
    curandStatePhilox4_32_10_t* d_rng_states,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream) const
{
    launch_apply_state_setter(
        sim_ctx,
        StateSetterMode::ReplayState,
        RandomStateConfig{},
        d_reset_mask,
        d_rng_states,
        nullptr,
        device_view(),
        num_envs,
        cars_per_env,
        stream);
}

ReplayDeviceView ReplayStateSetter::device_view() const noexcept {
    ReplayDeviceView view{};
    view.d_states = d_states_.data();
    view.cars_per_env = header_.cars_per_env;
    view.floats_per_state = header_.floats_per_state;
    view.total_states = header_.total_states;
    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        view.bucket_offsets[b] = header_.bucket_offsets[b];
        view.bucket_counts[b] = header_.bucket_counts[b];
    }
    view.d_bucket_weights = d_bucket_weights_.data();
    return view;
}

} // namespace gigalearn_cuda
