#pragma once

#include "gigalearn_cuda/action_parser.cuh"
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/mechanic_detector.cuh"
#include "gigalearn_cuda/obs_builder.cuh"
#include "gigalearn_cuda/replay_setter.cuh"
#include "gigalearn_cuda/state_setter.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <curand_kernel.h>
#include <rocketsim_cuda/sim_context.cuh>

#include <cstdint>
#include <filesystem>
#include <memory>

namespace gigalearn_cuda {

struct GpuEnvSetConfig {
    uint32_t num_envs = 1;
    uint32_t cars_per_env = 2;
    uint32_t default_tick_skip = 8;
    uint64_t seed = 42ULL;
    int device_id = 0;
    ObsConfig obs_config{};
    StateSetterMode state_setter_mode = StateSetterMode::KickoffState;
    RandomStateConfig random_state_config{};
    MutatorWeights mutator_weights{};
    std::filesystem::path replay_path{};
    ReplayBucketWeights replay_bucket_weights{};
    TerminalConfig terminal_config{};
    RewardConfig reward_config{};
};

class GpuEnvSet {
public:
    explicit GpuEnvSet(const GpuEnvSetConfig& config = {});
    ~GpuEnvSet() noexcept;

    GpuEnvSet(const GpuEnvSet&) = delete;
    GpuEnvSet& operator=(const GpuEnvSet&) = delete;
    GpuEnvSet(GpuEnvSet&&) noexcept;
    GpuEnvSet& operator=(GpuEnvSet&&) noexcept;

    void reset();
    void step(const int32_t* d_actions, uint32_t tick_skip = 0);
    void step_core(const int32_t* d_actions, uint32_t tick_skip = 0, bool build_post_obs = true);
    void reset_masked(const uint8_t* d_mask = nullptr);
    void step_and_reset(const int32_t* d_actions, uint32_t tick_skip = 0);
    void step_and_reset_graphed(const int32_t* d_actions, uint32_t tick_skip = 0);
    void invalidate_cuda_graph() noexcept;

    // Mechanic detector telemetry (Phase 5A W3).
    // reset_mechanic_counters(): async-zero on the env stream (call at update/eval
    // boundary, outside CUDA Graph capture; never syncs host).
    // read_mechanic_counters(): boundary-only D2H copy + stream sync (const-safe).
    void reset_mechanic_counters();
    void read_mechanic_counters(MechanicEventCounters& out) const;
    [[nodiscard]] const MechanicEventCounters* d_mechanic_counters() const noexcept;
    [[nodiscard]] const MechanicDetectorEnvState* d_mechanic_env_state() const noexcept;
    [[nodiscard]] const MechanicDetectorCarState* d_mechanic_car_state() const noexcept;

    // Reward-term telemetry (Phase 5C). Same boundary semantics as mechanic
    // counters: reset_* is async-zero on the env stream (outside CUDA Graph
    // capture); read_* is a boundary-only D2H copy + stream sync.
    void reset_reward_term_telemetry();
    void read_reward_term_telemetry(RewardTermTelemetry& out) const;
    [[nodiscard]] RewardTermTelemetry* d_reward_term_telemetry() noexcept;
    [[nodiscard]] const RewardTermTelemetry* d_reward_term_telemetry() const noexcept;

    // Runtime configuration mutators (CUDA Graph safe for weight/config updates)
    void set_state_setter_mode(StateSetterMode mode);
    void set_mutator_weights(const MutatorWeights& weights);
    void set_replay_bucket_weights(const ReplayBucketWeights& weights);
    void set_reward_config(const RewardConfig& cfg);
    void set_terminal_config(const TerminalConfig& cfg);

    [[nodiscard]] bool replay_loaded() const noexcept;
    [[nodiscard]] int device_id() const noexcept { return device_index_; }
    [[nodiscard]] int device_index() const noexcept { return device_index_; }

    [[nodiscard]] float* obs() noexcept { return obs_.data(); }
    [[nodiscard]] const float* obs() const noexcept { return obs_.data(); }

    [[nodiscard]] uint8_t* action_masks() noexcept { return action_masks_.data(); }
    [[nodiscard]] const uint8_t* action_masks() const noexcept { return action_masks_.data(); }

    [[nodiscard]] float* parsed_actions() noexcept { return parsed_actions_.data(); }
    [[nodiscard]] const float* parsed_actions() const noexcept { return parsed_actions_.data(); }

    [[nodiscard]] float* rewards() noexcept { return rewards_.data(); }
    [[nodiscard]] const float* rewards() const noexcept { return rewards_.data(); }

    [[nodiscard]] uint8_t* terminated() noexcept { return terminated_.data(); }
    [[nodiscard]] const uint8_t* terminated() const noexcept { return terminated_.data(); }

    [[nodiscard]] uint8_t* truncated() noexcept { return truncated_.data(); }
    [[nodiscard]] const uint8_t* truncated() const noexcept { return truncated_.data(); }

    [[nodiscard]] uint8_t* reset_mask() noexcept { return reset_mask_.data(); }
    [[nodiscard]] const uint8_t* reset_mask() const noexcept { return reset_mask_.data(); }

    [[nodiscard]] const uint32_t* delta_touches() const noexcept {
        return event_buffers_.delta_touches.data();
    }
    [[nodiscard]] const uint32_t* delta_shots() const noexcept {
        return event_buffers_.delta_shots.data();
    }
    [[nodiscard]] const uint32_t* delta_saves() const noexcept {
        return event_buffers_.delta_saves.data();
    }
    [[nodiscard]] const uint32_t* delta_goals() const noexcept {
        return event_buffers_.delta_goals.data();
    }
    [[nodiscard]] const uint32_t* delta_assists() const noexcept {
        return event_buffers_.delta_assists.data();
    }
    [[nodiscard]] const uint32_t* delta_demos() const noexcept {
        return event_buffers_.delta_demos.data();
    }
    [[nodiscard]] EventCountersSoA event_counters() noexcept {
        return event_buffers_.view();
    }
    [[nodiscard]] const uint8_t* is_goal() const noexcept {
        return sim_ctx_->GetArenaState().is_goal;
    }
    [[nodiscard]] const uint8_t* scoring_team() const noexcept {
        return sim_ctx_->GetArenaState().scoring_team;
    }

    [[nodiscard]] const float* d_mutator_weights() const noexcept {
        return d_mutator_weights_.data();
    }
    [[nodiscard]] const RewardConfig* d_reward_config() const noexcept {
        return d_reward_config_.data();
    }
    [[nodiscard]] const TerminalConfig* d_terminal_config() const noexcept {
        return d_terminal_config_.data();
    }
    [[nodiscard]] const ReplayStateSetter* replay_setter() const noexcept {
        return replay_setter_.get();
    }

    [[nodiscard]] curandStatePhilox4_32_10_t* rng_states() noexcept { return rng_states_.data(); }
    [[nodiscard]] const curandStatePhilox4_32_10_t* rng_states() const noexcept {
        return rng_states_.data();
    }

    [[nodiscard]] uint32_t num_envs() const noexcept { return config_.num_envs; }
    [[nodiscard]] uint32_t cars_per_env() const noexcept { return config_.cars_per_env; }
    [[nodiscard]] uint32_t total_cars() const noexcept { return total_cars_; }
    [[nodiscard]] uint32_t obs_dim() const noexcept { return obs_dim_; }
    [[nodiscard]] uint32_t num_actions() const noexcept { return constants::NUM_DISCRETE_ACTIONS; }
    [[nodiscard]] uint32_t default_tick_skip() const noexcept { return config_.default_tick_skip; }
    [[nodiscard]] const GpuEnvSetConfig& config() const noexcept { return config_; }

    [[nodiscard]] rocketsim_cuda::SimContext& sim_context() noexcept { return *sim_ctx_; }
    [[nodiscard]] const rocketsim_cuda::SimContext& sim_context() const noexcept {
        return *sim_ctx_;
    }

    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_.get(); }

private:
    // ADR-003: stream_ MUST be declared first so it is destroyed LAST after
    // sim_ctx_, replay_setter_, and all DeviceBuffer allocations.
    CudaStream stream_;
    GpuEnvSetConfig config_{};
    int device_index_ = 0;
    uint32_t total_cars_ = 0;
    uint32_t obs_dim_ = 0;

    std::unique_ptr<rocketsim_cuda::SimContext> sim_ctx_;
    std::unique_ptr<ReplayStateSetter> replay_setter_;

    DeviceBuffer<float> obs_;
    DeviceBuffer<uint8_t> action_masks_;
    DeviceBuffer<float> parsed_actions_;
    DeviceBuffer<float> rewards_;
    DeviceBuffer<uint8_t> terminated_;
    DeviceBuffer<uint8_t> truncated_;
    DeviceBuffer<uint8_t> reset_mask_;
    DeviceBuffer<curandStatePhilox4_32_10_t> rng_states_;
    DeviceEventBuffers event_buffers_;
    MechanicDetectorBuffers detector_buffers_;
    DeviceBuffer<RewardTermTelemetry> reward_term_telemetry_;
    DeviceBuffer<float> d_mutator_weights_;
    DeviceBuffer<RewardConfig> d_reward_config_;
    DeviceBuffer<TerminalConfig> d_terminal_config_;

    // ADR-003: Destroyed BEFORE DeviceBuffers, replay_setter_, sim_ctx_, and stream_.
    CudaGraphHandle step_graph_;
    const int32_t* captured_actions_ptr_ = nullptr;
    uint32_t captured_tick_skip_ = 0;
    StateSetterMode captured_state_setter_ = StateSetterMode::KickoffState;
    ObsMode captured_obs_mode_ = ObsMode::DefaultObs;
    bool captured_shuffle_padded_ = false;
};

} // namespace gigalearn_cuda
