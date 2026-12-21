#pragma once

#include "gigalearn_cuda/common.cuh"

#include <rocketsim_cuda/types/arena_state.cuh>
#include <rocketsim_cuda/types/ball_state.cuh>
#include <rocketsim_cuda/types/car_state.cuh>
#include <rocketsim_cuda/types/game_event_tracker.cuh>

#include <cstdint>

namespace gigalearn_cuda {

struct TerminalConfig {
    bool use_goal_score = true;
    bool terminate_on_oob = false;
    bool use_no_touch = false;
    float no_touch_max_time = 10.0f;
    bool use_timeout = true;
    float timeout_seconds = 300.0f;
};

struct ZeroSumTermConfig {
    bool enabled = false;
    float team_spirit = 0.0f;
    float opponent_scale = 1.0f;
};

struct GoalRewardConfig {
    float weight = 0.0f;
    float concede_scale = -1.0f;
    ZeroSumTermConfig zero_sum{};
};

struct TouchRewardConfig {
    float weight = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

struct EventRewardConfig {
    float weight = 0.0f;
    float touch_w = 0.0f;
    float shot_w = 0.0f;
    float save_w = 0.0f;
    float goal_w = 0.0f;
    float assist_w = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

struct VelocityBallToGoalRewardConfig {
    float weight = 0.0f;
    bool own_goal = false;
    ZeroSumTermConfig zero_sum{};
};

struct VelocityPlayerToBallRewardConfig {
    float weight = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

struct AlignBallGoalRewardConfig {
    float weight = 0.0f;
    float defense = 1.0f;
    float offense = 1.0f;
    ZeroSumTermConfig zero_sum{};
};

struct SaveBoostRewardConfig {
    float weight = 0.0f;
    float exponent = 0.5f;
    ZeroSumTermConfig zero_sum{};
};

struct RewardConfig {
    GoalRewardConfig goal{};
    TouchRewardConfig touch{};
    EventRewardConfig event{};
    VelocityBallToGoalRewardConfig velocity_ball_to_goal{};
    VelocityPlayerToBallRewardConfig velocity_player_to_ball{};
    AlignBallGoalRewardConfig align_ball_goal{};
    SaveBoostRewardConfig save_boost{};
};

// Non-owning device SoA view for pre-step snapshots, per-step deltas, and integer tick counters.
struct EventCountersSoA {
    uint32_t* __restrict__ prev_total_touches = nullptr; // [total_cars]
    uint32_t* __restrict__ prev_total_shots = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_saves = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_goals = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_assists = nullptr; // [total_cars]

    uint32_t* __restrict__ delta_touches = nullptr;      // [total_cars]
    uint32_t* __restrict__ delta_shots = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_saves = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_goals = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_assists = nullptr;      // [total_cars]

    uint32_t* __restrict__ ticks_since_touch = nullptr;  // [num_envs]
    uint32_t* __restrict__ episode_ticks = nullptr;      // [num_envs]
};

// RAII owner for EventCountersSoA device buffers with fixed VRAM addresses.
struct DeviceEventBuffers {
    DeviceBuffer<uint32_t> prev_total_touches;
    DeviceBuffer<uint32_t> prev_total_shots;
    DeviceBuffer<uint32_t> prev_total_saves;
    DeviceBuffer<uint32_t> prev_total_goals;
    DeviceBuffer<uint32_t> prev_total_assists;

    DeviceBuffer<uint32_t> delta_touches;
    DeviceBuffer<uint32_t> delta_shots;
    DeviceBuffer<uint32_t> delta_saves;
    DeviceBuffer<uint32_t> delta_goals;
    DeviceBuffer<uint32_t> delta_assists;

    DeviceBuffer<uint32_t> ticks_since_touch;
    DeviceBuffer<uint32_t> episode_ticks;

    void allocate(uint32_t num_envs, uint32_t cars_per_env) {
        const std::size_t total_cars =
            static_cast<std::size_t>(num_envs) * static_cast<std::size_t>(cars_per_env);

        prev_total_touches.allocate(total_cars);
        prev_total_shots.allocate(total_cars);
        prev_total_saves.allocate(total_cars);
        prev_total_goals.allocate(total_cars);
        prev_total_assists.allocate(total_cars);

        delta_touches.allocate(total_cars);
        delta_shots.allocate(total_cars);
        delta_saves.allocate(total_cars);
        delta_goals.allocate(total_cars);
        delta_assists.allocate(total_cars);

        ticks_since_touch.allocate(num_envs);
        episode_ticks.allocate(num_envs);
    }

    void zero_async(cudaStream_t stream) {
        prev_total_touches.zero_async(stream);
        prev_total_shots.zero_async(stream);
        prev_total_saves.zero_async(stream);
        prev_total_goals.zero_async(stream);
        prev_total_assists.zero_async(stream);

        delta_touches.zero_async(stream);
        delta_shots.zero_async(stream);
        delta_saves.zero_async(stream);
        delta_goals.zero_async(stream);
        delta_assists.zero_async(stream);

        ticks_since_touch.zero_async(stream);
        episode_ticks.zero_async(stream);
    }

    [[nodiscard]] EventCountersSoA view() noexcept {
        EventCountersSoA out{};
        out.prev_total_touches = prev_total_touches.data();
        out.prev_total_shots = prev_total_shots.data();
        out.prev_total_saves = prev_total_saves.data();
        out.prev_total_goals = prev_total_goals.data();
        out.prev_total_assists = prev_total_assists.data();

        out.delta_touches = delta_touches.data();
        out.delta_shots = delta_shots.data();
        out.delta_saves = delta_saves.data();
        out.delta_goals = delta_goals.data();
        out.delta_assists = delta_assists.data();

        out.ticks_since_touch = ticks_since_touch.data();
        out.episode_ticks = episode_ticks.data();
        return out;
    }
};

void launch_snapshot_pre_step(
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t total_cars,
    cudaStream_t stream);

void launch_compute_deltas_and_terminals(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    const TerminalConfig& config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint8_t* d_terminated,
    uint8_t* d_truncated,
    uint8_t* d_reset_mask,
    cudaStream_t stream);

void launch_compute_rewards_fused(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const RewardConfig& config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* d_rewards,
    cudaStream_t stream);

void launch_reset_terminal_reward_state_masked(
    const uint8_t* d_mask,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

} // namespace gigalearn_cuda
