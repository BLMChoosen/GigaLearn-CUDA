#pragma once

#include "gigalearn_cuda/common.cuh"

#include <rocketsim_cuda/types/arena_state.cuh>
#include <rocketsim_cuda/types/ball_state.cuh>
#include <rocketsim_cuda/types/car_state.cuh>
#include <rocketsim_cuda/types/game_event_tracker.cuh>

#include <cstdint>

namespace gigalearn_cuda {

// Defined in mechanic_detector.cuh; only referenced by pointer here to avoid a
// circular include between terminal_reward.cuh and mechanic_detector.cuh.
struct MechanicStepEvents;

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

struct AirTouchRewardConfig {
    float weight = 0.0f;
    float min_height = 250.0f;
    float max_height = 1800.0f;
    ZeroSumTermConfig zero_sum{};
};

struct AirDribbleRewardConfig {
    float weight = 0.0f;
    float min_height = 300.0f;
    float max_ball_dist = 450.0f;
    float min_goal_progress = 0.0f;
    uint32_t max_streak = 6;
    float max_gap_seconds = 0.75f;
    ZeroSumTermConfig zero_sum{};
};

struct BallSpeedRewardConfig {
    float weight = 0.0f;
    float min_hit_speed = 300.0f;
    float max_speed = 4000.0f;
    ZeroSumTermConfig zero_sum{};
};

struct BoostPickupRewardConfig {
    float weight = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

struct DemoRewardConfig {
    float weight = 0.0f;
    float demoed_scale = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

// Phase 5C mechanic/air-time rewards and anti-reward-hacking penalty.
struct MechanicEventRewardConfig {
    float weight = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

struct AirTimeRewardConfig {
    float weight = 0.0f;
    float min_ball_height = 250.0f;
    float max_ball_dist = 450.0f;
    ZeroSumTermConfig zero_sum{};
};

struct SpinWithoutTouchPenaltyConfig {
    float weight = 0.0f;
    ZeroSumTermConfig zero_sum{};
};

// Per-rollout sums of raw weighted reward-term magnitudes (before zero-sum
// redistribution); penalty reported as a positive magnitude. Zeroed with
// GpuEnvSet::reset_mechanic_counters() / reset_reward_term_telemetry().
struct RewardTermTelemetry {
    float sum_reward_flip_reset = 0.0f;
    float sum_reward_double_tap = 0.0f;
    float sum_reward_double_tap_goal = 0.0f;
    float sum_reward_musty_flick = 0.0f;
    float sum_reward_mechanical_goal = 0.0f;
    float sum_reward_air_time = 0.0f;
    float sum_penalty_spin_without_touch = 0.0f;
};

struct RewardConfig {
    GoalRewardConfig goal{};
    TouchRewardConfig touch{};
    EventRewardConfig event{};
    VelocityBallToGoalRewardConfig velocity_ball_to_goal{};
    VelocityPlayerToBallRewardConfig velocity_player_to_ball{};
    AlignBallGoalRewardConfig align_ball_goal{};
    SaveBoostRewardConfig save_boost{};
    AirTouchRewardConfig air_touch{};
    AirDribbleRewardConfig air_dribble{};
    BallSpeedRewardConfig ball_speed{};
    BoostPickupRewardConfig boost_pickup{};
    DemoRewardConfig demo{};
    MechanicEventRewardConfig flip_reset{};
    MechanicEventRewardConfig double_tap{};
    MechanicEventRewardConfig double_tap_goal{};
    MechanicEventRewardConfig musty_flick{};
    MechanicEventRewardConfig mechanical_goal{};
    AirTimeRewardConfig air_time{};
    SpinWithoutTouchPenaltyConfig penalty_spin_without_touch{};

    void apply_global_zero_sum(bool enabled, float team_spirit, float opponent_scale) noexcept {
        const ZeroSumTermConfig zs{enabled, team_spirit, opponent_scale};
        touch.zero_sum = zs;
        event.zero_sum = zs;
        velocity_ball_to_goal.zero_sum = zs;
        velocity_player_to_ball.zero_sum = zs;
        align_ball_goal.zero_sum = zs;
        save_boost.zero_sum = zs;
        air_touch.zero_sum = zs;
        air_dribble.zero_sum = zs;
        ball_speed.zero_sum = zs;
        boost_pickup.zero_sum = zs;
        demo.zero_sum = zs;
        flip_reset.zero_sum = zs;
        double_tap.zero_sum = zs;
        double_tap_goal.zero_sum = zs;
        musty_flick.zero_sum = zs;
        mechanical_goal.zero_sum = zs;
        air_time.zero_sum = zs;
        penalty_spin_without_touch.zero_sum = zs;
    }
};

// Non-owning device SoA view for pre-step snapshots, per-step deltas, and integer tick counters.
struct EventCountersSoA {
    uint32_t* __restrict__ prev_total_touches = nullptr; // [total_cars]
    uint32_t* __restrict__ prev_total_shots = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_saves = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_goals = nullptr;   // [total_cars]
    uint32_t* __restrict__ prev_total_assists = nullptr; // [total_cars]

    float* __restrict__ prev_boost = nullptr;            // [total_cars]
    uint8_t* __restrict__ prev_is_demoed = nullptr;      // [total_cars]
    float* __restrict__ prev_ball_vel_x = nullptr;       // [num_envs]
    float* __restrict__ prev_ball_vel_y = nullptr;       // [num_envs]
    float* __restrict__ prev_ball_vel_z = nullptr;       // [num_envs]

    uint32_t* __restrict__ delta_touches = nullptr;      // [total_cars]
    uint32_t* __restrict__ delta_shots = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_saves = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_goals = nullptr;        // [total_cars]
    uint32_t* __restrict__ delta_assists = nullptr;      // [total_cars]
    uint32_t* __restrict__ delta_demos = nullptr;        // [total_cars]

    uint8_t* __restrict__ air_dribble_streak = nullptr;     // [total_cars]
    uint32_t* __restrict__ ticks_since_air_touch = nullptr; // [total_cars]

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

    DeviceBuffer<float> prev_boost;
    DeviceBuffer<uint8_t> prev_is_demoed;
    DeviceBuffer<float> prev_ball_vel_x;
    DeviceBuffer<float> prev_ball_vel_y;
    DeviceBuffer<float> prev_ball_vel_z;

    DeviceBuffer<uint32_t> delta_touches;
    DeviceBuffer<uint32_t> delta_shots;
    DeviceBuffer<uint32_t> delta_saves;
    DeviceBuffer<uint32_t> delta_goals;
    DeviceBuffer<uint32_t> delta_assists;
    DeviceBuffer<uint32_t> delta_demos;

    DeviceBuffer<uint8_t> air_dribble_streak;
    DeviceBuffer<uint32_t> ticks_since_air_touch;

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

        prev_boost.allocate(total_cars);
        prev_is_demoed.allocate(total_cars);
        prev_ball_vel_x.allocate(num_envs);
        prev_ball_vel_y.allocate(num_envs);
        prev_ball_vel_z.allocate(num_envs);

        delta_touches.allocate(total_cars);
        delta_shots.allocate(total_cars);
        delta_saves.allocate(total_cars);
        delta_goals.allocate(total_cars);
        delta_assists.allocate(total_cars);
        delta_demos.allocate(total_cars);

        air_dribble_streak.allocate(total_cars);
        ticks_since_air_touch.allocate(total_cars);

        ticks_since_touch.allocate(num_envs);
        episode_ticks.allocate(num_envs);
    }

    void zero_async(cudaStream_t stream) {
        prev_total_touches.zero_async(stream);
        prev_total_shots.zero_async(stream);
        prev_total_saves.zero_async(stream);
        prev_total_goals.zero_async(stream);
        prev_total_assists.zero_async(stream);

        prev_boost.zero_async(stream);
        prev_is_demoed.zero_async(stream);
        prev_ball_vel_x.zero_async(stream);
        prev_ball_vel_y.zero_async(stream);
        prev_ball_vel_z.zero_async(stream);

        delta_touches.zero_async(stream);
        delta_shots.zero_async(stream);
        delta_saves.zero_async(stream);
        delta_goals.zero_async(stream);
        delta_assists.zero_async(stream);
        delta_demos.zero_async(stream);

        air_dribble_streak.zero_async(stream);
        ticks_since_air_touch.zero_async(stream);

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

        out.prev_boost = prev_boost.data();
        out.prev_is_demoed = prev_is_demoed.data();
        out.prev_ball_vel_x = prev_ball_vel_x.data();
        out.prev_ball_vel_y = prev_ball_vel_y.data();
        out.prev_ball_vel_z = prev_ball_vel_z.data();

        out.delta_touches = delta_touches.data();
        out.delta_shots = delta_shots.data();
        out.delta_saves = delta_saves.data();
        out.delta_goals = delta_goals.data();
        out.delta_assists = delta_assists.data();
        out.delta_demos = delta_demos.data();

        out.air_dribble_streak = air_dribble_streak.data();
        out.ticks_since_air_touch = ticks_since_air_touch.data();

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

void launch_snapshot_pre_step(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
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

void launch_compute_deltas_and_terminals(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    const TerminalConfig& terminal_cfg,
    const RewardConfig& reward_cfg,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint8_t* d_terminated,
    uint8_t* d_truncated,
    uint8_t* d_reset_mask,
    cudaStream_t stream);

void launch_compute_deltas_and_terminals_device(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    const TerminalConfig* d_terminal_cfg,
    const RewardConfig* d_reward_cfg,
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
    cudaStream_t stream,
    const MechanicStepEvents* d_step_events = nullptr,
    RewardTermTelemetry* d_telemetry = nullptr);

void launch_compute_rewards_fused_device(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const RewardConfig* d_config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* d_rewards,
    cudaStream_t stream,
    const MechanicStepEvents* d_step_events = nullptr,
    RewardTermTelemetry* d_telemetry = nullptr);

void launch_reset_terminal_reward_state_masked(
    const uint8_t* d_mask,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

} // namespace gigalearn_cuda
