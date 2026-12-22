#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace gigalearn_cuda {

void launch_add_i64(
    int64_t* d_val,
    int64_t delta,
    cudaStream_t stream);

void launch_scalar_welford_update(
    const float* d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_scalar_welford_update_devcount(
    const float* d_samples,
    int64_t num_samples,
    int64_t* d_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_batched_welford_update(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_batched_welford_update_devcount(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t* d_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream);

void launch_batched_welford_normalize(
    const float* d_in,
    float* d_out,
    int64_t num_rows,
    int64_t dim,
    int64_t count,
    const double* d_mean,
    const double* d_m2,
    float min_std,
    float max_mean_range,
    cudaStream_t stream);

void launch_batched_welford_normalize_devcount(
    const float* d_in,
    float* d_out,
    int64_t num_rows,
    int64_t dim,
    const int64_t* d_count,
    const double* d_mean,
    const double* d_m2,
    float min_std,
    float max_mean_range,
    cudaStream_t stream);

void launch_store_rollout_step_pre(
    const int64_t* d_step_idx,
    int64_t active_batch_agents,
    int64_t obs_dim,
    int64_t num_actions,
    const float* d_step_obs,
    const uint8_t* d_step_masks,
    const int64_t* d_step_actions,
    const float* d_step_log_probs,
    const float* d_step_values,
    float* d_buf_obs,
    uint8_t* d_buf_masks,
    int64_t* d_buf_actions,
    float* d_buf_log_probs,
    float* d_buf_values,
    cudaStream_t stream);

void launch_store_rollout_step_post(
    const int64_t* d_step_idx,
    int64_t num_envs,
    int64_t cars_per_env,
    int64_t active_batch_agents,
    int64_t agent_offset,
    int64_t agent_stride,
    const float* d_env_rewards,
    const uint8_t* d_env_terminated,
    const uint8_t* d_env_truncated,
    const float* d_step_trunc_values,
    const int32_t* d_delta_touches,
    const uint8_t* d_is_goal,
    float* d_buf_rewards,
    uint8_t* d_buf_terminated,
    uint8_t* d_buf_truncated,
    float* d_buf_trunc_values,
    int64_t* d_touches_acc,
    int64_t* d_goals_acc,
    float* d_reward_sum_acc,
    cudaStream_t stream);

struct StepTelemetryAccumulators {
    int64_t* d_blue_goals = nullptr;       // [1]
    int64_t* d_orange_goals = nullptr;     // [1]
    int64_t* d_aerial_touches = nullptr;   // [1]
    int64_t* d_shots = nullptr;            // [1]
    float*   d_shot_speed_sum = nullptr;   // [1]
    int64_t* d_demos = nullptr;            // [1]
    int64_t* d_supersonic_count = nullptr; // [1]
    float*   d_boost_sum = nullptr;        // [1]
};

void launch_accumulate_step_telemetry(
    uint32_t num_envs,
    uint32_t cars_per_env,
    float aerial_min_z,
    const uint8_t* d_is_goal,
    const uint8_t* d_scoring_team,
    const uint32_t* d_delta_touches,
    const uint32_t* d_delta_shots,
    const uint32_t* d_delta_demos,
    const float* d_ball_vel_x,
    const float* d_ball_vel_y,
    const float* d_ball_vel_z,
    const float* d_car_pos_z,
    const uint8_t* d_car_is_on_ground,
    const uint8_t* d_car_is_supersonic,
    const float* d_car_boost,
    const StepTelemetryAccumulators& acc,
    cudaStream_t stream);

void launch_extract_team_obs_and_masks(
    int64_t num_envs,
    int64_t cars_per_env,
    int64_t obs_dim,
    int64_t num_actions,
    int32_t team_idx,
    const float* d_all_obs,
    const uint8_t* d_all_masks,
    float* d_team_obs,
    uint8_t* d_team_masks,
    cudaStream_t stream);

void launch_interleave_team_actions(
    int64_t num_envs,
    int64_t cars_per_env,
    int32_t new_team,
    const int64_t* d_new_actions,
    const int64_t* d_old_actions,
    int32_t* d_out_actions_i32,
    cudaStream_t stream);

} // namespace gigalearn_cuda
