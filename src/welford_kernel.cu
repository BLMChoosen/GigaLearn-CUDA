#include "gigalearn_cuda/welford_kernel.cuh"
#include "gigalearn_cuda/common.cuh"

#include <cmath>
#include <limits>
#include <math.h>
#include <stdexcept>

namespace gigalearn_cuda {
namespace {

__global__ void k_add_i64(int64_t* __restrict__ d_val, int64_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_val += delta;
    }
}

__device__ __forceinline__ void chan_merge(
    int64_t& n_a,
    double& mean_a,
    double& m2_a,
    int64_t n_b,
    double mean_b,
    double m2_b)
{
    if (n_b <= 0) {
        return;
    }
    if (n_a <= 0) {
        n_a = n_b;
        mean_a = mean_b;
        m2_a = m2_b;
        return;
    }
    const int64_t n_ab = n_a + n_b;
    const double n_ab_d = static_cast<double>(n_ab);
    const double delta = mean_b - mean_a;
    mean_a += delta * (static_cast<double>(n_b) / n_ab_d);
    m2_a += m2_b + delta * delta *
        (static_cast<double>(n_a) * static_cast<double>(n_b) / n_ab_d);
    n_a = n_ab;
}

template <int kBlockSize>
__global__ void scalar_welford_update_kernel(
    const float* __restrict__ d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < num_samples; i += kBlockSize) {
        const double x = static_cast<double>(d_samples[i]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[0] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[0] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[0] = merged_mean;
        d_m2[0] = merged_m2;
    }
}

template <int kBlockSize>
__global__ void scalar_welford_update_devcount_kernel(
    const float* __restrict__ d_samples,
    int64_t num_samples,
    const int64_t* __restrict__ d_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < num_samples; i += kBlockSize) {
        const double x = static_cast<double>(d_samples[i]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t old_count = *d_count;
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[0] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[0] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[0] = merged_mean;
        d_m2[0] = merged_m2;
    }
}

template <int kBlockSize>
__global__ void batched_welford_update_kernel(
    const float* __restrict__ d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    const int64_t d = static_cast<int64_t>(blockIdx.x);
    if (d >= dim) {
        return;
    }

    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t r = static_cast<int64_t>(threadIdx.x); r < num_rows; r += kBlockSize) {
        const double x = static_cast<double>(d_batch[r * dim + d]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[d] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[d] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[d] = merged_mean;
        d_m2[d] = merged_m2;
    }
}

template <int kBlockSize>
__global__ void batched_welford_update_devcount_kernel(
    const float* __restrict__ d_batch,
    int64_t num_rows,
    int64_t dim,
    const int64_t* __restrict__ d_count,
    double* __restrict__ d_mean,
    double* __restrict__ d_m2)
{
    const int64_t d = static_cast<int64_t>(blockIdx.x);
    if (d >= dim) {
        return;
    }

    __shared__ int64_t s_count[kBlockSize];
    __shared__ double s_mean[kBlockSize];
    __shared__ double s_m2[kBlockSize];

    int64_t local_n = 0;
    double local_mean = 0.0;
    double local_m2 = 0.0;

    for (int64_t r = static_cast<int64_t>(threadIdx.x); r < num_rows; r += kBlockSize) {
        const double x = static_cast<double>(d_batch[r * dim + d]);
        const int64_t next_n = local_n + 1;
        const double delta = x - local_mean;
        local_mean += delta / static_cast<double>(next_n);
        const double delta2 = x - local_mean;
        local_m2 += delta * delta2;
        local_n = next_n;
    }

    s_count[threadIdx.x] = local_n;
    s_mean[threadIdx.x] = local_mean;
    s_m2[threadIdx.x] = local_m2;
    __syncthreads();

    for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            chan_merge(
                s_count[threadIdx.x],
                s_mean[threadIdx.x],
                s_m2[threadIdx.x],
                s_count[threadIdx.x + stride],
                s_mean[threadIdx.x + stride],
                s_m2[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int64_t old_count = *d_count;
        int64_t merged_n = old_count;
        double merged_mean = (old_count > 0) ? d_mean[d] : 0.0;
        double merged_m2 = (old_count > 0) ? d_m2[d] : 0.0;
        chan_merge(merged_n, merged_mean, merged_m2, s_count[0], s_mean[0], s_m2[0]);
        d_mean[d] = merged_mean;
        d_m2[d] = merged_m2;
    }
}

__global__ void batched_welford_normalize_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int64_t total_elems,
    int64_t dim,
    int64_t count,
    const double* __restrict__ d_mean,
    const double* __restrict__ d_m2,
    float min_std,
    float max_mean_range)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }

    if (count < 2) {
        d_out[idx] = d_in[idx];
        return;
    }

    const int64_t d = idx % dim;
    const double mean_d = d_mean[d];
    const float clamped_mean = fminf(
        fmaxf(static_cast<float>(mean_d), -max_mean_range),
        max_mean_range);
    const double var = d_m2[d] / static_cast<double>(count - 1);
    const float clamped_std =
        (var <= 1e-12) ? 1.0f : fmaxf(static_cast<float>(sqrt(var)), min_std);

    d_out[idx] = (d_in[idx] - clamped_mean) / clamped_std;
}

__global__ void batched_welford_normalize_devcount_kernel(
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int64_t total_elems,
    int64_t dim,
    const int64_t* __restrict__ d_count,
    const double* __restrict__ d_mean,
    const double* __restrict__ d_m2,
    float min_std,
    float max_mean_range)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    if (idx >= total_elems) {
        return;
    }

    const int64_t count = *d_count;
    if (count < 2) {
        d_out[idx] = d_in[idx];
        return;
    }

    const int64_t d = idx % dim;
    const double mean_d = d_mean[d];
    const float clamped_mean = fminf(
        fmaxf(static_cast<float>(mean_d), -max_mean_range),
        max_mean_range);
    const double var = d_m2[d] / static_cast<double>(count - 1);
    const float clamped_std =
        (var <= 1e-12) ? 1.0f : fmaxf(static_cast<float>(sqrt(var)), min_std);

    d_out[idx] = (d_in[idx] - clamped_mean) / clamped_std;
}

__global__ void k_store_rollout_step_pre(
    const int64_t* __restrict__ d_step_idx,
    int64_t active_batch_agents,
    int64_t obs_dim,
    int64_t num_actions,
    const float* __restrict__ d_step_obs,
    const uint8_t* __restrict__ d_step_masks,
    const int64_t* __restrict__ d_step_actions,
    const float* __restrict__ d_step_log_probs,
    const float* __restrict__ d_step_values,
    float* __restrict__ d_buf_obs,
    uint8_t* __restrict__ d_buf_masks,
    int64_t* __restrict__ d_buf_actions,
    float* __restrict__ d_buf_log_probs,
    float* __restrict__ d_buf_values)
{
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    const int64_t t = *d_step_idx;

    const int64_t obs_elems = active_batch_agents * obs_dim;
    if (tid < obs_elems) {
        d_buf_obs[t * obs_elems + tid] = d_step_obs[tid];
    }

    const int64_t mask_elems = active_batch_agents * num_actions;
    if (tid < mask_elems) {
        d_buf_masks[t * mask_elems + tid] = d_step_masks[tid];
    }

    if (tid < active_batch_agents) {
        const int64_t dst = t * active_batch_agents + tid;
        d_buf_actions[dst] = d_step_actions[tid];
        d_buf_log_probs[dst] = d_step_log_probs[tid];
        d_buf_values[dst] = d_step_values[tid];
    }
}

template <int kBlockSize>
__global__ void k_store_rollout_step_post(
    const int64_t* __restrict__ d_step_idx,
    int64_t num_envs,
    int64_t cars_per_env,
    int64_t total_agents,
    int64_t active_batch_agents,
    int64_t agent_offset,
    int64_t agent_stride,
    const float* __restrict__ d_env_rewards,
    const uint8_t* __restrict__ d_env_terminated,
    const uint8_t* __restrict__ d_env_truncated,
    const float* __restrict__ d_step_trunc_values,
    const int32_t* __restrict__ d_delta_touches,
    const uint8_t* __restrict__ d_is_goal,
    float* __restrict__ d_buf_rewards,
    uint8_t* __restrict__ d_buf_terminated,
    uint8_t* __restrict__ d_buf_truncated,
    float* __restrict__ d_buf_trunc_values,
    int64_t* __restrict__ d_touches_acc,
    int64_t* __restrict__ d_goals_acc,
    float* __restrict__ d_reward_sum_acc)
{
    static_assert(kBlockSize % 32 == 0, "kBlockSize must be a multiple of warp size");
    constexpr int kNumWarps = kBlockSize / 32;

    __shared__ long long s_touches[kNumWarps];
    __shared__ long long s_goals[kNumWarps];
    __shared__ float s_rew[kNumWarps];

    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);

    long long local_touches = 0;
    long long local_goals = 0;
    float local_rew = 0.0f;

    if (d_delta_touches != nullptr && tid < total_agents) {
        local_touches = static_cast<long long>(d_delta_touches[tid]);
    }
    if (d_is_goal != nullptr && tid < num_envs) {
        local_goals = static_cast<long long>(d_is_goal[tid]);
    }
    if (tid < active_batch_agents) {
        const int64_t t = *d_step_idx;
        const int64_t g = agent_offset + tid * agent_stride;
        const int64_t e = g / cars_per_env;
        const float rew = d_env_rewards[g];
        local_rew = rew;

        const int64_t dst = t * active_batch_agents + tid;
        d_buf_rewards[dst] = rew;
        d_buf_terminated[dst] = d_env_terminated[e];
        d_buf_truncated[dst] = d_env_truncated[e];
        if (d_step_trunc_values != nullptr && d_buf_trunc_values != nullptr) {
            d_buf_trunc_values[dst] = d_step_trunc_values[tid];
        }
    }

    const unsigned mask = 0xFFFFFFFFu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_touches += __shfl_down_sync(mask, local_touches, offset);
        local_goals += __shfl_down_sync(mask, local_goals, offset);
        local_rew += __shfl_down_sync(mask, local_rew, offset);
    }

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    if (lane == 0) {
        s_touches[warp] = local_touches;
        s_goals[warp] = local_goals;
        s_rew[warp] = local_rew;
    }
    __syncthreads();

    if (warp == 0) {
        long long wt = (lane < kNumWarps) ? s_touches[lane] : 0;
        long long wg = (lane < kNumWarps) ? s_goals[lane] : 0;
        float wr = (lane < kNumWarps) ? s_rew[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            wt += __shfl_down_sync(mask, wt, offset);
            wg += __shfl_down_sync(mask, wg, offset);
            wr += __shfl_down_sync(mask, wr, offset);
        }

        if (lane == 0) {
            if (d_touches_acc != nullptr && wt != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(d_touches_acc),
                    static_cast<unsigned long long>(wt));
            }
            if (d_goals_acc != nullptr && wg != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(d_goals_acc),
                    static_cast<unsigned long long>(wg));
            }
            if (d_reward_sum_acc != nullptr && wr != 0.0f) {
                atomicAdd(d_reward_sum_acc, wr);
            }
        }
    }
}

__global__ void k_extract_team_obs_and_masks(
    int64_t team_cars,
    int64_t obs_dim,
    int64_t num_actions,
    int32_t team_idx,
    const float* __restrict__ d_all_obs,
    const uint8_t* __restrict__ d_all_masks,
    float* __restrict__ d_team_obs,
    uint8_t* __restrict__ d_team_masks)
{
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);

    const int64_t obs_elems = team_cars * obs_dim;
    if (tid < obs_elems) {
        const int64_t a = tid / obs_dim;
        const int64_t d = tid % obs_dim;
        const int64_t g = static_cast<int64_t>(team_idx) + a * 2;
        d_team_obs[tid] = d_all_obs[g * obs_dim + d];
    }

    const int64_t mask_elems = team_cars * num_actions;
    if (tid < mask_elems) {
        const int64_t a = tid / num_actions;
        const int64_t k = tid % num_actions;
        const int64_t g = static_cast<int64_t>(team_idx) + a * 2;
        d_team_masks[tid] = d_all_masks[g * num_actions + k];
    }
}

__global__ void k_interleave_team_actions(
    int64_t total_cars,
    int32_t new_team,
    const int64_t* __restrict__ d_new_actions,
    const int64_t* __restrict__ d_old_actions,
    int32_t* __restrict__ d_out_actions_i32)
{
    const int64_t g =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
        static_cast<int64_t>(threadIdx.x);
    if (g >= total_cars) {
        return;
    }
    const int32_t team = static_cast<int32_t>(g & 1);
    const int64_t team_row = g >> 1;
    const int64_t act = (team == new_team) ? d_new_actions[team_row] : d_old_actions[team_row];
    d_out_actions_i32[g] = static_cast<int32_t>(act);
}

template <int kBlockSize>
__global__ void k_accumulate_step_telemetry(
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t total_cars,
    float aerial_min_z,
    const uint8_t* __restrict__ d_is_goal,
    const uint8_t* __restrict__ d_scoring_team,
    const uint32_t* __restrict__ d_delta_touches,
    const uint32_t* __restrict__ d_delta_shots,
    const uint32_t* __restrict__ d_delta_demos,
    const float* __restrict__ d_ball_vel_x,
    const float* __restrict__ d_ball_vel_y,
    const float* __restrict__ d_ball_vel_z,
    const float* __restrict__ d_car_pos_z,
    const uint8_t* __restrict__ d_car_is_on_ground,
    const uint8_t* __restrict__ d_car_is_supersonic,
    const float* __restrict__ d_car_boost,
    StepTelemetryAccumulators acc)
{
    static_assert(kBlockSize % 32 == 0, "kBlockSize must be a multiple of warp size");
    constexpr int kNumWarps = kBlockSize / 32;

    __shared__ long long s_blue_goals[kNumWarps];
    __shared__ long long s_orange_goals[kNumWarps];
    __shared__ long long s_aerial_touches[kNumWarps];
    __shared__ long long s_shots[kNumWarps];
    __shared__ float     s_shot_speed_sum[kNumWarps];
    __shared__ long long s_demos[kNumWarps];
    __shared__ long long s_supersonic[kNumWarps];
    __shared__ float     s_boost_sum[kNumWarps];

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    long long local_blue_goals = 0;
    long long local_orange_goals = 0;
    long long local_aerial_touches = 0;
    long long local_shots = 0;
    float     local_shot_speed_sum = 0.0f;
    long long local_demos = 0;
    long long local_supersonic = 0;
    float     local_boost_sum = 0.0f;

    if (tid < num_envs && d_is_goal != nullptr && d_scoring_team != nullptr && d_is_goal[tid] != 0U) {
        const uint8_t team = d_scoring_team[tid];
        if (team == 0U) {
            local_blue_goals = 1;
        } else if (team == 1U) {
            local_orange_goals = 1;
        }
    }

    if (tid < total_cars) {
        if (acc.d_aerial_touches != nullptr && d_delta_touches != nullptr && d_car_pos_z != nullptr) {
            const uint32_t dt = d_delta_touches[tid];
            if (dt > 0U &&
                d_car_pos_z[tid] >= aerial_min_z &&
                (d_car_is_on_ground == nullptr || d_car_is_on_ground[tid] == 0U))
            {
                local_aerial_touches = static_cast<long long>(dt);
            }
        }

        if ((acc.d_shots != nullptr || acc.d_shot_speed_sum != nullptr) && d_delta_shots != nullptr) {
            const uint32_t ds = d_delta_shots[tid];
            if (ds > 0U) {
                local_shots = static_cast<long long>(ds);
                if (acc.d_shot_speed_sum != nullptr &&
                    d_ball_vel_x != nullptr && d_ball_vel_y != nullptr && d_ball_vel_z != nullptr)
                {
                    const uint32_t e = tid / cars_per_env;
                    const float vx = d_ball_vel_x[e];
                    const float vy = d_ball_vel_y[e];
                    const float vz = d_ball_vel_z[e];
                    const float speed = sqrtf(vx * vx + vy * vy + vz * vz);
                    local_shot_speed_sum = static_cast<float>(ds) * speed;
                }
            }
        }

        if (acc.d_demos != nullptr && d_delta_demos != nullptr) {
            local_demos = static_cast<long long>(d_delta_demos[tid]);
        }

        if (acc.d_supersonic_count != nullptr && d_car_is_supersonic != nullptr &&
            d_car_is_supersonic[tid] != 0U)
        {
            local_supersonic = 1;
        }

        if (acc.d_boost_sum != nullptr && d_car_boost != nullptr) {
            local_boost_sum = d_car_boost[tid];
        }
    }

    const unsigned mask = 0xFFFFFFFFu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_blue_goals     += __shfl_down_sync(mask, local_blue_goals, offset);
        local_orange_goals   += __shfl_down_sync(mask, local_orange_goals, offset);
        local_aerial_touches += __shfl_down_sync(mask, local_aerial_touches, offset);
        local_shots          += __shfl_down_sync(mask, local_shots, offset);
        local_shot_speed_sum += __shfl_down_sync(mask, local_shot_speed_sum, offset);
        local_demos          += __shfl_down_sync(mask, local_demos, offset);
        local_supersonic     += __shfl_down_sync(mask, local_supersonic, offset);
        local_boost_sum      += __shfl_down_sync(mask, local_boost_sum, offset);
    }

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    if (lane == 0) {
        s_blue_goals[warp]     = local_blue_goals;
        s_orange_goals[warp]   = local_orange_goals;
        s_aerial_touches[warp] = local_aerial_touches;
        s_shots[warp]          = local_shots;
        s_shot_speed_sum[warp] = local_shot_speed_sum;
        s_demos[warp]          = local_demos;
        s_supersonic[warp]     = local_supersonic;
        s_boost_sum[warp]      = local_boost_sum;
    }
    __syncthreads();

    if (warp == 0) {
        long long wbg = (lane < kNumWarps) ? s_blue_goals[lane] : 0;
        long long wog = (lane < kNumWarps) ? s_orange_goals[lane] : 0;
        long long wat = (lane < kNumWarps) ? s_aerial_touches[lane] : 0;
        long long wsh = (lane < kNumWarps) ? s_shots[lane] : 0;
        float     wss = (lane < kNumWarps) ? s_shot_speed_sum[lane] : 0.0f;
        long long wdm = (lane < kNumWarps) ? s_demos[lane] : 0;
        long long wssu = (lane < kNumWarps) ? s_supersonic[lane] : 0;
        float     wbs = (lane < kNumWarps) ? s_boost_sum[lane] : 0.0f;

        for (int offset = 16; offset > 0; offset >>= 1) {
            wbg  += __shfl_down_sync(mask, wbg, offset);
            wog  += __shfl_down_sync(mask, wog, offset);
            wat  += __shfl_down_sync(mask, wat, offset);
            wsh  += __shfl_down_sync(mask, wsh, offset);
            wss  += __shfl_down_sync(mask, wss, offset);
            wdm  += __shfl_down_sync(mask, wdm, offset);
            wssu += __shfl_down_sync(mask, wssu, offset);
            wbs  += __shfl_down_sync(mask, wbs, offset);
        }

        if (lane == 0) {
            if (acc.d_blue_goals != nullptr && wbg != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_blue_goals),
                    static_cast<unsigned long long>(wbg));
            }
            if (acc.d_orange_goals != nullptr && wog != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_orange_goals),
                    static_cast<unsigned long long>(wog));
            }
            if (acc.d_aerial_touches != nullptr && wat != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_aerial_touches),
                    static_cast<unsigned long long>(wat));
            }
            if (acc.d_shots != nullptr && wsh != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_shots),
                    static_cast<unsigned long long>(wsh));
            }
            if (acc.d_shot_speed_sum != nullptr && wss != 0.0f) {
                atomicAdd(acc.d_shot_speed_sum, wss);
            }
            if (acc.d_demos != nullptr && wdm != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_demos),
                    static_cast<unsigned long long>(wdm));
            }
            if (acc.d_supersonic_count != nullptr && wssu != 0) {
                atomicAdd(
                    reinterpret_cast<unsigned long long*>(acc.d_supersonic_count),
                    static_cast<unsigned long long>(wssu));
            }
            if (acc.d_boost_sum != nullptr && wbs != 0.0f) {
                atomicAdd(acc.d_boost_sum, wbs);
            }
        }
    }
}

} // namespace

void launch_add_i64(
    int64_t* d_val,
    int64_t delta,
    cudaStream_t stream)
{
    if (d_val == nullptr) {
        throw std::invalid_argument("launch_add_i64 received null pointer");
    }
    if (delta == 0) {
        return;
    }
    k_add_i64<<<1, 1, 0, stream>>>(d_val, delta);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_scalar_welford_update(
    const float* d_samples,
    int64_t num_samples,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_samples <= 0) {
        return;
    }
    if (d_samples == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_scalar_welford_update received null pointer");
    }
    constexpr int kBlockSize = 512;
    scalar_welford_update_kernel<kBlockSize><<<1, kBlockSize, 0, stream>>>(
        d_samples, num_samples, old_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_scalar_welford_update_devcount(
    const float* d_samples,
    int64_t num_samples,
    int64_t* d_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_samples <= 0) {
        return;
    }
    if (d_samples == nullptr || d_count == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_scalar_welford_update_devcount received null pointer");
    }
    constexpr int kBlockSize = 512;
    scalar_welford_update_devcount_kernel<kBlockSize><<<1, kBlockSize, 0, stream>>>(
        d_samples, num_samples, d_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
    launch_add_i64(d_count, num_samples, stream);
}

void launch_batched_welford_update(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t old_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_batch == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_update received null pointer");
    }
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(dim);
    batched_welford_update_kernel<kBlockSize><<<grid_size, kBlockSize, 0, stream>>>(
        d_batch, num_rows, dim, old_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_batched_welford_update_devcount(
    const float* d_batch,
    int64_t num_rows,
    int64_t dim,
    int64_t* d_count,
    double* d_mean,
    double* d_m2,
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_batch == nullptr || d_count == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_update_devcount received null pointer");
    }
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(dim);
    batched_welford_update_devcount_kernel<kBlockSize><<<grid_size, kBlockSize, 0, stream>>>(
        d_batch, num_rows, dim, d_count, d_mean, d_m2);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
    launch_add_i64(d_count, num_rows, stream);
}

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
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_in == nullptr || d_out == nullptr || d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_normalize received null pointer");
    }
    const int64_t total_elems = num_rows * dim;
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_elems + kBlockSize - 1) / kBlockSize);
    batched_welford_normalize_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        d_in,
        d_out,
        total_elems,
        dim,
        count,
        d_mean,
        d_m2,
        min_std,
        max_mean_range);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_rows <= 0 || dim <= 0) {
        return;
    }
    if (d_in == nullptr || d_out == nullptr || d_count == nullptr ||
        d_mean == nullptr || d_m2 == nullptr) {
        throw std::invalid_argument("launch_batched_welford_normalize_devcount received null pointer");
    }
    const int64_t total_elems = num_rows * dim;
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_elems + kBlockSize - 1) / kBlockSize);
    batched_welford_normalize_devcount_kernel<<<grid_size, kBlockSize, 0, stream>>>(
        d_in,
        d_out,
        total_elems,
        dim,
        d_count,
        d_mean,
        d_m2,
        min_std,
        max_mean_range);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (active_batch_agents <= 0 || obs_dim <= 0 || num_actions <= 0) {
        return;
    }
    if (d_step_idx == nullptr ||
        d_step_obs == nullptr || d_step_masks == nullptr || d_step_actions == nullptr ||
        d_step_log_probs == nullptr || d_step_values == nullptr ||
        d_buf_obs == nullptr || d_buf_masks == nullptr || d_buf_actions == nullptr ||
        d_buf_log_probs == nullptr || d_buf_values == nullptr) {
        throw std::invalid_argument("launch_store_rollout_step_pre received null pointer");
    }

    const int64_t obs_elems = active_batch_agents * obs_dim;
    const int64_t mask_elems = active_batch_agents * num_actions;
    const int64_t total_threads = (obs_elems > mask_elems) ? obs_elems : mask_elems;

    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_threads + kBlockSize - 1) / kBlockSize);
    k_store_rollout_step_pre<<<grid_size, kBlockSize, 0, stream>>>(
        d_step_idx,
        active_batch_agents,
        obs_dim,
        num_actions,
        d_step_obs,
        d_step_masks,
        d_step_actions,
        d_step_log_probs,
        d_step_values,
        d_buf_obs,
        d_buf_masks,
        d_buf_actions,
        d_buf_log_probs,
        d_buf_values);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs <= 0 || cars_per_env <= 0 || active_batch_agents <= 0) {
        return;
    }
    if (agent_offset < 0 || agent_stride <= 0) {
        throw std::invalid_argument("launch_store_rollout_step_post: invalid agent_offset/stride");
    }
    const int64_t total_agents = num_envs * cars_per_env;
    if (agent_offset + (active_batch_agents - 1) * agent_stride >= total_agents) {
        throw std::invalid_argument("launch_store_rollout_step_post: active agent slice exceeds total_agents");
    }
    if (d_step_idx == nullptr ||
        d_env_rewards == nullptr || d_env_terminated == nullptr || d_env_truncated == nullptr ||
        d_buf_rewards == nullptr || d_buf_terminated == nullptr || d_buf_truncated == nullptr) {
        throw std::invalid_argument("launch_store_rollout_step_post received null pointer");
    }
    if ((d_step_trunc_values != nullptr) != (d_buf_trunc_values != nullptr)) {
        if (d_step_trunc_values != nullptr && d_buf_trunc_values == nullptr) {
            throw std::invalid_argument(
                "launch_store_rollout_step_post: d_step_trunc_values provided with null d_buf_trunc_values");
        }
    }
    if (d_touches_acc != nullptr && d_delta_touches == nullptr) {
        throw std::invalid_argument(
            "launch_store_rollout_step_post: d_touches_acc requires non-null d_delta_touches");
    }
    if (d_goals_acc != nullptr && d_is_goal == nullptr) {
        throw std::invalid_argument(
            "launch_store_rollout_step_post: d_goals_acc requires non-null d_is_goal");
    }

    const int64_t max_elems = (total_agents > active_batch_agents) ? total_agents : active_batch_agents;
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (max_elems + kBlockSize - 1) / kBlockSize);
    k_store_rollout_step_post<kBlockSize><<<grid_size, kBlockSize, 0, stream>>>(
        d_step_idx,
        num_envs,
        cars_per_env,
        total_agents,
        active_batch_agents,
        agent_offset,
        agent_stride,
        d_env_rewards,
        d_env_terminated,
        d_env_truncated,
        d_step_trunc_values,
        d_delta_touches,
        d_is_goal,
        d_buf_rewards,
        d_buf_terminated,
        d_buf_truncated,
        d_buf_trunc_values,
        d_touches_acc,
        d_goals_acc,
        d_reward_sum_acc);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs == 0U) {
        return;
    }
    if (cars_per_env == 0U || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (num_envs > (std::numeric_limits<uint32_t>::max)() / cars_per_env) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: total_cars overflows uint32_t");
    }
    if (!std::isfinite(aerial_min_z)) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: aerial_min_z must be finite");
    }
    if (acc.d_blue_goals == nullptr && acc.d_orange_goals == nullptr &&
        acc.d_aerial_touches == nullptr && acc.d_shots == nullptr &&
        acc.d_shot_speed_sum == nullptr && acc.d_demos == nullptr &&
        acc.d_supersonic_count == nullptr && acc.d_boost_sum == nullptr)
    {
        return;
    }

    if ((acc.d_blue_goals != nullptr || acc.d_orange_goals != nullptr) &&
        (d_is_goal == nullptr || d_scoring_team == nullptr))
    {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_is_goal and d_scoring_team required for goal accumulators");
    }
    if (acc.d_aerial_touches != nullptr &&
        (d_delta_touches == nullptr || d_car_pos_z == nullptr))
    {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_delta_touches and d_car_pos_z required for d_aerial_touches");
    }
    if (acc.d_shots != nullptr && d_delta_shots == nullptr) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_delta_shots required for d_shots");
    }
    if (acc.d_shot_speed_sum != nullptr &&
        (d_delta_shots == nullptr || d_ball_vel_x == nullptr ||
         d_ball_vel_y == nullptr || d_ball_vel_z == nullptr))
    {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_delta_shots and d_ball_vel_* required for d_shot_speed_sum");
    }
    if (acc.d_demos != nullptr && d_delta_demos == nullptr) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_delta_demos required for d_demos");
    }
    if (acc.d_supersonic_count != nullptr && d_car_is_supersonic == nullptr) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_car_is_supersonic required for d_supersonic_count");
    }
    if (acc.d_boost_sum != nullptr && d_car_boost == nullptr) {
        throw std::invalid_argument(
            "launch_accumulate_step_telemetry: d_car_boost required for d_boost_sum");
    }

    const uint32_t total_cars = num_envs * cars_per_env;
    constexpr uint32_t kBlockSize = 256U;
    const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;
    k_accumulate_step_telemetry<kBlockSize><<<grid_size, kBlockSize, 0, stream>>>(
        num_envs,
        cars_per_env,
        total_cars,
        aerial_min_z,
        d_is_goal,
        d_scoring_team,
        d_delta_touches,
        d_delta_shots,
        d_delta_demos,
        d_ball_vel_x,
        d_ball_vel_y,
        d_ball_vel_z,
        d_car_pos_z,
        d_car_is_on_ground,
        d_car_is_supersonic,
        d_car_boost,
        acc);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs <= 0 || obs_dim <= 0 || num_actions <= 0) {
        return;
    }
    if (cars_per_env < 2 || (cars_per_env % 2) != 0) {
        throw std::invalid_argument(
            "launch_extract_team_obs_and_masks requires even cars_per_env >= 2");
    }
    if (team_idx != 0 && team_idx != 1) {
        throw std::invalid_argument("launch_extract_team_obs_and_masks requires team_idx in {0, 1}");
    }
    if (d_all_obs == nullptr || d_all_masks == nullptr ||
        d_team_obs == nullptr || d_team_masks == nullptr) {
        throw std::invalid_argument("launch_extract_team_obs_and_masks received null pointer");
    }

    const int64_t team_cars = (num_envs * cars_per_env) / 2;
    const int64_t obs_elems = team_cars * obs_dim;
    const int64_t mask_elems = team_cars * num_actions;
    const int64_t total_threads = (obs_elems > mask_elems) ? obs_elems : mask_elems;

    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_threads + kBlockSize - 1) / kBlockSize);
    k_extract_team_obs_and_masks<<<grid_size, kBlockSize, 0, stream>>>(
        team_cars,
        obs_dim,
        num_actions,
        team_idx,
        d_all_obs,
        d_all_masks,
        d_team_obs,
        d_team_masks);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_interleave_team_actions(
    int64_t num_envs,
    int64_t cars_per_env,
    int32_t new_team,
    const int64_t* d_new_actions,
    const int64_t* d_old_actions,
    int32_t* d_out_actions_i32,
    cudaStream_t stream)
{
    if (num_envs <= 0) {
        return;
    }
    if (cars_per_env < 2 || (cars_per_env % 2) != 0) {
        throw std::invalid_argument(
            "launch_interleave_team_actions requires even cars_per_env >= 2");
    }
    if (new_team != 0 && new_team != 1) {
        throw std::invalid_argument("launch_interleave_team_actions requires new_team in {0, 1}");
    }
    if (d_new_actions == nullptr || d_old_actions == nullptr || d_out_actions_i32 == nullptr) {
        throw std::invalid_argument("launch_interleave_team_actions received null pointer");
    }

    const int64_t total_cars = num_envs * cars_per_env;
    constexpr int kBlockSize = 256;
    const unsigned int grid_size = static_cast<unsigned int>(
        (total_cars + kBlockSize - 1) / kBlockSize);
    k_interleave_team_actions<<<grid_size, kBlockSize, 0, stream>>>(
        total_cars,
        new_team,
        d_new_actions,
        d_old_actions,
        d_out_actions_i32);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
