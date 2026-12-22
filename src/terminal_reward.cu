#include "gigalearn_cuda/terminal_reward.cuh"
#include "gigalearn_cuda/mechanic_detector.cuh"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace gigalearn_cuda {

namespace {

constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kWarpsPerBlock = kBlockSize / 32;  // 4
constexpr uint32_t kNumTelemetryFields = 7;

__host__ __device__ __forceinline__ bool has_active_mechanic_reward_terms(
    const RewardConfig& config) noexcept
{
    return config.flip_reset.weight != 0.0f ||
           config.double_tap.weight != 0.0f ||
           config.double_tap_goal.weight != 0.0f ||
           config.musty_flick.weight != 0.0f ||
           config.mechanical_goal.weight != 0.0f ||
           config.air_time.weight != 0.0f ||
           config.penalty_spin_without_touch.weight != 0.0f;
}

void validate_event_counters_car_buffers(const EventCountersSoA& counters, const char* fn_name) {
    if (!counters.prev_total_touches || !counters.prev_total_shots ||
        !counters.prev_total_saves || !counters.prev_total_goals ||
        !counters.prev_total_assists || !counters.delta_touches ||
        !counters.delta_shots || !counters.delta_saves ||
        !counters.delta_goals || !counters.delta_assists) {
        throw std::invalid_argument(std::string(fn_name) + ": null car counter buffer in EventCountersSoA");
    }
}

void validate_event_counters_env_buffers(const EventCountersSoA& counters, const char* fn_name) {
    if (!counters.ticks_since_touch || !counters.episode_ticks) {
        throw std::invalid_argument(std::string(fn_name) + ": null env tick buffer in EventCountersSoA");
    }
}

void validate_extended_snapshot_buffers(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const char* fn_name)
{
    if (!counters.prev_total_touches || !counters.prev_total_shots ||
        !counters.prev_total_saves || !counters.prev_total_goals ||
        !counters.prev_total_assists || !counters.prev_boost ||
        !counters.prev_is_demoed || !counters.prev_ball_vel_x ||
        !counters.prev_ball_vel_y || !counters.prev_ball_vel_z) {
        throw std::invalid_argument(std::string(fn_name) + ": null snapshot buffer in EventCountersSoA");
    }
    if (!ball.vel_x || !ball.vel_y || !ball.vel_z) {
        throw std::invalid_argument(std::string(fn_name) + ": BallStateSoA vel pointers must be non-null");
    }
    if (!cars.boost || !cars.is_demoed) {
        throw std::invalid_argument(std::string(fn_name) + ": CarStateSoA boost/is_demoed pointers must be non-null");
    }
}

void validate_extended_delta_buffers(
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const char* fn_name)
{
    validate_event_counters_car_buffers(counters, fn_name);
    validate_event_counters_env_buffers(counters, fn_name);
    if (!counters.prev_is_demoed || !counters.delta_demos ||
        !counters.air_dribble_streak || !counters.ticks_since_air_touch) {
        throw std::invalid_argument(std::string(fn_name) + ": null extended delta/streak buffer in EventCountersSoA");
    }
    if (!cars.is_on_ground || !cars.is_demoed || !cars.car_contact_other_car_id) {
        throw std::invalid_argument(std::string(fn_name) + ": CarStateSoA is_on_ground/is_demoed/car_contact_other_car_id must be non-null");
    }
}

uint32_t seconds_to_ticks_checked(float seconds, const char* field_name) {
    if (!std::isfinite(seconds) || seconds < 0.0f) {
        throw std::invalid_argument(std::string(field_name) + " must be finite and >= 0");
    }
    const long long ticks_ll =
        std::llround(static_cast<double>(seconds) * static_cast<double>(constants::TICK_RATE));
    if (ticks_ll <= 0) {
        return 0U;
    }
    if (ticks_ll >= static_cast<long long>((std::numeric_limits<uint32_t>::max)())) {
        return (std::numeric_limits<uint32_t>::max)();
    }
    return static_cast<uint32_t>(ticks_ll);
}

__device__ __forceinline__ uint32_t seconds_to_ticks_device(float seconds) {
    if (!isfinite(seconds) || seconds <= 0.0f) {
        return 0U;
    }
    const double scaled = static_cast<double>(seconds) * static_cast<double>(constants::TICK_RATE);
    if (scaled >= static_cast<double>(0xFFFFFFFFu)) {
        return 0xFFFFFFFFu;
    }
    const long long ticks_ll = llround(scaled);
    return (ticks_ll <= 0) ? 0U : static_cast<uint32_t>(ticks_ll);
}

__global__ void k_snapshot_pre_step(
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    uint32_t total_cars)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= total_cars) {
        return;
    }

    counters.prev_total_touches[c] = events.total_touches ? events.total_touches[c] : 0U;
    counters.prev_total_shots[c] = events.total_shots ? events.total_shots[c] : 0U;
    counters.prev_total_saves[c] = events.total_saves ? events.total_saves[c] : 0U;
    counters.prev_total_goals[c] = events.total_goals ? events.total_goals[c] : 0U;
    counters.prev_total_assists[c] = events.total_assists ? events.total_assists[c] : 0U;
}

__global__ void k_snapshot_pre_step_full(
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    uint32_t num_envs,
    uint32_t total_cars)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < num_envs) {
        counters.prev_ball_vel_x[c] = ball.vel_x[c];
        counters.prev_ball_vel_y[c] = ball.vel_y[c];
        counters.prev_ball_vel_z[c] = ball.vel_z[c];
    }
    if (c >= total_cars) {
        return;
    }

    counters.prev_total_touches[c] = events.total_touches ? events.total_touches[c] : 0U;
    counters.prev_total_shots[c] = events.total_shots ? events.total_shots[c] : 0U;
    counters.prev_total_saves[c] = events.total_saves ? events.total_saves[c] : 0U;
    counters.prev_total_goals[c] = events.total_goals ? events.total_goals[c] : 0U;
    counters.prev_total_assists[c] = events.total_assists ? events.total_assists[c] : 0U;

    counters.prev_boost[c] = cars.boost[c];
    counters.prev_is_demoed[c] = cars.is_demoed[c];
}

__device__ __forceinline__ void compute_deltas_and_terminals_env(
    uint32_t e,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    const TerminalConfig& config,
    bool update_extended,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint32_t no_touch_max_ticks,
    uint32_t timeout_max_ticks,
    uint32_t air_dribble_max_gap_ticks,
    uint8_t* __restrict__ d_terminated,
    uint8_t* __restrict__ d_truncated,
    uint8_t* __restrict__ d_reset_mask)
{
    bool any_touch = false;
    const uint32_t base_car = e * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = base_car + c;

        const uint32_t dtouches =
            (events.total_touches ? events.total_touches[car_idx] : 0U) -
            counters.prev_total_touches[car_idx];
        const uint32_t dshots =
            (events.total_shots ? events.total_shots[car_idx] : 0U) -
            counters.prev_total_shots[car_idx];
        const uint32_t dsaves =
            (events.total_saves ? events.total_saves[car_idx] : 0U) -
            counters.prev_total_saves[car_idx];
        const uint32_t dgoals =
            (events.total_goals ? events.total_goals[car_idx] : 0U) -
            counters.prev_total_goals[car_idx];
        const uint32_t dassists =
            (events.total_assists ? events.total_assists[car_idx] : 0U) -
            counters.prev_total_assists[car_idx];

        counters.delta_touches[car_idx] = dtouches;
        counters.delta_shots[car_idx] = dshots;
        counters.delta_saves[car_idx] = dsaves;
        counters.delta_goals[car_idx] = dgoals;
        counters.delta_assists[car_idx] = dassists;

        if (dtouches > 0U) {
            any_touch = true;
        }

        if (update_extended) {
            counters.delta_demos[car_idx] = 0U;

            const bool on_ground = (cars.is_on_ground[car_idx] != 0U);
            const bool is_demoed = (cars.is_demoed[car_idx] != 0U);
            if (on_ground || is_demoed) {
                counters.air_dribble_streak[car_idx] = 0U;
                counters.ticks_since_air_touch[car_idx] = 0U;
            } else {
                uint8_t streak = counters.air_dribble_streak[car_idx];
                uint32_t air_ticks = counters.ticks_since_air_touch[car_idx];
                if (dtouches > 0U) {
                    if (streak > 0U && air_ticks <= air_dribble_max_gap_ticks) {
                        streak = (streak < 255U) ? static_cast<uint8_t>(streak + 1U) : 255U;
                    } else {
                        streak = 1U;
                    }
                    air_ticks = 0U;
                } else if (streak > 0U) {
                    air_ticks += tick_skip;
                    if (air_ticks > air_dribble_max_gap_ticks) {
                        streak = 0U;
                        air_ticks = 0U;
                    }
                } else {
                    air_ticks = 0U;
                }
                counters.air_dribble_streak[car_idx] = streak;
                counters.ticks_since_air_touch[car_idx] = air_ticks;
            }
        }
    }

    if (update_extended) {
        for (uint32_t v = 0; v < cars_per_env; ++v) {
            const uint32_t victim_idx = base_car + v;
            if (counters.prev_is_demoed[victim_idx] == 0U && cars.is_demoed[victim_idx] != 0U) {
                for (uint32_t a = 0; a < cars_per_env; ++a) {
                    if (a == v) {
                        continue;
                    }
                    const uint32_t attacker_idx = base_car + a;
                    if (cars.car_contact_other_car_id[attacker_idx] == static_cast<int32_t>(victim_idx)) {
                        counters.delta_demos[attacker_idx] += 1U;
                        break;
                    }
                }
            }
        }
    }

    const uint32_t no_touch_ticks =
        any_touch ? 0U : (counters.ticks_since_touch[e] + tick_skip);
    counters.ticks_since_touch[e] = no_touch_ticks;

    const uint32_t ep_ticks = counters.episode_ticks[e] + tick_skip;
    counters.episode_ticks[e] = ep_ticks;

    const bool goal_hit =
        config.use_goal_score && (arena.is_goal != nullptr) && (arena.is_goal[e] != 0);
    const bool oob_hit =
        config.terminate_on_oob && (arena.is_out_of_bounds != nullptr) &&
        (arena.is_out_of_bounds[e] != 0);
    const bool term = goal_hit || oob_hit;

    const bool no_touch_trunc =
        config.use_no_touch && (!any_touch) && (no_touch_ticks >= no_touch_max_ticks);
    const bool timeout_trunc =
        config.use_timeout && (ep_ticks >= timeout_max_ticks);
    const bool trunc = no_touch_trunc || timeout_trunc;

    const uint8_t term_u8 = term ? 1U : 0U;
    const uint8_t trunc_u8 = (trunc && !term) ? 1U : 0U;

    d_terminated[e] = term_u8;
    d_truncated[e] = trunc_u8;
    if (d_reset_mask != nullptr) {
        d_reset_mask[e] = static_cast<uint8_t>(term_u8 | trunc_u8);
    }
}

__global__ void k_compute_deltas_and_terminals(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    TerminalConfig config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint32_t no_touch_max_ticks,
    uint32_t timeout_max_ticks,
    uint8_t* __restrict__ d_terminated,
    uint8_t* __restrict__ d_truncated,
    uint8_t* __restrict__ d_reset_mask)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }

    const rocketsim_cuda::CarStateSoA empty_cars{};
    compute_deltas_and_terminals_env(
        e,
        arena,
        empty_cars,
        events,
        counters,
        config,
        false,
        cars_per_env,
        tick_skip,
        no_touch_max_ticks,
        timeout_max_ticks,
        0U,
        d_terminated,
        d_truncated,
        d_reset_mask);
}

__global__ void k_compute_deltas_and_terminals_ext(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::CarStateSoA cars,
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    TerminalConfig config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint32_t no_touch_max_ticks,
    uint32_t timeout_max_ticks,
    uint32_t air_dribble_max_gap_ticks,
    uint8_t* __restrict__ d_terminated,
    uint8_t* __restrict__ d_truncated,
    uint8_t* __restrict__ d_reset_mask)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }

    compute_deltas_and_terminals_env(
        e,
        arena,
        cars,
        events,
        counters,
        config,
        true,
        cars_per_env,
        tick_skip,
        no_touch_max_ticks,
        timeout_max_ticks,
        air_dribble_max_gap_ticks,
        d_terminated,
        d_truncated,
        d_reset_mask);
}

__global__ void k_compute_deltas_and_terminals_device(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::CarStateSoA cars,
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    const TerminalConfig* __restrict__ d_terminal_cfg,
    const RewardConfig* __restrict__ d_reward_cfg,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    uint8_t* __restrict__ d_terminated,
    uint8_t* __restrict__ d_truncated,
    uint8_t* __restrict__ d_reset_mask)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }

    const TerminalConfig tcfg = *d_terminal_cfg;
    const RewardConfig rcfg = *d_reward_cfg;
    const uint32_t no_touch_max_ticks =
        tcfg.use_no_touch ? seconds_to_ticks_device(tcfg.no_touch_max_time) : 0U;
    const uint32_t timeout_max_ticks =
        tcfg.use_timeout ? seconds_to_ticks_device(tcfg.timeout_seconds) : 0U;
    const uint32_t air_dribble_max_gap_ticks =
        seconds_to_ticks_device(rcfg.air_dribble.max_gap_seconds);

    compute_deltas_and_terminals_env(
        e,
        arena,
        cars,
        events,
        counters,
        tcfg,
        true,
        cars_per_env,
        tick_skip,
        no_touch_max_ticks,
        timeout_max_ticks,
        air_dribble_max_gap_ticks,
        d_terminated,
        d_truncated,
        d_reset_mask);
}

__device__ __forceinline__ void accumulate_reward_term(
    float (&total_reward)[constants::MAX_CARS_PER_ENV],
    const float (&term_vals)[constants::MAX_CARS_PER_ENV],
    const uint8_t (&car_team)[constants::MAX_CARS_PER_ENV],
    const uint32_t (&count_team)[2],
    uint32_t cars_per_env,
    float weight,
    const ZeroSumTermConfig& zs)
{
    if (zs.enabled) {
        float sum_team[2] = {0.0f, 0.0f};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            sum_team[car_team[c]] += term_vals[c];
        }
        const float avg_team[2] = {
            sum_team[0] / fmaxf(static_cast<float>(count_team[0]), 1.0f),
            sum_team[1] / fmaxf(static_cast<float>(count_team[1]), 1.0f)
        };
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint8_t t = car_team[c];
            const float zs_val =
                term_vals[c] * (1.0f - zs.team_spirit) +
                avg_team[t] * zs.team_spirit -
                avg_team[1U - t] * zs.opponent_scale;
            total_reward[c] += weight * zs_val;
        }
    } else {
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            total_reward[c] += weight * term_vals[c];
        }
    }
}

__device__ __forceinline__ void accumulate_binary_reward(
    float (&total_reward)[constants::MAX_CARS_PER_ENV],
    const float (&raw)[constants::MAX_CARS_PER_ENV],
    const uint8_t (&car_team)[constants::MAX_CARS_PER_ENV],
    const uint32_t (&count_team)[2],
    uint32_t cars_per_env,
    float weight,
    const ZeroSumTermConfig& zs,
    bool subtract,
    float* telemetry_slot)
{
    if (subtract) {
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            term[c] = -raw[c];
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env, weight, zs);
    } else {
        accumulate_reward_term(
            total_reward, raw, car_team, count_team, cars_per_env, weight, zs);
    }
    if (telemetry_slot != nullptr) {
        float sum = 0.0f;
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            sum += weight * raw[c];
        }
        *telemetry_slot += sum;
    }
}

__device__ __forceinline__ void reduce_and_atomic_add_telemetry(
    const float (&local)[kNumTelemetryFields],
    float (&warp_sums)[kNumTelemetryFields][kWarpsPerBlock],
    RewardTermTelemetry* __restrict__ d_telemetry)
{
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int f = 0; f < static_cast<int>(kNumTelemetryFields); ++f) {
        float v = local[f];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (lane == 0u) {
            warp_sums[f][warp] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x < kNumTelemetryFields) {
        const int f = static_cast<int>(threadIdx.x);
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < kWarpsPerBlock; ++w) {
            sum += warp_sums[f][w];
        }
        if (sum != 0.0f) {
            switch (f) {
            case 0: atomicAdd(&d_telemetry->sum_reward_flip_reset, sum); break;
            case 1: atomicAdd(&d_telemetry->sum_reward_double_tap, sum); break;
            case 2: atomicAdd(&d_telemetry->sum_reward_double_tap_goal, sum); break;
            case 3: atomicAdd(&d_telemetry->sum_reward_musty_flick, sum); break;
            case 4: atomicAdd(&d_telemetry->sum_reward_mechanical_goal, sum); break;
            case 5: atomicAdd(&d_telemetry->sum_reward_air_time, sum); break;
            case 6: atomicAdd(&d_telemetry->sum_penalty_spin_without_touch, sum); break;
            default: break;
            }
        }
    }
}

__device__ __forceinline__ void compute_rewards_fused_env(
    uint32_t e,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const RewardConfig& config,
    uint32_t cars_per_env,
    float* __restrict__ d_rewards,
    const MechanicStepEvents* __restrict__ d_step_events,
    float* __restrict__ local_telemetry)
{
    const uint32_t base_car = e * cars_per_env;
    uint8_t car_team[constants::MAX_CARS_PER_ENV] = {};
    uint32_t count_team[2] = {0U, 0U};
    float total_reward[constants::MAX_CARS_PER_ENV] = {};

    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = base_car + c;
        const uint8_t raw_team =
            cars.team ? cars.team[car_idx] : static_cast<uint8_t>(c & 1U);
        const uint8_t t = (raw_team == 1U) ? 1U : 0U;
        car_team[c] = t;
        count_team[t] += 1U;
    }

    // 1. GoalReward
    if (config.goal.weight != 0.0f) {
        const bool is_goal = (arena.is_goal != nullptr) && (arena.is_goal[e] != 0);
        if (is_goal) {
            const uint8_t scoring_team =
                (arena.scoring_team != nullptr) ? arena.scoring_team[e] : 0U;
            float term[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                term[c] = (car_team[c] == scoring_team) ? 1.0f : config.goal.concede_scale;
            }
            accumulate_reward_term(
                total_reward, term, car_team, count_team, cars_per_env,
                config.goal.weight, config.goal.zero_sum);
        }
    }

    // 2. TouchReward
    if (config.touch.weight != 0.0f) {
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            term[c] = (counters.delta_touches[car_idx] > 0U) ? 1.0f : 0.0f;
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.touch.weight, config.touch.zero_sum);
    }

    // 3. EventReward
    if (config.event.weight != 0.0f) {
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            term[c] =
                config.event.touch_w * static_cast<float>(counters.delta_touches[car_idx]) +
                config.event.shot_w * static_cast<float>(counters.delta_shots[car_idx]) +
                config.event.save_w * static_cast<float>(counters.delta_saves[car_idx]) +
                config.event.goal_w * static_cast<float>(counters.delta_goals[car_idx]) +
                config.event.assist_w * static_cast<float>(counters.delta_assists[car_idx]);
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.event.weight, config.event.zero_sum);
    }

    const bool need_ball_pos =
        (config.velocity_ball_to_goal.weight != 0.0f) ||
        (config.velocity_player_to_ball.weight != 0.0f) ||
        (config.align_ball_goal.weight != 0.0f) ||
        (config.air_touch.weight != 0.0f) ||
        (config.air_dribble.weight != 0.0f) ||
        (config.ball_speed.weight != 0.0f);

    float ball_px = 0.0f;
    float ball_py = 0.0f;
    float ball_pz = 0.0f;
    if (need_ball_pos) {
        ball_px = ball.pos_x[e];
        ball_py = ball.pos_y[e];
        ball_pz = ball.pos_z[e];
    }

    const bool need_ball_goal_dir =
        (config.velocity_ball_to_goal.weight != 0.0f) ||
        (config.air_dribble.weight != 0.0f) ||
        (config.ball_speed.weight != 0.0f);

    float ball_vx = 0.0f;
    float ball_vy = 0.0f;
    float ball_vz = 0.0f;
    float dot_to_orange = 0.0f;
    float dot_to_blue = 0.0f;
    if (need_ball_goal_dir) {
        ball_vx = ball.vel_x[e];
        ball_vy = ball.vel_y[e];
        ball_vz = ball.vel_z[e];

        const float dox = constants::ORANGE_GOAL_BACK.x - ball_px;
        const float doy = constants::ORANGE_GOAL_BACK.y - ball_py;
        const float doz = constants::ORANGE_GOAL_BACK.z - ball_pz;
        const float inv_do = rsqrtf(fmaxf(dox * dox + doy * doy + doz * doz, 1e-16f));
        dot_to_orange = (dox * ball_vx + doy * ball_vy + doz * ball_vz) * inv_do;

        const float dbx = constants::BLUE_GOAL_BACK.x - ball_px;
        const float dby = constants::BLUE_GOAL_BACK.y - ball_py;
        const float dbz = constants::BLUE_GOAL_BACK.z - ball_pz;
        const float inv_db = rsqrtf(fmaxf(dbx * dbx + dby * dby + dbz * dbz, 1e-16f));
        dot_to_blue = (dbx * ball_vx + dby * ball_vy + dbz * ball_vz) * inv_db;
    }

    // 4. VelocityBallToGoalReward
    if (config.velocity_ball_to_goal.weight != 0.0f) {
        constexpr float kInvBallMaxSpeed = 1.0f / constants::BALL_MAX_SPEED;
        const float r_orange = dot_to_orange * kInvBallMaxSpeed;
        const float r_blue = dot_to_blue * kInvBallMaxSpeed;

        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const bool target_orange =
                (car_team[c] == 0U) ^ config.velocity_ball_to_goal.own_goal;
            term[c] = target_orange ? r_orange : r_blue;
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.velocity_ball_to_goal.weight, config.velocity_ball_to_goal.zero_sum);
    }

    // 5. VelocityPlayerToBallReward
    if (config.velocity_player_to_ball.weight != 0.0f) {
        constexpr float kInvCarMaxSpeed = 1.0f / constants::CAR_MAX_SPEED;
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            const float dx = ball_px - cars.pos_x[car_idx];
            const float dy = ball_py - cars.pos_y[car_idx];
            const float dz = ball_pz - cars.pos_z[car_idx];
            const float inv_d = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-16f));

            const float vx = cars.vel_x[car_idx];
            const float vy = cars.vel_y[car_idx];
            const float vz = cars.vel_z[car_idx];
            term[c] = (dx * vx + dy * vy + dz * vz) * inv_d * kInvCarMaxSpeed;
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.velocity_player_to_ball.weight, config.velocity_player_to_ball.zero_sum);
    }

    // 6. AlignBallGoalReward
    if (config.align_ball_goal.weight != 0.0f) {
        const float denom = config.align_ball_goal.defense + config.align_ball_goal.offense;
        if (denom != 0.0f) {
            const float btox = constants::ORANGE_GOAL_BACK.x - ball_px;
            const float btoy = constants::ORANGE_GOAL_BACK.y - ball_py;
            const float btoz = constants::ORANGE_GOAL_BACK.z - ball_pz;
            const float inv_bto = rsqrtf(fmaxf(btox * btox + btoy * btoy + btoz * btoz, 1e-16f));
            const float ubtox = btox * inv_bto;
            const float ubtoy = btoy * inv_bto;
            const float ubtoz = btoz * inv_bto;

            const float btbx = constants::BLUE_GOAL_BACK.x - ball_px;
            const float btby = constants::BLUE_GOAL_BACK.y - ball_py;
            const float btbz = constants::BLUE_GOAL_BACK.z - ball_pz;
            const float inv_btb = rsqrtf(fmaxf(btbx * btbx + btby * btby + btbz * btbz, 1e-16f));
            const float ubtbx = btbx * inv_btb;
            const float ubtby = btby * inv_btb;
            const float ubtbz = btbz * inv_btb;

            const float inv_denom = 1.0f / denom;
            float term[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const uint32_t car_idx = base_car + c;
                const float cpx = cars.pos_x[car_idx];
                const float cpy = cars.pos_y[car_idx];
                const float cpz = cars.pos_z[car_idx];

                const float c2bx = ball_px - cpx;
                const float c2by = ball_py - cpy;
                const float c2bz = ball_pz - cpz;
                const float inv_c2b = rsqrtf(fmaxf(c2bx * c2bx + c2by * c2by + c2bz * c2bz, 1e-16f));
                const float uc2bx = c2bx * inv_c2b;
                const float uc2by = c2by * inv_c2b;
                const float uc2bz = c2bz * inv_c2b;

                const bool is_blue = (car_team[c] == 0U);
                const float target_dir_x = is_blue ? ubtox : ubtbx;
                const float target_dir_y = is_blue ? ubtoy : ubtby;
                const float target_dir_z = is_blue ? ubtoz : ubtbz;

                const float own_gx =
                    is_blue ? constants::BLUE_GOAL_BACK.x : constants::ORANGE_GOAL_BACK.x;
                const float own_gy =
                    is_blue ? constants::BLUE_GOAL_BACK.y : constants::ORANGE_GOAL_BACK.y;
                const float own_gz =
                    is_blue ? constants::BLUE_GOAL_BACK.z : constants::ORANGE_GOAL_BACK.z;

                const float o2cx = cpx - own_gx;
                const float o2cy = cpy - own_gy;
                const float o2cz = cpz - own_gz;
                const float inv_o2c = rsqrtf(fmaxf(o2cx * o2cx + o2cy * o2cy + o2cz * o2cz, 1e-16f));
                const float uo2cx = o2cx * inv_o2c;
                const float uo2cy = o2cy * inv_o2c;
                const float uo2cz = o2cz * inv_o2c;

                const float offense_align =
                    uc2bx * target_dir_x + uc2by * target_dir_y + uc2bz * target_dir_z;
                const float defense_align =
                    uo2cx * uc2bx + uo2cy * uc2by + uo2cz * uc2bz;

                term[c] = (config.align_ball_goal.defense * defense_align +
                           config.align_ball_goal.offense * offense_align) *
                          inv_denom;
            }
            accumulate_reward_term(
                total_reward, term, car_team, count_team, cars_per_env,
                config.align_ball_goal.weight, config.align_ball_goal.zero_sum);
        }
    }

    // 7. SaveBoostReward
    if (config.save_boost.weight != 0.0f) {
        constexpr float kInvBoostMax = 1.0f / constants::BOOST_MAX;
        const float exp_val = config.save_boost.exponent;
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            const float raw_b = cars.boost ? cars.boost[car_idx] : 0.0f;
            const float b = fminf(fmaxf(raw_b * kInvBoostMax, 0.0f), 1.0f);
            float val = 0.0f;
            if (exp_val == 0.5f) {
                val = sqrtf(b);
            } else if (exp_val == 1.0f) {
                val = b;
            } else {
                const float p = powf(b, exp_val);
                val = isfinite(p) ? fminf(fmaxf(p, 0.0f), 1.0f) : 0.0f;
            }
            term[c] = val;
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.save_boost.weight, config.save_boost.zero_sum);
    }

    // 8. AirTouchReward
    if (config.air_touch.weight != 0.0f) {
        const float height_range = fmaxf(config.air_touch.max_height - config.air_touch.min_height, 1.0f);
        const float min_car_z = 0.6f * config.air_touch.min_height;
        float term[constants::MAX_CARS_PER_ENV] = {};
        if (ball_pz >= config.air_touch.min_height) {
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const uint32_t car_idx = base_car + c;
                if (counters.delta_touches[car_idx] > 0U &&
                    cars.pos_z[car_idx] >= min_car_z &&
                    (cars.is_on_ground == nullptr || cars.is_on_ground[car_idx] == 0U))
                {
                    term[c] = fminf(
                        fmaxf((ball_pz - config.air_touch.min_height) / height_range, 0.1f),
                        1.0f);
                }
            }
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.air_touch.weight, config.air_touch.zero_sum);
    }

    // 9. AirDribbleReward (anti-bounce-farming gated)
    if (config.air_dribble.weight != 0.0f) {
        const float max_dist_sq = config.air_dribble.max_ball_dist * config.air_dribble.max_ball_dist;
        const float streak_denom = fmaxf(
            static_cast<float>(config.air_dribble.max_streak > 1U ? config.air_dribble.max_streak - 1U : 1U),
            1.0f);
        float term[constants::MAX_CARS_PER_ENV] = {};
        if (ball_pz >= config.air_dribble.min_height) {
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const uint32_t car_idx = base_car + c;
                const uint8_t streak = counters.air_dribble_streak[car_idx];
                if (counters.delta_touches[car_idx] > 0U &&
                    (cars.is_on_ground == nullptr || cars.is_on_ground[car_idx] == 0U) &&
                    streak >= 2U)
                {
                    const float dx = ball_px - cars.pos_x[car_idx];
                    const float dy = ball_py - cars.pos_y[car_idx];
                    const float dz = ball_pz - cars.pos_z[car_idx];
                    const float dist_sq = dx * dx + dy * dy + dz * dz;
                    const float dot_opp = (car_team[c] == 0U) ? dot_to_orange : dot_to_blue;
                    if (dist_sq <= max_dist_sq && dot_opp > config.air_dribble.min_goal_progress) {
                        term[c] = fminf(static_cast<float>(streak - 1U) / streak_denom, 1.0f);
                    }
                }
            }
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.air_dribble.weight, config.air_dribble.zero_sum);
    }

    // 10. BallSpeedReward
    if (config.ball_speed.weight != 0.0f) {
        const float dvx = ball_vx - counters.prev_ball_vel_x[e];
        const float dvy = ball_vy - counters.prev_ball_vel_y[e];
        const float dvz = ball_vz - counters.prev_ball_vel_z[e];
        const float dv_sq = dvx * dvx + dvy * dvy + dvz * dvz;
        const float min_hit_sq = config.ball_speed.min_hit_speed * config.ball_speed.min_hit_speed;
        float term[constants::MAX_CARS_PER_ENV] = {};
        if (dv_sq >= min_hit_sq) {
            const float inv_max_speed = 1.0f / fmaxf(config.ball_speed.max_speed, 1.0f);
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const uint32_t car_idx = base_car + c;
                if (counters.delta_touches[car_idx] > 0U) {
                    const float dot_opp = (car_team[c] == 0U) ? dot_to_orange : dot_to_blue;
                    term[c] = fminf(fmaxf(dot_opp, 0.0f) * inv_max_speed, 1.0f);
                }
            }
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.ball_speed.weight, config.ball_speed.zero_sum);
    }

    // 11. BoostPickupReward (excludes demo respawn)
    if (config.boost_pickup.weight != 0.0f) {
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            const bool was_demoed = (counters.prev_is_demoed[car_idx] != 0U);
            const bool now_demoed = (cars.is_demoed != nullptr && cars.is_demoed[car_idx] != 0U);
            if (!was_demoed && !now_demoed) {
                const float cur_b = cars.boost ? fminf(fmaxf(cars.boost[car_idx], 0.0f), constants::BOOST_MAX) : 0.0f;
                const float prev_b = fminf(fmaxf(counters.prev_boost[car_idx], 0.0f), constants::BOOST_MAX);
                if (cur_b > prev_b) {
                    term[c] = sqrtf(cur_b * 0.01f) - sqrtf(prev_b * 0.01f);
                }
            }
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.boost_pickup.weight, config.boost_pickup.zero_sum);
    }

    // 12. DemoReward
    if (config.demo.weight != 0.0f) {
        float term[constants::MAX_CARS_PER_ENV] = {};
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            const float got_demo = static_cast<float>(counters.delta_demos[car_idx]);
            const bool newly_demoed =
                (counters.prev_is_demoed[car_idx] == 0U) &&
                (cars.is_demoed != nullptr && cars.is_demoed[car_idx] != 0U);
            term[c] = got_demo + config.demo.demoed_scale * (newly_demoed ? 1.0f : 0.0f);
        }
        accumulate_reward_term(
            total_reward, term, car_team, count_team, cars_per_env,
            config.demo.weight, config.demo.zero_sum);
    }

    // 13-19. Phase 5C mechanic-event rewards, air-time and spin penalty.
    // All step flags come from the detector kernel (single source of truth).
    if (d_step_events != nullptr) {
        const MechanicStepEvents* __restrict__ ev = d_step_events + base_car;

        // 13. FlipResetReward
        if (config.flip_reset.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].flip_reset_event != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.flip_reset.weight, config.flip_reset.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[0] : nullptr);
        }

        // 14. DoubleTapReward
        if (config.double_tap.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].double_tap_event != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.double_tap.weight, config.double_tap.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[1] : nullptr);
        }

        // 15. DoubleTapGoalReward
        if (config.double_tap_goal.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].double_tap_goal_event != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.double_tap_goal.weight, config.double_tap_goal.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[2] : nullptr);
        }

        // 16. MustyFlickReward
        if (config.musty_flick.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].musty_event != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.musty_flick.weight, config.musty_flick.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[3] : nullptr);
        }

        // 17. MechanicalGoalReward
        if (config.mechanical_goal.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].mechanical_goal_event != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.mechanical_goal.weight, config.mechanical_goal.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[4] : nullptr);
        }

        // 18. AirTimeReward (gate already baked into step_events.air_time_step)
        if (config.air_time.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].air_time_step != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.air_time.weight, config.air_time.zero_sum, false,
                (local_telemetry != nullptr) ? &local_telemetry[5] : nullptr);
        }

        // 19. SpinWithoutTouchPenalty (subtracted; telemetry is positive magnitude)
        if (config.penalty_spin_without_touch.weight != 0.0f) {
            float raw[constants::MAX_CARS_PER_ENV] = {};
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                raw[c] = (ev[c].spin_without_touch_step != 0u) ? 1.0f : 0.0f;
            }
            accumulate_binary_reward(
                total_reward, raw, car_team, count_team, cars_per_env,
                config.penalty_spin_without_touch.weight,
                config.penalty_spin_without_touch.zero_sum, true,
                (local_telemetry != nullptr) ? &local_telemetry[6] : nullptr);
        }
    }

    for (uint32_t c = 0; c < cars_per_env; ++c) {
        d_rewards[base_car + c] = total_reward[c];
    }
}

__global__ void k_compute_rewards_fused(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    EventCountersSoA counters,
    RewardConfig config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* __restrict__ d_rewards,
    const MechanicStepEvents* __restrict__ d_step_events,
    RewardTermTelemetry* __restrict__ d_telemetry)
{
    __shared__ float telemetry_warp_sums[kNumTelemetryFields][kWarpsPerBlock];
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    float local_telemetry[kNumTelemetryFields] = {};
    if (e < num_envs) {
        compute_rewards_fused_env(
            e, arena, ball, cars, counters, config, cars_per_env, d_rewards,
            d_step_events,
            (d_telemetry != nullptr) ? local_telemetry : nullptr);
    }
    if (d_telemetry != nullptr && d_step_events != nullptr &&
        has_active_mechanic_reward_terms(config)) {
        reduce_and_atomic_add_telemetry(local_telemetry, telemetry_warp_sums, d_telemetry);
    }
}

__global__ void k_compute_rewards_fused_device(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    EventCountersSoA counters,
    const RewardConfig* __restrict__ d_config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* __restrict__ d_rewards,
    const MechanicStepEvents* __restrict__ d_step_events,
    RewardTermTelemetry* __restrict__ d_telemetry)
{
    __shared__ float telemetry_warp_sums[kNumTelemetryFields][kWarpsPerBlock];
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const RewardConfig config = *d_config;
    float local_telemetry[kNumTelemetryFields] = {};
    if (e < num_envs) {
        compute_rewards_fused_env(
            e, arena, ball, cars, counters, config, cars_per_env, d_rewards,
            d_step_events,
            (d_telemetry != nullptr) ? local_telemetry : nullptr);
    }
    if (d_telemetry != nullptr && d_step_events != nullptr &&
        has_active_mechanic_reward_terms(config)) {
        reduce_and_atomic_add_telemetry(local_telemetry, telemetry_warp_sums, d_telemetry);
    }
}

__global__ void k_reset_terminal_reward_state_masked(
    const uint8_t* __restrict__ d_mask,
    rocketsim_cuda::GameEventTrackerCarEventsSoA events,
    EventCountersSoA counters,
    uint32_t num_envs,
    uint32_t cars_per_env)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }
    if (d_mask != nullptr && d_mask[e] == 0) {
        return;
    }

    counters.ticks_since_touch[e] = 0U;
    counters.episode_ticks[e] = 0U;
    if (counters.prev_ball_vel_x) counters.prev_ball_vel_x[e] = 0.0f;
    if (counters.prev_ball_vel_y) counters.prev_ball_vel_y[e] = 0.0f;
    if (counters.prev_ball_vel_z) counters.prev_ball_vel_z[e] = 0.0f;

    const uint32_t base_car = e * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = base_car + c;

        counters.delta_touches[car_idx] = 0U;
        counters.delta_shots[car_idx] = 0U;
        counters.delta_saves[car_idx] = 0U;
        counters.delta_goals[car_idx] = 0U;
        counters.delta_assists[car_idx] = 0U;
        if (counters.delta_demos) counters.delta_demos[car_idx] = 0U;

        if (counters.air_dribble_streak) counters.air_dribble_streak[car_idx] = 0U;
        if (counters.ticks_since_air_touch) counters.ticks_since_air_touch[car_idx] = 0U;
        if (counters.prev_boost) counters.prev_boost[car_idx] = 0.0f;
        if (counters.prev_is_demoed) counters.prev_is_demoed[car_idx] = 0U;

        counters.prev_total_touches[car_idx] = events.total_touches ? events.total_touches[car_idx] : 0U;
        counters.prev_total_shots[car_idx] = events.total_shots ? events.total_shots[car_idx] : 0U;
        counters.prev_total_saves[car_idx] = events.total_saves ? events.total_saves[car_idx] : 0U;
        counters.prev_total_goals[car_idx] = events.total_goals ? events.total_goals[car_idx] : 0U;
        counters.prev_total_assists[car_idx] = events.total_assists ? events.total_assists[car_idx] : 0U;
    }
}

} // namespace

void launch_snapshot_pre_step(
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t total_cars,
    cudaStream_t stream)
{
    if (total_cars == 0) {
        return;
    }
    if (!counters.prev_total_touches || !counters.prev_total_shots ||
        !counters.prev_total_saves || !counters.prev_total_goals ||
        !counters.prev_total_assists) {
        throw std::invalid_argument(
            "launch_snapshot_pre_step: null prev_total_* pointer in EventCountersSoA");
    }

    const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;
    k_snapshot_pre_step<<<grid_size, kBlockSize, 0, stream>>>(
        events, counters, total_cars);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_snapshot_pre_step(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_snapshot_pre_step: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (num_envs > (std::numeric_limits<uint32_t>::max)() / cars_per_env) {
        throw std::invalid_argument("launch_snapshot_pre_step: total_cars overflows uint32_t");
    }
    validate_extended_snapshot_buffers(ball, cars, counters, "launch_snapshot_pre_step");

    const uint32_t total_cars = num_envs * cars_per_env;
    const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;
    k_snapshot_pre_step_full<<<grid_size, kBlockSize, 0, stream>>>(
        ball, cars, events, counters, num_envs, total_cars);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    validate_event_counters_car_buffers(counters, "launch_compute_deltas_and_terminals");
    validate_event_counters_env_buffers(counters, "launch_compute_deltas_and_terminals");
    if (!d_terminated || !d_truncated) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals: d_terminated and d_truncated must be non-null");
    }

    const uint32_t no_touch_max_ticks = config.use_no_touch
        ? seconds_to_ticks_checked(config.no_touch_max_time, "TerminalConfig::no_touch_max_time")
        : 0U;
    const uint32_t timeout_max_ticks = config.use_timeout
        ? seconds_to_ticks_checked(config.timeout_seconds, "TerminalConfig::timeout_seconds")
        : 0U;

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_compute_deltas_and_terminals<<<grid_size, kBlockSize, 0, stream>>>(
        arena,
        events,
        counters,
        config,
        num_envs,
        cars_per_env,
        tick_skip,
        no_touch_max_ticks,
        timeout_max_ticks,
        d_terminated,
        d_truncated,
        d_reset_mask);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    validate_extended_delta_buffers(cars, counters, "launch_compute_deltas_and_terminals");
    if (!d_terminated || !d_truncated) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals: d_terminated and d_truncated must be non-null");
    }

    const uint32_t no_touch_max_ticks = terminal_cfg.use_no_touch
        ? seconds_to_ticks_checked(terminal_cfg.no_touch_max_time, "TerminalConfig::no_touch_max_time")
        : 0U;
    const uint32_t timeout_max_ticks = terminal_cfg.use_timeout
        ? seconds_to_ticks_checked(terminal_cfg.timeout_seconds, "TerminalConfig::timeout_seconds")
        : 0U;
    const uint32_t air_dribble_max_gap_ticks = seconds_to_ticks_checked(
        reward_cfg.air_dribble.max_gap_seconds, "AirDribbleRewardConfig::max_gap_seconds");

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_compute_deltas_and_terminals_ext<<<grid_size, kBlockSize, 0, stream>>>(
        arena,
        cars,
        events,
        counters,
        terminal_cfg,
        num_envs,
        cars_per_env,
        tick_skip,
        no_touch_max_ticks,
        timeout_max_ticks,
        air_dribble_max_gap_ticks,
        d_terminated,
        d_truncated,
        d_reset_mask);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals_device: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    validate_extended_delta_buffers(cars, counters, "launch_compute_deltas_and_terminals_device");
    if (!d_terminal_cfg || !d_reward_cfg) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals_device: d_terminal_cfg and d_reward_cfg must be non-null");
    }
    if (!d_terminated || !d_truncated) {
        throw std::invalid_argument(
            "launch_compute_deltas_and_terminals_device: d_terminated and d_truncated must be non-null");
    }

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_compute_deltas_and_terminals_device<<<grid_size, kBlockSize, 0, stream>>>(
        arena,
        cars,
        events,
        counters,
        d_terminal_cfg,
        d_reward_cfg,
        num_envs,
        cars_per_env,
        tick_skip,
        d_terminated,
        d_truncated,
        d_reset_mask);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    const MechanicStepEvents* d_step_events,
    RewardTermTelemetry* d_telemetry)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (!d_rewards) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: d_rewards must be non-null");
    }
    if ((config.touch.weight != 0.0f || config.event.weight != 0.0f ||
         config.air_touch.weight != 0.0f || config.air_dribble.weight != 0.0f ||
         config.ball_speed.weight != 0.0f) &&
        (!counters.delta_touches || !counters.delta_shots ||
         !counters.delta_saves || !counters.delta_goals || !counters.delta_assists)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: delta_* pointers must be non-null when touch/event/air/ball_speed rewards are active");
    }
    if ((config.velocity_ball_to_goal.weight != 0.0f ||
         config.velocity_player_to_ball.weight != 0.0f ||
         config.align_ball_goal.weight != 0.0f ||
         config.air_touch.weight != 0.0f ||
         config.air_dribble.weight != 0.0f ||
         config.ball_speed.weight != 0.0f) &&
        (!ball.pos_x || !ball.pos_y || !ball.pos_z ||
         !ball.vel_x || !ball.vel_y || !ball.vel_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: BallStateSoA pos/vel pointers must be non-null");
    }
    if ((config.velocity_player_to_ball.weight != 0.0f ||
         config.align_ball_goal.weight != 0.0f ||
         config.air_touch.weight != 0.0f ||
         config.air_dribble.weight != 0.0f) &&
        (!cars.pos_x || !cars.pos_y || !cars.pos_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: CarStateSoA pos pointers must be non-null");
    }
    if (config.velocity_player_to_ball.weight != 0.0f &&
        (!cars.vel_x || !cars.vel_y || !cars.vel_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: CarStateSoA vel pointers must be non-null");
    }
    if (config.air_dribble.weight != 0.0f && !counters.air_dribble_streak) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: air_dribble_streak must be non-null when air_dribble is active");
    }
    if (config.ball_speed.weight != 0.0f &&
        (!counters.prev_ball_vel_x || !counters.prev_ball_vel_y || !counters.prev_ball_vel_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: prev_ball_vel_* must be non-null when ball_speed is active");
    }
    if (config.boost_pickup.weight != 0.0f &&
        (!counters.prev_boost || !counters.prev_is_demoed || !cars.boost || !cars.is_demoed)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: prev_boost/prev_is_demoed/cars.boost/cars.is_demoed must be non-null when boost_pickup is active");
    }
    if (config.demo.weight != 0.0f &&
        (!counters.delta_demos || !counters.prev_is_demoed || !cars.is_demoed)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: delta_demos/prev_is_demoed/cars.is_demoed must be non-null when demo is active");
    }
    if (has_active_mechanic_reward_terms(config) && !d_step_events) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: d_step_events must be non-null when mechanic/air_time/penalty rewards are active");
    }

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_compute_rewards_fused<<<grid_size, kBlockSize, 0, stream>>>(
        arena,
        ball,
        cars,
        counters,
        config,
        num_envs,
        cars_per_env,
        d_rewards,
        d_step_events,
        d_telemetry);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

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
    const MechanicStepEvents* d_step_events,
    RewardTermTelemetry* d_telemetry)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused_device: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (!d_config || !d_rewards) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused_device: d_config and d_rewards must be non-null");
    }
    if (!ball.pos_x || !ball.pos_y || !ball.pos_z ||
        !ball.vel_x || !ball.vel_y || !ball.vel_z) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused_device: BallStateSoA pos/vel pointers must be non-null");
    }
    if (!cars.pos_x || !cars.pos_y || !cars.pos_z ||
        !cars.vel_x || !cars.vel_y || !cars.vel_z ||
        !cars.boost || !cars.is_on_ground || !cars.is_demoed) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused_device: CarStateSoA pos/vel/boost/is_on_ground/is_demoed pointers must be non-null");
    }
    validate_event_counters_car_buffers(counters, "launch_compute_rewards_fused_device");
    if (!counters.prev_boost || !counters.prev_is_demoed ||
        !counters.prev_ball_vel_x || !counters.prev_ball_vel_y || !counters.prev_ball_vel_z ||
        !counters.delta_demos || !counters.air_dribble_streak) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused_device: all extended EventCountersSoA buffers must be non-null");
    }

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_compute_rewards_fused_device<<<grid_size, kBlockSize, 0, stream>>>(
        arena,
        ball,
        cars,
        counters,
        d_config,
        num_envs,
        cars_per_env,
        d_rewards,
        d_step_events,
        d_telemetry);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_reset_terminal_reward_state_masked(
    const uint8_t* d_mask,
    const rocketsim_cuda::GameEventTrackerCarEventsSoA& events,
    const EventCountersSoA& counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_reset_terminal_reward_state_masked: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    validate_event_counters_car_buffers(counters, "launch_reset_terminal_reward_state_masked");
    validate_event_counters_env_buffers(counters, "launch_reset_terminal_reward_state_masked");

    const uint32_t grid_size = (num_envs + kBlockSize - 1U) / kBlockSize;
    k_reset_terminal_reward_state_masked<<<grid_size, kBlockSize, 0, stream>>>(
        d_mask,
        events,
        counters,
        num_envs,
        cars_per_env);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
