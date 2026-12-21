#include "gigalearn_cuda/terminal_reward.cuh"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace gigalearn_cuda {

namespace {

constexpr uint32_t kBlockSize = 128;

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

__global__ void k_compute_rewards_fused(
    rocketsim_cuda::ArenaStateSoA arena,
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    EventCountersSoA counters,
    RewardConfig config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* __restrict__ d_rewards)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }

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
        (config.align_ball_goal.weight != 0.0f);

    float ball_px = 0.0f;
    float ball_py = 0.0f;
    float ball_pz = 0.0f;
    if (need_ball_pos) {
        ball_px = ball.pos_x[e];
        ball_py = ball.pos_y[e];
        ball_pz = ball.pos_z[e];
    }

    // 4. VelocityBallToGoalReward
    if (config.velocity_ball_to_goal.weight != 0.0f) {
        const float ball_vx = ball.vel_x[e];
        const float ball_vy = ball.vel_y[e];
        const float ball_vz = ball.vel_z[e];
        constexpr float kInvBallMaxSpeed = 1.0f / constants::BALL_MAX_SPEED;

        const float dox = constants::ORANGE_GOAL_BACK.x - ball_px;
        const float doy = constants::ORANGE_GOAL_BACK.y - ball_py;
        const float doz = constants::ORANGE_GOAL_BACK.z - ball_pz;
        const float inv_do = rsqrtf(fmaxf(dox * dox + doy * doy + doz * doz, 1e-16f));
        const float r_orange =
            (dox * ball_vx + doy * ball_vy + doz * ball_vz) * inv_do * kInvBallMaxSpeed;

        const float dbx = constants::BLUE_GOAL_BACK.x - ball_px;
        const float dby = constants::BLUE_GOAL_BACK.y - ball_py;
        const float dbz = constants::BLUE_GOAL_BACK.z - ball_pz;
        const float inv_db = rsqrtf(fmaxf(dbx * dbx + dby * dby + dbz * dbz, 1e-16f));
        const float r_blue =
            (dbx * ball_vx + dby * ball_vy + dbz * ball_vz) * inv_db * kInvBallMaxSpeed;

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

    for (uint32_t c = 0; c < cars_per_env; ++c) {
        d_rewards[base_car + c] = total_reward[c];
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

    const uint32_t base_car = e * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t car_idx = base_car + c;

        counters.delta_touches[car_idx] = 0U;
        counters.delta_shots[car_idx] = 0U;
        counters.delta_saves[car_idx] = 0U;
        counters.delta_goals[car_idx] = 0U;
        counters.delta_assists[car_idx] = 0U;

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

void launch_compute_rewards_fused(
    const rocketsim_cuda::ArenaStateSoA& arena,
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const EventCountersSoA& counters,
    const RewardConfig& config,
    uint32_t num_envs,
    uint32_t cars_per_env,
    float* d_rewards,
    cudaStream_t stream)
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
    if ((config.touch.weight != 0.0f || config.event.weight != 0.0f) &&
        (!counters.delta_touches || !counters.delta_shots ||
         !counters.delta_saves || !counters.delta_goals || !counters.delta_assists)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: delta_* pointers must be non-null when touch/event rewards are active");
    }
    if ((config.velocity_ball_to_goal.weight != 0.0f ||
         config.velocity_player_to_ball.weight != 0.0f ||
         config.align_ball_goal.weight != 0.0f) &&
        (!ball.pos_x || !ball.pos_y || !ball.pos_z ||
         !ball.vel_x || !ball.vel_y || !ball.vel_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: BallStateSoA pos/vel pointers must be non-null");
    }
    if ((config.velocity_player_to_ball.weight != 0.0f ||
         config.align_ball_goal.weight != 0.0f) &&
        (!cars.pos_x || !cars.pos_y || !cars.pos_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: CarStateSoA pos pointers must be non-null");
    }
    if (config.velocity_player_to_ball.weight != 0.0f &&
        (!cars.vel_x || !cars.vel_y || !cars.vel_z)) {
        throw std::invalid_argument(
            "launch_compute_rewards_fused: CarStateSoA vel pointers must be non-null");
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
        d_rewards);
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
