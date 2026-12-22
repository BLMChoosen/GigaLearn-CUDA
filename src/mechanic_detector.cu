#include "gigalearn_cuda/mechanic_detector.cuh"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace gigalearn_cuda {

namespace {

constexpr uint32_t kBlockSize = 128;
constexpr uint32_t kWarpsPerBlock = kBlockSize / 32;  // 4

using mechanic_detector::kAirDribbleMaxGapTicks;
using mechanic_detector::kAirDribbleMinTouches;
using mechanic_detector::kAirMinHeight;
using mechanic_detector::kAirTimeMaxBallDist;
using mechanic_detector::kAirTimeMinBallHeight;
using mechanic_detector::kBackboardHardAbsY;
using mechanic_detector::kBackboardMinAbsY;
using mechanic_detector::kBackboardMinZ;
using mechanic_detector::kDoubleTapCooldownTicks;
using mechanic_detector::kDoubleTapGoalWindowTicks;
using mechanic_detector::kDoubleTapMinBallHeight;
using mechanic_detector::kDoubleTapWindowTicks;
using mechanic_detector::kFlipResetCooldownTicks;
using mechanic_detector::kFlipResetMinBallHeight;
using mechanic_detector::kFlipResetMinCarAltitude;
using mechanic_detector::kMechanicalGoalWindowTicks;
using mechanic_detector::kMustyCooldownTicks;
using mechanic_detector::kMustyMaxBallDistance;
using mechanic_detector::kMustyMaxCarUpZ;
using mechanic_detector::kMustyMaxUpDotBall;
using mechanic_detector::kMustyMinBallSpeedDelta;
using mechanic_detector::kMustyMinUpwardDelta;
using mechanic_detector::kNumCounterFields;
using mechanic_detector::kSpinMinAngVel;
using mechanic_detector::kSpinTouchGraceTicks;

__device__ __forceinline__ uint32_t dec_ticks(uint32_t t, uint32_t dt) {
    return (t > dt) ? (t - dt) : 0u;
}

__device__ __forceinline__ uint32_t add_ticks_sat(uint32_t t, uint32_t dt, uint32_t cap) {
    if (t >= cap) {
        return cap;
    }
    const uint64_t sum = static_cast<uint64_t>(t) + static_cast<uint64_t>(dt);
    return (sum >= static_cast<uint64_t>(cap)) ? cap : static_cast<uint32_t>(sum);
}

__device__ __forceinline__ uint8_t team_of_car(
    const rocketsim_cuda::CarStateSoA& cars,
    uint32_t car_idx,
    uint32_t car_in_env)
{
    if (cars.team) {
        return static_cast<uint8_t>(cars.team[car_idx] & 1u);
    }
    return static_cast<uint8_t>(car_in_env & 1u);
}

// Rotates (0,0,1) and (1,0,0) by a (normalized) quaternion without depending on
// RocketSim math headers (the SoA pointer getters are not usable in all hosts).
__device__ __forceinline__ void quat_up_forward(
    float w, float x, float y, float z,
    float& up_x, float& up_y, float& up_z,
    float& fwd_x, float& fwd_y, float& fwd_z)
{
    const float len_sq = w * w + x * x + y * y + z * z;
    if (len_sq > 1e-12f) {
        const float inv = rsqrtf(len_sq);
        w *= inv;
        x *= inv;
        y *= inv;
        z *= inv;
    } else {
        w = 1.0f;
        x = 0.0f;
        y = 0.0f;
        z = 0.0f;
    }
    up_x = 2.0f * (x * z + w * y);
    up_y = 2.0f * (y * z - w * x);
    up_z = 1.0f - 2.0f * (x * x + y * y);

    fwd_x = 1.0f - 2.0f * (y * y + z * z);
    fwd_y = 2.0f * (x * y + w * z);
    fwd_z = 2.0f * (x * z - w * y);
}

__device__ __forceinline__ void atomic_add_u64(uint64_t* addr, uint64_t value) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(addr),
        static_cast<unsigned long long>(value));
}

__device__ __forceinline__ void atomic_add_counter_field(
    MechanicEventCounters* out,
    int field,
    uint64_t value)
{
    switch (field) {
    case 0: atomic_add_u64(&out->air_dribble_events, value); break;
    case 1: atomic_add_u64(&out->flip_reset_events, value); break;
    case 2: atomic_add_u64(&out->double_tap_events, value); break;
    case 3: atomic_add_u64(&out->double_tap_goals, value); break;
    case 4: atomic_add_u64(&out->musty_flick_events, value); break;
    case 5: atomic_add_u64(&out->mechanical_goals, value); break;
    case 6: atomic_add_u64(&out->air_steps, value); break;
    case 7: atomic_add_u64(&out->spin_without_touch_steps, value); break;
    case 8: atomic_add_u64(&out->total_agent_steps, value); break;
    case 9: atomic_add_u64(&out->total_goals, value); break;
    default: break;
    }
}

__global__ void k_reset_mechanic_detector_state(
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }
    state.env_state[e] = MechanicDetectorEnvState{};
    const uint32_t base = e * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        state.car_state[base + c] = MechanicDetectorCarState{};
    }
}

__global__ void k_reset_mechanic_detector_state_masked(
    const uint8_t* __restrict__ d_mask,
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env)
{
    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_envs) {
        return;
    }
    if (d_mask == nullptr || d_mask[e] == 0) {
        return;
    }
    state.env_state[e] = MechanicDetectorEnvState{};
    const uint32_t base = e * cars_per_env;
    for (uint32_t c = 0; c < cars_per_env; ++c) {
        state.car_state[base + c] = MechanicDetectorCarState{};
    }
}

__global__ void k_update_mechanic_detectors(
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    rocketsim_cuda::ArenaStateSoA arena,
    const uint32_t* __restrict__ d_delta_touches,
    const uint32_t* __restrict__ d_delta_goals,
    const float* __restrict__ d_prev_ball_vel_x,
    const float* __restrict__ d_prev_ball_vel_y,
    const float* __restrict__ d_prev_ball_vel_z,
    MechanicDetectorStateView state,
    MechanicEventCounters* __restrict__ out_counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    MechanicStepEvents* __restrict__ d_step_events)
{
    uint64_t local[kNumCounterFields] = {};

    const uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (e < num_envs);
    const uint32_t dt = (tick_skip == 0u) ? 1u : tick_skip;

    if (active) {
        MechanicDetectorEnvState& es = state.env_state[e];
        MechanicStepEvents car_events[constants::MAX_CARS_PER_ENV] = {};
        uint8_t car_team_local[constants::MAX_CARS_PER_ENV] = {};

        // Advance env-level timers first; events later in this step refresh them.
        es.team_mech_window[0] = dec_ticks(es.team_mech_window[0], dt);
        es.team_mech_window[1] = dec_ticks(es.team_mech_window[1], dt);

        const float ball_x = ball.pos_x[e];
        const float ball_y = ball.pos_y[e];
        const float ball_z = ball.pos_z[e];
        const float ball_vx = ball.vel_x[e];
        const float ball_vy = ball.vel_y[e];
        const float ball_vz = ball.vel_z[e];

        const float prev_ball_vx = d_prev_ball_vel_x ? d_prev_ball_vel_x[e] : es.prev_ball_vel_x;
        const float prev_ball_vy = d_prev_ball_vel_y ? d_prev_ball_vel_y[e] : es.prev_ball_vel_y;
        const float prev_ball_vz = d_prev_ball_vel_z ? d_prev_ball_vel_z[e] : es.prev_ball_vel_z;

        // --- Goal detection (rising edge of arena.is_goal or positive delta_goals) ---
        bool any_delta_goal = false;
        uint8_t delta_goal_team = 0;
        if (d_delta_goals != nullptr) {
            const uint32_t base_car = e * cars_per_env;
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                if (d_delta_goals[base_car + c] > 0u) {
                    any_delta_goal = true;
                    delta_goal_team = team_of_car(cars, base_car + c, c);
                    break;
                }
            }
        }
        const bool is_goal_now =
            (arena.is_goal != nullptr) && (arena.is_goal[e] != 0u);
        const bool goal_event = (is_goal_now && es.prev_is_goal == 0u) || any_delta_goal;
        uint8_t scoring_team = 0;
        if (is_goal_now && arena.scoring_team != nullptr) {
            scoring_team = static_cast<uint8_t>(arena.scoring_team[e] & 1u);
        } else {
            scoring_team = delta_goal_team;
        }
        es.prev_is_goal = is_goal_now ? 1u : 0u;

        // --- Backboard contact (env-wide ball state) ---
        const float ball_side = (ball_y >= 0.0f) ? 1.0f : -1.0f;
        const float abs_ball_y = fabsf(ball_y);
        const float vy_side = ball_vy * ball_side;
        const float prev_vy_side = prev_ball_vy * ball_side;
        const bool backboard_contact =
            (abs_ball_y >= kBackboardMinAbsY) &&
            (ball_z > kBackboardMinZ) &&
            ((vy_side > 50.0f) ||
             (prev_vy_side > 100.0f && (prev_vy_side - vy_side) > 100.0f) ||
             (abs_ball_y >= kBackboardHardAbsY));

        // --- Per-car detectors ---
        local[8] = static_cast<uint64_t>(cars_per_env);  // total_agent_steps

        const uint32_t base_car = e * cars_per_env;
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t car_idx = base_car + c;
            MechanicDetectorCarState& cs = state.car_state[car_idx];

            cs.flip_reset_cooldown_ticks = dec_ticks(cs.flip_reset_cooldown_ticks, dt);
            cs.musty_cooldown_ticks = dec_ticks(cs.musty_cooldown_ticks, dt);
            cs.double_tap_cooldown_ticks = dec_ticks(cs.double_tap_cooldown_ticks, dt);
            cs.double_tap_goal_timer = dec_ticks(cs.double_tap_goal_timer, dt);
            if (cs.double_tap_stage != 0u) {
                cs.double_tap_stage_timer = dec_ticks(cs.double_tap_stage_timer, dt);
                if (cs.double_tap_stage_timer == 0u) {
                    cs.double_tap_stage = 0u;
                }
            }

            const uint8_t team = team_of_car(cars, car_idx, c);
            car_team_local[c] = team;
            const uint32_t touch_delta =
                (d_delta_touches != nullptr) ? d_delta_touches[car_idx] : 0u;
            const bool touch = (touch_delta > 0u);
            const bool on_ground = (cars.is_on_ground[car_idx] != 0u);
            const bool airborne = !on_ground;

            const float car_x = cars.pos_x[car_idx];
            const float car_y = cars.pos_y[car_idx];
            const float car_z = cars.pos_z[car_idx];

            // --- air_time_step gate (airborne && ball_z >= 250 && dist(car,ball) <= 450) ---
            if (airborne && ball_z >= kAirTimeMinBallHeight) {
                const float adx = ball_x - car_x;
                const float ady = ball_y - car_y;
                const float adz = ball_z - car_z;
                const float adist_sq = adx * adx + ady * ady + adz * adz;
                if (adist_sq <= kAirTimeMaxBallDist * kAirTimeMaxBallDist) {
                    car_events[c].air_time_step = 1u;
                }
            }

            bool mechanical_event = false;

            // --- touch grace for spin_without_touch ---
            if (touch) {
                cs.ever_touched = 1u;
                cs.ticks_since_touch = 0u;
            } else if (cs.ever_touched != 0u) {
                cs.ticks_since_touch = add_ticks_sat(
                    cs.ticks_since_touch, dt, kSpinTouchGraceTicks + 1u);
            }
            const bool no_recent_touch =
                (cs.ever_touched == 0u) || (cs.ticks_since_touch > kSpinTouchGraceTicks);

            // --- air_time_pct / spin_without_touch_pct ---
            if (airborne) {
                local[6] += 1u;
                const float avx = cars.ang_vel_x[car_idx];
                const float avy = cars.ang_vel_y[car_idx];
                const float avz = cars.ang_vel_z[car_idx];
                const float ang_speed_sq = avx * avx + avy * avy + avz * avz;
                if (ang_speed_sq >= kSpinMinAngVel * kSpinMinAngVel && no_recent_touch) {
                    local[7] += 1u;
                    car_events[c].spin_without_touch_step = 1u;
                }
            }

            // --- air_dribble ---
            const bool ball_high_air = (ball_z >= kAirMinHeight);
            if (cs.air_dribble_streak > 0u) {
                cs.air_dribble_gap_ticks = add_ticks_sat(
                    cs.air_dribble_gap_ticks, dt, kAirDribbleMaxGapTicks + 1u);
                if (cs.air_dribble_gap_ticks > kAirDribbleMaxGapTicks) {
                    cs.air_dribble_streak = 0u;
                    cs.air_dribble_emitted = 0u;
                    cs.air_dribble_gap_ticks = 0u;
                }
            }
            if (on_ground || !ball_high_air) {
                cs.air_dribble_streak = 0u;
                cs.air_dribble_emitted = 0u;
                cs.air_dribble_gap_ticks = 0u;
            } else if (touch) {
                if (cs.air_dribble_streak > 0u) {
                    if (cs.air_dribble_streak < 1000000u) {
                        cs.air_dribble_streak += 1u;
                    }
                } else {
                    cs.air_dribble_streak = 1u;
                    cs.air_dribble_emitted = 0u;
                }
                cs.air_dribble_gap_ticks = 0u;
                if (cs.air_dribble_streak >= kAirDribbleMinTouches &&
                    cs.air_dribble_emitted == 0u) {
                    local[0] += 1u;
                    car_events[c].air_dribble_event = 1u;
                    cs.air_dribble_emitted = 1u;
                    mechanical_event = true;
                }
            }

            // --- flip_reset (flag-transition) ---
            {
                const uint8_t has_flipped = cars.has_flipped[car_idx];
                const uint8_t has_double_jumped = cars.has_double_jumped[car_idx];
                const uint8_t has_jumped = cars.has_jumped[car_idx];
                const bool current_flags_available =
                    (has_flipped == 0u) && (has_double_jumped == 0u);
                const bool prev_used_flip =
                    (cs.prev_has_flipped != 0u) || (cs.prev_has_double_jumped != 0u);
                const bool prev_used_jump_air =
                    (cs.prev_has_jumped != 0u) && (cs.prev_is_on_ground == 0u);
                const bool restored =
                    (prev_used_flip && current_flags_available) ||
                    (prev_used_jump_air && (has_jumped == 0u) && current_flags_available);
                const bool airborne_geo =
                    airborne || (car_z > kFlipResetMinCarAltitude);
                if (touch && airborne_geo &&
                    (ball_z >= kFlipResetMinBallHeight) &&
                    restored && cs.flip_reset_cooldown_ticks == 0u) {
                    local[1] += 1u;
                    car_events[c].flip_reset_event = 1u;
                    cs.flip_reset_cooldown_ticks = kFlipResetCooldownTicks;
                    mechanical_event = true;
                }
            }

            // --- double_tap state machine ---
            {
                if (cs.double_tap_stage == 1u && backboard_contact) {
                    cs.double_tap_stage = 2u;
                }
                const bool aerial_touch =
                    touch && airborne && (ball_z >= kDoubleTapMinBallHeight);
                if (aerial_touch) {
                    if (cs.double_tap_stage == 2u) {
                        if (cs.double_tap_cooldown_ticks == 0u) {
                            local[2] += 1u;
                            car_events[c].double_tap_event = 1u;
                            cs.double_tap_stage = 0u;
                            cs.double_tap_stage_timer = 0u;
                            cs.double_tap_goal_timer = kDoubleTapGoalWindowTicks;
                            cs.double_tap_goal_team = static_cast<uint32_t>(team & 1u);
                            cs.double_tap_cooldown_ticks = kDoubleTapCooldownTicks;
                            mechanical_event = true;
                        } else {
                            cs.double_tap_stage = 0u;
                            cs.double_tap_stage_timer = 0u;
                        }
                    } else if (cs.double_tap_stage == 1u) {
                        // Repeated aerial touch before a backboard contact refreshes
                        // the single-touch window but does not advance the stage.
                        cs.double_tap_stage_timer = kDoubleTapWindowTicks;
                    } else {
                        cs.double_tap_stage = 1u;
                        cs.double_tap_stage_timer = kDoubleTapWindowTicks;
                    }
                }
            }

            // --- musty_flick (heuristic) ---
            {
                const bool flicking =
                    (cars.has_flipped[car_idx] != 0u) ||
                    (cars.is_flipping != nullptr && cars.is_flipping[car_idx] != 0u);
                if (touch && flicking && cs.musty_cooldown_ticks == 0u) {
                    const float dx = ball_x - car_x;
                    const float dy = ball_y - car_y;
                    const float dz = ball_z - car_z;
                    const float dist_sq = dx * dx + dy * dy + dz * dz;
                    if (dist_sq <= kMustyMaxBallDistance * kMustyMaxBallDistance) {
                        float up_x = 0.0f, up_y = 0.0f, up_z = 1.0f;
                        float fwd_x = 1.0f, fwd_y = 0.0f, fwd_z = 0.0f;
                        quat_up_forward(
                            cars.q_w[car_idx], cars.q_x[car_idx],
                            cars.q_y[car_idx], cars.q_z[car_idx],
                            up_x, up_y, up_z, fwd_x, fwd_y, fwd_z);
                        const float inv_dist = (dist_sq > 1e-8f) ? rsqrtf(dist_sq) : 0.0f;
                        const float up_dot_ball = (up_x * dx + up_y * dy + up_z * dz) * inv_dist;
                        const bool tilted_or_inverted =
                            (up_z <= kMustyMaxCarUpZ) || (up_dot_ball <= kMustyMaxUpDotBall);

                        const float dvx = ball_vx - prev_ball_vx;
                        const float dvy = ball_vy - prev_ball_vy;
                        const float dvz = ball_vz - prev_ball_vz;
                        const float dv_sq = dvx * dvx + dvy * dvy + dvz * dvz;
                        const float dv_fwd = dvx * fwd_x + dvy * fwd_y + dvz * fwd_z;
                        const bool dir_ok =
                            (dvz >= kMustyMinUpwardDelta) ||
                            (dv_fwd <= -kMustyMinUpwardDelta);

                        if (tilted_or_inverted &&
                            dv_sq >= kMustyMinBallSpeedDelta * kMustyMinBallSpeedDelta &&
                            dir_ok) {
                            local[4] += 1u;
                            car_events[c].musty_event = 1u;
                            cs.musty_cooldown_ticks = kMustyCooldownTicks;
                            mechanical_event = true;
                        }
                    }
                }
            }

            if (mechanical_event) {
                es.team_mech_window[team & 1u] = kMechanicalGoalWindowTicks;
            }

            // Save current jump/flip flags for next step's flip-reset transition.
            cs.prev_has_flipped = cars.has_flipped[car_idx];
            cs.prev_has_double_jumped = cars.has_double_jumped[car_idx];
            cs.prev_has_jumped = cars.has_jumped[car_idx];
            cs.prev_is_on_ground = on_ground ? 1u : 0u;
        }

        // --- Goal accounting (after car loop so same-step mechanical events count) ---
        if (goal_event) {
            local[9] += 1u;  // total_goals
            const uint32_t st = static_cast<uint32_t>(scoring_team & 1u);
            if (es.team_mech_window[st] > 0u) {
                local[5] += 1u;  // mechanical_goals
                for (uint32_t c = 0; c < cars_per_env; ++c) {
                    if (car_team_local[c] == st) {
                        car_events[c].mechanical_goal_event = 1u;
                    }
                }
            }
            bool double_tap_goal_counted = false;
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                MechanicDetectorCarState& cs = state.car_state[base_car + c];
                if (cs.double_tap_goal_timer > 0u &&
                    cs.double_tap_goal_team == st) {
                    if (!double_tap_goal_counted) {
                        local[3] += 1u;  // double_tap_goals
                        car_events[c].double_tap_goal_event = 1u;
                        double_tap_goal_counted = true;
                    }
                    cs.double_tap_goal_timer = 0u;
                }
            }
        }

        // Overwrite per-car step events for every active car (no stale flags).
        if (d_step_events != nullptr) {
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                d_step_events[base_car + c] = car_events[c];
            }
        }

        // Remember ball velocity as fallback for the next step.
        es.prev_ball_vel_x = ball_vx;
        es.prev_ball_vel_y = ball_vy;
        es.prev_ball_vel_z = ball_vz;
    }

    // Block-level reduction to keep global atomic traffic low (10 atomics/block).
    __shared__ unsigned long long warp_sums[kNumCounterFields][kWarpsPerBlock];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    #pragma unroll
    for (int f = 0; f < static_cast<int>(kNumCounterFields); ++f) {
        unsigned long long v = static_cast<unsigned long long>(local[f]);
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

    if (threadIdx.x < kNumCounterFields) {
        const int f = static_cast<int>(threadIdx.x);
        uint64_t sum = 0;
        #pragma unroll
        for (uint32_t w = 0; w < kWarpsPerBlock; ++w) {
            sum += static_cast<uint64_t>(warp_sums[f][w]);
        }
        if (sum != 0u) {
            atomic_add_counter_field(out_counters, f, sum);
        }
    }
}

void validate_update_args(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const uint32_t* d_delta_touches,
    const MechanicDetectorStateView& state,
    const MechanicEventCounters* d_counters,
    uint32_t cars_per_env,
    const char* fn_name)
{
    if (cars_per_env == 0u || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            std::string(fn_name) + ": cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (!ball.pos_x || !ball.pos_y || !ball.pos_z ||
        !ball.vel_x || !ball.vel_y || !ball.vel_z) {
        throw std::invalid_argument(
            std::string(fn_name) + ": BallStateSoA pos/vel pointers must be non-null");
    }
    if (!cars.pos_x || !cars.pos_y || !cars.pos_z ||
        !cars.q_w || !cars.q_x || !cars.q_y || !cars.q_z ||
        !cars.ang_vel_x || !cars.ang_vel_y || !cars.ang_vel_z ||
        !cars.is_on_ground || !cars.has_flipped ||
        !cars.has_double_jumped || !cars.has_jumped) {
        throw std::invalid_argument(
            std::string(fn_name) +
            ": CarStateSoA pos/quat/ang_vel/is_on_ground/has_flipped/has_double_jumped/has_jumped must be non-null");
    }
    if (!d_delta_touches) {
        throw std::invalid_argument(
            std::string(fn_name) + ": delta_touches must be non-null");
    }
    if (!state.env_state || !state.car_state) {
        throw std::invalid_argument(
            std::string(fn_name) + ": detector state buffers must be non-null");
    }
    if (!d_counters) {
        throw std::invalid_argument(
            std::string(fn_name) + ": d_counters must be non-null");
    }
}

} // namespace

void launch_reset_mechanic_detector_state(
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0u) {
        return;
    }
    if (cars_per_env == 0u || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_reset_mechanic_detector_state: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (!state.env_state || !state.car_state) {
        throw std::invalid_argument(
            "launch_reset_mechanic_detector_state: detector state buffers must be non-null");
    }
    const uint32_t grid = (num_envs + kBlockSize - 1u) / kBlockSize;
    k_reset_mechanic_detector_state<<<grid, kBlockSize, 0, stream>>>(
        state, num_envs, cars_per_env);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_reset_mechanic_detector_state_masked(
    const uint8_t* d_mask,
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream)
{
    if (num_envs == 0u) {
        return;
    }
    if (cars_per_env == 0u || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "launch_reset_mechanic_detector_state_masked: cars_per_env must be in [1, MAX_CARS_PER_ENV]");
    }
    if (!d_mask) {
        throw std::invalid_argument(
            "launch_reset_mechanic_detector_state_masked: d_mask must be non-null");
    }
    if (!state.env_state || !state.car_state) {
        throw std::invalid_argument(
            "launch_reset_mechanic_detector_state_masked: detector state buffers must be non-null");
    }
    const uint32_t grid = (num_envs + kBlockSize - 1u) / kBlockSize;
    k_reset_mechanic_detector_state_masked<<<grid, kBlockSize, 0, stream>>>(
        d_mask, state, num_envs, cars_per_env);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_zero_mechanic_counters(
    MechanicEventCounters* d_counters,
    cudaStream_t stream)
{
    if (!d_counters) {
        throw std::invalid_argument("launch_zero_mechanic_counters: d_counters must be non-null");
    }
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(
        d_counters, 0, sizeof(MechanicEventCounters), stream));
}

void launch_update_mechanic_detectors_raw(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const uint32_t* d_delta_touches,
    const uint32_t* d_delta_goals,
    const float* d_prev_ball_vel_x,
    const float* d_prev_ball_vel_y,
    const float* d_prev_ball_vel_z,
    MechanicDetectorStateView state,
    MechanicEventCounters* d_counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    cudaStream_t stream,
    MechanicStepEvents* d_step_events)
{
    if (num_envs == 0u) {
        return;
    }
    validate_update_args(
        ball, cars, d_delta_touches, state, d_counters,
        cars_per_env, "launch_update_mechanic_detectors_raw");
    if (num_envs > (std::numeric_limits<uint32_t>::max)() / cars_per_env) {
        throw std::invalid_argument(
            "launch_update_mechanic_detectors_raw: num_envs * cars_per_env overflows uint32_t");
    }
    const uint32_t grid = (num_envs + kBlockSize - 1u) / kBlockSize;
    k_update_mechanic_detectors<<<grid, kBlockSize, 0, stream>>>(
        ball,
        cars,
        arena,
        d_delta_touches,
        d_delta_goals,
        d_prev_ball_vel_x,
        d_prev_ball_vel_y,
        d_prev_ball_vel_z,
        state,
        d_counters,
        num_envs,
        cars_per_env,
        tick_skip,
        d_step_events);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

void launch_update_mechanic_detectors(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const EventCountersSoA& counters,
    MechanicDetectorStateView state,
    MechanicEventCounters* d_counters,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t tick_skip,
    cudaStream_t stream,
    MechanicStepEvents* d_step_events)
{
    if (num_envs == 0u) {
        return;
    }
    if (!counters.delta_touches) {
        throw std::invalid_argument(
            "launch_update_mechanic_detectors: counters.delta_touches must be non-null");
    }
    launch_update_mechanic_detectors_raw(
        ball,
        cars,
        arena,
        counters.delta_touches,
        counters.delta_goals,
        counters.prev_ball_vel_x,
        counters.prev_ball_vel_y,
        counters.prev_ball_vel_z,
        state,
        d_counters,
        num_envs,
        cars_per_env,
        tick_skip,
        stream,
        d_step_events);
}

} // namespace gigalearn_cuda
