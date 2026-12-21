#include "gigalearn_cuda/obs_builder.cuh"

#include <stdexcept>
#include <string>

namespace gigalearn_cuda {

namespace {

inline constexpr uint32_t kObsHeaderDim = 51;
inline constexpr uint32_t kPlayerObsDim = 19;
inline constexpr uint32_t kMaxPaddedTeamPlayers = 4;

__device__ __forceinline__ void write_zero_player_obs(float* __restrict__ dst) {
    for (uint32_t i = 0; i < kPlayerObsDim; ++i) {
        dst[i] = 0.0f;
    }
}

__device__ __forceinline__ void write_player_obs(
    float* __restrict__ dst,
    const rocketsim_cuda::CarStateSoA& cars,
    uint32_t car_idx,
    float s_xy,
    const ObsConfig& cfg)
{
    const float px = cars.pos_x[car_idx] * s_xy * cfg.pos_coef_x;
    const float py = cars.pos_y[car_idx] * s_xy * cfg.pos_coef_y;
    const float pz = cars.pos_z[car_idx] * cfg.pos_coef_z;

    const float qw = cars.q_w[car_idx];
    const float qx = cars.q_x[car_idx];
    const float qy = cars.q_y[car_idx];
    const float qz = cars.q_z[car_idx];

    const float xx = qx * qx;
    const float yy = qy * qy;
    const float zz = qz * qz;
    const float xy = qx * qy;
    const float xz = qx * qz;
    const float yz = qy * qz;
    const float wx = qw * qx;
    const float wy = qw * qy;
    const float wz = qw * qz;

    const float fwd_x = (1.0f - 2.0f * (yy + zz)) * s_xy;
    const float fwd_y = (2.0f * (xy + wz)) * s_xy;
    const float fwd_z = 2.0f * (xz - wy);

    const float up_x = (2.0f * (xz + wy)) * s_xy;
    const float up_y = (2.0f * (yz - wx)) * s_xy;
    const float up_z = 1.0f - 2.0f * (xx + yy);

    const float vx = cars.vel_x[car_idx] * s_xy * cfg.vel_coef;
    const float vy = cars.vel_y[car_idx] * s_xy * cfg.vel_coef;
    const float vz = cars.vel_z[car_idx] * cfg.vel_coef;

    const float wx_ang = cars.ang_vel_x[car_idx] * s_xy * cfg.ang_vel_coef;
    const float wy_ang = cars.ang_vel_y[car_idx] * s_xy * cfg.ang_vel_coef;
    const float wz_ang = cars.ang_vel_z[car_idx] * cfg.ang_vel_coef;

    const float boost_norm = (cars.boost ? cars.boost[car_idx] : 0.0f) * (1.0f / constants::BOOST_MAX);
    const uint8_t on_ground = cars.is_on_ground ? cars.is_on_ground[car_idx] : 1;
    const uint8_t flipped = cars.has_flipped ? cars.has_flipped[car_idx] : 0;
    const uint8_t dbl_jumped = cars.has_double_jumped ? cars.has_double_jumped[car_idx] : 0;
    const float air_since_jump = cars.air_time_since_jump ? cars.air_time_since_jump[car_idx] : 0.0f;
    const uint8_t demoed = cars.is_demoed ? cars.is_demoed[car_idx] : 0;

    dst[0] = px;
    dst[1] = py;
    dst[2] = pz;
    dst[3] = fwd_x;
    dst[4] = fwd_y;
    dst[5] = fwd_z;
    dst[6] = up_x;
    dst[7] = up_y;
    dst[8] = up_z;
    dst[9] = vx;
    dst[10] = vy;
    dst[11] = vz;
    dst[12] = wx_ang;
    dst[13] = wy_ang;
    dst[14] = wz_ang;
    dst[15] = boost_norm;
    dst[16] = (on_ground != 0) ? 1.0f : 0.0f;
    dst[17] = has_flip_or_jump(on_ground, flipped, dbl_jumped, air_since_jump) ? 1.0f : 0.0f;
    dst[18] = (demoed != 0) ? 1.0f : 0.0f;
}

__device__ __forceinline__ void shuffle_slots(
    int32_t* slots,
    uint32_t count,
    curandStatePhilox4_32_10_t& rng)
{
    for (uint32_t i = count; i > 1U; --i) {
        const uint32_t idx = i - 1U;
        const uint32_t j = curand(&rng) % i;
        const int32_t tmp = slots[idx];
        slots[idx] = slots[j];
        slots[j] = tmp;
    }
}

__global__ void k_build_obs(
    rocketsim_cuda::BallStateSoA ball,
    rocketsim_cuda::CarStateSoA cars,
    rocketsim_cuda::ArenaStateSoA arena,
    const float* __restrict__ d_parsed_actions,
    curandStatePhilox4_32_10_t* __restrict__ d_rng_states,
    float* __restrict__ d_obs,
    uint32_t total_cars,
    uint32_t cars_per_env,
    uint32_t obs_dim,
    ObsConfig cfg)
{
    const uint32_t car_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (car_idx >= total_cars) {
        return;
    }

    const uint32_t env_idx = car_idx / cars_per_env;
    const uint8_t my_team = cars.team ? cars.team[car_idx] : 0;
    const bool inv = (my_team == 1);
    const float s_xy = inv ? -1.0f : 1.0f;

    float* const out = d_obs + static_cast<size_t>(car_idx) * obs_dim;

    // [0..2] Ball pos
    out[0] = ball.pos_x[env_idx] * s_xy * cfg.pos_coef_x;
    out[1] = ball.pos_y[env_idx] * s_xy * cfg.pos_coef_y;
    out[2] = ball.pos_z[env_idx] * cfg.pos_coef_z;

    // [3..5] Ball vel
    out[3] = ball.vel_x[env_idx] * s_xy * cfg.vel_coef;
    out[4] = ball.vel_y[env_idx] * s_xy * cfg.vel_coef;
    out[5] = ball.vel_z[env_idx] * cfg.vel_coef;

    // [6..8] Ball ang_vel
    out[6] = ball.ang_vel_x[env_idx] * s_xy * cfg.ang_vel_coef;
    out[7] = ball.ang_vel_y[env_idx] * s_xy * cfg.ang_vel_coef;
    out[8] = ball.ang_vel_z[env_idx] * cfg.ang_vel_coef;

    // [9..16] Previous action (not inverted, matching DefaultObs.cpp)
    if (d_parsed_actions != nullptr) {
        const float* const prev_act =
            d_parsed_actions + static_cast<size_t>(car_idx) * constants::ACTION_ELEM_COUNT;
        for (uint32_t k = 0; k < constants::ACTION_ELEM_COUNT; ++k) {
            out[9U + k] = prev_act[k];
        }
    } else {
        for (uint32_t k = 0; k < constants::ACTION_ELEM_COUNT; ++k) {
            out[9U + k] = 0.0f;
        }
    }

    // [17..50] Boost pads (34 floats in canonical GigaLearn-Original order)
    const uint8_t* const pad_map =
        inv ? constants::ORANGE_TO_RLGYM_PAD_ORDER : constants::BLUE_TO_RLGYM_PAD_ORDER;
    const uint32_t pad_base = env_idx * constants::MAX_BOOST_PADS;
    for (uint32_t p = 0; p < constants::MAX_BOOST_PADS; ++p) {
        const uint8_t active = arena.pad_is_active[pad_base + pad_map[p]];
        out[17U + p] = (active != 0) ? 1.0f : 0.0f;
    }

    // [51..69] Self player block
    write_player_obs(out + kObsHeaderDim, cars, car_idx, s_xy, cfg);

    uint32_t write_offset = kObsHeaderDim + kPlayerObsDim;
    const uint32_t env_car_base = env_idx * cars_per_env;

    if (cfg.mode == ObsMode::DefaultObs) {
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t other_idx = env_car_base + c;
            if (other_idx == car_idx) {
                continue;
            }
            const uint8_t other_team = cars.team ? cars.team[other_idx] : 0;
            if (other_team == my_team) {
                write_player_obs(out + write_offset, cars, other_idx, s_xy, cfg);
                write_offset += kPlayerObsDim;
            }
        }
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t other_idx = env_car_base + c;
            if (other_idx == car_idx) {
                continue;
            }
            const uint8_t other_team = cars.team ? cars.team[other_idx] : 0;
            if (other_team != my_team) {
                write_player_obs(out + write_offset, cars, other_idx, s_xy, cfg);
                write_offset += kPlayerObsDim;
            }
        }
        return;
    }

    // DefaultObsPadded
    const uint32_t ally_slots = cfg.max_players - 1U;
    const uint32_t opp_slots = cfg.max_players;

    int32_t ally_cars[kMaxPaddedTeamPlayers] = {-1, -1, -1, -1};
    int32_t opp_cars[kMaxPaddedTeamPlayers] = {-1, -1, -1, -1};
    uint32_t ally_count = 0;
    uint32_t opp_count = 0;

    for (uint32_t c = 0; c < cars_per_env; ++c) {
        const uint32_t other_idx = env_car_base + c;
        if (other_idx == car_idx) {
            continue;
        }
        const uint8_t other_team = cars.team ? cars.team[other_idx] : 0;
        if (other_team == my_team) {
            if (ally_count < ally_slots) {
                ally_cars[ally_count++] = static_cast<int32_t>(other_idx);
            }
        } else {
            if (opp_count < opp_slots) {
                opp_cars[opp_count++] = static_cast<int32_t>(other_idx);
            }
        }
    }

    if (cfg.shuffle_padded && d_rng_states != nullptr) {
        curandStatePhilox4_32_10_t local_rng = d_rng_states[car_idx];
        shuffle_slots(ally_cars, ally_slots, local_rng);
        shuffle_slots(opp_cars, opp_slots, local_rng);
        d_rng_states[car_idx] = local_rng;
    }

    for (uint32_t s = 0; s < ally_slots; ++s) {
        if (ally_cars[s] >= 0) {
            write_player_obs(
                out + write_offset, cars, static_cast<uint32_t>(ally_cars[s]), s_xy, cfg);
        } else {
            write_zero_player_obs(out + write_offset);
        }
        write_offset += kPlayerObsDim;
    }

    for (uint32_t s = 0; s < opp_slots; ++s) {
        if (opp_cars[s] >= 0) {
            write_player_obs(
                out + write_offset, cars, static_cast<uint32_t>(opp_cars[s]), s_xy, cfg);
        } else {
            write_zero_player_obs(out + write_offset);
        }
        write_offset += kPlayerObsDim;
    }
}

} // namespace

void validate_obs_config(uint32_t cars_per_env, const ObsConfig& cfg) {
    if (cars_per_env == 0 || cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument(
            "cars_per_env must be in [1, " + std::to_string(constants::MAX_CARS_PER_ENV) + "]");
    }
    if (cfg.mode == ObsMode::DefaultObsPadded) {
        if (cfg.max_players == 0 || cfg.max_players > kMaxPaddedTeamPlayers) {
            throw std::invalid_argument(
                "ObsConfig::max_players must be in [1, 4] for DefaultObsPadded");
        }
        if ((cars_per_env + 1U) / 2U > cfg.max_players) {
            throw std::invalid_argument(
                "cars_per_env exceeds 2 * ObsConfig::max_players capacity");
        }
    } else if (cfg.mode != ObsMode::DefaultObs) {
        throw std::invalid_argument("Unsupported ObsMode value");
    }
}

uint32_t compute_obs_dim(uint32_t cars_per_env, const ObsConfig& cfg) {
    validate_obs_config(cars_per_env, cfg);
    if (cfg.mode == ObsMode::DefaultObsPadded) {
        return kObsHeaderDim + kPlayerObsDim * (2U * cfg.max_players);
    }
    return kObsHeaderDim + kPlayerObsDim * cars_per_env;
}

void launch_build_obs(
    const rocketsim_cuda::BallStateSoA& ball,
    const rocketsim_cuda::CarStateSoA& cars,
    const rocketsim_cuda::ArenaStateSoA& arena,
    const float* d_parsed_actions,
    curandStatePhilox4_32_10_t* d_rng_states,
    float* d_obs,
    uint32_t num_envs,
    uint32_t cars_per_env,
    uint32_t obs_dim,
    const ObsConfig& cfg,
    cudaStream_t stream)
{
    if (num_envs == 0) {
        return;
    }

    const uint32_t expected_dim = compute_obs_dim(cars_per_env, cfg);
    if (obs_dim != expected_dim) {
        throw std::invalid_argument("launch_build_obs obs_dim mismatch with compute_obs_dim");
    }
    if (!d_obs || !ball.pos_x || !cars.pos_x || !arena.pad_is_active) {
        throw std::invalid_argument("launch_build_obs received null device pointer");
    }
    if (cfg.mode == ObsMode::DefaultObsPadded && cfg.shuffle_padded && !d_rng_states) {
        throw std::invalid_argument(
            "launch_build_obs requires non-null d_rng_states when shuffle_padded is enabled");
    }

    const uint32_t total_cars = num_envs * cars_per_env;
    constexpr uint32_t kBlockSize = 128;
    const uint32_t grid_size = (total_cars + kBlockSize - 1U) / kBlockSize;

    k_build_obs<<<grid_size, kBlockSize, 0, stream>>>(
        ball,
        cars,
        arena,
        d_parsed_actions,
        d_rng_states,
        d_obs,
        total_cars,
        cars_per_env,
        obs_dim,
        cfg);
    GIGALEARN_CUDA_CHECK(cudaGetLastError());
}

} // namespace gigalearn_cuda
