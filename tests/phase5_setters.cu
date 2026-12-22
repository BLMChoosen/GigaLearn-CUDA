// Phase 5A W2: new curriculum state setter tests (wall air dribble, backboard double tap,
// hood flick/musty), weighted curriculum mapping, config/packed round-trip, reset_masked,
// deterministic RNG and CUDA Graph parity. W2 owns this file.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/state_setter.cuh"

#include <rocketsim_cuda/math/quat.cuh>
#include <rocketsim_cuda/math/vec3.cuh>
#include <rocketsim_cuda/types/car_config.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace gigalearn_cuda;

namespace {

int g_failures = 0;

#define P5_CHECK(cond)                                                                  \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << " : " #cond  \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (false)

static_assert(std::is_trivially_copyable_v<PackedDynamicConfig>,
              "PackedDynamicConfig must remain trivially copyable");
static_assert(std::is_standard_layout_v<PackedDynamicConfig>,
              "PackedDynamicConfig must remain standard layout");

template <typename T>
std::vector<T> download(const T* d, std::size_t n, cudaStream_t s) {
    std::vector<T> h(n);
    if (n > 0) {
        GIGALEARN_CUDA_CHECK(
            cudaMemcpyAsync(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

bool finite3(const rocketsim_cuda::Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

float len3(const rocketsim_cuda::Vec3& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

float dist3(const rocketsim_cuda::Vec3& a, const rocketsim_cuda::Vec3& b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

rocketsim_cuda::Quat car_quat(const rocketsim_cuda::CarStatePOD& car) {
    return rocketsim_cuda::Quat(car.quat.w, car.quat.x, car.quat.y, car.quat.z);
}

struct HostStates {
    std::vector<rocketsim_cuda::BallStatePOD> balls;
    std::vector<rocketsim_cuda::CarStatePOD> cars;
};

HostStates fetch_states(GpuEnvSet& env) {
    HostStates out;
    out.balls.resize(env.num_envs());
    out.cars.resize(env.total_cars());
    env.sim_context().CopyBallStateToHost(out.balls.data(), 0, env.num_envs());
    env.sim_context().CopyCarStateToHost(out.cars.data(), 0, env.total_cars());
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    return out;
}

bool quat_equal(const rocketsim_cuda::Quat& a, const rocketsim_cuda::Quat& b) {
    return a.w == b.w && a.x == b.x && a.y == b.y && a.z == b.z;
}

bool ball_state_equal(
    const rocketsim_cuda::BallStatePOD& a,
    const rocketsim_cuda::BallStatePOD& b)
{
    return a.pos == b.pos && a.vel == b.vel && quat_equal(a.quat, b.quat) &&
           a.ang_vel == b.ang_vel;
}

bool car_state_equal(
    const rocketsim_cuda::CarStatePOD& a,
    const rocketsim_cuda::CarStatePOD& b)
{
    return a.pos == b.pos && a.vel == b.vel && quat_equal(a.quat, b.quat) &&
           a.ang_vel == b.ang_vel && a.boost == b.boost && a.team == b.team &&
           a.is_on_ground == b.is_on_ground && a.has_jumped == b.has_jumped &&
           a.has_double_jumped == b.has_double_jumped && a.has_flipped == b.has_flipped &&
           a.wheels_with_contact[0] == b.wheels_with_contact[0] &&
           a.wheels_with_contact[1] == b.wheels_with_contact[1] &&
           a.wheels_with_contact[2] == b.wheels_with_contact[2] &&
           a.wheels_with_contact[3] == b.wheels_with_contact[3];
}

bool ball_states_close(
    const rocketsim_cuda::BallStatePOD& a,
    const rocketsim_cuda::BallStatePOD& b,
    float tol = 1e-5f)
{
    return std::fabs(a.pos.x - b.pos.x) <= tol && std::fabs(a.pos.y - b.pos.y) <= tol &&
           std::fabs(a.pos.z - b.pos.z) <= tol && std::fabs(a.vel.x - b.vel.x) <= tol &&
           std::fabs(a.vel.y - b.vel.y) <= tol && std::fabs(a.vel.z - b.vel.z) <= tol;
}

bool car_states_close(
    const rocketsim_cuda::CarStatePOD& a,
    const rocketsim_cuda::CarStatePOD& b,
    float tol = 1e-5f)
{
    return std::fabs(a.pos.x - b.pos.x) <= tol && std::fabs(a.pos.y - b.pos.y) <= tol &&
           std::fabs(a.pos.z - b.pos.z) <= tol && std::fabs(a.vel.x - b.vel.x) <= tol &&
           std::fabs(a.vel.y - b.vel.y) <= tol && std::fabs(a.vel.z - b.vel.z) <= tol;
}

bool env_states_identical(const HostStates& a, const HostStates& b, uint32_t env_idx,
                          uint32_t cpe) {
    if (!ball_state_equal(a.balls[env_idx], b.balls[env_idx])) {
        return false;
    }
    for (uint32_t c = 0; c < cpe; ++c) {
        const uint32_t idx = env_idx * cpe + c;
        if (!car_state_equal(a.cars[idx], b.cars[idx])) {
            return false;
        }
    }
    return true;
}

bool env_states_differ(const HostStates& a, const HostStates& b, uint32_t env_idx,
                       uint32_t cpe) {
    if (!ball_state_equal(a.balls[env_idx], b.balls[env_idx])) {
        return true;
    }
    for (uint32_t c = 0; c < cpe; ++c) {
        const uint32_t idx = env_idx * cpe + c;
        if (!car_state_equal(a.cars[idx], b.cars[idx])) {
            return true;
        }
    }
    return false;
}

bool states_identical(const HostStates& a, const HostStates& b) {
    if (a.balls.size() != b.balls.size() || a.cars.size() != b.cars.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.balls.size(); ++i) {
        if (!ball_state_equal(a.balls[i], b.balls[i])) return false;
    }
    for (std::size_t i = 0; i < a.cars.size(); ++i) {
        if (!car_state_equal(a.cars[i], b.cars[i])) return false;
    }
    return true;
}

bool states_close(const HostStates& a, const HostStates& b, float tol = 1e-5f) {
    if (a.balls.size() != b.balls.size() || a.cars.size() != b.cars.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.balls.size(); ++i) {
        if (!ball_states_close(a.balls[i], b.balls[i], tol)) return false;
    }
    for (std::size_t i = 0; i < a.cars.size(); ++i) {
        if (!car_states_close(a.cars[i], b.cars[i], tol)) return false;
    }
    return true;
}

uint8_t expected_team(uint32_t cars_per_env, uint32_t car_slot) {
    return (cars_per_env > 1U) ? static_cast<uint8_t>(car_slot & 1U) : 0U;
}

uint32_t team_car_idx(uint32_t cars_per_env, uint32_t car_slot) {
    return (cars_per_env > 1U) ? (car_slot / 2U) : car_slot;
}

bool ball_finite(const rocketsim_cuda::BallStatePOD& b) {
    return finite3(b.pos) && finite3(b.vel) && finite3(b.ang_vel) &&
           std::isfinite(b.quat.w) && std::isfinite(b.quat.x) &&
           std::isfinite(b.quat.y) && std::isfinite(b.quat.z);
}

bool car_finite(const rocketsim_cuda::CarStatePOD& c) {
    return finite3(c.pos) && finite3(c.vel) && finite3(c.ang_vel) &&
           std::isfinite(c.boost) && std::isfinite(c.quat.w) &&
           std::isfinite(c.quat.x) && std::isfinite(c.quat.y) &&
           std::isfinite(c.quat.z);
}

bool states_all_finite(const HostStates& s) {
    for (const auto& b : s.balls) {
        if (!ball_finite(b)) return false;
    }
    for (const auto& c : s.cars) {
        if (!car_finite(c)) return false;
    }
    return true;
}

// Signed clearance (uu) between the Octane hitbox and the ball sphere; > 0 means no overlap.
float ball_hitbox_clearance(
    const rocketsim_cuda::CarStatePOD& car,
    const rocketsim_cuda::BallStatePOD& ball)
{
    const rocketsim_cuda::Quat q = car_quat(car);
    const rocketsim_cuda::Vec3 f = q.forward();
    const rocketsim_cuda::Vec3 r = q.right();
    const rocketsim_cuda::Vec3 u = q.up();
    const auto& cfg = rocketsim_cuda::get_car_config(0);
    const rocketsim_cuda::Vec3 off = cfg.hitbox_pos_offset;
    const rocketsim_cuda::Vec3 hc(
        car.pos.x + f.x * off.x + r.x * off.y + u.x * off.z,
        car.pos.y + f.y * off.x + r.y * off.y + u.y * off.z,
        car.pos.z + f.z * off.x + r.z * off.y + u.z * off.z);
    const rocketsim_cuda::Vec3 d = ball.pos - hc;
    const rocketsim_cuda::Vec3 p(d.dot(f), d.dot(r), d.dot(u));
    const rocketsim_cuda::Vec3 half = cfg.get_hitbox_half();
    const float ix = half.x - 2.0f;
    const float iy = half.y - 2.0f;
    const float iz = half.z - 2.0f;
    const float qx = std::clamp(p.x, -ix, ix);
    const float qy = std::clamp(p.y, -iy, iy);
    const float qz = std::clamp(p.z, -iz, iz);
    const float dx = p.x - qx;
    const float dy = p.y - qy;
    const float dz = p.z - qz;
    const float d_c = std::sqrt(dx * dx + dy * dy + dz * dz);
    return d_c - (constants::BALL_RADIUS + 2.0f);
}

void check_states_sane(const HostStates& s, uint32_t num_envs, uint32_t cars_per_env,
                       const char* label) {
    if (s.balls.size() != num_envs || s.cars.size() != num_envs * cars_per_env) {
        std::cerr << label << ": state vector size mismatch\n";
        ++g_failures;
        return;
    }
    for (uint32_t e = 0; e < num_envs; ++e) {
        const auto& b = s.balls[e];
        if (!ball_finite(b)) {
            std::cerr << label << ": non-finite ball env " << e << "\n";
            ++g_failures;
            return;
        }
        P5_CHECK(std::fabs(b.pos.x) <= 4004.75f + 1e-2f);
        P5_CHECK(std::fabs(b.pos.y) <= 4970.0f + 1e-2f);
        P5_CHECK(b.pos.z >= constants::BALL_RADIUS - 0.5f);
        P5_CHECK(b.pos.z <= 1900.0f + 1e-2f);
        P5_CHECK(len3(b.vel) <= 4500.5f);
        P5_CHECK(len3(b.ang_vel) <= 6.001f);
        const float bq = std::sqrt(b.quat.w * b.quat.w + b.quat.x * b.quat.x +
                                   b.quat.y * b.quat.y + b.quat.z * b.quat.z);
        P5_CHECK(std::fabs(bq - 1.0f) < 1e-3f);
    }
    for (uint32_t e = 0; e < num_envs; ++e) {
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t idx = e * cars_per_env + c;
            const auto& car = s.cars[idx];
            if (!car_finite(car)) {
                std::cerr << label << ": non-finite car " << idx << "\n";
                ++g_failures;
                return;
            }
            P5_CHECK(std::fabs(car.pos.x) <= 4079.0f + 1e-2f);
            P5_CHECK(std::fabs(car.pos.y) <= 4970.0f + 1e-2f);
            P5_CHECK(car.pos.z >= 16.5f && car.pos.z <= 1900.0f + 1e-2f);
            P5_CHECK(len3(car.vel) <= constants::CAR_MAX_SPEED + 0.5f);
            P5_CHECK(len3(car.ang_vel) <= constants::CAR_MAX_ANG_VEL + 0.01f);
            P5_CHECK(car.boost >= -0.001f && car.boost <= 100.001f);
            const float q = std::sqrt(car.quat.w * car.quat.w + car.quat.x * car.quat.x +
                                      car.quat.y * car.quat.y + car.quat.z * car.quat.z);
            P5_CHECK(std::fabs(q - 1.0f) < 1e-3f);
            P5_CHECK(car.team == expected_team(cars_per_env, c));
        }
    }
}

void check_states_loose(const HostStates& s, uint32_t num_envs, uint32_t cars_per_env,
                        const char* label) {
    if (s.balls.size() != num_envs || s.cars.size() != num_envs * cars_per_env) {
        std::cerr << label << ": state vector size mismatch\n";
        ++g_failures;
        return;
    }
    for (uint32_t e = 0; e < num_envs; ++e) {
        const auto& b = s.balls[e];
        if (!ball_finite(b)) {
            std::cerr << label << ": non-finite ball env " << e << "\n";
            ++g_failures;
            return;
        }
        P5_CHECK(std::fabs(b.pos.x) <= 4600.0f);
        P5_CHECK(std::fabs(b.pos.y) <= 6400.0f);
        P5_CHECK(b.pos.z >= 0.0f && b.pos.z <= 2300.0f);
        P5_CHECK(len3(b.vel) <= constants::BALL_MAX_SPEED + 0.5f);
        P5_CHECK(len3(b.ang_vel) <= 25.0f);
        const float bq = std::sqrt(b.quat.w * b.quat.w + b.quat.x * b.quat.x +
                                   b.quat.y * b.quat.y + b.quat.z * b.quat.z);
        P5_CHECK(std::fabs(bq - 1.0f) < 1e-2f);
    }
    for (uint32_t e = 0; e < num_envs; ++e) {
        for (uint32_t c = 0; c < cars_per_env; ++c) {
            const uint32_t idx = e * cars_per_env + c;
            const auto& car = s.cars[idx];
            if (!car_finite(car)) {
                std::cerr << label << ": non-finite car " << idx << "\n";
                ++g_failures;
                return;
            }
            P5_CHECK(std::fabs(car.pos.x) <= 4600.0f);
            P5_CHECK(std::fabs(car.pos.y) <= 6400.0f);
            P5_CHECK(car.pos.z >= -1.0f && car.pos.z <= 2300.0f);
            P5_CHECK(len3(car.vel) <= constants::CAR_MAX_SPEED + 1.0f);
            P5_CHECK(len3(car.ang_vel) <= constants::CAR_MAX_ANG_VEL + 0.05f);
            P5_CHECK(car.boost >= -0.001f && car.boost <= 100.001f);
            const float q = std::sqrt(car.quat.w * car.quat.w + car.quat.x * car.quat.x +
                                      car.quat.y * car.quat.y + car.quat.z * car.quat.z);
            P5_CHECK(std::fabs(q - 1.0f) < 1e-2f);
            P5_CHECK(car.team == expected_team(cars_per_env, c));
        }
    }
}

void check_state_sane(GpuEnvSet& env, const char* label) {
    const HostStates s = fetch_states(env);
    check_states_sane(s, env.num_envs(), env.cars_per_env(), label);
}

void check_state_loose(GpuEnvSet& env, const char* label) {
    const HostStates s = fetch_states(env);
    check_states_loose(s, env.num_envs(), env.cars_per_env(), label);
}

int32_t* alloc_zero_int_actions(uint32_t total_cars, cudaStream_t s) {
    int32_t* d = nullptr;
    GIGALEARN_CUDA_CHECK(cudaMalloc(&d, total_cars * sizeof(int32_t)));
    GIGALEARN_CUDA_CHECK(
        cudaMemsetAsync(d, 0, total_cars * sizeof(int32_t), s));
    return d;
}

MutatorWeights weights_only(
    std::initializer_list<std::pair<uint32_t, float>> entries) {
    MutatorWeights w{};
    for (float& x : w.weights) x = 0.0f;
    for (const auto& [idx, val] : entries) {
        w.weights[idx] = val;
    }
    return w;
}

MutatorWeights new_only_weights() {
    return weights_only({{10, 1.0f}, {11, 1.0f}, {12, 1.0f}});
}

int find_wall_attacker(const HostStates& s, uint32_t e, uint32_t cpe) {
    int found = -1;
    for (uint32_t c = 0; c < cpe; ++c) {
        if (team_car_idx(cpe, c) != 0U) continue;
        const auto& car = s.cars[e * cpe + c];
        if (std::fabs(car.pos.x) > 4000.0f) {
            if (found >= 0) return -2;
            found = static_cast<int>(c);
        }
    }
    return found;
}

int find_airborne_attacker(const HostStates& s, uint32_t e, uint32_t cpe) {
    int found = -1;
    for (uint32_t c = 0; c < cpe; ++c) {
        if (team_car_idx(cpe, c) != 0U) continue;
        const auto& car = s.cars[e * cpe + c];
        if (car.is_on_ground == 0U) {
            if (found >= 0) return -2;
            found = static_cast<int>(c);
        }
    }
    return found;
}

int find_hood_attacker(const HostStates& s, uint32_t e, uint32_t cpe) {
    int found = -1;
    for (uint32_t c = 0; c < cpe; ++c) {
        if (team_car_idx(cpe, c) != 0U) continue;
        const auto& car = s.cars[e * cpe + c];
        if (dist3(car.pos, s.balls[e].pos) < 170.0f) {
            if (found >= 0) return -2;
            found = static_cast<int>(c);
        }
    }
    return found;
}

// ---------------------------------------------------------------------------
void test_bounds_finiteness() {
    struct Case {
        StateSetterMode mode;
        const char* name;
    };
    const Case cases[] = {
        {StateSetterMode::WallAirDribbleState, "wall_air_dribble"},
        {StateSetterMode::BackboardDoubleTapState, "backboard_double_tap"},
        {StateSetterMode::HoodFlickMustyState, "hood_flick_musty"},
    };
    int seed = 100;
    for (const auto& tc : cases) {
        for (uint32_t cpe : {1U, 2U, 4U, 6U}) {
            GpuEnvSetConfig cfg{};
            cfg.num_envs = 128;
            cfg.cars_per_env = cpe;
            cfg.seed = static_cast<uint64_t>(seed++);
            cfg.state_setter_mode = tc.mode;
            GpuEnvSet env(cfg);
            check_state_sane(env, tc.name);
            env.reset();
            check_state_sane(env, tc.name);
        }
    }
}

// ---------------------------------------------------------------------------
void test_wall_air_dribble_geometry() {
    for (uint32_t cpe : {1U, 2U, 4U, 6U}) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 128;
        cfg.cars_per_env = cpe;
        cfg.seed = 200 + cpe;
        cfg.state_setter_mode = StateSetterMode::WallAirDribbleState;
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        int count_team0 = 0;
        int count_team1 = 0;
        int count_side_pos = 0;
        int count_side_neg = 0;

        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            const int atk = find_wall_attacker(s, e, cpe);
            P5_CHECK(atk >= 0);
            if (atk < 0) continue;
            const auto& car = s.cars[e * cpe + static_cast<uint32_t>(atk)];
            const uint8_t team = car.team;
            const float dir_y = (team == 0U) ? 1.0f : -1.0f;
            const float side = (car.pos.x > 0.0f) ? 1.0f : -1.0f;
            if (team == 0U) ++count_team0; else ++count_team1;
            if (side > 0.0f) ++count_side_pos; else ++count_side_neg;

            if (cpe == 1U) {
                P5_CHECK(team == 0U);
            }

            // Attacker on the side wall.
            P5_CHECK(std::fabs(std::fabs(car.pos.x) - 4079.0f) < 1e-3f);
            P5_CHECK(car.pos.z >= 240.0f - 1e-3f && car.pos.z <= 650.0f + 1e-3f);
            P5_CHECK(car.boost >= 70.0f - 1e-3f && car.boost <= 100.0f + 1e-3f);

            // Ball near the same side wall, ahead/above the car.
            P5_CHECK(b.pos.x * side > 0.0f);
            P5_CHECK(std::fabs(b.pos.x) <= 3980.0f + 1e-3f);
            P5_CHECK(std::fabs(b.pos.x) >= 3800.0f);
            P5_CHECK(std::fabs(b.pos.y) <= 4970.0f);
            P5_CHECK(b.pos.z > car.pos.z);
            P5_CHECK(b.pos.z >= 150.0f && b.pos.z <= 1000.0f);

            const float sep = dist3(car.pos, b.pos);
            P5_CHECK(sep >= 150.0f && sep <= 260.0f);
            P5_CHECK(sep >= 180.0f && sep <= 255.0f);

            // Orientation tangent to wall: car up = wall normal (-side, 0, 0).
            const rocketsim_cuda::Quat q = car_quat(car);
            const rocketsim_cuda::Vec3 up = q.up();
            const rocketsim_cuda::Vec3 fwd = q.forward();
            P5_CHECK(std::fabs(up.x - (-side)) < 1e-3f);
            P5_CHECK(std::fabs(up.y) < 1e-3f);
            P5_CHECK(std::fabs(up.z) < 1e-3f);
            P5_CHECK(std::fabs(fwd.x) < 1e-3f);
            P5_CHECK(fwd.y * dir_y > 0.1f);
            P5_CHECK(fwd.z > 0.3f);
            P5_CHECK(std::fabs(fwd.length_sq() - 1.0f) < 1e-3f);

            // Climbing/away velocities mirrored by team and wall side.
            P5_CHECK(car.vel.x * side <= 1e-3f);
            P5_CHECK(car.vel.y * dir_y > 0.0f);
            P5_CHECK(car.vel.z > 0.0f);
            P5_CHECK(car.vel.x * fwd.x + car.vel.y * fwd.y + car.vel.z * fwd.z > 0.0f);
            P5_CHECK(b.vel.x * side < -50.0f);
            P5_CHECK(b.vel.y * dir_y > 0.0f);
            P5_CHECK(b.vel.z > 0.0f);

            // No initial car/ball overlap, ball clear of all cars.
            for (uint32_t c = 0; c < cpe; ++c) {
                P5_CHECK(ball_hitbox_clearance(s.cars[e * cpe + c], b) > 0.0f);
            }

            // Other cars must not sit on the wall.
            for (uint32_t c = 0; c < cpe; ++c) {
                if (static_cast<int>(c) == atk) continue;
                P5_CHECK(std::fabs(s.cars[e * cpe + c].pos.x) < 3900.0f);
            }
        }
        if (cpe > 1U) {
            P5_CHECK(count_team0 > 0);
            P5_CHECK(count_team1 > 0);
        } else {
            P5_CHECK(count_team1 == 0);
        }
        P5_CHECK(count_side_pos > 0);
        P5_CHECK(count_side_neg > 0);
    }
}

// ---------------------------------------------------------------------------
void test_backboard_double_tap_geometry() {
    for (uint32_t cpe : {1U, 2U, 4U, 6U}) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 128;
        cfg.cars_per_env = cpe;
        cfg.seed = 300 + cpe;
        cfg.state_setter_mode = StateSetterMode::BackboardDoubleTapState;
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        int count_team0 = 0;
        int count_team1 = 0;

        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            const int atk = find_airborne_attacker(s, e, cpe);
            P5_CHECK(atk >= 0);
            if (atk < 0) continue;
            const auto& car = s.cars[e * cpe + static_cast<uint32_t>(atk)];
            const uint8_t team = car.team;
            const float dir_y = (team == 0U) ? 1.0f : -1.0f;
            if (team == 0U) ++count_team0; else ++count_team1;
            if (cpe == 1U) {
                P5_CHECK(team == 0U);
            }

            // Ball in flight toward the backboard above the crossbar.
            P5_CHECK(std::fabs(b.pos.y) >= 4200.0f - 1e-2f);
            P5_CHECK(std::fabs(b.pos.y) <= 4850.0f + 1e-2f);
            P5_CHECK(b.pos.y * dir_y > 0.0f);
            P5_CHECK(b.pos.z >= 650.0f - 1e-2f && b.pos.z <= 1500.0f + 1e-2f);
            P5_CHECK(std::fabs(b.pos.x) <= 800.0f);
            P5_CHECK(b.vel.y * dir_y > 200.0f);
            P5_CHECK(b.vel.y * dir_y > 0.0f);

            // Attacker airborne between ball and midfield, moving toward ball/backboard.
            P5_CHECK(car.is_on_ground == 0U);
            P5_CHECK(car.boost >= 60.0f - 1e-3f && car.boost <= 100.0f + 1e-3f);
            P5_CHECK(car.pos.z >= 250.0f && car.pos.z <= 850.0f);
            P5_CHECK(car.pos.y * dir_y > 0.0f);
            P5_CHECK(std::fabs(car.pos.y) < std::fabs(b.pos.y));
            const float gap = std::fabs(b.pos.y) - std::fabs(car.pos.y);
            P5_CHECK(gap >= 400.0f && gap <= 1100.0f);
            const float dx = b.pos.x - car.pos.x;
            const float dy = b.pos.y - car.pos.y;
            const float dz = b.pos.z - car.pos.z;
            P5_CHECK(car.vel.x * dx + car.vel.y * dy + car.vel.z * dz > 0.0f);
            P5_CHECK(car.vel.y * dir_y > 0.0f);
            P5_CHECK(len3(car.vel) > 100.0f);

            for (uint32_t c = 0; c < cpe; ++c) {
                P5_CHECK(ball_hitbox_clearance(s.cars[e * cpe + c], b) > 0.0f);
            }
        }
        if (cpe > 1U) {
            P5_CHECK(count_team0 > 0);
            P5_CHECK(count_team1 > 0);
        } else {
            P5_CHECK(count_team1 == 0);
        }
    }
}

// Steps real simulation with zero float controls and verifies the ball reaches the backboard
// above the crossbar in ~0.5..1.5 s.
void test_backboard_flight_simulation() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 64;
    cfg.cars_per_env = 2;
    cfg.seed = 4242;
    cfg.state_setter_mode = StateSetterMode::BackboardDoubleTapState;
    GpuEnvSet env(cfg);

    const uint32_t E = cfg.num_envs;
    const uint32_t total_cars = env.total_cars();
    float* d_zero_actions = nullptr;
    GIGALEARN_CUDA_CHECK(cudaMalloc(&d_zero_actions, total_cars * 8 * sizeof(float)));
    GIGALEARN_CUDA_CHECK(
        cudaMemsetAsync(d_zero_actions, 0, total_cars * 8 * sizeof(float), env.stream()));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));

    std::vector<rocketsim_cuda::BallStatePOD> balls(E);
    std::vector<float> max_abs_y(E, 0.0f);
    std::vector<float> z_at_max(E, 0.0f);
    std::vector<int> tick_at_max(E, -1);
    std::vector<float> max_z_seen(E, 0.0f);
    std::vector<bool> finite_seen(E, true);

    for (int tick = 1; tick <= 200; ++tick) {
        env.sim_context().Step(0, d_zero_actions);
        env.sim_context().CopyBallStateToHost(balls.data(), 0, E);
        for (uint32_t e = 0; e < E; ++e) {
            const auto& b = balls[e];
            if (!ball_finite(b)) {
                finite_seen[e] = false;
                continue;
            }
            const float ay = std::fabs(b.pos.y);
            max_z_seen[e] = std::max(max_z_seen[e], b.pos.z);
            if (ay > max_abs_y[e]) {
                max_abs_y[e] = ay;
                z_at_max[e] = b.pos.z;
                tick_at_max[e] = tick;
            }
        }
    }

    for (uint32_t e = 0; e < E; ++e) {
        P5_CHECK(finite_seen[e]);
        P5_CHECK(max_abs_y[e] >= 5000.0f);
        P5_CHECK(z_at_max[e] >= 650.0f);
        P5_CHECK(tick_at_max[e] >= 60 && tick_at_max[e] <= 180);
        P5_CHECK(max_z_seen[e] <= 1900.0f);
    }
    check_state_loose(env, "backboard_after_flight");
    GIGALEARN_CUDA_CHECK(cudaFree(d_zero_actions));
}

// ---------------------------------------------------------------------------
void test_hood_flick_geometry() {
    for (uint32_t cpe : {1U, 2U, 4U, 6U}) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 128;
        cfg.cars_per_env = cpe;
        cfg.seed = 400 + cpe;
        cfg.state_setter_mode = StateSetterMode::HoodFlickMustyState;
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        int count_team0 = 0;
        int count_team1 = 0;
        int count_right_pos = 0;
        int count_right_neg = 0;
        int count_yaw_pos = 0;
        int count_yaw_neg = 0;

        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            const int atk = find_hood_attacker(s, e, cpe);
            P5_CHECK(atk >= 0);
            if (atk < 0) continue;
            const auto& car = s.cars[e * cpe + static_cast<uint32_t>(atk)];
            const uint8_t team = car.team;
            const float dir_y = (team == 0U) ? 1.0f : -1.0f;
            if (team == 0U) ++count_team0; else ++count_team1;
            if (cpe == 1U) {
                P5_CHECK(team == 0U);
            }

            const float dist = dist3(car.pos, b.pos);
            P5_CHECK(dist >= 120.0f && dist <= 160.0f);
            P5_CHECK(dist >= 130.0f && dist <= 160.0f);

            const float horiz_speed = std::sqrt(car.vel.x * car.vel.x + car.vel.y * car.vel.y);
            P5_CHECK(horiz_speed >= 600.0f - 1e-2f);
            P5_CHECK(horiz_speed <= 1300.0f + 1e-2f);
            P5_CHECK(std::fabs(car.vel.z) < 1e-3f);
            P5_CHECK(car.pos.z >= 16.9f && car.pos.z <= 80.0f);
            P5_CHECK(car.boost >= 50.0f && car.boost <= 100.0f);

            const rocketsim_cuda::Quat q = car_quat(car);
            const rocketsim_cuda::Vec3 fwd = q.forward();
            const rocketsim_cuda::Vec3 right = q.right();
            P5_CHECK(std::fabs(fwd.z) < 1e-3f);
            P5_CHECK(fwd.y * dir_y > 0.90f);
            P5_CHECK(car.vel.y * dir_y > 0.0f);
            P5_CHECK(b.vel.y * dir_y > 0.0f);
            P5_CHECK(car.pos.y * dir_y > 0.0f);
            P5_CHECK(b.pos.y * dir_y > 0.0f);
            P5_CHECK(car.vel.x * fwd.x + car.vel.y * fwd.y > 0.0f);

            // Ball just above/front of hood in car-local frame.
            const float dx = b.pos.x - car.pos.x;
            const float dy = b.pos.y - car.pos.y;
            const float dz = b.pos.z - car.pos.z;
            const float local_fwd = dx * fwd.x + dy * fwd.y + dz * fwd.z;
            const float local_right = dx * right.x + dy * right.y + dz * right.z;
            P5_CHECK(local_fwd >= 25.0f && local_fwd <= 70.0f);
            P5_CHECK(dz >= 125.0f && dz <= 150.0f);
            P5_CHECK(std::fabs(local_right) >= 1.0f && std::fabs(local_right) <= 30.0f);
            if (local_right > 0.0f) ++count_right_pos; else ++count_right_neg;

            float base_yaw = (dir_y > 0.0f) ? (0.5f * 3.14159265358979323846f)
                                            : (-0.5f * 3.14159265358979323846f);
            float yaw = std::atan2(fwd.y, fwd.x);
            float delta = yaw - base_yaw;
            while (delta > 3.14159265f) delta -= 2.0f * 3.14159265f;
            while (delta < -3.14159265f) delta += 2.0f * 3.14159265f;
            P5_CHECK(std::fabs(delta) >= 0.04f && std::fabs(delta) <= 0.27f);
            if (delta > 0.0f) ++count_yaw_pos; else ++count_yaw_neg;

            for (uint32_t c = 0; c < cpe; ++c) {
                P5_CHECK(ball_hitbox_clearance(s.cars[e * cpe + c], b) > 0.0f);
            }
        }
        if (cpe > 1U) {
            P5_CHECK(count_team0 > 0);
            P5_CHECK(count_team1 > 0);
        } else {
            P5_CHECK(count_team1 == 0);
        }
        P5_CHECK(count_right_pos > 0);
        P5_CHECK(count_right_neg > 0);
        P5_CHECK(count_yaw_pos > 0);
        P5_CHECK(count_yaw_neg > 0);
    }
}

void test_hood_flick_short_steps() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 64;
    cfg.cars_per_env = 4;
    cfg.seed = 777;
    cfg.default_tick_skip = 8;
    cfg.state_setter_mode = StateSetterMode::HoodFlickMustyState;
    GpuEnvSet env(cfg);
    int32_t* d_actions = alloc_zero_int_actions(env.total_cars(), env.stream());

    for (int step = 1; step <= 2; ++step) {
        env.step(d_actions, 8);
        const HostStates s = fetch_states(env);
        check_states_loose(s, cfg.num_envs, cfg.cars_per_env, "hood_short_step");
        P5_CHECK(states_all_finite(s));
        float max_ball_speed = 0.0f;
        float max_car_speed = 0.0f;
        for (const auto& b : s.balls) {
            max_ball_speed = std::max(max_ball_speed, len3(b.vel));
            P5_CHECK(std::fabs(b.pos.x) <= 4200.0f);
            P5_CHECK(std::fabs(b.pos.y) <= 5200.0f);
            P5_CHECK(b.pos.z >= 0.0f && b.pos.z <= 2100.0f);
        }
        for (const auto& c : s.cars) {
            max_car_speed = std::max(max_car_speed, len3(c.vel));
        }
        P5_CHECK(max_ball_speed <= 2500.0f);
        P5_CHECK(max_car_speed <= constants::CAR_MAX_SPEED + 0.5f);
    }
    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
}

// ---------------------------------------------------------------------------
void test_symmetry_and_non_overlap() {
    const StateSetterMode modes[] = {
        StateSetterMode::WallAirDribbleState,
        StateSetterMode::BackboardDoubleTapState,
        StateSetterMode::HoodFlickMustyState,
    };
    for (int m = 0; m < 3; ++m) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 256;
        cfg.cars_per_env = 4;
        cfg.seed = 500 + m;
        cfg.state_setter_mode = modes[m];
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        int t0 = 0, t1 = 0;
        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            // No ball overlaps any car; ball and cars inside arena safe bounds.
            P5_CHECK(std::fabs(b.pos.x) <= 4004.75f + 1e-2f);
            P5_CHECK(std::fabs(b.pos.y) <= 4970.0f + 1e-2f);
            P5_CHECK(b.pos.z >= constants::BALL_RADIUS - 0.5f);
            P5_CHECK(b.pos.z <= 1900.0f + 1e-2f);
            for (uint32_t c = 0; c < cfg.cars_per_env; ++c) {
                const auto& car = s.cars[e * cfg.cars_per_env + c];
                P5_CHECK(ball_hitbox_clearance(car, b) > 0.0f);
                P5_CHECK(std::fabs(car.pos.x) <= 4079.0f + 1e-2f);
                if (m != 0) {
                    P5_CHECK(std::fabs(car.pos.x) <= 3950.0f + 1e-2f);
                }
            }
            int atk = -1;
            if (m == 0) atk = find_wall_attacker(s, e, cfg.cars_per_env);
            else if (m == 1) atk = find_airborne_attacker(s, e, cfg.cars_per_env);
            else atk = find_hood_attacker(s, e, cfg.cars_per_env);
            P5_CHECK(atk >= 0);
            if (atk < 0) continue;
            const auto& car = s.cars[e * cfg.cars_per_env + static_cast<uint32_t>(atk)];
            const uint8_t team = car.team;
            if (team == 0U) ++t0; else ++t1;
            P5_CHECK((car.vel.y > 0.0f) == (team == 0U));
            P5_CHECK((b.vel.y > 0.0f) == (team == 0U));
            if (m == 0) {
                const float side = (car.pos.x > 0.0f) ? 1.0f : -1.0f;
                P5_CHECK((b.pos.x - car.pos.x) * side < 0.0f);
                const rocketsim_cuda::Vec3 up = car_quat(car).up();
                P5_CHECK(up.x * side < 0.0f);
                P5_CHECK(b.vel.x * side < 0.0f);
            } else if (m == 1) {
                P5_CHECK((b.pos.y > 0.0f) == (team == 0U));
                P5_CHECK((car.pos.y > 0.0f) == (team == 0U));
            } else {
                P5_CHECK((b.pos.y > 0.0f) == (team == 0U));
                P5_CHECK((car.pos.y > 0.0f) == (team == 0U));
            }
        }
        P5_CHECK(t0 > 0);
        P5_CHECK(t1 > 0);
    }

    // 1v0: single car is always team 0 attacker.
    for (int m = 0; m < 3; ++m) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 64;
        cfg.cars_per_env = 1;
        cfg.seed = 600 + m;
        cfg.state_setter_mode = modes[m];
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& car = s.cars[e];
            P5_CHECK(car.team == 0U);
            P5_CHECK(ball_hitbox_clearance(car, s.balls[e]) > 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
void test_determinism() {
    const StateSetterMode modes[] = {
        StateSetterMode::WallAirDribbleState,
        StateSetterMode::BackboardDoubleTapState,
        StateSetterMode::HoodFlickMustyState,
    };
    for (int m = 0; m < 3; ++m) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 4;
        cfg.seed = 12345;
        cfg.state_setter_mode = modes[m];
        GpuEnvSet a(cfg);
        GpuEnvSet b(cfg);
        HostStates sa = fetch_states(a);
        HostStates sb = fetch_states(b);
        P5_CHECK(states_identical(sa, sb));
        P5_CHECK(states_all_finite(sa));

        a.reset();
        b.reset();
        sa = fetch_states(a);
        sb = fetch_states(b);
        P5_CHECK(states_identical(sa, sb));
        P5_CHECK(states_all_finite(sa));

        GpuEnvSetConfig cfg_diff = cfg;
        cfg_diff.seed = 54321;
        GpuEnvSet c(cfg_diff);
        HostStates sc = fetch_states(c);
        P5_CHECK(!states_identical(sa, sc));
    }

    // 1000 resets on a small weighted env: finite and deterministic across two instances.
    GpuEnvSetConfig wcfg{};
    wcfg.num_envs = 8;
    wcfg.cars_per_env = 2;
    wcfg.seed = 987654321ULL;
    wcfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
    wcfg.mutator_weights = new_only_weights();
    GpuEnvSet wa(wcfg);
    GpuEnvSet wb(wcfg);
    for (int i = 0; i < 1000; ++i) {
        wa.reset();
        wb.reset();
        const HostStates sa = fetch_states(wa);
        const HostStates sb = fetch_states(wb);
        if (!states_all_finite(sa)) {
            std::cerr << "W2 determinism: non-finite state at reset " << i << "\n";
            ++g_failures;
            break;
        }
        if (!states_identical(sa, sb)) {
            std::cerr << "W2 determinism: mismatch at reset " << i << "\n";
            ++g_failures;
            break;
        }
        if (i == 999) {
            check_states_sane(sa, wcfg.num_envs, wcfg.cars_per_env, "1000_resets");
        }
    }
}

// ---------------------------------------------------------------------------
void test_reset_masked() {
    // Direct mode: unmarked envs untouched, marked envs reset to new setter setup.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 8;
        cfg.cars_per_env = 4;
        cfg.seed = 2468;
        cfg.state_setter_mode = StateSetterMode::WallAirDribbleState;
        GpuEnvSet env(cfg);
        const HostStates before = fetch_states(env);

        uint8_t h_mask[8] = {0, 0, 1, 0, 0, 1, 0, 0};
        uint8_t* d_mask = nullptr;
        GIGALEARN_CUDA_CHECK(cudaMalloc(&d_mask, 8 * sizeof(uint8_t)));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_mask, h_mask, 8 * sizeof(uint8_t), cudaMemcpyHostToDevice, env.stream()));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        env.reset_masked(d_mask);
        const HostStates after = fetch_states(env);

        for (uint32_t e = 0; e < 8; ++e) {
            if (h_mask[e] == 0U) {
                P5_CHECK(env_states_identical(before, after, e, cfg.cars_per_env));
            } else {
                P5_CHECK(env_states_differ(before, after, e, cfg.cars_per_env));
                const int atk = find_wall_attacker(after, e, cfg.cars_per_env);
                P5_CHECK(atk >= 0);
                if (atk >= 0) {
                    const auto& car = after.cars[e * cfg.cars_per_env + static_cast<uint32_t>(atk)];
                    const auto& b = after.balls[e];
                    P5_CHECK(std::fabs(std::fabs(car.pos.x) - 4079.0f) < 1e-2f);
                    P5_CHECK(car.boost >= 70.0f - 1e-3f && car.boost <= 100.0f + 1e-3f);
                    P5_CHECK(dist3(car.pos, b.pos) >= 150.0f && dist3(car.pos, b.pos) <= 260.0f);
                }
            }
        }
        check_states_sane(after, cfg.num_envs, cfg.cars_per_env, "reset_masked_direct");
        GIGALEARN_CUDA_CHECK(cudaFree(d_mask));
    }

    // Weighted mode selecting only new setters (exercises weight index -> mode mapping).
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 8;
        cfg.cars_per_env = 4;
        cfg.seed = 1357;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = new_only_weights();
        GpuEnvSet env(cfg);
        const HostStates before = fetch_states(env);

        uint8_t h_mask[8] = {0, 0, 1, 0, 0, 1, 0, 0};
        uint8_t* d_mask = nullptr;
        GIGALEARN_CUDA_CHECK(cudaMalloc(&d_mask, 8 * sizeof(uint8_t)));
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_mask, h_mask, 8 * sizeof(uint8_t), cudaMemcpyHostToDevice, env.stream()));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        env.reset_masked(d_mask);
        const HostStates after = fetch_states(env);

        for (uint32_t e = 0; e < 8; ++e) {
            if (h_mask[e] == 0U) {
                P5_CHECK(env_states_identical(before, after, e, cfg.cars_per_env));
            } else {
                P5_CHECK(env_states_differ(before, after, e, cfg.cars_per_env));
                // Must look like one of the three new setters.
                const bool is_wall = find_wall_attacker(after, e, cfg.cars_per_env) >= 0;
                const bool is_back = find_airborne_attacker(after, e, cfg.cars_per_env) >= 0;
                const bool is_hood = find_hood_attacker(after, e, cfg.cars_per_env) >= 0;
                P5_CHECK(is_wall || is_back || is_hood);
            }
        }
        check_states_sane(after, cfg.num_envs, cfg.cars_per_env, "reset_masked_weighted");
        GIGALEARN_CUDA_CHECK(cudaFree(d_mask));
    }
}

// ---------------------------------------------------------------------------
void test_weighted_curriculum() {
    // All weights 1 except replay (null-safe disabled): 12 active mutators, all sane.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 512;
        cfg.cars_per_env = 4;
        cfg.seed = 31415;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = MutatorWeights{};
        for (float& w : cfg.mutator_weights.weights) w = 1.0f;
        cfg.mutator_weights.weights[9] = 0.0f; // replay (no file)
        GpuEnvSet env(cfg);
        const HostStates s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_all");
        int wall_count = 0, back_count = 0, hood_count = 0;
        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            if (find_wall_attacker(s, e, cfg.cars_per_env) >= 0) ++wall_count;
            if (std::fabs(b.pos.y) >= 4199.0f && std::fabs(b.pos.y) <= 4701.0f &&
                b.pos.z >= 759.0f && b.pos.z <= 1351.0f &&
                find_airborne_attacker(s, e, cfg.cars_per_env) >= 0) {
                ++back_count;
            }
            if (find_hood_attacker(s, e, cfg.cars_per_env) >= 0) ++hood_count;
        }
        P5_CHECK(wall_count > 0);
        P5_CHECK(back_count > 0);
        P5_CHECK(hood_count > 0);
    }

    // Single-weight selection for each new mutator (weight indices 10, 11, 12).
    {
        const uint32_t new_weight_indices[3] = {10, 11, 12};
        for (uint32_t wi : new_weight_indices) {
            GpuEnvSetConfig cfg{};
            cfg.num_envs = 128;
            cfg.cars_per_env = 4;
            cfg.seed = 424242;
            cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
            for (float& x : cfg.mutator_weights.weights) x = 0.0f;
            cfg.mutator_weights.weights[wi] = 1.0f;
            GpuEnvSet env(cfg);
            const HostStates s = fetch_states(env);
            check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_single_new");
            for (uint32_t e = 0; e < cfg.num_envs; ++e) {
                const auto& b = s.balls[e];
                if (wi == 10U) {
                    const int atk = find_wall_attacker(s, e, cfg.cars_per_env);
                    P5_CHECK(atk >= 0);
                    if (atk >= 0) {
                        const auto& car = s.cars[e * cfg.cars_per_env + static_cast<uint32_t>(atk)];
                        P5_CHECK(car.boost >= 70.0f - 1e-3f && car.boost <= 100.0f + 1e-3f);
                        P5_CHECK(std::fabs(car.pos.x) > 4000.0f);
                        P5_CHECK(b.pos.z > car.pos.z);
                    }
                } else if (wi == 11U) {
                    const int atk = find_airborne_attacker(s, e, cfg.cars_per_env);
                    P5_CHECK(atk >= 0);
                    P5_CHECK(std::fabs(b.pos.y) >= 4200.0f - 1e-2f);
                    P5_CHECK(std::fabs(b.pos.y) <= 4850.0f + 1e-2f);
                    P5_CHECK(b.pos.z >= 650.0f - 1e-2f && b.pos.z <= 1500.0f + 1e-2f);
                } else {
                    const int atk = find_hood_attacker(s, e, cfg.cars_per_env);
                    P5_CHECK(atk >= 0);
                    if (atk >= 0) {
                        const auto& car = s.cars[e * cfg.cars_per_env + static_cast<uint32_t>(atk)];
                        const float dist = dist3(car.pos, b.pos);
                        P5_CHECK(dist >= 120.0f && dist <= 160.0f);
                    }
                }
            }
        }
    }

    // Old indices keep behavior: 0 kickoff, 3 shot_striker, 5 aerial, 8 wall_play,
    // 9 replay without file falls back to kickoff; all-zero weights fall back to kickoff.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 128;
        cfg.cars_per_env = 4;
        cfg.seed = 271828;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = weights_only({{0, 1.0f}});
        GpuEnvSet env(cfg);
        HostStates s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_kickoff");
        for (const auto& b : s.balls) {
            P5_CHECK(std::fabs(b.pos.x) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.y) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.z - 93.15f) < 0.1f);
        }

        // aerial (index 5)
        env.set_mutator_weights(weights_only({{5, 1.0f}}));
        env.reset();
        s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_aerial");
        double mean_z = 0.0;
        for (const auto& b : s.balls) {
            P5_CHECK(b.pos.z >= 650.0f - 1.0f);
            mean_z += b.pos.z;
        }
        P5_CHECK(mean_z / cfg.num_envs > 400.0);

        // shot_striker (index 3)
        env.set_mutator_weights(weights_only({{3, 1.0f}}));
        env.reset();
        s = fetch_states(env);
        for (const auto& b : s.balls) {
            P5_CHECK(std::fabs(b.pos.y) >= 2200.0f - 1.0f);
            P5_CHECK(std::fabs(b.pos.y) <= 4100.0f + 1.0f);
            P5_CHECK(b.pos.z <= 450.0f + 1.0f);
        }

        // wall_play (index 8)
        env.set_mutator_weights(weights_only({{8, 1.0f}}));
        env.reset();
        s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_wall_play");
        for (uint32_t e = 0; e < cfg.num_envs; ++e) {
            const auto& b = s.balls[e];
            P5_CHECK(std::fabs(b.pos.x) >= 3600.0f - 1e-2f);
            P5_CHECK(std::fabs(b.pos.x) <= 3980.0f + 1e-2f);
            bool wall_car = false;
            for (uint32_t c = 0; c < cfg.cars_per_env; ++c) {
                if (std::fabs(s.cars[e * cfg.cars_per_env + c].pos.x) > 4000.0f) {
                    wall_car = true;
                }
            }
            P5_CHECK(wall_car);
        }

        // replay (index 9) without replay file -> kernel masks replay, sum 0 -> kickoff.
        env.set_mutator_weights(weights_only({{9, 1.0f}}));
        env.reset();
        s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_replay_fallback");
        for (const auto& b : s.balls) {
            P5_CHECK(std::fabs(b.pos.x) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.y) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.z - 93.15f) < 0.1f);
        }

        // All-zero weights: env normalize fallback kickoff=1.
        env.set_mutator_weights(weights_only({}));
        env.reset();
        s = fetch_states(env);
        check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "weighted_zero_fallback");
        for (const auto& b : s.balls) {
            P5_CHECK(std::fabs(b.pos.x) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.y) < 1e-2f);
            P5_CHECK(std::fabs(b.pos.z - 93.15f) < 0.1f);
        }
    }
}

// ---------------------------------------------------------------------------
void test_config_and_packed() {
    const std::string good = R"({
      "version": 11,
      "mutator_weights": {
        "kickoff": 1, "fuzzed_kickoff": 2, "random": 3, "shot_striker": 4,
        "save_defense": 5, "aerial": 6, "air_dribble": 7, "double_tap": 8,
        "wall_play": 9, "replay": 10,
        "wall_air_dribble": 250, "backboard_double_tap": -5, "hood_flick_musty": 42.5
      },
      "ppo": {
        "lr": 0.0003, "policy_lr": 0.0001, "critic_lr": 0.0005,
        "shared_head_lr": 0.00005
      }
    })";
    DynamicConfig c = parse_dynamic_config_json(good);
    P5_CHECK(c.version == 11);
    P5_CHECK(c.mutator_weights.wall_air_dribble == 100.0f);
    P5_CHECK(c.mutator_weights.backboard_double_tap == 0.0f);
    P5_CHECK(std::fabs(c.mutator_weights.hood_flick_musty - 42.5f) < 1e-4f);
    P5_CHECK(std::fabs(c.mutator_weights.kickoff - 1.0f) < 1e-6f);
    P5_CHECK(std::fabs(c.mutator_weights.replay - 10.0f) < 1e-6f);
    P5_CHECK(std::fabs(c.ppo.policy_lr - 1e-4) < 1e-12);
    P5_CHECK(std::fabs(c.ppo.critic_lr - 5e-4) < 1e-12);
    P5_CHECK(std::fabs(c.ppo.shared_head_lr - 5e-5) < 1e-12);

    // Serialize -> parse round-trip preserves all 13 weights + optional LR values.
    const std::string serialized = serialize_dynamic_config_json(c);
    P5_CHECK(serialized.find("wall_air_dribble") != std::string::npos);
    P5_CHECK(serialized.find("backboard_double_tap") != std::string::npos);
    P5_CHECK(serialized.find("hood_flick_musty") != std::string::npos);
    P5_CHECK(serialized.find("policy_lr") != std::string::npos);
    P5_CHECK(serialized.find("critic_lr") != std::string::npos);
    P5_CHECK(serialized.find("shared_head_lr") != std::string::npos);
    DynamicConfig c2 = parse_dynamic_config_json(serialized);
    P5_CHECK(c2.mutator_weights.kickoff == c.mutator_weights.kickoff);
    P5_CHECK(c2.mutator_weights.fuzzed_kickoff == c.mutator_weights.fuzzed_kickoff);
    P5_CHECK(c2.mutator_weights.random == c.mutator_weights.random);
    P5_CHECK(c2.mutator_weights.shot_striker == c.mutator_weights.shot_striker);
    P5_CHECK(c2.mutator_weights.save_defense == c.mutator_weights.save_defense);
    P5_CHECK(c2.mutator_weights.aerial == c.mutator_weights.aerial);
    P5_CHECK(c2.mutator_weights.air_dribble == c.mutator_weights.air_dribble);
    P5_CHECK(c2.mutator_weights.double_tap == c.mutator_weights.double_tap);
    P5_CHECK(c2.mutator_weights.wall_play == c.mutator_weights.wall_play);
    P5_CHECK(c2.mutator_weights.replay == c.mutator_weights.replay);
    P5_CHECK(c2.mutator_weights.wall_air_dribble == c.mutator_weights.wall_air_dribble);
    P5_CHECK(c2.mutator_weights.backboard_double_tap == c.mutator_weights.backboard_double_tap);
    P5_CHECK(c2.mutator_weights.hood_flick_musty == c.mutator_weights.hood_flick_musty);
    P5_CHECK(std::fabs(c2.ppo.policy_lr - c.ppo.policy_lr) < 1e-12);
    P5_CHECK(std::fabs(c2.ppo.critic_lr - c.ppo.critic_lr) < 1e-12);
    P5_CHECK(std::fabs(c2.ppo.shared_head_lr - c.ppo.shared_head_lr) < 1e-12);

    // All-zero weights fallback to kickoff = 1.
    const std::string zero_json = R"({
      "mutator_weights": {
        "kickoff": 0, "fuzzed_kickoff": 0, "random": 0, "shot_striker": 0,
        "save_defense": 0, "aerial": 0, "air_dribble": 0, "double_tap": 0,
        "wall_play": 0, "replay": 0, "wall_air_dribble": 0,
        "backboard_double_tap": 0, "hood_flick_musty": 0
      }
    })";
    DynamicConfig z = parse_dynamic_config_json(zero_json);
    P5_CHECK(z.mutator_weights.kickoff == 1.0f);
    for (uint32_t i = 1; i < kNumMutators; ++i) {
        // all non-kickoff weights stay zero
        const auto mw = to_mutator_weights(z);
        P5_CHECK(mw.weights[i] == 0.0f);
    }

    // Optional PPO LR clamping + sentinel serialization omission.
    const std::string lr_json = R"({
      "ppo": {"lr": 0.0003, "policy_lr": 5.0, "critic_lr": 1e-12, "shared_head_lr": -2.0}
    })";
    DynamicConfig lr = parse_dynamic_config_json(lr_json);
    P5_CHECK(std::fabs(lr.ppo.policy_lr - 1e-2) < 1e-12);
    P5_CHECK(std::fabs(lr.ppo.critic_lr - 1e-6) < 1e-12);
    P5_CHECK(lr.ppo.shared_head_lr == -1.0);
    const std::string lr_ser = serialize_dynamic_config_json(lr);
    P5_CHECK(lr_ser.find("shared_head_lr") == std::string::npos);
    DynamicConfig lr_rt = parse_dynamic_config_json(lr_ser);
    P5_CHECK(lr_rt.ppo.shared_head_lr == -1.0);
    P5_CHECK(std::fabs(lr_rt.ppo.policy_lr - 1e-2) < 1e-12);

    // Manual clamp + all-zero fallback.
    DynamicConfig manual{};
    manual.mutator_weights.kickoff = 0.0f;
    manual.mutator_weights.wall_air_dribble = -3.0f;
    manual.mutator_weights.backboard_double_tap = 500.0f;
    manual.mutator_weights.hood_flick_musty = 0.0f;
    clamp_dynamic_config(manual);
    P5_CHECK(manual.mutator_weights.wall_air_dribble == 0.0f);
    P5_CHECK(manual.mutator_weights.backboard_double_tap == 100.0f);
    P5_CHECK(manual.mutator_weights.hood_flick_musty == 0.0f);

    DynamicConfig all_zero{};
    all_zero.mutator_weights.kickoff = 0.0f;
    all_zero.mutator_weights.fuzzed_kickoff = 0.0f;
    all_zero.mutator_weights.random = 0.0f;
    all_zero.mutator_weights.shot_striker = 0.0f;
    all_zero.mutator_weights.save_defense = 0.0f;
    all_zero.mutator_weights.aerial = 0.0f;
    all_zero.mutator_weights.air_dribble = 0.0f;
    all_zero.mutator_weights.double_tap = 0.0f;
    all_zero.mutator_weights.wall_play = 0.0f;
    all_zero.mutator_weights.replay = 0.0f;
    all_zero.mutator_weights.wall_air_dribble = 0.0f;
    all_zero.mutator_weights.backboard_double_tap = 0.0f;
    all_zero.mutator_weights.hood_flick_musty = 0.0f;
    clamp_dynamic_config(all_zero);
    P5_CHECK(all_zero.mutator_weights.kickoff == 1.0f);

    // Non-finite new fields rejected.
    {
        DynamicConfig nan_cfg{};
        nan_cfg.mutator_weights.hood_flick_musty = std::nanf("");
        bool threw = false;
        try { clamp_dynamic_config(nan_cfg); } catch (const std::exception&) { threw = true; }
        P5_CHECK(threw);
        DynamicConfig nan_lr{};
        nan_lr.ppo.policy_lr = std::numeric_limits<double>::infinity();
        threw = false;
        try { clamp_dynamic_config(nan_lr); } catch (const std::exception&) { threw = true; }
        P5_CHECK(threw);
    }

    // to_mutator_weights maps indices 10..12.
    DynamicConfig m{};
    m.mutator_weights.wall_air_dribble = 10.0f;
    m.mutator_weights.backboard_double_tap = 11.0f;
    m.mutator_weights.hood_flick_musty = 12.0f;
    const MutatorWeights mw = to_mutator_weights(m);
    P5_CHECK(mw.weights[10] == 10.0f);
    P5_CHECK(mw.weights[11] == 11.0f);
    P5_CHECK(mw.weights[12] == 12.0f);

    // PackedDynamicConfig round-trip preserves 13 weights and optional LR sentinel/values.
    DynamicConfig pc{};
    pc.version = 12;
    pc.mutator_weights.kickoff = 1.0f;
    pc.mutator_weights.fuzzed_kickoff = 2.0f;
    pc.mutator_weights.random = 3.0f;
    pc.mutator_weights.shot_striker = 4.0f;
    pc.mutator_weights.save_defense = 5.0f;
    pc.mutator_weights.aerial = 6.0f;
    pc.mutator_weights.air_dribble = 7.0f;
    pc.mutator_weights.double_tap = 8.0f;
    pc.mutator_weights.wall_play = 9.0f;
    pc.mutator_weights.replay = 10.0f;
    pc.mutator_weights.wall_air_dribble = 10.5f;
    pc.mutator_weights.backboard_double_tap = 11.5f;
    pc.mutator_weights.hood_flick_musty = 12.5f;
    pc.ppo.lr = 3e-4;
    pc.ppo.policy_lr = 1e-4;
    pc.ppo.critic_lr = -1.0;
    pc.ppo.shared_head_lr = 5e-5;
    pc.reward_weights.zero_sum = true;

    const PackedDynamicConfig pk = pack_dynamic_config(pc, true, true, 77);
    P5_CHECK(pk.mutator_weights[10] == 10.5f);
    P5_CHECK(pk.mutator_weights[11] == 11.5f);
    P5_CHECK(pk.mutator_weights[12] == 12.5f);
    P5_CHECK(pk.ppo_policy_lr == 1e-4);
    P5_CHECK(pk.ppo_critic_lr == -1.0);
    P5_CHECK(pk.ppo_shared_head_lr == 5e-5);
    const DynamicConfig up = unpack_dynamic_config(pk);
    P5_CHECK(up.version == 12);
    P5_CHECK(up.mutator_weights.kickoff == 1.0f);
    P5_CHECK(up.mutator_weights.fuzzed_kickoff == 2.0f);
    P5_CHECK(up.mutator_weights.random == 3.0f);
    P5_CHECK(up.mutator_weights.shot_striker == 4.0f);
    P5_CHECK(up.mutator_weights.save_defense == 5.0f);
    P5_CHECK(up.mutator_weights.aerial == 6.0f);
    P5_CHECK(up.mutator_weights.air_dribble == 7.0f);
    P5_CHECK(up.mutator_weights.double_tap == 8.0f);
    P5_CHECK(up.mutator_weights.wall_play == 9.0f);
    P5_CHECK(up.mutator_weights.replay == 10.0f);
    P5_CHECK(up.mutator_weights.wall_air_dribble == 10.5f);
    P5_CHECK(up.mutator_weights.backboard_double_tap == 11.5f);
    P5_CHECK(up.mutator_weights.hood_flick_musty == 12.5f);
    P5_CHECK(std::fabs(up.ppo.lr - 3e-4) < 1e-12);
    P5_CHECK(std::fabs(up.ppo.policy_lr - 1e-4) < 1e-12);
    P5_CHECK(up.ppo.critic_lr == -1.0);
    P5_CHECK(std::fabs(up.ppo.shared_head_lr - 5e-5) < 1e-12);
    P5_CHECK(up.reward_weights.zero_sum);

    // Sentinel-only config round-trips too.
    DynamicConfig sent{};
    sent.ppo.policy_lr = -1.0;
    sent.ppo.critic_lr = -1.0;
    sent.ppo.shared_head_lr = -1.0;
    const DynamicConfig up_sent = unpack_dynamic_config(pack_dynamic_config(sent));
    P5_CHECK(up_sent.ppo.policy_lr == -1.0);
    P5_CHECK(up_sent.ppo.critic_lr == -1.0);
    P5_CHECK(up_sent.ppo.shared_head_lr == -1.0);
}

// ---------------------------------------------------------------------------
void test_cuda_graph_and_parity() {
    MutatorWeights all_weights{};
    for (float& w : all_weights.weights) w = 1.0f;
    all_weights.weights[9] = 0.0f; // replay without file

    // Weighted new mutators under CUDA Graph capture + repeated replays.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 64;
        cfg.cars_per_env = 4;
        cfg.seed = 999;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = all_weights;
        // Force terminal timeout every step so reset_masked + weighted setter run under graph.
        cfg.terminal_config.use_timeout = true;
        cfg.terminal_config.timeout_seconds = 0.01f;
        GpuEnvSet env(cfg);
        int32_t* d_actions = alloc_zero_int_actions(env.total_cars(), env.stream());
        for (int i = 0; i < 5; ++i) {
            env.step_and_reset_graphed(d_actions, 8);
            check_state_sane(env, "graph_weighted");
            const auto rewards = download(env.rewards(), env.total_cars(), env.stream());
            for (float r : rewards) P5_CHECK(std::isfinite(r));
        }
        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }

    // Each new setter directly under CUDA Graph.
    for (StateSetterMode mode : {StateSetterMode::WallAirDribbleState,
                                 StateSetterMode::BackboardDoubleTapState,
                                 StateSetterMode::HoodFlickMustyState}) {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 2;
        cfg.seed = 321;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = mode;
        cfg.terminal_config.use_timeout = true;
        cfg.terminal_config.timeout_seconds = 0.01f;
        GpuEnvSet env(cfg);
        int32_t* d_actions = alloc_zero_int_actions(env.total_cars(), env.stream());
        for (int i = 0; i < 3; ++i) {
            env.step_and_reset_graphed(d_actions, 8);
        }
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        check_state_sane(env, "graph_direct_new");
        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }

    // Eager vs CUDA Graph parity with aligned RNG seed/config.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 4;
        cfg.seed = 31337;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = all_weights;
        cfg.terminal_config.use_timeout = true;
        cfg.terminal_config.timeout_seconds = 0.01f;
        GpuEnvSet eager(cfg);
        GpuEnvSet graphed(cfg);
        int32_t* a_eager = alloc_zero_int_actions(eager.total_cars(), eager.stream());
        int32_t* a_graph = alloc_zero_int_actions(graphed.total_cars(), graphed.stream());
        for (int step = 0; step < 4; ++step) {
            eager.step_and_reset(a_eager, 8);
            graphed.step_and_reset_graphed(a_graph, 8);
            const HostStates se = fetch_states(eager);
            const HostStates sg = fetch_states(graphed);
            check_states_sane(se, cfg.num_envs, cfg.cars_per_env, "eager_parity");
            check_states_sane(sg, cfg.num_envs, cfg.cars_per_env, "graph_parity");
            P5_CHECK(states_close(se, sg, 1e-4f));
        }
        GIGALEARN_CUDA_CHECK(cudaFree(a_eager));
        GIGALEARN_CUDA_CHECK(cudaFree(a_graph));
    }

    // Multi-replay weighted graph sanity with natural (non-forced) episode evolution.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 4;
        cfg.seed = 8642;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = StateSetterMode::WeightedCurriculum;
        cfg.mutator_weights = all_weights;
        GpuEnvSet env(cfg);
        int32_t* d_actions = alloc_zero_int_actions(env.total_cars(), env.stream());
        for (int i = 0; i < 6; ++i) {
            env.step_and_reset_graphed(d_actions, 8);
            check_state_loose(env, "graph_weighted_free_run");
        }
        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }

    // reset_masked inside CUDA Graph driven by terminal reset mask (timeout every step).
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 32;
        cfg.cars_per_env = 2;
        cfg.seed = 555;
        cfg.default_tick_skip = 8;
        cfg.state_setter_mode = StateSetterMode::BackboardDoubleTapState;
        cfg.terminal_config.use_timeout = true;
        cfg.terminal_config.timeout_seconds = 0.01f; // 1 tick -> reset every step
        GpuEnvSet env(cfg);
        int32_t* d_actions = alloc_zero_int_actions(env.total_cars(), env.stream());
        for (int i = 0; i < 4; ++i) {
            env.step_and_reset_graphed(d_actions, 8);
            const HostStates s = fetch_states(env);
            check_states_sane(s, cfg.num_envs, cfg.cars_per_env, "graph_reset_masked");
            for (uint32_t e = 0; e < cfg.num_envs; ++e) {
                const auto& b = s.balls[e];
                P5_CHECK(std::fabs(b.pos.y) >= 4200.0f - 1e-2f);
                P5_CHECK(std::fabs(b.pos.y) <= 4850.0f + 1e-2f);
                P5_CHECK(b.pos.z >= 650.0f - 1e-2f && b.pos.z <= 1500.0f + 1e-2f);
            }
        }
        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    const int before = g_failures;
    try {
        fn();
    } catch (const std::exception& e) {
        std::cerr << "W2 SETTER TEST EXCEPTION in " << name << ": " << e.what() << "\n";
        ++g_failures;
    }
    const int added = g_failures - before;
    if (added > 0) {
        std::cerr << "W2 setter test '" << name << "' failed with " << added << " check(s)\n";
    }
}

} // namespace

int run_phase5_setter_tests() {
    g_failures = 0;
    run_test("bounds_finiteness", test_bounds_finiteness);
    run_test("wall_air_geometry", test_wall_air_dribble_geometry);
    run_test("backboard_geometry", test_backboard_double_tap_geometry);
    run_test("backboard_flight", test_backboard_flight_simulation);
    run_test("hood_geometry", test_hood_flick_geometry);
    run_test("hood_short_steps", test_hood_flick_short_steps);
    run_test("symmetry_non_overlap", test_symmetry_and_non_overlap);
    run_test("determinism", test_determinism);
    run_test("reset_masked", test_reset_masked);
    run_test("weighted_curriculum", test_weighted_curriculum);
    run_test("config_packed", test_config_and_packed);
    run_test("cuda_graph_parity", test_cuda_graph_and_parity);
    return g_failures;
}
