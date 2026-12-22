// Phase 5C W5 core tests (CUDA/C++ without LibTorch):
//  A. MechanicStepEvents detector contracts + threshold calibration
//  B. Fused reward kernel new terms, penalty, zero-sum/team-spirit, telemetry,
//     host validation and legacy behavior
//  C. DynamicConfig JSON/clamp/roundtrip, PackedDynamicConfig, apply_dynamic_config,
//     hot-reload simulation and GpuEnvSet telemetry integration.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/mechanic_detector.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace gigalearn_cuda;

namespace {

int g_failures = 0;

#define T_CHECK(cond)                                                                   \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "CHECK FAILED " << __FILE__ << ":" << __LINE__ << " : " #cond  \
                      << "\n";                                                          \
            ++g_failures;                                                               \
        }                                                                               \
    } while (false)

// ----------------------------------------------------------------------------
// Documented Phase 5A/5C detector thresholds (must remain unchanged).
// ----------------------------------------------------------------------------
namespace md = mechanic_detector;

static_assert(sizeof(MechanicStepEvents) == 8, "MechanicStepEvents must be 8 bytes");
static_assert(std::is_trivially_copyable_v<PackedDynamicConfig>,
              "PackedDynamicConfig must be trivially copyable");
static_assert(std::is_standard_layout_v<PackedDynamicConfig>,
              "PackedDynamicConfig must be standard layout");

static_assert(md::kAirMinHeight == 250.0f, "air_dribble min ball height");
static_assert(md::kAirDribbleMinTouches == 3, "air_dribble min touches");
static_assert(md::kAirDribbleMaxGapTicks == 150, "air_dribble max gap");
static_assert(md::kFlipResetMinBallHeight == 250.0f, "flip_reset min ball height");
static_assert(md::kFlipResetMinCarAltitude == 120.0f, "flip_reset min car altitude");
static_assert(md::kFlipResetCooldownTicks == 60, "flip_reset cooldown");
static_assert(md::kDoubleTapMinBallHeight == 250.0f, "double_tap min ball height");
static_assert(md::kBackboardMinAbsY == 4300.0f, "backboard min |y|");
static_assert(md::kBackboardMinZ == 650.0f, "backboard min z");
static_assert(md::kBackboardHardAbsY == 4900.0f, "backboard hard |y|");
static_assert(md::kDoubleTapWindowTicks == 360, "double_tap window");
static_assert(md::kDoubleTapGoalWindowTicks == 240, "double_tap goal window");
static_assert(md::kDoubleTapCooldownTicks == 60, "double_tap cooldown");
static_assert(md::kMustyMaxBallDistance == 220.0f, "musty max ball distance");
static_assert(md::kMustyMinBallSpeedDelta == 550.0f, "musty min ball speed delta");
static_assert(md::kMustyMinUpwardDelta == 150.0f, "musty min upward delta");
static_assert(md::kMustyMaxCarUpZ == 0.35f, "musty max car up.z");
static_assert(md::kMustyMaxUpDotBall == 0.25f, "musty max up dot ball");
static_assert(md::kMustyCooldownTicks == 90, "musty cooldown");
static_assert(md::kSpinMinAngVel == 2.5f, "spin min angular velocity");
static_assert(md::kSpinTouchGraceTicks == 120, "spin touch grace");
static_assert(md::kMechanicalGoalWindowTicks == 600, "mechanical goal window");
static_assert(md::kAirTimeMinBallHeight == 250.0f, "air_time min ball height");
static_assert(md::kAirTimeMaxBallDist == 450.0f, "air_time max ball distance");

// ----------------------------------------------------------------------------
// Generic helpers
// ----------------------------------------------------------------------------
template <typename T>
std::vector<T> download_vec(const T* d, std::size_t n, cudaStream_t s) {
    std::vector<T> h(n);
    if (n > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost, s));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

template <typename T>
T download_scalar(const T* d, cudaStream_t s) {
    T h{};
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(&h, d, sizeof(T), cudaMemcpyDeviceToHost, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

template <typename T>
void upload_vec(DeviceBuffer<T>& d, const std::vector<T>& h, cudaStream_t s) {
    if (!h.empty()) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d.data(), h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, s));
    }
}

std::vector<float> download_floats(const float* d, std::size_t n, cudaStream_t s) {
    return download_vec(d, n, s);
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

bool near_f(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

int32_t* alloc_zero_actions(uint32_t total_cars, cudaStream_t s) {
    int32_t* d = nullptr;
    const std::size_t bytes = static_cast<std::size_t>(total_cars) * sizeof(int32_t);
    GIGALEARN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d), bytes));
    GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d, 0, bytes, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return d;
}

// ----------------------------------------------------------------------------
// A. Synthetic detector rig emitting MechanicStepEvents.
// ----------------------------------------------------------------------------
class StepEventsRig {
public:
    StepEventsRig(uint32_t num_envs_, uint32_t cars_per_env_)
        : num_envs(num_envs_)
        , cars_per_env(cars_per_env_)
        , total_cars(num_envs_ * cars_per_env_)
    {
        const std::size_t E = num_envs;
        const std::size_t C = total_cars;

        ball_px.resize(E); ball_py.resize(E); ball_pz.resize(E);
        ball_vx.resize(E); ball_vy.resize(E); ball_vz.resize(E);
        prev_vx.resize(E); prev_vy.resize(E); prev_vz.resize(E);
        is_goal.resize(E); scoring_team.resize(E); mask.resize(E);

        car_px.resize(C); car_py.resize(C); car_pz.resize(C);
        qw.resize(C); qx.resize(C); qy.resize(C); qz.resize(C);
        avx.resize(C); avy.resize(C); avz.resize(C);
        is_on_ground.resize(C); has_flipped.resize(C);
        has_double_jumped.resize(C); has_jumped.resize(C);
        is_flipping.resize(C); team.resize(C);
        delta_touches.resize(C); delta_goals.resize(C);

        d_ball_px.allocate(E); d_ball_py.allocate(E); d_ball_pz.allocate(E);
        d_ball_vx.allocate(E); d_ball_vy.allocate(E); d_ball_vz.allocate(E);
        d_prev_vx.allocate(E); d_prev_vy.allocate(E); d_prev_vz.allocate(E);
        d_is_goal.allocate(E); d_scoring_team.allocate(E); d_mask.allocate(E);

        d_car_px.allocate(C); d_car_py.allocate(C); d_car_pz.allocate(C);
        d_qw.allocate(C); d_qx.allocate(C); d_qy.allocate(C); d_qz.allocate(C);
        d_avx.allocate(C); d_avy.allocate(C); d_avz.allocate(C);
        d_is_on_ground.allocate(C); d_has_flipped.allocate(C);
        d_has_double_jumped.allocate(C); d_has_jumped.allocate(C);
        d_is_flipping.allocate(C); d_team.allocate(C);
        d_delta_touches.allocate(C); d_delta_goals.allocate(C);

        d_env_state.allocate(E);
        d_car_state.allocate(C);
        d_counters.allocate(1);
        d_step_events.allocate(C);

        reset_all();
    }

    std::size_t ci(uint32_t e, uint32_t c) const {
        return static_cast<std::size_t>(e) * cars_per_env + c;
    }

    static void quat_tilt_x(float degrees, float& w, float& x, float& y, float& z) {
        const float half = degrees * 0.5f * 3.14159265358979323846f / 180.0f;
        w = std::cos(half);
        x = std::sin(half);
        y = 0.0f;
        z = 0.0f;
    }

    void reset_device_state() {
        cudaStream_t s = stream_.get();
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_env_state.data(), 0, d_env_state.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_car_state.data(), 0, d_car_state.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_counters.data(), 0, d_counters.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_step_events.data(), 0, d_step_events.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    void reset_all() {
        for (uint32_t e = 0; e < num_envs; ++e) {
            ball_px[e] = 0.0f; ball_py[e] = 0.0f; ball_pz[e] = 1000.0f;
            ball_vx[e] = 0.0f; ball_vy[e] = 0.0f; ball_vz[e] = 0.0f;
            prev_vx[e] = 0.0f; prev_vy[e] = 0.0f; prev_vz[e] = 0.0f;
            is_goal[e] = 0; scoring_team[e] = 0; mask[e] = 0;
        }
        for (uint32_t e = 0; e < num_envs; ++e) {
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                const std::size_t i = ci(e, c);
                car_px[i] = 0.0f; car_py[i] = 0.0f; car_pz[i] = 17.0f;
                qw[i] = 1.0f; qx[i] = 0.0f; qy[i] = 0.0f; qz[i] = 0.0f;
                avx[i] = 0.0f; avy[i] = 0.0f; avz[i] = 0.0f;
                is_on_ground[i] = 1; has_flipped[i] = 0;
                has_double_jumped[i] = 0; has_jumped[i] = 0;
                is_flipping[i] = 0;
                team[i] = static_cast<uint8_t>(c & 1u);
                delta_touches[i] = 0; delta_goals[i] = 0;
            }
        }
        reset_device_state();
    }

    void set_ball(uint32_t e, float x, float y, float z,
                  float vx = 0.0f, float vy = 0.0f, float vz = 0.0f) {
        ball_px[e] = x; ball_py[e] = y; ball_pz[e] = z;
        ball_vx[e] = vx; ball_vy[e] = vy; ball_vz[e] = vz;
    }

    void set_prev_ball_vel(uint32_t e, float vx, float vy, float vz) {
        prev_vx[e] = vx; prev_vy[e] = vy; prev_vz[e] = vz;
    }

    void set_car_airborne(uint32_t e, uint32_t c, bool airborne, float z = 300.0f) {
        const std::size_t i = ci(e, c);
        is_on_ground[i] = airborne ? 0u : 1u;
        car_pz[i] = airborne ? z : 17.0f;
    }

    void upload_all() {
        cudaStream_t s = stream_.get();
#define GL_UPLOAD(vec, buf)                                                             \
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync((buf).data(), (vec).data(),                \
            (vec).size() * sizeof((vec)[0]), cudaMemcpyHostToDevice, s))
        GL_UPLOAD(ball_px, d_ball_px); GL_UPLOAD(ball_py, d_ball_py);
        GL_UPLOAD(ball_pz, d_ball_pz);
        GL_UPLOAD(ball_vx, d_ball_vx); GL_UPLOAD(ball_vy, d_ball_vy);
        GL_UPLOAD(ball_vz, d_ball_vz);
        GL_UPLOAD(prev_vx, d_prev_vx); GL_UPLOAD(prev_vy, d_prev_vy);
        GL_UPLOAD(prev_vz, d_prev_vz);
        GL_UPLOAD(is_goal, d_is_goal); GL_UPLOAD(scoring_team, d_scoring_team);
        GL_UPLOAD(car_px, d_car_px); GL_UPLOAD(car_py, d_car_py);
        GL_UPLOAD(car_pz, d_car_pz);
        GL_UPLOAD(qw, d_qw); GL_UPLOAD(qx, d_qx); GL_UPLOAD(qy, d_qy);
        GL_UPLOAD(qz, d_qz);
        GL_UPLOAD(avx, d_avx); GL_UPLOAD(avy, d_avy); GL_UPLOAD(avz, d_avz);
        GL_UPLOAD(is_on_ground, d_is_on_ground);
        GL_UPLOAD(has_flipped, d_has_flipped);
        GL_UPLOAD(has_double_jumped, d_has_double_jumped);
        GL_UPLOAD(has_jumped, d_has_jumped);
        GL_UPLOAD(is_flipping, d_is_flipping);
        GL_UPLOAD(team, d_team);
        GL_UPLOAD(delta_touches, d_delta_touches);
        GL_UPLOAD(delta_goals, d_delta_goals);
#undef GL_UPLOAD
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    void clear_step_events() {
        for (auto& v : delta_touches) v = 0;
        for (auto& v : delta_goals) v = 0;
        for (auto& v : is_goal) v = 0;
        for (auto& v : scoring_team) v = 0;
    }

    void step(uint32_t tick_skip, bool pass_events = true) {
        upload_all();
        cudaStream_t s = stream_.get();
        rocketsim_cuda::BallStateSoA ball{};
        ball.pos_x = d_ball_px.data(); ball.pos_y = d_ball_py.data();
        ball.pos_z = d_ball_pz.data();
        ball.vel_x = d_ball_vx.data(); ball.vel_y = d_ball_vy.data();
        ball.vel_z = d_ball_vz.data();

        rocketsim_cuda::CarStateSoA cars{};
        cars.pos_x = d_car_px.data(); cars.pos_y = d_car_py.data();
        cars.pos_z = d_car_pz.data();
        cars.q_w = d_qw.data(); cars.q_x = d_qx.data();
        cars.q_y = d_qy.data(); cars.q_z = d_qz.data();
        cars.ang_vel_x = d_avx.data(); cars.ang_vel_y = d_avy.data();
        cars.ang_vel_z = d_avz.data();
        cars.is_on_ground = d_is_on_ground.data();
        cars.has_flipped = d_has_flipped.data();
        cars.has_double_jumped = d_has_double_jumped.data();
        cars.has_jumped = d_has_jumped.data();
        cars.is_flipping = d_is_flipping.data();
        cars.team = d_team.data();

        rocketsim_cuda::ArenaStateSoA arena{};
        arena.is_goal = d_is_goal.data();
        arena.scoring_team = d_scoring_team.data();

        MechanicDetectorStateView view{d_env_state.data(), d_car_state.data()};
        if (pass_events) {
            launch_update_mechanic_detectors_raw(
                ball, cars, arena,
                d_delta_touches.data(), d_delta_goals.data(),
                d_prev_vx.data(), d_prev_vy.data(), d_prev_vz.data(),
                view, d_counters.data(),
                num_envs, cars_per_env, tick_skip, s,
                d_step_events.data());
        } else {
            // Backwards-compatible call site: trailing optional parameter omitted.
            launch_update_mechanic_detectors_raw(
                ball, cars, arena,
                d_delta_touches.data(), d_delta_goals.data(),
                d_prev_vx.data(), d_prev_vy.data(), d_prev_vz.data(),
                view, d_counters.data(),
                num_envs, cars_per_env, tick_skip, s);
        }
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
        clear_step_events();
    }

    MechanicEventCounters read_counters() const {
        return download_scalar(d_counters.data(), stream_.get());
    }

    std::vector<MechanicStepEvents> read_step_events() const {
        return download_vec(d_step_events.data(), total_cars, stream_.get());
    }

    void prefill_step_events(uint8_t value) {
        cudaStream_t s = stream_.get();
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(
            d_step_events.data(), value, d_step_events.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    std::vector<uint8_t> read_step_event_bytes() const {
        return download_vec(
            reinterpret_cast<const uint8_t*>(d_step_events.data()),
            total_cars * sizeof(MechanicStepEvents),
            stream_.get());
    }

    uint32_t num_envs = 0;
    uint32_t cars_per_env = 0;
    uint32_t total_cars = 0;

    // Host arrays
    std::vector<float> ball_px, ball_py, ball_pz, ball_vx, ball_vy, ball_vz;
    std::vector<float> prev_vx, prev_vy, prev_vz;
    std::vector<float> car_px, car_py, car_pz;
    std::vector<float> qw, qx, qy, qz;
    std::vector<float> avx, avy, avz;
    std::vector<uint8_t> is_on_ground, has_flipped, has_double_jumped,
        has_jumped, is_flipping, team;
    std::vector<uint8_t> is_goal, scoring_team, mask;
    std::vector<uint32_t> delta_touches, delta_goals;

private:
    CudaStream stream_;
    DeviceBuffer<float> d_ball_px, d_ball_py, d_ball_pz;
    DeviceBuffer<float> d_ball_vx, d_ball_vy, d_ball_vz;
    DeviceBuffer<float> d_prev_vx, d_prev_vy, d_prev_vz;
    DeviceBuffer<float> d_car_px, d_car_py, d_car_pz;
    DeviceBuffer<float> d_qw, d_qx, d_qy, d_qz;
    DeviceBuffer<float> d_avx, d_avy, d_avz;
    DeviceBuffer<uint8_t> d_is_on_ground, d_has_flipped, d_has_double_jumped,
        d_has_jumped, d_is_flipping, d_team;
    DeviceBuffer<uint8_t> d_is_goal, d_scoring_team, d_mask;
    DeviceBuffer<uint32_t> d_delta_touches, d_delta_goals;
    DeviceBuffer<MechanicDetectorEnvState> d_env_state;
    DeviceBuffer<MechanicDetectorCarState> d_car_state;
    DeviceBuffer<MechanicEventCounters> d_counters;
    DeviceBuffer<MechanicStepEvents> d_step_events;
};

// ----------------------------------------------------------------------------
// A.1 air_dribble_event: fires exactly on the 3rd qualifying aerial touch.
// ----------------------------------------------------------------------------
void test_step_events_air_dribble() {
    StepEventsRig rig(1, 2);
    rig.set_ball(0, 0.0f, 0.0f, 500.0f);
    rig.set_car_airborne(0, 0, true, 300.0f);
    const std::size_t i = rig.ci(0, 0);

    for (int touch = 1; touch <= 2; ++touch) {
        rig.delta_touches[i] = 1;
        rig.step(8);
        const auto ev = rig.read_step_events();
        T_CHECK(ev[i].air_dribble_event == 0);
        T_CHECK(ev[rig.ci(0, 1)].air_dribble_event == 0);
    }

    rig.delta_touches[i] = 1;
    rig.step(8);
    auto ev = rig.read_step_events();
    T_CHECK(ev[i].air_dribble_event == 1);
    T_CHECK(ev[rig.ci(0, 1)].air_dribble_event == 0);
    T_CHECK(rig.read_counters().air_dribble_events == 1);

    // 4th touch does not re-emit and the previous step's flag is overwritten.
    rig.delta_touches[i] = 1;
    rig.step(8);
    ev = rig.read_step_events();
    T_CHECK(ev[i].air_dribble_event == 0);
    T_CHECK(rig.read_counters().air_dribble_events == 1);
}

// ----------------------------------------------------------------------------
// A.2 flip_reset_event: fires on the scripted flag-transition scenario.
// ----------------------------------------------------------------------------
void test_step_events_flip_reset() {
    StepEventsRig rig(1, 2);
    rig.set_ball(0, 0.0f, 0.0f, 500.0f);
    rig.set_car_airborne(0, 0, true, 300.0f);
    const std::size_t i = rig.ci(0, 0);

    // Register used flip/jump flags while airborne.
    rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
    rig.step(8);
    T_CHECK(rig.read_step_events()[i].flip_reset_event == 0);

    // Flags restored + airborne ball touch -> single event.
    rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
    rig.delta_touches[i] = 1;
    rig.step(8);
    auto ev = rig.read_step_events();
    T_CHECK(ev[i].flip_reset_event == 1);
    T_CHECK(ev[rig.ci(0, 1)].flip_reset_event == 0);
    T_CHECK(rig.read_counters().flip_reset_events == 1);

    // Cooldown blocks an immediate re-trigger; event flags are overwritten to 0.
    rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
    rig.step(8);  // cooldown 60 -> 52, used flags registered
    rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
    rig.delta_touches[i] = 1;
    rig.step(8);  // cooldown 52 -> 44, blocked
    ev = rig.read_step_events();
    T_CHECK(ev[i].flip_reset_event == 0);
    T_CHECK(rig.read_counters().flip_reset_events == 1);

    // After cooldown (60 ticks) expires, the transition can fire again.
    rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
    rig.step(60);  // cooldown 44 -> 0, used flags registered
    rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
    rig.delta_touches[i] = 1;
    rig.step(8);
    ev = rig.read_step_events();
    T_CHECK(ev[i].flip_reset_event == 1);
    T_CHECK(rig.read_counters().flip_reset_events == 2);
}

// ----------------------------------------------------------------------------
// A.3 double_tap_event, double_tap_goal_event, mechanical_goal_event.
// ----------------------------------------------------------------------------
void test_step_events_double_tap_and_goals() {
    // Main scripted double tap -> follow-up goal scenario (1 env x 2 cars).
    {
        StepEventsRig rig(1, 2);
        const std::size_t i0 = rig.ci(0, 0);
        const std::size_t i1 = rig.ci(0, 1);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 1000.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i0] = 1;
        rig.step(40);
        auto ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_event == 0);
        T_CHECK(ev[i0].double_tap_goal_event == 0);

        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 800.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 1000.0f, 0.0f);
        rig.step(40);
        ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_event == 0);
        T_CHECK(rig.read_counters().double_tap_events == 0);

        rig.set_ball(0, 0.0f, 3500.0f, 900.0f, 0.0f, -300.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 800.0f, 0.0f);
        rig.delta_touches[i0] = 1;
        rig.step(40);
        ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_event == 1);
        T_CHECK(ev[i0].double_tap_goal_event == 0);
        T_CHECK(ev[i0].mechanical_goal_event == 0);
        T_CHECK(ev[i1].double_tap_event == 0);
        T_CHECK(rig.read_counters().double_tap_events == 1);
        T_CHECK(rig.read_counters().double_tap_goals == 0);

        // Follow-up goal for the same car/team.
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.set_ball(0, 0.0f, 100.0f, 100.0f, 0.0f, 0.0f, 0.0f);
        rig.step(40);
        ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_event == 0);
        T_CHECK(ev[i0].double_tap_goal_event == 1);
        T_CHECK(ev[i0].mechanical_goal_event == 1);
        T_CHECK(ev[i1].double_tap_goal_event == 0);
        T_CHECK(ev[i1].mechanical_goal_event == 0);
        {
            const auto c = rig.read_counters();
            T_CHECK(c.total_goals == 1);
            T_CHECK(c.double_tap_goals == 1);
            T_CHECK(c.mechanical_goals == 1);
        }

        // Goal flag held high next step: no duplicate goal events, stale flags cleared.
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.step(40);
        ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_goal_event == 0);
        T_CHECK(ev[i0].mechanical_goal_event == 0);
        T_CHECK(ev[i1].double_tap_goal_event == 0);
        T_CHECK(ev[i1].mechanical_goal_event == 0);
        {
            const auto c = rig.read_counters();
            T_CHECK(c.total_goals == 1);
            T_CHECK(c.double_tap_goals == 1);
            T_CHECK(c.mechanical_goals == 1);
        }
    }

    // Negative: two aerial touches without backboard contact never emit double_tap.
    {
        StepEventsRig rig(1, 2);
        const std::size_t i0 = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i0] = 1;
        rig.step(40);
        rig.set_ball(0, 0.0f, 1000.0f, 900.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i0] = 1;
        rig.step(40);
        const auto ev = rig.read_step_events();
        T_CHECK(ev[i0].double_tap_event == 0);
        T_CHECK(rig.read_counters().double_tap_events == 0);
    }

    // mechanical_goal_event: fires for every scoring-team car (2v2 layout:
    // cars 0,2 are team 0; cars 1,3 are team 1) only while that team's window is active.
    {
        StepEventsRig rig(1, 4);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(8);
        }
        T_CHECK(rig.read_counters().air_dribble_events == 1);

        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.step(8);
        auto ev = rig.read_step_events();
        T_CHECK(ev[rig.ci(0, 0)].mechanical_goal_event == 1);
        T_CHECK(ev[rig.ci(0, 2)].mechanical_goal_event == 1);
        T_CHECK(ev[rig.ci(0, 1)].mechanical_goal_event == 0);
        T_CHECK(ev[rig.ci(0, 3)].mechanical_goal_event == 0);
        T_CHECK(rig.read_counters().mechanical_goals == 1);
        T_CHECK(rig.read_counters().total_goals == 1);
    }
    // Negative: plain goal with no mechanical event window -> no mechanical_goal_event.
    {
        StepEventsRig rig(1, 4);
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 1;
        rig.step(8);
        const auto ev = rig.read_step_events();
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(ev[k].mechanical_goal_event == 0);
        }
        T_CHECK(rig.read_counters().total_goals == 1);
        T_CHECK(rig.read_counters().mechanical_goals == 0);
    }
    // Negative: mechanical window belongs to team 0, goal scored by team 1.
    {
        StepEventsRig rig(1, 4);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(8);
        }
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 1;
        rig.step(8);
        const auto ev = rig.read_step_events();
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(ev[k].mechanical_goal_event == 0);
        }
        T_CHECK(rig.read_counters().total_goals == 1);
        T_CHECK(rig.read_counters().mechanical_goals == 0);
    }
    // Same-step mechanical event + goal counts (team window refreshed before goal accounting).
    {
        StepEventsRig rig(1, 4);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 2; ++s) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(8);
        }
        rig.delta_touches[rig.ci(0, 0)] = 1;
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.step(8);
        const auto ev = rig.read_step_events();
        T_CHECK(ev[rig.ci(0, 0)].air_dribble_event == 1);
        T_CHECK(ev[rig.ci(0, 0)].mechanical_goal_event == 1);
        T_CHECK(ev[rig.ci(0, 2)].mechanical_goal_event == 1);
        T_CHECK(ev[rig.ci(0, 1)].mechanical_goal_event == 0);
        T_CHECK(ev[rig.ci(0, 3)].mechanical_goal_event == 0);
        T_CHECK(rig.read_counters().mechanical_goals == 1);
    }
}

// ----------------------------------------------------------------------------
// A.4 musty_event: fires on the scripted musty scenario (+ cooldown).
// ----------------------------------------------------------------------------
void test_step_events_musty() {
    float qw_t = 0.0f, qx_t = 0.0f, qy_t = 0.0f, qz_t = 0.0f;
    StepEventsRig::quat_tilt_x(110.0f, qw_t, qx_t, qy_t, qz_t);

    StepEventsRig rig(1, 2);
    const std::size_t i = rig.ci(0, 0);
    rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f);
    rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
    rig.set_car_airborne(0, 0, true, 300.0f);
    rig.car_px[i] = 0.0f;
    rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
    rig.has_flipped[i] = 1;
    rig.delta_touches[i] = 1;
    rig.step(8);
    auto ev = rig.read_step_events();
    T_CHECK(ev[i].musty_event == 1);
    T_CHECK(ev[rig.ci(0, 1)].musty_event == 0);
    T_CHECK(rig.read_counters().musty_flick_events == 1);

    // Cooldown blocks immediate repeat; flags are overwritten to 0.
    rig.delta_touches[i] = 1;
    rig.step(8);
    ev = rig.read_step_events();
    T_CHECK(ev[i].musty_event == 0);
    T_CHECK(rig.read_counters().musty_flick_events == 1);

    // After cooldown expires (dt=120 > 82 remaining) the musty can fire again.
    rig.delta_touches[i] = 1;
    rig.step(120);
    ev = rig.read_step_events();
    T_CHECK(ev[i].musty_event == 1);
    T_CHECK(rig.read_counters().musty_flick_events == 2);
}

// ----------------------------------------------------------------------------
// A.5 air_time_step gate: airborne && ball_z >= 250 && dist(car, ball) <= 450.
// ----------------------------------------------------------------------------
void test_step_events_air_time_gate() {
    StepEventsRig rig(4, 2);

    // env0: positive (airborne, ball z=400, dist=100) vs grounded near ball (dist=383).
    rig.set_ball(0, 0.0f, 0.0f, 400.0f);
    rig.set_car_airborne(0, 0, true, 300.0f);
    rig.set_car_airborne(0, 1, false);

    // env1: negative low ball (z=249 < 250), both cars airborne nearby.
    rig.set_ball(1, 0.0f, 0.0f, 249.0f);
    rig.set_car_airborne(1, 0, true, 300.0f);
    rig.set_car_airborne(1, 1, true, 300.0f);

    // env2: negative far ball (dist=632 > 450) vs boundary dist == 450 (inclusive).
    rig.set_ball(2, 0.0f, 0.0f, 500.0f);
    rig.set_car_airborne(2, 0, true, 300.0f);
    rig.car_px[rig.ci(2, 0)] = 600.0f;
    rig.set_car_airborne(2, 1, true, 500.0f);
    rig.car_px[rig.ci(2, 1)] = 450.0f;

    // env3: ball z == 250 boundary (inclusive). Grounded car vs airborne low car.
    rig.set_ball(3, 0.0f, 0.0f, 250.0f);
    rig.set_car_airborne(3, 0, false);            // grounded at z=17, dist=233
    rig.set_car_airborne(3, 1, true, 17.0f);      // airborne at z=17, dist=233

    rig.step(8);
    auto ev = rig.read_step_events();
    T_CHECK(ev[rig.ci(0, 0)].air_time_step == 1);
    T_CHECK(ev[rig.ci(0, 1)].air_time_step == 0);
    T_CHECK(ev[rig.ci(1, 0)].air_time_step == 0);
    T_CHECK(ev[rig.ci(1, 1)].air_time_step == 0);
    T_CHECK(ev[rig.ci(2, 0)].air_time_step == 0);
    T_CHECK(ev[rig.ci(2, 1)].air_time_step == 1);
    T_CHECK(ev[rig.ci(3, 0)].air_time_step == 0);
    T_CHECK(ev[rig.ci(3, 1)].air_time_step == 1);

    // Per-step event: overwritten to 0 on the next step when the gate fails.
    rig.set_ball(0, 0.0f, 0.0f, 249.0f);
    rig.step(8);
    ev = rig.read_step_events();
    T_CHECK(ev[rig.ci(0, 0)].air_time_step == 0);
    T_CHECK(ev[rig.ci(2, 1)].air_time_step == 1);
    T_CHECK(ev[rig.ci(3, 1)].air_time_step == 1);
}

// ----------------------------------------------------------------------------
// A.6 spin_without_touch_step + stale overwrite + null d_step_events.
// ----------------------------------------------------------------------------
void test_step_events_spin_and_null_events() {
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 1000.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.avx[i] = 4.0f;  // |ang_vel| = 4.0 >= 2.5, never touched -> counts

        rig.step(8);
        auto ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 1);
        T_CHECK(ev[rig.ci(0, 1)].spin_without_touch_step == 0);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // Touch resets 1.0 s grace: not counted; stale flag overwritten to 0.
        rig.delta_touches[i] = 1;
        rig.step(8);
        ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 0);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // 8 ticks since touch <= 120 => still grace.
        rig.step(8);
        ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 0);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // Additional 120 ticks => 128 > 120 => counted again.
        rig.step(120);
        ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 1);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 2);

        // Below angular velocity threshold -> flag 0 (stale cleared).
        rig.avx[i] = 2.0f;
        rig.step(120);
        ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 0);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 2);

        // Grounded fast spinner not counted.
        rig.avx[i] = 4.0f;
        rig.set_car_airborne(0, 0, false);
        rig.step(120);
        ev = rig.read_step_events();
        T_CHECK(ev[i].spin_without_touch_step == 0);
        {
            const auto c = rig.read_counters();
            T_CHECK(c.spin_without_touch_steps == 2);
            T_CHECK(c.air_steps == 5);
            T_CHECK(c.total_agent_steps == 12);
        }
    }
    // Null d_step_events: legacy call site compiles/works and leaves buffer untouched.
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.prefill_step_events(0x5A);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[i] = 1;
            rig.step(8, /*pass_events=*/false);
        }
        const auto c = rig.read_counters();
        T_CHECK(c.air_dribble_events == 1);
        T_CHECK(c.total_agent_steps == 6);
        const auto bytes = rig.read_step_event_bytes();
        T_CHECK(bytes.size() == rig.total_cars * sizeof(MechanicStepEvents));
        for (uint8_t b : bytes) {
            T_CHECK(b == 0x5A);
        }
    }
}

// ----------------------------------------------------------------------------
// A.7 Detector threshold calibration scenarios (flip_reset + musty_flick).
// No threshold changes: pin existing constants with positives/negatives.
// ----------------------------------------------------------------------------
void test_detector_calibration_thresholds() {
    // flip_reset positive at ball z == 250 (kFlipResetMinBallHeight, inclusive).
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 250.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_step_events()[i].flip_reset_event == 1);
        T_CHECK(rig.read_counters().flip_reset_events == 1);
    }
    // flip_reset negative at ball z == 249 (< kFlipResetMinBallHeight).
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 249.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_step_events()[i].flip_reset_event == 0);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
    // flip_reset grounded altitude threshold: requires car_z > 120.
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, false);  // grounded (is_on_ground = 1)
        rig.car_pz[i] = 120.0f;             // exactly 120 => must NOT qualify

        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_step_events()[i].flip_reset_event == 0);
        T_CHECK(rig.read_counters().flip_reset_events == 0);

        // z = 120.5 > 120 => qualifies (grounded restoration counts).
        rig.car_pz[i] = 120.5f;
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_step_events()[i].flip_reset_event == 1);
        T_CHECK(rig.read_counters().flip_reset_events == 1);
    }
    // flip_reset negative: flags stay used (not restored by contact).
    {
        StepEventsRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.delta_touches[i] = 1;  // has_flipped/has_jumped remain 1
        rig.step(8);
        T_CHECK(rig.read_step_events()[i].flip_reset_event == 0);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }

    // musty_flick calibration helper.
    auto run_musty = [](float bx, float by, float bz,
                        float vx, float vy, float vz,
                        float pvx, float pvy, float pvz,
                        bool inverted, bool flipped, bool touch) -> uint8_t {
        StepEventsRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, bx, by, bz, vx, vy, vz);
        rig.set_prev_ball_vel(0, pvx, pvy, pvz);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.car_py[i] = 0.0f;
        if (inverted) {
            float qw_t = 0.0f, qx_t = 0.0f, qy_t = 0.0f, qz_t = 0.0f;
            StepEventsRig::quat_tilt_x(110.0f, qw_t, qx_t, qy_t, qz_t);
            rig.qw[i] = qw_t; rig.qx[i] = qx_t;
            rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        }
        rig.has_flipped[i] = flipped ? 1u : 0u;
        rig.delta_touches[i] = touch ? 1u : 0u;
        rig.step(8);
        return rig.read_step_events()[i].musty_event;
    };

    // Positive baseline: inverted, hood-distance touch, upward ball delta 900.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 1);
    // Speed-delta boundary: >= 550 inclusive.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 550.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 1);
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 549.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 0);
    // Distance boundary: <= 220 inclusive (car at z=300, ball at z=520 => dz=220).
    T_CHECK(run_musty(0.0f, 0.0f, 520.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 1);
    T_CHECK(run_musty(0.0f, 0.0f, 521.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 0);
    // Direction negative: downward delta does not qualify.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, -900.0f,
                      0.0f, 0.0f, 0.0f, true, true, true) == 0);
    // Upright orientation fails tilted/inverted geometry threshold.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, false, true, true) == 0);
    // Not flipping/has_flipped -> no flick.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, true, false, true) == 0);
    // No touch -> no flick.
    T_CHECK(run_musty(100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f,
                      0.0f, 0.0f, 0.0f, true, true, false) == 0);
}

// ----------------------------------------------------------------------------
// B. Fabricated reward rig (BallStateSoA/CarStateSoA/ArenaStateSoA/EventCountersSoA).
// ----------------------------------------------------------------------------
struct RewardRun {
    std::vector<float> rewards;
    RewardTermTelemetry telemetry{};
};

bool telemetry_finite(const RewardTermTelemetry& t) {
    return std::isfinite(t.sum_reward_flip_reset) &&
           std::isfinite(t.sum_reward_double_tap) &&
           std::isfinite(t.sum_reward_double_tap_goal) &&
           std::isfinite(t.sum_reward_musty_flick) &&
           std::isfinite(t.sum_reward_mechanical_goal) &&
           std::isfinite(t.sum_reward_air_time) &&
           std::isfinite(t.sum_penalty_spin_without_touch);
}

bool telemetry_all_zero(const RewardTermTelemetry& t) {
    return t.sum_reward_flip_reset == 0.0f &&
           t.sum_reward_double_tap == 0.0f &&
           t.sum_reward_double_tap_goal == 0.0f &&
           t.sum_reward_musty_flick == 0.0f &&
           t.sum_reward_mechanical_goal == 0.0f &&
           t.sum_reward_air_time == 0.0f &&
           t.sum_penalty_spin_without_touch == 0.0f;
}

struct RewardRig {
    RewardRig(uint32_t num_envs_, uint32_t cars_per_env_)
        : num_envs(num_envs_)
        , cars_per_env(cars_per_env_)
        , total_cars(num_envs_ * cars_per_env_)
    {
        const std::size_t E = num_envs;
        const std::size_t C = total_cars;

        ball_px.assign(E, 0.0f); ball_py.assign(E, 0.0f); ball_pz.assign(E, 1000.0f);
        ball_vx.assign(E, 0.0f); ball_vy.assign(E, 0.0f); ball_vz.assign(E, 0.0f);

        car_px.assign(C, 0.0f); car_py.assign(C, 0.0f); car_pz.assign(C, 17.0f);
        car_vx.assign(C, 0.0f); car_vy.assign(C, 0.0f); car_vz.assign(C, 0.0f);
        car_boost.assign(C, 33.0f);
        car_on_ground.assign(C, 1);
        car_demoed.assign(C, 0);
        car_team.resize(C);
        for (uint32_t e = 0; e < num_envs; ++e) {
            for (uint32_t c = 0; c < cars_per_env; ++c) {
                car_team[ci(e, c)] = static_cast<uint8_t>(c & 1u);
            }
        }
        arena_is_goal.assign(E, 0);
        arena_scoring_team.assign(E, 0);
        delta_touches.assign(C, 0);
        events.assign(C, MechanicStepEvents{});

        d_ball_px.allocate(E); d_ball_py.allocate(E); d_ball_pz.allocate(E);
        d_ball_vx.allocate(E); d_ball_vy.allocate(E); d_ball_vz.allocate(E);
        d_car_px.allocate(C); d_car_py.allocate(C); d_car_pz.allocate(C);
        d_car_vx.allocate(C); d_car_vy.allocate(C); d_car_vz.allocate(C);
        d_car_boost.allocate(C);
        d_car_on_ground.allocate(C); d_car_demoed.allocate(C); d_car_team.allocate(C);
        d_arena_is_goal.allocate(E); d_arena_scoring_team.allocate(E);
        counters.allocate(num_envs, cars_per_env);
        d_events.allocate(C);
        d_telemetry.allocate(1);
        d_rewards.allocate(C);
        d_reward_cfg.allocate(1);

        cudaStream_t s = stream.get();
        counters.zero_async(s);
        d_telemetry.zero_async(s);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    std::size_t ci(uint32_t e, uint32_t c) const {
        return static_cast<std::size_t>(e) * cars_per_env + c;
    }

    rocketsim_cuda::BallStateSoA ball_soa() {
        rocketsim_cuda::BallStateSoA b{};
        b.pos_x = d_ball_px.data(); b.pos_y = d_ball_py.data(); b.pos_z = d_ball_pz.data();
        b.vel_x = d_ball_vx.data(); b.vel_y = d_ball_vy.data(); b.vel_z = d_ball_vz.data();
        return b;
    }

    rocketsim_cuda::CarStateSoA cars_soa() {
        rocketsim_cuda::CarStateSoA c{};
        c.pos_x = d_car_px.data(); c.pos_y = d_car_py.data(); c.pos_z = d_car_pz.data();
        c.vel_x = d_car_vx.data(); c.vel_y = d_car_vy.data(); c.vel_z = d_car_vz.data();
        c.boost = d_car_boost.data();
        c.is_on_ground = d_car_on_ground.data();
        c.is_demoed = d_car_demoed.data();
        c.team = d_car_team.data();
        return c;
    }

    rocketsim_cuda::ArenaStateSoA arena_soa() {
        rocketsim_cuda::ArenaStateSoA a{};
        a.is_goal = d_arena_is_goal.data();
        a.scoring_team = d_arena_scoring_team.data();
        return a;
    }

    void prepare() {
        cudaStream_t s = stream.get();
        counters.zero_async(s);
        upload_vec(d_ball_px, ball_px, s);
        upload_vec(d_ball_py, ball_py, s);
        upload_vec(d_ball_pz, ball_pz, s);
        upload_vec(d_ball_vx, ball_vx, s);
        upload_vec(d_ball_vy, ball_vy, s);
        upload_vec(d_ball_vz, ball_vz, s);
        upload_vec(d_car_px, car_px, s);
        upload_vec(d_car_py, car_py, s);
        upload_vec(d_car_pz, car_pz, s);
        upload_vec(d_car_vx, car_vx, s);
        upload_vec(d_car_vy, car_vy, s);
        upload_vec(d_car_vz, car_vz, s);
        upload_vec(d_car_boost, car_boost, s);
        upload_vec(d_car_on_ground, car_on_ground, s);
        upload_vec(d_car_demoed, car_demoed, s);
        upload_vec(d_car_team, car_team, s);
        upload_vec(d_arena_is_goal, arena_is_goal, s);
        upload_vec(d_arena_scoring_team, arena_scoring_team, s);
        upload_vec(counters.delta_touches, delta_touches, s);
        upload_vec(d_events, events, s);
        d_telemetry.zero_async(s);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    RewardRun run_host(const RewardConfig& cfg, bool with_events, bool with_telemetry) {
        prepare();
        launch_compute_rewards_fused(
            arena_soa(), ball_soa(), cars_soa(), counters.view(), cfg,
            num_envs, cars_per_env, d_rewards.data(), stream.get(),
            with_events ? d_events.data() : nullptr,
            with_telemetry ? d_telemetry.data() : nullptr);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        RewardRun out;
        out.rewards = download_vec(d_rewards.data(), total_cars, stream.get());
        out.telemetry = download_scalar(d_telemetry.data(), stream.get());
        return out;
    }

    RewardRun run_device(const RewardConfig& cfg, bool with_events, bool with_telemetry) {
        prepare();
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_reward_cfg.data(), &cfg, sizeof(RewardConfig),
            cudaMemcpyHostToDevice, stream.get()));
        launch_compute_rewards_fused_device(
            arena_soa(), ball_soa(), cars_soa(), counters.view(),
            d_reward_cfg.data(), num_envs, cars_per_env, d_rewards.data(), stream.get(),
            with_events ? d_events.data() : nullptr,
            with_telemetry ? d_telemetry.data() : nullptr);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        RewardRun out;
        out.rewards = download_vec(d_rewards.data(), total_cars, stream.get());
        out.telemetry = download_scalar(d_telemetry.data(), stream.get());
        return out;
    }

    uint32_t num_envs = 0;
    uint32_t cars_per_env = 0;
    uint32_t total_cars = 0;

    CudaStream stream;
    std::vector<float> ball_px, ball_py, ball_pz;
    std::vector<float> ball_vx, ball_vy, ball_vz;
    std::vector<float> car_px, car_py, car_pz;
    std::vector<float> car_vx, car_vy, car_vz, car_boost;
    std::vector<uint8_t> car_on_ground, car_demoed, car_team;
    std::vector<uint8_t> arena_is_goal, arena_scoring_team;
    std::vector<uint32_t> delta_touches;
    std::vector<MechanicStepEvents> events;

    DeviceBuffer<float> d_ball_px, d_ball_py, d_ball_pz;
    DeviceBuffer<float> d_ball_vx, d_ball_vy, d_ball_vz;
    DeviceBuffer<float> d_car_px, d_car_py, d_car_pz;
    DeviceBuffer<float> d_car_vx, d_car_vy, d_car_vz, d_car_boost;
    DeviceBuffer<uint8_t> d_car_on_ground, d_car_demoed, d_car_team;
    DeviceBuffer<uint8_t> d_arena_is_goal, d_arena_scoring_team;
    DeviceEventBuffers counters;
    DeviceBuffer<MechanicStepEvents> d_events;
    DeviceBuffer<RewardTermTelemetry> d_telemetry;
    DeviceBuffer<float> d_rewards;
    DeviceBuffer<RewardConfig> d_reward_cfg;
};

// ----------------------------------------------------------------------------
// B.1 New positive terms each flip reward by exact weight + penalty subtraction.
// ----------------------------------------------------------------------------
void test_reward_terms_and_penalty() {
    RewardRig rig(2, 4);
    const float W = 2.5f;

    auto check_positive = [&](auto set_flag, auto set_cfg) {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        RewardConfig cfg{};
        set_cfg(cfg);
        set_flag(rig.events[rig.ci(0, 0)]);
        const RewardRun run = rig.run_host(cfg, true, true);
        const std::size_t target = rig.ci(0, 0);
        T_CHECK(near_f(run.rewards[target], W));
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            if (k != target) T_CHECK(run.rewards[k] == 0.0f);
        }
        T_CHECK(all_finite(run.rewards));
        T_CHECK(telemetry_finite(run.telemetry));
    };

    check_positive([](MechanicStepEvents& e) { e.flip_reset_event = 1; },
                   [&](RewardConfig& c) { c.flip_reset.weight = W; });
    check_positive([](MechanicStepEvents& e) { e.double_tap_event = 1; },
                   [&](RewardConfig& c) { c.double_tap.weight = W; });
    check_positive([](MechanicStepEvents& e) { e.double_tap_goal_event = 1; },
                   [&](RewardConfig& c) { c.double_tap_goal.weight = W; });
    check_positive([](MechanicStepEvents& e) { e.musty_event = 1; },
                   [&](RewardConfig& c) { c.musty_flick.weight = W; });
    check_positive([](MechanicStepEvents& e) { e.mechanical_goal_event = 1; },
                   [&](RewardConfig& c) { c.mechanical_goal.weight = W; });
    check_positive([](MechanicStepEvents& e) { e.air_time_step = 1; },
                   [&](RewardConfig& c) { c.air_time.weight = W; });

    // Penalty subtracts weight * spin_without_touch_step.
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        rig.events[rig.ci(0, 0)].spin_without_touch_step = 1;
        RewardConfig cfg{};
        cfg.penalty_spin_without_touch.weight = 3.0f;
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(run.rewards[rig.ci(0, 0)] == -3.0f);
        for (std::size_t k = 1; k < rig.total_cars; ++k) {
            T_CHECK(run.rewards[k] == 0.0f);
        }
        T_CHECK(near_f(run.telemetry.sum_penalty_spin_without_touch, 3.0f));
        T_CHECK(all_finite(run.rewards));
        T_CHECK(telemetry_finite(run.telemetry));
    }

    // Telemetry: 2 flagged cars => 2 * weight for flip_reset.
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        rig.events[rig.ci(0, 0)].flip_reset_event = 1;
        rig.events[rig.ci(1, 2)].flip_reset_event = 1;
        RewardConfig cfg{};
        cfg.flip_reset.weight = 2.0f;
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[rig.ci(0, 0)], 2.0f));
        T_CHECK(near_f(run.rewards[rig.ci(1, 2)], 2.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_flip_reset, 4.0f));
    }

    // Full telemetry totals + reward sum check (zero-sum disabled).
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        rig.events[rig.ci(0, 0)].flip_reset_event = 1;
        rig.events[rig.ci(0, 2)].flip_reset_event = 1;
        rig.events[rig.ci(1, 1)].double_tap_event = 1;
        rig.events[rig.ci(1, 3)].double_tap_goal_event = 1;
        rig.events[rig.ci(0, 1)].musty_event = 1;
        rig.events[rig.ci(1, 0)].musty_event = 1;
        rig.events[rig.ci(0, 0)].mechanical_goal_event = 1;
        rig.events[rig.ci(0, 2)].mechanical_goal_event = 1;
        rig.events[rig.ci(1, 2)].mechanical_goal_event = 1;
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            rig.events[k].air_time_step = 1;
        }
        rig.events[rig.ci(0, 1)].spin_without_touch_step = 1;
        rig.events[rig.ci(0, 3)].spin_without_touch_step = 1;

        RewardConfig cfg{};
        cfg.flip_reset.weight = 2.0f;
        cfg.double_tap.weight = 3.0f;
        cfg.double_tap_goal.weight = 4.0f;
        cfg.musty_flick.weight = 5.0f;
        cfg.mechanical_goal.weight = 6.0f;
        cfg.air_time.weight = 7.0f;
        cfg.penalty_spin_without_touch.weight = 1.5f;

        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(all_finite(run.rewards));
        T_CHECK(telemetry_finite(run.telemetry));
        T_CHECK(near_f(run.telemetry.sum_reward_flip_reset, 4.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_double_tap, 3.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_double_tap_goal, 4.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_musty_flick, 10.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_mechanical_goal, 18.0f));
        T_CHECK(near_f(run.telemetry.sum_reward_air_time, 56.0f));
        T_CHECK(near_f(run.telemetry.sum_penalty_spin_without_touch, 3.0f));

        const float expected[8] = {
            15.0f, 10.5f, 15.0f, 5.5f,   // env 0: cars 0..3
            12.0f, 10.0f, 13.0f, 11.0f   // env 1: cars 0..3
        };
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(near_f(run.rewards[k], expected[k]));
        }

        // Device path matches host path exactly for the same fabricated state.
        const RewardRun dev = rig.run_device(cfg, true, true);
        T_CHECK(all_finite(dev.rewards));
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(near_f(dev.rewards[k], run.rewards[k]));
        }
        T_CHECK(near_f(dev.telemetry.sum_reward_flip_reset, 4.0f));
        T_CHECK(near_f(dev.telemetry.sum_reward_air_time, 56.0f));
        T_CHECK(near_f(dev.telemetry.sum_penalty_spin_without_touch, 3.0f));

        // Null telemetry pointer with active terms still computes rewards.
        const RewardRun no_tel = rig.run_host(cfg, true, false);
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(near_f(no_tel.rewards[k], expected[k]));
        }
        T_CHECK(telemetry_all_zero(no_tel.telemetry));
    }

    // All weights zero with events set -> zero rewards and zero telemetry.
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        for (auto& e : rig.events) {
            e.flip_reset_event = 1;
            e.double_tap_event = 1;
            e.double_tap_goal_event = 1;
            e.musty_event = 1;
            e.mechanical_goal_event = 1;
            e.air_time_step = 1;
            e.spin_without_touch_step = 1;
        }
        RewardConfig cfg{};
        const RewardRun run = rig.run_host(cfg, true, true);
        for (float r : run.rewards) T_CHECK(r == 0.0f);
        T_CHECK(telemetry_all_zero(run.telemetry));
    }
}

// ----------------------------------------------------------------------------
// B.2 zero_sum / team_spirit / opponent_scale on 2v2 team layout.
// ----------------------------------------------------------------------------
void test_reward_zero_sum_2v2() {
    RewardRig rig(1, 4);  // teams: [0, 1, 0, 1]
    const float W = 2.0f;

    // Event on team 0 car 0.
    rig.events.assign(rig.total_cars, MechanicStepEvents{});
    rig.events[rig.ci(0, 0)].flip_reset_event = 1;

    // zero_sum disabled: raw weight goes to the flagged car only.
    {
        RewardConfig cfg{};
        cfg.flip_reset.weight = W;
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], 2.0f));
        T_CHECK(run.rewards[1] == 0.0f && run.rewards[2] == 0.0f && run.rewards[3] == 0.0f);
        T_CHECK(near_f(run.telemetry.sum_reward_flip_reset, 2.0f));
    }
    // zero_sum on, team_spirit=0.5, opponent_scale=1.0:
    // car0: 2*(1 - 0.5*0.5)=1.5; car2: 2*(0.5*0.5)=0.5;
    // car1,3: -2*(0.5*1.0)=-1.0. Total per-env == 0.
    {
        RewardConfig cfg{};
        cfg.flip_reset.weight = W;
        cfg.apply_global_zero_sum(true, 0.5f, 1.0f);
        T_CHECK(cfg.flip_reset.zero_sum.enabled);
        T_CHECK(near_f(cfg.flip_reset.zero_sum.team_spirit, 0.5f));
        T_CHECK(near_f(cfg.flip_reset.zero_sum.opponent_scale, 1.0f));
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], 1.5f));
        T_CHECK(near_f(run.rewards[1], -1.0f));
        T_CHECK(near_f(run.rewards[2], 0.5f));
        T_CHECK(near_f(run.rewards[3], -1.0f));
        T_CHECK(near_f(run.rewards[0] + run.rewards[1] + run.rewards[2] + run.rewards[3], 0.0f));
        // Telemetry is raw weighted magnitude, independent of redistribution.
        T_CHECK(near_f(run.telemetry.sum_reward_flip_reset, 2.0f));
    }
    // zero_sum on, ts=0, os=1: teammates do not share, opponents are -0.5W each.
    {
        RewardConfig cfg{};
        cfg.flip_reset.weight = W;
        cfg.flip_reset.zero_sum = ZeroSumTermConfig{true, 0.0f, 1.0f};
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], 2.0f));
        T_CHECK(near_f(run.rewards[1], -1.0f));
        T_CHECK(near_f(run.rewards[2], 0.0f));
        T_CHECK(near_f(run.rewards[3], -1.0f));
    }
    // team_spirit=1, opponent_scale=0: both teammates receive average, opponents 0.
    {
        RewardConfig cfg{};
        cfg.flip_reset.weight = W;
        cfg.flip_reset.zero_sum = ZeroSumTermConfig{true, 1.0f, 0.0f};
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], 1.0f));
        T_CHECK(near_f(run.rewards[1], 0.0f));
        T_CHECK(near_f(run.rewards[2], 1.0f));
        T_CHECK(near_f(run.rewards[3], 0.0f));
    }
    // Same formula tested with the event on team 1 car 1 (zero-sum ts=0 os=1).
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        rig.events[rig.ci(0, 1)].flip_reset_event = 1;
        RewardConfig cfg{};
        cfg.flip_reset.weight = W;
        cfg.flip_reset.zero_sum = ZeroSumTermConfig{true, 0.0f, 1.0f};
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], -1.0f));
        T_CHECK(near_f(run.rewards[1], 2.0f));
        T_CHECK(near_f(run.rewards[2], -1.0f));
        T_CHECK(near_f(run.rewards[3], 0.0f));
    }
    // Penalty with zero_sum also uses accumulate_reward_term (subtracted);
    // telemetry reports positive raw magnitude.
    {
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        rig.events[rig.ci(0, 0)].spin_without_touch_step = 1;
        RewardConfig cfg{};
        cfg.penalty_spin_without_touch.weight = 1.0f;
        cfg.penalty_spin_without_touch.zero_sum = ZeroSumTermConfig{true, 0.5f, 1.0f};
        const RewardRun run = rig.run_host(cfg, true, true);
        T_CHECK(near_f(run.rewards[0], -0.75f));
        T_CHECK(near_f(run.rewards[1], 0.5f));
        T_CHECK(near_f(run.rewards[2], -0.25f));
        T_CHECK(near_f(run.rewards[3], 0.5f));
        T_CHECK(near_f(run.telemetry.sum_penalty_spin_without_touch, 1.0f));
    }
}

// ----------------------------------------------------------------------------
// B.3 Host validation, device null-events path, legacy equivalence.
// ----------------------------------------------------------------------------
void test_reward_validation_and_legacy() {
    RewardRig rig(1, 4);
    rig.events.assign(rig.total_cars, MechanicStepEvents{});

    auto expect_host_throw = [&](auto set_weight) {
        RewardConfig cfg{};
        set_weight(cfg, 1.0f);
        rig.prepare();
        bool threw = false;
        try {
            launch_compute_rewards_fused(
                rig.arena_soa(), rig.ball_soa(), rig.cars_soa(), rig.counters.view(),
                cfg, rig.num_envs, rig.cars_per_env, rig.d_rewards.data(),
                rig.stream.get(), nullptr, nullptr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK(threw);
    };

    expect_host_throw([](RewardConfig& c, float w) { c.flip_reset.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) { c.double_tap.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) { c.double_tap_goal.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) { c.musty_flick.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) { c.mechanical_goal.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) { c.air_time.weight = w; });
    expect_host_throw([](RewardConfig& c, float w) {
        c.penalty_spin_without_touch.weight = w;
    });
    // Also throws when telemetry is supplied but events are null.
    {
        RewardConfig cfg{};
        cfg.double_tap.weight = 1.0f;
        rig.prepare();
        bool threw = false;
        try {
            launch_compute_rewards_fused(
                rig.arena_soa(), rig.ball_soa(), rig.cars_soa(), rig.counters.view(),
                cfg, rig.num_envs, rig.cars_per_env, rig.d_rewards.data(),
                rig.stream.get(), nullptr, rig.d_telemetry.data());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        T_CHECK(threw);
    }

    // Device path with null events and nonzero new weights: base terms only, no crash.
    {
        rig.delta_touches.assign(rig.total_cars, 0);
        rig.delta_touches[rig.ci(0, 0)] = 1;
        rig.arena_is_goal.assign(rig.num_envs, 0);
        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        for (auto& e : rig.events) {
            e.flip_reset_event = 1;
            e.double_tap_event = 1;
            e.double_tap_goal_event = 1;
            e.musty_event = 1;
            e.mechanical_goal_event = 1;
            e.air_time_step = 1;
            e.spin_without_touch_step = 1;
        }
        RewardConfig cfg{};
        cfg.touch.weight = 1.0f;
        cfg.flip_reset.weight = 5.0f;
        cfg.double_tap.weight = 2.0f;
        cfg.double_tap_goal.weight = 3.0f;
        cfg.musty_flick.weight = 4.0f;
        cfg.mechanical_goal.weight = 6.0f;
        cfg.air_time.weight = 7.0f;
        cfg.penalty_spin_without_touch.weight = 8.0f;

        const RewardRun run = rig.run_device(
            cfg, /*with_events=*/false, /*with_telemetry=*/true);
        T_CHECK(all_finite(run.rewards));
        T_CHECK(near_f(run.rewards[rig.ci(0, 0)], 1.0f));  // touch weight * 1
        for (std::size_t k = 1; k < rig.total_cars; ++k) {
            T_CHECK(run.rewards[k] == 0.0f);
        }
        T_CHECK(telemetry_all_zero(run.telemetry));
    }

    // Legacy behavior: new weights 0 + events non-null == legacy call (events null).
    {
        rig.delta_touches.assign(rig.total_cars, 0);
        rig.delta_touches[rig.ci(0, 0)] = 1;
        rig.delta_touches[rig.ci(0, 2)] = 2;
        rig.arena_is_goal.assign(rig.num_envs, 0);
        rig.arena_is_goal[0] = 1;
        rig.arena_scoring_team.assign(rig.num_envs, 0);
        rig.arena_scoring_team[0] = 0;
        rig.ball_px[0] = 0.0f; rig.ball_py[0] = 0.0f; rig.ball_pz[0] = 1000.0f;
        rig.ball_vx[0] = 0.0f; rig.ball_vy[0] = 1000.0f; rig.ball_vz[0] = 0.0f;

        RewardConfig cfg{};
        cfg.goal.weight = 10.0f;
        cfg.touch.weight = 1.0f;
        cfg.velocity_ball_to_goal.weight = 0.5f;
        // New weights remain default 0.0f.

        rig.events.assign(rig.total_cars, MechanicStepEvents{});
        for (auto& e : rig.events) {
            e.flip_reset_event = 1;
            e.double_tap_event = 1;
            e.double_tap_goal_event = 1;
            e.musty_event = 1;
            e.mechanical_goal_event = 1;
            e.air_time_step = 1;
            e.spin_without_touch_step = 1;
        }

        const RewardRun with_events = rig.run_host(cfg, true, true);
        const RewardRun without_events = rig.run_host(cfg, false, false);
        T_CHECK(all_finite(with_events.rewards));
        T_CHECK(all_finite(without_events.rewards));
        T_CHECK(with_events.rewards[rig.ci(0, 0)] != 0.0f);
        for (std::size_t k = 0; k < rig.total_cars; ++k) {
            T_CHECK(near_f(with_events.rewards[k], without_events.rewards[k]));
        }
        T_CHECK(telemetry_all_zero(with_events.telemetry));
        T_CHECK(telemetry_all_zero(without_events.telemetry));
    }
}

// ----------------------------------------------------------------------------
// C. Config helpers.
// ----------------------------------------------------------------------------
bool fapprox(float a, float b) {
    const float scale = std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= 1e-6f * scale;
}

bool dapprox(double a, double b) {
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= 1e-12 * scale;
}

bool reward_weights_equal(const DynamicRewardWeightsConfig& a,
                          const DynamicRewardWeightsConfig& b) {
    return fapprox(a.goal, b.goal) &&
           fapprox(a.concede_scale, b.concede_scale) &&
           fapprox(a.touch, b.touch) &&
           fapprox(a.shot, b.shot) &&
           fapprox(a.save, b.save) &&
           fapprox(a.assist, b.assist) &&
           fapprox(a.velocity_ball_to_goal, b.velocity_ball_to_goal) &&
           fapprox(a.velocity_player_to_ball, b.velocity_player_to_ball) &&
           fapprox(a.align_ball_goal, b.align_ball_goal) &&
           fapprox(a.air_touch, b.air_touch) &&
           fapprox(a.air_dribble, b.air_dribble) &&
           fapprox(a.ball_speed, b.ball_speed) &&
           fapprox(a.boost_pickup, b.boost_pickup) &&
           fapprox(a.save_boost, b.save_boost) &&
           fapprox(a.demo, b.demo) &&
           fapprox(a.demoed_scale, b.demoed_scale) &&
           a.zero_sum == b.zero_sum &&
           fapprox(a.team_spirit, b.team_spirit) &&
           fapprox(a.opponent_scale, b.opponent_scale) &&
           fapprox(a.flip_reset, b.flip_reset) &&
           fapprox(a.double_tap, b.double_tap) &&
           fapprox(a.double_tap_goal, b.double_tap_goal) &&
           fapprox(a.musty_flick, b.musty_flick) &&
           fapprox(a.mechanical_goal, b.mechanical_goal) &&
           fapprox(a.air_time, b.air_time);
}

bool dynamic_payload_equal(const DynamicConfig& a, const DynamicConfig& b) {
    const auto& am = a.mutator_weights;
    const auto& bm = b.mutator_weights;
    const bool mw =
        fapprox(am.kickoff, bm.kickoff) &&
        fapprox(am.fuzzed_kickoff, bm.fuzzed_kickoff) &&
        fapprox(am.random, bm.random) &&
        fapprox(am.shot_striker, bm.shot_striker) &&
        fapprox(am.save_defense, bm.save_defense) &&
        fapprox(am.aerial, bm.aerial) &&
        fapprox(am.air_dribble, bm.air_dribble) &&
        fapprox(am.double_tap, bm.double_tap) &&
        fapprox(am.wall_play, bm.wall_play) &&
        fapprox(am.replay, bm.replay) &&
        fapprox(am.wall_air_dribble, bm.wall_air_dribble) &&
        fapprox(am.backboard_double_tap, bm.backboard_double_tap) &&
        fapprox(am.hood_flick_musty, bm.hood_flick_musty);

    const auto& ar = a.replay_bucket_weights;
    const auto& br = b.replay_bucket_weights;
    const bool rbw =
        fapprox(ar.ground, br.ground) &&
        fapprox(ar.aerial, br.aerial) &&
        fapprox(ar.wall, br.wall) &&
        fapprox(ar.save, br.save) &&
        fapprox(ar.pre_goal, br.pre_goal);

    const auto& ap = a.ppo;
    const auto& bp = b.ppo;
    const bool ppo =
        dapprox(ap.lr, bp.lr) &&
        dapprox(ap.policy_lr, bp.policy_lr) &&
        dapprox(ap.critic_lr, bp.critic_lr) &&
        dapprox(ap.shared_head_lr, bp.shared_head_lr) &&
        fapprox(ap.ent_coef, bp.ent_coef) &&
        fapprox(ap.gamma, bp.gamma) &&
        fapprox(ap.gae_lambda, bp.gae_lambda) &&
        fapprox(ap.clip_range, bp.clip_range) &&
        ap.epochs == bp.epochs &&
        ap.minibatch_size == bp.minibatch_size &&
        fapprox(ap.vf_coef, bp.vf_coef) &&
        fapprox(ap.max_grad_norm, bp.max_grad_norm);

    const auto& as = a.self_play;
    const auto& bs = b.self_play;
    const bool sp =
        fapprox(as.chance, bs.chance) &&
        as.snapshot_interval == bs.snapshot_interval &&
        fapprox(as.timeout_seconds, bs.timeout_seconds) &&
        fapprox(as.no_touch_timeout, bs.no_touch_timeout) &&
        fapprox(as.pool_fraction, bs.pool_fraction) &&
        as.pool_sampling == bs.pool_sampling;

    return a.version == b.version &&
           mw && rbw &&
           reward_weights_equal(a.reward_weights, b.reward_weights) &&
           fapprox(a.penalty_weights.spin_without_touch,
                   b.penalty_weights.spin_without_touch) &&
           ppo && sp;
}

bool dynamic_config_equal(const DynamicConfig& a, const DynamicConfig& b) {
    if (!dynamic_payload_equal(a, b)) return false;
    const auto& as = a.structural;
    const auto& bs = b.structural;
    return as.mode == bs.mode &&
           as.num_envs == bs.num_envs &&
           as.rollout_steps == bs.rollout_steps &&
           as.hidden_dim == bs.hidden_dim &&
           as.num_layers == bs.num_layers &&
           as.layer_norm == bs.layer_norm;
}

bool new_reward_fields_match(const RewardConfig& rc, const DynamicConfig& dc) {
    const auto& rw = dc.reward_weights;
    const ZeroSumTermConfig zs{rw.zero_sum, rw.team_spirit, rw.opponent_scale};
    auto zs_eq = [&](const ZeroSumTermConfig& z) {
        return z.enabled == zs.enabled &&
               fapprox(z.team_spirit, zs.team_spirit) &&
               fapprox(z.opponent_scale, zs.opponent_scale);
    };
    return fapprox(rc.flip_reset.weight, rw.flip_reset) &&
           fapprox(rc.double_tap.weight, rw.double_tap) &&
           fapprox(rc.double_tap_goal.weight, rw.double_tap_goal) &&
           fapprox(rc.musty_flick.weight, rw.musty_flick) &&
           fapprox(rc.mechanical_goal.weight, rw.mechanical_goal) &&
           fapprox(rc.air_time.weight, rw.air_time) &&
           fapprox(rc.penalty_spin_without_touch.weight,
                   dc.penalty_weights.spin_without_touch) &&
           fapprox(rc.air_time.min_ball_height, 250.0f) &&
           fapprox(rc.air_time.max_ball_dist, 450.0f) &&
           zs_eq(rc.flip_reset.zero_sum) &&
           zs_eq(rc.double_tap.zero_sum) &&
           zs_eq(rc.double_tap_goal.zero_sum) &&
           zs_eq(rc.musty_flick.zero_sum) &&
           zs_eq(rc.mechanical_goal.zero_sum) &&
           zs_eq(rc.air_time.zero_sum) &&
           zs_eq(rc.penalty_spin_without_touch.zero_sum);
}

// ----------------------------------------------------------------------------
// C.1 JSON parse/defaults/pool_sampling/clamp.
// ----------------------------------------------------------------------------
void test_config_parse_defaults_and_clamp() {
    auto throws_invalid = [](auto fn) -> bool {
        try {
            fn();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };

    const std::string json = R"({
      "version": 11,
      "reward_weights": {
        "goal": 7.5,
        "flip_reset": 1.25,
        "double_tap": 2.5,
        "double_tap_goal": 3.5,
        "musty_flick": 4.25,
        "mechanical_goal": 5.5,
        "air_time": 6.75,
        "zero_sum": true,
        "team_spirit": 0.4,
        "opponent_scale": 0.8
      },
      "penalty_weights": {"spin_without_touch": 1.5},
      "self_play": {
        "chance": 0.2,
        "pool_fraction": 0.35,
        "pool_sampling": "elo"
      }
    })";

    const DynamicConfig c = parse_dynamic_config_json(json);
    T_CHECK(c.version == 11);
    T_CHECK(fapprox(c.reward_weights.flip_reset, 1.25f));
    T_CHECK(fapprox(c.reward_weights.double_tap, 2.5f));
    T_CHECK(fapprox(c.reward_weights.double_tap_goal, 3.5f));
    T_CHECK(fapprox(c.reward_weights.musty_flick, 4.25f));
    T_CHECK(fapprox(c.reward_weights.mechanical_goal, 5.5f));
    T_CHECK(fapprox(c.reward_weights.air_time, 6.75f));
    T_CHECK(c.reward_weights.zero_sum);
    T_CHECK(fapprox(c.reward_weights.team_spirit, 0.4f));
    T_CHECK(fapprox(c.reward_weights.opponent_scale, 0.8f));
    T_CHECK(fapprox(c.penalty_weights.spin_without_touch, 1.5f));
    T_CHECK(fapprox(c.self_play.pool_fraction, 0.35f));
    T_CHECK(c.self_play.pool_sampling == PoolSampling::Elo);

    // pool_sampling accepted values + parse/name helpers.
    T_CHECK(parse_pool_sampling("uniform") == PoolSampling::Uniform);
    T_CHECK(parse_pool_sampling("elo") == PoolSampling::Elo);
    T_CHECK(parse_pool_sampling("latest") == PoolSampling::Latest);
    T_CHECK(parse_pool_sampling("weighted") == PoolSampling::Weighted);
    T_CHECK(std::string(pool_sampling_name(PoolSampling::Uniform)) == "uniform");
    T_CHECK(std::string(pool_sampling_name(PoolSampling::Elo)) == "elo");
    T_CHECK(std::string(pool_sampling_name(PoolSampling::Latest)) == "latest");
    T_CHECK(std::string(pool_sampling_name(PoolSampling::Weighted)) == "weighted");
    for (PoolSampling s : {PoolSampling::Uniform, PoolSampling::Elo,
                           PoolSampling::Latest, PoolSampling::Weighted}) {
        T_CHECK(parse_pool_sampling(pool_sampling_name(s)) == s);
        const DynamicConfig parsed_small = parse_dynamic_config_json(
            std::string(R"({"self_play":{"pool_sampling":")") +
            pool_sampling_name(s) + R"("}})");
        T_CHECK(parsed_small.self_play.pool_sampling == s);
    }
    T_CHECK(throws_invalid([] { (void)parse_pool_sampling("bogus"); }));
    T_CHECK(throws_invalid([] { (void)parse_pool_sampling("Uniform"); }));
    T_CHECK(throws_invalid([] { (void)parse_pool_sampling(""); }));
    T_CHECK(throws_invalid([] {
        (void)parse_dynamic_config_json(R"({"self_play":{"pool_sampling":"bogus"}})");
    }));
    T_CHECK(throws_invalid([] {
        (void)parse_dynamic_config_json(R"({"self_play":{"pool_sampling":1}})");
    }));

    // Defaults when absent.
    {
        DynamicConfig d{};
        T_CHECK(d.reward_weights.flip_reset == 0.0f);
        T_CHECK(d.reward_weights.double_tap == 0.0f);
        T_CHECK(d.reward_weights.double_tap_goal == 0.0f);
        T_CHECK(d.reward_weights.musty_flick == 0.0f);
        T_CHECK(d.reward_weights.mechanical_goal == 0.0f);
        T_CHECK(d.reward_weights.air_time == 0.0f);
        T_CHECK(d.penalty_weights.spin_without_touch == 0.0f);
        T_CHECK(d.self_play.pool_fraction == 0.0f);
        T_CHECK(d.self_play.pool_sampling == PoolSampling::Uniform);

        const DynamicConfig empty = parse_dynamic_config_json("{}");
        T_CHECK(dynamic_config_equal(empty, d));
        T_CHECK(empty.reward_weights.flip_reset == 0.0f);
        T_CHECK(empty.reward_weights.double_tap == 0.0f);
        T_CHECK(empty.reward_weights.double_tap_goal == 0.0f);
        T_CHECK(empty.reward_weights.musty_flick == 0.0f);
        T_CHECK(empty.reward_weights.mechanical_goal == 0.0f);
        T_CHECK(empty.reward_weights.air_time == 0.0f);
        T_CHECK(empty.penalty_weights.spin_without_touch == 0.0f);
        T_CHECK(empty.self_play.pool_fraction == 0.0f);
        T_CHECK(empty.self_play.pool_sampling == PoolSampling::Uniform);

        const DynamicConfig partial = parse_dynamic_config_json(
            R"({"reward_weights":{"goal":5},"self_play":{"chance":0.1}})");
        T_CHECK(partial.reward_weights.flip_reset == 0.0f);
        T_CHECK(partial.reward_weights.air_time == 0.0f);
        T_CHECK(partial.penalty_weights.spin_without_touch == 0.0f);
        T_CHECK(partial.self_play.pool_fraction == 0.0f);
        T_CHECK(partial.self_play.pool_sampling == PoolSampling::Uniform);
    }

    // Clamp out-of-range values: [0, 100] weights and penalty, [0, 1] pool_fraction.
    {
        DynamicConfig hi{};
        hi.reward_weights.flip_reset = 150.0f;
        hi.reward_weights.double_tap = 101.0f;
        hi.reward_weights.double_tap_goal = 1e9f;
        hi.reward_weights.musty_flick = 250.0f;
        hi.reward_weights.mechanical_goal = 1000.0f;
        hi.reward_weights.air_time = 100.5f;
        hi.penalty_weights.spin_without_touch = 500.0f;
        hi.self_play.pool_fraction = 2.5f;
        clamp_dynamic_config(hi);
        T_CHECK(hi.reward_weights.flip_reset == 100.0f);
        T_CHECK(hi.reward_weights.double_tap == 100.0f);
        T_CHECK(hi.reward_weights.double_tap_goal == 100.0f);
        T_CHECK(hi.reward_weights.musty_flick == 100.0f);
        T_CHECK(hi.reward_weights.mechanical_goal == 100.0f);
        T_CHECK(hi.reward_weights.air_time == 100.0f);
        T_CHECK(hi.penalty_weights.spin_without_touch == 100.0f);
        T_CHECK(hi.self_play.pool_fraction == 1.0f);

        DynamicConfig lo{};
        lo.reward_weights.flip_reset = -1.0f;
        lo.reward_weights.double_tap = -2.0f;
        lo.reward_weights.double_tap_goal = -3.0f;
        lo.reward_weights.musty_flick = -4.0f;
        lo.reward_weights.mechanical_goal = -5.0f;
        lo.reward_weights.air_time = -6.0f;
        lo.penalty_weights.spin_without_touch = -7.0f;
        lo.self_play.pool_fraction = -0.25f;
        clamp_dynamic_config(lo);
        T_CHECK(lo.reward_weights.flip_reset == 0.0f);
        T_CHECK(lo.reward_weights.double_tap == 0.0f);
        T_CHECK(lo.reward_weights.double_tap_goal == 0.0f);
        T_CHECK(lo.reward_weights.musty_flick == 0.0f);
        T_CHECK(lo.reward_weights.mechanical_goal == 0.0f);
        T_CHECK(lo.reward_weights.air_time == 0.0f);
        T_CHECK(lo.penalty_weights.spin_without_touch == 0.0f);
        T_CHECK(lo.self_play.pool_fraction == 0.0f);

        // Dissallow non-finite new fields.
        DynamicConfig nan_cfg{};
        nan_cfg.reward_weights.flip_reset = std::numeric_limits<float>::quiet_NaN();
        T_CHECK(throws_invalid([&] { clamp_dynamic_config(nan_cfg); }));
        DynamicConfig inf_cfg{};
        inf_cfg.penalty_weights.spin_without_touch =
            std::numeric_limits<float>::infinity();
        T_CHECK(throws_invalid([&] { clamp_dynamic_config(inf_cfg); }));
        DynamicConfig inf_pool{};
        inf_pool.self_play.pool_fraction = std::numeric_limits<float>::infinity();
        T_CHECK(throws_invalid([&] { clamp_dynamic_config(inf_pool); }));
    }

    // Parsing out-of-range values clamps through the same rules.
    {
        const DynamicConfig pc = parse_dynamic_config_json(R"({
          "reward_weights": {
            "flip_reset": 150,
            "double_tap": -3,
            "musty_flick": 100.1,
            "air_time": 0.5
          },
          "penalty_weights": {"spin_without_touch": 250},
          "self_play": {"pool_fraction": 9, "pool_sampling": "latest"}
        })");
        T_CHECK(pc.reward_weights.flip_reset == 100.0f);
        T_CHECK(pc.reward_weights.double_tap == 0.0f);
        T_CHECK(pc.reward_weights.musty_flick == 100.0f);
        T_CHECK(fapprox(pc.reward_weights.air_time, 0.5f));
        T_CHECK(pc.penalty_weights.spin_without_touch == 100.0f);
        T_CHECK(pc.self_play.pool_fraction == 1.0f);
        T_CHECK(pc.self_play.pool_sampling == PoolSampling::Latest);
    }
}

// ----------------------------------------------------------------------------
// C.2 Full serialize->parse roundtrip + pack/unpack + invalid packed fallback.
// ----------------------------------------------------------------------------
DynamicConfig make_full_dynamic_config() {
    DynamicConfig cfg{};
    cfg.version = 13;

    cfg.mutator_weights.kickoff = 0.5f;
    cfg.mutator_weights.fuzzed_kickoff = 0.25f;
    cfg.mutator_weights.random = 0.125f;
    cfg.mutator_weights.shot_striker = 0.75f;
    cfg.mutator_weights.save_defense = 0.5f;
    cfg.mutator_weights.aerial = 1.0f;
    cfg.mutator_weights.air_dribble = 0.25f;
    cfg.mutator_weights.double_tap = 0.5f;
    cfg.mutator_weights.wall_play = 0.75f;
    cfg.mutator_weights.replay = 0.0f;
    cfg.mutator_weights.wall_air_dribble = 0.5f;
    cfg.mutator_weights.backboard_double_tap = 0.25f;
    cfg.mutator_weights.hood_flick_musty = 0.5f;

    cfg.replay_bucket_weights.ground = 0.1f;
    cfg.replay_bucket_weights.aerial = 0.2f;
    cfg.replay_bucket_weights.wall = 0.3f;
    cfg.replay_bucket_weights.save = 0.25f;
    cfg.replay_bucket_weights.pre_goal = 0.15f;

    cfg.reward_weights.goal = 12.5f;
    cfg.reward_weights.concede_scale = -1.25f;
    cfg.reward_weights.touch = 1.5f;
    cfg.reward_weights.shot = 0.5f;
    cfg.reward_weights.save = 0.25f;
    cfg.reward_weights.assist = 0.125f;
    cfg.reward_weights.velocity_ball_to_goal = 0.75f;
    cfg.reward_weights.velocity_player_to_ball = 0.35f;
    cfg.reward_weights.align_ball_goal = 0.2f;
    cfg.reward_weights.air_touch = 0.4f;
    cfg.reward_weights.air_dribble = 0.6f;
    cfg.reward_weights.ball_speed = 0.3f;
    cfg.reward_weights.boost_pickup = 0.1f;
    cfg.reward_weights.save_boost = 0.2f;
    cfg.reward_weights.demo = 0.15f;
    cfg.reward_weights.demoed_scale = -0.5f;
    cfg.reward_weights.zero_sum = true;
    cfg.reward_weights.team_spirit = 0.4f;
    cfg.reward_weights.opponent_scale = 0.7f;
    cfg.reward_weights.flip_reset = 1.1f;
    cfg.reward_weights.double_tap = 2.2f;
    cfg.reward_weights.double_tap_goal = 3.3f;
    cfg.reward_weights.musty_flick = 4.4f;
    cfg.reward_weights.mechanical_goal = 5.5f;
    cfg.reward_weights.air_time = 6.6f;

    cfg.penalty_weights.spin_without_touch = 2.25f;

    cfg.ppo.lr = 5e-4;
    cfg.ppo.policy_lr = 4e-4;
    cfg.ppo.critic_lr = 3e-4;
    cfg.ppo.shared_head_lr = 2e-4;
    cfg.ppo.ent_coef = 0.05f;
    cfg.ppo.gamma = 0.99f;
    cfg.ppo.gae_lambda = 0.95f;
    cfg.ppo.clip_range = 0.2f;
    cfg.ppo.epochs = 4;
    cfg.ppo.minibatch_size = 4096;
    cfg.ppo.vf_coef = 0.5f;
    cfg.ppo.max_grad_norm = 1.0f;

    cfg.self_play.chance = 0.4f;
    cfg.self_play.snapshot_interval = 12345;
    cfg.self_play.timeout_seconds = 120.0f;
    cfg.self_play.no_touch_timeout = 10.0f;
    cfg.self_play.pool_fraction = 0.45f;
    cfg.self_play.pool_sampling = PoolSampling::Latest;

    cfg.structural.mode = "2v2";
    cfg.structural.num_envs = 64;
    cfg.structural.rollout_steps = 256;
    cfg.structural.hidden_dim = 256;
    cfg.structural.num_layers = 2;
    cfg.structural.layer_norm = true;
    return cfg;
}

void test_config_roundtrip_pack_unpack() {
    DynamicConfig cfg = make_full_dynamic_config();
    clamp_dynamic_config(cfg);

    // Serialize -> parse roundtrip preserves every field.
    const std::string serialized = serialize_dynamic_config_json(cfg);
    T_CHECK(serialized.find("\"penalty_weights\"") != std::string::npos);
    T_CHECK(serialized.find("\"spin_without_touch\"") != std::string::npos);
    T_CHECK(serialized.find("\"flip_reset\"") != std::string::npos);
    T_CHECK(serialized.find("\"double_tap\"") != std::string::npos);
    T_CHECK(serialized.find("\"double_tap_goal\"") != std::string::npos);
    T_CHECK(serialized.find("\"musty_flick\"") != std::string::npos);
    T_CHECK(serialized.find("\"mechanical_goal\"") != std::string::npos);
    T_CHECK(serialized.find("\"air_time\"") != std::string::npos);
    T_CHECK(serialized.find("\"pool_fraction\"") != std::string::npos);
    T_CHECK(serialized.find("\"pool_sampling\"") != std::string::npos);
    const DynamicConfig parsed = parse_dynamic_config_json(serialized);
    T_CHECK(dynamic_config_equal(parsed, cfg));

    // Pack / unpack roundtrip (PackedDynamicConfig is trivially copyable for broadcast).
    DynamicConfig cfg_pack = cfg;
    cfg_pack.version = 42;
    cfg_pack.structural = DynamicStructuralMetadata{};
    cfg_pack.self_play.pool_sampling = PoolSampling::Weighted;
    const PackedDynamicConfig pk = pack_dynamic_config(cfg_pack, true, true, 99);
    T_CHECK(pk.has_config_update == 1);
    T_CHECK(pk.has_rollback_request == 1);
    T_CHECK(pk.rollback_request_id == 99);
    T_CHECK(pk.active_config_version == 42);
    T_CHECK(pk.reward_flip_reset == cfg_pack.reward_weights.flip_reset);
    T_CHECK(pk.reward_double_tap == cfg_pack.reward_weights.double_tap);
    T_CHECK(pk.reward_double_tap_goal == cfg_pack.reward_weights.double_tap_goal);
    T_CHECK(pk.reward_musty_flick == cfg_pack.reward_weights.musty_flick);
    T_CHECK(pk.reward_mechanical_goal == cfg_pack.reward_weights.mechanical_goal);
    T_CHECK(pk.reward_air_time == cfg_pack.reward_weights.air_time);
    T_CHECK(pk.penalty_spin_without_touch ==
            cfg_pack.penalty_weights.spin_without_touch);
    T_CHECK(pk.self_play_pool_fraction == cfg_pack.self_play.pool_fraction);
    T_CHECK(pk.pool_sampling == static_cast<uint8_t>(PoolSampling::Weighted));
    for (uint8_t r : pk.reserved) T_CHECK(r == 0);

    // Simulated NCCL broadcast payload copy.
    const PackedDynamicConfig broadcasted = pk;
    const DynamicConfig up = unpack_dynamic_config(broadcasted);
    T_CHECK(dynamic_payload_equal(up, cfg_pack));
    T_CHECK(up.self_play.pool_sampling == PoolSampling::Weighted);
    T_CHECK(fapprox(up.reward_weights.flip_reset, cfg.reward_weights.flip_reset));
    T_CHECK(fapprox(up.penalty_weights.spin_without_touch,
                    cfg.penalty_weights.spin_without_touch));
    T_CHECK(fapprox(up.self_play.pool_fraction, cfg.self_play.pool_fraction));

    // Invalid packed pool_sampling falls back to Uniform.
    {
        PackedDynamicConfig bad = pk;
        bad.pool_sampling = 4;
        const DynamicConfig up_bad = unpack_dynamic_config(bad);
        T_CHECK(up_bad.self_play.pool_sampling == PoolSampling::Uniform);
        T_CHECK(fapprox(up_bad.self_play.pool_fraction,
                        cfg_pack.self_play.pool_fraction));
        T_CHECK(fapprox(up_bad.reward_weights.musty_flick,
                        cfg_pack.reward_weights.musty_flick));
        T_CHECK(fapprox(up_bad.penalty_weights.spin_without_touch,
                        cfg_pack.penalty_weights.spin_without_touch));

        bad.pool_sampling = 255;
        const DynamicConfig up_bad2 = unpack_dynamic_config(bad);
        T_CHECK(up_bad2.self_play.pool_sampling == PoolSampling::Uniform);
        T_CHECK(fapprox(up_bad2.reward_weights.air_time,
                        cfg_pack.reward_weights.air_time));
    }

    // Out-of-range packed payload values are clamped during unpack.
    {
        PackedDynamicConfig pclamp = pk;
        pclamp.reward_flip_reset = 150.0f;
        pclamp.penalty_spin_without_touch = -2.0f;
        pclamp.self_play_pool_fraction = 5.0f;
        const DynamicConfig up_clamp = unpack_dynamic_config(pclamp);
        T_CHECK(up_clamp.reward_weights.flip_reset == 100.0f);
        T_CHECK(up_clamp.penalty_weights.spin_without_touch == 0.0f);
        T_CHECK(up_clamp.self_play.pool_fraction == 1.0f);
    }
}

// ----------------------------------------------------------------------------
// C.3 apply_dynamic_config mapping, apply_global_zero_sum, hot-reload simulation.
// ----------------------------------------------------------------------------
void test_config_apply_and_hot_reload() {
    // RewardConfig defaults: new weights 0, air_time gate defaults 250/450.
    {
        const RewardConfig def{};
        T_CHECK(def.flip_reset.weight == 0.0f);
        T_CHECK(def.double_tap.weight == 0.0f);
        T_CHECK(def.double_tap_goal.weight == 0.0f);
        T_CHECK(def.musty_flick.weight == 0.0f);
        T_CHECK(def.mechanical_goal.weight == 0.0f);
        T_CHECK(def.air_time.weight == 0.0f);
        T_CHECK(def.penalty_spin_without_touch.weight == 0.0f);
        T_CHECK(def.air_time.min_ball_height == 250.0f);
        T_CHECK(def.air_time.max_ball_dist == 450.0f);
        T_CHECK(def.air_time.min_ball_height == md::kAirTimeMinBallHeight);
        T_CHECK(def.air_time.max_ball_dist == md::kAirTimeMaxBallDist);
        T_CHECK(!def.flip_reset.zero_sum.enabled);
    }

    // apply_global_zero_sum updates every new term.
    {
        RewardConfig rc{};
        rc.flip_reset.zero_sum = ZeroSumTermConfig{false, 0.9f, 0.1f};
        rc.penalty_spin_without_touch.zero_sum = ZeroSumTermConfig{false, 0.8f, 0.2f};
        rc.apply_global_zero_sum(true, 0.3f, 0.5f);
        const ZeroSumTermConfig expected{true, 0.3f, 0.5f};
        auto eq = [](const ZeroSumTermConfig& a, const ZeroSumTermConfig& b) {
            return a.enabled == b.enabled &&
                   fapprox(a.team_spirit, b.team_spirit) &&
                   fapprox(a.opponent_scale, b.opponent_scale);
        };
        T_CHECK(eq(rc.flip_reset.zero_sum, expected));
        T_CHECK(eq(rc.double_tap.zero_sum, expected));
        T_CHECK(eq(rc.double_tap_goal.zero_sum, expected));
        T_CHECK(eq(rc.musty_flick.zero_sum, expected));
        T_CHECK(eq(rc.mechanical_goal.zero_sum, expected));
        T_CHECK(eq(rc.air_time.zero_sum, expected));
        T_CHECK(eq(rc.penalty_spin_without_touch.zero_sum, expected));

        rc.apply_global_zero_sum(false, 0.0f, 1.0f);
        const ZeroSumTermConfig off{false, 0.0f, 1.0f};
        T_CHECK(eq(rc.flip_reset.zero_sum, off));
        T_CHECK(eq(rc.double_tap.zero_sum, off));
        T_CHECK(eq(rc.double_tap_goal.zero_sum, off));
        T_CHECK(eq(rc.musty_flick.zero_sum, off));
        T_CHECK(eq(rc.mechanical_goal.zero_sum, off));
        T_CHECK(eq(rc.air_time.zero_sum, off));
        T_CHECK(eq(rc.penalty_spin_without_touch.zero_sum, off));
    }

    // Hot-reload simulation: DynamicConfig v1 -> apply -> RewardConfig,
    // then mutate to v2 -> apply -> RewardConfig reflects new weights.
    DynamicConfig v1{};
    v1.version = 1;
    v1.reward_weights.flip_reset = 1.0f;
    v1.reward_weights.double_tap = 0.5f;
    v1.reward_weights.double_tap_goal = 0.25f;
    v1.reward_weights.musty_flick = 0.75f;
    v1.reward_weights.mechanical_goal = 1.5f;
    v1.reward_weights.air_time = 0.1f;
    v1.reward_weights.zero_sum = false;
    v1.reward_weights.team_spirit = 0.0f;
    v1.reward_weights.opponent_scale = 1.0f;
    v1.penalty_weights.spin_without_touch = 0.2f;
    v1.self_play.pool_fraction = 0.1f;
    v1.self_play.pool_sampling = PoolSampling::Uniform;
    v1.self_play.timeout_seconds = 120.0f;
    v1.self_play.no_touch_timeout = 10.0f;
    clamp_dynamic_config(v1);

    RewardConfig rc{};
    TerminalConfig tc{};
    apply_dynamic_config(v1, rc, tc);
    T_CHECK(new_reward_fields_match(rc, v1));
    T_CHECK(tc.use_timeout);
    T_CHECK(fapprox(tc.timeout_seconds, 120.0f));
    T_CHECK(tc.use_no_touch);
    T_CHECK(fapprox(tc.no_touch_max_time, 10.0f));
    T_CHECK(new_reward_fields_match(to_reward_config(v1), v1));

    DynamicConfig v2 = v1;
    v2.version = 2;
    v2.reward_weights.flip_reset = 2.0f;
    v2.reward_weights.double_tap = 1.0f;
    v2.reward_weights.double_tap_goal = 0.5f;
    v2.reward_weights.musty_flick = 1.5f;
    v2.reward_weights.mechanical_goal = 3.0f;
    v2.reward_weights.air_time = 0.25f;
    v2.reward_weights.zero_sum = true;
    v2.reward_weights.team_spirit = 0.35f;
    v2.reward_weights.opponent_scale = 0.65f;
    v2.penalty_weights.spin_without_touch = 0.4f;
    v2.self_play.pool_fraction = 0.6f;
    v2.self_play.pool_sampling = PoolSampling::Weighted;
    clamp_dynamic_config(v2);

    apply_dynamic_config(v2, rc, tc);
    T_CHECK(new_reward_fields_match(rc, v2));
    T_CHECK(fapprox(rc.flip_reset.zero_sum.team_spirit, 0.35f));
    T_CHECK(fapprox(rc.flip_reset.zero_sum.opponent_scale, 0.65f));
    T_CHECK(rc.penalty_spin_without_touch.zero_sum.enabled);
    T_CHECK(new_reward_fields_match(to_reward_config(v2), v2));

    // Serialize -> parse -> apply also reflects v2 (file hot-reload path).
    {
        const DynamicConfig parsed_v2 =
            parse_dynamic_config_json(serialize_dynamic_config_json(v2));
        T_CHECK(dynamic_config_equal(parsed_v2, v2));
        const RewardConfig rc_file = to_reward_config(parsed_v2);
        T_CHECK(new_reward_fields_match(rc_file, v2));
        T_CHECK(parsed_v2.self_play.pool_sampling == PoolSampling::Weighted);
        T_CHECK(fapprox(parsed_v2.self_play.pool_fraction, 0.6f));
    }

    // PackedDynamicConfig carries v2 fields across ranks.
    {
        DynamicConfig v2_pack = v2;
        v2_pack.structural = DynamicStructuralMetadata{};
        const PackedDynamicConfig pk = pack_dynamic_config(v2_pack);
        T_CHECK(pk.pool_sampling == static_cast<uint8_t>(PoolSampling::Weighted));
        T_CHECK(pk.reward_flip_reset == 2.0f);
        T_CHECK(pk.reward_double_tap == 1.0f);
        T_CHECK(pk.reward_double_tap_goal == 0.5f);
        T_CHECK(pk.reward_musty_flick == 1.5f);
        T_CHECK(pk.reward_mechanical_goal == 3.0f);
        T_CHECK(pk.reward_air_time == 0.25f);
        T_CHECK(pk.penalty_spin_without_touch == 0.4f);
        T_CHECK(pk.self_play_pool_fraction == 0.6f);

        const PackedDynamicConfig other_rank = pk;
        const DynamicConfig up_other = unpack_dynamic_config(other_rank);
        T_CHECK(up_other.self_play.pool_sampling == PoolSampling::Weighted);
        T_CHECK(fapprox(up_other.self_play.pool_fraction, 0.6f));
        T_CHECK(new_reward_fields_match(to_reward_config(up_other), v2));
    }
}

// ----------------------------------------------------------------------------
// C.4 GpuEnvSet integration: detector runs before reward kernel, telemetry
// is finite, reset_mechanic_counters zeroes telemetry, hot-reload is safe.
// ----------------------------------------------------------------------------
void test_gpu_env_set_integration() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 4;
    cfg.cars_per_env = 2;
    cfg.default_tick_skip = 8;
    cfg.seed = 4242ULL;
    cfg.state_setter_mode = StateSetterMode::AerialState;

    RewardConfig rc{};
    rc.flip_reset.weight = 1.0f;
    rc.double_tap.weight = 1.0f;
    rc.double_tap_goal.weight = 1.0f;
    rc.musty_flick.weight = 1.0f;
    rc.mechanical_goal.weight = 1.0f;
    rc.air_time.weight = 0.5f;
    rc.penalty_spin_without_touch.weight = 0.25f;
    cfg.reward_config = rc;

    GpuEnvSet env(cfg);
    const GpuEnvSet& cenv = env;
    T_CHECK(env.d_reward_term_telemetry() != nullptr);
    T_CHECK(cenv.d_reward_term_telemetry() != nullptr);

    RewardTermTelemetry initial{};
    cenv.read_reward_term_telemetry(initial);
    T_CHECK(telemetry_all_zero(initial));

    int32_t* d_actions = alloc_zero_actions(env.total_cars(), env.stream());
    env.step(d_actions, 8);

    const std::vector<float> rewards =
        download_floats(env.rewards(), env.total_cars(), env.stream());
    T_CHECK(all_finite(rewards));

    RewardTermTelemetry t1{};
    cenv.read_reward_term_telemetry(t1);
    T_CHECK(telemetry_finite(t1));
    T_CHECK(t1.sum_reward_flip_reset >= 0.0f);
    T_CHECK(t1.sum_reward_double_tap >= 0.0f);
    T_CHECK(t1.sum_reward_double_tap_goal >= 0.0f);
    T_CHECK(t1.sum_reward_musty_flick >= 0.0f);
    T_CHECK(t1.sum_reward_mechanical_goal >= 0.0f);
    T_CHECK(t1.sum_reward_air_time >= 0.0f);
    T_CHECK(t1.sum_penalty_spin_without_touch >= 0.0f);

    MechanicEventCounters counters{};
    cenv.read_mechanic_counters(counters);
    T_CHECK(counters.total_agent_steps == env.total_cars());

    // reset_mechanic_counters() zeroes the fixed-address telemetry buffer.
    RewardTermTelemetry sentinel{};
    sentinel.sum_reward_flip_reset = 1.5f;
    sentinel.sum_reward_double_tap = 2.5f;
    sentinel.sum_reward_double_tap_goal = 3.5f;
    sentinel.sum_reward_musty_flick = 4.5f;
    sentinel.sum_reward_mechanical_goal = 5.5f;
    sentinel.sum_reward_air_time = 6.5f;
    sentinel.sum_penalty_spin_without_touch = 7.5f;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        env.d_reward_term_telemetry(), &sentinel, sizeof(sentinel),
        cudaMemcpyHostToDevice, env.stream()));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    RewardTermTelemetry echoed{};
    cenv.read_reward_term_telemetry(echoed);
    T_CHECK(fapprox(echoed.sum_reward_flip_reset, 1.5f));
    T_CHECK(fapprox(echoed.sum_reward_double_tap_goal, 3.5f));
    T_CHECK(fapprox(echoed.sum_penalty_spin_without_touch, 7.5f));

    env.reset_mechanic_counters();
    RewardTermTelemetry cleared{};
    cenv.read_reward_term_telemetry(cleared);
    T_CHECK(telemetry_all_zero(cleared));

    // reset_reward_term_telemetry() also zeroes it.
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        env.d_reward_term_telemetry(), &sentinel, sizeof(sentinel),
        cudaMemcpyHostToDevice, env.stream()));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
    env.reset_reward_term_telemetry();
    cenv.read_reward_term_telemetry(cleared);
    T_CHECK(telemetry_all_zero(cleared));

    // Hot-reload style set_reward_config with new weights + zero_sum, then step.
    DynamicConfig v2{};
    v2.version = 2;
    v2.reward_weights.flip_reset = 2.0f;
    v2.reward_weights.double_tap = 1.0f;
    v2.reward_weights.double_tap_goal = 0.5f;
    v2.reward_weights.musty_flick = 1.5f;
    v2.reward_weights.mechanical_goal = 3.0f;
    v2.reward_weights.air_time = 0.25f;
    v2.reward_weights.zero_sum = true;
    v2.reward_weights.team_spirit = 0.35f;
    v2.reward_weights.opponent_scale = 0.65f;
    v2.penalty_weights.spin_without_touch = 0.4f;
    v2.self_play.pool_fraction = 0.6f;
    v2.self_play.pool_sampling = PoolSampling::Weighted;
    clamp_dynamic_config(v2);
    env.set_reward_config(to_reward_config(v2));
    env.step(d_actions, 8);

    const std::vector<float> rewards2 =
        download_floats(env.rewards(), env.total_cars(), env.stream());
    T_CHECK(all_finite(rewards2));
    RewardTermTelemetry t2{};
    cenv.read_reward_term_telemetry(t2);
    T_CHECK(telemetry_finite(t2));
    cenv.read_mechanic_counters(counters);
    T_CHECK(counters.total_agent_steps == env.total_cars());

    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
}

}  // namespace

int main() {
    try {
        test_step_events_air_dribble();
        test_step_events_flip_reset();
        test_step_events_double_tap_and_goals();
        test_step_events_musty();
        test_step_events_air_time_gate();
        test_step_events_spin_and_null_events();
        test_detector_calibration_thresholds();
        test_reward_terms_and_penalty();
        test_reward_zero_sum_2v2();
        test_reward_validation_and_legacy();
        test_config_parse_defaults_and_clamp();
        test_config_roundtrip_pack_unpack();
        test_config_apply_and_hot_reload();
        test_gpu_env_set_integration();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 2;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "phase5c core tests passed\n";
    return 0;
}
