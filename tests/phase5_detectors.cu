// Phase 5A W3: freestyle mechanic detector tests.
// - Exhaustive synthetic device-level tests for each detector (positive/negative).
// - GpuEnvSet integration tests: reset/reset_masked/counters APIs, 1000-env
//   determinism, eager vs CUDA Graph parity, move assignment, no NaN/Inf.
#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/mechanic_detector.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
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

bool counters_any_nonzero(const MechanicEventCounters& c) {
    return c.air_dribble_events || c.flip_reset_events || c.double_tap_events ||
           c.double_tap_goals || c.musty_flick_events || c.mechanical_goals ||
           c.air_steps || c.spin_without_touch_steps || c.total_agent_steps ||
           c.total_goals;
}

bool counters_zero(const MechanicEventCounters& c) {
    return !counters_any_nonzero(c);
}

bool counters_equal(const MechanicEventCounters& a, const MechanicEventCounters& b) {
    return a.air_dribble_events == b.air_dribble_events &&
           a.flip_reset_events == b.flip_reset_events &&
           a.double_tap_events == b.double_tap_events &&
           a.double_tap_goals == b.double_tap_goals &&
           a.musty_flick_events == b.musty_flick_events &&
           a.mechanical_goals == b.mechanical_goals &&
           a.air_steps == b.air_steps &&
           a.spin_without_touch_steps == b.spin_without_touch_steps &&
           a.total_agent_steps == b.total_agent_steps &&
           a.total_goals == b.total_goals;
}

bool counters_monotonic(const MechanicEventCounters& prev, const MechanicEventCounters& cur) {
    return cur.air_dribble_events >= prev.air_dribble_events &&
           cur.flip_reset_events >= prev.flip_reset_events &&
           cur.double_tap_events >= prev.double_tap_events &&
           cur.double_tap_goals >= prev.double_tap_goals &&
           cur.musty_flick_events >= prev.musty_flick_events &&
           cur.mechanical_goals >= prev.mechanical_goals &&
           cur.air_steps >= prev.air_steps &&
           cur.spin_without_touch_steps >= prev.spin_without_touch_steps &&
           cur.total_agent_steps >= prev.total_agent_steps &&
           cur.total_goals >= prev.total_goals;
}

bool env_state_all_zero(const MechanicDetectorEnvState& s) {
    return s.team_mech_window[0] == 0 && s.team_mech_window[1] == 0 &&
           s.prev_ball_vel_x == 0.0f && s.prev_ball_vel_y == 0.0f &&
           s.prev_ball_vel_z == 0.0f && s.prev_is_goal == 0;
}

bool car_state_all_zero(const MechanicDetectorCarState& s) {
    return s.air_dribble_streak == 0 && s.air_dribble_gap_ticks == 0 &&
           s.air_dribble_emitted == 0 && s.prev_has_flipped == 0 &&
           s.prev_has_double_jumped == 0 && s.prev_has_jumped == 0 &&
           s.prev_is_on_ground == 0 && s.flip_reset_cooldown_ticks == 0 &&
           s.double_tap_stage == 0 && s.double_tap_stage_timer == 0 &&
           s.double_tap_goal_timer == 0 && s.double_tap_goal_team == 0 &&
           s.double_tap_cooldown_ticks == 0 && s.musty_cooldown_ticks == 0 &&
           s.ever_touched == 0 && s.ticks_since_touch == 0;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

std::vector<float> download_floats(const float* d, std::size_t n, cudaStream_t s) {
    std::vector<float> h(n);
    if (n > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * sizeof(float),
                                             cudaMemcpyDeviceToHost, s));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

template <typename T>
std::vector<T> download_vec(const T* d, std::size_t n, cudaStream_t s) {
    std::vector<T> h(n);
    if (n > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(h.data(), d, n * sizeof(T),
                                             cudaMemcpyDeviceToHost, s));
    }
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return h;
}

int32_t* alloc_actions_const(uint32_t total_cars, int32_t value, cudaStream_t s) {
    int32_t* d = nullptr;
    GIGALEARN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d),
                                    static_cast<std::size_t>(total_cars) * sizeof(int32_t)));
    std::vector<int32_t> h(total_cars, value);
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(d, h.data(), h.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, s));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    return d;
}

// ----------------------------------------------------------------------------
// Synthetic detector rig: small fixed buffers + direct raw kernel launcher.
// step(tick_skip) uploads host arrays, runs the detector kernel, then clears
// the host per-step event arrays (delta_touches/delta_goals/is_goal/team).
// ----------------------------------------------------------------------------
class SyntheticRig {
public:
    SyntheticRig(uint32_t num_envs_, uint32_t cars_per_env_)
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
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_env_state.data(), 0,
                                             d_env_state.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_car_state.data(), 0,
                                             d_car_state.bytes(), s));
        GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_counters.data(), 0,
                                             d_counters.bytes(), s));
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

    void touch_all(uint32_t n = 1u) {
        for (std::size_t i = 0; i < total_cars; ++i) delta_touches[i] = n;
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

    void step(uint32_t tick_skip) {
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
        launch_update_mechanic_detectors_raw(
            ball, cars, arena,
            d_delta_touches.data(), d_delta_goals.data(),
            d_prev_vx.data(), d_prev_vy.data(), d_prev_vz.data(),
            view, d_counters.data(),
            num_envs, cars_per_env, tick_skip, s);
        clear_step_events();
    }

    void reset_masked_state(const std::vector<uint8_t>& host_mask) {
        cudaStream_t s = stream_.get();
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            d_mask.data(), host_mask.data(), host_mask.size() * sizeof(uint8_t),
            cudaMemcpyHostToDevice, s));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
        MechanicDetectorStateView view{d_env_state.data(), d_car_state.data()};
        launch_reset_mechanic_detector_state_masked(
            d_mask.data(), view, num_envs, cars_per_env, s);
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    MechanicEventCounters read_counters() const {
        MechanicEventCounters out{};
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            &out, d_counters.data(), sizeof(out), cudaMemcpyDeviceToHost, stream_.get()));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
        return out;
    }

    std::vector<MechanicDetectorEnvState> read_env_states() const {
        return download_vec(d_env_state.data(), num_envs, stream_.get());
    }

    std::vector<MechanicDetectorCarState> read_car_states() const {
        return download_vec(d_car_state.data(), total_cars, stream_.get());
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
};

// ----------------------------------------------------------------------------
void test_air_dribble() {
    // 2 touches -> 0; 3rd consecutive airborne touch -> 1; 4th extra -> still 1.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int i = 0; i < 2; ++i) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(8);
            T_CHECK(rig.read_counters().air_dribble_events == 0);
        }
        rig.delta_touches[rig.ci(0, 0)] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 1);
        rig.delta_touches[rig.ci(0, 0)] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 1);
    }
    // Ground contact resets streak: 2 air touches -> ground -> 2 air touches -> 0.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 0);
        // grounded touch resets
        rig.set_car_airborne(0, 0, false);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 0);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 1);
    }
    // Timeout gap > 1.25 s resets streak; 3 spaced touches never emit.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int i = 0; i < 3; ++i) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(200);
            T_CHECK(rig.read_counters().air_dribble_events == 0);
        }
    }
    // Ball below min height never qualifies.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 200.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int i = 0; i < 4; ++i) {
            rig.delta_touches[rig.ci(0, 0)] = 1;
            rig.step(8);
        }
        T_CHECK(rig.read_counters().air_dribble_events == 0);
    }
    // Masked state reset clears streak but preserves aggregate counters.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 0);
        rig.reset_masked_state({1});
        rig.delta_touches[rig.ci(0, 0)] = 1; rig.step(8);
        T_CHECK(rig.read_counters().air_dribble_events == 0);
    }
}

void test_flip_reset() {
    // Positive: used flip in air -> flags restored on airborne ball touch.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1; rig.has_double_jumped[i] = 0;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0; rig.has_double_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 1);

        // Cooldown blocks immediate re-trigger; recovery after cooldown.
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);  // used flags registered, cooldown 52
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);  // cooldown 44 -> blocked
        T_CHECK(rig.read_counters().flip_reset_events == 1);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(60);  // cooldown expires, used flags registered
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 2);
    }
    // Negative: flags NOT restored (has_flipped stays 1).
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.delta_touches[i] = 1;  // still has_flipped=1
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
    // Negative: plain jump touch (has_jumped stays 1, no flip used).
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_jumped[i] = 1;
        rig.step(8);
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
    // Negative: grounded restoration (car on ground z=17) must not count.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.set_car_airborne(0, 0, false);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
    // Negative: ball below min height.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.set_ball(0, 0.0f, 0.0f, 100.0f);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
    // Negative: no touch.
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.has_flipped[i] = 1; rig.has_jumped[i] = 1;
        rig.step(8);
        rig.has_flipped[i] = 0; rig.has_jumped[i] = 0;
        rig.step(8);
        T_CHECK(rig.read_counters().flip_reset_events == 0);
    }
}

void test_double_tap() {
    // Positive: aerial touch -> backboard -> second aerial touch -> event -> goal.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 1000.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1;
        rig.step(40);
        T_CHECK(rig.read_counters().double_tap_events == 0);

        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 800.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 1000.0f, 0.0f);
        rig.step(40);
        T_CHECK(rig.read_counters().double_tap_events == 0);

        rig.set_ball(0, 0.0f, 3500.0f, 900.0f, 0.0f, -300.0f, 0.0f);
        rig.set_prev_ball_vel(0, 0.0f, 800.0f, 0.0f);
        rig.delta_touches[i] = 1;
        rig.step(40);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.double_tap_events == 1);
        T_CHECK(c.double_tap_goals == 0);
        T_CHECK(c.total_goals == 0);
        T_CHECK(c.mechanical_goals == 0);

        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.set_ball(0, 0.0f, 100.0f, 100.0f, 0.0f, 0.0f, 0.0f);
        rig.step(40);
        c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.double_tap_goals == 1);
        T_CHECK(c.mechanical_goals == 1);

        // Goal flag held high next step: no duplicate goal.
        rig.is_goal[0] = 1;
        rig.scoring_team[0] = 0;
        rig.step(40);
        c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.double_tap_goals == 1);
        T_CHECK(c.mechanical_goals == 1);
    }
    // Negative: no backboard contact between aerial touches.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.set_ball(0, 0.0f, 1000.0f, 900.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.delta_touches[i] = 1; rig.step(40);
        T_CHECK(rig.read_counters().double_tap_events == 0);
    }
    // Negative: second aerial touch after 3.0 s window expiry.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(120);  // stage1, timer 360
        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 500.0f, 0.0f);
        rig.step(120);  // timer 240, backboard -> stage2
        rig.step(120);  // timer 120
        rig.step(120);  // timer 0 -> stage0
        rig.set_ball(0, 0.0f, 3000.0f, 900.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(120);
        T_CHECK(rig.read_counters().double_tap_events == 0);
    }
    // Negative: second touch grounded.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 500.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 500.0f, 0.0f);
        rig.step(40);
        rig.set_car_airborne(0, 0, false);
        rig.set_ball(0, 0.0f, 3500.0f, 900.0f, 0.0f, 0.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        T_CHECK(rig.read_counters().double_tap_events == 0);
    }
    // Negative: follow-up goal after 2.0 s window (or by wrong team).
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 1000.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 800.0f, 0.0f);
        rig.step(40);
        rig.set_ball(0, 0.0f, 3500.0f, 900.0f, 0.0f, -300.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        T_CHECK(rig.read_counters().double_tap_events == 1);
        rig.step(120);  // goal timer 120
        rig.step(120);  // goal timer 0
        rig.is_goal[0] = 1; rig.scoring_team[0] = 0;
        rig.step(40);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.double_tap_goals == 0);
        T_CHECK(c.mechanical_goals == 1);  // within 5 s mech window
    }
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_ball(0, 0.0f, 0.0f, 800.0f, 0.0f, 1000.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.set_ball(0, 0.0f, 4600.0f, 900.0f, 0.0f, 800.0f, 0.0f);
        rig.step(40);
        rig.set_ball(0, 0.0f, 3500.0f, 900.0f, 0.0f, -300.0f, 0.0f);
        rig.delta_touches[i] = 1; rig.step(40);
        rig.is_goal[0] = 1; rig.scoring_team[0] = 1;  // wrong team
        rig.step(40);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.double_tap_events == 1);
        T_CHECK(c.double_tap_goals == 0);
        T_CHECK(c.mechanical_goals == 0);
    }
}

void test_musty_flick() {
    float qw_t = 0.0f, qx_t = 0.0f, qy_t = 0.0f, qz_t = 0.0f;
    SyntheticRig::quat_tilt_x(110.0f, qw_t, qx_t, qy_t, qz_t);

    // Positive: inverted car, hood-distance touch, large upward ball delta.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 1;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 1);

        // Cooldown blocks immediate repeat.
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 1);

        // After cooldown expires (dt=120 > 82 remaining) it can fire again.
        rig.delta_touches[i] = 1;
        rig.step(120);
        T_CHECK(rig.read_counters().musty_flick_events == 2);
    }
    // Negative: upright orientation fails inversion test.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 350.0f, 0.0f, 0.0f, 900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.has_flipped[i] = 1;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
    // Negative: velocity delta below threshold.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 300.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 1;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
    // Negative: large delta but downward (wrong direction for over/behind).
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, -900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 1;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
    // Negative: ball too far, no touch, or no flip.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 400.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 1;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 1;
        rig.step(8);  // no touch
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 100.0f, 0.0f, 380.0f, 0.0f, 0.0f, 900.0f);
        rig.set_prev_ball_vel(0, 0.0f, 0.0f, 0.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.car_px[i] = 0.0f;
        rig.qw[i] = qw_t; rig.qx[i] = qx_t; rig.qy[i] = qy_t; rig.qz[i] = qz_t;
        rig.has_flipped[i] = 0; rig.is_flipping[i] = 0;
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().musty_flick_events == 0);
    }
}

void test_air_time_and_spin() {
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 1000.0f);
        rig.set_car_airborne(0, 0, false);
        rig.set_car_airborne(0, 1, true, 300.0f);
        rig.step(8);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.air_steps == 1);
        T_CHECK(c.total_agent_steps == 2);
        T_CHECK(c.spin_without_touch_steps == 0);

        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.set_car_airborne(0, 1, true, 300.0f);
        rig.step(8);
        c = rig.read_counters();
        T_CHECK(c.air_steps == 3);
        T_CHECK(c.total_agent_steps == 4);
    }
    {
        SyntheticRig rig(1, 2);
        rig.set_ball(0, 0.0f, 0.0f, 1000.0f);
        const std::size_t i = rig.ci(0, 0);
        rig.set_car_airborne(0, 0, true, 300.0f);
        rig.avx[i] = 4.0f;  // |ang_vel| = 4.0 >= 2.5, never touched => counts
        rig.step(8);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // Touch resets 1.0 s grace period: not counted this step.
        rig.delta_touches[i] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // 8 ticks since touch <= 120 => still grace.
        rig.step(8);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 1);

        // Additional 120 ticks => 128 > 120 => counted.
        rig.step(120);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 2);

        // Below angular velocity threshold.
        rig.avx[i] = 2.0f;
        rig.step(120);
        T_CHECK(rig.read_counters().spin_without_touch_steps == 2);

        // Grounded fast spinner not counted.
        rig.avx[i] = 4.0f;
        rig.set_car_airborne(0, 0, false);
        rig.step(120);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.spin_without_touch_steps == 2);
        T_CHECK(c.air_steps == 5);          // steps 1..5 airborne
        T_CHECK(c.total_agent_steps == 12); // 6 steps * 2 cars
    }
}

void test_mechanical_goals() {
    // Positive: air dribble streak -> goal by same team.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[i] = 1;
            rig.step(8);
        }
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.air_dribble_events == 1);
        T_CHECK(c.total_goals == 0);
        T_CHECK(c.mechanical_goals == 0);
        rig.is_goal[0] = 1; rig.scoring_team[0] = 0;
        rig.step(8);
        c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.mechanical_goals == 1);
    }
    // Negative: plain goal without mechanical event.
    {
        SyntheticRig rig(1, 2);
        rig.is_goal[0] = 1; rig.scoring_team[0] = 0;
        rig.step(8);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.mechanical_goals == 0);
        rig.is_goal[0] = 1; rig.scoring_team[0] = 0;  // held high -> no dup
        rig.step(8);
        c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
    }
    // Negative: mechanical event by opposing team doesn't count.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[i] = 1;
            rig.step(8);
        }
        rig.is_goal[0] = 1; rig.scoring_team[0] = 1;
        rig.step(8);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.air_dribble_events == 1);
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.mechanical_goals == 0);
    }
    // Negative: 5 s mechanical-goal window expires.
    {
        SyntheticRig rig(1, 2);
        const std::size_t i = rig.ci(0, 0);
        rig.set_ball(0, 0.0f, 0.0f, 500.0f);
        rig.set_car_airborne(0, 0, true, 300.0f);
        for (int s = 0; s < 3; ++s) {
            rig.delta_touches[i] = 1;
            rig.step(120);  // gaps 120 <= 150 keep the air-dribble streak
        }
        T_CHECK(rig.read_counters().air_dribble_events == 1);
        for (int s = 0; s < 5; ++s) {
            rig.step(120);  // 600 ticks total => window reaches 0
        }
        rig.is_goal[0] = 1; rig.scoring_team[0] = 0;
        rig.step(120);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.total_goals == 1);
        T_CHECK(c.mechanical_goals == 0);
    }
    // delta_goals fallback signal.
    {
        SyntheticRig rig(1, 2);
        rig.delta_goals[rig.ci(0, 0)] = 1;
        rig.step(8);
        T_CHECK(rig.read_counters().total_goals == 1);
    }
}

void test_aggregation_determinism_and_masked_state() {
    // 1000 envs, deterministic integer aggregation.
    {
        SyntheticRig rig(1000, 2);
        for (uint32_t e = 0; e < rig.num_envs; ++e) {
            rig.set_ball(e, 0.0f, 0.0f, 500.0f);
            for (uint32_t c = 0; c < rig.cars_per_env; ++c) {
                rig.set_car_airborne(e, c, true, 300.0f);
            }
        }
        for (int s = 0; s < 3; ++s) {
            rig.touch_all(1);
            rig.step(8);
        }
        MechanicEventCounters c1 = rig.read_counters();
        T_CHECK(c1.air_dribble_events == 2000);
        T_CHECK(c1.air_steps == 6000);
        T_CHECK(c1.total_agent_steps == 6000);
        T_CHECK(c1.double_tap_events == 0);
        T_CHECK(c1.flip_reset_events == 0);
        T_CHECK(c1.musty_flick_events == 0);
        T_CHECK(c1.total_goals == 0);

        // Re-run identical script -> bit-identical counters.
        rig.reset_all();
        for (uint32_t e = 0; e < rig.num_envs; ++e) {
            rig.set_ball(e, 0.0f, 0.0f, 500.0f);
            for (uint32_t c = 0; c < rig.cars_per_env; ++c) {
                rig.set_car_airborne(e, c, true, 300.0f);
            }
        }
        for (int s = 0; s < 3; ++s) {
            rig.touch_all(1);
            rig.step(8);
        }
        MechanicEventCounters c2 = rig.read_counters();
        T_CHECK(counters_equal(c1, c2));
    }
    // Masked state reset: env0 reset, env1 preserved; aggregate counters preserved.
    {
        SyntheticRig rig(2, 2);
        for (uint32_t e = 0; e < 2; ++e) {
            rig.set_ball(e, 0.0f, 0.0f, 500.0f);
            for (uint32_t c = 0; c < 2; ++c) rig.set_car_airborne(e, c, true, 300.0f);
        }
        rig.touch_all(1);
        rig.step(8);
        MechanicEventCounters c = rig.read_counters();
        T_CHECK(c.total_agent_steps == 4);
        T_CHECK(c.air_dribble_events == 0);
        auto car_states_before = rig.read_car_states();
        for (uint32_t e = 0; e < 2; ++e) {
            for (uint32_t cc = 0; cc < 2; ++cc) {
                T_CHECK(car_states_before[rig.ci(e, cc)].air_dribble_streak == 1);
            }
        }

        rig.reset_masked_state({1, 0});
        c = rig.read_counters();
        T_CHECK(c.total_agent_steps == 4);  // aggregate counters untouched
        auto env_states_after = rig.read_env_states();
        auto car_states_after = rig.read_car_states();
        T_CHECK(env_state_all_zero(env_states_after[0]));
        T_CHECK(env_state_all_zero(env_states_after[1]));
        for (uint32_t cc = 0; cc < 2; ++cc) {
            T_CHECK(car_state_all_zero(car_states_after[rig.ci(0, cc)]));
            T_CHECK(car_states_after[rig.ci(1, cc)].air_dribble_streak == 1);
        }

        // Env1's 2 cars reach streak 3 => 2 events; env0 restarts at 2 touches => 0.
        for (int s = 0; s < 2; ++s) {
            rig.touch_all(1);
            rig.step(8);
        }
        c = rig.read_counters();
        T_CHECK(c.air_dribble_events == 2);
        T_CHECK(c.total_agent_steps == 4 + 2 * 4);
    }
}

// ----------------------------------------------------------------------------
void check_gpu_env_finite(GpuEnvSet& env, const char* label) {
    const auto rewards = download_floats(env.rewards(), env.total_cars(), env.stream());
    if (!all_finite(rewards)) {
        std::cerr << label << ": non-finite reward\n";
        ++g_failures;
    }
    const std::size_t obs_n =
        static_cast<std::size_t>(env.total_cars()) * env.obs_dim();
    const auto obs = download_floats(env.obs(), obs_n, env.stream());
    if (!all_finite(obs)) {
        std::cerr << label << ": non-finite obs\n";
        ++g_failures;
    }
}

void test_env_set_integration() {
    // Basic APIs, monotonic counters, total_agent_steps exactness, reset paths.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 8;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 8;
        cfg.seed = 777ULL;
        cfg.state_setter_mode = StateSetterMode::AerialState;
        GpuEnvSet env(cfg);
        const GpuEnvSet& cenv = env;
        T_CHECK(env.d_mechanic_counters() != nullptr);
        T_CHECK(cenv.d_mechanic_counters() != nullptr);
        T_CHECK(cenv.d_mechanic_env_state() != nullptr);
        T_CHECK(cenv.d_mechanic_car_state() != nullptr);

        MechanicEventCounters zero{};
        cenv.read_mechanic_counters(zero);
        T_CHECK(counters_zero(zero));

        int32_t* d_actions = alloc_actions_const(env.total_cars(), 0, env.stream());
        MechanicEventCounters prev{};
        const uint64_t cars = env.total_cars();
        for (uint64_t step = 1; step <= 6; ++step) {
            env.step(d_actions, 8);
            MechanicEventCounters cur{};
            cenv.read_mechanic_counters(cur);
            T_CHECK(cur.total_agent_steps == cars * step);
            T_CHECK(cur.air_steps <= cur.total_agent_steps);
            T_CHECK(cur.spin_without_touch_steps <= cur.air_steps);
            T_CHECK(cur.mechanical_goals <= cur.total_goals);
            T_CHECK(cur.double_tap_goals <= cur.double_tap_events);
            T_CHECK(counters_monotonic(prev, cur));
            prev = cur;
        }
        // AerialState spawns cars in the air => some air steps expected.
        T_CHECK(prev.air_steps > 0);
        check_gpu_env_finite(env, "integration_basic");

        // reset_mechanic_counters() zeroes aggregate asynchronously; state goes on.
        env.reset_mechanic_counters();
        MechanicEventCounters cleared{};
        cenv.read_mechanic_counters(cleared);
        T_CHECK(counters_zero(cleared));
        env.step(d_actions, 8);
        cenv.read_mechanic_counters(cleared);
        T_CHECK(cleared.total_agent_steps == cars);

        // reset_masked(nullptr) uses reset_mask_; verify aggregate preserved and
        // all per-env/car detector state zero after mask=1 for every env.
        MechanicEventCounters before_mask{};
        cenv.read_mechanic_counters(before_mask);
        std::vector<uint8_t> mask_all(env.num_envs(), 1);
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            env.reset_mask(), mask_all.data(), mask_all.size(), cudaMemcpyHostToDevice,
            env.stream()));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        env.reset_masked(nullptr);
        MechanicEventCounters after_mask{};
        cenv.read_mechanic_counters(after_mask);
        T_CHECK(counters_equal(before_mask, after_mask));
        auto env_states = download_vec(
            cenv.d_mechanic_env_state(), env.num_envs(), env.stream());
        auto car_states = download_vec(
            cenv.d_mechanic_car_state(), env.total_cars(), env.stream());
        for (const auto& s : env_states) T_CHECK(env_state_all_zero(s));
        for (const auto& s : car_states) T_CHECK(car_state_all_zero(s));
        env.step(d_actions, 8);
        cenv.read_mechanic_counters(after_mask);
        T_CHECK(after_mask.total_agent_steps == before_mask.total_agent_steps + cars);

        // reset_masked(explicit d_mask) preserves aggregate counters too.
        std::vector<uint8_t> alt_mask(env.num_envs(), 0);
        uint8_t* d_mask = nullptr;
        GIGALEARN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_mask), alt_mask.size()));
        for (uint32_t e = 0; e < env.num_envs(); ++e) alt_mask[e] = static_cast<uint8_t>(e & 1u);
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(d_mask, alt_mask.data(), alt_mask.size(),
                                             cudaMemcpyHostToDevice, env.stream()));
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(env.stream()));
        MechanicEventCounters before_alt{};
        cenv.read_mechanic_counters(before_alt);
        env.reset_masked(d_mask);
        MechanicEventCounters after_alt{};
        cenv.read_mechanic_counters(after_alt);
        T_CHECK(counters_equal(before_alt, after_alt));
        GIGALEARN_CUDA_CHECK(cudaFree(d_mask));

        // reset() clears BOTH per-env detector state and aggregate counters.
        env.reset();
        MechanicEventCounters after_reset{};
        cenv.read_mechanic_counters(after_reset);
        T_CHECK(counters_zero(after_reset));
        env_states = download_vec(
            cenv.d_mechanic_env_state(), env.num_envs(), env.stream());
        car_states = download_vec(
            cenv.d_mechanic_car_state(), env.total_cars(), env.stream());
        for (const auto& s : env_states) T_CHECK(env_state_all_zero(s));
        for (const auto& s : car_states) T_CHECK(car_state_all_zero(s));

        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }

    // Move assignment: new detector buffers survive and work; old freed.
    {
        GpuEnvSetConfig cfg{};
        cfg.num_envs = 4;
        cfg.cars_per_env = 2;
        cfg.default_tick_skip = 4;
        cfg.seed = 99ULL;
        GpuEnvSet a(cfg);
        cfg.seed = 100ULL;
        GpuEnvSet b(cfg);
        a = std::move(b);
        T_CHECK(a.d_mechanic_counters() != nullptr);
        int32_t* d_actions = alloc_actions_const(a.total_cars(), 0, a.stream());
        a.step(d_actions, 4);
        MechanicEventCounters c{};
        a.read_mechanic_counters(c);
        T_CHECK(c.total_agent_steps == a.total_cars());
        GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
    }
}

void test_eager_vs_cuda_graph_parity() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 16;
    cfg.cars_per_env = 2;
    cfg.default_tick_skip = 4;
    cfg.seed = 4242ULL;
    cfg.state_setter_mode = StateSetterMode::KickoffState;

    GpuEnvSet eager(cfg);
    GpuEnvSet graphed(cfg);

    const uint32_t total_cars = eager.total_cars();
    std::vector<int32_t> h_actions(total_cars);
    for (uint32_t i = 0; i < total_cars; ++i) {
        h_actions[i] = static_cast<int32_t>((i * 7u + 3u) % 90u);
    }
    int32_t* d_actions = nullptr;
    GIGALEARN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_actions),
                                    static_cast<std::size_t>(total_cars) * sizeof(int32_t)));
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(d_actions, h_actions.data(),
                                         h_actions.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, eager.stream()));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(eager.stream()));

    const int kSteps = 16;
    for (int s = 0; s < kSteps; ++s) {
        eager.step_and_reset(d_actions, 4);
        graphed.step_and_reset_graphed(d_actions, 4);
    }
    MechanicEventCounters ce{};
    MechanicEventCounters cg{};
    eager.read_mechanic_counters(ce);
    graphed.read_mechanic_counters(cg);
    T_CHECK(counters_equal(ce, cg));
    T_CHECK(ce.total_agent_steps == total_cars * static_cast<uint64_t>(kSteps));

    const auto re = download_floats(eager.rewards(), total_cars, eager.stream());
    const auto rg = download_floats(graphed.rewards(), total_cars, graphed.stream());
    T_CHECK(all_finite(re));
    T_CHECK(all_finite(rg));
    T_CHECK(re.size() == rg.size());
    for (std::size_t i = 0; i < re.size(); ++i) {
        T_CHECK(std::fabs(re[i] - rg[i]) < 1e-4f);
    }
    const std::size_t obs_n = static_cast<std::size_t>(total_cars) * eager.obs_dim();
    const auto oe = download_floats(eager.obs(), obs_n, eager.stream());
    const auto og = download_floats(graphed.obs(), obs_n, graphed.stream());
    T_CHECK(all_finite(oe));
    T_CHECK(all_finite(og));
    T_CHECK(oe.size() == og.size());
    for (std::size_t i = 0; i < oe.size(); ++i) {
        T_CHECK(std::fabs(oe[i] - og[i]) < 1e-4f);
    }

    // reset_mechanic_counters() is host-boundary async zeroing (outside graph).
    graphed.reset_mechanic_counters();
    MechanicEventCounters zero{};
    graphed.read_mechanic_counters(zero);
    T_CHECK(counters_zero(zero));
    // Replay the already-captured graph: detector state continues, counter resets.
    graphed.step_and_reset_graphed(d_actions, 4);
    graphed.read_mechanic_counters(zero);
    T_CHECK(zero.total_agent_steps == total_cars);

    GIGALEARN_CUDA_CHECK(cudaFree(d_actions));
}

void test_1000_env_determinism_and_finite() {
    GpuEnvSetConfig cfg{};
    cfg.num_envs = 1000;
    cfg.cars_per_env = 2;
    cfg.default_tick_skip = 4;
    cfg.seed = 123456ULL;
    cfg.state_setter_mode = StateSetterMode::KickoffState;

    GpuEnvSet a(cfg);
    GpuEnvSet b(cfg);
    int32_t* da = alloc_actions_const(a.total_cars(), 0, a.stream());
    int32_t* db = alloc_actions_const(b.total_cars(), 0, b.stream());
    const int kSteps = 8;
    for (int s = 0; s < kSteps; ++s) {
        a.step(da, 4);
        b.step(db, 4);
    }
    MechanicEventCounters ca{};
    MechanicEventCounters cb{};
    a.read_mechanic_counters(ca);
    b.read_mechanic_counters(cb);
    T_CHECK(counters_equal(ca, cb));
    const uint64_t cars = a.total_cars();
    T_CHECK(ca.total_agent_steps == cars * static_cast<uint64_t>(kSteps));
    T_CHECK(ca.air_steps <= ca.total_agent_steps);
    T_CHECK(ca.spin_without_touch_steps <= ca.air_steps);
    T_CHECK(ca.mechanical_goals <= ca.total_goals);
    T_CHECK(ca.double_tap_goals <= ca.double_tap_events);
    check_gpu_env_finite(a, "1000_envs");
    check_gpu_env_finite(b, "1000_envs_b");
    GIGALEARN_CUDA_CHECK(cudaFree(da));
    GIGALEARN_CUDA_CHECK(cudaFree(db));
}

} // namespace

int run_phase5_detector_tests() {
    g_failures = 0;
    try {
        test_air_dribble();
        test_flip_reset();
        test_double_tap();
        test_musty_flick();
        test_air_time_and_spin();
        test_mechanical_goals();
        test_aggregation_determinism_and_masked_state();
        test_env_set_integration();
        test_eager_vs_cuda_graph_parity();
        test_1000_env_determinism_and_finite();
    } catch (const std::exception& e) {
        std::cerr << "phase5 detector EXCEPTION: " << e.what() << "\n";
        return g_failures + 1;
    }
    return g_failures;
}
