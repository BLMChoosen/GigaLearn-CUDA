#pragma once

// Phase 5A W3: deterministic, device-side freestyle mechanic detectors + telemetry.
//
// Design contract:
//  - Everything runs in GPU VRAM inside a single fused-ish kernel launched on the
//    caller's stream from GpuEnvSet::step_core(). No host allocations, no host
//    syncs, no cudaMemcpy, no dynamic memory. Safe inside CUDA Graph capture.
//  - Detection granularity is ONE AGENT STEP (i.e. `tick_skip` physics ticks).
//    All timers are advanced by `tick_skip` ticks per call (120 ticks = 1 s).
//  - State buffers are fixed-address per-env / per-car POD arrays allocated once
//    by GpuEnvSet. `reset()` zeroes state + aggregate counters asynchronously;
//    `reset_masked()` zeroes per-env/per-car state only for masked envs and
//    never touches the aggregate counters.
//  - Aggregate counters are uint64_t integer sums accumulated with block-reduced
//    atomicAdd (addition is order-independent => deterministic counts).
//
// Detector definitions / thresholds (all times are in RocketSim ticks @ 120 Hz):
//
// 1) air_dribble (exact wrt provided state, agent-step granularity):
//    A "qualifying touch" is `delta_touches > 0` by a car that is airborne
//    (`is_on_ground == 0`) while the ball center is at z >= 250 UU.
//    A streak increments per qualifying touch if the gap since the previous
//    touch is <= 1.25 s (150 ticks); otherwise it restarts at 1. Streak resets
//    when the car is grounded, ball z < 250 UU, or gap > 1.25 s.
//    Emits air_dribble_events += 1 exactly when streak reaches 3; further
//    touches in the same streak do not re-emit until a reset.
//
// 2) flip_reset (flag-transition detection; exact given RocketSim flag
//    semantics, no dedicated wheel-ball contact field exists in CarStateSoA):
//    RocketSim resets has_jumped/has_double_jumped/has_flipped in
//    update_car_ground_support_soa() when >=3 wheel raycasts contact a surface
//    or the ball (wheel-ball hits count as wheel contacts in suspension.cuh).
//    We detect the observable transition:
//      airborne car (is_on_ground==0 OR car center z > 120 UU) + delta_touches>0
//      + ball z >= 250 UU
//      + previous step had a used flip/dodge/jump in air:
//          (prev_has_flipped!=0 || prev_has_double_jumped!=0 ||
//           (prev_has_jumped!=0 && prev_is_on_ground==0))
//      + current step flags are restored:
//          ((prev_has_flipped!=0 || prev_has_double_jumped!=0) &&
//            has_flipped==0 && has_double_jumped==0)
//          OR ((prev_has_jumped!=0 && prev_is_on_ground==0) &&
//            has_jumped==0 && has_flipped==0 && has_double_jumped==0)
//    A 0.5 s (60 tick) cooldown prevents multi-counting one wheel-ball event.
//    Limitation: RocketSim has no separate wheel-ball contact event; on the
//    exact tick of wheel-ball contact is_on_ground may report 1, which is why
//    car center z > 120 UU also qualifies as airborne. Ground/wall landings
//    with z below 120 UU are not counted.
//
// 3) double_tap (deterministic state machine, same car):
//    stage 0 --(aerial touch: delta_touches>0, airborne, ball z>=250)--> stage 1
//    (window 3.0 s = 360 ticks from first touch to second touch).
//    stage 1 --(backboard contact)--> stage 2.
//    Backboard contact: |ball.y| >= 4300 UU, ball.z > 650 UU (above crossbar),
//    AND (velocity toward that back wall > 50 UU/s, OR velocity toward wall
//    dropped/reversed by >100 UU/s vs pre-step snapshot, OR |ball.y| >= 4900).
//    stage 2 --(aerial touch by same car)--> double_tap_events += 1,
//    stage reset, follow-up goal timer = 2.0 s (240 ticks) tagged with car's
//    team, cooldown 0.5 s (60 ticks).
//    If an env goal is scored by that team before the follow-up timer expires,
//    double_tap_goals += 1 (once per goal; matching timers cleared).
//
// 4) musty_flick (documented heuristic):
//    Requires all of:
//      - delta_touches > 0 by the car;
//      - ball center within 220 UU of car center;
//      - car is flipping/has flipped: has_flipped != 0 OR is_flipping != 0;
//      - inverted/tilted geometry: car up.z <= 0.35 OR
//        dot(car_up, normalize(ball - car)) <= 0.25;
//      - ball velocity delta vs pre-step snapshot |v_now - v_prev| >= 550 UU/s
//        AND direction over/behind car: delta_v.z >= 150 UU/s OR
//        dot(delta_v, car_forward) <= -150 UU/s;
//      - 0.75 s (90 tick) cooldown to avoid multi-counting one flick.
//
// 5) air_time_pct: each env window step adds cars_per_env to total_agent_steps
//    and +1 to air_steps per car with is_on_ground == 0.
//
// 6) spin_without_touch_pct: each window step adds +1 to
//    spin_without_touch_steps per car that is airborne, has |ang_vel| >= 2.5
//    rad/s, and has had no ball touch in the last 1.0 s (120 ticks). A car
//    that has never touched since reset counts immediately; a touch resets a
//    1.0 s grace period.
//
// 7) mechanical_goals: a goal is counted once per rising edge of
//    arena.is_goal (or per positive delta_goals if is_goal is unavailable).
//    total_goals += 1 for every goal. mechanical_goals += 1 if the scoring team
//    emitted any mechanical event (air_dribble, flip_reset, double_tap or
//    musty_flick) within the trailing 5.0 s (600 ticks) window (same step
//    included).
//
// All constants below are the single source of truth for tests and docs.

#include "gigalearn_cuda/common.cuh"
#include "gigalearn_cuda/terminal_reward.cuh"

#include <cstdint>

namespace gigalearn_cuda {

// Aggregated device counters since the last reset_mechanic_counters().
// Mirrored to host via GpuEnvSet::read_mechanic_counters() only at update boundaries.
struct MechanicEventCounters {
    uint64_t air_dribble_events = 0;        // >=3 consecutive airborne touches by same car
    uint64_t flip_reset_events = 0;         // airborne ball touch restoring flip/dodge
    uint64_t double_tap_events = 0;         // aerial touch -> backboard -> second aerial touch
    uint64_t double_tap_goals = 0;          // double_tap_events followed by a goal
    uint64_t musty_flick_events = 0;        // inverted/hood flick with large ball velocity delta
    uint64_t mechanical_goals = 0;          // goals preceded by any mechanical event in window
    uint64_t air_steps = 0;                 // agent-steps with car airborne
    uint64_t spin_without_touch_steps = 0;  // airborne spinning steps without recent touch
    uint64_t total_agent_steps = 0;         // agent-steps observed by detectors
    uint64_t total_goals = 0;               // goals observed by detectors
};

// Per-car, per-step event flags emitted by the detector kernel (Phase 5C).
// Fixed buffer [num_envs * cars_per_env]. When a non-null d_step_events pointer is
// supplied to the detector launcher, every active car's entry is overwritten on
// every call (no stale flags).
struct MechanicStepEvents {
    uint8_t air_dribble_event = 0;        // existing detector event (0/1)
    uint8_t flip_reset_event = 0;         // 0/1
    uint8_t double_tap_event = 0;         // 0/1
    uint8_t double_tap_goal_event = 0;    // 0/1
    uint8_t musty_event = 0;              // 0/1
    uint8_t mechanical_goal_event = 0;    // 0/1 (scoring-team cars on a mechanical goal)
    uint8_t air_time_step = 0;            // 0/1 gated: airborne && ball_z >= 250 && dist(car,ball) <= 450
    uint8_t spin_without_touch_step = 0;  // 0/1 (same condition as spin_without_touch_pct)
};

static_assert(sizeof(MechanicStepEvents) == 8,
              "MechanicStepEvents must stay a compact 8-byte POD payload");

namespace mechanic_detector {

inline constexpr uint32_t kTicksPerSecond = 120;
inline constexpr uint32_t kNumCounterFields = 10;

// --- air_dribble ---
inline constexpr float kAirMinHeight = 250.0f;
inline constexpr uint32_t kAirDribbleMinTouches = 3;
inline constexpr float kAirDribbleMaxGapSeconds = 1.25f;
inline constexpr uint32_t kAirDribbleMaxGapTicks = 150;  // 1.25 s

// --- flip_reset ---
inline constexpr float kFlipResetMinBallHeight = 250.0f;
inline constexpr float kFlipResetMinCarAltitude = 120.0f;
inline constexpr float kFlipResetCooldownSeconds = 0.5f;
inline constexpr uint32_t kFlipResetCooldownTicks = 60;  // 0.5 s

// --- double_tap ---
inline constexpr float kDoubleTapMinBallHeight = 250.0f;
inline constexpr float kBackboardMinAbsY = 4300.0f;
inline constexpr float kBackboardMinZ = 650.0f;
inline constexpr float kBackboardHardAbsY = 4900.0f;
inline constexpr float kDoubleTapWindowSeconds = 3.0f;
inline constexpr uint32_t kDoubleTapWindowTicks = 360;        // 3.0 s
inline constexpr float kDoubleTapGoalWindowSeconds = 2.0f;
inline constexpr uint32_t kDoubleTapGoalWindowTicks = 240;   // 2.0 s
inline constexpr float kDoubleTapCooldownSeconds = 0.5f;
inline constexpr uint32_t kDoubleTapCooldownTicks = 60;      // 0.5 s

// --- musty_flick (heuristic) ---
inline constexpr float kMustyMaxBallDistance = 220.0f;
inline constexpr float kMustyMinBallSpeedDelta = 550.0f;
inline constexpr float kMustyMinUpwardDelta = 150.0f;
inline constexpr float kMustyMaxCarUpZ = 0.35f;
inline constexpr float kMustyMaxUpDotBall = 0.25f;
inline constexpr float kMustyCooldownSeconds = 0.75f;
inline constexpr uint32_t kMustyCooldownTicks = 90;          // 0.75 s

// --- spin_without_touch ---
inline constexpr float kSpinMinAngVel = 2.5f;  // rad/s, |ang_vel| magnitude
inline constexpr float kSpinTouchGraceSeconds = 1.0f;
inline constexpr uint32_t kSpinTouchGraceTicks = 120;  // 1.0 s

// --- mechanical_goals ---
inline constexpr float kMechanicalGoalWindowSeconds = 5.0f;
inline constexpr uint32_t kMechanicalGoalWindowTicks = 600;  // 5.0 s

// --- air_time reward gate (Phase 5C) ---
inline constexpr float kAirTimeMinBallHeight = 250.0f;
inline constexpr float kAirTimeMaxBallDist = 450.0f;

static_assert(kAirDribbleMinTouches == 3, "documented air dribble threshold");
static_assert(kDoubleTapWindowTicks >= kDoubleTapGoalWindowTicks,
              "double tap window must cover follow-up goal window");

} // namespace mechanic_detector

// Per-environment detector state (POD, zero-initialized valid).
struct MechanicDetectorEnvState {
    // Trailing mechanical-event window per team (0 = blue, 1 = orange), in ticks.
    uint32_t team_mech_window[2];
    // Pre-step ball velocity fallback when EventCountersSoA prev_ball_vel is null.
    float prev_ball_vel_x;
    float prev_ball_vel_y;
    float prev_ball_vel_z;
    // Rising-edge latch for arena.is_goal.
    uint32_t prev_is_goal;
};

// Per-car detector state (POD, zero-initialized valid).
struct MechanicDetectorCarState {
    // air_dribble
    uint32_t air_dribble_streak;
    uint32_t air_dribble_gap_ticks;
    uint32_t air_dribble_emitted;

    // flip_reset: previous-step jump/flip flags + cooldown.
    uint8_t prev_has_flipped;
    uint8_t prev_has_double_jumped;
    uint8_t prev_has_jumped;
    uint8_t prev_is_on_ground;
    uint32_t flip_reset_cooldown_ticks;

    // double_tap state machine + follow-up goal window.
    uint32_t double_tap_stage;        // 0 = none, 1 = aerial touch, 2 = backboard seen
    uint32_t double_tap_stage_timer;  // remaining ticks in stage window
    uint32_t double_tap_goal_timer;   // remaining ticks after a double tap for goal credit
    uint32_t double_tap_goal_team;    // 0 or 1
    uint32_t double_tap_cooldown_ticks;

    // musty_flick cooldown.
    uint32_t musty_cooldown_ticks;

    // spin_without_touch touch-grace state.
    uint32_t ever_touched;
    uint32_t ticks_since_touch;
};

// Non-owning device view of the detector state buffers.
struct MechanicDetectorStateView {
    MechanicDetectorEnvState* env_state = nullptr;  // [num_envs]
    MechanicDetectorCarState* car_state = nullptr;  // [num_envs * cars_per_env]
};

// RAII owner for fixed-address detector state + aggregate counters.
struct MechanicDetectorBuffers {
    DeviceBuffer<MechanicDetectorEnvState> env_state;
    DeviceBuffer<MechanicDetectorCarState> car_state;
    DeviceBuffer<MechanicEventCounters> counters;
    DeviceBuffer<MechanicStepEvents> step_events;

    void allocate(uint32_t num_envs, uint32_t cars_per_env) {
        env_state.allocate(static_cast<std::size_t>(num_envs));
        car_state.allocate(
            static_cast<std::size_t>(num_envs) * static_cast<std::size_t>(cars_per_env));
        counters.allocate(1);
        step_events.allocate(
            static_cast<std::size_t>(num_envs) * static_cast<std::size_t>(cars_per_env));
    }

    void zero_async(cudaStream_t stream) {
        env_state.zero_async(stream);
        car_state.zero_async(stream);
        counters.zero_async(stream);
        step_events.zero_async(stream);
    }

    void free() noexcept {
        env_state.free();
        car_state.free();
        counters.free();
        step_events.free();
    }

    [[nodiscard]] MechanicDetectorStateView view() noexcept {
        MechanicDetectorStateView out{};
        out.env_state = env_state.data();
        out.car_state = car_state.data();
        return out;
    }
};

// Zeros all per-env/per-car detector state on `stream` (no host sync).
void launch_reset_mechanic_detector_state(
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

// Zeros detector state only for envs with d_mask[e] != 0 (no host sync).
// Aggregate counters are NOT touched.
void launch_reset_mechanic_detector_state_masked(
    const uint8_t* d_mask,
    MechanicDetectorStateView state,
    uint32_t num_envs,
    uint32_t cars_per_env,
    cudaStream_t stream);

// Asynchronously zeroes the aggregate MechanicEventCounters buffer on `stream`.
void launch_zero_mechanic_counters(
    MechanicEventCounters* d_counters,
    cudaStream_t stream);

// Raw detector update entry point (explicit per-step delta / pre-step ball velocity
// arrays). Convenient for deterministic synthetic tests.
//  - d_delta_touches: [num_envs * cars_per_env], required.
//  - d_delta_goals: optional [num_envs * cars_per_env] fallback goal signal.
//  - d_prev_ball_vel_x/y/z: optional [num_envs] pre-step ball velocity; when null
//    the per-env state fallback (updated every step) is used.
//  - arena: only is_goal / scoring_team are dereferenced (null-safe).
//  - d_step_events: optional [num_envs * cars_per_env]; when non-null every active
//    car's entry is overwritten on every call (null-safe).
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
    MechanicStepEvents* d_step_events = nullptr);

// Primary entry point used by GpuEnvSet::step_core(): reads delta_touches,
// delta_goals and prev_ball_vel_* from EventCountersSoA. Must be called after
// launch_compute_deltas_and_terminals_device() so deltas are current.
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
    MechanicStepEvents* d_step_events = nullptr);

} // namespace gigalearn_cuda
