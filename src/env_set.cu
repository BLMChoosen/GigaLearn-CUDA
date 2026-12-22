#include "gigalearn_cuda/env_set.cuh"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace gigalearn_cuda {

namespace {

inline constexpr uint32_t kMaxPaddedTeamPlayers = 4;

[[nodiscard]] MutatorWeights validate_and_normalize_mutator_weights(MutatorWeights weights) {
    float sum = 0.0f;
    for (uint32_t i = 0; i < kNumMutators; ++i) {
        const float w = weights.weights[i];
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::invalid_argument(
                "MutatorWeights contains invalid weight at index " + std::to_string(i));
        }
        sum += w;
    }
    if (sum <= 0.0f) {
        weights.weights[0] = 1.0f;
    }
    return weights;
}

void validate_replay_bucket_weights_host(const ReplayBucketWeights& weights) {
    for (uint32_t b = 0; b < kNumReplayBuckets; ++b) {
        const float w = weights.weights[b];
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::invalid_argument(
                "ReplayBucketWeights contains invalid weight at bucket " + std::to_string(b));
        }
    }
}

void validate_state_setter_mode(StateSetterMode mode) {
    if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(StateSetterMode::HoodFlickMustyState)) {
        throw std::invalid_argument("Unsupported StateSetterMode value");
    }
}

void validate_config(const GpuEnvSetConfig& config) {
    if (config.num_envs < 1U) {
        throw std::invalid_argument("GpuEnvSetConfig::num_envs must be >= 1");
    }
    if (config.cars_per_env < 1U || config.cars_per_env > constants::MAX_CARS_PER_ENV) {
        throw std::invalid_argument("GpuEnvSetConfig::cars_per_env must be in [1, 8]");
    }
    if (config.num_envs > (std::numeric_limits<uint32_t>::max)() / config.cars_per_env) {
        throw std::invalid_argument("GpuEnvSetConfig::num_envs * cars_per_env overflows uint32_t");
    }
    if (config.default_tick_skip < 1U) {
        throw std::invalid_argument("GpuEnvSetConfig::default_tick_skip must be >= 1");
    }
    if (config.obs_config.max_players < 1U || config.obs_config.max_players > kMaxPaddedTeamPlayers) {
        throw std::invalid_argument("ObsConfig::max_players must be in [1, 4]");
    }
    validate_obs_config(config.cars_per_env, config.obs_config);
    validate_state_setter_mode(config.state_setter_mode);
    (void)validate_and_normalize_mutator_weights(config.mutator_weights);
    validate_replay_bucket_weights_host(config.replay_bucket_weights);
}

[[nodiscard]] int validate_and_select_device(const GpuEnvSetConfig& config) {
    validate_config(config);
    int device_count = 0;
    GIGALEARN_CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (config.device_id < 0 || config.device_id >= device_count) {
        throw std::invalid_argument(
            "GpuEnvSetConfig::device_id=" + std::to_string(config.device_id) +
            " out of range for device_count=" + std::to_string(device_count));
    }
    return config.device_id;
}

} // namespace

GpuEnvSet::GpuEnvSet(const GpuEnvSetConfig& config)
    : stream_(validate_and_select_device(config))
    , config_(config)
    , device_index_(config.device_id)
{
    total_cars_ = config_.num_envs * config_.cars_per_env;
    obs_dim_ = compute_obs_dim(config_.cars_per_env, config_.obs_config);

    const std::size_t total_cars_sz = static_cast<std::size_t>(total_cars_);
    obs_.allocate(total_cars_sz * static_cast<std::size_t>(obs_dim_));
    action_masks_.allocate(total_cars_sz * static_cast<std::size_t>(constants::NUM_DISCRETE_ACTIONS));
    parsed_actions_.allocate(total_cars_sz * static_cast<std::size_t>(constants::ACTION_ELEM_COUNT));
    rewards_.allocate(total_cars_sz);
    terminated_.allocate(config_.num_envs);
    truncated_.allocate(config_.num_envs);
    reset_mask_.allocate(config_.num_envs);
    rng_states_.allocate(total_cars_sz);
    event_buffers_.allocate(config_.num_envs, config_.cars_per_env);
    detector_buffers_.allocate(config_.num_envs, config_.cars_per_env);
    reward_term_telemetry_.allocate(1);

    d_mutator_weights_.allocate(kNumMutators);
    d_reward_config_.allocate(1);
    d_terminal_config_.allocate(1);

    set_mutator_weights(config_.mutator_weights);
    set_reward_config(config_.reward_config);
    set_terminal_config(config_.terminal_config);

    launch_init_rng(rng_states_.data(), total_cars_, config_.seed, stream_.get());

    sim_ctx_ = std::make_unique<rocketsim_cuda::SimContext>(
        config_.num_envs,
        config_.cars_per_env,
        stream_.get());

    if (!config_.replay_path.empty()) {
        replay_setter_ = std::make_unique<ReplayStateSetter>(
            config_.replay_path,
            config_.cars_per_env,
            stream_.get());
        replay_setter_->update_bucket_weights(config_.replay_bucket_weights, stream_.get());
    }

    reset();
}

GpuEnvSet::~GpuEnvSet() noexcept {
    if (stream_.valid()) {
        (void)cudaStreamSynchronize(stream_.get());
    }
    invalidate_cuda_graph();
}

GpuEnvSet::GpuEnvSet(GpuEnvSet&&) noexcept = default;

GpuEnvSet& GpuEnvSet::operator=(GpuEnvSet&& other) noexcept {
    if (this != &other) {
        // ADR-003: synchronize and destroy graph, GPU buffers, replay_setter_, and SimContext before releasing the old stream_.
        if (stream_.valid()) {
            (void)cudaStreamSynchronize(stream_.get());
        }
        invalidate_cuda_graph();

        d_terminal_config_.free();
        d_reward_config_.free();
        d_mutator_weights_.free();
        event_buffers_ = DeviceEventBuffers{};
        detector_buffers_.free();
        reward_term_telemetry_.free();
        rng_states_.free();
        reset_mask_.free();
        truncated_.free();
        terminated_.free();
        rewards_.free();
        parsed_actions_.free();
        action_masks_.free();
        obs_.free();
        replay_setter_.reset();
        sim_ctx_.reset();

        stream_ = std::move(other.stream_);
        config_ = std::move(other.config_);
        device_index_ = other.device_index_;
        total_cars_ = other.total_cars_;
        obs_dim_ = other.obs_dim_;

        sim_ctx_ = std::move(other.sim_ctx_);
        replay_setter_ = std::move(other.replay_setter_);
        obs_ = std::move(other.obs_);
        action_masks_ = std::move(other.action_masks_);
        parsed_actions_ = std::move(other.parsed_actions_);
        rewards_ = std::move(other.rewards_);
        terminated_ = std::move(other.terminated_);
        truncated_ = std::move(other.truncated_);
        reset_mask_ = std::move(other.reset_mask_);
        rng_states_ = std::move(other.rng_states_);
        event_buffers_ = std::move(other.event_buffers_);
        detector_buffers_ = std::move(other.detector_buffers_);
        reward_term_telemetry_ = std::move(other.reward_term_telemetry_);
        d_mutator_weights_ = std::move(other.d_mutator_weights_);
        d_reward_config_ = std::move(other.d_reward_config_);
        d_terminal_config_ = std::move(other.d_terminal_config_);

        step_graph_ = std::move(other.step_graph_);
        captured_actions_ptr_ = std::exchange(other.captured_actions_ptr_, nullptr);
        captured_tick_skip_ = std::exchange(other.captured_tick_skip_, 0U);
        captured_state_setter_ = other.captured_state_setter_;
        captured_obs_mode_ = other.captured_obs_mode_;
        captured_shuffle_padded_ = other.captured_shuffle_padded_;

        other.total_cars_ = 0;
        other.obs_dim_ = 0;
    }
    return *this;
}

void GpuEnvSet::set_state_setter_mode(StateSetterMode mode) {
    validate_state_setter_mode(mode);
    config_.state_setter_mode = mode;
}

void GpuEnvSet::set_mutator_weights(const MutatorWeights& weights) {
    const MutatorWeights normalized = validate_and_normalize_mutator_weights(weights);
    config_.mutator_weights = normalized;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_mutator_weights_.data(),
        config_.mutator_weights.weights,
        sizeof(float) * kNumMutators,
        cudaMemcpyHostToDevice,
        stream_.get()));
}

void GpuEnvSet::set_replay_bucket_weights(const ReplayBucketWeights& weights) {
    validate_replay_bucket_weights_host(weights);
    config_.replay_bucket_weights = weights;
    if (replay_setter_) {
        replay_setter_->update_bucket_weights(config_.replay_bucket_weights, stream_.get());
    }
}

void GpuEnvSet::set_reward_config(const RewardConfig& cfg) {
    config_.reward_config = cfg;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_reward_config_.data(),
        &config_.reward_config,
        sizeof(RewardConfig),
        cudaMemcpyHostToDevice,
        stream_.get()));
}

void GpuEnvSet::set_terminal_config(const TerminalConfig& cfg) {
    config_.terminal_config = cfg;
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        d_terminal_config_.data(),
        &config_.terminal_config,
        sizeof(TerminalConfig),
        cudaMemcpyHostToDevice,
        stream_.get()));
}

bool GpuEnvSet::replay_loaded() const noexcept {
    return replay_setter_ != nullptr && !replay_setter_->empty();
}

void GpuEnvSet::reset() {
    const cudaStream_t stream = stream_.get();

    sim_ctx_->ResetToDefault();

    if (config_.state_setter_mode != StateSetterMode::KickoffState) {
        const ReplayDeviceView replay_view =
            replay_setter_ ? replay_setter_->device_view() : ReplayDeviceView{};
        launch_apply_state_setter(
            *sim_ctx_,
            config_.state_setter_mode,
            config_.random_state_config,
            nullptr,
            rng_states_.data(),
            d_mutator_weights_.data(),
            replay_view,
            config_.num_envs,
            config_.cars_per_env,
            stream);
    }

    parsed_actions_.zero_async(stream);
    rewards_.zero_async(stream);
    terminated_.zero_async(stream);
    truncated_.zero_async(stream);
    reset_mask_.zero_async(stream);
    event_buffers_.zero_async(stream);
    detector_buffers_.zero_async(stream);
    reward_term_telemetry_.zero_async(stream);

    launch_snapshot_pre_step(
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetGameEventCarEvents(),
        event_buffers_.view(),
        config_.num_envs,
        config_.cars_per_env,
        stream);

    launch_build_obs(
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetArenaState(),
        parsed_actions_.data(),
        rng_states_.data(),
        obs_.data(),
        config_.num_envs,
        config_.cars_per_env,
        obs_dim_,
        config_.obs_config,
        stream);

    launch_build_action_masks(
        sim_ctx_->GetCarState(),
        action_masks_.data(),
        total_cars_,
        stream);
}

void GpuEnvSet::step(const int32_t* d_actions, uint32_t tick_skip) {
    step_core(d_actions, tick_skip, /*build_post_obs=*/true);
}

void GpuEnvSet::step_core(const int32_t* d_actions, uint32_t tick_skip, bool build_post_obs) {
    if (d_actions == nullptr) {
        throw std::invalid_argument("GpuEnvSet::step received null d_actions");
    }

    const uint32_t effective_tick_skip =
        (tick_skip == 0U) ? config_.default_tick_skip : tick_skip;
    const cudaStream_t stream = stream_.get();

    launch_gather_actions(d_actions, parsed_actions_.data(), total_cars_, stream);

    const EventCountersSoA counters = event_buffers_.view();
    launch_snapshot_pre_step(
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetGameEventCarEvents(),
        counters,
        config_.num_envs,
        config_.cars_per_env,
        stream);

    for (uint32_t t = 0; t < effective_tick_skip; ++t) {
        sim_ctx_->Step(0, parsed_actions_.data());
    }

    launch_compute_deltas_and_terminals_device(
        sim_ctx_->GetArenaState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetGameEventCarEvents(),
        counters,
        d_terminal_config_.data(),
        d_reward_config_.data(),
        config_.num_envs,
        config_.cars_per_env,
        effective_tick_skip,
        terminated_.data(),
        truncated_.data(),
        reset_mask_.data(),
        stream);

    // Detector must run BEFORE the reward kernel: the reward kernel consumes the
    // per-car step events emitted by the detector on this same step.
    launch_update_mechanic_detectors(
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetArenaState(),
        counters,
        detector_buffers_.view(),
        detector_buffers_.counters.data(),
        config_.num_envs,
        config_.cars_per_env,
        effective_tick_skip,
        stream,
        detector_buffers_.step_events.data());

    launch_compute_rewards_fused_device(
        sim_ctx_->GetArenaState(),
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        counters,
        d_reward_config_.data(),
        config_.num_envs,
        config_.cars_per_env,
        rewards_.data(),
        stream,
        detector_buffers_.step_events.data(),
        reward_term_telemetry_.data());

    if (build_post_obs) {
        launch_build_obs(
            sim_ctx_->GetBallState(),
            sim_ctx_->GetCarState(),
            sim_ctx_->GetArenaState(),
            parsed_actions_.data(),
            rng_states_.data(),
            obs_.data(),
            config_.num_envs,
            config_.cars_per_env,
            obs_dim_,
            config_.obs_config,
            stream);

        launch_build_action_masks(
            sim_ctx_->GetCarState(),
            action_masks_.data(),
            total_cars_,
            stream);
    }
}

void GpuEnvSet::reset_masked(const uint8_t* d_mask) {
    const cudaStream_t stream = stream_.get();
    const uint8_t* const mask = (d_mask != nullptr) ? d_mask : reset_mask_.data();

    sim_ctx_->ResetEnvironmentsMasked(mask);

    if (config_.state_setter_mode != StateSetterMode::KickoffState) {
        const ReplayDeviceView replay_view =
            replay_setter_ ? replay_setter_->device_view() : ReplayDeviceView{};
        launch_apply_state_setter(
            *sim_ctx_,
            config_.state_setter_mode,
            config_.random_state_config,
            mask,
            rng_states_.data(),
            d_mutator_weights_.data(),
            replay_view,
            config_.num_envs,
            config_.cars_per_env,
            stream);
    }

    launch_zero_masked_actions(
        mask,
        parsed_actions_.data(),
        config_.num_envs,
        config_.cars_per_env,
        stream);

    launch_reset_terminal_reward_state_masked(
        mask,
        sim_ctx_->GetGameEventCarEvents(),
        event_buffers_.view(),
        config_.num_envs,
        config_.cars_per_env,
        stream);

    // Reset per-env/per-car detector state for masked envs only. Aggregate
    // counters are intentionally untouched (events already counted in step_core).
    launch_reset_mechanic_detector_state_masked(
        mask,
        detector_buffers_.view(),
        config_.num_envs,
        config_.cars_per_env,
        stream);

    launch_build_obs(
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        sim_ctx_->GetArenaState(),
        parsed_actions_.data(),
        rng_states_.data(),
        obs_.data(),
        config_.num_envs,
        config_.cars_per_env,
        obs_dim_,
        config_.obs_config,
        stream);

    launch_build_action_masks(
        sim_ctx_->GetCarState(),
        action_masks_.data(),
        total_cars_,
        stream);
}

void GpuEnvSet::step_and_reset(const int32_t* d_actions, uint32_t tick_skip) {
    step(d_actions, tick_skip);
    reset_masked(nullptr);
}

void GpuEnvSet::reset_mechanic_counters() {
    const cudaStream_t stream = stream_.get();
    if (detector_buffers_.counters) {
        launch_zero_mechanic_counters(detector_buffers_.counters.data(), stream);
    }
    if (reward_term_telemetry_) {
        reward_term_telemetry_.zero_async(stream);
    }
}

void GpuEnvSet::read_mechanic_counters(MechanicEventCounters& out) const {
    if (!detector_buffers_.counters) {
        out = MechanicEventCounters{};
        return;
    }
    const cudaStream_t stream = stream_.get();
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &out,
        detector_buffers_.counters.data(),
        sizeof(MechanicEventCounters),
        cudaMemcpyDeviceToHost,
        stream));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
}

const MechanicEventCounters* GpuEnvSet::d_mechanic_counters() const noexcept {
    return detector_buffers_.counters.data();
}

const MechanicDetectorEnvState* GpuEnvSet::d_mechanic_env_state() const noexcept {
    return detector_buffers_.env_state.data();
}

const MechanicDetectorCarState* GpuEnvSet::d_mechanic_car_state() const noexcept {
    return detector_buffers_.car_state.data();
}

void GpuEnvSet::reset_reward_term_telemetry() {
    if (!reward_term_telemetry_) {
        return;
    }
    reward_term_telemetry_.zero_async(stream_.get());
}

void GpuEnvSet::read_reward_term_telemetry(RewardTermTelemetry& out) const {
    if (!reward_term_telemetry_) {
        out = RewardTermTelemetry{};
        return;
    }
    const cudaStream_t stream = stream_.get();
    GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
        &out,
        reward_term_telemetry_.data(),
        sizeof(RewardTermTelemetry),
        cudaMemcpyDeviceToHost,
        stream));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
}

RewardTermTelemetry* GpuEnvSet::d_reward_term_telemetry() noexcept {
    return reward_term_telemetry_.data();
}

const RewardTermTelemetry* GpuEnvSet::d_reward_term_telemetry() const noexcept {
    return reward_term_telemetry_.data();
}

void GpuEnvSet::invalidate_cuda_graph() noexcept {
    step_graph_.reset();
    captured_actions_ptr_ = nullptr;
    captured_tick_skip_ = 0;
    captured_state_setter_ = StateSetterMode::KickoffState;
    captured_obs_mode_ = ObsMode::DefaultObs;
    captured_shuffle_padded_ = false;
}

void GpuEnvSet::step_and_reset_graphed(const int32_t* d_actions, uint32_t tick_skip) {
    if (d_actions == nullptr) {
        throw std::invalid_argument("GpuEnvSet::step_and_reset_graphed received null d_actions");
    }

    const uint32_t effective_tick_skip =
        (tick_skip == 0U) ? config_.default_tick_skip : tick_skip;
    const bool build_post_obs =
        (config_.obs_config.mode == ObsMode::DefaultObsPadded && config_.obs_config.shuffle_padded);

    const bool key_match =
        step_graph_.valid() &&
        captured_actions_ptr_ == d_actions &&
        captured_tick_skip_ == effective_tick_skip &&
        captured_state_setter_ == config_.state_setter_mode &&
        captured_obs_mode_ == config_.obs_config.mode &&
        captured_shuffle_padded_ == config_.obs_config.shuffle_padded;

    const cudaStream_t stream = stream_.get();
    if (!key_match) {
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream));
        invalidate_cuda_graph();

        cudaGraph_t captured_graph = nullptr;
        GIGALEARN_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            step_core(d_actions, effective_tick_skip, build_post_obs);
            reset_masked(nullptr);
        } catch (...) {
            cudaGraph_t aborted_graph = nullptr;
            if (cudaStreamEndCapture(stream, &aborted_graph) == cudaSuccess &&
                aborted_graph != nullptr) {
                cudaGraphDestroy(aborted_graph);
            }
            throw;
        }
        GIGALEARN_CUDA_CHECK(cudaStreamEndCapture(stream, &captured_graph));
        step_graph_.instantiate(captured_graph);

        captured_actions_ptr_ = d_actions;
        captured_tick_skip_ = effective_tick_skip;
        captured_state_setter_ = config_.state_setter_mode;
        captured_obs_mode_ = config_.obs_config.mode;
        captured_shuffle_padded_ = config_.obs_config.shuffle_padded;
    }

    step_graph_.launch(stream);
}

} // namespace gigalearn_cuda
