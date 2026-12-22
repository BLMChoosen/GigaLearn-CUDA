#include "gigalearn_cuda/env_set.cuh"

#include <limits>
#include <stdexcept>
#include <utility>

namespace gigalearn_cuda {

namespace {

inline constexpr uint32_t kMaxPaddedTeamPlayers = 4;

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
}

} // namespace

GpuEnvSet::GpuEnvSet(const GpuEnvSetConfig& config)
    : stream_()
    , config_(config)
{
    validate_config(config_);
    GIGALEARN_CUDA_CHECK(cudaGetDevice(&device_index_));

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

    launch_init_rng(rng_states_.data(), total_cars_, config_.seed, stream_.get());

    sim_ctx_ = std::make_unique<rocketsim_cuda::SimContext>(
        config_.num_envs,
        config_.cars_per_env,
        stream_.get());

    reset();
}

GpuEnvSet::~GpuEnvSet() noexcept {
    if (step_graph_.valid() && stream_.valid()) {
        cudaStreamSynchronize(stream_.get());
    }
    invalidate_cuda_graph();
}

GpuEnvSet::GpuEnvSet(GpuEnvSet&&) noexcept = default;

GpuEnvSet& GpuEnvSet::operator=(GpuEnvSet&& other) noexcept {
    if (this != &other) {
        // ADR-003: synchronize and destroy graph, GPU buffers, and SimContext before releasing the old stream_.
        if (step_graph_.valid() && stream_.valid()) {
            cudaStreamSynchronize(stream_.get());
        }
        invalidate_cuda_graph();

        event_buffers_ = DeviceEventBuffers{};
        rng_states_.free();
        reset_mask_.free();
        truncated_.free();
        terminated_.free();
        rewards_.free();
        parsed_actions_.free();
        action_masks_.free();
        obs_.free();
        sim_ctx_.reset();

        stream_ = std::move(other.stream_);
        config_ = other.config_;
        device_index_ = other.device_index_;
        total_cars_ = other.total_cars_;
        obs_dim_ = other.obs_dim_;

        sim_ctx_ = std::move(other.sim_ctx_);
        obs_ = std::move(other.obs_);
        action_masks_ = std::move(other.action_masks_);
        parsed_actions_ = std::move(other.parsed_actions_);
        rewards_ = std::move(other.rewards_);
        terminated_ = std::move(other.terminated_);
        truncated_ = std::move(other.truncated_);
        reset_mask_ = std::move(other.reset_mask_);
        rng_states_ = std::move(other.rng_states_);
        event_buffers_ = std::move(other.event_buffers_);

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

void GpuEnvSet::reset() {
    const cudaStream_t stream = stream_.get();

    sim_ctx_->ResetToDefault();

    if (config_.state_setter_mode != StateSetterMode::KickoffState) {
        launch_apply_state_setter(
            *sim_ctx_,
            config_.state_setter_mode,
            config_.random_state_config,
            nullptr,
            rng_states_.data(),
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

    launch_snapshot_pre_step(
        sim_ctx_->GetGameEventCarEvents(),
        event_buffers_.view(),
        total_cars_,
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
        sim_ctx_->GetGameEventCarEvents(),
        counters,
        total_cars_,
        stream);

    for (uint32_t t = 0; t < effective_tick_skip; ++t) {
        sim_ctx_->Step(0, parsed_actions_.data());
    }

    launch_compute_deltas_and_terminals(
        sim_ctx_->GetArenaState(),
        sim_ctx_->GetGameEventCarEvents(),
        counters,
        config_.terminal_config,
        config_.num_envs,
        config_.cars_per_env,
        effective_tick_skip,
        terminated_.data(),
        truncated_.data(),
        reset_mask_.data(),
        stream);

    launch_compute_rewards_fused(
        sim_ctx_->GetArenaState(),
        sim_ctx_->GetBallState(),
        sim_ctx_->GetCarState(),
        counters,
        config_.reward_config,
        config_.num_envs,
        config_.cars_per_env,
        rewards_.data(),
        stream);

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
        launch_apply_state_setter(
            *sim_ctx_,
            config_.state_setter_mode,
            config_.random_state_config,
            mask,
            rng_states_.data(),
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
