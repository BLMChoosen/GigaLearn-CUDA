#pragma once

#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/distributed.hpp"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/experience_buffer.hpp"
#include "gigalearn_cuda/policy_version_manager.hpp"
#include "gigalearn_cuda/ppo_learner.hpp"
#include "gigalearn_cuda/rocketsimvis_sender.hpp"
#include "gigalearn_cuda/torch_env_view.hpp"
#include "gigalearn_cuda/welford_stat.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace gigalearn_cuda {

struct LearnerConfig {
    GpuEnvSetConfig env_config{};
    PPOLearnerConfig ppo{};
    std::string mode = "1v1";
    int64_t total_steps = 2'000'000;
    int device_id = 0;
    uint64_t shared_seed = 42ULL;
    DistributedConfig distributed_config{};
    bool normalize_obs = false;
    float min_obs_std = 0.1f;
    float max_obs_mean_range = 3.0f;
    bool normalize_rewards = false;
    bool trunc_bootstrap = true;
    bool use_cuda_graph = false;
    PolicyVersionConfig policy_versions{};
    int32_t render_env_idx = -1;
    RocketSimVisConfig render_config{};
    double render_fps = 15.0;
    std::filesystem::path save_path{};
    std::filesystem::path resume_path{};
    // Phase 5B: BC/IL policy bundle loaded before PPO training or guard eval.
    // Mutually exclusive with resume_path (checked in the Learner constructor).
    std::filesystem::path init_policy_weights{};
    std::filesystem::path config_path{};
    std::filesystem::path metrics_path{};
    uint64_t save_interval_updates = 50;
    bool force_state_setter_mode = false;
    bool config_applied_on_init = false;
    int64_t initial_config_version = 1;
    int64_t log_interval_updates = 1;
    int64_t freeze_policy_updates = 0;
    GuardEvalConfig guard_eval{};
    // Phase 5B: deterministic guard evaluation only (no PPO updates); requires
    // guard_eval.enabled. eval_report_path optionally receives the eval JSON.
    bool eval_only = false;
    std::filesystem::path eval_report_path{};
};

struct TrainSummary {
    int64_t updates = 0;
    int64_t global_steps = 0;
    int64_t env_steps = 0;
    int64_t total_touches = 0;
    int64_t total_goals = 0;
    double sps_env = 0.0;
    double sps_train = 0.0;
    float mean_reward = 0.0f;
    float policy_loss = 0.0f;
    float value_loss = 0.0f;
    float entropy = 0.0f;
    float approx_kl = 0.0f;
    float clip_fraction = 0.0f;
    float explained_variance = 0.0f;
    double vram_allocated_mb = 0.0;
    double vram_driver_used_mb = 0.0;
    float amp_scale = 1.0f;
    int64_t amp_overflow_skips = 0;
    int64_t nan_count = 0;
    int64_t active_config_version = 1;
    float elo_rating = 1000.0f;
    float win_rate = -1.0f;
    bool has_elo = false;
    bool has_guard = false;
    float guard_winrate = 0.0f;
    double guard_freestyle_score = 0.0;
    uint32_t guard_episodes = 0;
    bool guard_eval_ran = false; // true if a guard eval ran during this run() call
    bool has_pool = false;
    int64_t pool_entries = 0;
    float pool_elo = 1000.0f;
    float pool_win_rate = -1.0f;
};

class Learner {
public:
    explicit Learner(LearnerConfig config);

    Learner(const Learner&) = delete;
    Learner& operator=(const Learner&) = delete;
    Learner(Learner&&) = delete;
    Learner& operator=(Learner&&) = delete;
    ~Learner() noexcept;

    TrainSummary run();

    void save_checkpoint(const std::filesystem::path& folder) const;
    void load_checkpoint(const std::filesystem::path& folder);
    void rollback_to_checkpoint(const std::filesystem::path& folder);

    [[nodiscard]] const LearnerConfig& config() const noexcept { return config_; }
    [[nodiscard]] const DistributedContext& distributed() const noexcept { return distributed_; }
    [[nodiscard]] GpuEnvSet& env_set() noexcept { return *env_set_; }
    [[nodiscard]] const GpuEnvSet& env_set() const noexcept { return *env_set_; }
    [[nodiscard]] PPOLearner& ppo() noexcept { return *ppo_; }
    [[nodiscard]] const PPOLearner& ppo() const noexcept { return *ppo_; }
    [[nodiscard]] PolicyVersionManager* policy_version_manager() noexcept {
        return policy_version_manager_.get();
    }
    [[nodiscard]] const PolicyVersionManager* policy_version_manager() const noexcept {
        return policy_version_manager_.get();
    }
    [[nodiscard]] int64_t current_update() const noexcept { return current_update_; }
    [[nodiscard]] int64_t global_steps() const noexcept { return global_steps_; }
    [[nodiscard]] int64_t env_steps() const noexcept { return env_steps_; }
    [[nodiscard]] int64_t total_touches() const noexcept { return total_touches_; }
    [[nodiscard]] int64_t total_goals() const noexcept { return total_goals_; }
    [[nodiscard]] int64_t active_config_version() const noexcept { return active_config_version_; }
    [[nodiscard]] int64_t policy_frozen_remaining() const noexcept {
        return policy_frozen_remaining_;
    }
    [[nodiscard]] int64_t guard_updates_since_eval() const noexcept {
        return guard_updates_since_eval_;
    }
    [[nodiscard]] int64_t guard_last_eval_update() const noexcept {
        return guard_last_eval_update_;
    }

private:
    void apply_dynamic_config_runtime(const DynamicConfig& dyn, bool update_env_set);
    void poll_and_apply_dynamic_updates(cudaStream_t stream);
    TrainSummary run_eval_only();

    LearnerConfig config_{};

    // ADR-003 strict RAII order: env_set_ declared FIRST -> destroyed LAST.
    // distributed_ is declared after env_set_ so NCCL comm is destroyed before stream_.
    std::unique_ptr<GpuEnvSet> env_set_;
    DistributedContext distributed_;
    std::unique_ptr<TorchEnvView> env_view_;
    std::unique_ptr<ExperienceBuffer> buffer_;
    std::unique_ptr<WelfordStat> return_stat_;
    std::unique_ptr<BatchedWelfordStat> obs_stat_;
    std::unique_ptr<PPOLearner> ppo_;
    std::unique_ptr<ModelSet> frozen_opponent_models_;
    std::unique_ptr<PolicyVersionManager> policy_version_manager_;
    std::unique_ptr<RocketSimVisSender> vis_sender_;

    DynamicConfig active_dynamic_cfg_{};
    DynamicStructuralMetadata active_structural_{};
    int64_t active_config_version_ = 1;
    std::string config_last_contents_{};
    int64_t last_rollback_request_id_ = 0;

    int64_t current_update_ = 0;
    int64_t global_steps_ = 0;
    int64_t env_steps_ = 0;
    int64_t total_touches_ = 0;
    int64_t total_goals_ = 0;
    int64_t policy_frozen_remaining_ = 0;
    int64_t guard_updates_since_eval_ = 0;
    int64_t guard_last_eval_update_ = 0;
    double best_elo_ = -1e30;
    bool has_saved_best_ = false;
};

} // namespace gigalearn_cuda
