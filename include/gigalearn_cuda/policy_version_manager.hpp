#pragma once

#include "gigalearn_cuda/config.hpp"
#include "gigalearn_cuda/env_set.cuh"
#include "gigalearn_cuda/models.hpp"
#include "gigalearn_cuda/torch_env_view.hpp"
#include "gigalearn_cuda/welford_stat.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace gigalearn_cuda {

// Phase 5A W4: deterministic fixed-seed guard evaluation against a frozen anchor policy.
//
// Guard evaluation runs an isolated GpuEnvSet (never the training env) with a fixed seed
// and fixed deterministic inference for both policies, so repeated evaluations with the
// same weights produce identical results. Contract highlights:
//  - Effective env count = min(num_envs, episodes); episode quotas per env sum to
//    exactly `episodes` (base = episodes / effective_envs, remainder to the first envs).
//  - Team assignment is balanced per env: env e's current-policy team is `e & 1`;
//    the anchor policy controls the other team. Car slots within an env alternate teams
//    by index parity (cars_per_env must be even, >= 2, i.e. 1v1/2v2/3v3).
//  - Isolated env config: FuzzedKickoffState, goal-score terminals, timeout
//    `step_timeout_seconds`, no OOB/no-touch terminal, default RewardConfig, seed
//    `base_env_config.seed ^ 0x5D5D5D5D9E3779B9`.
//  - Before every evaluation the isolated env RNG is re-seeded with
//    `fixed_guard_seed = base_env_config.seed ^ 0xABCDEF0123456789` and `reset()` is
//    called, giving identical initial states and reset sequences every evaluation.
//  - Rates use simulated minutes = steps_executed * effective_envs * tick_skip *
//    DELTA_TIME / 60 (>= 1e-9). Event counters are the isolated env's cumulative
//    mechanic detector counters (events per simulated minute for air_dribble,
//    flip_reset, double_tap, musty). Envs that finish their quota early keep stepping
//    (their extra reset_mask events are not counted in win/loss/draw) until every
//    quota completes; the denominator includes all executed env steps, so counters
//    and sim_minutes describe the same executed simulation window.
//  - win_rate = (wins + 0.5 * draws) / episodes (0 if episodes == 0). Losses recorded
//    separately (opponent scored).
//  - mechanical_goal_pct = 100 * mechanical_goals / total_goals (0 if no goals).
//  - freestyle_score = weighted_avg_rates + bonus * (mechanical_goal_pct / 100), where
//    weighted_avg_rates = (w_ad*air_dribble_per_min + w_fr*flip_reset_per_min +
//    w_dt*double_tap_per_min + w_mf*musty_per_min) / sum_weights (0 if sum_weights <= 0).
struct GuardEvalConfig {
    bool enabled = false;
    int64_t interval_updates = 50;
    uint32_t episodes = 100;
    uint32_t num_envs = 64;
    float step_timeout_seconds = 20.0f;

    enum class Anchor {
        Initial,
        Best,
        Checkpoint
    };
    Anchor anchor = Anchor::Initial;

    // Configurable guard_freestyle_score weights (defaults: equal weight 1 for each
    // mechanic rate + mechanical-goal bonus coefficient).
    float freestyle_weight_air_dribble = 1.0f;
    float freestyle_weight_flip_reset = 1.0f;
    float freestyle_weight_double_tap = 1.0f;
    float freestyle_weight_musty = 1.0f;
    float freestyle_mechanical_goal_bonus = 1.0f;
};

struct GuardEvalResult {
    bool ran = false;
    uint32_t episodes = 0;
    uint32_t wins = 0;
    uint32_t losses = 0;
    uint32_t draws = 0;
    uint64_t steps_executed = 0; // guard env step() calls (outer loop iterations)
    float win_rate = 0.0f;
    double air_dribble_per_min = 0.0;
    double flip_reset_per_min = 0.0;
    double double_tap_per_min = 0.0;
    double musty_per_min = 0.0;
    double mechanical_goal_pct = 0.0;
    double freestyle_score = 0.0;
    uint64_t touches = 0;          // sum of delta_touches across all guard env steps
    uint64_t aerial_touches = 0;   // touches while ball z >= 250 uu
    double touches_per_min = 0.0;  // touches / sim_minutes
    double aerial_touch_pct = 0.0; // 100 * aerial_touches / touches (0 if no touches)
    MechanicEventCounters counters{};
};

// Validates GuardEvalConfig when enabled (even cars_per_env >= 2, interval >= 1,
// episodes >= 1, num_envs >= 1, finite step_timeout_seconds > 0, finite non-negative
// freestyle weights).
void validate_guard_eval_config(const GuardEvalConfig& cfg, uint32_t cars_per_env);

struct SkillTrackerConfig {
    bool enabled = false;
    uint32_t num_envs = 64;
    int64_t eval_steps = 128;
    int64_t update_interval = 16;
    float rating_inc = 16.0f;
    float initial_rating = 1000.0f;
    bool deterministic = false;
};

struct PolicyVersionConfig {
    bool save_versions = false;
    int64_t steps_per_version = 500'000;
    int64_t updates_per_version = 0; // > 0 overrides steps_per_version
    int max_old_versions = 16;
    bool train_against_old = false;
    float train_against_old_chance = 0.25f;
    std::filesystem::path versions_dir{};
    SkillTrackerConfig skill{};
    GuardEvalConfig guard_eval{};

    // Phase 5C external opponent pool (frozen per-mode pool manifest pool.json).
    std::filesystem::path opponent_pool{};
    PoolSampling pool_sampling = PoolSampling::Uniform;
    bool pool_skip_incompatible = false;
    int max_pool_entries = 0; // 0 = unlimited
    float pool_fraction = 0.0f;
};

struct SkillRating {
    std::map<std::string, float> data{};

    [[nodiscard]] float& get_rating(const std::string& mode, float default_rating);
    [[nodiscard]] float get_rating_or(const std::string& mode, float default_rating) const;

    [[nodiscard]] std::string to_json() const;
    void from_json(const std::string& json_str);
};

struct PolicyVersion {
    int64_t global_steps = 0;
    int64_t update = 0;
    std::unique_ptr<ModelSet> models; // Frozen shared_head + policy only
    SkillRating ratings{};
};

// Phase 5C: frozen external opponent pool entry (policy + optional shared_head).
struct PoolEntry {
    std::string id;
    std::filesystem::path path;
    std::string tag;
    std::string source;
    float weight = 1.0f;
    float elo = 1000.0f;
    int64_t global_steps = -1;
    std::unique_ptr<ModelSet> models; // frozen policy + optional shared_head
};

struct SkillMatchResult {
    bool ran = false;
    int64_t opponent_version_steps = -1;
    int64_t new_goals = 0;
    int64_t old_goals = 0;
    float win_rate = -1.0f; // -1.0f when no goals were scored or not yet run
    float elo_rating = 1000.0f;
    float elo_delta = 0.0f;

    // Phase 5C pool match additions.
    bool pool_ran = false;
    float pool_win_rate = -1.0f; // -1 when no goals / not run
    float pool_elo = 1000.0f;
    float pool_elo_delta = 0.0f;
    std::string pool_opponent_id;
};

class PolicyVersionManager {
public:
    PolicyVersionManager(
        PolicyVersionConfig config,
        GpuEnvSetConfig base_env_config,
        int64_t obs_dim,
        int64_t num_actions,
        torch::Device device);

    PolicyVersionManager(
        PolicyVersionConfig config,
        GpuEnvSetConfig base_env_config,
        torch::Device device);

    PolicyVersionManager(const PolicyVersionManager&) = delete;
    PolicyVersionManager& operator=(const PolicyVersionManager&) = delete;
    PolicyVersionManager(PolicyVersionManager&&) = delete;
    PolicyVersionManager& operator=(PolicyVersionManager&&) = delete;
    ~PolicyVersionManager() noexcept;

    // Clones shared_head (if present) + policy from source into a frozen GPU ModelSet.
    [[nodiscard]] static std::unique_ptr<ModelSet> clone_policy_models(
        const ModelSet& source,
        torch::Device device);

    // Copies shared_head (if present) + policy weights in-place under NoGradGuard
    // with zero tensor/pointer reallocation (CUDA-Graph safe).
    static void copy_policy_weights(const ModelSet& src, ModelSet& dst);

    // Runs frozen policy inference (shared_head if present + policy + masked sampling).
    [[nodiscard]] static std::pair<torch::Tensor, torch::Tensor> infer_policy_actions(
        ModelSet& models,
        const torch::Tensor& obs,
        const torch::Tensor& action_masks,
        bool deterministic = false,
        float temperature = 1.0f);

    PolicyVersion& add_version(
        const ModelSet& source,
        int64_t global_steps,
        int64_t update = 0);

    void save_versions() const;
    std::size_t load_versions(
        const ModelSet& template_models,
        int64_t cur_global_steps = -1);

    [[nodiscard]] const PolicyVersion* select_opponent() const;
    [[nodiscard]] const PolicyVersion* select_opponent(std::mt19937_64& rng) const;

    bool select_opponent_and_copy(ModelSet& dst) const;
    bool select_opponent_and_copy(ModelSet& dst, uint64_t seed) const;
    bool select_opponent_and_copy(ModelSet& dst, std::mt19937_64& rng) const;

    // --- Phase 5C external opponent pool --------------------------------
    // Loads pool.json (manifest file or directory containing pool.json), validates
    // manifest version 1 + mode == active_mode, and loads every compatible entry
    // into a frozen policy(+shared_head) ModelSet cloned from template_models.
    // Incompatible entries throw std::runtime_error naming the entry id + reason,
    // or log a warning to stderr and are skipped when pool_skip_incompatible is set.
    std::size_t load_opponent_pool(
        const ModelSet& template_models,
        const std::string& active_mode);

    // Hot-reload safe: clamps pool_fraction to [0, 1].
    void set_pool_params(float pool_fraction, PoolSampling sampling);

    [[nodiscard]] const std::vector<PoolEntry>& pool_entries() const noexcept {
        return pool_;
    }
    [[nodiscard]] std::size_t pool_size() const noexcept { return pool_.size(); }
    [[nodiscard]] bool has_opponents() const noexcept {
        return !versions_.empty() ||
               (!pool_.empty() && config_.pool_fraction > 0.0f);
    }
    [[nodiscard]] std::string last_selected_opponent_id() const;
    void clear_last_selection();
    [[nodiscard]] float pool_elo() const;
    [[nodiscard]] float last_pool_win_rate() const noexcept {
        return last_pool_win_rate_;
    }
    [[nodiscard]] float pool_fraction() const noexcept {
        return config_.pool_fraction;
    }
    [[nodiscard]] PoolSampling pool_sampling() const noexcept {
        return config_.pool_sampling;
    }

    // Persists/restores pool entry ELOs in <folder>/POOL_STATE.json
    // ({"version":1,"entries":{"<id>":{"elo":1000.0}}}). Unknown ids are ignored
    // on load; load returns false when the file does not exist.
    void save_pool_state(const std::filesystem::path& folder) const;
    bool load_pool_state(const std::filesystem::path& folder);

    SkillMatchResult run_skill_matches(
        ModelSet& current_models,
        const BatchedWelfordStat* obs_stat = nullptr,
        float policy_temperature = 1.0f,
        float min_obs_std = 0.1f,
        float max_obs_mean_range = 3.0f);

    SkillMatchResult on_update(
        ModelSet& current_models,
        int64_t global_steps,
        int64_t prev_global_steps,
        int64_t update,
        const BatchedWelfordStat* obs_stat = nullptr,
        float policy_temperature = 1.0f,
        float min_obs_std = 0.1f,
        float max_obs_mean_range = 3.0f);

    [[nodiscard]] std::string ratings_to_json() const;
    void ratings_from_json(const std::string& json_str);

    // --- Phase 5A W4 guard evaluation ---------------------------------------
    // Copies shared_head (if present) + policy weights into a frozen guard anchor
    // (in-place when the anchor already exists with matching topology, otherwise
    // clones from source). Anchor models require no grads and stay in eval mode.
    void init_or_update_guard_anchor(const ModelSet& source_models);
    [[nodiscard]] bool has_guard_anchor() const noexcept {
        return guard_anchor_models_ != nullptr;
    }
    [[nodiscard]] const ModelSet* guard_anchor_models() const noexcept {
        return guard_anchor_models_.get();
    }
    [[nodiscard]] ModelSet* guard_anchor_models() noexcept {
        return guard_anchor_models_.get();
    }

    // Saves anchor to `folder / "guard_anchor"` (POLICY.pt + optional SHARED_HEAD.pt,
    // no optimizer states). Requires an initialized anchor.
    void save_guard_anchor(const std::filesystem::path& folder) const;
    // Loads anchor from `folder / "guard_anchor"` if POLICY.pt exists; builds the anchor
    // from template_models topology and loads weights (frozen). Returns true if loaded.
    bool load_guard_anchor(const std::filesystem::path& folder, const ModelSet& template_models);

    // Runs deterministic guard evaluation: current policy vs frozen anchor on an
    // isolated env. Returns ran=false without touching CUDA resources when guard eval
    // is disabled. Initializes the anchor from current_models if missing. Restores
    // current_models train/eval state and uses torch::NoGradGuard.
    GuardEvalResult run_guard_eval(
        ModelSet& current_models,
        const BatchedWelfordStat* obs_stat = nullptr,
        float policy_temperature = 1.0f,
        float min_obs_std = 0.1f,
        float max_obs_mean_range = 3.0f);

    [[nodiscard]] std::string mode_name() const;
    [[nodiscard]] float current_elo() const;
    [[nodiscard]] float current_elo(const std::string& mode) const;
    [[nodiscard]] float last_win_rate() const noexcept { return last_win_rate_; }
    [[nodiscard]] const SkillMatchResult& last_skill_result() const noexcept {
        return last_skill_result_;
    }

    [[nodiscard]] const PolicyVersionConfig& config() const noexcept { return config_; }
    void set_self_play_params(float train_against_old_chance, int64_t steps_per_version);
    [[nodiscard]] const std::vector<PolicyVersion>& versions() const noexcept { return versions_; }
    [[nodiscard]] std::vector<PolicyVersion>& versions() noexcept { return versions_; }
    [[nodiscard]] std::size_t num_versions() const noexcept { return versions_.size(); }
    [[nodiscard]] bool empty() const noexcept { return versions_.empty(); }
    [[nodiscard]] const SkillRating& current_ratings() const noexcept { return cur_ratings_; }
    [[nodiscard]] SkillRating& current_ratings() noexcept { return cur_ratings_; }
    [[nodiscard]] torch::Device device() const noexcept { return device_; }

private:
    struct SkillBurstResult {
        int64_t new_goals = 0;
        int64_t old_goals = 0;
    };

    void sort_and_prune_versions();
    void ensure_skill_env_initialized();
    void ensure_guard_env_initialized();
    [[nodiscard]] std::size_t select_pool_index(std::mt19937_64& rng) const;
    SkillBurstResult run_skill_burst(
        ModelSet& current_models,
        ModelSet& opponent_models,
        const BatchedWelfordStat* obs_stat,
        float policy_temperature,
        float min_obs_std,
        float max_obs_mean_range);

    PolicyVersionConfig config_{};
    GpuEnvSetConfig base_env_config_{};
    int64_t obs_dim_ = 0;
    int64_t num_actions_ = 0;
    torch::Device device_;

    // ADR-003 strict teardown order:
    // skill_env_set_ MUST be declared BEFORE skill_env_view_, versions_, pool_ and
    // scratch tensors so it is destroyed LAST after stream synchronization and
    // allocator cache flush.
    std::unique_ptr<GpuEnvSet> skill_env_set_;
    std::unique_ptr<TorchEnvView> skill_env_view_;
    std::vector<PolicyVersion> versions_;
    std::vector<PoolEntry> pool_;

    torch::Tensor skill_actions_i32_;
    torch::Tensor skill_norm_obs_;
    torch::Tensor skill_new_goals_acc_;
    torch::Tensor skill_old_goals_acc_;

    // Guard evaluation state (lazily initialized; destroyed before guard_env_set_).
    std::unique_ptr<GpuEnvSet> guard_env_set_;
    std::unique_ptr<TorchEnvView> guard_env_view_;
    std::unique_ptr<ModelSet> guard_anchor_models_;
    torch::Tensor guard_actions_i32_;
    torch::Tensor guard_norm_obs_;
    torch::Tensor guard_cur_indices_;
    torch::Tensor guard_anc_indices_;

    SkillRating cur_ratings_{};
    SkillMatchResult last_skill_result_{};
    float last_win_rate_ = -1.0f;
    float last_pool_win_rate_ = -1.0f;
    int64_t updates_since_skill_ = 0;
    mutable std::mt19937_64 rng_{};
    mutable std::string last_selected_opponent_id_;
};

} // namespace gigalearn_cuda
