#pragma once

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

struct SkillMatchResult {
    bool ran = false;
    int64_t opponent_version_steps = -1;
    int64_t new_goals = 0;
    int64_t old_goals = 0;
    float win_rate = -1.0f; // -1.0f when no goals were scored or not yet run
    float elo_rating = 1000.0f;
    float elo_delta = 0.0f;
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
    void sort_and_prune_versions();
    void ensure_skill_env_initialized();

    PolicyVersionConfig config_{};
    GpuEnvSetConfig base_env_config_{};
    int64_t obs_dim_ = 0;
    int64_t num_actions_ = 0;
    torch::Device device_;

    // ADR-003 strict teardown order:
    // skill_env_set_ MUST be declared BEFORE skill_env_view_, versions_, and scratch tensors
    // so it is destroyed LAST after stream synchronization and allocator cache flush.
    std::unique_ptr<GpuEnvSet> skill_env_set_;
    std::unique_ptr<TorchEnvView> skill_env_view_;
    std::vector<PolicyVersion> versions_;

    torch::Tensor skill_actions_i32_;
    torch::Tensor skill_norm_obs_;
    torch::Tensor skill_new_goals_acc_;
    torch::Tensor skill_old_goals_acc_;

    SkillRating cur_ratings_{};
    SkillMatchResult last_skill_result_{};
    float last_win_rate_ = -1.0f;
    int64_t updates_since_skill_ = 0;
    mutable std::mt19937_64 rng_{};
};

} // namespace gigalearn_cuda
