#pragma once

#include <torch/torch.h>

#include <cstdint>

namespace gigalearn_cuda {

struct MinibatchView {
    torch::Tensor obs;
    torch::Tensor action_masks;
    torch::Tensor actions;
    torch::Tensor log_probs;
    torch::Tensor advantages;
    torch::Tensor returns;
};

class ExperienceBuffer {
public:
    ExperienceBuffer(
        int64_t rollout_steps,
        int64_t num_envs,
        int64_t cars_per_env,
        int64_t obs_dim,
        int64_t num_actions,
        torch::Device device = torch::Device(torch::kCUDA, 0),
        bool allocate_raw_returns = false);

    void set_active_batch_agents(int64_t active_batch_agents);

    void set_step(
        int64_t t,
        const torch::Tensor& obs,
        const torch::Tensor& action_masks,
        const torch::Tensor& actions,
        const torch::Tensor& log_probs,
        const torch::Tensor& rewards,
        const torch::Tensor& values,
        const torch::Tensor& terminated,
        const torch::Tensor& truncated);

    void set_trunc_values(int64_t t, const torch::Tensor& trunc_values);

    [[nodiscard]] torch::Tensor sample_permutation() const;
    [[nodiscard]] MinibatchView get_minibatch(
        const torch::Tensor& perm,
        int64_t start,
        int64_t end) const;

    [[nodiscard]] int64_t rollout_steps() const noexcept { return rollout_steps_; }
    [[nodiscard]] int64_t num_envs() const noexcept { return num_envs_; }
    [[nodiscard]] int64_t cars_per_env() const noexcept { return cars_per_env_; }
    // Active batch size (<= max_batch_agents()); defaults to max_batch_agents(),
    // and shrinks to B/2 during self-play without reallocating backing VRAM.
    [[nodiscard]] int64_t batch_agents() const noexcept { return active_batch_agents_; }
    [[nodiscard]] int64_t max_batch_agents() const noexcept { return batch_agents_; }
    [[nodiscard]] int64_t obs_dim() const noexcept { return obs_dim_; }
    [[nodiscard]] int64_t num_actions() const noexcept { return num_actions_; }
    // Active sample count (rollout_steps_ * active_batch_agents_).
    [[nodiscard]] int64_t total_samples() const noexcept { return active_total_samples_; }
    [[nodiscard]] int64_t max_total_samples() const noexcept { return total_samples_; }
    [[nodiscard]] torch::Device device() const noexcept { return device_; }

    [[nodiscard]] torch::Tensor& obs() noexcept { return obs_; }
    [[nodiscard]] const torch::Tensor& obs() const noexcept { return obs_; }
    [[nodiscard]] torch::Tensor& action_masks() noexcept { return action_masks_; }
    [[nodiscard]] const torch::Tensor& action_masks() const noexcept { return action_masks_; }
    [[nodiscard]] torch::Tensor& actions() noexcept { return actions_; }
    [[nodiscard]] const torch::Tensor& actions() const noexcept { return actions_; }
    [[nodiscard]] torch::Tensor& log_probs() noexcept { return log_probs_; }
    [[nodiscard]] const torch::Tensor& log_probs() const noexcept { return log_probs_; }
    [[nodiscard]] torch::Tensor& rewards() noexcept { return rewards_; }
    [[nodiscard]] const torch::Tensor& rewards() const noexcept { return rewards_; }
    [[nodiscard]] torch::Tensor& values() noexcept { return values_; }
    [[nodiscard]] const torch::Tensor& values() const noexcept { return values_; }
    [[nodiscard]] torch::Tensor& trunc_values() noexcept { return trunc_values_; }
    [[nodiscard]] const torch::Tensor& trunc_values() const noexcept { return trunc_values_; }
    [[nodiscard]] torch::Tensor& terminated() noexcept { return terminated_; }
    [[nodiscard]] const torch::Tensor& terminated() const noexcept { return terminated_; }
    [[nodiscard]] torch::Tensor& truncated() noexcept { return truncated_; }
    [[nodiscard]] const torch::Tensor& truncated() const noexcept { return truncated_; }
    [[nodiscard]] torch::Tensor& advantages() noexcept { return advantages_; }
    [[nodiscard]] const torch::Tensor& advantages() const noexcept { return advantages_; }
    [[nodiscard]] torch::Tensor& returns() noexcept { return returns_; }
    [[nodiscard]] const torch::Tensor& returns() const noexcept { return returns_; }
    [[nodiscard]] torch::Tensor& raw_returns() noexcept { return raw_returns_; }
    [[nodiscard]] const torch::Tensor& raw_returns() const noexcept { return raw_returns_; }

    [[nodiscard]] torch::Tensor flat_obs() const {
        return obs_.reshape({active_total_samples_, obs_dim_});
    }
    [[nodiscard]] torch::Tensor flat_action_masks() const {
        return action_masks_.reshape({active_total_samples_, num_actions_});
    }
    [[nodiscard]] torch::Tensor flat_actions() const {
        return actions_.reshape({active_total_samples_});
    }
    [[nodiscard]] torch::Tensor flat_log_probs() const {
        return log_probs_.reshape({active_total_samples_});
    }
    [[nodiscard]] torch::Tensor flat_advantages() const {
        return advantages_.reshape({active_total_samples_});
    }
    [[nodiscard]] torch::Tensor flat_returns() const {
        return returns_.reshape({active_total_samples_});
    }

private:
    void refresh_views();

    int64_t rollout_steps_ = 0;
    int64_t num_envs_ = 0;
    int64_t cars_per_env_ = 0;
    int64_t batch_agents_ = 0;
    int64_t active_batch_agents_ = 0;
    int64_t obs_dim_ = 0;
    int64_t num_actions_ = 0;
    int64_t total_samples_ = 0;
    int64_t active_total_samples_ = 0;
    torch::Device device_;

    // Backing VRAM allocations for maximum batch [T, batch_agents_, ...].
    torch::Tensor obs_storage_;
    torch::Tensor action_masks_storage_;
    torch::Tensor actions_storage_;
    torch::Tensor log_probs_storage_;
    torch::Tensor rewards_storage_;
    torch::Tensor values_storage_;
    torch::Tensor trunc_values_storage_;
    torch::Tensor terminated_storage_;
    torch::Tensor truncated_storage_;
    torch::Tensor advantages_storage_;
    torch::Tensor returns_storage_;
    torch::Tensor raw_returns_storage_;

    // Contiguous views [T, active_batch_agents_, ...] into *_storage_ (no reallocation).
    torch::Tensor obs_;
    torch::Tensor action_masks_;
    torch::Tensor actions_;
    torch::Tensor log_probs_;
    torch::Tensor rewards_;
    torch::Tensor values_;
    torch::Tensor trunc_values_;
    torch::Tensor terminated_;
    torch::Tensor truncated_;
    torch::Tensor advantages_;
    torch::Tensor returns_;
    torch::Tensor raw_returns_;
};

} // namespace gigalearn_cuda
