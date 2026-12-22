#include "gigalearn_cuda/experience_buffer.hpp"

#include <stdexcept>
#include <string>

namespace gigalearn_cuda {
namespace {

torch::Tensor broadcast_env_flag_to_agents(
    const torch::Tensor& flag,
    int64_t num_envs,
    int64_t cars_per_env,
    int64_t batch_agents,
    const char* name)
{
    if (!flag.defined()) {
        throw std::invalid_argument(std::string("ExperienceBuffer::set_step: ") + name + " is undefined");
    }
    if (flag.dim() == 1 && flag.size(0) == batch_agents) {
        return flag;
    }
    if (flag.dim() == 1 && flag.size(0) == num_envs) {
        if (cars_per_env == 1) {
            return flag;
        }
        return flag.reshape({num_envs, 1})
            .expand({num_envs, cars_per_env})
            .reshape({batch_agents});
    }
    if (flag.dim() == 2 && flag.size(0) == num_envs && flag.size(1) == cars_per_env) {
        return flag.reshape({batch_agents});
    }
    throw std::invalid_argument(
        std::string("ExperienceBuffer::set_step: unexpected shape for ") + name);
}

} // namespace

ExperienceBuffer::ExperienceBuffer(
    int64_t rollout_steps,
    int64_t num_envs,
    int64_t cars_per_env,
    int64_t obs_dim,
    int64_t num_actions,
    torch::Device device,
    bool allocate_raw_returns)
    : rollout_steps_(rollout_steps)
    , num_envs_(num_envs)
    , cars_per_env_(cars_per_env)
    , batch_agents_(num_envs * cars_per_env)
    , obs_dim_(obs_dim)
    , num_actions_(num_actions)
    , total_samples_(rollout_steps * num_envs * cars_per_env)
    , device_(device)
{
    if (rollout_steps_ <= 0 || num_envs_ <= 0 || cars_per_env_ <= 0 ||
        obs_dim_ <= 0 || num_actions_ <= 0) {
        throw std::invalid_argument("ExperienceBuffer dimensions must all be > 0");
    }

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device_);

    obs_ = torch::empty({rollout_steps_, batch_agents_, obs_dim_}, f32_opts);
    action_masks_ = torch::empty({rollout_steps_, batch_agents_, num_actions_}, u8_opts);
    actions_ = torch::empty({rollout_steps_, batch_agents_}, i64_opts);
    log_probs_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    rewards_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    values_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    trunc_values_ = torch::zeros({rollout_steps_, batch_agents_}, f32_opts);
    terminated_ = torch::empty({rollout_steps_, batch_agents_}, u8_opts);
    truncated_ = torch::empty({rollout_steps_, batch_agents_}, u8_opts);
    advantages_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    returns_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    if (allocate_raw_returns) {
        raw_returns_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    }
}

void ExperienceBuffer::set_step(
    int64_t t,
    const torch::Tensor& obs,
    const torch::Tensor& action_masks,
    const torch::Tensor& actions,
    const torch::Tensor& log_probs,
    const torch::Tensor& rewards,
    const torch::Tensor& values,
    const torch::Tensor& terminated,
    const torch::Tensor& truncated)
{
    if (t < 0 || t >= rollout_steps_) {
        throw std::out_of_range("ExperienceBuffer::set_step: step index t out of range");
    }

    const torch::Tensor obs_flat =
        (obs.dim() == 3) ? obs.reshape({batch_agents_, obs_dim_}) : obs;
    const torch::Tensor masks_flat =
        (action_masks.dim() == 3) ? action_masks.reshape({batch_agents_, num_actions_}) : action_masks;
    const torch::Tensor actions_flat = actions.reshape({batch_agents_});
    const torch::Tensor log_probs_flat = log_probs.reshape({batch_agents_});
    const torch::Tensor rewards_flat = rewards.reshape({batch_agents_});
    const torch::Tensor values_flat = values.reshape({batch_agents_});

    const torch::Tensor term_flat = broadcast_env_flag_to_agents(
        terminated, num_envs_, cars_per_env_, batch_agents_, "terminated");
    const torch::Tensor trunc_flat = broadcast_env_flag_to_agents(
        truncated, num_envs_, cars_per_env_, batch_agents_, "truncated");

    obs_[t].copy_(obs_flat, /*non_blocking=*/true);
    action_masks_[t].copy_(masks_flat, /*non_blocking=*/true);
    actions_[t].copy_(actions_flat, /*non_blocking=*/true);
    log_probs_[t].copy_(log_probs_flat, /*non_blocking=*/true);
    rewards_[t].copy_(rewards_flat, /*non_blocking=*/true);
    values_[t].copy_(values_flat, /*non_blocking=*/true);
    terminated_[t].copy_(term_flat, /*non_blocking=*/true);
    truncated_[t].copy_(trunc_flat, /*non_blocking=*/true);
}

void ExperienceBuffer::set_trunc_values(int64_t t, const torch::Tensor& trunc_values) {
    if (t < 0 || t >= rollout_steps_) {
        throw std::out_of_range("ExperienceBuffer::set_trunc_values: step index t out of range");
    }
    trunc_values_[t].copy_(trunc_values.reshape({batch_agents_}), /*non_blocking=*/true);
}

torch::Tensor ExperienceBuffer::sample_permutation() const {
    return torch::randperm(
        total_samples_,
        torch::TensorOptions().dtype(torch::kInt64).device(device_));
}

MinibatchView ExperienceBuffer::get_minibatch(
    const torch::Tensor& perm,
    int64_t start,
    int64_t end) const
{
    if (!perm.defined() || perm.dim() != 1) {
        throw std::invalid_argument("ExperienceBuffer::get_minibatch: perm must be 1D tensor");
    }
    if (start < 0 || end <= start || end > perm.size(0)) {
        throw std::out_of_range("ExperienceBuffer::get_minibatch: invalid slice range");
    }
    const torch::Tensor mb_inds = perm.slice(0, start, end);
    return MinibatchView{
        flat_obs().index_select(0, mb_inds),
        flat_action_masks().index_select(0, mb_inds),
        flat_actions().index_select(0, mb_inds),
        flat_log_probs().index_select(0, mb_inds),
        flat_advantages().index_select(0, mb_inds),
        flat_returns().index_select(0, mb_inds)};
}

} // namespace gigalearn_cuda
