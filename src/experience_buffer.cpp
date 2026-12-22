#include "gigalearn_cuda/experience_buffer.hpp"
#include "gigalearn_cuda/models.hpp"

#include <c10/cuda/CUDAGuard.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace gigalearn_cuda {
namespace {

torch::Tensor broadcast_env_flag_to_agents(
    const torch::Tensor& flag,
    int64_t num_envs,
    int64_t active_batch_agents,
    const char* name)
{
    if (!flag.defined()) {
        throw std::invalid_argument(std::string("ExperienceBuffer::set_step: ") + name + " is undefined");
    }
    if (flag.dim() == 1 && flag.size(0) == active_batch_agents) {
        return flag;
    }
    if ((active_batch_agents % num_envs) == 0) {
        const int64_t active_cars = active_batch_agents / num_envs;
        if (flag.dim() == 1 && flag.size(0) == num_envs) {
            if (active_cars == 1) {
                return flag;
            }
            return flag.reshape({num_envs, 1})
                .expand({num_envs, active_cars})
                .reshape({active_batch_agents});
        }
        if (flag.dim() == 2 && flag.size(0) == num_envs && flag.size(1) == active_cars) {
            return flag.reshape({active_batch_agents});
        }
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
    , active_batch_agents_(num_envs * cars_per_env)
    , obs_dim_(obs_dim)
    , num_actions_(num_actions)
    , total_samples_(rollout_steps * num_envs * cars_per_env)
    , active_total_samples_(rollout_steps * num_envs * cars_per_env)
    , device_(device.is_cuda() ? normalize_cuda_device(device) : device)
{
    if (rollout_steps_ <= 0 || num_envs_ <= 0 || cars_per_env_ <= 0 ||
        obs_dim_ <= 0 || num_actions_ <= 0) {
        throw std::invalid_argument("ExperienceBuffer dimensions must all be > 0");
    }

    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device_);

    obs_storage_ = torch::empty({rollout_steps_, batch_agents_, obs_dim_}, f32_opts);
    action_masks_storage_ = torch::empty({rollout_steps_, batch_agents_, num_actions_}, u8_opts);
    actions_storage_ = torch::empty({rollout_steps_, batch_agents_}, i64_opts);
    log_probs_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    rewards_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    values_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    trunc_values_storage_ = torch::zeros({rollout_steps_, batch_agents_}, f32_opts);
    terminated_storage_ = torch::empty({rollout_steps_, batch_agents_}, u8_opts);
    truncated_storage_ = torch::empty({rollout_steps_, batch_agents_}, u8_opts);
    advantages_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    returns_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    if (allocate_raw_returns) {
        raw_returns_storage_ = torch::empty({rollout_steps_, batch_agents_}, f32_opts);
    }

    refresh_views();
}

void ExperienceBuffer::refresh_views() {
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    if (active_batch_agents_ == batch_agents_) {
        obs_ = obs_storage_;
        action_masks_ = action_masks_storage_;
        actions_ = actions_storage_;
        log_probs_ = log_probs_storage_;
        rewards_ = rewards_storage_;
        values_ = values_storage_;
        trunc_values_ = trunc_values_storage_;
        terminated_ = terminated_storage_;
        truncated_ = truncated_storage_;
        advantages_ = advantages_storage_;
        returns_ = returns_storage_;
        raw_returns_ = raw_returns_storage_;
        return;
    }

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device_);
    auto noop_deleter = [](void*) {};

    obs_ = torch::from_blob(
        obs_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_, obs_dim_},
        noop_deleter,
        f32_opts);
    action_masks_ = torch::from_blob(
        action_masks_storage_.data_ptr<uint8_t>(),
        {rollout_steps_, active_batch_agents_, num_actions_},
        noop_deleter,
        u8_opts);
    actions_ = torch::from_blob(
        actions_storage_.data_ptr<int64_t>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        i64_opts);
    log_probs_ = torch::from_blob(
        log_probs_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    rewards_ = torch::from_blob(
        rewards_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    values_ = torch::from_blob(
        values_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    trunc_values_ = torch::from_blob(
        trunc_values_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    terminated_ = torch::from_blob(
        terminated_storage_.data_ptr<uint8_t>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        u8_opts);
    truncated_ = torch::from_blob(
        truncated_storage_.data_ptr<uint8_t>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        u8_opts);
    advantages_ = torch::from_blob(
        advantages_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    returns_ = torch::from_blob(
        returns_storage_.data_ptr<float>(),
        {rollout_steps_, active_batch_agents_},
        noop_deleter,
        f32_opts);
    if (raw_returns_storage_.defined()) {
        raw_returns_ = torch::from_blob(
            raw_returns_storage_.data_ptr<float>(),
            {rollout_steps_, active_batch_agents_},
            noop_deleter,
            f32_opts);
    } else {
        raw_returns_ = torch::Tensor();
    }
}

void ExperienceBuffer::set_active_batch_agents(int64_t active_batch_agents) {
    if (active_batch_agents <= 0 || active_batch_agents > batch_agents_) {
        throw std::invalid_argument(
            "ExperienceBuffer::set_active_batch_agents: active_batch_agents must be in (0, max_batch_agents]");
    }
    if (active_batch_agents == active_batch_agents_ && obs_.defined()) {
        return;
    }
    active_batch_agents_ = active_batch_agents;
    active_total_samples_ = rollout_steps_ * active_batch_agents_;
    refresh_views();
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
        (obs.dim() == 3) ? obs.reshape({active_batch_agents_, obs_dim_}) : obs;
    const torch::Tensor masks_flat =
        (action_masks.dim() == 3) ? action_masks.reshape({active_batch_agents_, num_actions_}) : action_masks;
    const torch::Tensor actions_flat = actions.reshape({active_batch_agents_});
    const torch::Tensor log_probs_flat = log_probs.reshape({active_batch_agents_});
    const torch::Tensor rewards_flat = rewards.reshape({active_batch_agents_});
    const torch::Tensor values_flat = values.reshape({active_batch_agents_});

    const torch::Tensor term_flat = broadcast_env_flag_to_agents(
        terminated, num_envs_, active_batch_agents_, "terminated");
    const torch::Tensor trunc_flat = broadcast_env_flag_to_agents(
        truncated, num_envs_, active_batch_agents_, "truncated");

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
    trunc_values_[t].copy_(trunc_values.reshape({active_batch_agents_}), /*non_blocking=*/true);
}

torch::Tensor ExperienceBuffer::sample_permutation() const {
    std::optional<c10::cuda::CUDAGuard> cuda_guard;
    if (device_.is_cuda()) {
        cuda_guard.emplace(device_.index());
    }
    return torch::randperm(
        active_total_samples_,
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
