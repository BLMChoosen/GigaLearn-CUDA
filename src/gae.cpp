#include "gigalearn_cuda/gae.hpp"
#include "gigalearn_cuda/gae_kernel.cuh"

#include <cmath>
#include <stdexcept>
#include <string>

namespace gigalearn_cuda {
namespace {

void check_cuda_tensor(
    const torch::Tensor& t,
    const char* name,
    torch::ScalarType expected_dtype,
    int64_t expected_dim,
    int64_t dim0,
    int64_t dim1,
    const torch::Device& expected_device)
{
    if (!t.defined()) {
        throw std::invalid_argument(std::string("GAE: tensor '") + name + "' is undefined");
    }
    if (!t.is_cuda() || t.device() != expected_device) {
        throw std::invalid_argument(
            std::string("GAE: tensor '") + name + "' must reside on the same CUDA device as rewards");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string("GAE: tensor '") + name + "' must be contiguous");
    }
    if (t.scalar_type() != expected_dtype) {
        throw std::invalid_argument(std::string("GAE: tensor '") + name + "' has unexpected dtype");
    }
    if (t.dim() != expected_dim) {
        throw std::invalid_argument(std::string("GAE: tensor '") + name + "' has unexpected rank");
    }
    if (expected_dim == 1) {
        if (t.size(0) != dim0) {
            throw std::invalid_argument(std::string("GAE: tensor '") + name + "' has unexpected size");
        }
    } else if (expected_dim == 2) {
        if (t.size(0) != dim0 || t.size(1) != dim1) {
            throw std::invalid_argument(std::string("GAE: tensor '") + name + "' has unexpected shape");
        }
    }
}

} // namespace

void GAE::compute_cuda(
    const torch::Tensor& rewards,
    const torch::Tensor& values,
    const torch::Tensor& terminated,
    const torch::Tensor& truncated,
    const torch::Tensor& bootstrap_values,
    const torch::Tensor& trunc_values,
    torch::Tensor& out_advantages,
    torch::Tensor& out_returns,
    torch::Tensor* out_raw_returns,
    float gamma,
    float gae_lambda,
    float return_std,
    float reward_clip_range,
    bool apply_reward_clip,
    cudaStream_t stream)
{
    if (!rewards.defined() || !rewards.is_cuda() || rewards.dim() != 2) {
        throw std::invalid_argument("GAE::compute_cuda: rewards must be a defined 2D CUDA tensor [T, B]");
    }
    const int64_t T = rewards.size(0);
    const int64_t B = rewards.size(1);
    if (T <= 0 || B <= 0) {
        throw std::invalid_argument("GAE::compute_cuda: rewards dimensions [T, B] must be > 0");
    }

    const torch::Device device = rewards.device();
    check_cuda_tensor(rewards, "rewards", torch::kFloat32, 2, T, B, device);
    check_cuda_tensor(values, "values", torch::kFloat32, 2, T, B, device);
    check_cuda_tensor(terminated, "terminated", torch::kUInt8, 2, T, B, device);
    check_cuda_tensor(truncated, "truncated", torch::kUInt8, 2, T, B, device);
    check_cuda_tensor(bootstrap_values, "bootstrap_values", torch::kFloat32, 1, B, 0, device);

    const float* d_trunc_values = nullptr;
    if (trunc_values.defined()) {
        check_cuda_tensor(trunc_values, "trunc_values", torch::kFloat32, 2, T, B, device);
        d_trunc_values = trunc_values.data_ptr<float>();
    }

    if (!out_advantages.defined()) {
        out_advantages = torch::empty({T, B}, rewards.options());
    } else {
        check_cuda_tensor(out_advantages, "out_advantages", torch::kFloat32, 2, T, B, device);
    }

    if (!out_returns.defined()) {
        out_returns = torch::empty({T, B}, rewards.options());
    } else {
        check_cuda_tensor(out_returns, "out_returns", torch::kFloat32, 2, T, B, device);
    }

    float* d_raw_returns = nullptr;
    if (out_raw_returns != nullptr && out_raw_returns->defined()) {
        check_cuda_tensor(*out_raw_returns, "out_raw_returns", torch::kFloat32, 2, T, B, device);
        d_raw_returns = out_raw_returns->data_ptr<float>();
    }

    if (!std::isfinite(return_std) || return_std < 0.0f) {
        throw std::invalid_argument("GAE::compute_cuda: return_std must be finite and >= 0");
    }
    const float inv_return_std = (return_std > 0.0f) ? (1.0f / return_std) : 1.0f;

    launch_compute_gae(
        rewards.data_ptr<float>(),
        values.data_ptr<float>(),
        terminated.data_ptr<uint8_t>(),
        truncated.data_ptr<uint8_t>(),
        bootstrap_values.data_ptr<float>(),
        d_trunc_values,
        T,
        B,
        gamma,
        gae_lambda,
        inv_return_std,
        reward_clip_range,
        apply_reward_clip,
        out_advantages.data_ptr<float>(),
        out_returns.data_ptr<float>(),
        d_raw_returns,
        stream);
}

} // namespace gigalearn_cuda
