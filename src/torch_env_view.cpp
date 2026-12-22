#include "gigalearn_cuda/torch_env_view.hpp"

#include <cstdint>

namespace gigalearn_cuda {

TorchEnvView::TorchEnvView(GpuEnvSet& env)
    : env_(env)
    , stream_(c10::cuda::getStreamFromExternal(
          env.stream(),
          static_cast<c10::DeviceIndex>(env.device_index())))
    , device_(torch::kCUDA, static_cast<c10::DeviceIndex>(env.device_index())) {}

torch::Tensor TorchEnvView::obs() const {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    return torch::from_blob(
        env_.obs(),
        {static_cast<int64_t>(env_.total_cars()), static_cast<int64_t>(env_.obs_dim())},
        opts);
}

torch::Tensor TorchEnvView::obs_3d() const {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    return torch::from_blob(
        env_.obs(),
        {static_cast<int64_t>(env_.num_envs()),
         static_cast<int64_t>(env_.cars_per_env()),
         static_cast<int64_t>(env_.obs_dim())},
        opts);
}

torch::Tensor TorchEnvView::action_masks() const {
    const auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    return torch::from_blob(
        env_.action_masks(),
        {static_cast<int64_t>(env_.total_cars()), static_cast<int64_t>(env_.num_actions())},
        opts);
}

torch::Tensor TorchEnvView::parsed_actions() const {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    return torch::from_blob(
        env_.parsed_actions(),
        {static_cast<int64_t>(env_.total_cars()),
         static_cast<int64_t>(constants::ACTION_ELEM_COUNT)},
        opts);
}

torch::Tensor TorchEnvView::rewards() const {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    return torch::from_blob(
        env_.rewards(),
        {static_cast<int64_t>(env_.total_cars())},
        opts);
}

torch::Tensor TorchEnvView::rewards_2d() const {
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    return torch::from_blob(
        env_.rewards(),
        {static_cast<int64_t>(env_.num_envs()), static_cast<int64_t>(env_.cars_per_env())},
        opts);
}

torch::Tensor TorchEnvView::terminated() const {
    const auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    return torch::from_blob(
        env_.terminated(),
        {static_cast<int64_t>(env_.num_envs())},
        opts);
}

torch::Tensor TorchEnvView::truncated() const {
    const auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    return torch::from_blob(
        env_.truncated(),
        {static_cast<int64_t>(env_.num_envs())},
        opts);
}

torch::Tensor TorchEnvView::reset_mask() const {
    const auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    return torch::from_blob(
        env_.reset_mask(),
        {static_cast<int64_t>(env_.num_envs())},
        opts);
}

torch::Tensor TorchEnvView::delta_touches_i32() const {
    const auto opts = torch::TensorOptions().dtype(torch::kInt32).device(device_);
    return torch::from_blob(
        const_cast<int32_t*>(reinterpret_cast<const int32_t*>(env_.delta_touches())),
        {static_cast<int64_t>(env_.total_cars())},
        opts);
}

torch::Tensor TorchEnvView::is_goal() const {
    const auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    return torch::from_blob(
        const_cast<uint8_t*>(env_.is_goal()),
        {static_cast<int64_t>(env_.num_envs())},
        opts);
}

} // namespace gigalearn_cuda
