#include "gigalearn_cuda/distributed.hpp"

#include "gigalearn_cuda/common.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#ifdef GIGALEARN_ENABLE_NCCL
#include <nccl.h>
#endif

#include <chrono>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace gigalearn_cuda {

#ifdef GIGALEARN_ENABLE_NCCL

#define GIGALEARN_NCCL_CHECK(expr)                                                     \
    do {                                                                               \
        const ncclResult_t gigalearn_nccl_err_ = (expr);                               \
        if (gigalearn_nccl_err_ != ncclSuccess) {                                      \
            const char* const gigalearn_nccl_msg_ =                                    \
                ncclGetErrorString(gigalearn_nccl_err_);                               \
            throw std::runtime_error(                                                  \
                std::string("NCCL error at ") + __FILE__ + ":" +                       \
                std::to_string(__LINE__) + ": " +                                      \
                (gigalearn_nccl_msg_ ? gigalearn_nccl_msg_ : "Unknown NCCL error"));   \
        }                                                                              \
    } while (false)

namespace {

static_assert(sizeof(ncclUniqueId) == 128, "Unexpected ncclUniqueId size");

[[nodiscard]] ncclDataType_t to_nccl_dtype(torch::ScalarType dtype) {
    switch (dtype) {
    case torch::kFloat32:
        return ncclFloat32;
    case torch::kFloat16:
        return ncclFloat16;
    case torch::kBFloat16:
        return ncclBfloat16;
    case torch::kFloat64:
        return ncclFloat64;
    case torch::kInt32:
        return ncclInt32;
    case torch::kInt64:
        return ncclInt64;
    case torch::kUInt8:
        return ncclUint8;
    case torch::kInt8:
        return ncclInt8;
    default:
        throw std::invalid_argument(
            "Unsupported tensor scalar type for NCCL collective");
    }
}

[[nodiscard]] ncclUniqueId rendezvous_nccl_id(
    const std::filesystem::path& id_path,
    int rank)
{
    ncclUniqueId id{};
    if (rank == 0) {
        GIGALEARN_NCCL_CHECK(ncclGetUniqueId(&id));
        const auto parent = id_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        const std::filesystem::path tmp_path =
            id_path.string() + ".tmp." + std::to_string(rank);
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out.is_open()) {
                throw std::runtime_error(
                    "Failed to open temp NCCL ID file for writing: " + tmp_path.string());
            }
            out.write(reinterpret_cast<const char*>(&id), sizeof(id));
            out.flush();
            if (!out.good()) {
                throw std::runtime_error(
                    "Failed while writing temp NCCL ID file: " + tmp_path.string());
            }
        }
        std::filesystem::rename(tmp_path, id_path);
        return id;
    }

    constexpr auto kTimeout = std::chrono::seconds(30);
    constexpr auto kPollInterval = std::chrono::milliseconds(20);
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;

    while (std::chrono::steady_clock::now() < deadline) {
        std::error_code ec;
        if (std::filesystem::exists(id_path, ec) &&
            std::filesystem::file_size(id_path, ec) == sizeof(id)) {
            std::ifstream in(id_path, std::ios::binary);
            if (in.is_open()) {
                in.read(reinterpret_cast<char*>(&id), sizeof(id));
                if (in.gcount() == static_cast<std::streamsize>(sizeof(id))) {
                    return id;
                }
            }
        }
        std::this_thread::sleep_for(kPollInterval);
    }

    throw std::runtime_error(
        "Timed out after 30s waiting for NCCL unique ID file at: " + id_path.string());
}

} // namespace

struct DistributedContext::Impl {
    ncclComm_t comm = nullptr;
    cudaStream_t last_stream = nullptr;
    void* d_staging = nullptr;
    std::size_t staging_capacity = 0;
    uint8_t* d_barrier = nullptr;
};

#else

struct DistributedContext::Impl {};

#endif // GIGALEARN_ENABLE_NCCL

DistributedContext::DistributedContext(DistributedConfig config)
    : config_(std::move(config))
{
    if (config_.world_size < 1) {
        throw std::invalid_argument("DistributedConfig::world_size must be >= 1");
    }
    if (config_.rank < 0) {
        throw std::invalid_argument("DistributedConfig::rank must be >= 0");
    }
    if (config_.local_rank < 0) {
        throw std::invalid_argument("DistributedConfig::local_rank must be >= 0");
    }

#ifdef GIGALEARN_ENABLE_NCCL
    if (config_.world_size > 1) {
        if (config_.rank >= config_.world_size) {
            throw std::invalid_argument(
                "DistributedConfig::rank must be < DistributedConfig::world_size");
        }
        rank_ = config_.rank;
        local_rank_ = config_.local_rank;
        world_size_ = config_.world_size;

        const std::filesystem::path id_path = config_.nccl_id_file.empty()
            ? (std::filesystem::temp_directory_path() / "gigalearn_nccl_id.bin")
            : config_.nccl_id_file;

        GIGALEARN_CUDA_CHECK(cudaSetDevice(local_rank_));
        const ncclUniqueId id = rendezvous_nccl_id(id_path, rank_);

        impl_ = std::make_unique<Impl>();
        try {
            GIGALEARN_NCCL_CHECK(ncclCommInitRank(&impl_->comm, world_size_, id, rank_));
            GIGALEARN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&impl_->d_barrier), 1));
            GIGALEARN_CUDA_CHECK(cudaMemset(impl_->d_barrier, 0, 1));
        } catch (...) {
            shutdown(nullptr);
            throw;
        }
        distributed_ = true;
        return;
    }
#endif

    // Single-GPU or NCCL-disabled zero-overhead no-op mode.
    distributed_ = false;
    rank_ = 0;
    local_rank_ = 0;
    world_size_ = 1;
}

DistributedContext::~DistributedContext() noexcept {
    shutdown(nullptr);
}

DistributedContext::DistributedContext(DistributedContext&& other) noexcept
    : config_(std::move(other.config_))
    , distributed_(std::exchange(other.distributed_, false))
    , rank_(std::exchange(other.rank_, 0))
    , local_rank_(std::exchange(other.local_rank_, 0))
    , world_size_(std::exchange(other.world_size_, 1))
    , impl_(std::move(other.impl_)) {}

DistributedContext& DistributedContext::operator=(DistributedContext&& other) noexcept {
    if (this != &other) {
        shutdown(nullptr);
        config_ = std::move(other.config_);
        distributed_ = std::exchange(other.distributed_, false);
        rank_ = std::exchange(other.rank_, 0);
        local_rank_ = std::exchange(other.local_rank_, 0);
        world_size_ = std::exchange(other.world_size_, 1);
        impl_ = std::move(other.impl_);
    }
    return *this;
}

void DistributedContext::shutdown(cudaStream_t stream) noexcept {
#ifdef GIGALEARN_ENABLE_NCCL
    if (impl_) {
        (void)cudaSetDevice(local_rank_);
        cudaStream_t sync_stream = (stream != nullptr) ? stream : impl_->last_stream;
        if (sync_stream != nullptr) {
            (void)cudaStreamSynchronize(sync_stream);
        }
        if (impl_->d_barrier != nullptr) {
            (void)cudaFree(impl_->d_barrier);
            impl_->d_barrier = nullptr;
        }
        if (impl_->d_staging != nullptr) {
            (void)cudaFree(impl_->d_staging);
            impl_->d_staging = nullptr;
            impl_->staging_capacity = 0;
        }
        if (impl_->comm != nullptr) {
            (void)ncclCommDestroy(impl_->comm);
            impl_->comm = nullptr;
        }
        impl_->last_stream = nullptr;
        impl_.reset();
    }
#else
    (void)stream;
    impl_.reset();
#endif
    distributed_ = false;
}

void DistributedContext::broadcast_models(ModelSet& models, cudaStream_t stream) {
#ifdef GIGALEARN_ENABLE_NCCL
    if (!distributed_) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(local_rank_));
    cudaStream_t active_stream = (stream != nullptr)
        ? stream
        : c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(local_rank_)).stream();
    impl_->last_stream = active_stream;

    const std::vector<torch::Tensor> params = models.all_parameters();
    if (params.empty()) {
        return;
    }

    GIGALEARN_NCCL_CHECK(ncclGroupStart());
    try {
        for (const torch::Tensor& p : params) {
            if (!p.defined() || p.numel() == 0) {
                continue;
            }
            if (!p.is_cuda()) {
                throw std::invalid_argument(
                    "DistributedContext::broadcast_models requires CUDA tensors");
            }
            if (!p.is_contiguous()) {
                throw std::invalid_argument(
                    "DistributedContext::broadcast_models requires contiguous tensors");
            }
            GIGALEARN_NCCL_CHECK(ncclBroadcast(
                p.data_ptr(),
                p.data_ptr(),
                static_cast<size_t>(p.numel()),
                to_nccl_dtype(p.scalar_type()),
                /*root=*/0,
                impl_->comm,
                active_stream));
        }
    } catch (...) {
        (void)ncclGroupEnd();
        throw;
    }
    GIGALEARN_NCCL_CHECK(ncclGroupEnd());
#else
    (void)models;
    (void)stream;
#endif
}

void DistributedContext::allreduce_gradients(
    const std::vector<torch::Tensor>& params,
    cudaStream_t stream)
{
#ifdef GIGALEARN_ENABLE_NCCL
    if (!distributed_) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(local_rank_));
    cudaStream_t active_stream = (stream != nullptr)
        ? stream
        : c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(local_rank_)).stream();
    impl_->last_stream = active_stream;

    std::vector<torch::Tensor> grads;
    grads.reserve(params.size());
    for (const torch::Tensor& p : params) {
        if (!p.defined()) {
            continue;
        }
        const torch::Tensor g = p.grad();
        if (!g.defined() || g.numel() == 0) {
            continue;
        }
        if (!g.is_cuda()) {
            throw std::invalid_argument(
                "DistributedContext::allreduce_gradients requires CUDA gradients");
        }
        if (!g.is_contiguous()) {
            throw std::invalid_argument(
                "DistributedContext::allreduce_gradients requires contiguous gradients");
        }
        grads.push_back(g);
    }
    if (grads.empty()) {
        return;
    }

    GIGALEARN_NCCL_CHECK(ncclGroupStart());
    try {
        for (const torch::Tensor& g : grads) {
            GIGALEARN_NCCL_CHECK(ncclAllReduce(
                g.data_ptr(),
                g.data_ptr(),
                static_cast<size_t>(g.numel()),
                to_nccl_dtype(g.scalar_type()),
                ncclSum,
                impl_->comm,
                active_stream));
        }
    } catch (...) {
        (void)ncclGroupEnd();
        throw;
    }
    GIGALEARN_NCCL_CHECK(ncclGroupEnd());

    torch::NoGradGuard no_grad;
    const c10::cuda::CUDAStream ext_stream = c10::cuda::getStreamFromExternal(
        active_stream, static_cast<c10::DeviceIndex>(local_rank_));
    const c10::cuda::CUDAStreamGuard stream_guard(ext_stream);
    const double divisor = static_cast<double>(world_size_);
    for (torch::Tensor& g : grads) {
        g.div_(divisor);
    }
#else
    (void)params;
    (void)stream;
#endif
}

void DistributedContext::broadcast_bytes(
    void* data,
    std::size_t bytes,
    cudaStream_t stream)
{
#ifdef GIGALEARN_ENABLE_NCCL
    if (!distributed_ || bytes == 0) {
        return;
    }
    if (data == nullptr) {
        throw std::invalid_argument(
            "DistributedContext::broadcast_bytes: data pointer must be non-null");
    }
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(local_rank_));
    cudaStream_t active_stream = (stream != nullptr)
        ? stream
        : c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(local_rank_)).stream();
    impl_->last_stream = active_stream;

    if (bytes > impl_->staging_capacity) {
        void* new_buf = nullptr;
        GIGALEARN_CUDA_CHECK(cudaMalloc(&new_buf, bytes));
        if (impl_->d_staging != nullptr) {
            (void)cudaFree(impl_->d_staging);
        }
        impl_->d_staging = new_buf;
        impl_->staging_capacity = bytes;
    }

    if (rank_ == 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_staging, data, bytes, cudaMemcpyHostToDevice, active_stream));
    }

    GIGALEARN_NCCL_CHECK(ncclBroadcast(
        impl_->d_staging,
        impl_->d_staging,
        bytes,
        ncclUint8,
        /*root=*/0,
        impl_->comm,
        active_stream));

    if (rank_ > 0) {
        GIGALEARN_CUDA_CHECK(cudaMemcpyAsync(
            data, impl_->d_staging, bytes, cudaMemcpyDeviceToHost, active_stream));
    }

    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(active_stream));
#else
    (void)data;
    (void)bytes;
    (void)stream;
#endif
}

void DistributedContext::barrier(cudaStream_t stream) {
#ifdef GIGALEARN_ENABLE_NCCL
    if (!distributed_) {
        return;
    }
    c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(local_rank_));
    cudaStream_t active_stream = (stream != nullptr)
        ? stream
        : c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(local_rank_)).stream();
    impl_->last_stream = active_stream;

    GIGALEARN_NCCL_CHECK(ncclAllReduce(
        impl_->d_barrier,
        impl_->d_barrier,
        1,
        ncclUint8,
        ncclSum,
        impl_->comm,
        active_stream));
    GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(active_stream));
#else
    (void)stream;
#endif
}

} // namespace gigalearn_cuda
