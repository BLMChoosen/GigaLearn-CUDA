#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#define GIGALEARN_CUDA_CHECK(expr)                                                     \
    do {                                                                               \
        const cudaError_t gigalearn_cuda_err_ = (expr);                                \
        if (gigalearn_cuda_err_ != cudaSuccess) {                                      \
            const char* const gigalearn_cuda_msg_ =                                    \
                cudaGetErrorString(gigalearn_cuda_err_);                               \
            throw std::runtime_error(                                                  \
                std::string("CUDA error at ") + __FILE__ + ":" +                       \
                std::to_string(__LINE__) + ": " +                                      \
                (gigalearn_cuda_msg_ ? gigalearn_cuda_msg_ : "Unknown CUDA error"));   \
        }                                                                              \
    } while (false)

namespace gigalearn_cuda {

struct Float3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

namespace constants {

inline constexpr float TICK_RATE = 120.0f;
inline constexpr float DELTA_TIME = 1.0f / TICK_RATE;

inline constexpr float SIDE_WALL_X = 4096.0f;
inline constexpr float BACK_WALL_Y = 5120.0f;
inline constexpr float CEILING_Z = 2044.0f;
inline constexpr float BACK_NET_Y = 6000.0f;
inline constexpr float GOAL_HEIGHT = 642.775f;

inline constexpr Float3 BLUE_GOAL_BACK{0.0f, -6000.0f, 321.3875f};
inline constexpr Float3 ORANGE_GOAL_BACK{0.0f, 6000.0f, 321.3875f};

inline constexpr float CAR_MAX_SPEED = 2300.0f;
inline constexpr float BALL_MAX_SPEED = 6000.0f;
inline constexpr float CAR_MAX_ANG_VEL = 5.5f;

inline constexpr float BALL_RADIUS = 91.25f;
inline constexpr float BOOST_MAX = 100.0f;
inline constexpr float DOUBLEJUMP_MAX_DELAY = 1.25f;

inline constexpr uint32_t MAX_BOOST_PADS = 34;
inline constexpr uint32_t MAX_CARS_PER_ENV = 8;
inline constexpr uint32_t NUM_DISCRETE_ACTIONS = 90;
inline constexpr uint32_t ACTION_ELEM_COUNT = 8;

// Exact permutation mapping GigaLearn-Original CommonValues::BOOST_LOCATIONS index -> RocketSim SOCCAR_BOOST_PADS index.
#if defined(__CUDA_ARCH__)
__device__ static constexpr uint8_t BLUE_TO_RLGYM_PAD_ORDER[MAX_BOOST_PADS] = {
#else
inline constexpr uint8_t BLUE_TO_RLGYM_PAD_ORDER[MAX_BOOST_PADS] = {
#endif
    6, 7, 8, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 19,
    20, 1, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 2, 3, 31, 32, 33
};

#if defined(__CUDA_ARCH__)
__device__ static constexpr uint8_t ORANGE_TO_RLGYM_PAD_ORDER[MAX_BOOST_PADS] = {
#else
inline constexpr uint8_t ORANGE_TO_RLGYM_PAD_ORDER[MAX_BOOST_PADS] = {
#endif
    33, 32, 31, 3, 2, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 1, 20,
    19, 0, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 5, 4, 8, 7, 6
};

} // namespace constants

__host__ __device__ constexpr bool has_flip_or_jump(
    uint8_t is_on_ground,
    uint8_t has_flipped,
    uint8_t has_double_jumped,
    float air_time_since_jump) noexcept
{
    return (is_on_ground != 0) ||
           ((has_flipped == 0) && (has_double_jumped == 0) &&
            (air_time_since_jump < constants::DOUBLEJUMP_MAX_DELAY));
}

class CudaStream {
public:
    CudaStream() {
        GIGALEARN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    explicit CudaStream(int device_id) {
        GIGALEARN_CUDA_CHECK(cudaSetDevice(device_id));
        GIGALEARN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    ~CudaStream() noexcept {
        reset();
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept
        : stream_(std::exchange(other.stream_, nullptr)) {}

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    [[nodiscard]] bool valid() const noexcept { return stream_ != nullptr; }

    void synchronize() const {
        GIGALEARN_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaGraphHandle {
public:
    CudaGraphHandle() noexcept = default;

    ~CudaGraphHandle() noexcept {
        reset();
    }

    CudaGraphHandle(const CudaGraphHandle&) = delete;
    CudaGraphHandle& operator=(const CudaGraphHandle&) = delete;

    CudaGraphHandle(CudaGraphHandle&& other) noexcept
        : graph_(std::exchange(other.graph_, nullptr))
        , exec_(std::exchange(other.exec_, nullptr)) {}

    CudaGraphHandle& operator=(CudaGraphHandle&& other) noexcept {
        if (this != &other) {
            reset();
            graph_ = std::exchange(other.graph_, nullptr);
            exec_ = std::exchange(other.exec_, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (exec_ != nullptr) {
            cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
        if (graph_ != nullptr) {
            cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
    }

    void instantiate(cudaGraph_t graph) {
        reset();
        graph_ = graph;
        if (graph_ != nullptr) {
            GIGALEARN_CUDA_CHECK(cudaGraphInstantiate(&exec_, graph_, 0));
        }
    }

    void launch(cudaStream_t stream) const {
        if (exec_ == nullptr) {
            throw std::logic_error("CudaGraphHandle::launch called on uninitialized graph");
        }
        GIGALEARN_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    }

    [[nodiscard]] cudaGraph_t graph() const noexcept { return graph_; }
    [[nodiscard]] cudaGraphExec_t exec() const noexcept { return exec_; }
    [[nodiscard]] bool valid() const noexcept { return exec_ != nullptr; }
    [[nodiscard]] explicit operator bool() const noexcept { return valid(); }

private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;

    explicit DeviceBuffer(std::size_t count) {
        allocate(count);
    }

    ~DeviceBuffer() noexcept {
        free();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : d_ptr_(std::exchange(other.d_ptr_, nullptr))
        , count_(std::exchange(other.count_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free();
            d_ptr_ = std::exchange(other.d_ptr_, nullptr);
            count_ = std::exchange(other.count_, 0);
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (count == 0) {
            free();
            return;
        }
        if (count == count_ && d_ptr_ != nullptr) {
            return;
        }
        if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(T)) {
            throw std::overflow_error("DeviceBuffer allocation byte size overflow");
        }
        T* new_ptr = nullptr;
        GIGALEARN_CUDA_CHECK(
            cudaMalloc(reinterpret_cast<void**>(&new_ptr), count * sizeof(T)));
        free();
        d_ptr_ = new_ptr;
        count_ = count;
    }

    void zero_async(cudaStream_t stream) {
        if (d_ptr_ != nullptr && count_ > 0) {
            GIGALEARN_CUDA_CHECK(cudaMemsetAsync(d_ptr_, 0, bytes(), stream));
        }
    }

    void free() noexcept {
        if (d_ptr_ != nullptr) {
            cudaFree(d_ptr_);
            d_ptr_ = nullptr;
            count_ = 0;
        }
    }

    [[nodiscard]] T* data() noexcept { return d_ptr_; }
    [[nodiscard]] const T* data() const noexcept { return d_ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t bytes() const noexcept { return count_ * sizeof(T); }
    [[nodiscard]] explicit operator bool() const noexcept { return d_ptr_ != nullptr; }

private:
    T* d_ptr_ = nullptr;
    std::size_t count_ = 0;
};

} // namespace gigalearn_cuda
