#include "gigalearn_cuda/runtime_probe.cuh"
#include "gigalearn_cuda/version.hpp"

#include <cuda_runtime.h>

#if GIGALEARN_HAS_ROCKETSIM
#include <rocketsim_cuda/sim_context.cuh>
#endif

namespace gigalearn_cuda {

namespace {

void record_cuda_error(RuntimeProbeResult& result, cudaError_t err) {
    if (err != cudaSuccess && result.cuda_error_code == 0) {
        result.cuda_error_code = static_cast<int>(err);
        const char* msg = cudaGetErrorString(err);
        result.cuda_error_message = msg ? msg : "Unknown CUDA error";
    }
}

} // namespace

RuntimeProbeResult probe_runtime() {
    RuntimeProbeResult result;
    result.rocketsim_linked = (GIGALEARN_HAS_ROCKETSIM != 0);
    result.torch_linked = (GIGALEARN_HAS_TORCH != 0);

    cudaError_t err = cudaGetDeviceCount(&result.cuda_device_count);
    if (err != cudaSuccess) {
        record_cuda_error(result, err);
        return result;
    }

    if (result.cuda_device_count <= 0) {
        return result;
    }

    cudaDeviceProp props{};
    err = cudaGetDeviceProperties(&props, 0);
    if (err != cudaSuccess) {
        record_cuda_error(result, err);
        return result;
    }

    result.device_name = props.name;
    result.compute_major = props.major;
    result.compute_minor = props.minor;

#if GIGALEARN_HAS_ROCKETSIM
    cudaStream_t stream = nullptr;
    err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        record_cuda_error(result, err);
        return result;
    }

    {
        rocketsim_cuda::SimContext ctx(4, 2, stream);
        ctx.ResetToDefault();
        ctx.Step();

        err = cudaStreamSynchronize(stream);
        record_cuda_error(result, err);

        err = cudaGetLastError();
        record_cuda_error(result, err);

        if (result.cuda_error_code == 0) {
            result.sim_envs_verified = ctx.GetNumEnvs();
        }
    }

    err = cudaStreamDestroy(stream);
    record_cuda_error(result, err);
#else
    err = cudaGetLastError();
    record_cuda_error(result, err);
#endif

    return result;
}

} // namespace gigalearn_cuda
