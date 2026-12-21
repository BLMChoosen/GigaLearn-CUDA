#include "gigalearn_cuda/runtime_probe.cuh"
#include "gigalearn_cuda/version.hpp"

#include <iostream>

int main() {
    const gigalearn_cuda::RuntimeProbeResult result = gigalearn_cuda::probe_runtime();

    std::cout << "GigaLearn-CUDA v" << gigalearn_cuda::kVersionString << "\n"
              << "  cuda_device_count : " << result.cuda_device_count << "\n"
              << "  device_name       : " << result.device_name << "\n"
              << "  compute_cap       : sm_" << result.compute_major << result.compute_minor << "\n"
              << "  rocketsim_linked  : " << (result.rocketsim_linked ? "true" : "false") << "\n"
              << "  torch_linked      : " << (result.torch_linked ? "true" : "false") << "\n"
              << "  sim_envs_verified : " << result.sim_envs_verified << "\n"
              << "  cuda_error_code   : " << result.cuda_error_code << "\n";

    if (!result.cuda_error_message.empty()) {
        std::cout << "  cuda_error_msg    : " << result.cuda_error_message << "\n";
    }

    if (result.cuda_error_code != 0) {
        std::cerr << "FAILED: CUDA error code " << result.cuda_error_code
                  << " (" << result.cuda_error_message << ")\n";
        return 1;
    }

    if (result.cuda_device_count < 1) {
        std::cerr << "FAILED: expected cuda_device_count >= 1, got "
                  << result.cuda_device_count << "\n";
        return 1;
    }

    if (result.compute_major < 7) {
        std::cerr << "FAILED: expected compute_major >= 7, got "
                  << result.compute_major << "\n";
        return 1;
    }

    if (result.rocketsim_linked && result.sim_envs_verified != 4) {
        std::cerr << "FAILED: expected sim_envs_verified == 4 when RocketSim is linked, got "
                  << result.sim_envs_verified << "\n";
        return 1;
    }

    return 0;
}
