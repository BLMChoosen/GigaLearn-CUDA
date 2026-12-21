#pragma once

#include <cstdint>
#include <string>

namespace gigalearn_cuda {

struct RuntimeProbeResult {
    int cuda_device_count = 0;
    std::string device_name;
    int compute_major = 0;
    int compute_minor = 0;
    bool rocketsim_linked = false;
    bool torch_linked = false;
    uint32_t sim_envs_verified = 0;
    int cuda_error_code = 0;
    std::string cuda_error_message;
};

RuntimeProbeResult probe_runtime();

} // namespace gigalearn_cuda
