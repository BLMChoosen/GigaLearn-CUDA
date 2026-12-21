#pragma once

#include <string_view>

#define GIGALEARN_CUDA_VERSION_MAJOR 0
#define GIGALEARN_CUDA_VERSION_MINOR 1
#define GIGALEARN_CUDA_VERSION_PATCH 0
#define GIGALEARN_CUDA_VERSION_STRING "0.1.0"

namespace gigalearn_cuda {

inline constexpr int kVersionMajor = GIGALEARN_CUDA_VERSION_MAJOR;
inline constexpr int kVersionMinor = GIGALEARN_CUDA_VERSION_MINOR;
inline constexpr int kVersionPatch = GIGALEARN_CUDA_VERSION_PATCH;
inline constexpr std::string_view kVersionString = GIGALEARN_CUDA_VERSION_STRING;

} // namespace gigalearn_cuda
