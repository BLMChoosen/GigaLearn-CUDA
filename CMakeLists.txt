cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA architectures")
endif()

project(GigaLearn-CUDA VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(GIGALEARN_ENABLE_TORCH "Enable LibTorch integration" OFF)
option(GIGALEARN_BUILD_TESTS "Build GigaLearn-CUDA tests" ON)
option(GIGALEARN_BUILD_BENCHMARKS "Build GigaLearn-CUDA benchmarks" ON)
set(GIGALEARN_ROCKETSIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../RocketSim" CACHE PATH "Path to RocketSim-CUDA repository")
set(GIGALEARN_ROCKETSIM_MODE "AUTO" CACHE STRING "RocketSim integration mode (AUTO, SUBDIRECTORY, PREBUILT, OFF)")
set_property(CACHE GIGALEARN_ROCKETSIM_MODE PROPERTY STRINGS "AUTO" "SUBDIRECTORY" "PREBUILT" "OFF")

find_package(CUDAToolkit REQUIRED)

set(_gigalearn_rocketsim_selected "OFF")
set(_gigalearn_rocketsim_cmakelists "${GIGALEARN_ROCKETSIM_DIR}/CMakeLists.txt")
set(_gigalearn_rocketsim_prebuilt_lib "${GIGALEARN_ROCKETSIM_DIR}/build/rocketsim_cuda_core.lib")
set(_gigalearn_rocketsim_include_dir "${GIGALEARN_ROCKETSIM_DIR}/include")

if(GIGALEARN_ROCKETSIM_MODE STREQUAL "AUTO")
    if(EXISTS "${_gigalearn_rocketsim_cmakelists}")
        find_package(Python 3.9 COMPONENTS Interpreter Development.Module QUIET)
        if(Python_FOUND)
            execute_process(
                COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                RESULT_VARIABLE _gigalearn_nanobind_res
                OUTPUT_VARIABLE _gigalearn_nanobind_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(_gigalearn_nanobind_res EQUAL 0 AND EXISTS "${_gigalearn_nanobind_dir}")
                set(_gigalearn_rocketsim_selected "SUBDIRECTORY")
            endif()
        endif()
    endif()

    if(_gigalearn_rocketsim_selected STREQUAL "OFF")
        if(CMAKE_BUILD_TYPE STREQUAL "Release" AND EXISTS "${_gigalearn_rocketsim_prebuilt_lib}")
            set(_gigalearn_rocketsim_selected "PREBUILT")
        endif()
    endif()
elseif(GIGALEARN_ROCKETSIM_MODE STREQUAL "SUBDIRECTORY")
    if(NOT EXISTS "${_gigalearn_rocketsim_cmakelists}")
        message(FATAL_ERROR "GIGALEARN_ROCKETSIM_MODE=SUBDIRECTORY requested, but CMakeLists.txt not found at: ${_gigalearn_rocketsim_cmakelists}")
    endif()
    set(_gigalearn_rocketsim_selected "SUBDIRECTORY")
elseif(GIGALEARN_ROCKETSIM_MODE STREQUAL "PREBUILT")
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR "GIGALEARN_ROCKETSIM_MODE=PREBUILT requires CMAKE_BUILD_TYPE=Release (got '${CMAKE_BUILD_TYPE}').")
    endif()
    if(NOT EXISTS "${_gigalearn_rocketsim_prebuilt_lib}")
        message(FATAL_ERROR "GIGALEARN_ROCKETSIM_MODE=PREBUILT requested, but library not found at: ${_gigalearn_rocketsim_prebuilt_lib}")
    endif()
    set(_gigalearn_rocketsim_selected "PREBUILT")
elseif(GIGALEARN_ROCKETSIM_MODE STREQUAL "OFF")
    set(_gigalearn_rocketsim_selected "OFF")
else()
    message(FATAL_ERROR "Invalid GIGALEARN_ROCKETSIM_MODE='${GIGALEARN_ROCKETSIM_MODE}'. Expected one of: AUTO, SUBDIRECTORY, PREBUILT, OFF.")
endif()

message(STATUS "GigaLearn-CUDA: RocketSim integration mode = ${_gigalearn_rocketsim_selected} (requested=${GIGALEARN_ROCKETSIM_MODE}, dir=${GIGALEARN_ROCKETSIM_DIR})")

set(_gigalearn_has_rocketsim 0)
if(_gigalearn_rocketsim_selected STREQUAL "SUBDIRECTORY")
    set(ROCKETSIM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${GIGALEARN_ROCKETSIM_DIR}" "${CMAKE_BINARY_DIR}/_deps/rocketsim")
    set(_gigalearn_has_rocketsim 1)
elseif(_gigalearn_rocketsim_selected STREQUAL "PREBUILT")
    add_library(rocketsim_cuda_core STATIC IMPORTED GLOBAL)
    set_target_properties(rocketsim_cuda_core PROPERTIES
        IMPORTED_LOCATION "${_gigalearn_rocketsim_prebuilt_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${_gigalearn_rocketsim_include_dir}"
    )
    target_link_libraries(rocketsim_cuda_core INTERFACE CUDA::cudart)
    add_library(RocketSim::CUDA ALIAS rocketsim_cuda_core)
    set(_gigalearn_has_rocketsim 1)
endif()

add_library(gigalearn_cuda_core STATIC
    src/runtime_probe.cu
)
add_library(GigaLearn::CUDA ALIAS gigalearn_cuda_core)

target_include_directories(gigalearn_cuda_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(gigalearn_cuda_core
    PUBLIC
        CUDA::cudart
)

if(MSVC)
    target_compile_options(gigalearn_cuda_core
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
            $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
    )
endif()

if(_gigalearn_has_rocketsim EQUAL 1)
    target_sources(gigalearn_cuda_core
        PRIVATE
            src/action_parser.cu
            src/obs_builder.cu
            src/state_setter.cu
            src/terminal_reward.cu
            src/env_set.cu
    )
    target_link_libraries(gigalearn_cuda_core PUBLIC RocketSim::CUDA)
endif()

set(_gigalearn_has_torch 0)
if(GIGALEARN_ENABLE_TORCH)
    find_package(Torch REQUIRED)
    target_link_libraries(gigalearn_cuda_core PUBLIC ${TORCH_LIBRARIES})
    if(DEFINED TORCH_INCLUDE_DIRS)
        target_include_directories(gigalearn_cuda_core PUBLIC ${TORCH_INCLUDE_DIRS})
    endif()
    set(_gigalearn_has_torch 1)
    message(STATUS "GigaLearn-CUDA: LibTorch enabled")
else()
    message(STATUS "GigaLearn-CUDA: LibTorch disabled (GIGALEARN_ENABLE_TORCH=OFF)")
endif()

target_compile_definitions(gigalearn_cuda_core
    PUBLIC
        GIGALEARN_HAS_ROCKETSIM=${_gigalearn_has_rocketsim}
        GIGALEARN_HAS_TORCH=${_gigalearn_has_torch}
)

if(GIGALEARN_BUILD_TESTS)
    enable_testing()
    add_executable(gigalearn_cuda_smoke
        tests/test_smoke.cu
    )
    target_link_libraries(gigalearn_cuda_smoke
        PRIVATE
            GigaLearn::CUDA
    )
    if(MSVC)
        target_compile_options(gigalearn_cuda_smoke
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
        )
    endif()
    add_test(NAME gigalearn_cuda_smoke COMMAND gigalearn_cuda_smoke)

    if(_gigalearn_has_rocketsim EQUAL 1)
        add_executable(gigalearn_cuda_parity
            tests/test_parity.cu
        )
        target_link_libraries(gigalearn_cuda_parity
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_parity
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
            )
        endif()
        add_test(NAME gigalearn_cuda_parity COMMAND gigalearn_cuda_parity)
    endif()
endif()

if(GIGALEARN_BUILD_BENCHMARKS AND _gigalearn_has_rocketsim EQUAL 1)
    add_executable(gigalearn_cuda_bench
        benchmarks/bench_rollout.cu
    )
    target_link_libraries(gigalearn_cuda_bench
        PRIVATE
            GigaLearn::CUDA
    )
    if(MSVC)
        target_compile_options(gigalearn_cuda_bench
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
        )
    endif()
endif()
