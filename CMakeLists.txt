cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA architectures")
endif()

project(GigaLearn-CUDA VERSION 1.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(GIGALEARN_ENABLE_TORCH "Enable LibTorch integration" OFF)
option(GIGALEARN_ENABLE_NCCL "Enable NCCL multi-GPU support" OFF)
option(GIGALEARN_BUILD_TESTS "Build GigaLearn-CUDA tests" ON)
option(GIGALEARN_BUILD_BENCHMARKS "Build GigaLearn-CUDA benchmarks" ON)
set(GIGALEARN_ROCKETSIM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../RocketSim" CACHE PATH "Path to RocketSim-CUDA repository")
set(GIGALEARN_ROCKETSIM_MODE "AUTO" CACHE STRING "RocketSim integration mode (AUTO, SUBDIRECTORY, PREBUILT, OFF)")
set_property(CACHE GIGALEARN_ROCKETSIM_MODE PROPERTY STRINGS "AUTO" "SUBDIRECTORY" "PREBUILT" "OFF")

find_package(CUDAToolkit REQUIRED)

set(_gigalearn_rocketsim_selected "OFF")
set(_gigalearn_rocketsim_cmakelists "${GIGALEARN_ROCKETSIM_DIR}/CMakeLists.txt")
set(_gigalearn_rocketsim_prebuilt_lib "${GIGALEARN_ROCKETSIM_DIR}/build/${CMAKE_STATIC_LIBRARY_PREFIX}rocketsim_cuda_core${CMAKE_STATIC_LIBRARY_SUFFIX}")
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
    src/gae_kernel.cu
    src/welford_kernel.cu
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
else()
    target_compile_options(gigalearn_cuda_core
        PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
    )
endif()

if(_gigalearn_has_rocketsim EQUAL 1)
    target_sources(gigalearn_cuda_core
        PRIVATE
            src/action_parser.cu
            src/obs_builder.cu
            src/state_setter.cu
            src/mechanic_detector.cu
            src/replay_setter.cu
            src/terminal_reward.cu
            src/config.cpp
            src/env_set.cu
            src/rocketsimvis_sender.cpp
    )
    target_link_libraries(gigalearn_cuda_core PUBLIC RocketSim::CUDA)
    if(WIN32)
        target_link_libraries(gigalearn_cuda_core PUBLIC ws2_32)
    endif()

    # Phase 5B W2.1: offline inverse-dynamics data generator (IDG1 shards).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/id_data_main.cu")
        add_executable(gigalearn_cuda_id_data
            src/id_data_main.cu
        )
        target_link_libraries(gigalearn_cuda_id_data
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_id_data
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
            )
        else()
            target_compile_options(gigalearn_cuda_id_data
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
            )
        endif()
    endif()
endif()

set(_gigalearn_has_torch 0)
if(GIGALEARN_ENABLE_TORCH)
    # LibTorch's public/cuda.cmake mutates CMAKE_CUDA_ARCHITECTURES and CMAKE_CUDA_FLAGS*
    # (and Caffe2Targets.cmake injects bare /EHsc;/bigobj into INTERFACE_COMPILE_OPTIONS).
    # Save CUDA variables around find_package(Torch) and never link TORCH_LIBRARIES to .cu targets.
    if(DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(_gigalearn_had_cuda_architectures TRUE)
        set(_gigalearn_saved_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(_gigalearn_had_cuda_architectures FALSE)
    endif()
    set(_gigalearn_saved_cuda_flags "${CMAKE_CUDA_FLAGS}")
    set(_gigalearn_saved_cuda_flags_debug "${CMAKE_CUDA_FLAGS_DEBUG}")
    set(_gigalearn_saved_cuda_flags_release "${CMAKE_CUDA_FLAGS_RELEASE}")
    set(_gigalearn_saved_cuda_flags_relwithdebinfo "${CMAKE_CUDA_FLAGS_RELWITHDEBINFO}")
    set(_gigalearn_saved_cuda_flags_minsizerel "${CMAKE_CUDA_FLAGS_MINSIZEREL}")
    if(DEFINED CUDA_PROPAGATE_HOST_FLAGS_BLOCKLIST)
        set(_gigalearn_had_cuda_blocklist TRUE)
        set(_gigalearn_saved_cuda_blocklist "${CUDA_PROPAGATE_HOST_FLAGS_BLOCKLIST}")
    else()
        set(_gigalearn_had_cuda_blocklist FALSE)
    endif()

    find_package(Torch REQUIRED)

    if(_gigalearn_had_cuda_architectures)
        set(CMAKE_CUDA_ARCHITECTURES "${_gigalearn_saved_cuda_architectures}")
    else()
        unset(CMAKE_CUDA_ARCHITECTURES)
    endif()
    set(CMAKE_CUDA_FLAGS "${_gigalearn_saved_cuda_flags}")
    set(CMAKE_CUDA_FLAGS_DEBUG "${_gigalearn_saved_cuda_flags_debug}")
    set(CMAKE_CUDA_FLAGS_RELEASE "${_gigalearn_saved_cuda_flags_release}")
    set(CMAKE_CUDA_FLAGS_RELWITHDEBINFO "${_gigalearn_saved_cuda_flags_relwithdebinfo}")
    set(CMAKE_CUDA_FLAGS_MINSIZEREL "${_gigalearn_saved_cuda_flags_minsizerel}")
    if(_gigalearn_had_cuda_blocklist)
        set(CUDA_PROPAGATE_HOST_FLAGS_BLOCKLIST "${_gigalearn_saved_cuda_blocklist}")
    else()
        unset(CUDA_PROPAGATE_HOST_FLAGS_BLOCKLIST)
    endif()

    if(DEFINED TORCH_INSTALL_PREFIX AND EXISTS "${TORCH_INSTALL_PREFIX}/lib")
        set(_gigalearn_torch_lib_dir "${TORCH_INSTALL_PREFIX}/lib")
    elseif(DEFINED Torch_DIR)
        get_filename_component(_gigalearn_torch_prefix "${Torch_DIR}/../../.." ABSOLUTE)
        set(_gigalearn_torch_lib_dir "${_gigalearn_torch_prefix}/lib")
    else()
        set(_gigalearn_torch_lib_dir "")
    endif()

    if(DEFINED CUDAToolkit_LIBRARY_DIR)
        get_filename_component(_gigalearn_cuda_cupti_dir "${CUDAToolkit_LIBRARY_DIR}/../../extras/CUPTI/lib/x64" ABSOLUTE)
    else()
        set(_gigalearn_cuda_cupti_dir "")
    endif()

    function(gigalearn_copy_torch_dlls target_name)
        if(WIN32 AND _gigalearn_torch_lib_dir AND EXISTS "${_gigalearn_torch_lib_dir}")
            file(GLOB _gigalearn_torch_dlls CONFIGURE_DEPENDS "${_gigalearn_torch_lib_dir}/*.dll")
            if(_gigalearn_torch_dlls)
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        ${_gigalearn_torch_dlls}
                        $<TARGET_FILE_DIR:${target_name}>
                    COMMAND_EXPAND_LISTS
                    COMMENT "Copying LibTorch runtime DLLs for ${target_name}"
                )
            endif()
        endif()
        if(WIN32 AND _gigalearn_cuda_cupti_dir AND EXISTS "${_gigalearn_cuda_cupti_dir}")
            file(GLOB _gigalearn_cupti_dlls CONFIGURE_DEPENDS "${_gigalearn_cuda_cupti_dir}/cupti64_*.dll")
            if(_gigalearn_cupti_dlls)
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        ${_gigalearn_cupti_dlls}
                        $<TARGET_FILE_DIR:${target_name}>
                    COMMAND_EXPAND_LISTS
                    COMMENT "Copying CUDA CUPTI runtime DLLs for ${target_name}"
                )
            endif()
        endif()
    endfunction()

    set(_gigalearn_has_torch 1)
    message(STATUS "GigaLearn-CUDA: LibTorch enabled (prefix=${TORCH_INSTALL_PREFIX})")
else()
    message(STATUS "GigaLearn-CUDA: LibTorch disabled (GIGALEARN_ENABLE_TORCH=OFF)")
endif()

target_compile_definitions(gigalearn_cuda_core
    PUBLIC
        GIGALEARN_HAS_ROCKETSIM=${_gigalearn_has_rocketsim}
        GIGALEARN_HAS_TORCH=${_gigalearn_has_torch}
)

if(GIGALEARN_ENABLE_TORCH AND _gigalearn_has_rocketsim EQUAL 1)
    add_library(gigalearn_cuda_torch STATIC
        src/torch_env_view.cpp
        src/models.cpp
        src/experience_buffer.cpp
        src/gae.cpp
        src/welford_stat.cpp
        src/ppo_learner.cpp
        src/policy_version_manager.cpp
        src/distributed.cpp
        src/learner.cpp
    )
    add_library(GigaLearn::Torch ALIAS gigalearn_cuda_torch)

    target_link_libraries(gigalearn_cuda_torch
        PUBLIC
            GigaLearn::CUDA
            ${TORCH_LIBRARIES}
    )
    if(DEFINED TORCH_INCLUDE_DIRS)
        target_include_directories(gigalearn_cuda_torch PUBLIC ${TORCH_INCLUDE_DIRS})
    endif()
    if(GIGALEARN_ENABLE_NCCL)
        find_path(NCCL_INCLUDE_DIR nccl.h)
        find_library(NCCL_LIBRARY nccl)
        if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
            message(FATAL_ERROR "GIGALEARN_ENABLE_NCCL=ON requested, but NCCL (nccl.h / libnccl) was not found.")
        endif()
        target_compile_definitions(gigalearn_cuda_torch PUBLIC GIGALEARN_ENABLE_NCCL=1)
        target_include_directories(gigalearn_cuda_torch PUBLIC ${NCCL_INCLUDE_DIR})
        target_link_libraries(gigalearn_cuda_torch PUBLIC ${NCCL_LIBRARY})
        message(STATUS "GigaLearn-CUDA: NCCL enabled (include=${NCCL_INCLUDE_DIR}, lib=${NCCL_LIBRARY})")
    endif()
    if(MSVC)
        target_compile_options(gigalearn_cuda_torch
            PUBLIC
                $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
        )
    else()
        target_compile_options(gigalearn_cuda_torch
            PUBLIC
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
        )
    endif()

    add_executable(gigalearn_cuda_train
        src/train_main.cpp
    )
    target_link_libraries(gigalearn_cuda_train
        PRIVATE
            GigaLearn::Torch
    )
    if(MSVC)
        target_compile_options(gigalearn_cuda_train
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
        )
    else()
        target_compile_options(gigalearn_cuda_train
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
        )
    endif()
    gigalearn_copy_torch_dlls(gigalearn_cuda_train)
endif()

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
    else()
        target_compile_options(gigalearn_cuda_smoke
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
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
        else()
            target_compile_options(gigalearn_cuda_parity
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
            )
        endif()
        add_test(NAME gigalearn_cuda_parity COMMAND gigalearn_cuda_parity)

        add_executable(gigalearn_cuda_phase4
            tests/test_phase4.cu
        )
        target_link_libraries(gigalearn_cuda_phase4
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_phase4
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
            )
        else()
            target_compile_options(gigalearn_cuda_phase4
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
            )
        endif()
        add_test(NAME gigalearn_cuda_phase4 COMMAND gigalearn_cuda_phase4)

        add_executable(gigalearn_cuda_phase5
            tests/test_phase5.cu
            tests/phase5_setters.cu
            tests/phase5_detectors.cu
        )
        target_link_libraries(gigalearn_cuda_phase5
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_phase5
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
            )
        else()
            target_compile_options(gigalearn_cuda_phase5
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
            )
        endif()
        add_test(NAME gigalearn_cuda_phase5 COMMAND gigalearn_cuda_phase5)

        add_executable(gigalearn_cuda_phase5c
            tests/test_phase5c.cu
        )
        target_link_libraries(gigalearn_cuda_phase5c
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_phase5c
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
                    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler -Xcompiler=/utf-8,/permissive-,/Zc:__cplusplus,/EHsc>
            )
        else()
            target_compile_options(gigalearn_cuda_phase5c
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
            )
        endif()
        add_test(NAME gigalearn_cuda_phase5c COMMAND gigalearn_cuda_phase5c)

        add_executable(gigalearn_cuda_vis_test
            tests/test_vis_sender.cpp
        )
        target_link_libraries(gigalearn_cuda_vis_test
            PRIVATE
                GigaLearn::CUDA
        )
        if(MSVC)
            target_compile_options(gigalearn_cuda_vis_test
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc>
            )
        else()
            target_compile_options(gigalearn_cuda_vis_test
                PRIVATE
                    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
            )
        endif()
        add_test(NAME gigalearn_cuda_vis_test COMMAND gigalearn_cuda_vis_test)

        if(GIGALEARN_ENABLE_TORCH)
            add_executable(gigalearn_cuda_torch_test
                tests/test_torch_integration.cpp
            )
            target_link_libraries(gigalearn_cuda_torch_test
                PRIVATE
                    GigaLearn::Torch
            )
            if(MSVC)
                target_compile_options(gigalearn_cuda_torch_test
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
                )
            else()
                target_compile_options(gigalearn_cuda_torch_test
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                )
            endif()
            gigalearn_copy_torch_dlls(gigalearn_cuda_torch_test)
            add_test(NAME gigalearn_cuda_torch_test COMMAND gigalearn_cuda_torch_test)
            add_executable(gigalearn_cuda_phase4_torch
                tests/test_phase4_torch.cpp
            )
            target_link_libraries(gigalearn_cuda_phase4_torch
                PRIVATE
                    GigaLearn::Torch
            )
            if(MSVC)
                target_compile_options(gigalearn_cuda_phase4_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
                )
            else()
                target_compile_options(gigalearn_cuda_phase4_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                )
            endif()
            gigalearn_copy_torch_dlls(gigalearn_cuda_phase4_torch)
            add_test(NAME gigalearn_cuda_phase4_torch COMMAND gigalearn_cuda_phase4_torch)

            add_executable(gigalearn_cuda_phase5_torch
                tests/test_phase5_torch.cpp
            )
            target_link_libraries(gigalearn_cuda_phase5_torch
                PRIVATE
                    GigaLearn::Torch
            )
            if(MSVC)
                target_compile_options(gigalearn_cuda_phase5_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
                )
            else()
                target_compile_options(gigalearn_cuda_phase5_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                )
            endif()
            gigalearn_copy_torch_dlls(gigalearn_cuda_phase5_torch)
            add_test(NAME gigalearn_cuda_phase5_torch COMMAND gigalearn_cuda_phase5_torch)

            add_executable(gigalearn_cuda_phase5b_torch
                tests/test_phase5b_torch.cpp
            )
            target_link_libraries(gigalearn_cuda_phase5b_torch
                PRIVATE
                    GigaLearn::Torch
            )
            if(MSVC)
                target_compile_options(gigalearn_cuda_phase5b_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
                )
            else()
                target_compile_options(gigalearn_cuda_phase5b_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                )
            endif()
            gigalearn_copy_torch_dlls(gigalearn_cuda_phase5b_torch)
            add_test(NAME gigalearn_cuda_phase5b_torch COMMAND gigalearn_cuda_phase5b_torch)

            add_executable(gigalearn_cuda_phase5c_torch
                tests/test_phase5c_torch.cpp
            )
            target_link_libraries(gigalearn_cuda_phase5c_torch
                PRIVATE
                    GigaLearn::Torch
            )
            if(MSVC)
                target_compile_options(gigalearn_cuda_phase5c_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj>
                )
            else()
                target_compile_options(gigalearn_cuda_phase5c_torch
                    PRIVATE
                        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                )
            endif()
            gigalearn_copy_torch_dlls(gigalearn_cuda_phase5c_torch)
            add_test(NAME gigalearn_cuda_phase5c_torch COMMAND gigalearn_cuda_phase5c_torch)
        endif()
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
    else()
        target_compile_options(gigalearn_cuda_bench
            PRIVATE
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -fPIC>
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-O3,-Wall,-Wextra,-fPIC>
        )
    endif()
endif()
