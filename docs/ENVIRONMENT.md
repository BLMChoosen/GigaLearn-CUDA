# Environment & Toolchain Audit

This document records the exact hardware, compiler, CUDA Toolkit, CMake, LibTorch, and `RocketSim-CUDA` integration status audited on disk for `GigaLearn-CUDA` (Phase 0/Phase 1), along with reproducible Windows PowerShell 5.1 build and test commands.

---

## Audited Hardware & Toolchain Versions

Verified on `2026-12-21` directly via Visual Studio Developer Shell and CLI tools on Windows (`win_amd64`):

| Component | Verified Value | Path / Notes |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 5060` (`8151 MiB` VRAM) | Compute Capability `12.0` (`sm_120`, Blackwell) |
| **NVIDIA Driver** | `621.24` | Verified via `nvidia-smi` |
| **CUDA Toolkit** | `13.4` (`V13.4.92`, `cuda_13.4.r13.4/compiler.38855100_0`) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe` (only `v13.4` is installed under `CUDA\`) |
| **Visual Studio** | Visual Studio Build Tools `18.9.2` (`18.9.12120.119`) | `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools` |
| **MSVC Toolset** | `14.51.36231` (`VCToolsVersion`) | Requires `Enter-VsDevShell` in PowerShell (not in default `PATH`) |
| **C/C++ Compiler** | `cl.exe` `19.51.36256` (`x64`) | Invoked with `/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc` |
| **CMake** | `4.4.3` | `C:\Users\Choosen\AppData\Local\Programs\Python\Python314\Scripts\cmake.exe` |
| **Ninja** | `1.13.2.git.kitware.jobserver-pipe-1` | `C:\Users\Choosen\AppData\Local\Programs\Python\Python314\Scripts\ninja.exe` |
| **Python + `nanobind`** | Python `3.14.7` (`nanobind` installed in site-packages) | System Python enables `RocketSim` `SUBDIRECTORY` mode |
| **Git** | `2.55.0.windows.5` | Clean `main` branch (`GigaLearn-CUDA`) |

### Compiler & CUDA Flags Applied in `CMakeLists.txt`

1. **Default `CMAKE_CUDA_ARCHITECTURES="120"`:** Set in `GigaLearn-CUDA/CMakeLists.txt` (lines `3–5`) **before** `project(GigaLearn-CUDA ...)` whenever neither `CMAKE_CUDA_ARCHITECTURES` nor `ENV{CUDAARCHS}` is set. Both `GigaLearn-CUDA` and `RocketSim` (when included via `add_subdirectory`) inherit `sm_120` cleanly instead of compiling fatbinaries across `75;80;86;89;90;120`.
2. **`-allow-unsupported-compiler`:** `nvcc 13.4` requires `-allow-unsupported-compiler` when paired with MSVC toolset `14.51` (`cl.exe` `19.51.36256`). `GigaLearn-CUDA/CMakeLists.txt` passes this flag automatically on `gigalearn_cuda_core` (line `109`) as well as `gigalearn_cuda_smoke` (line `157`), `gigalearn_cuda_parity` (line `174`), and `gigalearn_cuda_bench` (line `193`); `RocketSim/CMakeLists.txt` passes it on line `36`.
3. **Strict IEEE-754 Parity in `RocketSim`:** `RocketSim/CMakeLists.txt` compiles its physics kernels with `--fmad=false --prec-div=true --prec-sqrt=true -ftz=false` so GPU physics matches `RocketSim-Original` CPU Bullet3 tolerances.

---

## LibTorch Audit & CUDA 13 Compatibility

### Current Local Status

- **No global standalone C++ LibTorch** exists at `C:\libtorch` or system library paths on this workstation.
- **`RLGym-CUDA\.venv` contains a Python wheel PyTorch:**
  - Path: `C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.venv\Lib\site-packages\torch\share\cmake\Torch\TorchConfig.cmake`
  - Verified version: **`torch 2.11.0+cu128`** (`torch.version.cuda == "12.8"`).
  - **Why Phase 0/Phase 1 does NOT link `RLGym-CUDA\.venv`'s Torch:** That wheel is compiled against **CUDA 12.8** (`cudart64_12.dll`, `cublas64_12.dll`), whereas the system CUDA Toolkit and `nvcc` are **CUDA 13.4** (`cudart64_13.dll`). Linking a CUDA 12.8 `torch_cuda.lib` into a CUDA 13.4 binary creates an ABI and runtime DLL mismatch (`cudart64_12.dll` vs `cudart64_13.dll`).

### Phase 0/Phase 1 Default & Phase 2 Activation

- **`GIGALEARN_ENABLE_TORCH` defaults to `OFF`** in `GigaLearn-CUDA/CMakeLists.txt` (line `17`). This keeps Phase 0 and Phase 1 (`C++20` + `CUDA 13.4` + `RocketSim::CUDA` `GpuEnvSet` rollout pipeline, smoke/parity tests, and rollout benchmark) 100% self-contained, reproducible, and passing today.
- **How to enable LibTorch for Phase 2 (`PPOLearner` / `ModelSet`):**
  1. Download the official Windows **CUDA 13.x** (`cu130` or matching CUDA 13 release/nightly) C++ LibTorch archive (`libtorch-win-shared-with-deps-*.zip`) from PyTorch (`https://pytorch.org/get-started/locally/`) and extract it to a standalone directory (for example, `C:\libtorch-cu13`).
  2. Configure `GigaLearn-CUDA` with `GIGALEARN_ENABLE_TORCH=ON` and `CMAKE_PREFIX_PATH` pointing to the extracted root:

     ```powershell
     cmake --preset win-x64-ninja-release `
       -DGIGALEARN_ENABLE_TORCH=ON `
       -DCMAKE_PREFIX_PATH="C:\libtorch-cu13"
     cmake --build --preset win-x64-ninja-release
     ```

  3. On Windows, ensure `C:\libtorch-cu13\lib` is on `$env:PATH` (or add a CMake `POST_BUILD` DLL copy rule for `$<TARGET_FILE_DIR:...>`) before running `ctest --preset win-x64-ninja-release --output-on-failure`.
  4. Verify `gigalearn_cuda_smoke` reports `torch_linked : true`.

---

## `RocketSim-CUDA` Integration Details

`GigaLearn-CUDA/CMakeLists.txt` (lines `20–88`) supports four explicit modes via `-DGIGALEARN_ROCKETSIM_MODE=<MODE>` (with `GIGALEARN_ROCKETSIM_DIR` defaulting to `../RocketSim`):

| Mode | Selection Rule | Behavior & Caveats |
| :--- | :--- | :--- |
| **`AUTO`** *(default)* | Selects `SUBDIRECTORY` if `../RocketSim/CMakeLists.txt`, Python `>= 3.9`, and `nanobind` are found; else `PREBUILT` if `Release` and `rocketsim_cuda_core.lib` exists; else `OFF` | Currently resolves to **`SUBDIRECTORY`** on this workstation |
| **`SUBDIRECTORY`** | Explicit `add_subdirectory` of `GIGALEARN_ROCKETSIM_DIR` | Sets `ROCKETSIM_BUILD_TESTS OFF CACHE BOOL "" FORCE` to skip `rocketsim_cpu`, Bullet3, differential harness, and unit tests; builds `RocketSim::CUDA` (`rocketsim_cuda_core`) natively for `sm_120` |
| **`PREBUILT`** | Imports `../RocketSim/build/rocketsim_cuda_core.lib` (`Release` only) | Fails fast if `CMAKE_BUILD_TYPE != Release`; note that the prebuilt archive on disk was compiled for `sm_75` (`CUDA 12.8`) rather than native `sm_120` |
| **`OFF`** | Disables `RocketSim::CUDA` (`GIGALEARN_HAS_ROCKETSIM=0`) | Builds `gigalearn_cuda_core` and `gigalearn_cuda_smoke` with CUDA device probe only (omitting `GpuEnvSet`, `gigalearn_cuda_parity`, and `gigalearn_cuda_bench`) |

### Important CMake Findings in `../RocketSim/CMakeLists.txt`

1. **Out-of-Tree `binary_dir` Required:** Because `../RocketSim` sits outside `GigaLearn-CUDA`'s source tree, `GigaLearn-CUDA/CMakeLists.txt` (line `77`) explicitly supplies the second `binary_dir` argument:
   ```cmake
   add_subdirectory("${GIGALEARN_ROCKETSIM_DIR}" "${CMAKE_BINARY_DIR}/_deps/rocketsim")
   ```
2. **Upstream `ROCKETSIM_BUILD_PYTHON` PR Opportunity (Do NOT Edit `RocketSim` Now):**
   In `RocketSim/CMakeLists.txt` (Target 3 `_rocketsim_cuda` block at lines `99–128`, with CMake commands on lines `102–128`), the build unconditionally executes:
   - `find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)` (line `102`)
   - `"${Python_EXECUTABLE}" -m nanobind --cmake_dir` (lines `104–106`)
   - `find_package(nanobind CONFIG REQUIRED)` and `nanobind_add_module(_rocketsim_cuda ...)` (lines `108–113`)
   This works on the current workstation because system Python `3.14.7` has `nanobind` installed, but on a pure C++ machine without Python/`nanobind`, `SUBDIRECTORY` / `FetchContent` configure will fail unless `RocketSim` wraps lines `102–128` in an `option(ROCKETSIM_BUILD_PYTHON "Build nanobind Python bindings" ON)` guard in a future upstream PR.

---

## Verified Build & CTest Commands (PowerShell 5.1)

Run from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA`:

```powershell
# Load VS Build Tools 18.9.2 (MSVC 14.51.36231 / cl 19.51.36256)
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# Configure (Ninja + Release + sm_120 + RocketSim SUBDIRECTORY)
cmake --preset win-x64-ninja-release

# Build gigalearn_cuda_core (plus RocketSim::CUDA), tests, and gigalearn_cuda_bench
cmake --build --preset win-x64-ninja-release

# Run CTest suite (gigalearn_cuda_smoke + gigalearn_cuda_parity)
ctest --preset win-x64-ninja-release --output-on-failure
```

### Verified Smoke Test Output (`gigalearn_cuda_smoke`)

```text
GigaLearn-CUDA v0.1.0
  cuda_device_count : 1
  device_name       : NVIDIA GeForce RTX 5060
  compute_cap       : sm_120
  rocketsim_linked  : true
  torch_linked      : false
  sim_envs_verified : 4
  cuda_error_code   : 0
```

`gigalearn_cuda::probe_runtime()` creates a non-default `cudaStream_t` (`cudaStreamNonBlocking`), constructs `rocketsim_cuda::SimContext(4, 2, stream)` inside a nested scope, executes `ResetToDefault()` + `Step()`, calls `cudaStreamSynchronize(stream)`, checks `cudaGetLastError() == cudaSuccess`, and destroys `SimContext` **before** calling `cudaStreamDestroy(stream)`.
