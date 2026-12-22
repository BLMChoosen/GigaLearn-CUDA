# Environment & Toolchain Audit

This document records the hardware, compiler, CUDA Toolkit, CMake, LibTorch, and `RocketSim-CUDA` integration details audited on disk for `GigaLearn-CUDA`, along with reproducible Windows PowerShell 5.1 build and test commands for both `GIGALEARN_ENABLE_TORCH=OFF` and `GIGALEARN_ENABLE_TORCH=ON`.

---

## Audited Hardware & Toolchain Versions

Verified on `2026-12-21` and `2026-12-22` directly through Visual Studio Developer Shell and CLI tools on Windows (`win_amd64`):

| Component | Verified Value | Path / Notes |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 5060` (`8151 MiB` VRAM) | Compute Capability `12.0` (`sm_120`, Blackwell) |
| **NVIDIA Driver** | `621.24` | Verified with `nvidia-smi` |
| **CUDA Toolkit** | `13.4` (`V13.4.92`, `cuda_13.4.r13.4/compiler.38855100_0`) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe` (only `v13.4` is installed under `CUDA\`) |
| **Visual Studio** | Visual Studio Build Tools `18.9.2` (`18.9.12120.119`) | `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools` |
| **MSVC Toolset** | `14.51.36231` (`VCToolsVersion`) | Requires `Enter-VsDevShell` in PowerShell (not in default `PATH`) |
| **C/C++ Compiler** | `cl.exe` `19.51.36256` (`x64`) | Invoked with `/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc` |
| **CMake** | `4.4.3` | `C:\Users\Choosen\AppData\Local\Programs\Python\Python314\Scripts\cmake.exe` |
| **Ninja** | `1.13.2.git.kitware.jobserver-pipe-1` | `C:\Users\Choosen\AppData\Local\Programs\Python\Python314\Scripts\ninja.exe` |
| **LibTorch (Standalone)** | `2.16.0+cu134` (`win-shared-with-deps`) | `C:\libtorch-cu134` (`build-hash` `3136e671b6655d0fc6b0ac390914ce030fdb473c`) |
| **Python + `nanobind`** | Python `3.14.7` (`nanobind` installed in site-packages) | System Python enables `RocketSim` `SUBDIRECTORY` mode |
| **Git** | `2.55.0.windows.5` | Clean `main` branch (`GigaLearn-CUDA`) |

### Compiler & CUDA Flags Applied in `CMakeLists.txt`

The root `CMakeLists.txt` enforces consistent target flags across `GigaLearn-CUDA` and `RocketSim-CUDA`:

1. **Default `CMAKE_CUDA_ARCHITECTURES="120"`:** Set in `GigaLearn-CUDA/CMakeLists.txt` before `project(GigaLearn-CUDA ...)` whenever neither `CMAKE_CUDA_ARCHITECTURES` nor `ENV{CUDAARCHS}` is set. Both `GigaLearn-CUDA` and `RocketSim` (when included through `add_subdirectory`) inherit `sm_120` cleanly instead of compiling fatbinaries across `75;80;86;89;90;120`.
2. **`-allow-unsupported-compiler`:** `nvcc 13.4` requires `-allow-unsupported-compiler` when paired with MSVC toolset `14.51` (`cl.exe` `19.51.36256`). `GigaLearn-CUDA/CMakeLists.txt` passes this flag automatically on all `.cu` targets (`gigalearn_cuda_core`, `gigalearn_cuda_smoke`, `gigalearn_cuda_parity`, and `gigalearn_cuda_bench`); `RocketSim/CMakeLists.txt` also passes it.
3. **Strict IEEE-754 Parity in `RocketSim`:** `RocketSim/CMakeLists.txt` compiles its physics kernels with `--fmad=false --prec-div=true --prec-sqrt=true -ftz=false` so GPU physics matches `RocketSim-Original` CPU Bullet3 tolerances.

---

## LibTorch Audit & CUDA 13.4 Integration

### Verified Standalone LibTorch Installation

Phase 2 uses an official standalone **CUDA 13.4** C++ LibTorch distribution installed outside the repository:

| Property | Verified Value |
| :--- | :--- |
| **Extracted Path** | `C:\libtorch-cu134` |
| **CMake Package** | `C:\libtorch-cu134\share\cmake\Torch\TorchConfig.cmake` |
| **Archive Path** | `C:\Users\Choosen\Downloads\libtorch-win-shared-with-deps-2.16.0+cu134.zip` |
| **Archive SHA256** | `851061BFC2314D66E0658736E0FF44E2B00B9C0C1F9140C0E954BB24B0A8263D` |
| **`build-version`** | `2.16.0+cu134` |
| **`build-hash`** | `3136e671b6655d0fc6b0ac390914ce030fdb473c` |

### Why `RLGym-CUDA\.venv` Is Never Linked

`RLGym-CUDA\.venv` contains a Python wheel PyTorch (`C:\Users\Choosen\Documents\Estudo-Executor\RLGym-CUDA\.venv\Lib\site-packages\torch\share\cmake\Torch\TorchConfig.cmake`) built as **`torch 2.11.0+cu128`** (`torch.version.cuda == "12.8"`). `GigaLearn-CUDA` **never** links `RLGym-CUDA\.venv`'s Torch because that wheel targets **CUDA 12.8** (`cudart64_12.dll`, `cublas64_12.dll`), whereas the system CUDA Toolkit and `nvcc` are **CUDA 13.4** (`cudart64_13.dll`). Linking a CUDA 12.8 `torch_cuda.lib` into a CUDA 13.4 binary creates a CUDA runtime ABI and DLL mismatch.

### CMake Presets, Target Separation, and DLL Copying

`CMakePresets.json` provides two independent Release presets on `sm_120`:

| Preset | `GIGALEARN_ENABLE_TORCH` | `CMAKE_PREFIX_PATH` | Binary Directory | Targets Built |
| :--- | :---: | :--- | :--- | :--- |
| **`win-x64-ninja-release`** *(default)* | `OFF` | — | `build/win-x64-ninja-release` | `gigalearn_cuda_core`, `gigalearn_cuda_smoke`, `gigalearn_cuda_parity`, `gigalearn_cuda_bench` |
| **`win-x64-ninja-release-torch`** | `ON` | `C:/libtorch-cu134` | `build/win-x64-ninja-release-torch` | All Phase 1 targets plus `gigalearn_cuda_torch`, `gigalearn_cuda_train`, `gigalearn_cuda_torch_test` |

`CMakeLists.txt` isolates MSVC C++20 LibTorch compilation from `nvcc` CUDA compilation with the following design:

1. **Pure-CUDA `gigalearn_cuda_core` (`GigaLearn::CUDA`) vs. Pure-C++ `gigalearn_cuda_torch` (`GigaLearn::Torch`):**
   - `C:\libtorch-cu134\share\cmake\Caffe2\Caffe2Targets.cmake` (`torch_cuda`) exports bare `/EHsc;/bigobj` in `INTERFACE_COMPILE_OPTIONS` without a `$<$<COMPILE_LANGUAGE:CXX>:...>` generator expression. Passing `${TORCH_LIBRARIES}` to any target containing `.cu` files forwards bare MSVC flags to `nvcc` and breaks CUDA compilation.
   - `gigalearn_cuda_core` contains only `.cu` sources (`runtime_probe.cu`, `gae_kernel.cu`, `welford_kernel.cu`, and `RocketSim` bridge `.cu` files) and never links `${TORCH_LIBRARIES}`.
   - `gigalearn_cuda_torch` is a pure `.cpp` static library (`torch_env_view.cpp`, `models.cpp`, `experience_buffer.cpp`, `gae.cpp`, `welford_stat.cpp`, `ppo_learner.cpp`, `learner.cpp`) compiled by `cl.exe` with `/std:c++20 /utf-8 /permissive- /Zc:__cplusplus /EHsc /bigobj`, linking `PUBLIC GigaLearn::CUDA` and `PUBLIC ${TORCH_LIBRARIES}`.
2. **Protecting `CMAKE_CUDA_*` Around `find_package(Torch REQUIRED)`:**
   - LibTorch's `public/cuda.cmake` unconditionally overwrites `CMAKE_CUDA_ARCHITECTURES` to `OFF` and mutates `CMAKE_CUDA_FLAGS` / `CMAKE_CUDA_FLAGS_*`.
   - `CMakeLists.txt` declares `gigalearn_cuda_core` before `find_package(Torch REQUIRED)`, saves `CMAKE_CUDA_ARCHITECTURES`, `CMAKE_CUDA_FLAGS*`, and `CUDA_PROPAGATE_HOST_FLAGS_BLOCKLIST` immediately before `find_package(Torch REQUIRED)`, and restores them immediately afterward so `.cu` targets keep `sm_120` and clean `nvcc` flags.
3. **Automatic `POST_BUILD` DLL and CUPTI Copying (`gigalearn_copy_torch_dlls`):**
   - `gigalearn_copy_torch_dlls(target_name)` attaches `POST_BUILD` `cmake -E copy_if_different` commands to `gigalearn_cuda_train` and `gigalearn_cuda_torch_test` to copy all `*.dll` from `${TORCH_INSTALL_PREFIX}/lib` and `cupti64_*.dll` from CUDA Toolkit `extras/CUPTI/lib/x64` into `$<TARGET_FILE_DIR:${target_name}>`.
   - Both executables and `ctest --preset win-x64-ninja-release-torch` run directly without modifying `$env:PATH`.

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

Run from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` after initializing Visual Studio Build Tools `18.9.2` (`MSVC 14.51.36231` / `cl.exe 19.51.36256`):

```powershell
# 1. Load VS Build Tools x64 Developer Shell
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 2A. Phase 1 Mode (GIGALEARN_ENABLE_TORCH=OFF): smoke + parity + rollout bench
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }

# 2B. Phase 2 Mode (GIGALEARN_ENABLE_TORCH=ON, CMAKE_PREFIX_PATH=C:/libtorch-cu134):
#     adds gigalearn_cuda_torch, gigalearn_cuda_train, and gigalearn_cuda_torch_test
cmake --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "CMake configure (TORCH) failed" }
cmake --build --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "Build (TORCH) failed" }
ctest --preset win-x64-ninja-release-torch --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (TORCH) failed" }
```

### CTest Targets

The following CTest targets verify runtime initialization, Phase 1 GPU simulation parity, Phase 2 LibTorch PPO integration, and Phase 4 SSL harness plumbing (`4/4` under `TORCH=OFF`, `6/6` under `TORCH=ON`):

| Test Target | Source | Preset Availability | Scope |
| :--- | :--- | :--- | :--- |
| **`gigalearn_cuda_smoke`** | `tests/test_smoke.cu` | `OFF` and `ON` | CUDA device probe, non-default `cudaStream_t`, live `SimContext(4, 2, stream)` step, and `torch_linked` state |
| **`gigalearn_cuda_parity`** | `tests/test_parity.cu` | `OFF` and `ON` | `DefaultAction` masks, `DefaultObs` / `DefaultObsPadded` mirroring & boost-pad order, `GoalScore` / `NoTouch` / `Timeout` precedence, fused `CommonRewards` / `ZeroSumReward` parity, and CUDA Graph parity |
| **`gigalearn_cuda_phase4`** | `tests/test_phase4.cu` | `OFF` and `ON` | Aerial curriculum mutators, weighted selection, `GLR1` replay setter, new rewards, config parser/clamp/hot-reload payload |
| **`gigalearn_cuda_vis_test`** | `tests/test_vis_sender.cpp` | `OFF` and `ON` | Native C++ `RocketSimVisSender` UDP loopback JSON schema, pad order, quaternion orientation |
| **`gigalearn_cuda_torch_test`** | `tests/test_torch_integration.cpp` | `ON` only | `TorchEnvView` stream identity and zero-copy `from_blob` `data_ptr()` equality, CUDA `GAE` vs CPU reference, `action_masks` zeroing invalid actions, `ModelSet` save/load round-trip, GPU `WelfordStat` / `BatchedWelfordStat` CPU parity, CUDA Graph/AMP/self-play ELO smoke, and end-to-end `Learner` smoke + `--resume` checks |
| **`gigalearn_cuda_phase4_torch`** | `tests/test_phase4_torch.cpp` | `ON` only | Configurable network (`512` + LayerNorm), config hot-reload, and distributed no-op |

### Verified Smoke Test Outputs (`gigalearn_cuda_smoke`)

`win-x64-ninja-release` (`GIGALEARN_ENABLE_TORCH=OFF`, `.\build\win-x64-ninja-release\gigalearn_cuda_smoke.exe`):

```text
GigaLearn-CUDA v1.1.0
  cuda_device_count : 1
  device_name       : NVIDIA GeForce RTX 5060
  compute_cap       : sm_120
  rocketsim_linked  : true
  torch_linked      : false
  sim_envs_verified : 4
  cuda_error_code   : 0
```

`win-x64-ninja-release-torch` (`GIGALEARN_ENABLE_TORCH=ON`, `.\build\win-x64-ninja-release-torch\gigalearn_cuda_smoke.exe`):

```text
GigaLearn-CUDA v1.1.0
  cuda_device_count : 1
  device_name       : NVIDIA GeForce RTX 5060
  compute_cap       : sm_120
  rocketsim_linked  : true
  torch_linked      : true
  sim_envs_verified : 4
  cuda_error_code   : 0
```

`gigalearn_cuda::probe_runtime()` creates a non-default `cudaStream_t` (`cudaStreamNonBlocking`), constructs `rocketsim_cuda::SimContext(4, 2, stream)` inside a nested scope, executes `ResetToDefault()` + `Step()`, calls `cudaStreamSynchronize(stream)`, checks `cudaGetLastError() == cudaSuccess`, and destroys `SimContext` **before** calling `cudaStreamDestroy(stream)`.

---

## L40S / Python Offline Training Toolchain (Phase 5B)

Phase 5B adds an **offline** Python/PyTorch toolchain (`tools/imit/`, `tools/replay_dataset.py`,
`tools/download_replays.py`) that runs on the Linux/L40S server, separate from the native C++/CUDA
trainer. It is intentionally isolated: offline data processing and ID/BC training may use host I/O
and PyTorch freely, while the C++ trainer hot path keeps its zero-copy/VRAM/CUDA-Graph invariants.

### Local verified versions (workstation, for reference)

- Python `3.14.7` (`C:\Users\Choosen\AppData\Local\Programs\Python\Python314\python.exe`)
- NumPy + `pytest` installed in ambient Python / `nanobind` available for `RocketSim`
  `SUBDIRECTORY` builds
- `rrrocket` `0.11.9` (Windows sample at
  `C:\Users\Choosen\AppData\Local\Temp\opencode\rrrocket\rrrocket-0.11.9-x86_64-pc-windows-msvc\rrrocket.exe`;
  `rrrocket -n <file>` emits JSON with `network_frames`/`names`; no player control value stream)
- CUDA Toolkit `13.4` (`V13.4.92`), standalone LibTorch `2.16.0+cu134` at `C:\libtorch-cu134`
- Local replay sample for smoke only: 300 1v1 `.replay` files in `build/data/replays_1v1/`; no
  dataset is downloaded locally.
- Local offline PyTorch: `torch 2.14.1+cpu` (`torch.version.cuda=None`, `torch.cuda.is_available()=False`)
  in ambient Python 3.14.7; local Phase 5B smoke therefore trained ID/BC on CPU and used LibTorch
  `2.16.0+cu134` only for the C++ trainer/simulator evaluation (measurements in `docs/BENCHMARKS.md`).

### Server requirements (L40S, Ubuntu 22.04/24.04)

| Component | Requirement / notes |
| :--- | :--- |
| GPU / driver | NVIDIA L40S (`sm_89`, 48 GB VRAM), driver new enough for CUDA 13.4; verify `nvidia-smi` |
| CUDA Toolkit | `13.4` (`nvcc --version`); Linux presets default `CMAKE_CUDA_ARCHITECTURES=89` (matches L40S) |
| C++ LibTorch | `2.16.0+cu134` at `~/libtorch-cu134` (or `LIBTORCH_DIR`) — only for the C++ trainer; `LD_LIBRARY_PATH=$LIBTORCH/lib` when running C++ binaries |
| Python | `3.11+` (3.11–3.14 supported by tools; CI uses 3.11); dedicated venv at `~/.venvs/gigalearn` (`VENV_DIR` override) |
| Python packages | `numpy`, `pytest`, `nanobind` (RocketSim bindings), optional PyTorch GPU wheel (`torch`, chosen explicitly); `rrrocket` binary installed into the venv `bin/` |
| `rrrocket` | `0.11.9` Linux musl binary, installed by `tools/setup_linux_server.sh` (`RRROCKET_URL`); exported as `RRROCKET=~/.venvs/gigalearn/bin/rrrocket` or on `PATH` |
| Disk | 2k–5k 1v1 dry-run: ≥ ~20 GiB free; full 1v1 (raw 37.5 GB + RLD1 ~34–49 GB + derived PSL1 ~83 GB if kept): ≥ ~180–220 GiB free; `--min-disk-gb` warns below the configured threshold (default 50) |
| RAM | scales with `--workers` and replay JSON size; keep ≥ ~8 GiB available, avoid swap, start at `--workers 8`–`16` and watch RSS; use `--limit` for small dry-runs |

### PyTorch wheel compatibility rule (R5)

- Install PyTorch **only inside the dedicated venv**, using wheels compatible with the server's
  driver/GPU. `tools/setup_linux_server.sh` does **not** install torch by default; request it
  explicitly:
  ```bash
  ./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation \
    --torch-wheel "torch==<version>+<cuda-tag>" \
    --torch-index-url "https://download.pytorch.org/whl/<cuda-tag>"
  # or after setup:
  source ~/.venvs/gigalearn/bin/activate
  python -m pip install "torch==<version>+<cuda-tag>" --index-url "https://download.pytorch.org/whl/<cuda-tag>"
  ```
  (`IMIT_TORCH_SPEC` / `IMIT_TORCH_INDEX_URL` environment variables are also supported.)
- Verify the wheel after install:
  ```bash
  python - <<'PY'
  import torch
  print(torch.__version__, torch.version.cuda, torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no-cuda")
  PY
  ```
  `torch.version.cuda` must be loadable by the installed NVIDIA driver (e.g. a `cu128` wheel needs a
  driver supporting CUDA 12.8 runtime; a `cu13x` wheel needs a matching 13.x-capable driver).
- **Never link the Python venv's torch against the C++ build.** On Windows, `RLGym-CUDA\.venv`
  contains `torch 2.11.0+cu128` (CUDA 12.8) while the C++ build uses CUDA 13.4 / LibTorch
  `2.16.0+cu134`; mixing them creates a CUDA runtime ABI/DLL mismatch. On the L40S, keep the same
  separation: `cmake`/`LIBTORCH`/`LD_LIBRARY_PATH` for the trainer point at `~/libtorch-cu134`, never
  at `~/.venvs/gigalearn/lib/python*/site-packages/torch`. If no compatible PyTorch wheel is
  available for the server, use the C++/LibTorch fallback path documented in the Phase 5B plan
  instead of mixing ABIs.
- `tools/setup_linux_server.sh --with-imitation` prints the detected Python/NumPy/pytest/torch and
  `rrrocket` versions and warns if `torch.cuda.is_available()` is false.

### Disk / RAM / worker expectations

- `tools/replay_dataset.py --workers N` runs `rrrocket` subprocesses in parallel; each worker parses
  one replay JSON at a time. Memory is bounded by `N × (largest replay JSON + parser overhead)`.
  Start with `N=8–16` on the L40S, monitor `free -h`, and decrease `N` if RSS approaches RAM.
  `--limit K` processes only the first `K` replays for smoke/dry-runs (e.g. local 20-replay smoke).
- Server-side only downloads (`tools/download_replays.py`): 1v1 full ~48.5k replays / ~37.5 GB;
  2v2 ~52.3k / ~55 GB; 3v3 ~45.6k / ~75.9 GB; all ~146k / ~183 GB (plan estimates). Derived
  artifact size formulas (RLD1/PSL1/IDG1) are in
  [`docs/PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md#12-derived-artifact-size-formulas-from-frozen-formats-estimates-not-measurements).

### L40S server record (fill after first login)

> Placeholders — record the actual server values (do not copy workstation numbers here). These feed
> `docs/BENCHMARKS.md` Phase 5B environment table.

| Field | Measured value |
| :--- | :--- |
| Date / hostname | *pending server run* |
| `nvidia-smi` GPU name / driver / VRAM | *pending server run* |
| `nvcc --version` / `CUDA_HOME` | *pending server run* |
| OS (`/etc/os-release`) | *pending server run* |
| CPU / RAM (`nproc`, `free -h`) | *pending server run* |
| Disk free at workspace (`df -h`) | *pending server run* |
| `LIBTORCH_DIR` (`TorchConfig.cmake` version) | *pending server run* |
| Python / NumPy / pytest versions | *pending server run* |
| PyTorch wheel (`torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()`) | *pending server run* |
| `rrrocket` path / version | *pending server run* |
| CTest results (`linux-x64-ninja-release`, `-torch`) + `pytest tests/python` | *pending server run* |
