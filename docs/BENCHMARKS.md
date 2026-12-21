# GigaLearn-CUDA Benchmarks

This document records reproducible GPU rollout benchmarks for `GigaLearn-CUDA` (`gigalearn_cuda_bench`) and compares eager native C++20/CUDA throughput against `RLGym-CUDA` on the same GPU. Use this page to verify Phase 1 rollout performance and reproduce the measurements on Windows x64.

---

## Test Environment

All Phase 1 measurements were collected on `2026-12-21` using the `win-x64-ninja-release` preset with the following hardware and software stack:

- **GPU:** NVIDIA GeForce RTX 5060 (`8151 MiB` VRAM, `sm_120`, Driver `621.24`)
- **CUDA Toolkit:** `13.4` (`V13.4.92`, `nvcc`)
- **Compiler:** Visual Studio Build Tools `18.9.2` (MSVC toolset `14.51.36231`, `cl.exe` `19.51.36256`, `Release`)
- **Build System:** `CMake 4.4.3`, `Ninja 1.13.2`
- **Physics Engine:** `RocketSim-CUDA` (`v0.1.10`, linked statically via `SUBDIRECTORY` mode for native `sm_120`)
- **LibTorch:** Disabled (`GIGALEARN_ENABLE_TORCH=OFF`, `GIGALEARN_HAS_TORCH=0`)

---

## Phase 1 Rollout Benchmark (`gigalearn_cuda_bench`)

`gigalearn_cuda_bench` (`benchmarks/bench_rollout.cu`) measures end-to-end zero-copy rollout throughput through `gigalearn_cuda::GpuEnvSet::step_and_reset` with GPU-side action sampling (`curandStatePhilox4_32_10_t`) and zero host-device copies inside the timed loop.

The following parameters apply to both `1v1` and `2v2` runs:

- **Scale & Timing:** `num_envs=4096`, `tick_skip=8`, `warmup_steps=50`, `steps=500`, `seed=42`
- **Observation & Action Space:** `DefaultObs` (`90` discrete `DefaultAction` choices)
- **State Setter & Terminals:** `KickoffState`, `GoalScoreCondition`, `TimeoutCondition(300.0f)`
- **Fused 4-Term Reward:** `GoalReward(10.0)` + `TouchReward(1.0)` + `VelocityBallToGoalReward(0.5)` + `VelocityPlayerToBallReward(0.1)`

### Verified RTX 5060 Results

The following table summarizes the verified Phase 1 eager rollout measurements on RTX 5060 (`sm_120`):

| Configuration | Cars / Env | `obs_dim` | Elapsed (500 steps) | Latency / Step | Env Steps/s | Agent Steps/s | Physics Ticks/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1v1`** (Eager C++20/CUDA) | `2` | `89` | `0.4609 s` | `0.9219 ms` | **`4,443,088`** | **`8,886,176`** | **`35,544,702`** |
| **`2v2`** (Eager C++20/CUDA) | `4` | `127` | `0.9417 s` | `1.8833 ms` | **`2,174,866`** | **`8,699,465`** | **`17,398,930`** |

---

## Comparison Against `RLGym-CUDA` (`v0.2.0`)

On the same RTX 5060 GPU under identical rollout settings (`num_envs=4096`, `tick_skip=8`, `warmup=50`, `steps=500`, `DefaultObs`, `DefaultAction` / `LookupTableAction`, `GoalCondition`, `TimeoutCondition(300s)`, and the same 4-term reward weights), [`RLGym-CUDA`](../RLGym-CUDA/docs/BENCHMARKS.md) achieves `1.58M` env/s (`1,577,016`) in eager `1v1`, `1.49M` env/s (`1,493,605`) in eager `2v2`, and `5.08M` env/s (`5,079,856`) in 3-segment CUDA Graph `1v1`.

The following table compares `GigaLearn-CUDA` (Phase 1 eager) against those `RLGym-CUDA` baselines:

| Configuration | `RLGym-CUDA` Eager | `GigaLearn-CUDA` Phase 1 Eager | Eager Speedup | `RLGym-CUDA` 3-Segment CUDA Graph |
| :--- | :---: | :---: | :---: | :---: |
| **`1v1`** (`C=2`) | `1,577,016` env/s (`1.58M`) | **`4,443,088` env/s (`4.44M`)** | **~2.81x** | `5,079,856` env/s (`5.08M`) |
| **`2v2`** (`C=4`) | `1,493,605` env/s (`1.49M`) | **`2,174,866` env/s (`2.17M`)** | **~1.46x** | `2,530,995` env/s (`2.53M`) |

`GigaLearn-CUDA` already runs **~2.81x** faster in eager `1v1` and **~1.46x** faster in eager `2v2` without CUDA Graph capture by eliminating Python interpreter dispatch and fusing observation, terminal, and multi-term reward computation into native CUDA kernels on a caller-owned `cudaStream_t`. Full-iteration monolithic `cudaGraph_t` capture is scheduled for Phase 3 (see [ADR-003](DECISIONS.md#adr-003-caller-owned-cudastream_t-and-end-to-end-cuda-graph-capture)).

---

## Reproduce These Benchmarks (Windows PowerShell 5.1)

Run the following commands from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` to configure, build, verify tests, and run `gigalearn_cuda_bench.exe`:

```powershell
# 1. Initialize VS Build Tools 18.9.2 x64 Developer Shell
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 2. Configure, build, and verify CTest (gigalearn_cuda_smoke + gigalearn_cuda_parity)
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest failed" }

# 3. Run the 1v1 and 2v2 rollout benchmarks
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
```

You can also omit `--team-size` to run both `1v1` and `2v2` sequentially in one invocation. Run `.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --help` to inspect all supported CLI flags.
