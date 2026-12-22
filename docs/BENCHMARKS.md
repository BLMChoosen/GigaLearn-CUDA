# GigaLearn-CUDA Benchmarks

This document records reproducible GPU rollout (`gigalearn_cuda_bench`) and pure-GPU PPO training (`gigalearn_cuda_train`) benchmarks for **`GigaLearn-CUDA v1.1.0`** on Windows x64, covering Phase 1/2 baselines, final Phase 3 (`v1.0.0`) results (Monolithic CUDA Graph, Mixed Precision `bf16`/`fp16`, and GPU Self-Play + ELO), Phase 4 (`v1.1.0`) curriculum validation, `compute-sanitizer` Windows host verification, final comparisons against `RLGym-CUDA` on the same RTX 5060 GPU, and Phase 5A regression/benchmark results.

---

## Test Environment

Measurements were collected on an NVIDIA GeForce RTX 5060 workstation (`2026-12-21` for Phase 1 rollout baselines; `2026-12-22` for Phase 2 and final Phase 3 `v1.0.0` benchmarks):

- **GPU:** NVIDIA GeForce RTX 5060 (`8151 MiB` VRAM, `sm_120`, Driver `621.24`)
- **CUDA Toolkit:** `13.4` (`V13.4.92`, `nvcc`)
- **Compiler:** Visual Studio Build Tools `18.9.2` (MSVC toolset `14.51.36231`, `cl.exe` `19.51.36256`, `Release`)
- **Build System:** `CMake 4.4.3`, `Ninja 1.13.2`
- **Physics Engine:** `RocketSim-CUDA` (`v0.1.10`, linked statically via `SUBDIRECTORY` mode for native `sm_120`)
- **LibTorch:** Disabled (`GIGALEARN_ENABLE_TORCH=OFF`) in `win-x64-ninja-release`; standalone `2.16.0+cu134` (`C:\libtorch-cu134`) in `win-x64-ninja-release-torch`

---

## Phase 3 (`v1.0.0`) Rollout Benchmark (`gigalearn_cuda_bench`)

`gigalearn_cuda_bench` (`benchmarks/bench_rollout.cu`) measures end-to-end zero-copy rollout throughput through `gigalearn_cuda::GpuEnvSet` with GPU-side action sampling (`curandStatePhilox4_32_10_t`) and zero host-device copies inside the timed loop.

In **`v1.0.0`**, passing `--cuda-graph` captures the entire rollout step (`launch_sample_random_actions` → `GpuEnvSet::step_core` → `GpuEnvSet::reset_masked`) into a **single monolithic `cudaGraph_t` / `cudaGraphExec_t`** on `GpuEnvSet`'s caller-owned `cudaStreamNonBlocking` stream (vs. `RLGym-CUDA`'s 3-segment PyTorch CUDA Graph workaround around legacy stream `0`).

Common benchmark parameters:

- **Scale & Timing:** `num_envs=4096`, `tick_skip=8`, `warmup_steps=50`, `steps=500`, `seed=42`
- **Observation & Action Space:** `DefaultObs` (`90` discrete `DefaultAction` choices; `obs=89` in `1v1`, `obs=127` in `2v2`)
- **State Setter & Terminals:** `KickoffState`, `GoalScoreCondition`, `TimeoutCondition(300.0f)`
- **Fused 4-Term Reward:** `GoalReward(10.0)` + `TouchReward(1.0)` + `VelocityBallToGoalReward(0.5)` + `VelocityPlayerToBallReward(0.1)`

### Final Rollout Comparison (`GigaLearn-CUDA v1.0.0` vs. `RLGym-CUDA v0.2.0`)

| Mode | Config | Elapsed (500 steps) | Latency / Step | Env Steps/s | Agent Steps/s | Physics Ticks/s | Speedup vs Eager | Speedup vs `RLGym-CUDA` Eager | Speedup vs `RLGym-CUDA` 3-Seg Graph |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `1v1` (`C=2`, `obs=89`) | Eager C++20/CUDA | `0.4402 s` (`440.19 ms`) | `0.8804 ms` | `4,652,508` | `9,305,016` | `37,220,063` | `1.00x` | `2.95x` | `0.92x` |
| `1v1` (`C=2`, `obs=89`) | **Monolithic `--cuda-graph`** | `0.3677 s` (`367.73 ms`) | `0.7355 ms` | **`5,569,308`** | **`11,138,616`** | **`44,554,465`** | **`1.20x`** | **`3.53x`** | **`1.10x`** |
| `2v2` (`C=4`, `obs=127`) | Eager C++20/CUDA | `0.9128 s` (`912.82 ms`) | `1.8256 ms` | `2,243,602` | `8,974,409` | `17,948,817` | `1.00x` | `1.50x` | `0.89x` |
| `2v2` (`C=4`, `obs=127`) | **Monolithic `--cuda-graph`** | `0.7960 s` (`796.05 ms`) | `1.5921 ms` | **`2,572,706`** | **`10,290,824`** | **`20,581,648`** | **`1.15x`** | **`1.72x`** | **`1.02x`** |

- **`RLGym-CUDA` baselines on the same RTX 5060:** `1v1` Eager `1,577,016` env/s, 3-segment CUDA Graph `5,079,856` env/s; `2v2` Eager `1,493,605` env/s, 3-segment CUDA Graph `2,530,995` env/s.
- **Historical Phase 1 eager baseline (`2026-12-21`):** `4,443,088` env/s (`8,886,176` agent/s) in `1v1` and `2,174,866` env/s (`8,699,465` agent/s) in `2v2`.

---

## Phase 3 (`v1.0.0`) Pure-GPU PPO Training Benchmarks (`gigalearn_cuda_train`)

`gigalearn_cuda_train` (`src/train_main.cpp`) executes the entire PPO training pipeline—`GpuEnvSet` stepping, zero-copy `TorchEnvView` (`torch::from_blob`), `ModelSet` (`256x256` `Tanh` actor/critic with `Orthogonal` init and `Adam`), static VRAM `ExperienceBuffer`, custom CUDA `GAE` reverse scan, GPU `WelfordStat`, optional monolithic 1-step `at::cuda::CUDAGraph` rollout capture (`--cuda-graph`), optional mixed-precision Tensor Core autocast (`--amp bf16|fp16`), and optional GPU self-play + ELO evaluation (`--self-play --elo`)—100% in VRAM on the caller-owned `cudaStream_t`.

### `1v0` Matrix (`20,971,520` Steps, `160` Updates)

Configuration: `N=1024, C=1, T=128, mb=16384, epochs=3, lr=5e-4, gamma=0.99, ent=0.003, timeout=8.53s, goal-weight=10.0, touch-weight=1.0, ball-goal-weight=2.0, player-ball-weight=0.2` (`RLGym-CUDA` `1v0` baseline on the same RTX 5060: `123 s`, `~180k–190k` agent/s).

| Variant | Wall Time | Overall Effective `agent/s` | Speedup vs `RLGym-CUDA` (`~190k`) | Final Update `sps_env` (`u160`) | Final Update `sps_train` (`u160`) | Final `mean_reward` | `total_touches` | `total_goals` | VRAM (`vram_mb` / `gpu_used`) | `NaN/Inf` | Notes |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| Eager FP32 | `52.584 s` | `398,819` | `~2.10x` | `765,057` | `432,199` | `+0.30403` | `73,455` | `16,460` | `55.2 / 1525.8 MiB` | `0` | Phase 3 eager baseline |
| `--cuda-graph` FP32 | `35.058 s` | `598,195` | **`~3.15x`** | `1,749,402` | **`662,871`** | `+0.28903` | `93,797` | `25,836` | `55.2 / 1561.8 MiB` | `0` | `1.50x` faster wall than Eager |
| `--cuda-graph --amp bf16` | **`34.416 s`** | **`609,354`** | **`~3.21x`** | **`2,055,380`** | `650,390` | `+0.21676` | `73,404` | **`26,126`** | `55.2 / 1507.8 MiB` | `0` | Fastest `1v0` wall & `sps_env` |
| `--cuda-graph --amp fp16` | `37.797 s` | `554,846` | `~2.92x` | `2,039,915` | `581,808` | `+0.26938` | `81,478` | `20,151` | `55.2 / 1507.8 MiB` | `0` | `amp_scale=32768`, `amp_overflow_skips=1` |

### `1v1` Matrix (`8,388,608` Steps, `64` Updates — Plus Self-Play & ELO)

Configuration: `N=1024, C=2, T=64, mb=16384, epochs=3, lr=5e-4, gamma=0.99, ent=0.003, timeout=15.0s, goal-weight=10.0, touch-weight=1.0, ball-goal-weight=2.0, player-ball-weight=0.2` (`RLGym-CUDA` baseline: `~180k–190k` agent/s).

| Variant | Wall Time | Overall Effective `agent/s` | Steady-State (`u>=2`) `sps_env` (Avg / Peak) | Steady-State (`u>=2`) `sps_train` (Avg / Peak) | Final `mean_reward` | `total_touches` | `total_goals` | VRAM (`vram_mb` / `gpu_used`) | `NaN/Inf` | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| Eager FP32 | `16.192 s` | `518,071` | `1,454,170` / `1,516,467` | `570,474` / `607,555` | `+0.03661` | `6,686` | `182` | `63.8 / 1541.8 MiB` | `0` | Phase 3 eager baseline |
| `--cuda-graph` FP32 | **`13.346 s`** | **`628,548`** | `2,099,373` / `2,174,057` | **`695,925` / `737,701`** | `+0.03521` | `6,041` | `181` | `63.8 / 1597.8 MiB` | `0` | **~3.31x** vs `RLGym-CUDA` (`~190k`), `1.21x` vs Eager |
| `--cuda-graph --amp bf16` | `13.881 s` | `604,323` | `2,400,520` / `2,491,980` | `670,431` / `702,090` | `+0.03954` | `7,123` | `160` | `63.8 / 1521.8 MiB` | `0` | `sps_env` +65% vs Eager |
| `--cuda-graph --amp fp16` | `14.986 s` | `559,763` | **`2,409,990` / `2,509,092`** | `615,348` / `644,318` | `+0.03621` | `6,549` | `193` | `63.8 / 1521.8 MiB` | `0` | `amp_scale=65536`, `skips=0` |
| `--cuda-graph --self-play --elo` (`78` updates) | `14.863 s` | `564,395` | `1,721,394` / `2,185,459` | `648,929` / `741,753` | `+0.03453` | `8,859` | `200` | `69.4 / 1641.8 MiB` | `0` | `chance=0.25`, `elo=992.0`, `win_rate=n/a` |

*(Note: `--self-play` slices `[N, 2, ...]` into `1024` active learning-team agents per step while running the frozen opponent on the other `1024` agents, so reaching `8,388,608` policy-trained agent steps takes `78` updates.)*

### Technical Insight: CUDA Graph & Mixed Precision (`bf16` / `fp16`) Scaling

- **Why `--cuda-graph` boosts `sps_env` by `~2.3x–2.7x`:** Capturing the full 1-step rollout (`Obs` → `ModelSet` forward/sampling/critic → `ActionGather` → `SimContext::Step × 8` → `Terminal/Reward` → `ResetMasked` → `StateSetter` → device `++step_idx`) eliminates host-side ATen/CUDA launch overhead across all `T` rollout steps, raising `sps_env` from `765k` to `1.75M–2.06M` agent/s in `1v0` and from `1.45M` to `2.10M–2.41M` agent/s (peak `2.51M`) in `1v1`, cutting `1v0` wall time from `52.584 s` to `35.058 s` (`1.50x` faster) and `1v1` wall time from `16.192 s` to `13.346 s` (`1.21x` faster).
- **Why `256x256` GEMMs see modest AMP wall-time delta while `bf16` hits `609k` overall agent/s:** For the compact `256x256` 2-layer MLP on RTX 5060 (`sm_120`), `--amp bf16` lifts rollout `sps_env` to `2.06M–2.49M` agent/s (`2.51M` peak in `fp16`), while PPO update wall-time gains remain modest because `256x256` GEMMs are kernel-launch and memory-bandwidth bound rather than Tensor Core FLOP-bound. Even at `256x256`, `--amp bf16` reaches the fastest `1v0` wall time (**`34.416 s`**, **`609,354` overall agent/s**, `~3.21x` vs `RLGym-CUDA`) with zero `GradScaler` overhead or extra D2H syncs; `--amp fp16` handles overflow scaling cleanly via GPU `CudaGradScaler` (`amp_scale=32768, skips=1` in `1v0`; `amp_scale=65536, skips=0` in `1v1`) and AMP Tensor Core speedups widen further for larger networks (`--hidden-dim 512` / `1024`).

---

## Historical Phase 2 Baseline (`v0.1.0`, `2026-12-22`)

Before Phase 3 optimizations, the initial Phase 2 pure-GPU PPO implementation recorded `70.495 s` (`297,489` overall / `305,395` steady-state avg / `334,050` peak agent/s, `16,460` goals, `73,455` touches, `55.2 MiB` VRAM, `0 NaN/Inf`) in `1v0` (`20,971,520` steps) and `23.073 s` (`363,568` overall / `389,734` steady-state avg / `414,788` peak agent/s, `182` goals, `6,686` touches, `63.8 MiB` VRAM, `0 NaN/Inf`) in `1v1` (`8,388,608` steps). Phase 3 cuts `1v0` wall time in half (`70.495 s` → **`34.416 s`** with `--cuda-graph --amp bf16`) and `1v1` wall time by `42%` (`23.073 s` → **`13.346 s`** with `--cuda-graph`).

---

## `compute-sanitizer` Verification Evidence (Windows Host)

`compute-sanitizer` was executed against all 4 compiled test binaries on the Windows host:

- **Tool:** `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\compute-sanitizer.bat` (`--tool memcheck --error-exitcode 1`)
- **Targets tested:** `gigalearn_cuda_smoke.exe`, `gigalearn_cuda_parity.exe`, `gigalearn_cuda_vis_test.exe`, `gigalearn_cuda_torch_test.exe`
- **Observed Result (`EXIT_CODE=-1` on all 4 binaries):**

```text
========= COMPUTE-SANITIZER
========= Error: process didn't terminate successfully
========= Error: Target application terminated before first instrumented API call
```

- **Diagnosis:** Known Windows host WDDM / driver injection restriction in CUDA `13.4` (`2026.3.0.0`) preventing sanitizer process injection prior to the first instrumented CUDA API call. All 4 test suites pass cleanly in direct native execution (`ctest --preset win-x64-ninja-release` `3/3`, `ctest --preset win-x64-ninja-release-torch` `4/4` including all `9` LibTorch integration tests, with `0 NaN/Inf` and flat VRAM across all benchmark runs).

---

## Reproduce These Benchmarks (Windows PowerShell 5.1)

Run the following commands from `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA` to configure, build, test, and reproduce the Phase 3 (`v1.0.0`) benchmarks:

```powershell
# 1. Initialize VS Build Tools 18.9.2 x64 Developer Shell
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"

Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# 2. Preset 1 (GIGALEARN_ENABLE_TORCH=OFF): smoke + parity + vis_test + rollout bench
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }

# Run 1v1 and 2v2 rollout benchmarks (Eager vs Monolithic CUDA Graph)
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph

# 3. Preset 2 (GIGALEARN_ENABLE_TORCH=ON, CMAKE_PREFIX_PATH=C:/libtorch-cu134):
#    smoke + parity + vis_test + torch_integration + PPO trainer
cmake --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "CMake configure (TORCH) failed" }
cmake --build --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "Build (TORCH) failed" }
ctest --preset win-x64-ninja-release-torch --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (TORCH) failed" }

# Quick PPO smoke check (with CUDA Graph)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --smoke --cuda-graph

# Reproduce 1v0 benchmarks (20,971,520 steps: Eager, CUDA Graph, CUDA Graph + BF16, CUDA Graph + FP16)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp bf16
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v0 --num-envs 1024 --rollout-steps 128 --total-steps 20971520 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 8.53 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp fp16

# Reproduce 1v1 benchmarks (8,388,608 steps: Eager, CUDA Graph, AMP BF16/FP16, Self-Play + ELO)
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp bf16
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --amp fp16
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 8388608 --minibatch-size 16384 --epochs 3 --lr 5e-4 --gamma 0.99 --ent-coef 0.003 --timeout-seconds 15.0 --goal-weight 10.0 --touch-weight 1.0 --ball-goal-weight 2.0 --player-ball-weight 0.2 --cuda-graph --self-play --elo

# Optional: stream env_idx 0 to RocketSimVis (127.0.0.1:9273 at 15 FPS) during training
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 --cuda-graph --render-env 0
```

Run `.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --help` or `.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --help` to inspect all supported CLI flags.

---

## Phase 4 (`v1.1.0`) Weighted Aerial Curriculum Run (RTX 5060, `2026-12-22`)

Command (Windows PowerShell 5.1, `win-x64-ninja-release-torch`):

```powershell
python tools\prepare_replays.py --generate-synthetic 4000 --mode 1v1 --output synth.bin
gigalearn_cuda_train.exe --mode 1v1 --num-envs 256 --rollout-steps 32 --total-steps 400000 `
  --minibatch-size 4096 --state-setter weighted --replay-file synth.bin --config config.json `
  --metrics-file metrics.jsonl --cuda-graph --hidden-dim 512 --layer-norm `
  --self-play --elo --elo-interval 8 --save-versions --versions-dir versions --save ckpt
```

| Metric | Result |
| :--- | :--- |
| Updates / steps | `33` / `401,408` |
| `sps_env` (CUDA Graph rollout bursts) | `~500k` (`~250k` incl. snapshot/ELO updates) |
| `sps_train` | `~125k - 175k` agent/s (`512x2` + LayerNorm) |
| `metrics.jsonl` | `33` rows, all `21` required keys present, no `NaN`/`Inf`, `nan_count = 0` |
| VRAM (`vram_mb`) | `1449.75 -> 1491.75` MB (growth only while self-play snapshots/ELO buffers are first created, then flat) |
| `explained_variance` | `0.65 - 0.91` |

Mutator weights (`kickoff 0.2`, `random 0.1`, `shot_striker 0.15`, `save_defense 0.1`, `aerial 0.15`,
`air_dribble 0.1`, `double_tap 0.05`, `wall_play 0.05`, `replay 0.1`) and extra reward weights
(`air_touch`, `air_dribble`, `ball_speed`, `boost_pickup`, `demo`) were driven entirely from
`config.json`. Numbers use a tiny synthetic replay file and are a plumbing/stability check, not a
convergence benchmark. Multi-GPU/NCCL throughput has **not** been measured yet.

### Phase 4 (`v1.1.0`) Real-Replay + Live Supervisor Local Validation (RTX 5060, `2026-12-22`)

**Real replay slice -> GLR1:** 8 real 1v1 replays (229-250 KB each) from a public high-level
Rocket League replay dataset were converted through the new `rrrocket` path in
`tools/prepare_replays.py`:

```powershell
$env:RRROCKET = "C:\...\rrrocket.exe"
python tools\prepare_replays.py --input "replays\*.replay" --mode 1v1 --output ssl_1v1_real.bin
python tools\prepare_replays.py --inspect ssl_1v1_real.bin
```

Result: `26,184` real states (`37` floats/state, `3,875,296` bytes), all 5 buckets populated:
`ground=12,906 (49.3%)`, `aerial=5,190 (19.8%)`, `wall=5,720 (21.8%)`, `save=1,350 (5.2%)`,
`pre_goal=1,018 (3.9%)`; `max_quat_norm_error=1.19e-07`, `ball_z_range=[92.8, 1950.0]`,
`ball_speed_max=3840.9`.

**Live harness + supervisor + RocketSimVis run:** `1v1`, `N=512`, `T=64`, `mb=8192`, `epochs=2`,
`512x2` MLP + LayerNorm, `--cuda-graph --self-play --elo --state-setter weighted
--replay-file ssl_1v1_real.bin --config config.json --metrics-file metrics.jsonl --hidden-dim 512
--layer-norm --render-env 0 --render-fps 20`, with `tools/supervisor.py --mode rule
--cooldown-updates 8 --poll-seconds 1.5` running concurrently:

| Metric | Result |
| :--- | :--- |
| Steps / updates | `2,097,152` agent steps / `37` updates (~25 s wall) |
| Live config hot-reload | `active_config_version` in metrics: `1 -> 2 -> 3 -> 4` (supervisor made 4 edits; 2 noop, 4 cooldown) |
| PPO health | `nan_count = 0` across all rows; all 25 metrics keys present; `explained_variance` final `0.838` |
| Curriculum signal | `aerial_touch_pct` up to **`59.42%`**; `mean_reward` final `+0.0100`; goals scored every update |
| Throughput | final `sps_env = 828,886` (typical `400k-780k` incl. self-play/ELO bursts), final `sps_train = 244,646` agent/s |
| VRAM | `55.6 MiB` allocated / `1,659.8 MiB` driver used |
| `RocketSimVis` UDP live stream | `39` packets received on loopback, `0` JSON parse errors: `gamemode=soccar`, `2` cars with teams `[0, 1]`, `34` boost pads |
| Artifacts | checkpoints + `ckpt/best` + `rollback_state.json`, `10` saved policy-version snapshots, `decision_log.md` |

**ELO / win-rate validation run:** `1v1`, `N=512`, `T=64`, `512x2` + LayerNorm, `--cuda-graph
--self-play --elo --elo-interval 4 --elo-envs 64 --elo-steps 512 --version-every-updates 4`,
`1,048,576` steps (`17` updates): `elo` moved `1000 -> 992 -> 984.37 -> 977.09` with
`win_rate_vs_snapshots=0.0` on evaluation updates (new policy losing to the kickoff snapshot, as
expected early), `nan_count=0`, `goals_per_min` max `1.126`, `touches_per_min` max `5.85`,
`aerial_touch_pct` max `68.08%`, final `sps_train = 238,558` agent/s.

**Supervisor mode + rollback validation (actual CLI):**

- `--mode llm --api-base http://127.0.0.1:<port>/v1` against a local OpenAI-compatible mock:
  applied `reward_weights.air_touch 0.5 -> 0.55` and `mutator_weights.aerial 0.16 -> 0.20`, rejected
  an unknown parameter, bumped config version `1 -> 2`, logged `action=edit`.
- `--mode llm --opencode-cmd ...`: applied `ppo.lr 0.0003 -> 0.00035` (version `2`).
- `--dry-run`: logged `[DRY-RUN] action=edit` without mutating `config.json`.
- `--mode rule` with synthetic ELO drop `1020 -> 975` (threshold `15`): CLI emitted `action=rollback`,
  restored `prev_config` (`version=1`, `lr=0.0003`), wrote `rollback_request.json`
  (`target=best`, `request_id=1`), and logged the rollback reason.

**Tests / CI:** local CTest `4/4` (`TORCH=OFF`) and `6/6` (`TORCH=ON`), `pytest tests/python`
`13/13`. Hosted Windows CI `build-core-no-torch` passes after adding the CUDA 13 `crt` + `nvvm`
subpackages; hosted Linux CI (`nvidia/cuda:13.4.1-devel-ubuntu24.04`, job
`build-linux-full`) compile-validates the full Linux preset with LibTorch `2.16.0+cu134` + NCCL
`ON` (see the Actions run for the exact status of the latest commit).

---

## Phase 5A (`v1.1.0` + Phase 5A) Regression & Benchmark Notes

Phase 5A keeps the `v1.1.0` default rollout/PPO path intact: device-side freestyle detectors are
**always-on** inside `GpuEnvSet::step_core()` (fixed-address state/counters, block-reduced
atomics, no host copies in the hot path), while new network/PPO/mutator features are opt-in
(`--activation silu|gelu`, `--residual`, `--hidden-dims/--critic-dims`, `--lr-schedule`,
`--freeze-policy-updates`) and `--guard-eval` is off by default (no isolated env/anchor is
constructed and no `guard_*` keys are written when disabled). `gigalearn_cuda_bench` therefore
exercises the detectors automatically with no new flag and can be compared directly against the
`v1.1.0` tables above.

### Methodology (Windows PowerShell 5.1)

1. Build and test both presets: `ctest --preset win-x64-ninja-release --output-on-failure`
   (`5/5`, adds `gigalearn_cuda_phase5`), `ctest --preset win-x64-ninja-release-torch
   --output-on-failure` (`8/8`, adds `gigalearn_cuda_phase5_torch`), and `python -m pytest
   tests\python -q` (`20/20`).
2. Rollout regression: run `gigalearn_cuda_bench.exe --team-size 1` and `--team-size 2` with
   `--num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph` (and eager without
   `--cuda-graph`) on the same workstation; compare env/s and agent/s against the `v1.1.0` tables
   above (acceptance target: detector overhead `<= 5%`, or optimization/documentation if above).
3. Phase 5A smoke training (`1v1` and `2v2`) with the new flags enabled (see the Phase 5A
   PowerShell example in [README.md](../README.md)):
   `--hidden-dims 1024,1024,512,512 --activation silu --residual --layer-norm
   --lr-schedule cosine --lr-final 5e-5 --policy-lr 1e-4 --critic-lr 3e-4
   --freeze-policy-updates 1 --state-setter weighted --cuda-graph --amp bf16 --guard-eval
   --guard-interval 1 --guard-episodes 4 --guard-envs 16 --metrics-file ...`. Expected checks:
   `nan_count = 0`, finite `metrics.jsonl`, all legacy keys plus the 9 freestyle keys on every row,
   `guard_*` keys only on guard-eval rows, stable VRAM, CUDA Graph active, and the 5 read-only
   sibling repositories clean under `git status --porcelain`.

```powershell
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

### Phase 5A Regression Results

Measured on the same RTX 5060 workstation (`2026-12-22`, `--num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --seed 42`; medians of 5 alternating runs of the `v1.1.0` baseline commit `a3c2ccc` vs this Phase 5A build, same session):

| Mode | Config | `v1.1.0` baseline median | Phase 5A median | Delta |
| :--- | :--- | ---: | ---: | ---: |
| `1v1` | Eager | `3,116,100` env/s | `3,011,108` env/s | **`-3.37%`** |
| `1v1` | `--cuda-graph` | `3,710,425` env/s | `3,639,317` env/s | **`-1.92%`** |
| `2v2` | Eager | `1,467,407` env/s | `1,463,154` env/s | **`-0.29%`** |
| `2v2` | `--cuda-graph` | `1,671,707` env/s | `1,671,757` env/s | **`+0.00%`** |

- **Detector overhead:** always-on device-side detectors (fixed-address state, one fused kernel per agent step, block-reduced atomics) stay within the `<=5%` budget in every mode (worst median `-3.37%` eager `1v1`; `-1.92%` / `+0.00%` with `--cuda-graph`). Absolute throughput in this session was lower than the historical `v1.1.0` table above for both baseline and Phase 5A because the workstation GPU was running at `~2752 MHz` SM clock (`3090 MHz` max) under desktop load; the side-by-side `a3c2ccc` comparison isolates the code change. A control build with detector launches disabled measured `3.89M` env/s vs `3.89M` current in one `1v1` graph run, confirming detector overhead is within run-to-run variance.
- **Phase 5A feature smoke `2v2`** (`--hidden-dims 1024,1024,512,512 --activation silu --residual --layer-norm --lr-schedule cosine --lr-final 5e-5 --policy-lr 1e-4 --critic-lr 3e-4 --freeze-policy-updates 1 --cuda-graph --amp bf16 --state-setter weighted --guard-eval --guard-interval 1 --guard-episodes 4 --guard-envs 16`, `N=128`, `T=16`, `524,288` steps, `64` updates): `64` rows, `44` keys/row (`25` legacy + `lr_policy`/`lr_critic` + `9` freestyle + `8` `guard_*`), `nan_count=0` sum, all finite; LR cosine reached `5.003e-5` (`policy`) and `5.015e-5` (`critic`) at the final update; `guard_winrate=50%`, `guard_freestyle_score=0`, `guard_episodes=4`; `1` `musty_flick_events` observed; `73.7 MiB` torch allocated / `1749.8 MiB` driver used (stable); `ckpt/guard_anchor/POLICY.pt` written and `TRAIN_STATE.json` persisted `[1024,1024,512,512]`, `activation=silu`, `residual=true`, `lr_schedule=cosine`, `lr_final=5e-5`, `policy_lr=1e-4`, `critic_lr=3e-4`, `policy_frozen_remaining=0`, `guard_updates_since_eval=0`.
- **Phase 5A feature smoke `1v1`** (`--hidden-dims 128,128 --activation gelu --residual --layer-norm --lr-schedule linear --lr-final 1e-4 --policy-lr 2e-4 --critic-lr 4e-4 --freeze-policy-updates 1 --cuda-graph --amp bf16 --state-setter weighted --guard-eval --guard-interval 1 --guard-episodes 2 --guard-envs 4`, `4` updates): `4` rows, `44` keys/row, `nan_count=0`, LR reached `1.25e-4` (`policy`) / `1.75e-4` (`critic`) at update 4 (`progress=0.75`), guard keys finite (`guard_episodes=2`).
- **Resume compatibility:** `build/run4/ckpt` (`v1.1.0`/Phase 4 checkpoint, 512x512 Tanh + LayerNorm, no new metadata fields) resumed with `--hidden-dims 512,512 --activation tanh --layer-norm` for 2 additional updates with matching old and new metric keys, finite losses, `nan_count=0`.
- **Final regression verification:** CTest `5/5` (`win-x64-ninja-release`) and `8/8` (`win-x64-ninja-release-torch`), `pytest tests/python -q` `20/20`; all 5 read-only sibling repositories clean under `git status --porcelain`; `.agents/skills/` and `skills-lock.json` untouched; `build/` ignored.

---

## Phase 5B — Imitation Pipeline Measurements

Phase 5B adds an offline replay-dataset / inverse-dynamics / Behavioral Cloning pipeline and native
BC warm-start/evaluation. **No numbers in this section are fabricated:** every cell below is a
required measurement from an actual local smoke (300 existing replays / fixtures) or L40S run.
Fill the tables and record hardware/versions (GPU, driver, CUDA, Python, PyTorch, `rrrocket`) when
the runs are executed; the runbook gates (`Gate 5B-1`, `Gate 5B-2`) depend on these values.

### Methodology & commands

Local Windows smoke (PowerShell 5.1, 300-replay sample in `build/data/replays_1v1/`; no dataset
download):

```powershell
# Optional: point at the local rrrocket binary if not on PATH
$env:RRROCKET = "C:\Users\Choosen\AppData\Local\Temp\opencode\rrrocket\rrrocket-0.11.9-x86_64-pc-windows-msvc\rrrocket.exe"
python tools\replay_dataset.py --input "build\data\replays_1v1\*.replay" --mode 1v1 --limit 20 --out build\imit_smoke --workers 4
python tools\prepare_replays.py --inspect build\imit_smoke\glr\1v1_curated.bin
# ID/BC smoke requires an IDG1 dataset (generated by gigalearn_cuda_id_data) and PyTorch; if torch is
# not installed locally, record the ID/BC steps as skipped and measure them on L40S:
# .\build\win-x64-ninja-release\gigalearn_cuda_id_data.exe --mode 1v1 --num-envs 64 --steps 2000 --out build\imit_smoke\idg1
python tools\imit\train_id.py --data build\imit_smoke\idg1 --out build\imit_smoke\id_ckpt --epochs 1 --device cpu
python tools\imit\label_replays.py --dataset build\imit_smoke --id-checkpoint build\imit_smoke\id_ckpt --out build\imit_smoke\psl
python tools\imit\train_bc.py --config configs\stage1_bc_1v1.json --dataset build\imit_smoke --pseudo build\imit_smoke\psl --steps 100 --out build\imit_smoke\bc
python tools\imit\evaluate_bc.py --checkpoint build\imit_smoke\bc --out build\imit_smoke\report.json
```

(The full 300-replay local sample in `build/data/replays_1v1/` can replace `--limit 20` with
`--limit 300` for the dataset smoke; exact optional flags are exposed by each tool's `--help`.)

L40S run: follow [`docs/PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md) Step 1–6 for Gate 5B-1 (2k–5k 1v1)
and Step 8 for Gate 5B-2 (full 1v1). Estimate formulas used for projecting full runs from measured
dry-run throughput (all derived, not measurements):

- Raw corpus sizes (plan): `1v1 ≈ 48.5k replays / 37.5 GB`, `2v2 ≈ 52.3k / 55 GB`,
  `3v3 ≈ 45.6k / 75.9 GB`, all `≈ 146k / 183 GB`.
- `RLD1` bytes/replay ≈ `M × (4·(9 + 14·C) + 4 + 1 + 2 + 4)` with `M ≈ 15 × duration_s`
  (`C=2` → 159 B/state → `≈ 0.7–1 MB/replay` at ~300 s, matching the plan baseline).
- `PSL1` bytes/replay ≈ `M × C × (90×2 + 1 + 4 + 4 + 1)` (`C=2` → 380 B/state → `≈ 1.7 MB/replay`
  at ~300 s, derived from the frozen float16 layout).
- `IDG1` bytes/row = `8·(9 + 14·C) + 3` (`C=2` → 299 B/row; `C` rows per env step).
- Projection: `full_time ≈ dryrun_time × (target_replays / dryrun_replays)`; `full_disk` from the
  per-replay sizes above plus temporary shards. Verify measured bytes/replay against the formula.

### Measured Results - Local Windows Smoke (2026-12-22)

> **Scope:** end-to-end pipeline smoke on the existing local 300-replay sample (`--limit 12`, no dataset
> download) with offline training on CPU PyTorch (`2.14.1+cpu`) and simulator evaluation on the RTX 5060
> via LibTorch. This validates the complete W1-W4 flow and records real numbers; it is **not** the ID
> gate verdict (tiny CPU dataset/model, `gate_passed=false`) and does **not** replace the L40S Gate
> 5B-1/5B-2 runs, whose columns remain pending server execution.

**Environment of the local smoke run:**

| Field | Value |
| :--- | :--- |
| Date / run label | 2026-12-22, local Windows smoke (`build/phase5b_smoke/`) |
| Machine / GPU (`nvidia-smi`) | Windows 11 (NT 10.0.26200), NVIDIA GeForce RTX 5060 8151 MiB, driver `621.24` |
| Driver / CUDA Toolkit (`nvcc --version`) | CUDA `13.4` (`V13.4.92`), LibTorch `2.16.0+cu134` |
| Python / NumPy / pytest | Python `3.14.7`, NumPy `2.5.3`, pytest `9.1.1` |
| PyTorch wheel (`torch.__version__`, `torch.version.cuda`) | `2.14.1+cpu` (CPU-only; `torch.version.cuda=None`, `cuda.is_available()=False`) |
| `rrrocket` version | `0.11.9` (`rrrocket -n <file>`, Windows x86_64 binary) |
| Dataset slice (`--mode`, `--limit`, replay count) | `1v1`, `--limit 12` selected from `build/data/replays_1v1/*.replay` -> 9 processed, 3 rejected (`mode_mismatch`), `--workers 4` |

**Dataset ingestion (`tools/replay_dataset.py`, `RLD1` + manifest + curated `GLR1`):**

| Metric | Local smoke measured (`--limit 12`) | L40S Gate 5B-1 (2k-5k 1v1) | L40S full 1v1 |
| :--- | :--- | :--- | :--- |
| Replays processed / rejected (reasons) | `9` processed / `3` rejected (`mode_mismatch`) | *pending L40S* | *pending L40S* |
| Wall time / ingestion throughput | `3.72 s` wall (`2.4` replays/s, `14,950` states/s incl. process startup; ~`0.69 s`/replay steady state) | *pending L40S* | *pending L40S* |
| States per replay (`M`) / active-phase fraction | `6,180` states/replay; phases active `41,702` (74.98%), kickoff `6,071`, goal `5,094`, paused `2,750`; `112` episodes | *pending L40S* | *pending L40S* |
| `RLD1` MB/replay / total GB | `0.98 MB/replay` (shard `8,845,687` bytes for 55,617 states = `159 B/state`); `8.85 MB` total | *pending L40S* | *pending L40S* |
| Peak RAM at `--workers N` | not instrumented (`--workers 4`, bounded streaming; ~1 JSON per worker) | *pending L40S* | *pending L40S* |
| Category counts (bits 0..7) / oversample weights | `aerial_dense 23,093`, `ball_above_crossbar 11,982`, `air_dribble_window 5,130`, `wall_air_window 4,988`, `air_car_ball_contact 4,795`, `flip_after_aerial 3,015`, `hood_window 2,210`, `backboard_window 1,857`; weights mean `1.29` / max `2.5` / 25.0% zero (inactive phases) | *pending L40S* | *pending L40S* |
| `GLR1` inspect: bucket counts/percent + max quat error | `glr/1v1_curated.bin`: `20,307` states, `3,005,500` bytes (`0.33 MB/replay`); buckets ground `861` (4.2%), aerial `9,221` (45.4%), wall `8,215` (40.5%), save `1,817` (8.9%), pre_goal `193` (1.0%); max quat error `1.19e-7`; ball z range `[92.8, 1950.0]`, max speed `4087.5` | *pending L40S* | *pending L40S* |

**Inverse dynamics (`gigalearn_cuda_id_data` + `tools/imit/train_id.py`):**

| Metric | Local smoke spike (120k rows, CPU) | Gate 5B-1 run (L40S) | Gate 5B-2 run (L40S) |
| :--- | :--- | :--- | :--- |
| `IDG1` transitions / env steps / shards / GB | `120,000` rows (`--num-envs 1024 --steps 120000 --seed 42`), `59` env iterations, `1` shard, `35,881,552` bytes (`0.299 KB/row`, matches `8*(9+14*2)+3=299 B/row`) | *pending L40S* | *pending L40S* |
| Generator throughput | `0.38 s` total (~`315k` transitions/s, `6.8M` rows/s env-side with N=1024) | *pending L40S* | *pending L40S* |
| Training steps/s, wall time/epoch, peak VRAM (`amp bf16`) | CPU fp32 (AMP ignored on CPU): hidden `[256,256,128]`, batch `1024`, `12` epochs, `108,127` train / `11,873` val rows, feature dim `137`; `16.47 s` training (`~1.37 s`/epoch, `~5,000` rows/s), VRAM n/a (CPU) | *pending L40S* | *pending L40S* |
| `metrics.json` -> `global_top1` (`val.top1`, gate `>= 0.65`) | `0.1396` (train top-1 `0.1799`; loss dropped `4.28 -> 3.07`, learning confirmed at tiny scale) | *pending L40S* | *pending L40S* |
| `metrics.json` -> `aerial_top1` (`val_aerial.top1`, gate `>= 0.60`) | `0.1461` on `4,313` aerial rows (`val_aerial.top3=0.3642`, `nll=3.0436`) | *pending L40S* | *pending L40S* |
| `metrics.json` -> `global_top3` (`val.top3`, gate `>= 0.85`) | `0.3396` (`val.top5=0.4684`, `val.nll=3.2073`, `val.ece=0.0359`, `val.entropy=3.3766`) | *pending L40S* | *pending L40S* |
| `metrics.json` -> `gate_passed` / `gate_aerial_passed` (bool) | `false` / `false` (expected for 120k random-policy rows + small CPU model; not a gate verdict - L40S scale required; fallback path documented in runbook) | *pending L40S* | *pending L40S* |

**Pseudo-labeling (`tools/imit/label_replays.py`, `PSL1`, model = local smoke checkpoint):**

| Metric | Local smoke measured | Gate 5B-1 (L40S) | Gate 5B-2 (L40S) |
| :--- | :--- | :--- | :--- |
| Shards / rows (`M_psl = M_rld1 * C`) / GB | `1` shard / `111,234` rows (`55,617` states x `2` agents) / `21,135,548` bytes (`2.35 MB/replay`, `190 B/row`) | *pending L40S* | *pending L40S* |
| Labeling throughput (rows/s, wall time) | CPU fp32, batch `8192`: `3.30 s` -> `33,708` rows/s | *pending L40S* | *pending L40S* |
| Valid fraction (`valid.mean()`) | `83,182 / 111,234 = 0.7478` | *pending L40S* | *pending L40S* |
| Mean confidence / entropy (valid rows) | `0.0772` / `3.5063` nats | *pending L40S* | *pending L40S* |
| Valid fraction by category (aerial/dense vs rest) | *not broken out in local smoke* (`valid` excludes goal/inactive/last-of-episode transitions only; low confidence is expected from the tiny ID checkpoint) | *pending L40S* | *pending L40S* |

**BC training & offline evaluation (`train_bc.py` + `evaluate_bc.py`):**

| Metric | Local smoke (200 steps, CPU, `--hidden-dims 64,64`) | Gate 5B-1 (L40S) | Gate 5B-2 (L40S) |
| :--- | :--- | :--- | :--- |
| BC steps/s, wall time/epoch, peak VRAM (`amp bf16`) | CPU fp32 (AMP ignored): hidden `[64,64]` SiLU+LayerNorm+residual, batch `256`, `200` steps (`2` epochs, `40,000` train rows capped / `5,578` val rows), training runtime `3.15 s`, total CLI wall `6.25 s`, VRAM n/a (CPU) | *pending L40S* | *pending L40S* |
| Train/val accuracy (overall; pseudo-label top-1 ceiling) | val `top-1 0.0772`, `top-3 0.2115` (`5,578` rows) | *pending L40S* | *pending L40S* |
| Train/val cross-entropy / NLL | val `CE 4.2885`, `NLL 4.2885` | *pending L40S* | *pending L40S* |
| Per-category held-out accuracy (bits 0..7) | present in `bc/report.json` / `eval_combined.json` (all finite) | *pending L40S* | *pending L40S* |
| Exported `policy.npz` size / metadata topology | `72,723` bytes; metadata `obs_dim=89`, `num_actions=90`, layers `[64,64]`, `silu`, `layer_norm=true`, `residual=true`, `shared_head=false`, `mode=1v1`, `normalize_obs=false`; default Stage 1 config `[1024,1024,512,512]` has `1,981,530` params | *pending L40S* | *pending L40S* |
| Python<->C++ forward parity max abs error (`<= 1e-5`) | verified by independent references: Python `BCPolicy` vs NumPy reference `< 1e-5` (`test_imit_bc.py`), C++ loaded `Model` vs float64 manual reference `< 1e-5` (`gigalearn_cuda_phase5b_torch`), RLBot bridge NumPy/PyTorch parity `< 1e-5` (`test_phase5a_architecture.py`); deterministic rerun byte-identical `policy.npz` | *pending L40S* | *pending L40S* |

**Simulator evaluation (`gigalearn_cuda_train --eval-only --guard-eval --eval-report`):**

Command: `--mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 --eval-only --guard-eval --guard-episodes 16 --hidden-dims 64,64 --activation silu --layer-norm --residual --init-policy-weights build/phase5b_smoke/bc/policy.npz --eval-report build/phase5b_smoke/eval_sim.json` (wall `1.59 s`).

| Metric | Local smoke BC policy (16 episodes, RTX 5060) | Gate 5B-1 / 5B-2 (L40S) | Stage 2 after warm-start (reference) |
| :--- | :--- | :--- | :--- |
| `guard_winrate` / `guard_episodes` | `0.5000` (`0` wins / `0` losses / `16` draws = all timeouts) / `16` | *pending L40S* | *pending L40S* |
| `guard_air_dribble_per_min` / `guard_flip_reset_per_min` | `0.0` / `0.0` | *pending L40S* | *pending L40S* |
| `guard_double_tap_per_min` / `guard_musty_per_min` | `0.0` / `0.0` | *pending L40S* | *pending L40S* |
| `guard_mechanical_goal_pct` | `0.0` (`0/0` goals) | *pending L40S* | *pending L40S* |
| `guard_freestyle_score` | `0.0` | *pending L40S* | *pending L40S* |
| `touches_per_min` / `aerial_touch_pct` | `0.0` / `0.0` (`0` touches / `0` aerial) | *pending L40S* | *pending L40S* |
| `air_time_pct` / `spin_without_touch_pct` | `0.0` / `0.0` (`9,600` total agent-steps, `300` guard step iterations) | *pending L40S* | *pending L40S* |
| `nan_count` (must be `0`) / `vram_mb` | `0` (`nan_free=true`) / `2.04 MB` allocated (`1,231.8 MB` driver-used) | *pending L40S* | *pending L40S* |
| RLBot-CUDA bridge smoke (load/export `.npz`, optional match) | `pytest RLBot-CUDA/tests`: `57 passed, 1 skipped` (includes residual/SiLU/GELU/BC `.npz` load/export parity; no live RLBot match run - bindings not installed) | *pending L40S* | *pending L40S* |

**Regression and gate checks (local):** `ctest --preset win-x64-ninja-release` `5/5` passed; `ctest --preset win-x64-ninja-release-torch` `9/9` passed (including `gigalearn_cuda_phase5b_torch`); `python -m pytest tests/python -q` `70 passed`; `RLBot-CUDA` `57 passed, 1 skipped`; 5 oracle repos clean. The local BC smoke policy is intentionally tiny (200 CPU steps) and produces no touches in 20 s guard episodes; the zero freestyle metrics measure a smoke checkpoint, not the pipeline ceiling.

Notes for filling the L40S columns after the server run:

- Record the exact git commit and whether the ID gate passed or the state-only fallback was used. If the
  fallback was used, mark BC/pseudo-label rows as `N/A (fallback)` and record the fallback GLR1/PPO metrics.
- Keep local smoke numbers separate from L40S numbers (different columns).
- Keep numbers parsed from actual outputs (`manifest.json`, `id_ckpt/metrics.json`, `report.json`,
  `eval_sim.json`, `/usr/bin/time -v` or equivalent) and compare measured bytes/replay against the
  derived formulas so the runbook disk table is calibrated.

---

## Phase 5C — Stage 2/3 (in progress)

> **Status (2026-12-22):** Local **Gate 5C-1 (RTX 5060)** benchmark and Stage 2 smoke
> measurements below are filled from actual command output (no values are fabricated). The build is
> the Phase 5C working tree on commit `b1bde0742caa55e7c98aaa0ebd742a6ae2b791b4` (Phase 5B) plus
> uncommitted Phase 5C changes. **Real Ada 4000 Stage 2 (Gate 5C-2)** and **L40S Stage 3
> (Gate 5C-3)** columns remain `PENDING` (they depend on Phase 5B Gates 5B-1/5B-2 and server
> execution; see [`PHASE5C_RUNBOOK.md`](PHASE5C_RUNBOOK.md)).

### Local RTX 5060 benchmark regression (1v1 / 2v2, eager & `--cuda-graph`)

Methodology: `--num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --seed 42`; 5
alternating rounds per configuration (round-robin order `1v1 eager -> 1v1 graph -> 2v2 eager ->
2v2 graph`) on the same workstation session; the table reports the **median of the 5 runs**; raw
log `build/phase5c_smoke/bench_runs.log`. `gigalearn_cuda_bench` uses the default `RewardConfig`,
where all Phase 5C `reward_weights`/`penalty_weights` are `0.0` (new-term fast path; Phase 5A
detectors remain always-on). Acceptance target: `<= 5%` detector/reward-event regression vs the
documented Phase 5A medians.

```powershell
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

| Mode | Config | Baseline (Phase 5A) env/s | Phase 5C eager env/s | Phase 5C `--cuda-graph` env/s | Delta vs baseline | Agent/s / ticks/s | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `1v1` | Eager | `3,011,108` | `4,472,346` | n/a | **`+48.53%`** | `8,944,692` / `35,778,769` | `0.9159 ms/step` (`0.4579 s` median); 5-run range `4,470,311–4,483,374` env/s |
| `1v1` | `--cuda-graph` | `3,639,317` | n/a | `5,371,033` | **`+47.58%`** | `10,742,065` / `42,968,261` | `0.7626 ms/step` (`0.3813 s` median); 5-run range `5,354,748–5,374,507` env/s |
| `2v2` | Eager | `1,463,154` | `2,147,322` | n/a | **`+46.76%`** | `8,589,288` / `17,178,576` | `1.9075 ms/step` (`0.9537 s` median); 5-run range `2,144,938–2,151,124` env/s |
| `2v2` | `--cuda-graph` | `1,671,757` | n/a | `2,467,240` | **`+47.64%`** | `9,872,870` / `19,745,740` | `1.6595 ms/step` (`0.8297 s` median); 5-run range `2,464,892–2,470,240` env/s |

- **Delta interpretation (honest, no control build):** all four configurations measured ~`+47–49%`
  **above** the documented Phase 5A medians, i.e. no `>5%` regression. Because the Phase 5A column
  was measured in an earlier session and **no same-session Phase 5A control build was run** (no
  clean rebuild/checkout during Gate 5C-1), this positive delta cannot be attributed to Phase 5C
  code; it reflects a different session/GPU-load state. Against the historical `v1.0.0` Phase 3
  table above (`4,652,508` / `5,569,308` / `2,243,602` / `2,572,706` env/s), the current medians
  are `-3.87%` / `-3.56%` / `-4.29%` / `-4.06%` (within `<=5%`).
- **GPU clock/load observed during timed runs:** `2767 MHz` SM (`3090 MHz` max), `13801–14001 MHz`
  memory (`14001 MHz` max), `51–59 W`, `48–52 °C` (`nvidia-smi` sampled before/after each run; the
  first run started from idle `532 MHz` and boosted to `2767 MHz` during warmup). Clock/load
  alone does not explain the large positive delta vs the older Phase 5A table; no counterfactual
  baseline measurement was invented.

Environment:

| Field | Value |
| :--- | :--- |
| Date / commit / run label | `2026-12-22`, local Gate 5C-1 (`build/phase5c_smoke/`); working tree on `b1bde0742caa55e7c98aaa0ebd742a6ae2b791b4` (Phase 5B commit) + uncommitted Phase 5C changes |
| GPU / driver / CUDA Toolkit / LibTorch | NVIDIA GeForce RTX 5060 (`8151 MiB`, `sm_120`), driver `621.24`; CUDA Toolkit `13.4` (`V13.4.92`, `nvcc`); LibTorch `2.16.0+cu134` at `C:/libtorch-cu134` (CMakeCache: `GIGALEARN_ENABLE_TORCH=ON`, `Torch_DIR=C:/libtorch-cu134/share/cmake/Torch`); Python `3.14.7`, NumPy `2.5.3`, pytest `9.1.1`, Python `torch 2.14.1+cpu` (offline tools only) |
| CPU / RAM / Windows or Linux build preset | AMD Ryzen 5 5500 (6C/12T), `16,645,428 KB` visible RAM; Windows 11 Pro `10.0.26200`; presets `win-x64-ninja-release` (`GIGALEARN_ENABLE_TORCH=OFF`) and `win-x64-ninja-release-torch` (`ON`); CMake `4.4.3`, Ninja `1.13.2`, MSVC `14.51.36231` / VS Build Tools `18.9.2` |
| Baseline commit used for side-by-side comparison | None run this session; deltas are against the documented Phase 5A medians and historical `v1.0.0` table above (no control build executed) |

### Local Stage 2 smoke (BC `.npz` + new rewards + pool + guard/supervisor)

Methodology: follow [`PHASE5C_RUNBOOK.md`](PHASE5C_RUNBOOK.md) §2 — local RTX 5060 `TORCH=ON`
smoke warm-starting from the Phase 5B local BC fixture (`build/phase5b_smoke/bc/policy.npz`,
topology `[64,64]`, `silu`, LayerNorm, residual) with the 2-entry fixture pool manifest, new
mechanical rewards/penalty active, guard eval and supervisor dry-run/rule with
`--reward-hack-guard`. Record parsed values only; for production topology `[1024,1024,512,512]`
record the BC fixture path/metadata separately. All numbers below were parsed from actual artifacts
under `build/phase5c_smoke/` (gitignored, untracked: `metrics.jsonl`, `metrics_resume.jsonl`,
`metrics_pool_pt.jsonl`, `eval_bc.json`, `train.log`, `train.err.log`, `decision_log.md`,
`ckpt/POOL_STATE.json`, `ckpt/rollback_state.json`, shell stopwatch) unless explicitly marked as an
estimate/`PENDING`.

**Fixture and command details actually used**

- **BC bundle:** copied `build/phase5b_smoke/bc/policy.npz` -> `build/phase5c_smoke/bc/policy.npz`
  (`72,723` bytes); metadata is stored in the `.npz` as `metadata.npy` (1-D `uint8` JSON array):
  `obs_dim=89`, `num_actions=90`, `policy_layer_sizes=[64,64]`, `activation="silu"`,
  `layer_norm=true`, `residual=true`, `shared_head=false`, `mode="1v1"`, `normalize_obs=false`.
- **Config:** copied `configs/stage2_1v1.json` -> `build/phase5c_smoke/config.json` (shipped
  `version: 2`), then set `self_play.pool_fraction = 1.0`, `self_play.pool_sampling = "uniform"`.
  Shipped balanced weights active: `reward_weights` `goal=10`, `touch=1`, `flip_reset=0.5`,
  `double_tap=0.5`, `double_tap_goal=1.0`, `musty_flick=0.5`, `mechanical_goal=1.0`,
  `air_time=0.05`; `penalty_weights.spin_without_touch=0.05`.
- **Main pool manifest:** `build/phase5c_smoke/pool/pool.json` with 2 npz entries `bc_smoke_v1`,
  `bc_smoke_v2` both `path: "..\bc\policy.npz"`, `weight=1.0`, `elo=1000.0`, `tag="bc"`,
  `source="phase5b_smoke"`. `python tools\checkpoint_pool.py validate --pool
  build\phase5c_smoke\pool\pool.json --active-mode 1v1 --json` -> `ok=true`, `entry_count=2`,
  `errors=[]`; `list` shows both entries (`mode=1v1`, `exists=yes`, `weight=1`, `elo=1000.00`).
- **Extra `.pt` pool-entry test (`pool_pt`):** `build/phase5c_smoke/pool_pt/pool.json` has
  `bc_smoke_v1` (npz) + `smoke_ckpt_pt` (`path: "..\ckpt"`, checkpoint directory with `POLICY.pt`
  and `TRAIN_STATE.json`). `validate --pool build\phase5c_smoke\pool_pt\pool.json --active-mode
  1v1 --json` -> `ok=true`, `entry_count=2`, `errors=[]`; entry kind `dir` with
  `global_steps=532480`, `update=152`; `list` shows both. A separate 8-update trainer smoke
  (`--total-steps 16384 --minibatch-size 4096 --epochs 1 --hidden-dims 64,64 --activation silu
  --residual --layer-norm --init-policy-weights build\phase5c_smoke\bc\policy.npz --self-play
  --self-play-chance 1.0 --opponent-pool build\phase5c_smoke\pool_pt --pool-sampling uniform
  --pool-skip-incompatible --pool-max-entries 16 --elo --elo-interval 2 --elo-envs 64 --elo-steps
  256 --cuda-graph --amp bf16 --metrics-file build\phase5c_smoke\metrics_pool_pt.jsonl --seed 42
  --config build\phase5c_smoke\config.json`, wall `5.95 s`) completed all 8 updates,
  `nan_count=0`, all finite, `pool_entries=2` on every row, and selected `smoke_ckpt_pt` 6 times /
  `bc_smoke_v1` 2 times with no incompatible-entry warnings — confirms C++ loading/selection of a
  `.pt` checkpoint-directory pool entry.
- **BC `--eval-only` baseline** (wall `1.75 s`): command
  `--mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 --hidden-dims 64,64 --activation
  silu --residual --layer-norm --eval-only --guard-eval --guard-episodes 16
  --init-policy-weights build\phase5c_smoke\bc\policy.npz --eval-report
  build\phase5c_smoke\eval_bc.json`. `eval_bc.json`: `guard_winrate=0.5` (`0` wins / `0` losses /
  `16` draws), `guard_episodes=16`, `guard_freestyle_score=0`, all `guard_*_per_min=0`, `touches=0`,
  `total_agent_steps=9600`, `steps_executed=300`, `nan_count=0`, `nan_free=true`,
  `vram_allocated_mb=2.0439453125`, `vram_driver_used_mb=1231.75`, `policy_layers=[64,64]`,
  `critic_layers=[64,64]`, `obs_dim=89`, `num_actions=90`, `activation="silu"`, `layer_norm=true`,
  `residual=true`, `shared_head=false`.

Exact Stage 2 smoke command executed (full run completed as written — no shortened `--total-steps`
was needed; wall `108.79 s`):

```powershell
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 524288 --minibatch-size 4096 --epochs 1 `
  --hidden-dims 64,64 --activation silu --residual --layer-norm `
  --config build\phase5c_smoke\config.json `
  --init-policy-weights build\phase5c_smoke\bc\policy.npz `
  --freeze-policy-updates 2 --policy-lr 1e-5 --critic-lr 3e-4 `
  --lr-schedule cosine --lr-final 1e-5 `
  --state-setter weighted --replay-file build\phase5b_smoke\rld1\glr\1v1_curated.bin `
  --self-play --self-play-chance 0.25 `
  --opponent-pool build\phase5c_smoke\pool --pool-sampling uniform --pool-skip-incompatible --pool-max-entries 16 `
  --save-versions --versions-dir build\phase5c_smoke\versions --version-every-updates 4 `
  --elo --elo-interval 4 --elo-envs 64 --elo-steps 512 `
  --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 `
  --cuda-graph --amp bf16 `
  --save build\phase5c_smoke\ckpt --save-interval 2 `
  --metrics-file build\phase5c_smoke\metrics.jsonl --seed 42
```

| Metric | Local RTX 5060 Stage 2 smoke | Gate 5C-2 (Ada 4000) | Gate 5C-3 (L40S Stage 3) |
| :--- | :--- | :--- | :--- |
| Date / commit / GPU / driver / CUDA / LibTorch | `2026-12-22`; working tree on `b1bde0742caa55e7c98aaa0ebd742a6ae2b791b4` (Phase 5B) + uncommitted Phase 5C changes; RTX 5060 (`8151 MiB`, `sm_120`), driver `621.24`, CUDA `13.4` (`V13.4.92`), LibTorch `2.16.0+cu134` | `PENDING` (after Gates 5B-1/5B-2) | `PENDING` |
| BC `.npz` path / metadata (`obs_dim`, `num_actions`, layers, activation, LayerNorm, residual, shared head) | `build/phase5c_smoke/bc/policy.npz` (`72,723` bytes, copied from `build/phase5b_smoke/bc/policy.npz`); `obs_dim=89`, `num_actions=90`, layers `[64,64]`, `silu`, LayerNorm `true`, residual `true`, shared head `false`, mode `1v1`, `normalize_obs=false`; `.npz` entry `metadata.npy` (uint8 JSON array) | `PENDING` | `PENDING` |
| Config copy (`stage2_1v1_explore.json` / `stage2_1v1.json` / `stage3_1v1.json`) and overrides | `configs/stage2_1v1.json` -> `build/phase5c_smoke/config.json` (shipped `version=2`); smoke overrides `self_play.pool_fraction=1.0`, `pool_sampling="uniform"`; hot-reload edit bumped to `version=3`: `reward_weights.air_time 0.05->0.06`, `penalty_weights.spin_without_touch 0.05->0.06`, `self_play.pool_fraction 1.0->0.95` | `PENDING` | `PENDING` |
| Pool manifest entries (ids, `.npz`/`.pt` kinds) / `checkpoint_pool.py validate` result | `build/phase5c_smoke/pool/pool.json`: 2 npz entries `bc_smoke_v1`, `bc_smoke_v2` -> `..\bc\policy.npz` (`weight=1.0`, `elo=1000.0`); `validate --active-mode 1v1 --json` -> `ok=true`, `entry_count=2`, `errors=[]`; `list` shows both (`exists=yes`). Extra `pool_pt/pool.json` (`bc_smoke_v1` npz + `smoke_ckpt_pt` dir `..\ckpt`) also `ok=true` and loaded/selected by the 8-update trainer smoke (`smoke_ckpt_pt` 6/8) | `PENDING` | `PENDING` |
| `pool_entries` / `pool_elo` / `pool_win_rate` / `pool_selected_id` (finite, non-empty selection) | `pool_entries=2` on all `148` rows; `pool_elo` min `984.368164` / max `1006.23596` / final `1006.23596` (finite every row; persisted in `POOL_STATE.json`); `pool_win_rate` values `{-1, 0, 0.5, 0.666666687, 1}` (sentinel `-1` before match/no goals; final `0.5`); `pool_selected_id` non-empty on `39` rows (`bc_smoke_v1` `21`, `bc_smoke_v2` `18`; first update `1`, last update `148`) | `PENDING` | `PENDING` |
| Steps / updates / wall time / overall `agent/s` (`sps_env`, `sps_train`) | `524,288` agent steps / `148` updates / `108.79 s` wall; overall `4,819` agent/s (`524,288 / 108.79`), `env_steps=303,104`; final `sps_env=132,254`, final `sps_train=44,120`; medians over rows `sps_env=280,637`, `sps_train=87,330`; `total_touches=292`, `total_goals=65`, final `mean_reward=+0.00291834`, final `ev=0.552106`, final `elo=1038.52` | `PENDING` | `PENDING` |
| `metrics.jsonl` rows / keys per row / `nan_count` (must be `0`) / all values finite | `148` rows; `47` keys on normal update rows / `55` keys on the `37` guard-eval rows (`8` extra `guard_*` keys; `55` distinct keys total); `nan_count` sum `0` (`0` every row); all numeric values finite, no nulls/NaN/Inf; all 7 new reward/penalty keys present and finite on every row | `PENDING` | `PENDING` |
| Reward telemetry: `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`, `reward_musty_flick`, `reward_mechanical_goal`, `reward_air_time`, `penalty_spin_without_touch` | Ranges over all 148 rows (all finite): `reward_flip_reset` `0`; `reward_double_tap` `0`; `reward_double_tap_goal` `0`; `reward_musty_flick` `0–0.000366210938`; `reward_mechanical_goal` `0–0.000244140625`; `reward_air_time` `0–0.00817871001`; `penalty_spin_without_touch` `0.0227539036–0.0408105478` (last `0.0370019525`) | `PENDING` | `PENDING` |
| Freestyle/guard: `air_time_pct`, `spin_without_touch_pct`, mechanic events, `guard_winrate`, `guard_freestyle_score`, `guard_episodes`, `guard_*_per_min` | `air_time_pct` `87.30–92.36%` (last `90.09%`); `spin_without_touch_pct` `45.51–68.02%` (last `61.67%`); event sums `musty_flick_events=18`, `mechanical_goals=1` (`mechanical_goal_pct` max `50.0%`), `air_dribble_events=0`, `flip_reset_events=0`, `double_tap_events=0`, `double_tap_goals=0`; `37` guard rows, all guard fields finite: `guard_winrate=0.5`, `guard_episodes=8`, `guard_freestyle_score=0`, all `guard_*_per_min=0`, `guard_mechanical_goal_pct=0` | `PENDING` | `PENDING` |
| VRAM: `vram_mb` allocated / driver used; pool budget (`~10 MB` per `[1024,1024,512,512]` policy; 8–16 entries `~80–160 MB`, estimate vs measured) | `vram_mb` (driver used in metrics) `1377.75–1429.75 MB`, final `1429.75 MB`; final log `vram_mb=3.7 (gpu_used=1429.8)` = torch allocated / driver used; `[64,64]` pool entries are tiny (`ckpt/POLICY.pt` `73,490` bytes); production `[1024,1024,512,512]` pool budget `~10 MB/entry` / `~80–160 MB` for 8–16 entries remains an estimate, not measured locally | `PENDING` | `PENDING` |
| Supervisory run: mode (`dry-run`/`rule`/`llm`), edits applied, cooldown/rollbacks, `--reward-hack-guard` flags and outcomes | `dry-run --once`: exit `0`, `action=edit` proposal (`ppo.lr 0.000345`, `mutator_weights.aerial 0.12`), `[DRY-RUN]` log appended; config SHA256 unchanged (`9698AC0F...D847`), checkpoint file hashes unchanged, no `rollback_state.json` created. `rule --once --reward-hack-guard`: exit `0`, `action=rollback`, reason `reward_hacking_spin_without_touch` (`spin_without_touch_pct=61.67% >= 25.00%`, rose `16.16pp` vs baseline `45.51%`, `air_dribble_events 0 vs 0`, `touches_per_min 0 vs 41.3086`); wrote `ckpt/rollback_request.json` (`target=best`, `request_id=1`) and `ckpt/rollback_state.json` (`rollback_count=1`, `next_request_id=2`, `best_elo=1038.52014`, `best_update=144`, `last_rollback_update=148`, `prev_config=null`); config hash unchanged (no prior edit to restore) | `PENDING` | `PENDING` |
| Checkpoint/resume: `POOL_STATE.json` present/restored, `guard_anchor/` saved, `--resume` continuation verified | Checkpoint contains `POLICY.pt`, `CRITIC.pt`, `POLICY_OPTIM.pt`, `CRITIC_OPTIM.pt`, `TRAIN_STATE.json` (`[64,64]`, `silu`, LayerNorm, residual, `has_shared_head=false`, `lr_schedule=cosine`, `policy_frozen_remaining=0`, `guard_last_eval_update=148`), `SKILL_RATINGS.json`, `POOL_STATE.json`, `guard_anchor/POLICY.pt`, `best/`; `versions/` has `16` snapshots. Resume from update `148` (no `--init-policy-weights`) succeeded after adding `--lr-schedule cosine --lr-final 1e-5`; `--total-steps 532480` ran 4 updates (`149–152`) in `3.59 s`, `nan_count=0`, all finite, first row `pool_elo=1006.23596` matching saved rating, entry ELOs restored (`bc_smoke_v1` `980.697876` unchanged; `bc_smoke_v2` `1013.06616 -> 1020.90894`), `metrics_resume.jsonl` written (4 rows; guard row at update 152) | `PENDING` | `PENDING` |
| Hot-reload: `active_config_version` changes for new reward/penalty/pool keys without CUDA-Graph recapture | Initial `active_config_version=2` (updates `1–4`); config edited atomically `1.14 s` after launch (after first metrics row) to `version=3` (`air_time 0.05->0.06`, `spin_without_touch 0.05->0.06`, `pool_fraction 1.0->0.95`); `active_config_version=3` in updates `5–148` (`144` rows), run completed `Done ... config_v=3`, no crash or CUDA-Graph recapture error; stderr had only the two expected immutable structural warnings (`hidden_dim 64->1024`, `num_layers 2->4`) from the template `structural` block vs smoke `[64,64]` CLI topology, ignored as designed | `PENDING` | `PENDING` |
| `gigalearn_cuda_train --eval-only --guard-eval` BC baseline report (finite, `nan_count=0`) | `eval_bc.json` written (wall `1.75 s`): `guard_winrate=0.5` (`16` draws / `16` episodes), `guard_episodes=16`, `guard_freestyle_score=0`, all freestyle/guard per-min `0`, `touches=0`, `total_agent_steps=9600`, `nan_count=0`, `nan_free=true`, `vram_allocated_mb=2.0439453125`, `vram_driver_used_mb=1231.75` | `PENDING` | `PENDING` |
| Test suites: CTest `TORCH=OFF` / `TORCH=ON`, `pytest tests/python` (report actual output; do not restate unverified counts) | Verified this session: CTest `TORCH=OFF` `6/6` passed (`3.25 s`, includes `gigalearn_cuda_phase5c`); CTest `TORCH=ON` `11/11` passed (`17.31 s`, includes `gigalearn_cuda_phase5c` + `gigalearn_cuda_phase5c_torch`); `pytest tests\python -q` `99 passed` (`46.41 s`); all 5 read-only sibling repos clean under `git status --porcelain` | n/a | n/a |

Notes and deviations from the runbook (all recorded honestly):

- **Runbook fixes from real execution:** (1) §0.1/§3.1 metadata inspection used `z.read('metadata')`,
  which fails on the Phase 5B fixture because its JSON is stored as `metadata.npy` (1-D `uint8`
  array); the runbook snippets now handle both forms. (2) §2.3 resume command omitted the
  structural `--lr-schedule cosine --lr-final 1e-5`; the first attempt failed with
  `Learner::load_checkpoint: checkpoint lr_schedule mismatch: checkpoint has 'cosine', requested
  'constant'`, then succeeded with the flags added (runbook updated). (3) The shipped
  `configs/stage2_1v1.json` already has `version: 2`, so hot-reload incremented `2 -> 3` (not
  `1 -> 2`). (4) Local resume used `--total-steps 532480` (`4` updates, `3.59 s`) instead of
  `1048576` to keep Gate 5C-1 short; the main Stage 2 smoke ran the full `524288` steps as written
  (`108.79 s`). (5) The supervisor `rule --once --reward-hack-guard` pass intentionally fired
  `reward_hacking_spin_without_touch` on the tiny BC smoke policy (high spin-without-touch, no
  touch/mechanic increase) and wrote a rollback request; the smoke run had already completed, so
  no trainer processed that queued request (a subsequent resume would process it).
- **Still pending:** Ada 4000 Gate 5C-2 and L40S Gate 5C-3 columns (including real Stage 3 style
  self-play, LLM supervisor mode, production `[1024,1024,512,512]` topology timings, and measured
  production pool VRAM budget). Local numbers above are from the `[64,64]` smoke fixture and are
  not convergence benchmarks.
