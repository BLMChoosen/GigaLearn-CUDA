# Project-Scoped Skills Inventory

All **18** project-scoped skills are installed directly inside `GigaLearn-CUDA` at `.agents/skills/<skill-name>/SKILL.md` and pinned in [`skills-lock.json`](../skills-lock.json) (lockfile `version: 2`). Both `.agents/skills/` and `skills-lock.json` are tracked by git so every agent session has deterministic, version-pinned domain guidance.

---

## Domain Summary

| Domain | Count | Installed Skills |
| :--- | :---: | :--- |
| **C++20 & Core Guidelines** | 2 | `cpp-coding-standards`, `modern-cpp` |
| **CMake Build Systems** | 1 | `cmake` |
| **CUDA, Streams, Graphs & Sanitizer** | 5 | `cuda`, `cuda-profiling`, `cuda-streams`, `nemo-mbridge-perf-cuda-graphs`, `compute-sanitizer-diagnose-cuda-bugs` |
| **LibTorch / PyTorch** | 2 | `pytorch-patterns`, `profile-model` |
| **Reinforcement Learning / PPO** | 2 | `pufferlib`, `rl-policy-optimization` |
| **C++ / CUDA Testing** | 1 | `cpp-testing` |
| **Software Architecture & ADRs** | 2 | `architecture-patterns`, `architecture-decision-records` |
| **Technical Documentation** | 3 | `documentation`, `technical-documentation`, `document-public-apis` |

*(Total across all domains: 2 + 1 + 5 + 2 + 2 + 1 + 2 + 3 = **18** skills.)*

---

## Complete 1:1 Skill Inventory

### 1. C++20 & Core Guidelines

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `cpp-coding-standards` | `affaan-m/ECC` (`2cf567c0`) | `skills/cpp-coding-standards/SKILL.md` | `.agents/skills/cpp-coding-standards/SKILL.md` | Enforce C++ Core Guidelines, RAII ownership for CUDA streams/contexts, `const` correctness, and zero-leak resource wrappers. |
| `modern-cpp` | `trailofbits/skills` (`c8b88217`) | `plugins/modern-cpp/skills/modern-cpp/SKILL.md` | `.agents/skills/modern-cpp/SKILL.md` | Guide idiomatic C++20 usage (`std::span`, concepts, `constexpr`, smart pointers, clean error handling) in `gigalearn_cuda_core`. |

### 2. CMake Build Systems

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `cmake` | `mohitmishra786/low-level-dev-skills` (`92ded2dd`) | `skills/build-systems/cmake/SKILL.md` | `.agents/skills/cmake/SKILL.md` | Structure modern target-based `CMakeLists.txt`, `CMakePresets.json`, out-of-tree `RocketSim::CUDA` consumption, and optional `Torch` discovery. |

### 3. CUDA, Streams, Graphs & Sanitizer

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `cuda` | `mohitmishra786/low-level-dev-skills` (`92ded2dd`) | `skills/gpu/cuda/SKILL.md` | `.agents/skills/cuda/SKILL.md` | Design coalesced SoA CUDA kernels for `ObsBuilder`, `RewardFunction`, `ActionParser`, `StateSetter`, `TerminalCondition`, and GPU `GAE`. |
| `cuda-profiling` | `mohitmishra786/low-level-dev-skills` (`92ded2dd`) | `skills/gpu/cuda-profiling/SKILL.md` | `.agents/skills/cuda-profiling/SKILL.md` | Profile rollout + PPO update kernels with Nsight Systems (`nsys`) and Nsight Compute (`ncu`) to remove warp stalls and bandwidth bottlenecks. |
| `cuda-streams` | `pytorch/pytorch` (`f00f0713`) | `.agents/skills/cuda-streams/SKILL.md` | `.agents/skills/cuda-streams/SKILL.md` | Coordinate caller-owned `cudaStream_t`, LibTorch `c10::cuda::CUDAStream` guards, and cross-stream tensor lifetimes without race conditions. |
| `nemo-mbridge-perf-cuda-graphs` | `NVIDIA/skills` (`9ff0dca9`) | `skills/nemo-mbridge-perf-cuda-graphs/SKILL.md` | `.agents/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md` | Validate static-address buffer discipline and end-to-end CUDA Graph capture/replay across simulation, inference, and training steps. |
| `compute-sanitizer-diagnose-cuda-bugs` | `NVIDIA/skills` (`9ff0dca9`) | `skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md` | `.agents/skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md` | Run `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) on custom CUDA obs/reward/GAE kernels to catch OOB or race bugs early. |

### 4. LibTorch / PyTorch

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `pytorch-patterns` | `affaan-m/ECC` (`2cf567c0`) | `skills/pytorch-patterns/SKILL.md` | `.agents/skills/pytorch-patterns/SKILL.md` | Maintain reproducible Actor-Critic architectures, `torch::from_blob` device/dtype discipline, gradient clipping, and AMP/half-precision patterns. |
| `profile-model` | `meta-pytorch/skills` (`15ea4002`) | `skills/profile-model/SKILL.md` | `.agents/skills/profile-model/SKILL.md` | Diagnose LibTorch/PyTorch operator overhead, unexpected host syncs, and memory allocator fragmentation during PPO updates. |

### 5. Reinforcement Learning / PPO

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `pufferlib` | `davila7/claude-code-templates` (`3a8472fa`) | `cli-tool/components/skills/scientific/pufferlib/SKILL.md` | `.agents/skills/pufferlib/SKILL.md` | Guide high-throughput vectorized multi-agent RL buffer layout (`ExperienceBuffer`), zero-copy rollouts, and masked GPU resets. |
| `rl-policy-optimization` | `aiming-lab/AutoResearchClaw` (`be4ba475`) | `researchclaw/skills/builtin/domain/rl-policy-optimization/SKILL.md` | `.agents/skills/rl-policy-optimization/SKILL.md` | Guide PPO clipping, GAE advantage/return normalization, entropy scheduling, action masking, and reward shaping stability. |

### 6. C++ / CUDA Testing

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `cpp-testing` | `affaan-m/ECC` (`2cf567c0`) | `skills/cpp-testing/SKILL.md` | `.agents/skills/cpp-testing/SKILL.md` | Structure CTest targets (`gigalearn_cuda_smoke`), GoogleTest suites, and differential GPU vs `GigaLearn-Original` parity tests. |

### 7. Software Architecture & ADRs

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `architecture-patterns` | `wshobson/agents` (`9b7e23a3`) | `plugins/backend-development/skills/architecture-patterns/SKILL.md` | `.agents/skills/architecture-patterns/SKILL.md` | Maintain clean separation between `RocketSim::CUDA` physics, CUDA kernel pipelines, LibTorch PPO modules, and telemetry adapters. |
| `architecture-decision-records` | `wshobson/agents` (`9b7e23a3`) | `plugins/documentation-generation/skills/architecture-decision-records/SKILL.md` | `.agents/skills/architecture-decision-records/SKILL.md` | Document major engineering choices and trade-offs cleanly in `docs/DECISIONS.md`. |

### 8. Technical Documentation

| Skill | Upstream Source (`owner/repo@skill`) | Upstream `skillPath` | Local Path | Concrete Purpose in `GigaLearn-CUDA` |
| :--- | :--- | :--- | :--- | :--- |
| `documentation` | `anthropics/knowledge-work-plugins` (`cda82fc8`) | `engineering/skills/documentation/SKILL.md` | `.agents/skills/documentation/SKILL.md` | Structure onboarding guides, README sections, operational runbooks, and phase roadmaps. |
| `technical-documentation` | `wondelai/skills` (`a060189f`) | `technical-documentation/SKILL.md` | `.agents/skills/technical-documentation/SKILL.md` | Enforce code-verified developer documentation style (no unverified symbols, clear PowerShell 5.1 procedures and tables). |
| `document-public-apis` | `pytorch/pytorch` (`f00f0713`) | `.agents/skills/document-public-apis/SKILL.md` | `.agents/skills/document-public-apis/SKILL.md` | Keep public C++/CUDA headers and API surfaces cleanly documented with accurate signatures and invariants. |

---

## Parity Verification (Windows PowerShell 5.1)

Run this command to verify 1:1 parity between `skills-lock.json` and `.agents/skills/*/SKILL.md`:

```powershell
$lock = Get-Content C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA\skills-lock.json | ConvertFrom-Json
$lockNames = $lock.skills.PSObject.Properties.Name | Sort-Object
$diskNames = Get-ChildItem C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA\.agents\skills -Directory |
    Where-Object { Test-Path (Join-Path $_.FullName 'SKILL.md') } |
    Select-Object -ExpandProperty Name | Sort-Object
Compare-Object $lockNames $diskNames
```

Expected: empty `Compare-Object` output (0 mismatches) and `18` skills present.
