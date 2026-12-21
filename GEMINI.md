---
description: Antigravity workspace rules and progressive skill index for GigaLearn-CUDA (C++20 + CUDA + LibTorch zero-copy GPU PPO trainer over RocketSim-CUDA).
---

# GEMINI.md — GigaLearn-CUDA

Workspace-level rules for **Google Antigravity** operating in `C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA`.

## Relationship to `AGENTS.md`

Obey all architectural invariants, read-only oracle boundaries, `cudaStream_t` lifetime rules, action/state semantics, and build commands in [AGENTS.md](AGENTS.md). This file adds Antigravity operational rules and the skill index without duplicating `AGENTS.md`.

## Antigravity Workflow Rules

1. **Windows PowerShell 5.1 Only:** Use PowerShell 5.1 syntax (`;`, `$LASTEXITCODE`, `$?`). Never use bashisms (`&&`, `||`) or POSIX-only commands (`grep`, `head`, `tail`, `rm -rf`). Never run `git push`.
2. **Read-Only Oracle Verification:** Before referencing any symbol, struct layout, header, or CMake target from `RocketSim`, `RocketSim-Original`, `RLGym-CUDA`, `RLGym-Original`, or `GigaLearn-Original`, inspect the real file on disk (or check [docs/ARCHITECTURE_MAPPING.md](docs/ARCHITECTURE_MAPPING.md)). Never modify sibling repositories.
3. **Phase Boundaries:** Respect the active roadmap phase in [docs/DECISIONS.md](docs/DECISIONS.md). In Phase 0, keep `GIGALEARN_ENABLE_TORCH=OFF` by default and do not add speculative trainer stubs outside the agreed milestone scope.
4. **Skill Lock Integrity:** Keep `.agents/skills/` and `skills-lock.json` tracked in git. Never gitignore, edit, or delete installed skills without updating `skills-lock.json` and [docs/SKILLS.md](docs/SKILLS.md) in lockstep.
5. **Real Build & Test Verification:** Verify C++/CUDA changes by entering VS DevShell and running `cmake --preset win-x64-ninja-release`, `cmake --build --preset win-x64-ninja-release`, and `ctest --preset win-x64-ninja-release --output-on-failure`. Never claim passing builds or GPU execution without running them.

## Progressive Disclosure Skill Index

Load the relevant `SKILL.md` under `.agents/skills/` before starting specialized engineering work (see [docs/SKILLS.md](docs/SKILLS.md) for provenance):

- **C++20 & Core Guidelines:**
  - `.agents/skills/cpp-coding-standards/SKILL.md` — C++ Core Guidelines for safety, RAII, const-correctness, and type clarity.
  - `.agents/skills/modern-cpp/SKILL.md` — Modern C++20/23 idioms, `std::span`, concepts, and bug-eliminating patterns.
- **CMake & Windows Build Systems:**
  - `.agents/skills/cmake/SKILL.md` — Target-based modern CMake, presets, Ninja/MSVC/CUDA toolchain integration.
- **CUDA Kernels, Streams, Graphs & Diagnostics:**
  - `.agents/skills/cuda/SKILL.md` — CUDA C++ kernel design, coalesced SoA memory access, occupancy, and `nvcc` flags.
  - `.agents/skills/cuda-streams/SKILL.md` — Cross-stream tensor lifetimes, event synchronization, and avoiding allocator hazards.
  - `.agents/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md` — CUDA Graph capture workflows and driver-overhead elimination.
  - `.agents/skills/cuda-profiling/SKILL.md` — Nsight Systems (`nsys`) and Nsight Compute (`ncu`) kernel/timeline profiling.
  - `.agents/skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md` — `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`, `synccheck`) debugging.
- **LibTorch / PyTorch C++ & GPU Model Profiling:**
  - `.agents/skills/pytorch-patterns/SKILL.md` — Idiomatic PyTorch/LibTorch tensor, autograd, and reproducibility patterns.
  - `.agents/skills/profile-model/SKILL.md` — Interpreting PyTorch/LibTorch profiler traces and GPU idle gaps.
- **High-Throughput Reinforcement Learning & PPO:**
  - `.agents/skills/pufferlib/SKILL.md` — High-throughput vectorized RL loops, buffer layout, and PPO throughput patterns.
  - `.agents/skills/rl-policy-optimization/SKILL.md` — PPO / policy-gradient algorithm math, GAE, clipping, and reward design.
- **C++ / CUDA Testing:**
  - `.agents/skills/cpp-testing/SKILL.md` — GoogleTest / CTest test design, fixtures, and GPU smoke/parity assertions.
- **Architecture & Technical Documentation:**
  - `.agents/skills/architecture-patterns/SKILL.md` — Clean module boundaries and dependency inversion between CUDA sim and trainer layers.
  - `.agents/skills/architecture-decision-records/SKILL.md` — Writing and maintaining ADRs in `docs/DECISIONS.md`.
  - `.agents/skills/technical-documentation/SKILL.md` — Developer documentation structure, style, and accuracy audits.
  - `.agents/skills/documentation/SKILL.md` — READMEs, onboarding guides, and operational runbooks.
  - `.agents/skills/document-public-apis/SKILL.md` — Public API documentation completeness checks.

## Quick Reference Index

- Ecosystem overview & quick start: [README.md](README.md)
- Audited toolchain & LibTorch guide: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)
- Verified `GigaLearn-Original` ↔ `RocketSim-CUDA` mapping: [docs/ARCHITECTURE_MAPPING.md](docs/ARCHITECTURE_MAPPING.md)
- Architecture decisions & roadmap: [docs/DECISIONS.md](docs/DECISIONS.md)
- Installed skills inventory: [docs/SKILLS.md](docs/SKILLS.md)
