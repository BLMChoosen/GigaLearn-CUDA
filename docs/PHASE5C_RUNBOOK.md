# Phase 5C Runbook — Stage 2 (Freestyle RL) & Stage 3 (Style Self-Play + External Pool)

Step-by-step operational book for **Stage 2** (BC warm-start → freestyle RL with mechanical rewards,
spinning penalty and per-term telemetry) and **Stage 3** (residual style weights + self-play against
an external opponent pool) on **Ada 4000 / local RTX 5060 smoke** and **L40S**.

> **Execution status — read first:** Phase 5C code, configs and tools are frozen by
> [`docs/PHASE5C_CONTRACTS.md`](PHASE5C_CONTRACTS.md). **Real Ada 4000 Stage 2 (Gate 5C-2) and L40S
> Stage 3 (Gate 5C-3) runs are pending** server execution and depend on Phase 5B Gates 5B-1 / 5B-2
> ([`docs/PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md), also pending L40S execution). Local Windows
> validation uses the existing 300-replay / Phase 5B smoke fixtures only — never download the replay
> dataset locally. **No metrics are fabricated in this document**: every number in the storage/time
> section is explicitly an estimate/formula, and real measurements must be recorded in
> [`docs/BENCHMARKS.md`](BENCHMARKS.md#phase-5c--stage-23-in-progress).

> **Per-mode rule (D1 / ADR-011):** policies, checkpoints, configs and opponent pools are **per mode**
> (`1v1`, `2v2`, `3v3`). A pool manifest's `mode` must match the active `--mode`; never mix modes in
> one `pool.json` or run. A single padded multi-mode policy is **not** part of Phase 5C (W4 deferred
> to Phase 5D).

Related docs: [`PHASE5C_STAGE2_3.md`](PHASE5C_STAGE2_3.md) (reward/pool architecture & style profile),
[`PHASE5C_CONTRACTS.md`](PHASE5C_CONTRACTS.md) (frozen keys/flags/schemas),
[`CONFIG_SCHEMA.md`](CONFIG_SCHEMA.md), [`SUPERVISOR_PROMPT.md`](SUPERVISOR_PROMPT.md),
[`DECISIONS.md`](DECISIONS.md) (ADR-011), [`PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md),
[`BENCHMARKS.md`](BENCHMARKS.md).

---

## 0. Prerequisites & Preflight

### 0.1 Phase 5B dependency (Gates 5B-1 / 5B-2)

Stage 2 warm-starts from a Stage 1 Behavioral Cloning policy bundle (`policy.npz` exported by
`tools/imit/train_bc.py`). Gate 5B-1/5B-2 are still **pending L40S execution**:

- For **real Stage 2 runs (Gate 5C-2)**, complete Gate 5B-1/5B-2 first and use the resulting
  `bc_ckpt_full/policy.npz` (or `bc_ckpt/policy.npz` from the dry-run) as
  `--init-policy-weights <path>`. If the Phase 5B ID gate failed, the documented state-only
  fallback (`GLR1` + `ReplayStateSetter`, no BC warm-start) applies; in that case omit
  `--init-policy-weights` and keep the Stage 2 config/curriculum/guard/supervisor.
- For **local smoke (Gate 5C-1)**, reuse the existing tiny local BC bundle
  `build/phase5b_smoke/bc/policy.npz` (metadata topology `[64,64]`, `silu`, LayerNorm, residual,
  no shared head) or retrain a fixture. **The CLI topology flags must match the `.npz` metadata
  exactly** (`--hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual` for the
  default `stage1_bc_1v1.json` architecture; add `--shared-head` when `shared_head=true`).
- `--init-policy-weights` and `--resume` are **mutually exclusive** (passing both is rejected).
  After the first Stage 2 checkpoint is saved, continue/resume with `--resume <ckpt-dir>`.
- `--init-policy-weights` requires `normalize_obs=false` in the `.npz` metadata.

Inspect the BC bundle before launching (Phase 5B `.npz` bundles store the JSON metadata as a
1-D `uint8` `metadata.npy` array; a raw `metadata` entry is also accepted):

```powershell
python -c "import io,json,zipfile,numpy as np; z=zipfile.ZipFile(r'bc_ckpt\policy.npz'); b=z.read('metadata.npy') if 'metadata.npy' in z.namelist() else z.read('metadata'); print(json.loads((np.load(io.BytesIO(b)).tobytes() if b.startswith(b'\x93NUMPY') else b).decode('utf-8')))"
```

```bash
python - <<'PY'
import io, json, zipfile
import numpy as np
z = zipfile.ZipFile("bc_ckpt/policy.npz")
b = z.read("metadata.npy") if "metadata.npy" in z.namelist() else z.read("metadata")
if b.startswith(b"\x93NUMPY"):
    b = np.load(io.BytesIO(b)).tobytes()
print(json.loads(b.decode("utf-8")))
PY
```

### 0.2 Toolchain & build

Windows x64 workstation (PowerShell 5.1, RTX 5060, `sm_120`):

```powershell
Import-Module "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools" -SkipAutomaticLocation -DevCmdArguments "-arch=amd64 -host_arch=amd64"
Set-Location C:\Users\Choosen\Documents\Estudo-Executor\GigaLearn-CUDA

# Both presets must pass before long runs (exact counts are reported by CTest / CI; see README.md).
cmake --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "CMake configure (OFF) failed" }
cmake --build --preset win-x64-ninja-release
if ($LASTEXITCODE -ne 0) { throw "Build (OFF) failed" }
ctest --preset win-x64-ninja-release --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (OFF) failed" }
cmake --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "CMake configure (TORCH) failed" }
cmake --build --preset win-x64-ninja-release-torch
if ($LASTEXITCODE -ne 0) { throw "Build (TORCH) failed" }
ctest --preset win-x64-ninja-release-torch --output-on-failure
if ($LASTEXITCODE -ne 0) { throw "CTest (TORCH) failed" }
python -m pytest tests\python -q
```

Linux L40S server (Ubuntu 22.04/24.04, `sm_89`, CUDA 13.4, LibTorch `2.16.0+cu134`; never link the
Python venv's torch into the C++ build — see [`PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md) §0):

```bash
cd ~/work/GigaLearn-CUDA
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation   # or full setup per 5B runbook
source ~/.venvs/gigalearn/bin/activate
export LIBTORCH="$HOME/libtorch-cu134"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"
ctest --preset linux-x64-ninja-release --output-on-failure
ctest --preset linux-x64-ninja-release-torch --output-on-failure
python -m pytest tests/python -q
```

`tools/checkpoint_pool.py` needs only stdlib + optional NumPy (present in the imitation venv).

### 0.3 Frozen config templates

| File | Stage / role | Mode | Shipped profile (JSON files are authoritative — re-inspect before launch) |
| :--- | :--- | :--- | :--- |
| `configs/stage2_1v1_explore.json` | Stage 2 exploration | `1v1` | Setup-heavy ~75% setups (`aerial .15`, `air_dribble .12`, `double_tap .08`, `wall_play .05`, `wall_air_dribble .12`, `backboard_double_tap .13`, `hood_flick_musty .10`) / 25% normal; moderate mechanical rewards (`flip_reset .2`, `double_tap .2`, `double_tap_goal .5`, `musty_flick .2`, `mechanical_goal .5`, `air_time .02`; `spin_without_touch .02`); `pool_fraction 0.0` |
| `configs/stage2_2v2_explore.json` | Stage 2 exploration | `2v2` | Same exploration profile for 2v2 (`obs_dim=127`, `C=4`) |
| `configs/stage2_1v1.json` | Stage 2 balanced 60/40 | `1v1` | Setups sum 0.60 / normal 0.40; balanced mechanics (`flip_reset .5`, `double_tap .5`, `double_tap_goal 1.0`, `musty_flick .5`, `mechanical_goal 1.0`, `air_time .05`; `spin_without_touch .05`); `pool_fraction 0.0` |
| `configs/stage2_2v2.json` | Stage 2 balanced 60/40 | `2v2` | Same balanced 60/40 profile for 2v2 |
| `configs/stage3_1v1.json` | Stage 3 style residual | `1v1` | Residual style over competitive `goal 10`/`touch 1`: `air_touch .5`, `air_dribble .5`, `flip_reset 3.0`, `double_tap 2.0`, `double_tap_goal 5.0`, `musty_flick 3.0`, `mechanical_goal 4.0`, `air_time .2`, `spin_without_touch .1`; `self_play.pool_fraction 0.5`, `pool_sampling "elo"` |
| `configs/stage3_2v2.json` | Stage 3 style residual | `2v2` | Same style profile for 2v2 (`zero_sum`/`team_spirit` compatible); `pool_fraction 0.5`, `pool_sampling "elo"` |
| `configs/stage3_3v3.json` | Stage 3 style residual (optional) | `3v3` | Same style profile for 3v3; needs a 3v3 policy/BC bundle (`obs_dim=165`, `C=6`) and separate pool; `pool_fraction 0.5`, `pool_sampling "elo"` |

Always **copy** the template into the run directory (`configs/...` → `runs/<run>/config.json`) before
starting `tools/supervisor.py`, so hot-reload edits only touch the run copy. The shipped JSON files
are authoritative for exact weights; print one with:

```powershell
Get-Content configs\stage3_1v1.json
```

```bash
python -m json.tool configs/stage3_1v1.json
```

### 0.4 Frozen keys, flags and metrics — quick reference

New `reward_weights` keys (default `0.0`, clamped `[0, 100]`, hot-reloadable):

```text
flip_reset, double_tap, double_tap_goal, musty_flick, mechanical_goal, air_time
```

New penalty section (default `0.0`, clamped `[0, 100]`, **subtracted** from reward):

```json
"penalty_weights": { "spin_without_touch": 0.0 }
```

New `self_play` keys:

```json
"self_play": { "...": "...", "pool_fraction": 0.0, "pool_sampling": "uniform" }
```

`pool_sampling` ∈ `uniform|elo|latest|weighted` (invalid throws). `pool_fraction` ∈ `[0, 1]`.
All new fields round-trip through `PackedDynamicConfig` (NCCL-safe) and clamp/hot-reload without
recapturing CUDA Graphs.

New CLI flags (`gigalearn_cuda_train`):

| Flag | Meaning |
| :--- | :--- |
| `--opponent-pool <path>` | `pool.json` file **or** directory containing `pool.json` |
| `--pool-sampling uniform\|elo\|latest\|weighted` | Pool sampling mode (default `uniform`) |
| `--pool-skip-incompatible` | Warn on stderr and skip incompatible pool entries instead of failing |
| `--pool-max-entries <N>` | Maximum pool entries loaded (`0` = unlimited, default `0`) |

Reward/telemetry semantics (frozen, see `PHASE5C_CONTRACTS.md` §3–§4):

- `mechanic_detector` remains the **single source of truth**. It emits per-car, per-step
  `MechanicStepEvents`; `step_core()` runs the detector **before** the reward kernel, which applies
  the new terms through the same `accumulate_reward_term()` helper (supports `zero_sum`,
  `team_spirit`, `opponent_scale`; no duplicated detection logic).
- One-shot event terms (`flip_reset`, `double_tap`, `double_tap_goal`, `musty_flick`,
  `mechanical_goal`) contribute `weight × 1.0` on the step the event flag is set.
- `air_time` contributes per eligible agent-step (`airborne && ball z >= 250 && dist(car,ball) <= 450`;
  constants `kAirTimeMinBallHeight=250`, `kAirTimeMaxBallDist=450`).
- `penalty_weights.spin_without_touch` is **subtracted**: per step where the car is airborne,
  `|ang_vel| >= 2.5 rad/s`, and has no recent touch (same condition as `spin_without_touch_pct`).
- `metrics.jsonl` always emits the 7 new telemetry keys (finite, `0.0` when inactive):
  `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`, `reward_musty_flick`,
  `reward_mechanical_goal`, `reward_air_time`, `penalty_spin_without_touch`. Values are the mean
  **raw weighted term magnitude** per agent-step over the rollout before zero-sum redistribution
  (penalty reported as positive magnitude; accumulated device-side, CUDA-Graph safe).
- Pool metrics are emitted **only when pool entries > 0**:
  `pool_entries` (int), `pool_elo` (float, current `"pool"` rating), `pool_win_rate` (float, `-1`
  until measured / no goals), `pool_selected_id` (JSON string, `""` unless pool drove self-play this
  update).
- Existing freestyle keys (`air_dribble_events`, `flip_reset_events`, `double_tap_events`,
  `double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `mechanical_goal_pct`,
  `air_time_pct`, `spin_without_touch_pct`), `guard_*` keys (on guard-eval updates) and Supervisor
  keys remain unchanged.

Pool manifest (`pool.json`, version 1):

```json
{
  "version": 1,
  "mode": "1v1",
  "entries": [
    {
      "id": "bc_stage1_v1",
      "path": "bc/policy.npz",
      "weight": 1.0,
      "elo": 1000.0,
      "tag": "bc",
      "source": "stage1_bc"
    },
    {
      "id": "stage2_balanced_u50",
      "path": "runs/stage2_1v1_balanced/ckpt",
      "weight": 1.0,
      "elo": 1000.0,
      "tag": "ppo",
      "source": "stage2_1v1"
    }
  ]
}
```

Entry forms and validation (frozen):

- `id` non-empty and unique; `path` relative to the manifest directory (or absolute); `weight`
  default `1.0` (`>= 0`); `elo` default `1000.0` (finite); `tag`/`source` informational.
- **Checkpoint directory:** `POLICY.pt` required; `SHARED_HEAD.pt` optional (must exist iff the
  manifest/topology expects a shared head); `TRAIN_STATE.json` optional. If present, validated:
  `obs_dim`, `num_actions`, `mode` (when non-empty), `policy_layer_sizes`, `shared_head_layers` /
  `has_shared_head`, `activation`, `add_layer_norm`, `residual`. If absent, weights are validated
  strictly by loading into a cloned policy(+shared_head) template.
- **BC `.npz` bundle:** reuses `load_policy_weights_npz` validation/load into the cloned template;
  shared-head presence must match. Only policy (+ shared head) is loaded — never critic/optimizer.
- Manifest `version` must be `1`; manifest `mode` must equal the active `--mode`.
- Default behavior: incompatible entry throws a clear `std::runtime_error` naming id + reason.
  `--pool-skip-incompatible` logs a warning to stderr and skips it.
- Sampling (`self_play.pool_fraction` conditional probability when pool non-empty; if no snapshots
  exist, pool is chosen directly whenever `pool_fraction > 0`; `pool_fraction == 0` preserves legacy
  snapshot selection exactly):
  - `uniform`: equal probability per entry;
  - `weighted`: ∝ `entry.weight` (falls back to uniform if total ≤ 0);
  - `elo`: ∝ `10^(elo/400)` (stabilized);
  - `latest`: deterministic highest `global_steps` if present, else last manifest entry.
- Selected weights are copied in place into the pre-allocated `frozen_opponent_models_` slot
  (`copy_policy_weights`, CUDA-Graph safe).
- When `skill.enabled` (`--elo`) and pool non-empty, one extra ELO burst runs against a sampled pool
  entry (even with no run snapshots), updating the current `"pool"` rating and entry ELO
  (`K = skill.rating_inc`). Entry ELOs persist in `<ckpt>/POOL_STATE.json`
  (`{"version":1,"entries":{"<id>":{"elo":1000.0}}}`) and are restored on checkpoint load/rollback
  (unknown ids ignored). Pool models are re-loaded from the manifest.

---

## 1. Building, Validating & Promoting the Opponent Pool

Pools are **per mode**. Use separate manifests/directories, e.g. `runs/pools/1v1/pool.json`,
`runs/pools/2v2/pool.json`, `runs/pools/3v3/pool.json` (or `runs/stage3_1v1/pool/`).

### 1.1 `tools/checkpoint_pool.py` commands

Frozen subcommands (see `--help` for current optional arguments):

```text
validate --pool <pool.json> [--active-mode] [--json]
build    --pool <pool.json> --entries <...> | --from-runs <dir>
add      --pool <pool.json> --id <id> --path <path> [--weight W] [--elo E] [--tag T] [--source S]
list     --pool <pool.json>
promote  --pool <pool.json> --runs-dir <dir> [--top N] [--min-freestyle F] [--min-elo E] [--dry-run]
```

Exit code is non-zero on an invalid manifest/entry. To create a manifest explicitly, either write the frozen `pool.json` JSON above (then use `add`),
or create it with `build` (which can scan `--from-runs` and/or take explicit `--entry
ID=PATH[:WEIGHT[:ELO[:TAG]]]` / `--entries` specs). `add` validates the entry and atomically
updates an existing manifest; CLI `--path` values are resolved relative to the current directory
(or absolute), then stored portable relative to the manifest directory.

**Add entries** (path may be a checkpoint directory containing `POLICY.pt` or a BC `.npz`):

```powershell
$pool = "runs\stage3_1v1\pool\pool.json"
python tools\checkpoint_pool.py add --pool $pool --id bc_stage1_v1 --path bc_ckpt_full\policy.npz --tag bc --source stage1_bc
python tools\checkpoint_pool.py add --pool $pool --id stage2_balanced_u50 --path runs\stage2_1v1_balanced\ckpt --weight 1.0 --elo 1000.0 --tag ppo --source stage2_1v1
```

```bash
POOL=runs/stage3_1v1/pool/pool.json
python tools/checkpoint_pool.py add --pool "$POOL" --id bc_stage1_v1 \
  --path bc_ckpt_full/policy.npz --tag bc --source stage1_bc
python tools/checkpoint_pool.py add --pool "$POOL" --id stage2_balanced_u50 \
  --path runs/stage2_1v1_balanced/ckpt --weight 1.0 --elo 1000.0 --tag ppo --source stage2_1v1
```

*(Relative paths inside `pool.json` are resolved relative to the manifest directory; absolute paths
also work. Prefer relative paths inside a run/pool directory so it can be archived and moved.)*

**Build from runs/entries** (scan one or more runs directories; explicit entries via repeated
`--entry ID=PATH[:WEIGHT[:ELO[:TAG]]]` or `--entries ...` — see `build --help`; add `--force` to
overwrite an existing manifest, `--mode 1v1` when metadata cannot infer it):

```powershell
python tools\checkpoint_pool.py build --pool runs\stage3_1v1\pool\pool.json --mode 1v1 --from-runs runs\stage2_1v1_balanced
```

```bash
python tools/checkpoint_pool.py build --pool runs/stage3_1v1/pool/pool.json --mode 1v1 --from-runs runs/stage2_1v1_balanced
```

**Validate & list** (run before every Stage 3 launch and after any pool edit; `--active-mode`
checks the manifest/mode against the mode you will train):

```powershell
python tools\checkpoint_pool.py validate --pool runs\stage3_1v1\pool\pool.json --active-mode 1v1 --json
python tools\checkpoint_pool.py list --pool runs\stage3_1v1\pool\pool.json
```

```bash
python tools/checkpoint_pool.py validate --pool runs/stage3_1v1/pool/pool.json --active-mode 1v1 --json
python tools/checkpoint_pool.py list --pool runs/stage3_1v1/pool/pool.json
```

**Promote best checkpoints** (choose by `guard_freestyle_score` / ELO from the run metrics; dry-run
first, inspect, then apply):

```powershell
python tools\checkpoint_pool.py promote --pool runs\stage3_1v1\pool\pool.json --runs-dir runs\stage2_1v1_balanced --top 4 --min-freestyle 0.0 --min-elo 0.0 --dry-run
python tools\checkpoint_pool.py promote --pool runs\stage3_1v1\pool\pool.json --runs-dir runs\stage2_1v1_balanced --top 4 --min-freestyle 0.0 --min-elo 0.0
python tools\checkpoint_pool.py validate --pool runs\stage3_1v1\pool\pool.json --active-mode 1v1 --json
```

```bash
python tools/checkpoint_pool.py promote --pool runs/stage3_1v1/pool/pool.json --runs-dir runs/stage2_1v1_balanced --top 4 --min-freestyle 0.0 --min-elo 0.0 --dry-run
python tools/checkpoint_pool.py promote --pool runs/stage3_1v1/pool/pool.json --runs-dir runs/stage2_1v1_balanced --top 4 --min-freestyle 0.0 --min-elo 0.0
python tools/checkpoint_pool.py validate --pool runs/stage3_1v1/pool/pool.json --active-mode 1v1 --json
```

Suggested pool curation:

- Start with the BC `.npz` (`bc_stage1_v1`), the Stage 2 balanced checkpoints (GOOD ELO/freestyle),
  and 1–3 historical Stage 2/earlier PPO checkpoints (`POLICY.pt` + `TRAIN_STATE.json` dirs).
- Keep **8–16 entries** total (plan budget): each `[1024,1024,512,512]` fp32 policy is roughly
  10 MB, so 8–16 entries ≈ 80–160 MB VRAM (estimate; actual baseline from `vram_mb`). For smaller
  local smoke topologies (`[64,64]`) the footprint is far smaller.
- Prefer an ELO/freestyle spread (weak-to-strong) rather than 16 near-identical latest snapshots;
  use `weight`/`elo` metadata and `--pool-sampling` to shape the distribution.
- Remove bad/incompatible entries explicitly; `--pool-skip-incompatible` is for robustness, not a
  substitute for `validate`.

---

## 2. Local RTX 5060 Smoke & Benchmark Regression (Gate 5C-1)

All commands assume repo root and the `TORCH=ON` build directory
`build\win-x64-ninja-release-torch` (Windows) — on Linux use
`build/linux-x64-ninja-release-torch` with the environment exports from §0.2.

### 2.1 Prepare a local smoke directory & 2-entry fixture pool

```powershell
New-Item -ItemType Directory -Force build\phase5c_smoke\pool, build\phase5c_smoke\bc | Out-Null
Copy-Item build\phase5b_smoke\bc\policy.npz build\phase5c_smoke\bc\policy.npz -Force
Copy-Item configs\stage2_1v1.json build\phase5c_smoke\config.json -Force
# For the local smoke, force pool selection on every self-play update (pool_fraction=1.0) so the
# external pool is exercised; Stage 3 templates ship pool_fraction=0.5.
python -c "import json,pathlib; p=pathlib.Path(r'build\phase5c_smoke\config.json'); c=json.loads(p.read_text()); c.setdefault('self_play',{}); c['self_play']['pool_fraction']=1.0; c['self_play'].setdefault('pool_sampling','uniform'); p.write_text(json.dumps(c,indent=2))"
```

```bash
mkdir -p build/phase5c_smoke/pool build/phase5c_smoke/bc
cp build/phase5b_smoke/bc/policy.npz build/phase5c_smoke/bc/policy.npz
cp configs/stage2_1v1.json build/phase5c_smoke/config.json
python - <<'PY'
import json, pathlib
p = pathlib.Path("build/phase5c_smoke/config.json")
c = json.loads(p.read_text())
c.setdefault("self_play", {})
c["self_play"]["pool_fraction"] = 1.0   # smoke-only: exercise pool on every self-play update
c["self_play"].setdefault("pool_sampling", "uniform")
p.write_text(json.dumps(c, indent=2))
PY
```

Create a **smoke-only** two-entry manifest (two unique ids may point to the same local fixture
`.npz`; swap one entry to a `.pt` checkpoint directory after the first save to exercise both entry
formats):

```powershell
@'
{
  "version": 1,
  "mode": "1v1",
  "entries": [
    { "id": "bc_smoke_v1", "path": "..\\bc\\policy.npz", "weight": 1.0, "elo": 1000.0, "tag": "bc", "source": "phase5b_smoke" },
    { "id": "bc_smoke_v2", "path": "..\\bc\\policy.npz", "weight": 1.0, "elo": 1000.0, "tag": "bc", "source": "phase5b_smoke" }
  ]
}
'@ | Set-Content -Encoding ASCII build\phase5c_smoke\pool\pool.json
python tools\checkpoint_pool.py validate --pool build\phase5c_smoke\pool\pool.json --json
python tools\checkpoint_pool.py list --pool build\phase5c_smoke\pool\pool.json
```

```bash
cat > build/phase5c_smoke/pool/pool.json <<'JSON'
{
  "version": 1,
  "mode": "1v1",
  "entries": [
    { "id": "bc_smoke_v1", "path": "../bc/policy.npz", "weight": 1.0, "elo": 1000.0, "tag": "bc", "source": "phase5b_smoke" },
    { "id": "bc_smoke_v2", "path": "../bc/policy.npz", "weight": 1.0, "elo": 1000.0, "tag": "bc", "source": "phase5b_smoke" }
  ]
}
JSON
python tools/checkpoint_pool.py validate --pool build/phase5c_smoke/pool/pool.json --json
python tools/checkpoint_pool.py list --pool build/phase5c_smoke/pool/pool.json
```

*(Paths are relative to `build/phase5c_smoke/pool/`, hence `..\bc\policy.npz` / `../bc/policy.npz`.)*

### 2.2 BC warm-start + Stage 2 smoke command

The existing local `build\phase5b_smoke\bc\policy.npz` has topology `[64,64]`, `silu`, LayerNorm,
residual, no shared head — so the smoke passes `--hidden-dims 64,64` (matching flags, not the
`[1024,1024,512,512]` production topology). For a production-topology local run use the Phase 5B
`bc_ckpt/policy.npz` and `--hidden-dims 1024,1024,512,512`.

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

```bash
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train \
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 524288 --minibatch-size 4096 --epochs 1 \
  --hidden-dims 64,64 --activation silu --residual --layer-norm \
  --config build/phase5c_smoke/config.json \
  --init-policy-weights build/phase5c_smoke/bc/policy.npz \
  --freeze-policy-updates 2 --policy-lr 1e-5 --critic-lr 3e-4 \
  --lr-schedule cosine --lr-final 1e-5 \
  --state-setter weighted --replay-file build/phase5b_smoke/rld1/glr/1v1_curated.bin \
  --self-play --self-play-chance 0.25 \
  --opponent-pool build/phase5c_smoke/pool --pool-sampling uniform --pool-skip-incompatible --pool-max-entries 16 \
  --save-versions --versions-dir build/phase5c_smoke/versions --version-every-updates 4 \
  --elo --elo-interval 4 --elo-envs 64 --elo-steps 512 \
  --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 \
  --cuda-graph --amp bf16 \
  --save build/phase5c_smoke/ckpt --save-interval 2 \
  --metrics-file build/phase5c_smoke/metrics.jsonl --seed 42
```

Optional `--eval-only` check of the BC bundle before/after the smoke (no PPO updates; deterministic
guard evaluation):

```powershell
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 `
  --hidden-dims 64,64 --activation silu --residual --layer-norm `
  --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights build\phase5c_smoke\bc\policy.npz --eval-report build\phase5c_smoke\eval_bc.json
```

```bash
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train \
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 4096 \
  --hidden-dims 64,64 --activation silu --residual --layer-norm \
  --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights build/phase5c_smoke/bc/policy.npz --eval-report build/phase5c_smoke/eval_bc.json
```

### 2.3 Resume check

After the smoke saves a checkpoint (contains `POLICY.pt`, `CRITIC.pt`, `TRAIN_STATE.json`,
`guard_anchor/`, and `POOL_STATE.json` when pool entries > 0), resume **without**
`--init-policy-weights`. `--lr-schedule`/`--lr-final` are structural and must match the saved
checkpoint: the §2.2 command uses `cosine`/`1e-5`, while the CLI default is `constant`, so passing
them on resume is required (`checkpoint lr_schedule mismatch` otherwise). For a short Gate 5C-1
continuation, bump `--total-steps` by only two full batches (e.g. `532480` from `524288`, which
runs 4 updates) instead of `1048576`:

```powershell
.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 1v1 --num-envs 128 --rollout-steps 16 --total-steps 1048576 --minibatch-size 4096 --epochs 1 `
  --hidden-dims 64,64 --activation silu --residual --layer-norm `
  --config build\phase5c_smoke\config.json `
  --resume build\phase5c_smoke\ckpt `
  --lr-schedule cosine --lr-final 1e-5 `
  --self-play --self-play-chance 0.25 `
  --opponent-pool build\phase5c_smoke\pool --pool-sampling uniform --pool-skip-incompatible --pool-max-entries 16 `
  --elo --elo-interval 4 --elo-envs 64 --elo-steps 512 `
  --guard-eval --guard-interval 4 --guard-episodes 8 --guard-envs 16 `
  --cuda-graph --amp bf16 --save build\phase5c_smoke\ckpt --save-interval 2 `
  --metrics-file build\phase5c_smoke\metrics_resume.jsonl
```

Linux: same command with `./build/linux-x64-ninja-release-torch/gigalearn_cuda_train` and
`build/phase5c_smoke/...` paths.

For a **local Stage 3 smoke** (Ada/RTX 5060), reuse the same fixture pool but copy
`configs\stage3_1v1.json` to `build\phase5c_smoke\config.json` (shipped `pool_fraction 0.5`,
`pool_sampling "elo"`), warm-start with `--init-policy-weights` and matching topology flags (or
resume a saved smoke checkpoint), and keep `--self-play --opponent-pool ... --elo --guard-eval`
enabled. `pool_sampling "elo"` is equivalent to uniform until pool ELO updates occur (run with
`--elo` / `--elo-interval`).

### 2.4 Supervisor smoke (dry-run, rule, LLM, reward-hack guard)

```powershell
# Dry-run single pass: logs [DRY-RUN] decisions and never mutates config/state.
python tools\supervisor.py --mode dry-run --once `
  --metrics build\phase5c_smoke\metrics.jsonl --config build\phase5c_smoke\config.json `
  --log build\phase5c_smoke\decision_log.md --save-dir build\phase5c_smoke\ckpt

# Rule mode with anti-reward-hacking guard + existing guard rollback (>15% relative drop).
python tools\supervisor.py --mode rule --once `
  --metrics build\phase5c_smoke\metrics.jsonl --config build\phase5c_smoke\config.json `
  --log build\phase5c_smoke\decision_log.md --save-dir build\phase5c_smoke\ckpt `
  --rollback-guard-drop 0.15 --rollback-elo-drop 15.0 --cooldown-updates 2 --poll-seconds 5 `
  --reward-hack-guard --reward-hack-spin-pct 25.0 --reward-hack-spin-rise 5.0 `
  --reward-hack-airtime-dominance 0.8
```

```bash
python tools/supervisor.py --mode dry-run --once \
  --metrics build/phase5c_smoke/metrics.jsonl --config build/phase5c_smoke/config.json \
  --log build/phase5c_smoke/decision_log.md --save-dir build/phase5c_smoke/ckpt
python tools/supervisor.py --mode rule --once \
  --metrics build/phase5c_smoke/metrics.jsonl --config build/phase5c_smoke/config.json \
  --log build/phase5c_smoke/decision_log.md --save-dir build/phase5c_smoke/ckpt \
  --rollback-guard-drop 0.15 --rollback-elo-drop 15.0 --cooldown-updates 2 --poll-seconds 5 \
  --reward-hack-guard --reward-hack-spin-pct 25.0 --reward-hack-spin-rise 5.0 \
  --reward-hack-airtime-dominance 0.8
```

`--mode llm` (OpenAI-compatible endpoint or local command) uses the prompt/schema in
[`SUPERVISOR_PROMPT.md`](SUPERVISOR_PROMPT.md):

```powershell
python tools\supervisor.py --mode llm --once `
  --metrics build\phase5c_smoke\metrics.jsonl --config build\phase5c_smoke\config.json `
  --log build\phase5c_smoke\decision_log.md --save-dir build\phase5c_smoke\ckpt `
  --reward-hack-guard `
  --api-base http://127.0.0.1:8000/v1 --api-key local --model local-model
# or: --opencode-cmd "<command that prints the JSON response>"
```

```bash
python tools/supervisor.py --mode llm --once \
  --metrics build/phase5c_smoke/metrics.jsonl --config build/phase5c_smoke/config.json \
  --log build/phase5c_smoke/decision_log.md --save-dir build/phase5c_smoke/ckpt \
  --reward-hack-guard \
  --api-base http://127.0.0.1:8000/v1 --api-key local --model local-model
# or: --opencode-cmd "<command that prints the JSON response>"
```

### 2.5 Expected local smoke checks

Verify metrics (all finite, no `NaN`/`Inf`; `nan_count == 0` on every row):

```powershell
python -c "import json,math; rows=[json.loads(l) for l in open(r'build\phase5c_smoke\metrics.jsonl') if l.strip()]; print('rows',len(rows)); last=rows[-1]; req=['reward_flip_reset','reward_double_tap','reward_double_tap_goal','reward_musty_flick','reward_mechanical_goal','reward_air_time','penalty_spin_without_touch']; print({k:last.get(k) for k in req}); print('pool', {k:last.get(k) for k in ['pool_entries','pool_elo','pool_win_rate','pool_selected_id']}); print('nan_count', sum(r.get('nan_count',0) for r in rows)); assert all(math.isfinite(float(r[k])) for r in rows for k in req); assert all(r.get('nan_count',0)==0 for r in rows)"
```

```bash
python - <<'PY'
import json, math
rows = [json.loads(l) for l in open("build/phase5c_smoke/metrics.jsonl") if l.strip()]
last = rows[-1]
req = ["reward_flip_reset","reward_double_tap","reward_double_tap_goal","reward_musty_flick",
       "reward_mechanical_goal","reward_air_time","penalty_spin_without_touch"]
print("rows", len(rows), {k: last.get(k) for k in req})
print("pool", {k: last.get(k) for k in ["pool_entries","pool_elo","pool_win_rate","pool_selected_id"]})
print("nan_count", sum(r.get("nan_count", 0) for r in rows))
assert all(math.isfinite(float(r[k])) for r in rows for k in req)
assert all(r.get("nan_count", 0) == 0 for r in rows)
PY
```

Checklist for Gate 5C-1 (local RTX 5060):

- [ ] Both presets build; `ctest` passes; `pytest tests/python -q` passes (counts reported by
      CTest/CI, see README).
- [ ] `checkpoint_pool.py validate` accepts the 2-entry fixture manifest; `list` shows both entries.
- [ ] Stage 2 smoke warm-starts from BC `.npz`, applies new rewards/penalty, writes finite
      `metrics.jsonl` with all 7 `reward_*`/`penalty_*` keys on every row, `nan_count = 0`.
- [ ] Pool metrics (`pool_entries`, `pool_elo`, `pool_win_rate`, `pool_selected_id`) appear when
      pool entries > 0; `pool_selected_id` is a known entry id on pool-selected updates.
- [ ] Guard-eval updates add `guard_*` keys with `guard_episodes > 0`, finite values.
- [ ] `POOL_STATE.json` is present in the saved checkpoint dir; `--resume` succeeds without
      `--init-policy-weights`, retains pool ratings/metrics and continues from saved update.
- [ ] Hot-reload: editing the run copy `config.json` (new reward/penalty/pool keys) increments
      `active_config_version` without recapturing the graph or failing.
- [ ] Supervisor dry-run mutates nothing; rule pass logs decisions; `--reward-hack-guard` flags
      synthetic reward-hacking rows (tested in pytest).
- [ ] `gigalearn_cuda_bench` regression (below) stays within the ≤5% budget (or document/optimize).
- [ ] Checkpoints + `guard_anchor/` contain expected topology metadata; all 5 read-only sibling
      repositories show clean `git status --porcelain`.

### 2.6 Local benchmark regression (1v1 / 2v2, eager & CUDA Graph)

Run before and after any Phase 5C build on the same workstation; compare with the Phase 5A/5B
tables in [`BENCHMARKS.md`](BENCHMARKS.md). Record real numbers only (no fabricated values).

```powershell
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
.\build\win-x64-ninja-release\gigalearn_cuda_bench.exe --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

```bash
./build/linux-x64-ninja-release/gigalearn_cuda_bench --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
./build/linux-x64-ninja-release/gigalearn_cuda_bench --team-size 1 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
./build/linux-x64-ninja-release/gigalearn_cuda_bench --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500
./build/linux-x64-ninja-release/gigalearn_cuda_bench --team-size 2 --num-envs 4096 --tick-skip 8 --warmup-steps 50 --steps 500 --cuda-graph
```

Budget: detector/reward-event overhead within the Phase 5C acceptance target of ≤5% vs the Phase
5A/5B baseline (take medians of alternating runs on the same session; if exceeded, optimize or
document the measured delta). Fill the Phase 5C skeleton in
[`BENCHMARKS.md`](BENCHMARKS.md#phase-5c--stage-23-in-progress).

---

## 3. Stage 2 on Ada 4000 (Real BC) — Explore → Balanced

Target: Ada 4000 / RTX 5060-class GPU, real BC `.npz` from completed Gate 5B-1/5B-2. The same
commands run locally on the RTX 5060 (swap binary path and attachment/parallelism as needed).
All `runs/` directories should live on fast local disk (not a network mount).

### 3.1 Preflight (topology & config copy)

```powershell
$Run = "runs\stage2_1v1_explore"
New-Item -ItemType Directory -Force $Run | Out-Null
Copy-Item configs\stage2_1v1_explore.json "$Run\config.json" -Force
# Inspect BC metadata and confirm CLI topology flags match it before launching:
python -c "import io,json,zipfile,numpy as np; z=zipfile.ZipFile(r'bc_ckpt_full\policy.npz'); b=z.read('metadata.npy') if 'metadata.npy' in z.namelist() else z.read('metadata'); print(json.loads((np.load(io.BytesIO(b)).tobytes() if b.startswith(b'\x93NUMPY') else b).decode('utf-8')))"
```

```bash
RUN=runs/stage2_1v1_explore
mkdir -p "$RUN"
cp configs/stage2_1v1_explore.json "$RUN/config.json"
python - <<'PY'
import io, json, zipfile
import numpy as np
z = zipfile.ZipFile("bc_ckpt_full/policy.npz")
b = z.read("metadata.npy") if "metadata.npy" in z.namelist() else z.read("metadata")
if b.startswith(b"\x93NUMPY"):
    b = np.load(io.BytesIO(b)).tobytes()
print(json.loads(b.decode("utf-8")))
PY
```

Topology flags must match the `.npz` metadata (default recommendation:
`--hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual`, plus `--shared-head`
if metadata says `shared_head=true`). Config `structural` fields are informational only; if the
config template's `structural` block differs from the CLI topology, keep the CLI/topology aligned
with the BC bundle.

### 3.2 Stage 2A — Exploration (`stage2_1v1_explore.json`)

Validation run first (short, e.g. `--total-steps 2097152`), confirm finite metrics, guard rows,
checkpoint save, and resume; then launch the long run.

```powershell
# PowerShell 5.1 background launch (or run in a dedicated terminal/tmux)
$env:Run = "runs\stage2_1v1_explore"
Start-Process -NoNewWindow -FilePath ".\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe" `
  -RedirectStandardOutput "$env:Run\train.log" -RedirectStandardError "$env:Run\train.err.log" `
  -ArgumentList @(
    "--mode","1v1","--num-envs","1024","--rollout-steps","64","--total-steps","20971520",
    "--minibatch-size","16384","--epochs","3",
    "--hidden-dims","1024,1024,512,512","--activation","silu","--layer-norm","--residual",
    "--config","$env:Run\config.json",
    "--init-policy-weights","bc_ckpt_full\policy.npz",
    "--freeze-policy-updates","50","--policy-lr","1e-5","--critic-lr","3e-4",
    "--lr-schedule","cosine","--lr-final","1e-5",
    "--state-setter","weighted","--replay-file","data\rld1_1v1_full\glr\1v1_curated.bin",
    "--self-play","--self-play-chance","0.25",
    "--save-versions","--versions-dir","$env:Run\versions","--version-every-updates","25","--max-versions","16",
    "--elo","--elo-interval","25","--elo-envs","64","--elo-steps","512",
    "--guard-eval","--guard-interval","25","--guard-episodes","100","--guard-envs","64","--guard-anchor","best",
    "--cuda-graph","--amp","bf16",
    "--save","$env:Run\ckpt","--save-interval","25",
    "--metrics-file","$env:Run\metrics.jsonl","--seed","42"
  )
```

```bash
# Linux / L40S foreground command; wrap with nohup/tmux for long runs:
RUN=runs/stage2_1v1_explore
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train \
  --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 20971520 \
  --minibatch-size 16384 --epochs 3 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config "$RUN/config.json" \
  --init-policy-weights bc_ckpt_full/policy.npz \
  --freeze-policy-updates 50 --policy-lr 1e-5 --critic-lr 3e-4 \
  --lr-schedule cosine --lr-final 1e-5 \
  --state-setter weighted --replay-file data/rld1_1v1_full/glr/1v1_curated.bin \
  --self-play --self-play-chance 0.25 \
  --save-versions --versions-dir "$RUN/versions" --version-every-updates 25 --max-versions 16 \
  --elo --elo-interval 25 --elo-envs 64 --elo-steps 512 \
  --guard-eval --guard-interval 25 --guard-episodes 100 --guard-envs 64 --guard-anchor best \
  --cuda-graph --amp bf16 \
  --save "$RUN/ckpt" --save-interval 25 \
  --metrics-file "$RUN/metrics.jsonl" --seed 42 \
  > "$RUN/train.log" 2>&1 &
```

Notes:

- `--self-play-chance 0.25` is the existing snapshot self-play probability; the exploration template
  may keep `self_play.pool_fraction` at `0`/unset (no external pool yet). Pool is introduced in
  Stage 3; Stage 2's saved checkpoints/versions become pool candidates.
- `--replay-file` is optional if no curated `GLR1` is available, but the Stage 2 template sets a
  non-zero `mutator_weights.replay`, so keep the curated file from Phase 5B Gate 5B-1/5B-2 (or the
  local `build/phase5b_smoke/rld1/glr/1v1_curated.bin` for smoke).
- `--num-envs 1024`, `--rollout-steps 64`, `--minibatch-size 16384`, `--epochs 3`, `20,971,520`
  steps above are starting points modeled on Phase 5A/5B; scale to GPU/VRAM (Ada 4000 48 GB or
  16 GB-class RTX 5060: start with `--num-envs 256–512` if VRAM is tight and watch `vram_mb`).
  Keep throughput numbers measured, not assumed.
- `--guard-interval 25 --guard-episodes 100 --guard-envs 64` matches Phase 5B Stage 2 guidance;
  adjust interval to bound guard overhead on the target GPU. Effective guard envs =
  `min(guard_envs, guard_episodes)`.
- Freeze `--freeze-policy-updates 50` protects the BC policy while the critic warms up; policy
  unfreezes automatically after the window. `--lr-schedule cosine --lr-final 1e-5` matches the
  Stage 2 handoff guidance (constant LR is acceptable if preferred — it is structural, not
  hot-reloaded).
- Start the 24/7 supervisor (§4.4) or at minimum a dry-run/rule poll loop during the long run.

### 3.3 Stage 2B — Balanced 60/40 (`stage2_1v1.json`)

Transition into a fresh run directory that **resumes from the Stage 2A checkpoint** (no
`--init-policy-weights` with `--resume`), using the balanced template copy:

```powershell
$Next = "runs\stage2_1v1_balanced"
New-Item -ItemType Directory -Force $Next | Out-Null
Copy-Item configs\stage2_1v1.json "$Next\config.json" -Force

.\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe `
  --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 41943040 `
  --minibatch-size 16384 --epochs 3 `
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual `
  --config "$Next\config.json" `
  --resume runs\stage2_1v1_explore\ckpt `
  --policy-lr 1e-5 --critic-lr 3e-4 --lr-schedule cosine --lr-final 1e-5 `
  --state-setter weighted --replay-file data\rld1_1v1_full\glr\1v1_curated.bin `
  --self-play --self-play-chance 0.25 `
  --save-versions --versions-dir "$Next\versions" --version-every-updates 25 --max-versions 16 `
  --elo --elo-interval 25 --elo-envs 64 --elo-steps 512 `
  --guard-eval --guard-interval 25 --guard-episodes 100 --guard-envs 64 --guard-anchor best `
  --cuda-graph --amp bf16 `
  --save "$Next\ckpt" --save-interval 25 `
  --metrics-file "$Next\metrics.jsonl" --seed 43
```

Linux: same flags with `./build/linux-x64-ninja-release-torch/gigalearn_cuda_train`,
`$Next` → `$NEXT` style shell var, and `runs/...` paths. Notes:

- `--total-steps` is the fresh run's total progress basis for the LR schedule; if you want the
  balanced phase to inherit the explore run's schedule progress, keep the same phase-local step
  budget and a fresh cosine schedule (structural). `policy_frozen_remaining` persists from the
  prior checkpoint; if exploration completed its freeze window the policy is already unfrozen.
- Keep the same mode/topology/action space; `TRAIN_STATE.json` validation enforces activation,
  residual, dims, shared head, layer norm, and `lr_schedule`.
- Snapshot versions can be copied/kept under `runs/stage2_1v1_explore/versions` (they are ordinary
  checkpoint dirs usable by `checkpoint_pool.py` if they contain `POLICY.pt`); the new run's
  `--versions-dir` holds its own snapshots. Promote selected checkpoints into the Stage 3 pool via
  `checkpoint_pool.py` (§1).
- For **2v2**, repeat §3 with `--mode 2v2`, `configs/stage2_2v2_explore.json` /
  `configs/stage2_2v2.json`, a 2v2 BC `.npz` (`obs_dim=127`), e.g. `--num-envs 512` (2v2 has 4 cars
  per env; verify VRAM/throughput on target hardware). Keep a separate `runs/stage2_2v2_*` tree and
  later a separate 2v2 pool. For **3v3**, only `configs/stage3_3v3.json` exists in Phase 5C; run
  Stage 3 3v3 from scratch/BC if a 3v3 BC bundle is available, with its own pool.

---

## 4. Stage 3 on L40S — Style Self-Play + External Pool

### 4.1 Prepare the Stage 3 run + pool

```bash
cd ~/work/GigaLearn-CUDA
source ~/.venvs/gigalearn/bin/activate
export LIBTORCH="$HOME/libtorch-cu134"
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"

RUN=runs/stage3_1v1
mkdir -p "$RUN/pool"
cp configs/stage3_1v1.json "$RUN/config.json"

# 1) Create/curate the per-mode pool (bc .npz + promoted Stage 2 checkpoints + historical PPO dirs).
python tools/checkpoint_pool.py build --pool "$RUN/pool/pool.json" --from-runs runs/stage2_1v1_balanced
# (or add entries explicitly — see §1; absolute/relative paths resolved from pool.json dir)
python tools/checkpoint_pool.py validate --pool "$RUN/pool/pool.json" --json
python tools/checkpoint_pool.py list --pool "$RUN/pool/pool.json"
```

Inspect the run copy (the shipped `stage3_*.json` templates already set
`self_play.pool_fraction: 0.5` and `self_play.pool_sampling: "elo"`; tune within bounds via the
config copy or supervisor hot-reload):

```bash
python -m json.tool "$RUN/config.json" | sed -n '1,180p'
# Optional example for the run copy (uncomment to override the shipped pool defaults):
python - <<'PY'
import json, pathlib
p = pathlib.Path("runs/stage3_1v1/config.json")
c = json.loads(p.read_text())
sp = c.setdefault("self_play", {})
print("shipped pool settings:", sp.get("pool_fraction"), sp.get("pool_sampling"))
# sp["pool_sampling"] = "uniform"   # uniform|elo|latest|weighted
# sp["pool_fraction"] = 0.5         # [0, 1]
# p.write_text(json.dumps(c, indent=2))
PY
```

(Same on Windows PowerShell with `runs\stage3_1v1\config.json`; the shipped templates are
authoritative for style weights — keep `goal`/`touch` competitive terms non-zero so style is a
residual over competitive play, per D4/ADR-011.)

### 4.2 Launch Stage 3

Resume from the Stage 2 balanced checkpoint to preserve weights/topology/guard anchor
(preferred). If no Stage 2 checkpoint exists, `--init-policy-weights bc_ckpt_full/policy.npz` is
the fallback fresh start (never combine it with `--resume`).

```bash
RUN=runs/stage3_1v1
nohup ./build/linux-x64-ninja-release-torch/gigalearn_cuda_train \
  --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 41943040 \
  --minibatch-size 16384 --epochs 3 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config "$RUN/config.json" \
  --resume runs/stage2_1v1_balanced/ckpt \
  --policy-lr 1e-5 --critic-lr 3e-4 --lr-schedule cosine --lr-final 1e-5 \
  --state-setter weighted --replay-file data/rld1_1v1_full/glr/1v1_curated.bin \
  --self-play --self-play-chance 0.25 \
  --opponent-pool "$RUN/pool" --pool-sampling elo --pool-max-entries 16 --pool-skip-incompatible \
  --save-versions --versions-dir "$RUN/versions" --version-every-updates 25 --max-versions 16 \
  --elo --elo-interval 25 --elo-envs 64 --elo-steps 512 \
  --guard-eval --guard-interval 25 --guard-episodes 100 --guard-envs 64 --guard-anchor best \
  --cuda-graph --amp bf16 \
  --save "$RUN/ckpt" --save-interval 25 \
  --metrics-file "$RUN/metrics.jsonl" --seed 44 \
  > "$RUN/train.log" 2>&1 &
echo $! > "$RUN/train.pid"
```

Windows PowerShell equivalent (Ada/RTX 5060):

```powershell
$Run = "runs\stage3_1v1"
Start-Process -NoNewWindow -FilePath ".\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe" `
  -RedirectStandardOutput "$Run\train.log" -RedirectStandardError "$Run\train.err.log" `
  -ArgumentList @(
    "--mode","1v1","--num-envs","1024","--rollout-steps","64","--total-steps","41943040",
    "--minibatch-size","16384","--epochs","3",
    "--hidden-dims","1024,1024,512,512","--activation","silu","--layer-norm","--residual",
    "--config","$Run\config.json",
    "--resume","runs\stage2_1v1_balanced\ckpt",
    "--policy-lr","1e-5","--critic-lr","3e-4","--lr-schedule","cosine","--lr-final","1e-5",
    "--state-setter","weighted","--replay-file","data\rld1_1v1_full\glr\1v1_curated.bin",
    "--self-play","--self-play-chance","0.25",
    "--opponent-pool","$Run\pool","--pool-sampling","elo","--pool-max-entries","16","--pool-skip-incompatible",
    "--save-versions","--versions-dir","$Run\versions","--version-every-updates","25","--max-versions","16",
    "--elo","--elo-interval","25","--elo-envs","64","--elo-steps","512",
    "--guard-eval","--guard-interval","25","--guard-episodes","100","--guard-envs","64","--guard-anchor","best",
    "--cuda-graph","--amp","bf16",
    "--save","$Run\ckpt","--save-interval","25",
    "--metrics-file","$Run\metrics.jsonl","--seed","44"
  )
```

Notes:

- `--opponent-pool` accepts the directory (`$RUN/pool`) or the manifest file
  (`$RUN/pool/pool.json`).
- The LRs above match the shipped Stage 3 template (`policy_lr 1e-5`, `critic_lr 3e-4`); tune them
  in the run-copy `config.json` / via the supervisor within `PARAM_BOUNDS` (config hot-reload
  supersedes CLI LR values after startup).
- The `pool.json` manifest is loaded at startup/resume. **To pick up newly promoted pool entries,
  stop the trainer cleanly at a checkpoint boundary and relaunch with `--resume <ckpt>`**; do not
  hand-edit a manifest while running.
- `--pool-sampling` on the CLI sets the initial sampling mode and should match the run-copy
  `self_play.pool_sampling` (`stage3_*.json` ships `"elo"`; `uniform|elo|latest|weighted` are
  valid). `self_play.pool_sampling` and `self_play.pool_fraction` are hot-reloadable and the
  supervisor may tune `self_play.pool_fraction`. With `elo` sampling, run `--elo --elo-interval`
  so pool matches update entry ELO (identical initial ELOs make `elo` equivalent to `uniform`
  until matches are evaluated).
- Pool entries are frozen opponent policies only (no critic/optimizer). Selected entry weights are
  copied in-place to `frozen_opponent_models_`, so `--cuda-graph` remains valid; checkpoint folder
  gets `POOL_STATE.json` with entry ELOs.
- For **2v2** use `--mode 2v2`, `configs/stage3_2v2.json`, its own `runs/stage3_2v2/pool/`
  (built from 2v2 Stage 2 checkpoints + 2v2 BC `.npz`, `obs_dim=127`), and `--num-envs 512`
  (adjust for VRAM). For **3v3** use `--mode 3v3`, `configs/stage3_3v3.json`, its own pool
  (`obs_dim=165`), and a fresh `--save` run (or a 3v3 BC `.npz` if produced). Never reuse a 1v1/2v2
  manifest for another mode.

### 4.3 Supervisor 24/7 loop

Run the supervisor in a separate persistent session (`tmux`/`screen`/`nohup` on Linux, separate
PowerShell window or scheduled task on Windows). Start with dry-run/`--once` before enabling the
continuous loop.

```bash
# 1) Dry-run once and inspect the log (no files mutated):
python tools/supervisor.py --mode dry-run --once \
  --metrics runs/stage3_1v1/metrics.jsonl --config runs/stage3_1v1/config.json \
  --log runs/stage3_1v1/decision_log.md --save-dir runs/stage3_1v1/ckpt \
  --reward-hack-guard --reward-hack-spin-pct 25.0 --reward-hack-spin-rise 5.0 \
  --reward-hack-airtime-dominance 0.8

# 2) 24/7 rule-mode supervisor (JSON config edits within PARAM_BOUNDS, cooldown, guard/ELO/NaN
#    rollback, optional anti-reward-hacking rules):
nohup python tools/supervisor.py --mode rule \
  --metrics runs/stage3_1v1/metrics.jsonl --config runs/stage3_1v1/config.json \
  --log runs/stage3_1v1/decision_log.md --save-dir runs/stage3_1v1/ckpt \
  --rollback-guard-drop 0.15 --rollback-elo-drop 15.0 \
  --cooldown-updates 20 --poll-seconds 30 \
  --reward-hack-guard --reward-hack-spin-pct 25.0 --reward-hack-spin-rise 5.0 \
  --reward-hack-airtime-dominance 0.8 \
  >> runs/stage3_1v1/supervisor.log 2>&1 &
echo $! > runs/stage3_1v1/supervisor.pid

# 3) LLM-mode supervisor (OpenAI-compatible HTTP endpoint or local command via --opencode-cmd):
nohup python tools/supervisor.py --mode llm \
  --metrics runs/stage3_1v1/metrics.jsonl --config runs/stage3_1v1/config.json \
  --log runs/stage3_1v1/decision_log.md --save-dir runs/stage3_1v1/ckpt \
  --rollback-guard-drop 0.15 --rollback-elo-drop 15.0 \
  --cooldown-updates 20 --poll-seconds 30 \
  --reward-hack-guard \
  --api-base "$OPENAI_BASE_URL" --api-key "$OPENAI_API_KEY" --model "$OPENAI_MODEL" \
  >> runs/stage3_1v1/supervisor.log 2>&1 &
```

```powershell
# Windows: dry-run once, then rule loop in a dedicated terminal / Start-Process:
python tools\supervisor.py --mode dry-run --once `
  --metrics runs\stage3_1v1\metrics.jsonl --config runs\stage3_1v1\config.json `
  --log runs\stage3_1v1\decision_log.md --save-dir runs\stage3_1v1\ckpt `
  --reward-hack-guard --reward-hack-spin-pct 25.0 --reward-hack-spin-rise 5.0 `
  --reward-hack-airtime-dominance 0.8

Start-Process -NoNewWindow -FilePath "python" `
  -RedirectStandardOutput "runs\stage3_1v1\supervisor.log" -RedirectStandardError "runs\stage3_1v1\supervisor.err.log" `
  -ArgumentList @(
    "tools\supervisor.py","--mode","rule",
    "--metrics","runs\stage3_1v1\metrics.jsonl","--config","runs\stage3_1v1\config.json",
    "--log","runs\stage3_1v1\decision_log.md","--save-dir","runs\stage3_1v1\ckpt",
    "--rollback-guard-drop","0.15","--rollback-elo-drop","15.0",
    "--cooldown-updates","20","--poll-seconds","30",
    "--reward-hack-guard","--reward-hack-spin-pct","25.0","--reward-hack-spin-rise","5.0",
    "--reward-hack-airtime-dominance","0.8"
  )

# LLM mode: same flags with --mode llm --api-base ... --api-key ... --model ...
#           or --mode llm --opencode-cmd "<command>"
```

Supervisor rules recap (frozen in `tools/supervisor.py` + `SUPERVISOR_PROMPT.md`):

- `PARAM_BOUNDS` includes new keys: `reward_weights.flip_reset/double_tap/double_tap_goal/
  musty_flick/mechanical_goal/air_time` `[0, 100]`, `penalty_weights.spin_without_touch`
  `[0, 100]`, `self_play.pool_fraction` `[0, 1]`, plus legacy keys. Unknown/structural keys are
  rejected and never applied.
- At most 2 parameter deltas per window, each within ±25% relative change, subject to cooldown.
- Guard rollback: after an edit, a relative drop strictly greater than `--rollback-guard-drop`
  (default `0.15` = 15%) in `guard_winrate` or `guard_freestyle_score` restores the previous config,
  writes `rollback_request.json`, logs `decision_log.md`. Invalid rows (`guard_episodes <= 0`,
  non-finite, missing baselines) are ignored.
- `nan_count > 0` and ELO drop (`--rollback-elo-drop`, default `15.0`) triggers remain active in
  every mode. `--dry-run` never mutates config/state/rollback request files.
- `--reward-hack-guard` (default off) enables:
  - `reward_hacking_spin_without_touch`: latest `spin_without_touch_pct >= --reward-hack-spin-pct`
    (default `25.0`) **and** rose by `>= --reward-hack-spin-rise` (default `5.0` pp) vs the earliest
    finite baseline row while **neither** `air_dribble_events` **nor** `touches_per_min` increased.
    Reason string starts with `reward_hacking_spin_without_touch`.
  - `reward_hacking_air_time_dominance`: latest row's `reward_air_time` share of total `reward_*`
    term magnitudes `>= --reward-hack-airtime-dominance` (default `0.8`) while
    `flip_reset_events + double_tap_events + musty_flick_events + air_dribble_events == 0` (and
    total `reward_*` > 0). Reason string starts with `reward_hacking_air_time_dominance`.

### 4.4 Reward-hacking monitoring (daily check)

Watch these keys in `metrics.jsonl` (all finite; `nan_count=0`):

- **Process ratios:** `air_time_pct`, `spin_without_touch_pct` (anti-reward-hacking).
  Rising `spin_without_touch_pct` without rising `touches_per_min`/`air_dribble_events` signals
  spinning in the air without productive touches.
- **Event counts:** `air_dribble_events`, `flip_reset_events`, `double_tap_events`,
  `double_tap_goals`, `musty_flick_events`, `mechanical_goals`, `mechanical_goal_pct`.
- **Per-term reward telemetry:** `reward_flip_reset`, `reward_double_tap`, `reward_double_tap_goal`,
  `reward_musty_flick`, `reward_mechanical_goal`, `reward_air_time`,
  `penalty_spin_without_touch`. These are mean raw weighted term magnitudes per agent-step before
  zero-sum redistribution (penalty reported as positive magnitude). A dominant `reward_air_time`
  share with zero mechanical events indicates air-time farming ("floating").
- **Guard & pool:** `guard_winrate`, `guard_freestyle_score`, `guard_*_per_min`,
  `guard_mechanical_goal_pct`, `guard_episodes`; `pool_entries`, `pool_elo`, `pool_win_rate`,
  `pool_selected_id`; plus `elo`, `win_rate_vs_snapshots`, `goals_per_min`, `touches_per_min`,
  `aerial_touch_pct`, `approx_kl`, `entropy`, `explained_variance`, `vram_mb`, `nan_count`.

Quick inspection snippet (Windows PowerShell / Linux bash share the Python body):

```powershell
python -c "import json; rows=[json.loads(l) for l in open(r'runs\stage3_1v1\metrics.jsonl') if l.strip()]; keep=['update','total_steps','nan_count','guard_winrate','guard_freestyle_score','guard_episodes','air_time_pct','spin_without_touch_pct','reward_air_time','reward_flip_reset','reward_double_tap','reward_double_tap_goal','reward_musty_flick','reward_mechanical_goal','penalty_spin_without_touch','air_dribble_events','flip_reset_events','double_tap_events','musty_flick_events','pool_entries','pool_elo','pool_win_rate','pool_selected_id','elo','win_rate_vs_snapshots','vram_mb']; [print({k:r[k] for k in keep if k in r}) for r in rows[-20:]]"
```

```bash
python - <<'PY'
import json
rows = [json.loads(l) for l in open("runs/stage3_1v1/metrics.jsonl") if l.strip()]
keep = ["update","total_steps","nan_count","guard_winrate","guard_freestyle_score","guard_episodes",
        "air_time_pct","spin_without_touch_pct","reward_air_time","reward_flip_reset",
        "reward_double_tap","reward_double_tap_goal","reward_musty_flick","reward_mechanical_goal",
        "penalty_spin_without_touch","air_dribble_events","flip_reset_events","double_tap_events",
        "musty_flick_events","pool_entries","pool_elo","pool_win_rate","pool_selected_id","elo",
        "win_rate_vs_snapshots","vram_mb"]
for r in rows[-20:]:
    print({k: r[k] for k in keep if k in r})
PY
```

Response playbook:

- If `reward_hacking_spin_without_touch` fires: rollback auto-restores previous config; review
  `decision_log.md`, raise `penalty_weights.spin_without_touch` (subtracted from reward) and/or
  lower `reward_weights.air_time`/aerial setup weights; prefer reverting the risky edit rather
  than unrelated changes. Ensure `touches_per_min`/`air_dribble_events` rise before re-enabling
  aerial rewards.
- If `reward_hacking_air_time_dominance` fires: lower `reward_weights.air_time` (within bounds) or
  raise competitive/mechanical weights/curriculum setups, verify `flip_reset_events`/
  `double_tap_events`/`musty_flick_events`/`air_dribble_events` are non-zero.
- If `guard_winrate` or `guard_freestyle_score` drops >15% relative after an edit: supervisor
  auto-rolls back to `best`/previous checkpoint & config; if manual, restore the previous config
  and `--resume` the previous checkpoint. Never fix a guard drop by changing structural flags or
  observation/action code.
- If `nan_count > 0`: stop, roll back to the best checkpoint/config via supervisor rollback or
  manual restore; do not continue from a non-finite state.

---

## 5. Stage 2 → Stage 3 Transition & Per-Mode Rollout

Recommended transition gates (operational criteria — no throughput/goal magnitudes are claimed
here; record actual values from Ada/L40S runs):

| Transition | Criteria (recommended; verify with real run data) |
| :--- | :--- |
| **Preflight → Stage 2A Explore** | Gates 5B-1/5B-2 done (or documented state-only fallback); BC `.npz` metadata matches CLI topology; `checkpoint_pool`/`--config`/`--init-policy-weights` smoke passes `nan_count=0`; baseline `guard_*` report saved. |
| **Stage 2A Explore → Stage 2B Balanced** | ≥ a few dozen guard-evaluated updates with `nan_count=0`, finite metrics on every row; non-degenerate gameplay (`touches_per_min > 0`, goals/updates occurring, non-zero mechanical events); `guard_winrate` not below the BC baseline by more than the 15% guard threshold; `guard_freestyle_score` recorded and stable/improving; supervisor has not rolled back repeatedly; checkpoint/resume verified. |
| **Stage 2B Balanced → Stage 3** | ≥ 50 updates (or enough steps for stable curves) with `nan_count=0`; `guard_winrate` within 15% relative of the BC/anchor baseline (competitive floor preserved); `guard_freestyle_score` improved vs BC baseline or at least non-regressing; mechanical events (`flip_reset_events`, `double_tap_events`, `musty_flick_events`, `air_dribble_events`) non-zero and `spin_without_touch_pct` controlled; ELO/`win_rate_vs_snapshots` stable; saved checkpoints validated; `--eval-only --guard-eval` report archived. |
| **Stage 3 start** | Pool manifest validated (`mode` matches active mode; entries load; 8–16 entries recommended); started/resumed from Stage 2B checkpoint (or BC fallback); guard eval + supervisor 24/7 + reward-hack guard active; `POOL_STATE.json` persists across resume. |
| **Stage 3 ongoing** | Per-checkpoint checks: `nan_count=0`, VRAM flat, `guard_winrate`/`guard_freestyle_score` no >15% regression after edits, `pool_win_rate`/`pool_elo` tracked and not collapsing, `mechanical_goal_pct`/mechanics trending up, `spin_without_touch_pct` below guard thresholds; periodically promote strong checkpoints (with pool validation) and re-launch to pick up the updated manifest. |

Per-mode matrix (repeat end-to-end per mode; **never share pools/manifests across modes**):

| Mode | Stage 2 configs | Stage 3 config | `obs_dim` (cars) | Pool location (same run/pool dir only) |
| :--- | :--- | :--- | :---: | :--- |
| `1v1` | `stage2_1v1_explore.json` → `stage2_1v1.json` | `stage3_1v1.json` | `89` (`C=2`) | `runs/stage3_1v1/pool/pool.json` |
| `2v2` | `stage2_2v2_explore.json` → `stage2_2v2.json` | `stage3_2v2.json` | `127` (`C=4`) | `runs/stage3_2v2/pool/pool.json` |
| `3v3` (optional) | no dedicated 5C Stage 2 template; use `stage3_3v3.json` path or extend | `stage3_3v3.json` | `165` (`C=6`) | `runs/stage3_3v3/pool/pool.json` |

A future single multi-mode padded policy (W4) is deferred to Phase 5D/ADR-011; until then a bot
deployment must pick the policy/pool for its game mode.

---

## 6. Success Criteria & Gates

### Gate 5C-1 — Local RTX 5060 smoke/benchmarks (`code` gate)

- [ ] Both presets configure/build/test; `ctest` + `pytest tests/python -q` pass (report counts via
      CTest/CI; update README/benchmarks only from real output).
- [ ] `gigalearn_cuda_bench` 1v1 & 2v2, eager & `--cuda-graph`: overhead within ≤5% vs 5A/5B
      baseline (or measured and documented).
- [ ] Local Stage 2 smoke: BC `.npz` warm-start, new rewards/penalty active, 7 telemetry keys on
      every metrics row, `pool_*` keys when pool present, `guard_*` on guard updates,
      `nan_count=0`, finite values, `POOL_STATE.json` saved/restored, resume works, CUDA Graph
      eager-vs-graph parity tests pass, supervisor dry-run/rule/LLM/rollback/reward-hack tests pass.
- [ ] Real numbers recorded in `docs/BENCHMARKS.md` Phase 5C skeleton (no placeholders pretending to
      be measurements).

### Gate 5C-2 — Ada 4000 Stage 2 (real BC, after Gates 5B-1/5B-2)

- [ ] Real BC `.npz` (from completed Gate 5B) imports with topology match and produces a baseline
      `--eval-only` report (`guard_winrate`, `guard_freestyle_score`, `nan_count=0`).
- [ ] Stage 2 explore → balanced completes long runs with `nan_count=0` on all rows, finite VRAM
      (flat after initial growth), guard metrics present, supervisor decision log clean.
- [ ] `guard_winrate` / `guard_freestyle_score` show no regression >15% relative after edits;
      `guard_freestyle_score` increases vs BC baseline; mechanics/telemetry non-degenerate.
- [ ] Checkpoints + resume + rollback verified; real metrics + config snapshots archived and filled
      into `docs/BENCHMARKS.md` / `PHASE5C_STAGE2_3.md`.

### Gate 5C-3 — L40S Stage 3 (style self-play + external pool)

- [ ] Pool built from BC `.npz` + Stage 2 checkpoints (+ historical PPO dirs), validated, size
      8–16 entries; VRAM budget ~10 MB policy each / ~80–160 MB pool (estimate) confirmed by
      `vram_mb` (flat, no growth after load).
- [ ] Stage 3 runs with `--self-play`, `--opponent-pool`, `--pool-sampling`, pool metrics
      (`pool_entries`, `pool_elo`, `pool_win_rate`, `pool_selected_id`) present/finite; ELO/win-rate
      vs pool stable; `POOL_STATE.json` restored on resume; pool models reloaded from manifest.
- [ ] `guard_winrate`/`guard_freestyle_score` no >15% regression; `guard_freestyle_score`,
      mechanics/`mechanical_goal_pct` grow; `spin_without_touch_pct` controlled; reward-hack guard
      verified (no sustained false/true positives); `nan_count=0`; final checkpoint + report
      archived; real numbers in `BENCHMARKS.md`.

---

## 7. Storage & Time Estimates (ESTIMATES ONLY — not measurements)

All values here are **estimates/formulas**; replace with measured data from real runs. Keep `runs/`
on local fast storage; use `nohup`/`tmux`/`screen` and log redirection.

| Item | Estimate / formula | Notes |
| :--- | :--- | :--- |
| Policy weights fp32, `[1024,1024,512,512]` (1v1) | `~8 MB` computed (~1.98M params × 4 B); **~10 MB** plan budget per policy incl. LayerNorm/shared-head margin | `16` pool entries ≈ **80–160 MB** VRAM; measure actual via `vram_mb` |
| Critic weights fp32 (same dims) | `~8 MB` | Not loaded for pool entries (frozen policy only) |
| Checkpoint directory | `POLICY.pt` + `CRITIC.pt` + 2 optimizer states + `TRAIN_STATE.json` + `guard_anchor/` ≈ **50–70 MB**; plus `best/` copy ≈ **~100–140 MB** total | checkpoints/snapshots use standard `torch::save`; exact sizes depend on shared head/dims |
| Version snapshots (`--save-versions`) | policy-only ≈ **8–10 MB** each; `16` versions ≈ **~130–160 MB** | `--max-versions 16` bounds retention; old versions can seed the Stage 3 pool |
| `pool.json` + `POOL_STATE.json` | `< 10 KB` | tiny JSON manifests |
| `metrics.jsonl` | `~1–2 KB` per update (estimate; more with guard/pool keys) | e.g. `10,000` updates ≈ `~10–20 MB`; rotate per run/stage |
| `decision_log.md`, `supervisor.log`, `train.log` | grows with edits/polls; typically MBs over a long run | archive with checkpoints |
| Replay `GLR1`/`RLD1`/`PSL1` datasets | owned by Phase 5B (see `PHASE5B_RUNBOOK.md` §1); Stage 2/3 only reuse `GLR1` | Full 1v1 `RLD1` ≈ 34–49 GB, `PSL1` ≈ 83 GB, raw ≈ 37.5 GB (5B estimates) |
| Wall time (training) | `wall_seconds ≈ total_agent_steps / overall_agent_s`; `updates ≈ total_steps / (num_envs × cars_per_env × rollout_steps)` | `overall_agent_s` measured on the target GPU (local RTX 5060 Phase 5A/5B numbers in `BENCHMARKS.md`; Ada/L40S pending). Example formula: `20,971,520` steps at measured `500k agent/s` ≈ `42 s` compute plus guard/ELO/save/I/O overhead — **substitute real measured throughput**, not this example |
| Guard eval overhead | extra `guard_episodes` episodes on `min(guard_envs, guard_episodes)` envs every `guard_interval` updates (deterministic argmax) | keep `--guard-interval` large enough to bound overhead; measure wall delta on target |
| ELO/snapshot overhead | periodic GPU bursts (`elo_interval`, `elo_envs`, `elo_steps`) + version saving | measure on target; `--guard-anchor best` can refresh on best checkpoint |

To calibrate on a new GPU (Ada 4000 / L40S): run a short 1–2M-step smoke, read `sps_env`,
`sps_train`, `vram_mb`, then project linearly by `total_steps` and add measured guard/ELO/save
overhead. Record measured throughput/VRAM/times in `BENCHMARKS.md`; do not present projections as
measurements.

---

## 8. Rollback, Resume & Troubleshooting

### 8.1 Automatic & manual rollback

- Supervisor auto-rollback triggers (`decision_log.md`, `rollback_request.json`,
  `rollback_state.json` under `save-dir` or `--rollback-state`): >15% relative guard drop
  (`--rollback-guard-drop`), ELO drop (`--rollback-elo-drop`, default `15.0`), `nan_count > 0`, or
  (when `--reward-hack-guard`) the reward-hacking rules. It restores `prev_config` and writes
  `rollback_request.json` targeting `best`; restore the backed-up checkpoint directory as needed
  (or relaunch with `--resume <ckpt>/best` if present).
- Manual rollback: stop trainer, restore the previous `config.json` (hot-reload safe for all
  dynamic keys), then resume from the last known-good checkpoint directory:
  ```powershell
  .\build\win-x64-ninja-release-torch\gigalearn_cuda_train.exe --mode 1v1 ... --config runs\stage2_1v1_balanced\config.json --resume runs\stage2_1v1_balanced\ckpt ...
  ```
  ```bash
  ./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 ... --config runs/stage2_1v1_balanced/config.json --resume runs/stage2_1v1_balanced/ckpt ...
  ```
- Pool/ELO restore: `load_checkpoint`/`rollback_to_checkpoint` restore entry ELOs from
  `<ckpt>/POOL_STATE.json` (matching entry ids; unknown ids ignored); pool models themselves are
  re-loaded from `pool.json`.

### 8.2 Resume rules

- `--resume <ckpt-dir>` restores model/critic/optimizer state, topology, LR schedule/freeze
  remaining, guard anchor/counters, and `POOL_STATE.json`; **do not** pass `--init-policy-weights`
  with `--resume`.
- Structural fields (`mode`, `num_envs`, `rollout_steps`, topology flags, `lr_schedule`,
  `lr_final`, freeze policy) must remain consistent with the checkpoint for resume; dynamic
  `config.json` keys (new reward/penalty/pool weights, `self_play.pool_fraction`/`pool_sampling`,
  PPO LRs) hot-reload between updates.
- Pool manifest is loaded at process start/resume: after promoting/adding pool entries, relaunch
  with `--resume <ckpt>` to pick them up.

### 8.3 Troubleshooting

| Symptom | Likely cause / fix |
| :--- | :--- |
| `--init-policy-weights` fails validation | CLI topology flags don't match `.npz` metadata (dims/activation/layer_norm/residual/shared_head/mode); compare metadata printed above. `normalize_obs=true` is rejected — export BC with `normalize_obs=false`. |
| `--init-policy-weights` + `--resume` rejected | Mutually exclusive; use `--resume` alone for continuation. |
| Pool load fails with id + reason | Manifest `version != 1`, mode mismatch, duplicate/empty id, missing `POLICY.pt`, `SHARED_HEAD.pt` presence mismatch, `.npz` invalid, or topology mismatch. Run `checkpoint_pool.py validate`; fix entry or use `--pool-skip-incompatible` to warn/skip. |
| No `pool_*` keys in metrics | Pool empty (no entries loaded) — keys only emitted when pool entries > 0. Check `--opponent-pool` path and validation. |
| `pool_selected_id` always empty | `self_play.pool_fraction` is `0` (pool never sampled), self-play not occurring (`--self-play`/`self_play.chance`), or versions selection only. Set `self_play.pool_fraction > 0` (or `1` for pool-only). |
| Guard rollback not triggering on a dip | Only valid guard rows after an edit count; missing/non-finite/`guard_episodes <= 0` rows ignored; need `--guard-eval` enabled and enough update cadence (`guard_interval`). |
| Reward-hacking rollback unexpected | Check the rule's numeric conditions in §4.3 (requires both threshold/rise and no increase in `air_dribble_events`/`touches_per_min`, or `reward_air_time` share ≥ dominance with zero mechanics). Inspect `decision_log.md`; tune weights within `PARAM_BOUNDS` or disable `--reward-hack-guard` for diagnosis only. |
| OOM / VRAM growth | Reduce `--pool-max-entries` or pool size, lower `--num-envs`, or use smaller topology for smoke; freeze pools are loaded once — growth after load should be flat. |
| Config edit ignored | Malformed JSON/wrong types/non-finite rejects whole file (previous stays); structural keys are ignored/rejected; unknown keys ignored. Ensure `version` increment or file mtime change for reload. |
| Mode mismatch error | Pool `mode` or BC `.npz` `mode` differs from `--mode`; use the per-mode tree/config/pool. |

---

## 9. Checklists

### 9.1 Preflight (before any real run)

- [ ] `AGENTS.md` invariants respected: zero-copy hot path, caller-owned stream, read-only sibling
      oracle repos untouched, no dataset download on the local workstation.
- [ ] Phase 5B status known: Gates 5B-1/5B-2 completed (or documented fallback) and BC `.npz`
      location confirmed.
- [ ] Both build presets configure/build; `ctest` both presets and `pytest tests/python -q` pass
      (report actual counts from output/CI).
- [ ] BC metadata inspected; CLI topology flags recorded.
- [ ] Run directory created with copied config; `structural`/dynamic keys checked.

### 9.2 Stage 2 (Ada 4000 or local RTX 5060 smoke)

- [ ] Warm-start smoke `--init-policy-weights` succeeds; `--eval-only --guard-eval` baseline report
      archived (finite, `nan_count=0`).
- [ ] Exploration run (`stage2_1v1_explore.json` / `stage2_2v2_explore.json`) launched with
      `--state-setter weighted`, `--replay-file`, `--guard-eval`, `--cuda-graph`, `--amp bf16`,
      `--save`, `--metrics-file`, `--save-versions`.
- [ ] Short validation run passes then long run launched; supervisor (dry-run then rule) attached.
- [ ] Transition criteria for balanced Stage 2 met; balanced run resumed from explore checkpoint
      with copied `stage2_*.json`.
- [ ] Metrics reviewed: `nan_count=0`, new `reward_*`/`penalty_*` finite/non-zero where exercised,
      freestyle/guard keys present, no unresolved guard/ELO rollback loops.

### 9.3 Stage 3 (L40S, per mode)

- [ ] Per-mode pool directory created; `pool.json` built with BC `.npz` + Stage 2 checkpoints (+
      historical PPO dirs); `checkpoint_pool.py validate` passes; `list` shows expected entries
      (8–16 recommended).
- [ ] Stage 3 config copy (`stage3_*.json`) has residual style weights + non-zero competitive
      terms; `self_play.pool_fraction`/`pool_sampling` set; `--opponent-pool`, `--pool-sampling`,
      `--pool-max-entries`, `--pool-skip-incompatible` passed.
- [ ] Resumed from Stage 2 balanced checkpoint (or BC fallback), guard eval + ELO + supervisor
      24/7 (`--reward-hack-guard`) active.
- [ ] Daily checks: `nan_count=0`, VRAM flat (pool budget ~10 MB/policy, 8–16 entries ~80–160 MB),
      `guard_winrate`/`guard_freestyle_score` no >15% regression, mechanics/`mechanical_goal_pct`
      rising, `spin_without_touch_pct`/`reward_air_time` dominance controlled, `pool_win_rate`/
      `pool_elo` tracked.
- [ ] Promotion: `checkpoint_pool.py promote --dry-run` reviewed → promoted → `validate` → relaunch
      with `--resume` to load updated manifest.
- [ ] Final checkpoint + `POOL_STATE.json` + metrics/decision logs archived; real numbers filled
      into `docs/BENCHMARKS.md` (Phase 5C section) and `docs/PHASE5C_STAGE2_3.md`; 5 read-only
      sibling repos confirmed clean.

---

## 10. Recording Results

The Phase 5C skeleton in [`docs/BENCHMARKS.md`](BENCHMARKS.md#phase-5c--stage-23-in-progress)
contains explicit `PENDING` placeholders for:

1. **Local RTX 5060 benchmark regression** (1v1/2v2 eager & `--cuda-graph`, baseline vs Phase 5C).
2. **Local Stage 2 smoke** (BC `.npz` + new rewards/penalty + 2-entry pool + guard/supervisor):
   environment, command/config, steps/updates, wall time, agent/s, metrics keys, `nan_count`,
   reward/pool/guard values, VRAM, supervisor actions, resume result.

Record only parsed real outputs. Keep local RTX 5060, Ada 4000 (Gate 5C-2) and L40S (Gate 5C-3)
columns clearly separated; note the commit, GPU/driver/CUDA/LibTorch versions, config file copy,
BC `.npz` topology/path, and whether the state-only fallback was used. Real Ada/L40S numbers are
**pending** until those gates run.
