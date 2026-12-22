# Phase 5B — Replay Dataset, Inverse-Dynamics Pseudo-Labels & Behavioral Cloning (Stage 1)

Phase 5B builds **Stage 1 (Imitation Learning)** of the three-stage pipeline:

1. **Stage 1 (this phase, `GigaLearn-CUDA` offline tooling):** ingest GC+/SSL replays at 15 Hz, filter/oversample high-aerial/mechanical states, train an inverse-dynamics model on labeled simulator transitions, pseudo-label replay transitions, and train a Behavioral Cloning (BC) policy exported as a portable `.npz` policy bundle.
2. **Stage 2 (PPO fine-tuning, Ada/L40S):** warm-start the native C++/CUDA/LibTorch trainer from the BC policy bundle with `--init-policy-weights`, a 60% mechanic-setup / 40% normal curriculum mix, policy freeze + low policy LR, and guard evaluation.
3. **Stage 3 (later phase):** long RL, new reward terms, and multi-mode policies.

The offline dataset/BC pipeline runs on Linux/L40S where the replay corpus lives; the Windows
workstation only runs the 300-replay local sample/fixtures for smoke tests and never downloads the
full dataset. The frozen machine-readable contracts and container IO live in
[`tools/imit/contracts.py`](../tools/imit/contracts.py) — **that file is the single source of truth**
for magics, dtypes, action table, thresholds, categories, and oversampling defaults. This document
is the human-readable contract; if they ever disagree, `contracts.py` wins.

> **Dataset license note:** the public Kaggle Rocket League replay dataset used for Stage 1 declares
> its license as **"Unknown"**. Treat the replays and any derived `RLD1`/`IDG1`/`PSL1`/`GLR1` files
> as research/experimentation artifacts; confirm usage rights with the user before redistributing or
> publishing data or checkpoints derived from them (see risk R7 in the plan and the runbook).

---

## 1. Motivation & Premise

### 1.1 Replays have physics states but no player inputs

`rrrocket` decodes Rocket League `.replay` network frames into actor physics (`RigidBody`
location/rotation/linear_velocity/angular_velocity, boost bytes, car teams, ball state, etc.).
What it does **not** contain is the stream of player control inputs:

- `TAGame.Vehicle_TA:ReplicatedSteer` and `TAGame.Vehicle_TA:ReplicatedThrottle` appear only as
  **object/class property names** in the replay's net-cache/object table (and optional handbrake
  flags such as `TAGame.Vehicle_TA:bReplicatedHandbrake` are likewise sparse/unusable as a control
  stream). There is **no time series** of `throttle`, `steer`, `pitch`, `yaw`, `roll`, `jump`,
  `boost`, or `handbrake` values to read.
- Consequently there is **no direct supervised `(obs → action)` dataset** in raw replays. Treating
  an inferred action as ground truth would silently train on fabricated labels.

### 1.2 Solution: inverse dynamics pseudo-labeling + BC Stage 1

Decision **D0** (ADR-010) solves this with a two-step offline imitation pipeline:

1. **Inverse dynamics (ID) on simulator transitions:** generate labeled transitions
   `(s_t, s_{t+1}, a_t)` from `RocketSim-CUDA` via `GigaLearn-CUDA`'s 13 curriculum state setters
   and the canonical 90-action parser (`IDG1`), then train a classifier that predicts the action
   index from the state pair.
2. **Pseudo-label replays:** apply the trained ID model to consecutive 15 Hz replay state pairs
   (`RLD1`) to produce per-agent action distributions/confidence (`PSL1`), then train a BC policy
   with oversampling of high-aerial/mechanical windows.

A **viability gate** (calibrated in W0, defaults below) is checked before BC: if the inverse
dynamics model cannot predict held-out simulator actions reliably, Stage 1 falls back to the
documented **state-only replay pretraining path** (curated high-aerial `GLR1` + direct RL through
`ReplayStateSetter`) instead of training on noisy pseudo-labels.

### 1.3 Scope choices (D1, D2, D4)

- **1v1 first (D1):** smallest observation (`obs_dim = 89`), largest replay count, best for learning
  mechanics. `RLD1` supports `2v2` (`C=4`, `obs_dim=127`) and `3v3` (`C=6`, `obs_dim=165`), but each
  policy run has a fixed `obs_dim`; multi-mode padding/attention is out of scope for 5B.
- **Python/PyTorch offline stack (D2):** `tools/imit/` runs in an isolated Linux venv on the L40S;
  the trained policy is exported to an uncompressed `.npz` bundle and loaded by the C++/LibTorch
  trainer. The zero-copy/VRAM invariants apply to the native trainer hot path; offline data
  processing may use host I/O freely.
- **Phased data onboarding (D4):** dry-run with 2k–5k 1v1 replays first (Gate 5B-1), then scale to
  the full 1v1 subset (48.5k replays, ~37.5 GB) if gates pass (Gate 5B-2).
- **Frozen baseline verified locally:** 300 existing 1v1 replays in `build/data/replays_1v1/`
  (smoke only), `obs_dim = 89` in 1v1, 90 discrete actions, 13 curriculum mutators, tick rate
  120 Hz, `tick_skip = 8` → 15 Hz resample grid.

---

## 2. Architecture & Workstream Flow (W0 → W6)

```text
 W0  Contract freeze + viability spike (blocking)
     tools/imit/contracts.py ──► RLD1 / IDG1 / PSL1 / policy.npz layouts
     docs/PHASE5B_IMITATION.md, ADR-010, ID gate thresholds
        │
        ▼
 W1  Replay ingestion (Linux, offline, Python + rrrocket subprocesses)
     download_replays.py ──► data/raw/<mode>/*.replay
     replay_dataset.py
        ├─ time-aware extraction @ 15 Hz (tick_skip=8, dt=1/15 s)
        ├─ phases/kickoffs/goals, canonical blue→orange car order
        ├─ category masks + sample weights (oversampling 2x–2.5x)
        ├─ shards RLD1 + manifest.json (resume, hashes, provenance)
        └─ curated GLR1 export ──► data/glr1_<mode>_<tag>.bin (prepare_replays.py --inspect)
        │
        ▼
 W2  Inverse dynamics (C++/CUDA generator on L40S + Python/PyTorch trainer)
     gigalearn_cuda_id_data ──► data/idg1_<mode>/ (shards IDG1 + manifest)
             │  GpuEnvSet + 13 state setters + 90-action sampling, tick_skip=8
             ▼
     train_id.py ──► id_ckpt/ (model + metrics.json: global_top1/val.top1, aerial_top1,
                               global_top3/val.top3, gate_passed, gate_aerial_passed)
             │
             ├─ gate failed ──► FALLBACK: state-only replay pretraining via curated GLR1
             │                  (skip PSL1/BC; gigalearn_cuda_train + --replay-file)
             ▼
     label_replays.py (ID model × RLD1 transitions) ──► data/psl_<mode>/ (shards PSL1 + manifest)
        │
        ▼
 W3  Behavioral Cloning / Imitation
     obs_replay.py (Python DefaultObs port, obs_dim = 51 + 19*C)
     train_bc.py (RLD1 + PSL1 + manifest weights, AMP bf16, holdout by shard/replay)
        ├─► bc_ckpt/policy.npz + metadata (portable, uncompressed)
        └─► evaluate_bc.py ──► report.json (offline val acc/CE by category)
        │
        ▼
 W4  Native integration + handoff
     gigalearn_cuda_train --init-policy-weights bc_ckpt/policy.npz  (topology validated)
     gigalearn_cuda_train --eval-only --guard-eval --eval-report eval.json  (no PPO updates)
     configs/stage2_1v1.json, configs/stage2_2v2.json (60% setups / 40% normal)
     RLBot-CUDA bridge: SiLU/GELU, residual blocks, variable dims, portable .npz
        │
        ▼
 W5  Deploy/docs/CI: setup_linux_server.sh, runbook, ADR-010, CONFIG_SCHEMA, BENCHMARKS, CI
        │
        ▼
 W6  L40S phased execution
     Gate 5B-1 (dry-run 2k–5k 1v1) ──► Gate 5B-2 (scale to 48.5k 1v1, optional 2v2)
```

| Workstream | Primary files | Outputs |
| :--- | :--- | :--- |
| **W0** | `tools/imit/contracts.py`, `docs/PHASE5B_IMITATION.md`, `docs/DECISIONS.md` | Frozen formats, thresholds, ID gate, ADR-010 |
| **W1** | `tools/download_replays.py`, `tools/replay_dataset.py`, `tools/prepare_replays.py` | Raw replays, `RLD1` shards + manifest, curated `GLR1` |
| **W2** | `src/id_data_main.cu` (`gigalearn_cuda_id_data`), `tools/imit/{id_model,train_id,label_replays}.py` | `IDG1`, `id_ckpt/`, `PSL1` shards + manifest |
| **W3** | `tools/imit/{obs_replay,bc_model,train_bc,evaluate_bc}.py`, `configs/stage1_bc_1v1.json` | BC checkpoint, `policy.npz`, offline report |
| **W4** | `src/{models,train_main,learner}.cpp`, `include/gigalearn_cuda/*`, `configs/stage2_{1v1,2v2}.json`, `RLBot-CUDA/src/rlbot_cuda_bridge/*` | `--init-policy-weights`, `--eval-only`, `--eval-report`, Stage 2 templates, bot bridge |
| **W5** | `tools/setup_linux_server.sh`, `docs/*`, `README.md`, `.github/workflows/ci.yml` | Runbook, toolchain docs, CI `python-tests` job |
| **W6** | L40S execution | Gate 5B-1 dry-run report, Gate 5B-2 final checkpoint/report |

---

## 3. Frozen Binary Formats

All three Phase 5B container formats (`RLD1`, `IDG1`, `PSL1`) share one container envelope written
and validated by [`tools/imit/contracts.py`](../tools/imit/contracts.py) (`write_container`,
`read_container`, `peek_container_meta`). Version constant: `PHASE5B_FORMAT_VERSION = 1`.

### 3.1 Common container layout

```text
offset 0    ┌──────────────────────────────────────────────────────────────┐
            │ prefix: <4sII little-endian                                  │
            │   magic      : 4 ASCII bytes ("RLD1" / "IDG1" / "PSL1")      │
            │   version    : uint32 (currently 1)                          │
            │   header_len : uint32 byte length of UTF-8 JSON header       │
            ├──────────────────────────────────────────────────────────────┤
offset 12   │ JSON header (UTF-8, header_len bytes)                        │
            │ { "format": "RLD1", "version": 1, "meta": {...},             │
            │   "fields": [ {"name","dtype","shape","offset","nbytes"},    │
            │               ... ], "payload_bytes": N }                    │
            ├──────────────────────────────────────────────────────────────┤
            │ zero padding (0..15 bytes) so payload starts on a 16-byte    │
            │ boundary: pad = (-(12 + header_len)) % 16                    │
            ├──────────────────────────────────────────────────────────────┤
            │ payload: contiguous C-order little-endian field buffers      │
            │ (field.offset is relative to payload start)                  │
            └──────────────────────────────────────────────────────────────┘
```

- **Dtype tags** in `fields[].dtype` (little-endian only): `<f4` (`float32`), `<f2` (`float16`),
  `<u1` (`uint8`; NumPy `bool` is serialized as `uint8`), `<u2` (`uint16`), `<u4` (`uint32`),
  `<u8` (`uint64`), `<i8` (`int64`). Big-endian or unsupported dtypes are rejected on write.
- **Header metadata (`meta`)** is a free-form JSON object; every format defines required keys below.
  Container readers validate magic, version equality, `payload_bytes == file_size - payload_start`,
  and each field descriptor (`offset + nbytes <= payload_bytes`, `nbytes == prod(shape) * itemsize`).
- **Atomicity:** writes go to a temporary file in the destination directory, `fsync`, then
  `os.replace`; JSON manifests use the same atomic pattern (`write_json_atomic`). A crashed writer
  never leaves a half-written shard under its final name.
- **Shard naming (current tools):** `replay_dataset.py` writes `shards/shard_00000.rld1`; `gigalearn_cuda_id_data` writes `shards/idg1_00000.bin`; `label_replays.py` writes `shards/psl_00000.psl1` aligned 1:1 with the RLD1 shard order. Consumers must still resolve shards via `manifest["shards"]` (`contracts.iter_shard_paths`), never hard-code filenames. Every manifest records format/version, mode, `cars_per_env`,
  `tick_skip`, `dt`, shard list with counts/`sha256`, category/phase counts, rejected replay
  statistics/reasons, oversampling weights, and provenance (tool version, `rrrocket` version, seed).

### 3.2 `RLD1` — Replay Learning Dataset

Magic `b"RLD1"`, version `1`. Written by `contracts.write_rld1()` / read by `contracts.load_rld1()`.
Shards contain active and inactive state rows; **sampling/BC consumes only rows with
`phase == PHASE_ACTIVE` and `sample_weight_base > 0`**.

| Field | Dtype | Shape | Semantics |
| :--- | :--- | :--- | :--- |
| `states` | `float32` (`<f4`) | `[M, F]` | Physical state per 15 Hz sample; `F = 9 + 14 * C` (see layout below) |
| `time_s` | `float32` | `[M]` | Replay-relative timestamp in seconds on the 15 Hz grid (`dt = 8/120 = 1/15 s`) |
| `phase` | `uint8` | `[M]` | `0=active`, `1=kickoff`, `2=goal`, `3=paused` (`contracts.PHASE_NAMES`) |
| `category_mask` | `uint16` | `[M]` | Bitmask of offline high-aerial/mechanical categories (bits 0..7, see §5) |
| `sample_weight_base` | `float32` | `[M]` | Deterministic per-state weight from category oversampling; `0.0` for non-active phases |
| `episode_offsets` | `int64` (`<i8`) | `[E+1]` | Episode boundaries into rows; `episode_offsets[0] == 0`, `episode_offsets[E] == M` |
| `replay_hash` | `uint64` (`<u8`) | `[E]` | 64-bit replay hash (dedupe/provenance), one per episode |

Required `meta` keys: `cars_per_env` (`C`), `num_episodes` (`E`, defaults to `len(replay_hash)`),
plus recommended `mode`, `tick_skip` (`8`), `dt` (`1/15`), and provenance overrides. `load_rld1()`
validates `F == 9 + 14*C`, 1-D shapes of all per-row arrays, `E + 1` offsets, `episode_offsets[-1] == M`.

**State vector layout (`F = 9 + 14*C`)** — identical to `GLR1`:

| Columns | Contents |
| :--- | :--- |
| `0..2` | Ball position `(x, y, z)` in Unreal units (UU) |
| `3..5` | Ball linear velocity `(vx, vy, vz)` UU/s |
| `6..8` | Ball angular velocity `(wx, wy, wz)` rad/s |
| `9 + 14*c + 0..2` | Car `c` position `(x, y, z)` UU |
| `9 + 14*c + 3..5` | Car `c` linear velocity `(vx, vy, vz)` UU/s |
| `9 + 14*c + 6..9` | Car `c` orientation quaternion `(w, x, y, z)` (unit, RocketSim convention) |
| `9 + 14*c + 10..12` | Car `c` angular velocity `(wx, wy, wz)` rad/s |
| `9 + 14*c + 13` | Car `c` boost amount in `[0, 100]` |

- **Car ordering:** canonical blue/team 0 first, then orange/team 1, stable for the whole episode
  and consistent with `GLR1` and `DefaultObs`. For 1v1: car 0 = blue, car 1 = orange.
- **15 Hz resampling:** sample a uniform grid `dt = 8/120 s` across active replay time using
  `frame["time"]` from the `rrrocket -n` JSON; interpolate positions/velocities/angular velocities
  linearly, quaternions with shortest-path normalized interpolation, boost linearly (clamped
  `[0, 100]`). Inactive game phases are marked and excluded from BC/sampling (`sample_weight_base=0`).
- **Episodes:** segments separated by kickoff/goal-replay/pause boundaries (derived from replay
  events/score transitions/reset heuristics); each episode corresponds to one `replay_hash` entry and
  its `episode_offsets` span. The full replay hash dedupes duplicate uploads across the corpus.
- **Glyph-level filter approximations (R8):** replay states have no `delta_touches` events,
  `is_on_ground`, `has_flipped`, `has_double_jumped`, or `is_demoed` flags, so category masks are
  geometric/time-window proxies documented in §5; they never claim detector-exact event counts.

### 3.3 `IDG1` — Inverse-Dynamics Generator transitions

Magic `b"IDG1"`, version `1`. Written by `contracts.write_idg1()` / read by `contracts.load_idg1()`.
Produced by `gigalearn_cuda_id_data` (C++/CUDA, `GIGALEARN_ENABLE_TORCH=OFF`) from `GpuEnvSet` with
the 13 curriculum state setters and the canonical 90-action parser, stepping `tick_skip = 8` per
recorded transition, with reproducible seeds.

| Field | Dtype | Shape | Semantics |
| :--- | :--- | :--- | :--- |
| `states` | `float32` | `[M, F]` | State `s_t` (`F = 9 + 14*C`) |
| `next_states` | `float32` | `[M, F]` | State `s_{t+1}` after applying the action for `tick_skip` physics ticks |
| `actions` | `uint8` | `[M]` | Action index `0..89` in the canonical action table (`contracts.ACTION_TABLE`) |
| `mutator_id` | `uint8` | `[M]` | Index of the curriculum state setter that produced the transition (0..12) |
| `agent_idx` | `uint8` | `[M]` | Car slot `0..C-1` whose action this row labels (blue cars even, orange cars odd) |

- **Row semantics (per env-step, per agent):** each simulator env step emits `C` rows, one per car.
  All `C` rows of one step repeat the same `states`/`next_states` pair, while `actions[r]` is the
  action chosen for car `agent_idx[r]`. `M` is therefore a multiple of `cars_per_env` (per shard,
  unless a shard boundary splits a step; consumers should not assume cross-shard pairing and can
  validate `agent_idx < C`). `meta` records `cars_per_env`, `mode`, `tick_skip`, `seed`, setter
  distribution, and action-histogram statistics; the dataset manifest records `steps`,
  `total_transitions`, `steps_is_total_transitions`, shards, and mutator/action counts.
- **Action table (frozen, mirrors `src/action_parser.cu`):** 90 rows × 8 columns in flat
  `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]` order.
  - Indices `0..23`: ground actions over `throttle/steer ∈ {-1,0,1}`, `boost/handbrake ∈ {0,1}`
    with the constraint `boost == 1 → throttle == 1` (`pitch = 0`, `roll = 0`, `yaw = steer`,
    `jump = 0`).
  - Indices `24..89`: aerial actions over `pitch/yaw/roll ∈ {-1,0,1}`, `jump/boost ∈ {0,1}` with
    `jump == 1 → yaw == 0` and `(pitch, roll, jump) != (0,0,0)`; `throttle = boost`, `steer = yaw`,
    `handbrake = 1` when `jump == 1` and any rotation input is non-zero.
  - `contracts.action_table_flags()` exposes derived `ground`/`air`/`jump`/`boost` boolean masks
    for feature engineering and stratified metrics.
- **CLI note:** `gigalearn_cuda_id_data --steps S` is the **total number of recorded per-agent
  rows** to emit (one row per env/car transition, not environment steps; the plan's `--steps 20000`
  emits 20,000 rows ≈ 6 MB for 1v1, with `num_envs` controlling parallelism). Its manifest records
  `steps`, `total_transitions`, mutator/action distributions, and `steps_is_total_transitions=true`.
  The plan's optional `action_masks[M, 90]` field is **not** materialized by the frozen
  `contracts.write_idg1()` schema (only the five fields above are written); a reader must tolerate
  only the documented fields.
- **Meta:** `cars_per_env` is required for interpreting `F`; `id_model`/feature builders in
  `tools/imit/` read it via `meta`. For `states`/`next_states` validation, `load_idg1()` checks
  equal shapes, 1-D `actions`/`mutator_id`/`agent_idx`, and `actions < 90`.

### 3.4 `PSL1` — Pseudo-Labels for replay transitions

Magic `b"PSL1"`, version `1`. Written by `contracts.write_psl1()` / read by `contracts.load_psl1()`.
One PSL1 shard directory is parallel to one `RLD1` dataset directory (same shard ordering/hashes
recorded in its manifest), and can be recomputed/versioned without touching `RLD1` bytes.

| Field | Dtype | Shape | Semantics |
| :--- | :--- | :--- | :--- |
| `probs` | `float16` (`<f2`) | `[M_psl, 90]` | Softmax action distribution from the ID model for transition `(s_t → s_{t+1})` |
| `top1` | `uint8` | `[M_psl]` | `argmax(probs)` action index `0..89` |
| `confidence` | `float32` | `[M_psl]` | `max(probs[top1])` (or the model's reported top-1 probability) |
| `entropy` | `float32` | `[M_psl]` | Distribution entropy in nats (fixed by `label_replays.py` and recorded in meta) |
| `valid` | `uint8` | `[M_psl]` | `1` if the row is usable for BC (`phase == active`, consecutive in-episode transition, finite, not a discontinuity, threshold-qualified), else `0` |

- **Row semantics:** one row per `(RLD1 state, car agent)`:
  `row = state_index * cars_per_env + agent_idx`, so `M_psl = M_rld1 * cars_per_env`. The transition
  pair is `(states[state_index], states[state_index + 1])` within the same episode; the last state of
  an episode and any transition crossing inactive/goal/kickoff/paused phases get `valid = 0`. The
  column ordering matches `IDG1` rows (`agent_idx` implied by `row % cars_per_env`).
- **Filtering:** low-confidence rows, goal/kickoff/pause discontinuities, resets/teleports, and
  optional forward-consistency check failures are marked `valid = 0` rather than dropped, preserving
  indexing parity with `RLD1`. `meta` records thresholds (`min_confidence`, entropy limit),
  `id_checkpoint` hash/version, feature normalization, and source RLD1 shard hashes
  (`rld1_shards` / `sha256`).

### 3.5 Policy `.npz` bundle (BC export ↔ C++ `--init-policy-weights` ↔ RLBot bridge)

Written by `contracts.write_policy_npz()` / read by `contracts.read_policy_npz()`. It is an
**uncompressed** NumPy `.npz` (ZIP stored, no compression) for fast C++/NumPy reading.

| Entry | Type | Semantics |
| :--- | :--- | :--- |
| `policy.<key>` | `float32` little-endian arrays | Policy network weights keyed exactly like the C++ `torch::nn::Sequential` state dict (e.g. `policy.0.weight`, `policy.0.bias`, `policy.2.weight`, ...; residual blocks contribute `policy.<idx>.linear.weight`, `policy.<idx>.linear.bias`, `policy.<idx>.layer_norm.weight`, `policy.<idx>.layer_norm.bias`; output layer keys continue the sequential indices) |
| `shared_head.<key>` *(optional)* | `float32` | Shared MLP backbone weights (only when the BC model was trained with a shared head) |
| `metadata` | `uint8` 1-D array | UTF-8 JSON metadata; required keys below |

`write_policy_npz` rejects non-finite weights, enforces contiguous little-endian `float32`, and
defaults `format`/`version`. `read_policy_npz` checks `format`. Metadata JSON:

| Key | Required | Meaning |
| :--- | :---: | :--- |
| `format` | yes | `"gigalearn-cuda-policy-npz"` (`POLICY_NPZ_FORMAT`) |
| `version` | yes | `1` (`POLICY_NPZ_VERSION`) |
| `obs_dim` | yes | `51 + 19*C` (`89` for 1v1, `127` 2v2, `165` 3v3) |
| `num_actions` | yes | `90` |
| `policy_layer_sizes` | yes | Hidden layer widths only (matching `--hidden-dims` / C++ `ModelConfig::layer_sizes`), e.g. `[1024, 1024, 512, 512]`; not including input (`obs_dim`) or output (`num_actions`) widths |
| `activation` | yes | One of `relu`, `leaky_relu`, `tanh`, `sigmoid`, `silu`, `gelu` |
| `layer_norm` | yes | Bool: LayerNorm enabled in hidden layers (C++ also accepts the alias `add_layer_norm`) |
| `residual` | yes | Bool: width-preserving residual blocks enabled |
| `shared_head` | yes | Bool: whether `shared_head.*` weights are present |
| `shared_head_layers` | optional | Hidden layer widths when `shared_head=true`; `critic_layer_sizes` is optional/ignored for policy loading |
| `add_output_layer` | optional (default `true`) | Must be `true`: the policy requires an output layer producing action logits |
| `normalize_obs` | optional (default `false`) | Must be `false`/absent for `--init-policy-weights`: observation normalization statistics are not injected; export BC policies with `normalize_obs=false` |
| `mode` | recommended | `1v0` / `1v1` / `2v2` / `3v3` (validated against the active trainer `--mode` when present) |
| `dataset_hash` / `pseudo_hash` / `train_config` | optional | Provenance of the RLD1/PSL1 datasets and BC training hyperparameters |

The C++ reader (`--init-policy-weights`, W4.1) validates `obs_dim`, `num_actions`,
`policy_layer_sizes`, `activation`, `layer_norm`, `residual`, `shared_head` (and shape/key names)
against the active model topology **before** loading any tensor, and fails with a clear message on
mismatch. The RLBot-CUDA bridge (W4.4) reads the same portable `.npz` (as well as raw checkpoints)
and supports SiLU/GELU, residual blocks, and variable widths.

### 3.6 Curated `GLR1` export

`RLD1` states filtered by category/phase can be exported as `GLR1` v1 files (format unchanged from
Phase 4/5A: 64-byte header + `float32` rows `9 + 14*C`) for `ReplayStateSetter` in Stage 2/3 and for
the state-only fallback. `tools/replay_dataset.py` writes a curated file to
`<rld1-dir>/glr/<mode>_curated.bin` (e.g. `data/rld1_1v1_2k/glr/1v1_curated.bin`; disable with
`--no-glr`) and records it in `manifest["glr_exports"]` (file, states, bucket counts, sha256). It
exports active-phase states carrying any category bit; replays with active states but no category
bits contribute all their active states. Validate with:

```bash
python tools/prepare_replays.py --inspect data/rld1_1v1_2k/glr/1v1_curated.bin
```

Expected buckets: `ground`, `aerial`, `wall`, `save`, `pre_goal`. Export is deterministic from the
`RLD1` shards.

---

## 4. Observation Contract (D3)

### 4.1 `DefaultObs` layout (`51 + 19*C`)

The Python port in `tools/imit/obs_replay.py` must reproduce the exact C++ layout from
`src/obs_builder.cu` / RLBot-CUDA `obs.py`. For `C = cars_per_env`:
`obs_dim = 51 + 19*C` (`C=1 → 70`, `C=2 → 89`, `C=4 → 127`, `C=6 → 165`).

| Range | Length | Content |
| :--- | ---: | :--- |
| `0..2` | 3 | Ball position `(x, y, z)` normalized by `(1/4096, 1/5120, 1/2044)` |
| `3..5` | 3 | Ball linear velocity normalized by `1/2300` |
| `6..8` | 3 | Ball angular velocity normalized by `1/5.5` (`CAR_MAX_ANG_VEL`) |
| `9..16` | 8 | Previous action row, raw canonical 8 floats (`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`); **not mirrored, not scaled** |
| `17..50` | 34 | Boost pad active booleans (`1` if active, `0` if inactive), team-ordered via the canonical GigaLearn/RLGym pad permutations |
| `51..69` | 19 | Self car block |
| `70..70+19*C-1` | `19*(C-1)` | Other car blocks: allies first, then opponents (for 1v1: opponent block at `70..88`) |

Team mirroring: for an ego car on team 0 (Blue) `s_xy = +1`; on team 1 (Orange) `s_xy = -1` and all
X/Y position, forward/up vector, velocity, and angular-velocity components in the ego's view are
multiplied by `s_xy` (Z never mirrored). The previous-action row and pad activation values are not
mirrored (pads are reordered into the team-relative canonical order). In `DefaultObs` (not padded),
allies/opponents are emitted in car-slot order with no zero padding.

Per-player 19-float block:

| Offset | Content |
| :--- | :--- |
| `0..2` | Position `(x/4096, y/5120, z/2044)` × `s_xy` on x/y |
| `3..5` | Forward vector from quaternion `(w,x,y,z)` × `s_xy` on x/y |
| `6..8` | Up vector from quaternion `(w,x,y,z)` × `s_xy` on x/y |
| `9..11` | Linear velocity `/2300` × `s_xy` on x/y |
| `12..14` | Angular velocity `/5.5` × `s_xy` on x/y |
| `15` | `boost / 100` |
| `16` | `1.0` if `is_on_ground` else `0.0` |
| `17` | `1.0` if `has_flip_or_jump` else `0.0` |
| `18` | `1.0` if `is_demoed` else `0.0` |

### 4.2 Replay-missing fields: deterministic defaults

Replay `RLD1` states contain only positions/velocities/quaternions/angular velocities/boost; the
following obs fields have no replay source and are filled by frozen deterministic rules in
`obs_replay.py`:

| Obs field | Replay rule | Rationale / gap |
| :--- | :--- | :--- |
| Boost pads (`17..50`) | **All zeros (all 34 pads inactive)** | Replays carry no pad-availability trajectory. The policy sees no pad pickup signal during BC; Stage 2 PPO sees real pad states, so pad-dependent behavior must be re-learned in Stage 2. |
| `prev_action` (`9..16`) | **Zeros at episode start** and whenever the previous transition has no valid pseudo-label; otherwise **teacher-forced previous pseudo-label top-1 action row**: `ACTION_TABLE[top1[prev_row]]` (canonical raw 8 floats) | Replays have no inputs. Teacher forcing with the ID model's previous top-1 label mirrors the inference-time `parsed_actions` feedback loop; zeros match the simulator's reset behavior. Offline BC evaluation can also report the no-teacher-forcing variant if configured. |
| `is_on_ground` | Derived: `car_z <= 35` UU (`1.0` if grounded, else `0.0`) | First-order geometric proxy for wheel contact; car rest height is ~17 UU and the air threshold in `contracts.THRESHOLDS` is `car_airborne_z = 120` for category masks. Approximate on walls/ceiling/inverted states. |
| `air_time_since_jump` | Derived: consecutive airborne time (`car_z > 35`) accumulated from `time_s` deltas (or `dt = 1/15 s`), reset to `0` when grounded; capped at `2.0 s` (`obs_replay.AIR_TIME_CAP_S`) | Only consumed by `has_flip_or_jump` via the `< 1.25 s` double-jump window; the `2.0 s` cap is well above that window and prevents unbounded values. |
| `has_flipped`, `has_double_jumped` | Always `0` / false | No replay flag stream. Full flip/double-jump state is therefore unobservable from replays. |
| `is_demoed` | Always `0` / false | No demo events in the replay state rows. |
| `has_flip_or_jump` | Computed by the exact C++ formula: `is_on_ground or (not has_flipped and not has_double_jumped and air_time_since_jump < 1.25)` | Consistent with `common.cuh::has_flip_or_jump` given the defaults above. |

**Validation:** `obs_replay.py` parity tests compare deterministic fields (ball header, car
positions/velocities/orientations/boost, mirroring, pad placement, action row placement) against
`obs_builder.cu` golden vectors / RLBot-CUDA `obs.py` (`tests/python/`). The fields with replay
defaults are validated for consistent behavior rather than against simulator values.

**Measuring the replay→simulator gap:** offline BC validation accuracy is necessary but not
sufficient. W4/W6 run `gigalearn_cuda_train --eval-only --guard-eval --eval-report <path>` with
`--init-policy-weights bc_ckpt/policy.npz` (no PPO updates) and compare `guard_*` + freestyle
detectors + NaN/VRAM against the Stage 2 fine-tuned policy and anchors. A large gap (e.g. policy
never touching pads or misusing `has_flip_or_jump`) is documented as the observation-contract gap
and addressed by Stage 2 fine-tuning or a future contract revision (e.g. pad-event reconstruction).

---

## 5. Categories, Thresholds, Filtering & Oversampling

### 5.1 Category bits (`category_mask` uint16)

| Bit | Category | Offline replay definition (approx.) | Default oversample |
| ---: | :--- | :--- | ---: |
| 0 | `ball_above_crossbar` | Ball `z >= 650` UU | `1.5` |
| 1 | `air_car_ball_contact` | Any car center `z > 120` UU and car–ball center distance `<= 320` UU | `2.0` |
| 2 | `flip_after_aerial` | Airborne car near ball while rotating/flipping fast: after an aerial contact/proximity, car `|ang_vel| >= 2.5 rad/s` within the `2.5 s` window | `2.5` |
| 3 | `air_dribble_window` | States belonging to a window of `>= 3` aerial touches within `1.25 s` (all states in the window are members) | `2.5` |
| 4 | `backboard_window` | `|ball.y| >= 4300` and `ball.z > 650` (backboard region; `4900` hard-contact threshold used by the window detector) | `2.0` |
| 5 | `wall_air_window` | Car on/near wall above ground (`|x| >= 3550` or `|y| >= 4600`, car `z >= 150`) while the ball is high (`ball.z >= 650`) | `1.75` |
| 6 | `hood_window` | Ball within `260` UU of car center in inverted/hood geometry (`car up.z <= 0.35`) | `2.0` |
| 7 | `aerial_dense` | Union of high-aerial signals: ball `z >= 450`, car `z >= 300`, or ball speed `>= 700` UU/s combined with the contact/flip windows | `2.5` |

Exactly eight bits are defined (`CATEGORY_ALL_BITS = 0xFF`). `sample_weight_base` is computed by
`contracts.compute_sample_weights()`: start at `1.0`, take the **maximum** default factor among
category bits set on the row, and set `0.0` for any row with `phase != PHASE_ACTIVE`. The
`--oversample-aerial <factor>` option (e.g. `2.5` in the runbook) overrides the aerial weights in
the manifest and therefore in `sample_weight_base`; per-category values are stored in
`manifest["oversample"]`.

### 5.2 Frozen thresholds (`contracts.THRESHOLDS`)

Mirrors `include/gigalearn_cuda/mechanic_detector.cuh` where a geometric constant exists. Offline
filters have **no** event stream (`delta_touches`), **no** jump/flip flag stream, and **no**
`is_on_ground`; all offline tests are geometric/time-window approximations.

| Threshold key | Value | Role / offline approximation |
| :--- | ---: | :--- |
| `ball_above_crossbar_z` | `650.0` | Ball above crossbar (`ball z >= 650`); shared by backboard/wall windows |
| `car_airborne_z` | `120.0` | Airborne car center proxy (`car z > 120`) |
| `air_car_touch_dist` | `320.0` | Aerial contact proximity threshold (car–ball center distance `<= 320` UU; no `delta_touches` event) |
| `flip_min_ang_vel` | `2.5` | Fast-rotation proxy (rad/s) for flip/air-roll after aerial (no `has_flipped` flag) |
| `flip_max_air_time` | `2.5` | Window after aerial contact in which fast rotation counts as `flip_after_aerial` |
| `air_dribble_min_ball_z` | `250.0` | Minimum ball height for aerial touches |
| `air_dribble_min_touches` | `3` | Touches required for an air-dribble window (contact heuristic on 15 Hz grid) |
| `air_dribble_max_gap_s` | `1.25` | Maximum gap between aerial touches in the window |
| `flip_reset_min_ball_z` | `250.0` | Minimum ball height for airborne ball-contact/flip-reset-class signals |
| `flip_reset_min_car_z` | `120.0` | Minimum car altitude for airborne ball-contact signals |
| `backboard_min_abs_y` | `4300.0` | Backboard contact region starts at `|y| >= 4300` |
| `backboard_min_z` | `650.0` | Backboard region must be above the crossbar |
| `backboard_hard_abs_y` | `4900.0` | Hard backboard contact threshold |
| `wall_side_x` | `3550.0` | Side-wall proximity threshold (`|x| >= 3550`) |
| `wall_back_y` | `4600.0` | Back-wall proximity threshold (`|y| >= 4600`) |
| `wall_min_z` | `150.0` | Minimum car height for wall-air window |
| `hood_max_ball_dist` | `260.0` | Hood/inverted geometry maximum car–ball distance |
| `hood_max_car_up_z` | `0.35` | Inverted/hood geometry maximum car `up.z` |
| `aerial_dense_ball_z` | `450.0` | High-aerial dense ball height |
| `aerial_dense_car_z` | `300.0` | High-aerial dense car height |
| `aerial_dense_min_ball_speed` | `700.0` | High-aerial dense ball speed (UU/s) |

Approximation caveats versus `mechanic_detector.cuh`:

- `air_dribble` detector events require `delta_touches > 0`; offline masks use a
  proximity/contact-change heuristic on the 15 Hz grid, so touch timing is approximate.
- `flip_reset` is a flag-transition detector in the simulator (`has_jumped`/`has_double_jumped`/
  `has_flipped` restored after wheel-ball contact); replays have no flags, so offline
  `flip_after_aerial` is a geometric proxy (airborne near ball + high angular velocity).
- `double_tap`/`musty_flick`/`mechanical_goals` are not modeled as exact event masks offline; the
  `backboard_window` and `hood_window` categories provide approximate state windows.
- `is_on_ground` is derived from `car_z` in `obs_replay.py`, not a wheel-contact query.

### 5.3 Filtering and phase heuristics

- **Active phases only:** replay segments during kickoff countdown, goal replay, or pause are
  marked `kickoff`/`goal`/`paused` and receive `sample_weight_base = 0`; BC sampling and PSL1
  `valid` skip them. `RLD1` keeps the rows for time alignment and episode bookkeeping.
- **Validation per replay:** reject corrupt/truncated replays, short replays below the minimum
  duration, wrong mode/team size/car count, and non-finite states; count each rejection reason in
  the manifest (`rejected`).
- **Dedupe:** identical replay hashes are processed once; duplicates increment a dedupe counter.
- **Oversampling (D5):** weights are stored in `sample_weight_base` and in `manifest["oversample"]`;
  the BC `DataLoader` uses a deterministic weighted sampler over active rows (`sample_weight_base > 0`),
  so frames are re-weighted without duplicating bytes on disk. Default weights are 1.5x–2.5x per
  category (aerial/dense windows at 2.5x), within the plan's 2x–3x aerial emphasis; materialization
  of repeated rows is optional and off by default.

---

## 6. Inverse-Dynamics Gate (W0 Provisional) & Fallback

### 6.1 Gate criteria

The ID model is a factored/softmax classifier over the canonical 90 actions, trained on `IDG1`
transitions with a held-out split by environment/mutator and evaluated on held-out simulator
transitions (and separately on the aerial subset of transitions). The **provisional W0 gate** is:

| Criterion | Threshold |
| :--- | :--- |
| Held-out global top-1 accuracy | `>= 0.65` |
| Held-out aerial-subset top-1 accuracy | `>= 0.60` |
| **OR** held-out top-3 accuracy | `>= 0.85` |

The formal W0 gate formula is:

`gate_met = (global_top1 >= 0.65 and aerial_top1 >= 0.60) or (global_top3 >= 0.85)`.

`tools/imit/train_id.py` writes held-out results to `id_ckpt/metrics.json` with nested
`val`/`val_aerial`/`val_by_mutator` metric blocks and hoisted gate fields:
`gate_global_top1_min` (`0.65`), `gate_aerial_top1_min` (`0.60`), `gate_top3_min` (`0.85`),
`global_top1` (same as `val.top1`), `global_top3` (`val.top3`), `aerial_top1`
(`val_aerial.top1`, nullable when no aerial rows), `aerial_top3`, `aerial_nll`, `aerial_rows`,
`gate_passed` (convenience bool: `global_top1 >= 0.65 or global_top3 >= 0.85`) and
`gate_aerial_passed` (`aerial_top1 >= 0.60`). **Gate 5B-1 requires the full formula above**, so a
top-1 pass (`gate_passed = true` via top-1 without top-3) also requires `gate_aerial_passed = true`;
if the top-3 threshold is met, the OR condition is satisfied. Record `global_top1`, `global_top3`,
`aerial_top1`, `gate_passed` and `gate_aerial_passed` from the actual run. The numbers are
**provisional** until the W0/L40S spike measures them and this doc/ADR-010 record the final
calibrated values; do not silently loosen thresholds after seeing results. If the gate is missed,
record the measurements and activate the fallback below rather than lowering thresholds ad hoc.

### 6.2 Fallback: state-only replay pretraining

If the gate fails (or the ID model is otherwise unreliable):

1. Skip `label_replays.py` / BC pseudo-label training.
2. Use the curated high-aerial `GLR1` exported from `RLD1`
   (`<rld1-dir>/glr/<mode>_curated.bin`, e.g. `data/rld1_1v1_2k/glr/1v1_curated.bin`), weighted
   toward `aerial_dense`/air-dribble/backboard/wall windows, with the existing `ReplayStateSetter`:
   ```bash
   ./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 --num-envs 1024 \
     --rollout-steps 64 --state-setter weighted \
     --replay-file data/rld1_1v1_2k/glr/1v1_curated.bin \
     --config configs/stage2_1v1.json --guard-eval \
     --cuda-graph --amp bf16 --metrics-file runs/fallback_1v1/metrics.jsonl \
     --save runs/fallback_1v1/ckpt
   ```
   (Use `--state-setter weighted` with `mutator_weights.replay` > 0 and the setup mix; see
   `docs/CONFIG_SCHEMA.md` and `docs/PHASE5B_RUNBOOK.md`.)
3. Optionally collect more labeled simulator transitions / richer ID features (delta/quaternion,
   previous-state features, forward-consistency) and re-run the gate in a later iteration.
4. Document the fallback outcome in `docs/BENCHMARKS.md` and the run log; never present pseudo-label
   BC as validated when the gate failed.

---

## 7. Pipeline Commands (W0–W6)

The canonical commands below match the Phase 5B plan (§6). Scripts owned by W1–W4 are the source
of truth for their full flag lists (`--help`); paths assume the repository root on Linux/L40S with
the `gigalearn` venv active. On Windows, only the 300-replay smoke subset in
`build/data/replays_1v1/` is used (never download the dataset locally).

### W0 — Contracts smoke

```bash
python -m pytest tests/python -q
python - <<'PY'
import sys
sys.path.insert(0, "tools")
from imit import contracts as c
assert c.ACTION_TABLE.shape == (90, 8)
assert c.obs_dim_for_mode("1v1") == 89
print("contracts OK:", c.PHASE5B_FORMAT_VERSION, c.CATEGORY_NAMES)
PY
```

### W1 — Download & replay dataset (`RLD1` + manifest + `GLR1`)

```bash
# Server-side only (never on the local workstation):
python tools/download_replays.py --mode 1v1 --limit 2000 --out data/raw/1v1
# Add --resume to skip already-complete files when continuing an interrupted download.

python tools/replay_dataset.py --input "data/raw/1v1/*.replay" --mode 1v1 --workers 16 \
  --out data/rld1_1v1_2k --tick-skip 8 --oversample-aerial 2.5

# Curated GLR1 export written by replay_dataset.py under <out>/glr/<mode>_curated.bin:
python tools/prepare_replays.py --inspect data/rld1_1v1_2k/glr/1v1_curated.bin
```

Local 300-replay smoke (Windows PowerShell 5.1, `RRROCKET` pointing at the local executable):

```powershell
$env:RRROCKET = "C:\Users\Choosen\AppData\Local\Temp\opencode\rrrocket\rrrocket-0.11.9-x86_64-pc-windows-msvc\rrrocket.exe"
python tools\replay_dataset.py --input "build\data\replays_1v1\*.replay" --mode 1v1 --limit 20 --out build\imit_smoke --workers 4
```

### W2 — Inverse dynamics (`IDG1` → `id_ckpt` → `PSL1`)

```bash
./build/linux-x64-ninja-release/gigalearn_cuda_id_data --mode 1v1 --num-envs 1024 --steps 20000 \
  --out data/idg1_1v1
python tools/imit/train_id.py --data data/idg1_1v1 --out id_ckpt --epochs 5 --amp bf16
python tools/imit/label_replays.py --dataset data/rld1_1v1_2k --id-checkpoint id_ckpt \
  --out data/psl_1v1_2k
```

Check the gate before BC: inspect `id_ckpt/metrics.json` (`global_top1`/`val.top1`,
`aerial_top1`, `global_top3`/`val.top3`, `gate_passed`, `gate_aerial_passed`; see §6). On failure
follow §6.2 instead of proceeding to BC.

### W3 — BC training, export & offline evaluation

```bash
python tools/imit/train_bc.py --config configs/stage1_bc_1v1.json --dataset data/rld1_1v1_2k \
  --pseudo data/psl_1v1_2k --out bc_ckpt --amp bf16
python tools/imit/evaluate_bc.py --checkpoint bc_ckpt --out report.json
```

`bc_ckpt/policy.npz` is the portable policy bundle (§3.5); `report.json` contains held-out BC
metrics (accuracy/CE overall and per category, pseudo-label confidence/entropy summaries).

### W4 — Native load, simulator evaluation & Stage 2 handoff

```bash
./build/linux-x64-ninja-release-torch/gigalearn_cuda_train --mode 1v1 --num-envs 128 \
  --rollout-steps 16 --total-steps 4096 --eval-only --guard-eval --guard-episodes 16 \
  --init-policy-weights bc_ckpt/policy.npz --eval-report runs/eval_bc.json
```

`--init-policy-weights` topology must match the BC bundle; `--resume` and `--init-policy-weights`
are mutually exclusive. `--eval-only` runs deterministic guard evaluation with no PPO updates and
writes `runs/eval_bc.json`. See `docs/CONFIG_SCHEMA.md` for all fields.

### W5 — Setup & CI

```bash
./tools/setup_linux_server.sh --skip-apt --skip-cuda --with-imitation
ctest --preset linux-x64-ninja-release --output-on-failure
ctest --preset linux-x64-ninja-release-torch --output-on-failure
python -m pytest tests/python -q
```

### W6 — Phased L40S execution

Gate 5B-1 (2k–5k dry-run) and Gate 5B-2 (full 1v1 scale) are specified with checklists in
[`docs/PHASE5B_RUNBOOK.md`](PHASE5B_RUNBOOK.md).

---

## 8. Stage 2 Handoff (BC → PPO)

### 8.1 Configuration templates

`configs/stage2_1v1.json` and `configs/stage2_2v2.json` are Stage 2 curriculum templates built on
the 13 Phase 5A mutators with a **setup-heavy mix designed around 60% mechanic setups / 40% normal**
(including `policy_lr: 1e-5`, `critic_lr: 3e-4`, `shared_head_lr: 1e-5`). The shipped JSON files are
authoritative and currently allocate the following weights (sum = 1.00, setup group = 0.60, normal
group = 0.40):

| Group | Weight keys (`configs/stage2_{1v1,2v2}.json`) | Shipped weights | Group total |
| :--- | :--- | :--- | ---: |
| **Setups** | `aerial`, `air_dribble`, `double_tap`, `wall_play`, `wall_air_dribble`, `backboard_double_tap`, `hood_flick_musty` | `0.10`, `0.10`, `0.05`, `0.05`, `0.10`, `0.10`, `0.10` | `0.60` |
| **Normal** | `kickoff`, `fuzzed_kickoff`, `random`, `shot_striker`, `save_defense`, `replay` | `0.10`, `0.05`, `0.05`, `0.08`, `0.04`, `0.08` | `0.40` |

`replay_bucket_weights` bias the curated `GLR1` buckets toward `aerial` (0.35), `wall` (0.20),
`ground` (0.15), `save` (0.15), `pre_goal` (0.15). Dynamic values may be tuned/hot-reloaded by the
supervisor within the `CONFIG_SCHEMA.md` clamps; keep the setup-leaning 60/40 target if tuning the
weights.

### 8.2 Warm-start command and rules

```bash
gigalearn_cuda_train --mode 1v1 --num-envs 1024 --rollout-steps 64 --total-steps 20000000 \
  --hidden-dims 1024,1024,512,512 --activation silu --layer-norm --residual \
  --config configs/stage2_1v1.json \
  --init-policy-weights bc_ckpt/policy.npz \
  --freeze-policy-updates 50 --policy-lr 1e-5 --critic-lr 3e-4 \
  --lr-schedule cosine --lr-final 1e-5 \
  --guard-eval --guard-interval 25 --guard-episodes 100 --guard-envs 64 \
  --cuda-graph --amp bf16 \
  --save runs/stage2_1v1/ckpt --metrics-file runs/stage2_1v1/metrics.jsonl
```

- The topology flags (`--hidden-dims`, `--activation`, `--layer-norm`, `--residual`,
  `--shared-head`) must match the `.npz` metadata exactly; default BC suggestion is
  `[1024,1024,512,512]`, `silu`, LayerNorm, residual enabled.
- `--init-policy-weights` is mutually exclusive with `--resume` (resume takes precedence only when
  no init-weights flag is given; passing both is rejected). After the first checkpoint save, normal
  `--resume` of that Stage 2 directory is supported.
- Policy freeze (`--freeze-policy-updates N`) plus `--policy-lr 1e-5 --critic-lr 3e-4` protects
  the BC policy during critic warm-up, matching ADR-008/ADR-010.
- Keep `configs/stage2_1v1.json` (1v1) or `configs/stage2_2v2.json` (2v2, `--mode 2v2`). Copy the
  config to the run directory before launching the supervisor so hot-reload edits target the run.

### 8.3 Supervisor integration & success criteria

Run the existing supervisor against the Stage 2 run directory:

```bash
python tools/supervisor.py --mode rule \
  --metrics runs/stage2_1v1/metrics.jsonl --config runs/stage2_1v1/config.json \
  --log runs/stage2_1v1/decision_log.md --save-dir runs/stage2_1v1/ckpt \
  --rollback-guard-drop 0.15 --cooldown-updates 20 --poll-seconds 30
```

The supervisor's guard rollback (>15% relative drop in `guard_winrate` or
`guard_freestyle_score`), NaN trigger, and ELO trigger remain active; see
`docs/CONFIG_SCHEMA.md` and `docs/SUPERVISOR_PROMPT.md`.

**Stage 2 success criteria (Gate 5B handoff):**

1. `--init-policy-weights` loads with a topology match (or clear rejection); Python ↔ C++ forward
   parity `<= 1e-5` on golden observations (W4 test).
2. `--eval-only` baseline report has finite metrics, `nan_count = 0`, non-zero touches, and
   freestyle/guard metrics recorded for the BC policy + anchor.
3. PPO resumes from BC weights for ≥ 1 update with `--freeze-policy-updates`, then unfreezes; valid
   checkpoints (`POLICY.pt`, `CRITIC.pt`, `TRAIN_STATE.json`, `guard_anchor/`) are written and
   `--resume` works.
4. Stage 2 `metrics.jsonl` rows are finite, `nan_count=0`, VRAM flat, and
   `guard_winrate`/`guard_freestyle_score` do not regress beyond the supervisor's 15% threshold
   after edits; policy shows non-degenerate gameplay (touches/aerial touches/goals).
5. RLBot-CUDA bridge can export/load the same architecture (`silu`/`gelu`, residual, variable dims,
   portable `.npz`) and an optional short live match shows plausible behavior.

### 8.4 RLBot-CUDA bridge update (W4.4)

The `RLBot-CUDA` bridge (read-only oracle modified only by the W4.4 workstream with explicit
coordination) is updated to support the Phase 5A/5B architecture: `silu` and `gelu` activations,
`ResidualBlock` parameter keys (`N.linear.*`, `N.layer_norm.*`), variable `policy_layer_sizes`/
`critic_layer_sizes`, and the portable uncompressed `.npz` policy bundle (§3.5). It can consume
`bc_ckpt/policy.npz` directly or exported trainer checkpoints, and remains backwards compatible
with legacy default-architecture checkpoints.

---

## 9. Limitations & Risks (R1–R9)

| # | Risk / limitation | Mitigation / status |
| :--- | :--- | :--- |
| **R1** | **No player inputs in replays**; inverse dynamics can be ambiguous/noisy in aerials, collisions, and contact ticks | ID gate in W0 (top-1/top-3 thresholds); delta/quaternion/previous-state features; optional forward self-consistency check; documented state-only fallback (§6.2) |
| **R2** | **Observation gap** vs simulator `DefaultObs` (pads, `prev_action`, jump/flip/demo flags) | Frozen replay defaults (§4.2), teacher-forced `prev_action`, parity tests; measure gap with `--eval-only` and address via Stage 2 fine-tuning or future contract revision |
| **R3** | **Replay timing/resampling** (`rrrocket` frames non-uniform, kickoff/goal/pause phases) | Resample on `frame["time"]` grid at 15 Hz; mark/discard inactive phases; validate duration/state counts on the 300-replay local sample |
| **R4** | **L40S data cost**: 146k replays ≈ 183 GB; parsing consumes CPU/RAM | Multiprocess/sharded/resumable pipeline, bounded workers, dry-run 2k–5k first, server-side downloads only, cleanup policy in runbook |
| **R5** | **PyTorch/CUDA ABI mismatch** vs CUDA 13.4 / LibTorch | Isolated Python venv on L40S; compatible wheel chosen explicitly via `--torch-wheel`/`--torch-index-url`; never link the Python torch/CUDA build into the C++ LibTorch build; C++/LibTorch fallback if no compatible wheel |
| **R6** | **RLBot bridge gaps** (SiLU/GELU/residual/variable dims) and pre-existing local edits in `bot.toml`/`rlbot.toml` | W4.4 updates parser/forward/export with tests; isolate/review local edits before committing; legacy checkpoints stay compatible |
| **R7** | **Dataset license "Unknown"** / use beyond research | License warning in this doc, runbook, and README; confirm intended use with the user before distributing derived data/checkpoints |
| **R8** | **Offline filters** lack detector flags/events (`delta_touches`, `has_flipped`, `is_on_ground`, `is_demoed`) | Geometric/time-window approximations with frozen thresholds (§5.2), synthetic positive/negative tests, separate train/val metrics, avoid overfitting thresholds |
| **R9** | **BC/ID compute cost** on full corpus | Dry-run/gates, 1v1 subset first, streaming DataLoader, AMP `bf16`, checkpoint/resume, staged scaling Gate 5B-1 → 5B-2 |

Additional open decision from the plan: **D2 fallback** — if a CUDA-13.4-compatible PyTorch wheel is
unavailable on the L40S, implement ID/BC training against C++/LibTorch (or move training to an
isolated environment) rather than mixing CUDA ABIs.

---

## 10. Implementation Status & Measurements

Verified baseline at Phase 5B contract freeze (from the Phase 5B plan and local audit):

- 300 local 1v1 `.replay` files in `build/data/replays_1v1/` (smoke only; no new dataset downloaded
  locally).
- `rrrocket` 0.11.9 verified locally: `rrrocket -n` JSON contains physics state/network frames and
  object/property names including `TAGame.Vehicle_TA:ReplicatedSteer`/`ReplicatedThrottle` **as
  names only** — no control value stream (confirms §1.1).
- `obs_dim = 89` (1v1, `C=2`), `127` (2v2, `C=4`), `165` (3v3, `C=6`); 90 discrete actions;
  13 mutators; 15 Hz grid (`tick_skip=8` at 120 Hz).
- Frozen formats: `RLD1`, `IDG1`, `PSL1` (container v1) and policy `.npz` v1 in
  `tools/imit/contracts.py`.
- Provisional W0 ID gate: top-1 ≥ 0.65 global and ≥ 0.60 aerial, or top-3 ≥ 0.85.

| Item | Status |
| :--- | :--- |
| Contracts (`contracts.py`) + ADR-010 + this doc | Implemented |
| W1 replay dataset/download/GLR1 export | Implemented (`tools/replay_dataset.py`, `replay_extract.py`, `download_replays.py` + tests) |
| W2 `gigalearn_cuda_id_data`, ID trainer, PSL1 labeler | Implemented (`src/id_data_main.cu`, `tools/imit/{id_model,train_id,label_replays}.py` + tests) |
| W3 obs port, BC trainer, `.npz` export, offline eval | Implemented (`tools/imit/{obs_replay,bc_model,train_bc,evaluate_bc}.py`, `configs/stage1_bc_1v1.json` + tests) |
| W4 `--init-policy-weights`, `--eval-only`, `--eval-report`, Stage 2 configs, RLBot bridge | Implemented (`src/{models,learner,train_main}.cpp`, `tests/test_phase5b_torch.cpp`, `configs/stage2_{1v1,2v2}.json`; RLBot-CUDA commit `c1220aa`) |
| Local smoke W1 (9 processed/3 rejected 1v1 replays, 12-replay cap) | `55,617` states / `112` episodes / `0.98 MB/replay` RLD1 / `3.72 s` wall; curated GLR1 `20,307` states, `3,005,500` bytes, max quat err `1.19e-7`; see `docs/BENCHMARKS.md` |
| Local smoke W2 (`IDG1` + CPU `train_id.py` + `PSL1`) | `120,000` rows in `0.38 s` (`~315k` rows/s, `35.9 MB`); 12 epochs hidden `[256,256,128]` CPU: `val.top1=0.1396`, `val.top3=0.3396`, `aerial_top1=0.1461`, `val.nll=3.2073`, `gate_passed=false`, `gate_aerial_passed=false` (tiny CPU spike, not gate verdict); PSL1 `111,234` rows, valid `0.7478` (`83,182`), `mean_conf=0.0772`, `3.30 s` |
| Local smoke W3 (`train_bc.py` + `evaluate_bc.py`) | 200 steps CPU (`[64,64]`, SiLU+LN+residual, batch 256, 40k train/5,578 val rows): `val.top1=0.0772`, `top3=0.2115`, `CE=4.2885`; `policy.npz` `72,723` bytes; deterministic rerun byte-identical; `docs/BENCHMARKS.md` |
| Local smoke W4 (`--init-policy-weights` + `--eval-only --guard-eval --eval-report`) | Real BC `policy.npz` loaded and evaluated on RTX 5060: 16 episodes, `guard_winrate=0.5` (16 draws), `nan_count=0`, `touches_per_min=0`, `air_time_pct=0`, VRAM `2.04 MB` allocated / `1,231.8 MB` driver; wall `1.59 s` (smoke-level BC policy; zero mechanics expected) |
| W0/L40S measured ID gate numbers (`global_top1`/`val.top1`, `aerial_top1`, `global_top3`/`val.top3`, `gate_passed`, `gate_aerial_passed`) | Local smoke recorded above (`gate_passed=false` at tiny CPU scale); **L40S Gate 5B-1 evidence pending server execution** |
| Gate 5B-1 / Gate 5B-2 evidence | **Pending L40S execution** (runbook checklists) |
