"""Behavioral cloning model, losses, metrics and data helpers (Phase 5B W3).

The policy architecture mirrors ``Model`` in ``src/models.cpp`` for a
policy-only network (no shared head) so ``export_bc_npz`` produces ``.npz``
bundles directly consumable by the C++ ``--init-policy-weights`` loader:

* hidden layers are ``Linear -> [LayerNorm] -> Activation`` (module indices
  advance by 2 without LayerNorm and by 3 with LayerNorm);
* width-preserving hidden layers after the first become ``ResidualBlock``
  modules (``<idx>.linear.*``, optional ``<idx>.layer_norm.*``, activation has
  no parameters) computing ``y = x + Act(LayerNorm?(Linear(x)))``;
* the final ``Linear(last, num_actions)`` is appended at the next index.

PyTorch ``Sequential`` indexes them as ``seq.<idx>...``; exported keys replace
``seq.`` with ``policy.`` (or another prefix). Activations: ``relu``,
``leaky_relu`` (slope 0.01), ``tanh``, ``sigmoid``, ``silu``, ``gelu`` (exact).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

try:
    from . import contracts
    from .obs_replay import build_replay_obs
except ImportError:  # pragma: no cover - script execution fallback
    import contracts  # type: ignore[no-redef]
    from obs_replay import build_replay_obs  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ACTIVATIONS: tuple[str, ...] = ("relu", "leaky_relu", "tanh", "sigmoid", "silu", "gelu")
OPTIMIZERS: tuple[str, ...] = ("adam", "adamw")
LR_SCHEDULES: tuple[str, ...] = ("cosine", "constant")
INIT_MODES: tuple[str, ...] = ("orthogonal", "default")
AMP_MODES: tuple[str, ...] = ("none", "off", "fp32", "bf16")

DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "batch_size": 1024,
    "per_category": True,
    "top_n": 10,
}

DEFAULT_BC_CONFIG: dict[str, Any] = {
    "mode": "1v1",
    "obs_dim": 89,
    "cars_per_env": 2,
    "num_actions": contracts.NUM_ACTIONS,
    "policy_layer_sizes": [1024, 1024, 512, 512],
    "activation": "silu",
    "layer_norm": True,
    "residual": True,
    "init": "orthogonal",
    "optim": "adamw",
    "lr": 3e-4,
    "weight_decay": 0.01,
    "grad_clip_norm": 1.0,
    "batch_size": 1024,
    "epochs": 10,
    "max_steps": None,
    "lr_schedule": "cosine",
    "min_lr": 0.0,
    "label_smoothing": 0.0,
    "val_fraction": 0.1,
    "amp": "bf16",
    "seed": 42,
    "oversample": dict(contracts.DEFAULT_OVERSAMPLE),
    "min_confidence": 0.0,
    "eval": dict(DEFAULT_EVAL_CONFIG),
}

_ALLOWED_BC_CONFIG_KEYS = frozenset(DEFAULT_BC_CONFIG)
_ALLOWED_EVAL_KEYS = frozenset(DEFAULT_EVAL_CONFIG)


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def normalize_activation(name: Any) -> str:
    if not isinstance(name, str):
        raise ValueError(f"activation must be a string, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in ACTIVATIONS:
        raise ValueError(
            f"Unknown activation {name!r}; expected one of {', '.join(ACTIVATIONS)}"
        )
    return key


def validate_policy_architecture(
    *,
    obs_dim: Any,
    num_actions: Any,
    policy_layer_sizes: Any,
    activation: Any,
    layer_norm: Any,
    residual: Any,
    mode: Any = None,
    add_output_layer: Any = True,
) -> dict[str, Any]:
    """Validate BC policy topology; raises ``ValueError`` on any mismatch."""
    if not _is_int(obs_dim) or int(obs_dim) <= 0:
        raise ValueError(f"obs_dim must be a positive integer, got {obs_dim!r}")
    obs_dim_i = int(obs_dim)
    if not _is_int(num_actions) or int(num_actions) != contracts.NUM_ACTIONS:
        raise ValueError(
            f"num_actions must be {contracts.NUM_ACTIONS}, got {num_actions!r}"
        )
    if isinstance(policy_layer_sizes, (str, bytes)) or not isinstance(
        policy_layer_sizes, (list, tuple)
    ):
        raise ValueError(
            f"policy_layer_sizes must be a list/tuple of positive ints, got {policy_layer_sizes!r}"
        )
    dims: list[int] = []
    for width in policy_layer_sizes:
        if not _is_int(width) or int(width) <= 0:
            raise ValueError(
                f"policy_layer_sizes entries must be positive integers, got {width!r}"
            )
        dims.append(int(width))
    if not dims:
        raise ValueError("policy_layer_sizes must not be empty")
    act = normalize_activation(activation)
    if not isinstance(layer_norm, (bool, np.bool_)):
        raise ValueError(f"layer_norm must be a boolean, got {layer_norm!r}")
    if not isinstance(residual, (bool, np.bool_)):
        raise ValueError(f"residual must be a boolean, got {residual!r}")
    if not isinstance(add_output_layer, (bool, np.bool_)) or not bool(add_output_layer):
        raise ValueError("add_output_layer must be true for BC policy export")
    mode_s: str | None = None
    if mode is not None:
        if not isinstance(mode, str):
            raise ValueError(f"mode must be a string, got {mode!r}")
        mode_s = mode.strip().lower()
        if mode_s not in contracts.MODE_TO_CARS:
            raise ValueError(
                f"Unsupported mode {mode!r}; expected one of {sorted(contracts.MODE_TO_CARS)}"
            )
        expected = contracts.obs_dim_for_mode(mode_s)
        if obs_dim_i != expected:
            raise ValueError(
                f"obs_dim={obs_dim_i} does not match mode {mode_s!r} (expected {expected})"
            )
    return {
        "obs_dim": obs_dim_i,
        "num_actions": int(num_actions),
        "policy_layer_sizes": dims,
        "activation": act,
        "layer_norm": bool(layer_norm),
        "residual": bool(residual),
        "mode": mode_s,
    }


def validate_bc_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a BC training config mapping (rejects unknown keys/values)."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"BC config must be a JSON object, got {type(raw).__name__}")
    unknown = sorted(str(k) for k in raw.keys() if str(k) not in _ALLOWED_BC_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown BC config key(s): {', '.join(unknown)}")

    cfg = copy.deepcopy(DEFAULT_BC_CONFIG)
    for key, value in raw.items():
        if key == "oversample":
            if not isinstance(value, Mapping):
                raise ValueError("config 'oversample' must be an object")
            merged = dict(contracts.DEFAULT_OVERSAMPLE)
            for cat, factor in value.items():
                if str(cat) not in contracts.CATEGORY_NAMES:
                    raise ValueError(
                        f"Unknown oversample category {cat!r}; expected one of "
                        f"{', '.join(contracts.CATEGORY_NAMES)}"
                    )
                if not _is_number(factor) or not math.isfinite(float(factor)) or float(factor) < 0.0:
                    raise ValueError(
                        f"oversample[{cat!r}] must be a finite non-negative number, got {factor!r}"
                    )
                merged[str(cat)] = float(factor)
            cfg["oversample"] = merged
        elif key == "eval":
            if not isinstance(value, Mapping):
                raise ValueError("config 'eval' must be an object")
            unknown_eval = sorted(str(k) for k in value.keys() if str(k) not in _ALLOWED_EVAL_KEYS)
            if unknown_eval:
                raise ValueError(
                    f"Unknown config eval key(s): {', '.join(unknown_eval)}"
                )
            merged_eval = dict(DEFAULT_EVAL_CONFIG)
            merged_eval.update(dict(value))
            cfg["eval"] = merged_eval
        else:
            cfg[key] = value

    # --- structural topology ---
    if not isinstance(cfg["mode"], str):
        raise ValueError(f"mode must be a string, got {cfg['mode']!r}")
    mode = cfg["mode"].strip().lower()
    if mode not in contracts.MODE_TO_CARS:
        raise ValueError(f"Unsupported mode {cfg['mode']!r}")
    cfg["mode"] = mode
    topo = validate_policy_architecture(
        obs_dim=cfg["obs_dim"],
        num_actions=cfg["num_actions"],
        policy_layer_sizes=cfg["policy_layer_sizes"],
        activation=cfg["activation"],
        layer_norm=cfg["layer_norm"],
        residual=cfg["residual"],
        mode=mode,
    )
    cfg.update(topo)
    if not _is_int(cfg["cars_per_env"]) or int(cfg["cars_per_env"]) != contracts.mode_to_cars(mode):
        raise ValueError(
            f"cars_per_env={cfg['cars_per_env']!r} must equal {contracts.mode_to_cars(mode)} "
            f"for mode {mode!r}"
        )
    cfg["cars_per_env"] = int(cfg["cars_per_env"])

    if not isinstance(cfg["init"], str) or cfg["init"].strip().lower() not in INIT_MODES:
        raise ValueError(f"init must be one of {INIT_MODES}, got {cfg['init']!r}")
    cfg["init"] = cfg["init"].strip().lower()
    if not isinstance(cfg["optim"], str) or cfg["optim"].strip().lower() not in OPTIMIZERS:
        raise ValueError(f"optim must be one of {OPTIMIZERS}, got {cfg['optim']!r}")
    cfg["optim"] = cfg["optim"].strip().lower()
    if not isinstance(cfg["lr_schedule"], str) or cfg["lr_schedule"].strip().lower() not in LR_SCHEDULES:
        raise ValueError(
            f"lr_schedule must be one of {LR_SCHEDULES}, got {cfg['lr_schedule']!r}"
        )
    cfg["lr_schedule"] = cfg["lr_schedule"].strip().lower()

    for key, lo, hi in (
        ("lr", 0.0, None),
        ("weight_decay", 0.0, None),
        ("grad_clip_norm", 0.0, None),
        ("min_lr", 0.0, None),
        ("label_smoothing", 0.0, 1.0),
        ("val_fraction", 0.0, 1.0),
        ("min_confidence", 0.0, None),
    ):
        value = cfg[key]
        if not _is_number(value):
            raise ValueError(f"{key} must be a number, got {value!r}")
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"{key} must be finite, got {value!r}")
        if f < lo or (hi is not None and f >= hi):
            bound = f"in [{lo}, {hi})" if hi is not None else f">= {lo}"
            raise ValueError(f"{key} must be finite and {bound}, got {value!r}")
        cfg[key] = f
    if cfg["min_lr"] > cfg["lr"]:
        raise ValueError(f"min_lr ({cfg['min_lr']}) must be <= lr ({cfg['lr']})")

    for key, minimum in (("batch_size", 1), ("epochs", 1), ("seed", 0)):
        value = cfg[key]
        if not _is_int(value) or int(value) < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}, got {value!r}")
        cfg[key] = int(value)
    if cfg["max_steps"] is not None:
        if not _is_int(cfg["max_steps"]) or int(cfg["max_steps"]) < 1:
            raise ValueError(
                f"max_steps must be null or an integer >= 1, got {cfg['max_steps']!r}"
            )
        cfg["max_steps"] = int(cfg["max_steps"])

    if not isinstance(cfg["amp"], str):
        raise ValueError(f"amp must be a string, got {cfg['amp']!r}")
    amp = cfg["amp"].strip().lower()
    if amp not in AMP_MODES:
        raise ValueError(f"amp must be one of {AMP_MODES} (CUDA bf16 only), got {cfg['amp']!r}")
    cfg["amp"] = "none" if amp in ("none", "off", "fp32") else amp

    for key in ("layer_norm", "residual"):
        if not isinstance(cfg[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be a boolean, got {cfg[key]!r}")
        cfg[key] = bool(cfg[key])

    # --- eval sub-config ---
    ev = dict(cfg["eval"])
    if not _is_int(ev["batch_size"]) or int(ev["batch_size"]) < 1:
        raise ValueError(f"eval.batch_size must be >= 1, got {ev['batch_size']!r}")
    ev["batch_size"] = int(ev["batch_size"])
    if not isinstance(ev["per_category"], (bool, np.bool_)):
        raise ValueError(f"eval.per_category must be a boolean, got {ev['per_category']!r}")
    ev["per_category"] = bool(ev["per_category"])
    if not _is_int(ev["top_n"]) or int(ev["top_n"]) < 1:
        raise ValueError(f"eval.top_n must be >= 1, got {ev['top_n']!r}")
    ev["top_n"] = int(ev["top_n"])
    cfg["eval"] = ev
    return cfg


# ---------------------------------------------------------------------------
# JSON / finite helpers
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any, *, nonfinite_as_none: bool = True) -> Any:
    """Convert numpy/torch/Path containers into strict-JSON-safe Python data."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if math.isfinite(f):
            return f
        return None if nonfinite_as_none else f
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return to_jsonable(obj.detach().cpu().tolist(), nonfinite_as_none=nonfinite_as_none)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), nonfinite_as_none=nonfinite_as_none)
    if isinstance(obj, Mapping):
        return {
            str(k): to_jsonable(v, nonfinite_as_none=nonfinite_as_none)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v, nonfinite_as_none=nonfinite_as_none) for v in obj]
    return str(obj)


def recursive_nonfinite_paths(obj: Any, prefix: str = "") -> list[str]:
    """Return dotted paths of all non-finite numeric values in ``obj``."""
    paths: list[str] = []
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            paths.extend(recursive_nonfinite_paths(value, child))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            paths.extend(recursive_nonfinite_paths(value, f"{prefix}[{i}]"))
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            paths.append(prefix or "<root>")
    return paths


def all_numeric_finite(obj: Any) -> bool:
    return len(recursive_nonfinite_paths(obj)) == 0


# ---------------------------------------------------------------------------
# Policy architecture (mirrors src/models.cpp Model::seq_)
# ---------------------------------------------------------------------------
def make_activation(name: str) -> nn.Module:
    key = normalize_activation(name)
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    if key == "tanh":
        return nn.Tanh()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        # exact (erf) GELU matches torch::nn::GELU / torch::gelu defaults
        return nn.GELU()
    raise AssertionError(f"unhandled activation {key}")


class ResidualBlock(nn.Module):
    """Width-preserving residual hidden block: y = x + Act(LN?(Linear(x)))."""

    def __init__(self, width: int, add_layer_norm: bool, activation: str) -> None:
        super().__init__()
        self.width = int(width)
        self.add_layer_norm = bool(add_layer_norm)
        self.activation_name = normalize_activation(activation)
        self.linear = nn.Linear(self.width, self.width)
        self.layer_norm: nn.LayerNorm | None = (
            nn.LayerNorm(self.width) if self.add_layer_norm else None
        )
        self.activation = make_activation(self.activation_name)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        out = self.activation(out)
        return x + out


class BCPolicy(nn.Module):
    """Policy-only GigaLearn-CUDA MLP with optional LayerNorm/residual blocks."""

    def __init__(
        self,
        obs_dim: int = 89,
        policy_layer_sizes: Sequence[int] = (1024, 1024, 512, 512),
        activation: str = "silu",
        layer_norm: bool = True,
        residual: bool = True,
        *,
        num_actions: int = contracts.NUM_ACTIONS,
        mode: str | None = "1v1",
        init: str = "orthogonal",
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(init, str) or init.strip().lower() not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {init!r}")
        init_key = init.strip().lower()
        topo = validate_policy_architecture(
            obs_dim=obs_dim,
            num_actions=num_actions,
            policy_layer_sizes=list(policy_layer_sizes)
            if not isinstance(policy_layer_sizes, (str, bytes))
            else policy_layer_sizes,
            activation=activation,
            layer_norm=layer_norm,
            residual=residual,
            mode=mode,
        )
        self.obs_dim = topo["obs_dim"]
        self.num_actions = topo["num_actions"]
        self.policy_layer_sizes = list(topo["policy_layer_sizes"])
        self.activation = topo["activation"]
        self.layer_norm = topo["layer_norm"]
        self.residual = topo["residual"]
        self.mode = topo["mode"]
        self.init = init_key

        saved_rng: torch.Tensor | None = None
        if seed is not None:
            saved_rng = torch.random.get_rng_state()
            torch.manual_seed(int(seed))
        try:
            layers: list[nn.Module] = []
            hidden_linears: list[nn.Linear] = []
            last_size = self.obs_dim
            for layer_idx, width in enumerate(self.policy_layer_sizes):
                use_skip = self.residual and layer_idx > 0 and last_size == width
                if use_skip:
                    block = ResidualBlock(width, self.layer_norm, self.activation)
                    hidden_linears.append(block.linear)
                    layers.append(block)
                else:
                    linear = nn.Linear(last_size, width)
                    hidden_linears.append(linear)
                    layers.append(linear)
                    if self.layer_norm:
                        layers.append(nn.LayerNorm(width))
                    layers.append(make_activation(self.activation))
                last_size = width
            output_linear = nn.Linear(last_size, self.num_actions)
            layers.append(output_linear)
            self.seq = nn.Sequential(*layers)

            if init_key == "orthogonal":
                with torch.no_grad():
                    for linear in hidden_linears:
                        nn.init.orthogonal_(linear.weight, gain=math.sqrt(2.0))
                        if linear.bias is not None:
                            nn.init.zeros_(linear.bias)
                    nn.init.orthogonal_(output_linear.weight, gain=1.0)
                    if output_linear.bias is not None:
                        nn.init.zeros_(output_linear.bias)
        finally:
            if saved_rng is not None:
                torch.set_rng_state(saved_rng)

    # -- properties / helpers ------------------------------------------------
    @property
    def hidden_dims(self) -> list[int]:
        return list(self.policy_layer_sizes)

    def config_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "policy_layer_sizes": list(self.policy_layer_sizes),
            "activation": self.activation,
            "layer_norm": self.layer_norm,
            "residual": self.residual,
            "mode": self.mode,
        }

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 2 or int(obs.shape[-1]) != self.obs_dim:
            raise ValueError(
                f"expected input shape (B, {self.obs_dim}), got {tuple(obs.shape)}"
            )
        return self.seq(obs)

    def export_state_dict(self, prefix: str = "policy") -> dict[str, np.ndarray]:
        """Export parameters using ``<prefix>.<seq_key>`` keys (C++ layout)."""
        out: dict[str, np.ndarray] = {}
        clean_prefix = prefix.rstrip(".")
        for name, tensor in self.state_dict().items():
            if not name.startswith("seq."):
                raise RuntimeError(f"unexpected policy state_dict key {name!r}")
            tail = name[len("seq.") :]
            key = f"{clean_prefix}.{tail}" if clean_prefix else tail
            out[key] = (
                tensor.detach().to("cpu", dtype=torch.float32).contiguous().numpy().copy()
            )
        return out


# ---------------------------------------------------------------------------
# Export / load .npz policy bundles
# ---------------------------------------------------------------------------
_METADATA_REQUIRED = (
    "obs_dim",
    "num_actions",
    "policy_layer_sizes",
    "activation",
    "layer_norm",
    "residual",
    "mode",
)


def _policy_tensor_to_model_state(
    state: Mapping[str, Any], prefix: str = "policy"
) -> dict[str, torch.Tensor]:
    clean = prefix.rstrip(".")
    mapped: dict[str, torch.Tensor] = {}
    unexpected: list[str] = []
    for key, value in state.items():
        if not str(key).startswith(clean + "."):
            unexpected.append(str(key))
            continue
        tail = str(key)[len(clean) + 1 :]
        arr = np.asarray(value, dtype=np.float32)
        mapped[f"seq.{tail}"] = torch.from_numpy(np.ascontiguousarray(arr))
    if unexpected:
        raise ValueError(f"unexpected state keys not under '{clean}.*': {unexpected}")
    return mapped


def policy_from_exported_state(
    state: Mapping[str, Any],
    metadata: Mapping[str, Any],
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[BCPolicy, dict[str, Any]]:
    """Reconstruct a :class:`BCPolicy` from exported arrays + metadata."""
    meta = dict(metadata)
    missing = [k for k in _METADATA_REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"policy metadata missing required key(s): {', '.join(missing)}")
    shared_head = meta.get("shared_head", False)
    if bool(shared_head):
        raise ValueError("shared_head policies are not supported by BC policy loader")
    if meta.get("add_output_layer", True) is False:
        raise ValueError("add_output_layer=false policies are not supported")
    if bool(meta.get("normalize_obs", False)):
        raise ValueError("normalize_obs=true policies are not supported")
    topo = validate_policy_architecture(
        obs_dim=meta["obs_dim"],
        num_actions=meta["num_actions"],
        policy_layer_sizes=meta["policy_layer_sizes"],
        activation=meta["activation"],
        layer_norm=meta["layer_norm"],
        residual=meta["residual"],
        mode=meta.get("mode"),
        add_output_layer=meta.get("add_output_layer", True),
    )
    model = BCPolicy(
        obs_dim=topo["obs_dim"],
        policy_layer_sizes=topo["policy_layer_sizes"],
        activation=topo["activation"],
        layer_norm=topo["layer_norm"],
        residual=topo["residual"],
        num_actions=topo["num_actions"],
        mode=topo["mode"],
        init="default",
    )
    mapped = _policy_tensor_to_model_state(state, prefix="policy")
    expected = model.state_dict()
    missing_keys = sorted(set(expected) - set(mapped))
    extra_keys = sorted(set(mapped) - set(expected))
    if strict and (missing_keys or extra_keys):
        raise ValueError(
            f"policy state key mismatch: missing={missing_keys}, unexpected={extra_keys}"
        )
    for key, tensor in mapped.items():
        if key in expected and tuple(tensor.shape) != tuple(expected[key].shape):
            raise ValueError(
                f"policy weight {key!r} shape {tuple(tensor.shape)} does not match "
                f"expected {tuple(expected[key].shape)}"
            )
    model.load_state_dict(mapped, strict=strict)
    target_device = torch.device(map_location)
    model.to(target_device)
    model.eval()
    return model, meta


def load_from_policy_npz(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[BCPolicy, dict[str, Any]]:
    """Load a ``.npz`` bundle written by :func:`export_bc_npz`."""
    state, metadata = contracts.read_policy_npz(path)
    return policy_from_exported_state(state, metadata, map_location=map_location)


def export_bc_npz(
    checkpoint_or_state: BCPolicy | Mapping[str, Any],
    metadata: Mapping[str, Any],
    out_path: str | Path,
) -> dict[str, Any]:
    """Write ``policy.npz`` + ``metadata.json`` using the frozen policy format.

    ``out_path`` may be a directory (writes ``<out>/policy.npz`` and
    ``<out>/metadata.json``) or an explicit ``*.npz`` path (metadata is always
    embedded in the npz; a companion ``metadata.json`` is also written in the
    same directory).
    """
    meta = dict(metadata)
    if isinstance(checkpoint_or_state, BCPolicy):
        state = checkpoint_or_state.export_state_dict("policy")
        for key, value in checkpoint_or_state.config_dict().items():
            if key not in meta or meta[key] is None:
                meta[key] = value
        init = getattr(checkpoint_or_state, "init", None)
        if init is not None:
            meta.setdefault("init", init)
    elif isinstance(checkpoint_or_state, Mapping):
        raw = {str(k): np.asarray(v, dtype=np.float32) for k, v in checkpoint_or_state.items()}
        if raw and all(not k.startswith("policy.") for k in raw) and all(
            k.startswith("seq.") or k.split(".")[0].isdigit() for k in raw
        ):
            converted: dict[str, np.ndarray] = {}
            for k, v in raw.items():
                tail = k[len("seq.") :] if k.startswith("seq.") else k
                converted[f"policy.{tail}"] = v
            raw = converted
        state = raw
    else:
        raise TypeError(
            "export_bc_npz expects a BCPolicy or a mapping of policy arrays, "
            f"got {type(checkpoint_or_state).__name__}"
        )

    for key in _METADATA_REQUIRED:
        if key not in meta:
            raise ValueError(f"export metadata missing required key {key!r}")
    meta.setdefault("shared_head", False)
    if bool(meta["shared_head"]):
        raise ValueError("BC export requires shared_head=false")
    meta.setdefault("shared_head_layers", [])
    meta.setdefault("add_output_layer", True)
    meta.setdefault("normalize_obs", False)
    # Validate topology and state key layout against the model definition.
    topo = validate_policy_architecture(
        obs_dim=meta["obs_dim"],
        num_actions=meta["num_actions"],
        policy_layer_sizes=meta["policy_layer_sizes"],
        activation=meta["activation"],
        layer_norm=meta["layer_norm"],
        residual=meta["residual"],
        mode=meta.get("mode"),
        add_output_layer=meta.get("add_output_layer", True),
    )
    meta.update(
        {
            "obs_dim": topo["obs_dim"],
            "num_actions": topo["num_actions"],
            "policy_layer_sizes": topo["policy_layer_sizes"],
            "activation": topo["activation"],
            "layer_norm": topo["layer_norm"],
            "residual": topo["residual"],
            "mode": topo["mode"],
            "shared_head": False,
            "add_output_layer": True,
        }
    )
    probe = BCPolicy(
        obs_dim=topo["obs_dim"],
        policy_layer_sizes=topo["policy_layer_sizes"],
        activation=topo["activation"],
        layer_norm=topo["layer_norm"],
        residual=topo["residual"],
        num_actions=topo["num_actions"],
        mode=topo["mode"],
        init="default",
    )
    expected = probe.state_dict()
    mapped = _policy_tensor_to_model_state(state, prefix="policy")
    missing = sorted(set(expected) - set(mapped))
    extra = sorted(set(mapped) - set(expected))
    if missing or extra:
        raise ValueError(
            f"policy state key mismatch on export: missing={missing}, unexpected={extra}"
        )
    for key, tensor in mapped.items():
        if tuple(tensor.shape) != tuple(expected[key].shape):
            raise ValueError(
                f"policy weight {key!r} shape {tuple(tensor.shape)} does not match "
                f"expected {tuple(expected[key].shape)}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"policy weight {key!r} contains non-finite values")

    meta_clean = to_jsonable(meta)
    for key in ("obs_dim", "num_actions", "layer_norm", "residual", "shared_head", "add_output_layer"):
        if not isinstance(meta_clean[key], (int, bool)):
            raise ValueError(f"metadata field {key!r} is not JSON-safe: {meta_clean[key]!r}")

    out = Path(out_path)
    if out.suffix.lower() == ".npz":
        npz_path = out
        if out.name.lower() == "policy.npz":
            meta_path = out.parent / "metadata.json"
        else:
            meta_path = out.with_name(out.name + ".metadata.json")
    else:
        out.mkdir(parents=True, exist_ok=True)
        npz_path = out / "policy.npz"
        meta_path = out / "metadata.json"

    result = contracts.write_policy_npz(npz_path, state, meta_clean)
    contracts.write_json_atomic(meta_path, result["metadata"])
    return {
        "path": str(npz_path),
        "policy_npz": str(npz_path),
        "metadata_path": str(meta_path),
        "bytes": result["bytes"],
        "sha256": result["sha256"],
        "metadata": result["metadata"],
    }


# ---------------------------------------------------------------------------
# Pseudo-label targets / loss
# ---------------------------------------------------------------------------
def normalize_pseudo_targets(
    probs: np.ndarray,
    top1: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Sanitize PSL1 pseudo-label rows into float32 probability targets.

    Rows with finite probabilities summing to > 0 are renormalized; otherwise
    the target falls back to the one-hot ``top1`` label. Returns
    ``(targets (N, 90), usable (N,), fallback_hard_rows)``.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != contracts.NUM_ACTIONS:
        raise ValueError(
            f"probs must have shape (N, {contracts.NUM_ACTIONS}), got {p.shape}"
        )
    n = p.shape[0]
    top1_arr = np.asarray(top1).reshape(-1)
    if top1_arr.shape != (n,):
        raise ValueError(f"top1 must have shape ({n},), got {top1_arr.shape}")
    if not np.issubdtype(top1_arr.dtype, np.integer):
        raise ValueError(f"top1 must be integer, got dtype {top1_arr.dtype}")
    top1_i = top1_arr.astype(np.int64, copy=False)
    top1_ok = (top1_i >= 0) & (top1_i < contracts.NUM_ACTIONS)

    finite = np.isfinite(p).all(axis=1)
    p_safe = np.where(np.isfinite(p), p, 0.0)
    p_safe = np.maximum(p_safe, 0.0)
    sums = p_safe.sum(axis=1)
    soft_ok = finite & np.isfinite(sums) & (sums > 0.0) & top1_ok
    targets = np.zeros((n, contracts.NUM_ACTIONS), dtype=np.float32)
    if np.any(soft_ok):
        targets[soft_ok] = p_safe[soft_ok] / sums[soft_ok, None]
    hard_ok = (~soft_ok) & top1_ok
    if np.any(hard_ok):
        targets[hard_ok, top1_i[hard_ok]] = 1.0
    usable = (soft_ok | hard_ok) & top1_ok
    if valid is not None:
        v = np.asarray(valid).reshape(-1)
        if v.shape != (n,):
            raise ValueError(f"valid must have shape ({n},), got {v.shape}")
        usable &= v != 0
    fallback = int(np.count_nonzero(hard_ok & top1_ok))
    return targets, usable, fallback


def soft_ce_per_row(
    logits: torch.Tensor,
    target: torch.Tensor | np.ndarray,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy against soft targets per row (float32 math)."""
    return _soft_ce_and_parts(logits, target, label_smoothing)[0]


def _soft_ce_and_parts(
    logits: torch.Tensor,
    target: torch.Tensor | np.ndarray,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits_f = logits.float()
    logp = torch.log_softmax(logits_f, dim=-1)
    t = torch.as_tensor(target, dtype=torch.float32, device=logits_f.device)
    if t.ndim != 2 or t.shape != logits_f.shape:
        raise ValueError(
            f"target shape {tuple(t.shape)} must match logits shape {tuple(logits_f.shape)}"
        )
    eps = float(label_smoothing)
    if eps > 0.0:
        t_sm = t * (1.0 - eps) + eps / float(logits_f.shape[-1])
        loss_row = -(t_sm * logp).sum(dim=-1)
    else:
        loss_row = -(t * logp).sum(dim=-1)
    ce_raw = -(t * logp).sum(dim=-1)
    return loss_row, ce_raw, logp


def weighted_bc_loss(
    logits: torch.Tensor,
    target: torch.Tensor | np.ndarray,
    weights: torch.Tensor | np.ndarray | None = None,
    *,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Sample-weighted soft cross-entropy loss (normalized by weight sum)."""
    ce, _, _ = _soft_ce_and_parts(logits, target, label_smoothing)
    if weights is None:
        return ce.mean()
    w = torch.as_tensor(weights, dtype=torch.float32, device=ce.device).reshape(-1)
    if w.shape != ce.shape:
        raise ValueError(f"weights shape {tuple(w.shape)} must match batch size {ce.shape[0]}")
    w = torch.where(torch.isfinite(w) & (w > 0.0), w, torch.zeros_like(w))
    denom = w.sum()
    if bool(denom.detach().cpu().item() <= 0.0):
        return (ce * 0.0).sum()
    return (ce * w).sum() / denom


# ---------------------------------------------------------------------------
# Evaluation metrics accumulator
# ---------------------------------------------------------------------------
def _safe_div(num: float, den: float) -> float:
    if den is None or not math.isfinite(den) or den <= 0.0:
        return 0.0
    value = float(num) / float(den)
    return value if math.isfinite(value) else 0.0


class MetricsAccumulator:
    """Streaming offline BC metrics: overall + per-category + distributions."""

    def __init__(
        self,
        *,
        num_actions: int = contracts.NUM_ACTIONS,
        num_categories: int = len(contracts.CATEGORY_NAMES),
        label_smoothing: float = 0.0,
        max_stat_samples: int = 200_000,
        top_n: int = 10,
    ) -> None:
        self.num_actions = int(num_actions)
        self.num_categories = int(num_categories)
        self.label_smoothing = float(label_smoothing)
        self.max_stat_samples = max(1, int(max_stat_samples))
        self.top_n = max(1, int(top_n))
        self.reset()

    def reset(self) -> None:
        self.total_rows = 0
        self.nonfinite_rows = 0
        self.weight_sum = 0.0
        self._metric_keys = ("ce", "loss", "nll", "correct1", "correct3")
        self.weighted = {k: 0.0 for k in self._metric_keys}
        self.unweighted = {k: 0.0 for k in self._metric_keys}
        self.cat_rows = np.zeros(self.num_categories, dtype=np.int64)
        self.cat_weight_sum = np.zeros(self.num_categories, dtype=np.float64)
        self.cat_weighted = {
            k: np.zeros(self.num_categories, dtype=np.float64) for k in self._metric_keys
        }
        self.cat_unweighted = {
            k: np.zeros(self.num_categories, dtype=np.float64) for k in self._metric_keys
        }
        self.pred_counts = np.zeros(self.num_actions, dtype=np.int64)
        self.pred_counts_weighted = np.zeros(self.num_actions, dtype=np.float64)
        self.label_counts = np.zeros(self.num_actions, dtype=np.int64)
        self.pred_prob_sum = np.zeros(self.num_actions, dtype=np.float64)
        self._stat_names = ("confidence", "entropy", "predicted_entropy")
        self._stats: dict[str, dict[str, Any]] = {
            name: {
                "count": 0,
                "sum": 0.0,
                "sumsq": 0.0,
                "min": math.inf,
                "max": -math.inf,
                "samples": [],
                "n_samples": 0,
            }
            for name in self._stat_names
        }

    def _add_stat(self, name: str, values: np.ndarray) -> None:
        vals = np.asarray(values, dtype=np.float64).reshape(-1)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return
        st = self._stats[name]
        st["count"] += int(vals.size)
        st["sum"] += float(vals.sum())
        st["sumsq"] += float(np.square(vals).sum())
        st["min"] = min(float(st["min"]), float(vals.min()))
        st["max"] = max(float(st["max"]), float(vals.max()))
        take = min(int(vals.size), self.max_stat_samples - int(st["n_samples"]))
        if take > 0:
            st["samples"].append(vals[:take].astype(np.float32))
            st["n_samples"] += take

    def update(
        self,
        logits: torch.Tensor | np.ndarray,
        target: torch.Tensor | np.ndarray,
        top1: torch.Tensor | np.ndarray,
        weights: torch.Tensor | np.ndarray | None = None,
        category_mask: torch.Tensor | np.ndarray | None = None,
        confidence: torch.Tensor | np.ndarray | None = None,
        entropy: torch.Tensor | np.ndarray | None = None,
        *,
        label_smoothing: float | None = None,
    ) -> None:
        if isinstance(logits, torch.Tensor):
            logits_t = logits.detach().to("cpu", dtype=torch.float32)
        else:
            logits_t = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
        if logits_t.ndim != 2 or int(logits_t.shape[1]) != self.num_actions:
            raise ValueError(
                f"logits must have shape (B, {self.num_actions}), got {tuple(logits_t.shape)}"
            )
        n = int(logits_t.shape[0])
        if n == 0:
            return
        if isinstance(target, torch.Tensor):
            target_t = target.detach().to("cpu", dtype=torch.float32)
        else:
            target_t = torch.as_tensor(np.asarray(target), dtype=torch.float32)
        if tuple(target_t.shape) != (n, self.num_actions):
            raise ValueError(
                f"target shape {tuple(target_t.shape)} must be ({n}, {self.num_actions})"
            )
        top1_t = torch.as_tensor(
            np.asarray(top1).reshape(-1) if not isinstance(top1, torch.Tensor) else top1.detach().cpu().reshape(-1),
            dtype=torch.long,
        )
        if tuple(top1_t.shape) != (n,):
            raise ValueError(f"top1 shape {tuple(top1_t.shape)} must be ({n},)")
        if weights is None:
            w_t = torch.ones((n,), dtype=torch.float32)
        elif isinstance(weights, torch.Tensor):
            w_t = weights.detach().to("cpu", dtype=torch.float32).reshape(-1)
        else:
            w_t = torch.as_tensor(np.asarray(weights), dtype=torch.float32).reshape(-1)
        if tuple(w_t.shape) != (n,):
            raise ValueError(f"weights shape {tuple(w_t.shape)} must be ({n},)")

        self.total_rows += n
        finite_mask = (
            torch.isfinite(logits_t).all(dim=1)
            & torch.isfinite(target_t).all(dim=1)
            & (top1_t >= 0)
            & (top1_t < self.num_actions)
            & torch.isfinite(w_t)
            & (w_t >= 0.0)
        )
        valid_n = int(finite_mask.sum().item())
        self.nonfinite_rows += n - valid_n
        if valid_n == 0:
            return

        sel = finite_mask
        logits_f = logits_t[sel]
        target_f = target_t[sel]
        top1_f = top1_t[sel]
        w_f = w_t[sel]
        eps = self.label_smoothing if label_smoothing is None else float(label_smoothing)

        with torch.no_grad():
            logp = torch.log_softmax(logits_f, dim=-1)
            probs = logp.exp()
            ce_raw = -(target_f * logp).sum(dim=-1)
            if eps > 0.0:
                t_sm = target_f * (1.0 - eps) + eps / float(self.num_actions)
                loss_row = -(t_sm * logp).sum(dim=-1)
            else:
                loss_row = ce_raw
            nll = -logp.gather(1, top1_f.unsqueeze(1)).squeeze(1)
            pred = logits_f.argmax(dim=-1)
            k = min(3, self.num_actions)
            topk = logits_f.topk(k, dim=-1).indices
            correct1 = (pred == top1_f).to(torch.float32)
            correct3 = (topk == top1_f.unsqueeze(1)).any(dim=-1).to(torch.float32)
            pred_entropy = -(probs * logp).sum(dim=-1)

            rows = {
                "ce": ce_raw,
                "loss": loss_row,
                "nll": nll,
                "correct1": correct1,
                "correct3": correct3,
            }
            w_sum = float(w_f.sum().item())
            self.weight_sum += w_sum
            for key, vals in rows.items():
                self.weighted[key] += float((vals * w_f).sum().item())
                self.unweighted[key] += float(vals.sum().item())

            pred_np = pred.numpy().astype(np.int64)
            top1_np = top1_f.numpy().astype(np.int64)
            w_np = w_f.numpy().astype(np.float64)
            np.add.at(self.pred_counts, pred_np, 1)
            np.add.at(self.pred_counts_weighted, pred_np, w_np)
            np.add.at(self.label_counts, top1_np, 1)
            self.pred_prob_sum += probs.sum(dim=0).numpy().astype(np.float64)

            # Per-category metrics (category mask per row).
            cat_sel_np: np.ndarray | None = None
            if category_mask is not None:
                if isinstance(category_mask, torch.Tensor):
                    cat_all = category_mask.detach().cpu().numpy().reshape(-1)
                else:
                    cat_all = np.asarray(category_mask).reshape(-1)
                if cat_all.shape != (n,):
                    raise ValueError(
                        f"category_mask shape {cat_all.shape} must be ({n},)"
                    )
                cat_sel_np = cat_all[sel.numpy()].astype(np.uint64, copy=False)
                for kcat in range(self.num_categories):
                    hit = ((cat_sel_np >> np.uint64(kcat)) & np.uint64(1)).astype(bool)
                    count_k = int(hit.sum())
                    if count_k == 0:
                        continue
                    hit_t = torch.from_numpy(hit)
                    w_k = w_f[hit_t]
                    self.cat_rows[kcat] += count_k
                    self.cat_weight_sum[kcat] += float(w_k.sum().item())
                    for key, vals in rows.items():
                        vk = vals[hit_t]
                        self.cat_weighted[key][kcat] += float((vk * w_k).sum().item())
                        self.cat_unweighted[key][kcat] += float(vk.sum().item())

            # Confidence / entropy stats.
            pred_ent_np = pred_entropy.numpy().astype(np.float64)
            self._add_stat("predicted_entropy", pred_ent_np)
            if confidence is not None:
                conf_np = (
                    confidence.detach().cpu().numpy()
                    if isinstance(confidence, torch.Tensor)
                    else np.asarray(confidence)
                ).reshape(-1)
                if conf_np.shape != (n,):
                    raise ValueError(f"confidence shape {conf_np.shape} must be ({n},)")
                self._add_stat("confidence", conf_np[sel.numpy()])
            if entropy is not None:
                ent_np = (
                    entropy.detach().cpu().numpy()
                    if isinstance(entropy, torch.Tensor)
                    else np.asarray(entropy)
                ).reshape(-1)
                if ent_np.shape != (n,):
                    raise ValueError(f"entropy shape {ent_np.shape} must be ({n},)")
                self._add_stat("entropy", ent_np[sel.numpy()])

    def _stat_finalize(self, name: str) -> dict[str, Any]:
        st = self._stats[name]
        count = int(st["count"])
        if count <= 0:
            return {
                "n": 0,
                "mean": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "median": 0.0,
                "p10": 0.0,
                "p90": 0.0,
                "quantile_sample_n": 0,
            }
        mean = float(st["sum"]) / count
        var = max(float(st["sumsq"]) / count - mean * mean, 0.0)
        std = math.sqrt(var)
        if st["samples"]:
            arr = np.concatenate(st["samples"]).astype(np.float64)
            median = float(np.median(arr))
            p10 = float(np.percentile(arr, 10))
            p90 = float(np.percentile(arr, 90))
            n_samp = int(arr.size)
        else:
            median = p10 = p90 = 0.0
            n_samp = 0
        return {
            "n": count,
            "mean": mean,
            "std": std,
            "min": float(st["min"]) if math.isfinite(float(st["min"])) else 0.0,
            "max": float(st["max"]) if math.isfinite(float(st["max"])) else 0.0,
            "median": median,
            "p10": p10,
            "p90": p90,
            "quantile_sample_n": n_samp,
        }

    @staticmethod
    def _bucket(values: Mapping[str, float], denom: float) -> dict[str, float]:
        return {
            "accuracy": _safe_div(values["correct1"], denom),
            "top1_accuracy": _safe_div(values["correct1"], denom),
            "top3_accuracy": _safe_div(values["correct3"], denom),
            "ce": _safe_div(values["ce"], denom),
            "nll": _safe_div(values["nll"], denom),
            "loss": _safe_div(values["loss"], denom),
        }

    def finalize(self) -> dict[str, Any]:
        valid_rows = int(self.total_rows - self.nonfinite_rows)
        wden = float(self.weight_sum)
        weighted = self._bucket(self.weighted, wden)
        weighted["rows"] = valid_rows
        weighted["weight_sum"] = wden
        unweighted = self._bucket(self.unweighted, float(valid_rows))
        unweighted["rows"] = valid_rows
        unweighted["weight_sum"] = wden
        primary_source = weighted if wden > 0.0 else unweighted

        per_category: dict[str, Any] = {}
        for idx, name in enumerate(contracts.CATEGORY_NAMES[: self.num_categories]):
            rows = int(self.cat_rows[idx])
            wsum = float(self.cat_weight_sum[idx])
            if rows > 0:
                wcat = {
                    k: float(self.cat_weighted[k][idx]) for k in self._metric_keys
                }
                ucat = {
                    k: float(self.cat_unweighted[k][idx]) for k in self._metric_keys
                }
                cat_weighted = self._bucket(wcat, wsum)
                cat_unweighted = self._bucket(ucat, float(rows))
                src = cat_weighted if wsum > 0.0 else cat_unweighted
            else:
                wsum = 0.0
                cat_weighted = self._bucket({k: 0.0 for k in self._metric_keys}, 0.0)
                cat_unweighted = self._bucket({k: 0.0 for k in self._metric_keys}, 0.0)
                src = cat_unweighted
            entry = {
                "rows": rows,
                "fraction": _safe_div(float(rows), float(valid_rows)),
                "weight_sum": wsum,
                "accuracy": src["accuracy"],
                "top1_accuracy": src["top1_accuracy"],
                "top3_accuracy": src["top3_accuracy"],
                "ce": src["ce"],
                "nll": src["nll"],
                "loss": src["loss"],
                "accuracy_unweighted": cat_unweighted["accuracy"],
                "ce_unweighted": cat_unweighted["ce"],
                "top3_accuracy_unweighted": cat_unweighted["top3_accuracy"],
                "accuracy_weighted": cat_weighted["accuracy"],
                "ce_weighted": cat_weighted["ce"],
                "top3_accuracy_weighted": cat_weighted["top3_accuracy"],
                "weighted": cat_weighted,
                "unweighted": cat_unweighted,
            }
            per_category[name] = entry

        pred_fracs = [
            _safe_div(float(self.pred_counts[i]), float(valid_rows))
            for i in range(self.num_actions)
        ]
        pred_w_fracs = [
            _safe_div(float(self.pred_counts_weighted[i]), wden)
            for i in range(self.num_actions)
        ]
        pred_mean_prob = [
            _safe_div(float(self.pred_prob_sum[i]), float(valid_rows))
            for i in range(self.num_actions)
        ]
        top_actions_order = sorted(
            range(self.num_actions), key=lambda a: (-int(self.pred_counts[a]), a)
        )[: self.top_n]
        pred_top = [
            {
                "action": int(a),
                "count": int(self.pred_counts[a]),
                "fraction": pred_fracs[a],
                "weighted_fraction": pred_w_fracs[a],
                "mean_prob": pred_mean_prob[a],
            }
            for a in top_actions_order
        ]
        label_order = sorted(
            range(self.num_actions), key=lambda a: (-int(self.label_counts[a]), a)
        )[: self.top_n]
        label_top = [
            {
                "action": int(a),
                "count": int(self.label_counts[a]),
                "fraction": _safe_div(float(self.label_counts[a]), float(valid_rows)),
            }
            for a in label_order
        ]

        metrics: dict[str, Any] = {
            "num_rows": int(self.total_rows),
            "valid_rows": valid_rows,
            "nonfinite_rows": int(self.nonfinite_rows),
            "weight_sum": wden,
            "accuracy": primary_source["accuracy"],
            "top1_accuracy": primary_source["top1_accuracy"],
            "top3_accuracy": primary_source["top3_accuracy"],
            "ce": primary_source["ce"],
            "nll": primary_source["nll"],
            "loss": primary_source["loss"],
            "weighted": weighted,
            "unweighted": unweighted,
            "per_category": per_category,
            "predicted_action_histogram": [int(v) for v in self.pred_counts.tolist()],
            "predicted_action_fraction": pred_fracs,
            "predicted_action_weighted_fraction": pred_w_fracs,
            "predicted_action_mean_prob": pred_mean_prob,
            "predicted_action_top": pred_top,
            "label_action_histogram": [int(v) for v in self.label_counts.tolist()],
            "label_action_top": label_top,
            "confidence_stats": self._stat_finalize("confidence"),
            "entropy_stats": self._stat_finalize("entropy"),
            "predicted_entropy_stats": self._stat_finalize("predicted_entropy"),
            "label_smoothing": float(self.label_smoothing),
        }
        metrics["finite"] = bool(
            metrics["nonfinite_rows"] == 0 and all_numeric_finite(metrics)
        )
        return metrics


# ---------------------------------------------------------------------------
# Dataset pairing, splitting and row selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ShardPair:
    index: int
    rld1_path: Path
    psl1_path: Path
    rld1_entry: dict[str, Any] = field(default_factory=dict)
    psl1_entry: dict[str, Any] = field(default_factory=dict)


@dataclass
class SplitRows:
    obs: np.ndarray | None = None
    targets: np.ndarray | None = None
    top1: np.ndarray | None = None
    weights: np.ndarray | None = None
    category_mask: np.ndarray | None = None
    confidence: np.ndarray | None = None
    entropy: np.ndarray | None = None
    selected_rows: int = 0
    available_rows: int = 0
    fallback_hard_rows: int = 0

    def __len__(self) -> int:
        if self.top1 is None:
            return int(self.selected_rows)
        return int(self.top1.shape[0])


def _manifest_shard_entries(
    root: Path, manifest: Mapping[str, Any], role: str
) -> list[dict[str, Any]]:
    entries = manifest.get("shards")
    if not isinstance(entries, list) or len(entries) == 0:
        raise ValueError(f"{root / 'manifest.json'}: manifest has no non-empty 'shards' list")
    out: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        if isinstance(entry, str):
            rel = entry
            meta: dict[str, Any] = {}
        elif isinstance(entry, Mapping):
            rel = entry.get("file", entry.get("path"))
            meta = dict(entry)
        else:
            raise ValueError(f"{role} shard entry {i} must be object or string")
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"{role} shard entry {i} missing 'file'")
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"{role} shard file not found: {path}")
        out.append({"file": rel, "path": path, "entry": meta})
    return out


def discover_shard_pairs(
    dataset_dir: str | Path, psl_dir: str | Path
) -> tuple[list[ShardPair], dict[str, Any], dict[str, Any]]:
    """Pair RLD1 and PSL1 shards strictly by manifest ``shards`` order."""
    ds_root = Path(dataset_dir)
    psl_root = Path(psl_dir)
    ds_manifest_path = ds_root / "manifest.json"
    psl_manifest_path = psl_root / "manifest.json"
    if not ds_manifest_path.is_file():
        raise FileNotFoundError(f"RLD1 dataset manifest not found: {ds_manifest_path}")
    if not psl_manifest_path.is_file():
        raise FileNotFoundError(f"PSL1 manifest not found: {psl_manifest_path}")
    ds_manifest = contracts.read_json(ds_manifest_path)
    psl_manifest = contracts.read_json(psl_manifest_path)
    if not isinstance(ds_manifest, Mapping) or not isinstance(psl_manifest, Mapping):
        raise ValueError("dataset/PSL manifest must be JSON objects")
    ds_entries = _manifest_shard_entries(ds_root, ds_manifest, "RLD1")
    psl_entries = _manifest_shard_entries(psl_root, psl_manifest, "PSL1")
    if len(ds_entries) != len(psl_entries):
        raise ValueError(
            f"RLD1/PSL1 shard count mismatch: dataset has {len(ds_entries)} shard(s), "
            f"PSL has {len(psl_entries)}"
        )
    pairs: list[ShardPair] = []
    for i, (de, pe) in enumerate(zip(ds_entries, psl_entries)):
        pairs.append(
            ShardPair(
                index=i,
                rld1_path=de["path"],
                psl1_path=pe["path"],
                rld1_entry=de["entry"],
                psl1_entry=pe["entry"],
            )
        )
    return pairs, ds_manifest, psl_manifest


def fingerprint_dataset(root: str | Path, role: str = "rld1") -> dict[str, Any]:
    """Return manifest + per-shard sha256 provenance for reports/manifests."""
    base = Path(root)
    manifest_path = base / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{role} manifest not found: {manifest_path}")
    manifest = contracts.read_json(manifest_path)
    entries = _manifest_shard_entries(base, manifest, role)
    shards: list[dict[str, Any]] = []
    for entry in entries:
        path: Path = entry["path"]
        meta = entry["entry"]
        sha = meta.get("sha256")
        if isinstance(sha, str) and len(sha) == 64:
            sha_val = sha
            source = "manifest"
        else:
            sha_val = contracts.sha256_file(path)
            source = "computed"
        shards.append(
            {
                "file": entry["file"],
                "path": str(path.resolve()),
                "bytes": int(path.stat().st_size),
                "sha256": sha_val,
                "sha256_source": source,
            }
        )
    return {
        "role": role,
        "path": str(base.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": contracts.sha256_file(manifest_path),
        "shards": shards,
    }


def split_state_range(
    episode_offsets: np.ndarray, split: str, val_fraction: float
) -> tuple[int, int, np.ndarray]:
    """Deterministic split: validation = last ``val_fraction`` episodes per shard.

    ``n_val = max(1, round(E * val_fraction))`` capped at ``E - 1`` when
    ``val_fraction > 0`` and ``E >= 2`` (keeps at least one training episode).
    Returns ``(state_start, state_end, local_episode_offsets)``.
    """
    offsets = np.asarray(episode_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 1 or int(offsets[0]) != 0:
        raise ValueError("episode_offsets must be a 1-D array starting at 0")
    if np.any(np.diff(offsets) < 0):
        raise ValueError("episode_offsets must be non-decreasing")
    vf = float(val_fraction)
    if not math.isfinite(vf) or vf < 0.0 or vf >= 1.0:
        raise ValueError(f"val_fraction must be finite in [0, 1), got {val_fraction!r}")
    n_ep = int(offsets.size - 1)
    key = str(split).strip().lower()
    if key not in ("train", "val", "all"):
        raise ValueError(f"split must be one of train/val/all, got {split!r}")
    if key == "all":
        ep_start, ep_end = 0, n_ep
    else:
        if vf > 0.0 and n_ep >= 2:
            n_val = int(round(n_ep * vf))
            if n_val == 0:
                n_val = 1
            n_val = min(n_val, n_ep - 1)
        else:
            n_val = 0
        train_end = n_ep - n_val
        if key == "train":
            ep_start, ep_end = 0, train_end
        else:
            ep_start, ep_end = train_end, n_ep
    s0 = int(offsets[ep_start])
    s1 = int(offsets[ep_end])
    local_offsets = (offsets[ep_start : ep_end + 1] - s0).astype(np.int64)
    return s0, s1, local_offsets


def compute_bc_state_weights(
    sample_weight_base: np.ndarray,
    category_mask: np.ndarray,
    phase: np.ndarray,
    oversample: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Per-state training/eval weight combining RLD1 base weight and oversample.

    RLD1 ``sample_weight_base`` is expected to carry the dataset's materialized
    category weights (``contracts.compute_sample_weights`` with
    ``DEFAULT_OVERSAMPLE``).  BC applies the configured ``oversample`` map
    relative to ``DEFAULT_OVERSAMPLE`` (so the default config is a no-op and
    custom maps retune category weighting without rewriting shards).  If the
    dataset weights look unmaterialized (all active states exactly 1.0 while a
    category is hit), the configured category factors are applied directly.
    Inactive phases always get weight 0.
    """
    base = np.asarray(sample_weight_base, dtype=np.float64).reshape(-1)
    masks = np.asarray(category_mask, dtype=np.uint16).reshape(-1)
    phases = np.asarray(phase, dtype=np.uint8).reshape(-1)
    if not (base.shape == masks.shape == phases.shape):
        raise ValueError("sample_weight_base, category_mask and phase shapes must match")
    active = phases == contracts.PHASE_ACTIVE
    base = np.where(np.isfinite(base), np.maximum(base, 0.0), 0.0)
    if oversample is None:
        return np.where(active, base, 0.0).astype(np.float32)

    cfg_over = dict(contracts.DEFAULT_OVERSAMPLE)
    for name, factor in oversample.items():
        if str(name) not in contracts.CATEGORY_NAMES:
            raise ValueError(f"Unknown oversample category {name!r}")
        cfg_over[str(name)] = float(factor)
    cat_cfg = np.ones_like(base)
    cat_def = np.ones_like(base)
    for name in contracts.CATEGORY_NAMES:
        hit = (masks & np.uint16(contracts.CATEGORY_BITS[name])) != 0
        if np.any(hit):
            cat_cfg = np.where(
                hit, np.maximum(cat_cfg, float(cfg_over[name])), cat_cfg
            )
            cat_def = np.where(
                hit,
                np.maximum(cat_def, float(contracts.DEFAULT_OVERSAMPLE[name])),
                cat_def,
            )
    active_vals = base[active]
    unmaterialized = bool(
        active_vals.size > 0
        and np.allclose(active_vals, 1.0, rtol=0.0, atol=1e-6)
        and np.any(cat_def[active] > 1.0)
    )
    if unmaterialized:
        weights = np.where(active, base * cat_cfg, 0.0)
    else:
        ratio = np.where(cat_def > 0.0, cat_cfg / np.maximum(cat_def, 1e-12), 1.0)
        weights = np.where(active, base * ratio, 0.0)
    weights = np.where(np.isfinite(weights), np.maximum(weights, 0.0), 0.0)
    return weights.astype(np.float32)


def _load_shard_pair(pair: ShardPair) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], int]:
    rld, rld_meta = contracts.load_rld1(pair.rld1_path)
    psl, psl_meta = contracts.load_psl1(pair.psl1_path)
    cars = int(rld_meta.get("cars_per_env", 0))
    if cars <= 0:
        raise ValueError(f"{pair.rld1_path}: missing cars_per_env")
    m = int(rld["states"].shape[0])
    m_psl = int(psl["probs"].shape[0])
    if m_psl != m * cars:
        raise ValueError(
            f"{pair.psl1_path}: expected {m * cars} rows for {m} states x {cars} cars, "
            f"got {m_psl}"
        )
    if "cars_per_env" in psl_meta and int(psl_meta["cars_per_env"]) != cars:
        raise ValueError(
            f"{pair.psl1_path}: cars_per_env={psl_meta['cars_per_env']} does not match "
            f"RLD1 cars_per_env={cars}"
        )
    # Alignment is by manifest order; row count (M * C) is the authoritative check.
    return rld, rld_meta, psl, psl_meta, cars


def _process_split(
    rld: Mapping[str, np.ndarray],
    psl: Mapping[str, np.ndarray],
    cars: int,
    *,
    split: str,
    val_fraction: float,
    min_confidence: float,
    oversample: Mapping[str, float] | None,
    max_samples: int | None,
    build_obs: bool,
) -> SplitRows:
    obs_dim = contracts.obs_dim_for_cars(cars)
    s0, s1, local_offsets = split_state_range(rld["episode_offsets"], split, val_fraction)
    m = s1 - s0
    if m <= 0:
        if not build_obs:
            return SplitRows(selected_rows=0, available_rows=0)
        empty = {
            "obs": np.zeros((0, obs_dim), dtype=np.float32),
            "targets": np.zeros((0, contracts.NUM_ACTIONS), dtype=np.float32),
            "top1": np.zeros((0,), dtype=np.int64),
            "weights": np.zeros((0,), dtype=np.float32),
            "category_mask": np.zeros((0,), dtype=np.uint16),
            "confidence": np.zeros((0,), dtype=np.float32),
            "entropy": np.zeros((0,), dtype=np.float32),
        }
        return SplitRows(**empty, selected_rows=0, available_rows=0)

    states = rld["states"][s0:s1]
    time_s = rld["time_s"][s0:s1]
    phase = rld["phase"][s0:s1]
    cat = rld["category_mask"][s0:s1]
    wbase = rld["sample_weight_base"][s0:s1]
    psl_slice = slice(s0 * cars, s1 * cars)
    probs = psl["probs"][psl_slice]
    top1_flat = psl["top1"][psl_slice]
    confidence = psl["confidence"][psl_slice]
    entropy = psl["entropy"][psl_slice]
    valid_flat = psl["valid"][psl_slice]

    state_ok = np.isfinite(states).all(axis=1)
    weights_state = compute_bc_state_weights(wbase, cat, phase, oversample)
    active_rows = np.repeat(phase == contracts.PHASE_ACTIVE, cars)
    top1_i = top1_flat.astype(np.int64, copy=False)
    valid_rows = (valid_flat != 0) & (top1_i >= 0) & (top1_i < contracts.NUM_ACTIONS)
    state_ok_rows = np.repeat(state_ok, cars)
    conf_ok = np.isfinite(confidence) & (confidence >= float(min_confidence))
    weights_rows = np.repeat(weights_state, cars)
    if str(split).strip().lower() == "train":
        weight_ok = np.isfinite(weights_rows) & (weights_rows > 0.0)
    else:
        weight_ok = np.isfinite(weights_rows) & (weights_rows >= 0.0)
    row_mask = active_rows & valid_rows & state_ok_rows & conf_ok & weight_ok
    idx = np.flatnonzero(row_mask)
    available = int(idx.size)
    if max_samples is not None:
        idx = idx[: max(0, int(max_samples))]
    selected = int(idx.size)

    if not build_obs:
        return SplitRows(selected_rows=selected, available_rows=available)

    if selected == 0:
        empty = {
            "obs": np.zeros((0, obs_dim), dtype=np.float32),
            "targets": np.zeros((0, contracts.NUM_ACTIONS), dtype=np.float32),
            "top1": np.zeros((0,), dtype=np.int64),
            "weights": np.zeros((0,), dtype=np.float32),
            "category_mask": np.zeros((0,), dtype=np.uint16),
            "confidence": np.zeros((0,), dtype=np.float32),
            "entropy": np.zeros((0,), dtype=np.float32),
        }
        return SplitRows(**empty, selected_rows=0, available_rows=available)

    states_clean = states
    if not bool(np.all(state_ok)):
        states_clean = states.copy()
        states_clean[~state_ok] = 0.0
    top1_2d = top1_i.reshape(m, cars)
    valid_2d = ((valid_flat != 0).reshape(m, cars)) & (phase[:, None] == contracts.PHASE_ACTIVE)
    obs_all = build_replay_obs(
        states_clean,
        local_offsets,
        prev_action_idx=top1_2d,
        prev_action_valid=valid_2d,
        time_s=time_s,
    )
    if obs_all.shape[1] != obs_dim:
        raise AssertionError(f"obs_dim mismatch: {obs_all.shape[1]} != {obs_dim}")
    obs_rows = obs_all[idx]
    finite_obs = np.isfinite(obs_rows).all(axis=1)
    if not bool(np.all(finite_obs)):
        idx = idx[finite_obs]
        obs_rows = obs_rows[finite_obs]
    if idx.size == 0:
        empty = {
            "obs": np.zeros((0, obs_dim), dtype=np.float32),
            "targets": np.zeros((0, contracts.NUM_ACTIONS), dtype=np.float32),
            "top1": np.zeros((0,), dtype=np.int64),
            "weights": np.zeros((0,), dtype=np.float32),
            "category_mask": np.zeros((0,), dtype=np.uint16),
            "confidence": np.zeros((0,), dtype=np.float32),
            "entropy": np.zeros((0,), dtype=np.float32),
        }
        return SplitRows(**empty, selected_rows=0, available_rows=available)

    top1_rows = top1_i[idx]
    targets_rows, usable, fallback = normalize_pseudo_targets(
        probs[idx], top1_rows, valid=None
    )
    if not bool(np.all(usable)):
        keep = usable
        idx = idx[keep]
        obs_rows = obs_rows[keep]
        targets_rows = targets_rows[keep]
        top1_rows = top1_rows[keep]
    selected = int(idx.size)
    if selected == 0:
        empty = {
            "obs": np.zeros((0, obs_dim), dtype=np.float32),
            "targets": np.zeros((0, contracts.NUM_ACTIONS), dtype=np.float32),
            "top1": np.zeros((0,), dtype=np.int64),
            "weights": np.zeros((0,), dtype=np.float32),
            "category_mask": np.zeros((0,), dtype=np.uint16),
            "confidence": np.zeros((0,), dtype=np.float32),
            "entropy": np.zeros((0,), dtype=np.float32),
        }
        return SplitRows(**empty, selected_rows=0, available_rows=available)
    return SplitRows(
        obs=np.ascontiguousarray(obs_rows, dtype=np.float32),
        targets=np.ascontiguousarray(targets_rows, dtype=np.float32),
        top1=top1_rows.astype(np.int64),
        weights=weights_rows[idx].astype(np.float32),
        category_mask=np.repeat(cat, cars)[idx].astype(np.uint16),
        confidence=confidence[idx].astype(np.float32),
        entropy=entropy[idx].astype(np.float32),
        selected_rows=selected,
        available_rows=available,
        fallback_hard_rows=fallback,
    )


def load_split(
    pair: ShardPair,
    split: str,
    *,
    val_fraction: float,
    cars_per_env: int,
    min_confidence: float = 0.0,
    oversample: Mapping[str, float] | None = None,
    max_samples: int | None = None,
) -> SplitRows:
    """Load one shard and materialize obs/targets/weights for ``split``."""
    rld, rld_meta, psl, psl_meta, cars = _load_shard_pair(pair)
    if int(cars_per_env) != cars:
        raise ValueError(
            f"{pair.rld1_path}: cars_per_env={cars} does not match expected {cars_per_env}"
        )
    return _process_split(
        rld,
        psl,
        cars,
        split=split,
        val_fraction=val_fraction,
        min_confidence=min_confidence,
        oversample=oversample,
        max_samples=max_samples,
        build_obs=True,
    )


def count_shard_rows(
    pair: ShardPair,
    *,
    val_fraction: float,
    cars_per_env: int,
    train_min_confidence: float = 0.0,
    oversample: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Count valid active train/val rows of one shard without building obs."""
    rld, rld_meta, psl, psl_meta, cars = _load_shard_pair(pair)
    if int(cars_per_env) != cars:
        raise ValueError(
            f"{pair.rld1_path}: cars_per_env={cars} does not match expected {cars_per_env}"
        )
    train = _process_split(
        rld,
        psl,
        cars,
        split="train",
        val_fraction=val_fraction,
        min_confidence=train_min_confidence,
        oversample=oversample,
        max_samples=None,
        build_obs=False,
    )
    val = _process_split(
        rld,
        psl,
        cars,
        split="val",
        val_fraction=val_fraction,
        min_confidence=0.0,
        oversample=oversample,
        max_samples=None,
        build_obs=False,
    )
    return {
        "train": int(train.selected_rows),
        "val": int(val.selected_rows),
    }


# ---------------------------------------------------------------------------
# Deterministic weighted batch iteration / evaluation
# ---------------------------------------------------------------------------
def _shard_sample_indices(
    weights: np.ndarray, *, seed: int, epoch: int, shard_index: int
) -> np.ndarray:
    n = int(weights.shape[0])
    if n <= 0:
        return np.empty((0,), dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    total = float(w.sum())
    if total <= 0.0:
        return np.empty((0,), dtype=np.int64)
    uniform = bool(np.allclose(w, w[0], rtol=0.0, atol=1e-12))
    tag = 0x1A2B3C4D if uniform else 0x5E6F7A8B
    ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF, int(shard_index) & 0xFFFFFFFF, tag])
    seed32 = int(ss.generate_state(1, dtype=np.uint32)[0])
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed32)
    if uniform:
        return torch.randperm(n, generator=gen).numpy().astype(np.int64)
    probs = torch.from_numpy((w / total).astype(np.float32))
    return torch.multinomial(probs, n, replacement=True, generator=gen).numpy().astype(np.int64)


def _split_tensors(split: SplitRows) -> dict[str, torch.Tensor]:
    if split.obs is None or split.targets is None or len(split) == 0:
        raise ValueError("split has no materialized rows")
    return {
        "obs": torch.from_numpy(split.obs),
        "targets": torch.from_numpy(split.targets),
        "top1": torch.from_numpy(split.top1),
        "weights": torch.from_numpy(split.weights),
        "category_mask": torch.from_numpy(split.category_mask.astype(np.int64)),
        "confidence": torch.from_numpy(split.confidence),
        "entropy": torch.from_numpy(split.entropy),
    }


def iter_train_batches(
    pairs: Sequence[ShardPair],
    *,
    epoch: int,
    seed: int,
    val_fraction: float,
    cars_per_env: int,
    obs_dim: int,
    oversample: Mapping[str, float] | None,
    batch_size: int,
    max_samples: int | None = None,
    min_confidence: float = 0.0,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield CPU tensors batches from weighted-resampled train shards.

    Shard order and per-shard weighted draws are deterministic functions of
    ``(seed, epoch, shard_index)``.  Batches are allowed to mix rows across
    shard boundaries via a carry buffer; the final partial batch is emitted.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(cars_per_env) != cars_per_env:
        raise ValueError("cars_per_env must be an integer")
    batch_size = int(batch_size)
    ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, int(epoch) & 0xFFFFFFFF, 0x9E3779B9])
    order = np.random.default_rng(ss).permutation(len(pairs))
    remaining = None if max_samples is None else int(max_samples)
    carry: dict[str, torch.Tensor] | None = None

    for shard_pos in order:
        if remaining is not None and remaining <= 0:
            break
        pair = pairs[int(shard_pos)]
        split = load_split(
            pair,
            "train",
            val_fraction=val_fraction,
            cars_per_env=cars_per_env,
            min_confidence=min_confidence,
            oversample=oversample,
            max_samples=remaining,
        )
        n = len(split)
        if n <= 0:
            continue
        if int(split.obs.shape[1]) != int(obs_dim):
            raise ValueError(
                f"obs_dim mismatch in {pair.rld1_path}: {split.obs.shape[1]} != {obs_dim}"
            )
        if remaining is not None:
            remaining -= n
        indices = _shard_sample_indices(
            split.weights, seed=seed, epoch=epoch, shard_index=pair.index
        )
        tensors = _split_tensors(split)
        for start in range(0, int(indices.shape[0]), batch_size):
            idx_t = torch.from_numpy(indices[start : start + batch_size])
            chunk = {k: v.index_select(0, idx_t) for k, v in tensors.items()}
            if carry is None:
                if int(chunk["obs"].shape[0]) == batch_size:
                    yield chunk
                else:
                    carry = chunk
                continue
            merged = {
                k: torch.cat([carry[k], chunk[k]], dim=0) for k in chunk.keys()
            }
            total = int(merged["obs"].shape[0])
            offset = 0
            while total - offset >= batch_size:
                yield {k: v[offset : offset + batch_size] for k, v in merged.items()}
                offset += batch_size
            if offset < total:
                carry = {k: v[offset:] for k, v in merged.items()}
            else:
                carry = None
        del tensors
    if carry is not None and int(carry["obs"].shape[0]) > 0:
        yield carry


def iter_split_batches(
    split: SplitRows, batch_size: int
) -> Iterator[dict[str, torch.Tensor]]:
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = len(split)
    if n <= 0:
        return
    tensors = _split_tensors(split)
    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        yield {k: v[start:end] for k, v in tensors.items()}


def evaluate_model_on_split(
    model: nn.Module,
    pairs: Sequence[ShardPair],
    *,
    split: str,
    val_fraction: float,
    obs_dim: int,
    cars_per_env: int,
    device: torch.device,
    batch_size: int = 1024,
    oversample: Mapping[str, float] | None = None,
    max_samples: int | None = None,
    min_confidence: float = 0.0,
    label_smoothing: float = 0.0,
    top_n: int = 10,
    max_stat_samples: int = 200_000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate ``model`` over valid rows of ``split`` across all shard pairs."""
    model.eval()
    acc = MetricsAccumulator(
        label_smoothing=label_smoothing, max_stat_samples=max_stat_samples, top_n=top_n
    )
    remaining = None if max_samples is None else int(max_samples)
    shard_rows: list[dict[str, Any]] = []
    total_available = 0
    total_fallback = 0
    with torch.no_grad():
        for pair in pairs:
            if remaining is not None and remaining <= 0:
                break
            split_data = load_split(
                pair,
                split,
                val_fraction=val_fraction,
                cars_per_env=cars_per_env,
                min_confidence=min_confidence,
                oversample=oversample,
                max_samples=remaining,
            )
            n = len(split_data)
            total_available += int(split_data.available_rows)
            total_fallback += int(split_data.fallback_hard_rows)
            shard_rows.append(
                {
                    "shard_index": int(pair.index),
                    "rld1": str(pair.rld1_path),
                    "psl1": str(pair.psl1_path),
                    "rows": n,
                    "available_rows": int(split_data.available_rows),
                }
            )
            if n <= 0:
                continue
            if split_data.obs is not None and int(split_data.obs.shape[1]) != int(obs_dim):
                raise ValueError(
                    f"obs_dim mismatch in {pair.rld1_path}: "
                    f"{split_data.obs.shape[1]} != {obs_dim}"
                )
            if remaining is not None:
                remaining -= n
            for batch in iter_split_batches(split_data, batch_size):
                obs = batch["obs"].to(device)
                logits = model(obs)
                acc.update(
                    logits,
                    batch["targets"],
                    batch["top1"],
                    batch["weights"],
                    batch["category_mask"],
                    batch["confidence"],
                    batch["entropy"],
                    label_smoothing=label_smoothing,
                )
    metrics = acc.finalize()
    info = {
        "split": str(split),
        "rows_evaluated": int(metrics["valid_rows"]),
        "rows_nonfinite": int(metrics["nonfinite_rows"]),
        "rows_available": int(total_available),
        "fallback_hard_rows": int(total_fallback),
        "max_samples": max_samples,
        "batch_size": int(batch_size),
        "shards": shard_rows,
    }
    return metrics, info


__all__ = [
    "ACTIVATIONS",
    "AMP_MODES",
    "DEFAULT_BC_CONFIG",
    "DEFAULT_EVAL_CONFIG",
    "INIT_MODES",
    "LR_SCHEDULES",
    "OPTIMIZERS",
    "BCPolicy",
    "MetricsAccumulator",
    "ResidualBlock",
    "ShardPair",
    "SplitRows",
    "all_numeric_finite",
    "compute_bc_state_weights",
    "count_shard_rows",
    "discover_shard_pairs",
    "evaluate_model_on_split",
    "export_bc_npz",
    "fingerprint_dataset",
    "iter_split_batches",
    "iter_train_batches",
    "load_from_policy_npz",
    "load_split",
    "make_activation",
    "normalize_activation",
    "normalize_pseudo_targets",
    "policy_from_exported_state",
    "recursive_nonfinite_paths",
    "soft_ce_per_row",
    "split_state_range",
    "to_jsonable",
    "validate_bc_config",
    "validate_policy_architecture",
    "weighted_bc_loss",
]
