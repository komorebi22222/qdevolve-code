"""Utilities shared by adversarial benchmark evaluators."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from typing import Any, Dict, Optional

import numpy as np
import torch


def load_module_from_path(module_path: str, module_prefix: str) -> Any:
    """Load a Python module from an explicit filesystem path."""
    abs_path = os.path.abspath(module_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Module path does not exist: {abs_path}")

    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:12]
    module_name = f"{module_prefix}_{digest}_{os.getpid()}"
    spec = importlib.util.spec_from_file_location(module_name, abs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {abs_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_program_path(
    *,
    config: Optional[Dict[str, Any]],
    config_key: str,
    env_var: str,
    default_path: str,
) -> str:
    """Resolve a program path from config, env var, or a default fallback."""
    if config and config.get(config_key):
        return os.path.abspath(str(config[config_key]))

    env_value = os.environ.get(env_var)
    if env_value:
        return os.path.abspath(env_value)

    return os.path.abspath(default_path)


def has_external_program_override(
    *,
    config: Optional[Dict[str, Any]],
    config_key: str,
    env_var: str,
) -> bool:
    """Return whether a controller override was explicitly provided."""
    if config and config.get(config_key):
        return True
    return bool(os.environ.get(env_var))


def validate_actions(actions: np.ndarray, num_agents: int) -> np.ndarray:
    """Validate controller outputs and coerce them to float64 numpy arrays."""
    if not isinstance(actions, np.ndarray):
        actions = np.array(actions, dtype=np.float64)

    if actions.shape != (num_agents, 2):
        raise ValueError(f"Invalid action shape {actions.shape}, expected {(num_agents, 2)}")

    if not np.all(np.isfinite(actions)):
        raise ValueError("Actions contain NaN or Inf")

    return actions.astype(np.float64, copy=False)


def obs_to_numpy(obs: Any) -> np.ndarray:
    """Convert VMAS observations into a 2D numpy array.

    Supports both the environment-level list/tuple format returned by
    ``env.reset()/env.step()`` and the per-agent tensor format returned by
    ``scenario.observation(agent)``.
    """
    if isinstance(obs, torch.Tensor):
        if obs.ndim != 2 or obs.shape[0] < 1:
            raise ValueError(f"Unexpected observation tensor shape {tuple(obs.shape)}")
        return obs.detach().cpu().numpy()

    if not isinstance(obs, (list, tuple)) or len(obs) == 0:
        raise ValueError("VMAS observation must be a non-empty list/tuple or a 2D tensor")

    rows = []
    for item in obs:
        if not isinstance(item, torch.Tensor):
            raise ValueError("Each VMAS observation item must be a torch.Tensor")
        if item.ndim != 2 or item.shape[0] != 1:
            raise ValueError(f"Unexpected observation tensor shape {tuple(item.shape)}")
        rows.append(item[0].detach().cpu().numpy())
    return np.stack(rows, axis=0)


def dones_to_bool(dones: Any) -> bool:
    """Normalize VMAS dones output into a simple boolean."""
    if isinstance(dones, torch.Tensor):
        return bool(dones[0].detach().cpu().item())
    if isinstance(dones, (list, tuple)) and len(dones) > 0:
        first = dones[0]
        if isinstance(first, torch.Tensor):
            return bool(first[0].detach().cpu().item())
        return bool(first)
    return False


def extract_info_scalar(info: Dict[str, Any], key: str, default: float = 0.0) -> float:
    """Extract a scalar float from a VMAS info dict."""
    value = info.get(key)
    if value is None:
        return default

    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return default
        return float(value.reshape(-1)[0].detach().cpu().item())

    if isinstance(value, (list, tuple)) and len(value) > 0:
        first = value[0]
        if isinstance(first, torch.Tensor):
            return float(first.reshape(-1)[0].detach().cpu().item())
        try:
            return float(first)
        except (TypeError, ValueError):
            return default

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def extract_info_bool(info: Dict[str, Any], key: str, default: bool = False) -> bool:
    """Extract a scalar boolean from a VMAS info dict."""
    value = info.get(key)
    if value is None:
        return default

    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return default
        return bool(value.reshape(-1)[0].detach().cpu().item())

    if isinstance(value, (list, tuple)) and len(value) > 0:
        first = value[0]
        if isinstance(first, torch.Tensor):
            return bool(first.reshape(-1)[0].detach().cpu().item())
        return bool(first)

    return bool(value)
