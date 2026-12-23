"""Bundled pretrained model zoo for instant out-of-the-box AlphaDP evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from alphadp.algorithms import BaseDPAlgorithm, load_checkpoint

_PRETRAINED_DIR = Path(__file__).resolve().parent / "pretrained"
_MANIFEST_PATH = _PRETRAINED_DIR / "manifest.json"


def _load_manifest() -> dict[str, dict[str, Any]]:
    if not _MANIFEST_PATH.exists():
        return {}
    with open(_MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def list_pretrained() -> list[str]:
    """Return algorithm names of all bundled pretrained AlphaDP checkpoints."""
    manifest = _load_manifest()
    if manifest:
        return [k for k, v in manifest.items() if (_PRETRAINED_DIR / v["file"]).exists()]
    return sorted(p.stem.upper() for p in _PRETRAINED_DIR.glob("*.pt"))


def get_pretrained_info(algo: str | None = None) -> dict[str, Any]:
    """Return metadata from `manifest.json` for one or all pretrained models."""
    manifest = _load_manifest()
    if algo is None:
        return manifest
    key = algo.strip().upper()
    if key not in manifest:
        raise KeyError(
            f"No pretrained model for '{algo}'. Available: {list_pretrained()}."
        )
    return dict(manifest[key])


def load_pretrained(
    algo: str = "PPO",
    device: str | torch.device | None = None,
    return_metadata: bool = False,
) -> BaseDPAlgorithm | tuple[BaseDPAlgorithm, dict[str, Any]]:
    """Load a bundled pretrained AlphaDP agent ready for immediate evaluation.

    Args:
        algo: One of `list_pretrained()` (e.g., `"PPO"`, `"TQC"`, `"DDPG"`, `"SAC"`, `"TD3"`).
        device: Target torch device (`"cpu"`, `"cuda"`, or `"auto"`).
        return_metadata: If True, returns `(agent, metadata)`.
    """
    key = algo.strip().upper()
    manifest = _load_manifest()
    if key in manifest:
        ckpt_path = _PRETRAINED_DIR / manifest[key]["file"]
    else:
        ckpt_path = _PRETRAINED_DIR / f"{key.lower()}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint for '{algo}' not found at {ckpt_path}. "
            f"Available pretrained models: {list_pretrained()}."
        )

    agent, metadata = load_checkpoint(ckpt_path, device=device)
    agent.set_eval_mode()
    if return_metadata:
        return agent, metadata
    return agent
