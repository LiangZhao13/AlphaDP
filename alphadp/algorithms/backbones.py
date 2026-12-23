"""Pluggable neural network backbone interface for all AlphaDP algorithms.

Users can select built-in backbones (`"mlp"`, `"residual"`, `"se_mlp"`, `"attention"`),
register custom PyTorch modules with `@register_backbone("my_net")`, or pass an
`nn.Module` subclass / factory directly via `backbone=...` in `train()` or any agent.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn as nn


def _ortho_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _get_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'. Use tanh/relu/silu/gelu.")


class BaseBackbone(nn.Module):
    """Base class for AlphaDP feature-extractor backbones: `(B, in_dim) -> (B, out_dim)`."""

    def __init__(self, in_dim: int, out_dim: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)


class MLPBackbone(BaseBackbone):
    """Configurable MLP backbone with optional LayerNorm and activation selection."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        num_layers: int = 2,
        activation: str = "tanh",
        layer_norm: bool = False,
    ):
        super().__init__(in_dim, out_dim)
        layers: list[nn.Module] = []
        curr = self.in_dim
        for _ in range(max(1, int(num_layers))):
            layers.append(_ortho_init(nn.Linear(curr, self.out_dim)))
            if layer_norm:
                layers.append(nn.LayerNorm(self.out_dim))
            layers.append(_get_activation(activation))
            curr = self.out_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, activation: str = "silu"):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            _get_activation(activation),
            _ortho_init(nn.Linear(dim, dim)),
            nn.LayerNorm(dim),
            _get_activation(activation),
            _ortho_init(nn.Linear(dim, dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResidualMLPBackbone(BaseBackbone):
    """Residual skip-connection MLP with Pre-LayerNorm and SiLU activations."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        num_blocks: int = 2,
        activation: str = "silu",
    ):
        super().__init__(in_dim, out_dim)
        self.input_proj = _ortho_init(nn.Linear(self.in_dim, self.out_dim))
        self.blocks = nn.Sequential(*[_ResidualBlock(self.out_dim, activation) for _ in range(max(1, int(num_blocks)))])
        self.out_norm = nn.LayerNorm(self.out_dim)
        self.out_act = _get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.input_proj(x))
        return self.out_act(self.out_norm(h))


class SEAttentionBackbone(BaseBackbone):
    """Squeeze-and-Excitation channel-attention gated residual MLP (fast on CPU)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        reduction: int = 4,
        activation: str = "silu",
    ):
        super().__init__(in_dim, out_dim)
        mid = max(16, self.out_dim // max(1, int(reduction)))
        self.proj = nn.Sequential(
            _ortho_init(nn.Linear(self.in_dim, self.out_dim)),
            nn.LayerNorm(self.out_dim),
            _get_activation(activation),
            _ortho_init(nn.Linear(self.out_dim, self.out_dim)),
            nn.LayerNorm(self.out_dim),
        )
        self.se = nn.Sequential(
            nn.Linear(self.out_dim, mid),
            _get_activation(activation),
            nn.Linear(mid, self.out_dim),
            nn.Sigmoid(),
        )
        self.out_act = _get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        gate = self.se(h)
        return self.out_act(h * (0.5 + gate))


class SelfAttentionBackbone(BaseBackbone):
    """Multi-head self-attention backbone over learned state tokens."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        num_tokens: int = 4,
        embed_dim: int = 64,
        num_heads: int = 4,
    ):
        super().__init__(in_dim, out_dim)
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
        self.num_tokens = int(num_tokens)
        self.embed_dim = int(embed_dim)

        self.tokenizer = _ortho_init(nn.Linear(self.in_dim, self.num_tokens * self.embed_dim))
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_tokens, self.embed_dim))
        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.attn = nn.MultiheadAttention(self.embed_dim, int(num_heads), batch_first=True)
        self.norm2 = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            _ortho_init(nn.Linear(self.embed_dim, self.embed_dim * 2)),
            nn.SiLU(),
            _ortho_init(nn.Linear(self.embed_dim * 2, self.embed_dim)),
        )
        self.out_proj = nn.Sequential(
            _ortho_init(nn.Linear(self.num_tokens * self.embed_dim, self.out_dim)),
            nn.LayerNorm(self.out_dim),
            nn.SiLU(),
        )
        self.last_attn_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        tokens = self.tokenizer(x).view(bsz, self.num_tokens, self.embed_dim) + self.pos_emb
        normed = self.norm1(tokens)
        attn_out, attn_w = self.attn(normed, normed, normed, need_weights=not self.training)
        if not self.training:
            self.last_attn_weights = attn_w.detach()
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return self.out_proj(tokens.reshape(bsz, -1))


BACKBONES: dict[str, type[nn.Module]] = {
    "mlp": MLPBackbone,
    "residual": ResidualMLPBackbone,
    "se_mlp": SEAttentionBackbone,
    "attention": SelfAttentionBackbone,
}


def list_backbones() -> list[str]:
    """Return names of all built-in and registered custom backbones."""
    return list(BACKBONES.keys())


def register_backbone(
    name: str,
    cls: type[nn.Module] | None = None,
    overwrite: bool = False,
):
    """Register a custom `nn.Module` backbone class (direct call or decorator).

    The class constructor should accept `(in_dim, out_dim=...)` or `(in_dim, **kwargs)`.
    """
    key = name.strip().lower()
    if not key:
        raise ValueError("Backbone name must be a non-empty string.")

    def _register(target_cls: type[nn.Module]) -> type[nn.Module]:
        if not (isinstance(target_cls, type) and issubclass(target_cls, nn.Module)):
            raise TypeError(
                f"Registered backbone '{key}' must be a subclass of torch.nn.Module, "
                f"got {target_cls!r}."
            )
        if key in BACKBONES and not overwrite:
            raise ValueError(
                f"Backbone '{key}' is already registered. Pass overwrite=True to replace it."
            )
        BACKBONES[key] = target_cls
        return target_cls

    if cls is not None:
        return _register(cls)
    return _register


def backbone_spec_to_config(spec: str | type[nn.Module] | Callable[..., nn.Module] | None) -> str | None:
    """Return serializable registry name when `spec` is a registered string, else None."""
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec.strip().lower()
    return None


def build_backbone(
    spec: str | type[nn.Module] | Callable[..., nn.Module],
    in_dim: int,
    default_out_dim: int = 256,
    kwargs: dict[str, Any] | None = None,
) -> tuple[nn.Module, int]:
    """Instantiate a backbone from name/class/factory and infer its output feature dim."""
    extra = dict(kwargs) if kwargs is not None else {}

    if isinstance(spec, str):
        key = spec.strip().lower()
        if key not in BACKBONES:
            raise ValueError(f"Unknown backbone '{spec}'. Choose from {list_backbones()}.")
        cls = BACKBONES[key]
        if issubclass(cls, BaseBackbone) and "out_dim" not in extra:
            module = cls(in_dim=in_dim, out_dim=default_out_dim, **extra)
        else:
            module = cls(in_dim, **extra)
    elif isinstance(spec, type) and issubclass(spec, nn.Module):
        if issubclass(spec, BaseBackbone) and "out_dim" not in extra:
            module = spec(in_dim=in_dim, out_dim=default_out_dim, **extra)
        else:
            module = spec(in_dim, **extra)
    elif callable(spec):
        module = spec(in_dim, **extra)
    else:
        raise TypeError(
            f"Unsupported backbone spec {spec!r}. Provide a registered name, "
            "nn.Module subclass, or factory callable(in_dim, **kwargs)."
        )

    if hasattr(module, "out_dim"):
        feat_dim = int(module.out_dim)
    else:
        with torch.no_grad():
            dummy = torch.zeros(2, in_dim, dtype=torch.float32)
            out = module(dummy)
            if out.ndim != 2:
                raise ValueError(f"Backbone must output shape (B, feat_dim), got {tuple(out.shape)}.")
            feat_dim = int(out.shape[-1])
    return module, feat_dim
