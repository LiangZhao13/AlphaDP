"""Default dense DP reward function designed to converge across all 5 RL algorithms."""

from __future__ import annotations

import numpy as np

from alphadp.config import RewardConfig


def compute_dp_reward(
    d_prev,
    theta_prev,
    d_curr,
    theta_curr,
    nu: np.ndarray,
    action: np.ndarray,
    prev_action: np.ndarray,
    config: RewardConfig | None = None,
    include_progress: bool = True,
    nu_ref: np.ndarray | None = None,
):
    """Negative-cost + progress + joint-hold DP reward per control step (0.5 s).

    When provided, `nu_ref` must be expressed in the vessel's current body frame
    `R(psi)^T @ eta_d_dot`, matching `nu`, so `nu - nu_ref` is basis-consistent.
    """
    c = config if config is not None else RewardConfig()

    nu_err = nu if nu_ref is None else (nu - nu_ref)
    u = nu_err[..., 0]
    v = nu_err[..., 1]
    r = nu_err[..., 2]
    v_lin = np.sqrt(u * u + v * v)
    v_yaw = np.abs(r)

    r_pos = -c.pos_lin_coef * d_curr - c.pos_exp_coef * (1.0 - np.exp(-d_curr / c.pos_exp_scale))
    r_yaw = -c.yaw_lin_coef * theta_curr - c.yaw_exp_coef * (1.0 - np.exp(-theta_curr / c.yaw_exp_scale))

    if include_progress:
        r_prog = c.progress_pos_coef * (d_prev - d_curr) + c.progress_yaw_coef * (theta_prev - theta_curr)
    else:
        r_prog = 0.0

    r_hold = (
        c.hold_coef
        * np.exp(
            -((d_curr / c.hold_pos_scale) ** 2)
            - ((theta_curr / np.deg2rad(c.hold_yaw_scale_deg)) ** 2)
        )
        * np.exp(-v_lin / c.hold_v_lin_scale - v_yaw / c.hold_v_yaw_scale)
    )
    r_vel = -c.vel_lin_coef * (u * u + v * v) - c.vel_yaw_coef * (r * r)
    r_energy = -c.energy_coef * np.mean(action * action, axis=-1)
    diff_act = action - prev_action
    r_smooth = -c.smooth_coef * np.mean(diff_act * diff_act, axis=-1)

    return r_pos + r_yaw + r_prog + r_hold + r_vel + r_energy + r_smooth


# =============================================================================
# Custom Reward Design Interface
# =============================================================================

from dataclasses import dataclass, field
from typing import Any, Callable

from alphadp.physics.math_utils import ssa


@dataclass
class RewardContext:
    """Physical signals passed to reward terms and custom reward functions.

    Works identically for single evaluation steps (scalars / 1D arrays) and
    vectorized training steps (batched `(N,)` / `(N, d)` arrays).
    """

    eta: np.ndarray
    eta_ref: np.ndarray
    nu: np.ndarray
    n_prop: np.ndarray
    n_max: np.ndarray
    n_norm: np.ndarray
    action: np.ndarray
    prev_action: np.ndarray
    action_diff: np.ndarray
    tau_thr: np.ndarray

    pos_err: np.ndarray | float
    pos_err_prev: np.ndarray | float
    pos_progress: np.ndarray | float
    e_x_b: np.ndarray | float
    e_y_b: np.ndarray | float
    yaw_err: np.ndarray | float
    yaw_err_prev: np.ndarray | float
    yaw_progress: np.ndarray | float

    u: np.ndarray | float
    v: np.ndarray | float
    r: np.ndarray | float
    v_lin: np.ndarray | float
    v_yaw: np.ndarray | float

    nu_ref: np.ndarray
    u_err: np.ndarray | float
    v_err: np.ndarray | float
    r_err: np.ndarray | float
    v_lin_err: np.ndarray | float
    v_yaw_err: np.ndarray | float

    @classmethod
    def from_step(
        cls,
        eta: np.ndarray,
        eta_prev: np.ndarray,
        eta_ref: np.ndarray,
        nu: np.ndarray,
        action: np.ndarray,
        prev_action: np.ndarray,
        n_prop: np.ndarray,
        n_max: np.ndarray,
        tau_thr: np.ndarray | None = None,
        nu_ref: np.ndarray | None = None,
        eta_ref_prev: np.ndarray | None = None,
    ) -> "RewardContext":
        eta_arr = np.asarray(eta, dtype=np.float64)
        eta_prev_arr = np.asarray(eta_prev, dtype=np.float64)
        ref_arr = np.asarray(eta_ref, dtype=np.float64)
        ref_prev_arr = ref_arr if eta_ref_prev is None else np.asarray(eta_ref_prev, dtype=np.float64)
        nu_arr = np.asarray(nu, dtype=np.float64)
        nu_ref_arr = np.zeros_like(nu_arr) if nu_ref is None else np.asarray(nu_ref, dtype=np.float64)
        act_arr = np.asarray(action, dtype=np.float64)
        prev_act_arr = np.asarray(prev_action, dtype=np.float64)
        n_arr = np.asarray(n_prop, dtype=np.float64)
        n_max_arr = np.asarray(n_max, dtype=np.float64)

        if tau_thr is None:
            tau_arr = np.zeros_like(eta_arr)
        else:
            tau_arr = np.asarray(tau_thr, dtype=np.float64)

        e_n = ref_arr[..., 0] - eta_arr[..., 0]
        e_e = ref_arr[..., 1] - eta_arr[..., 1]
        psi = eta_arr[..., 2]
        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        e_x_b = cpsi * e_n + spsi * e_e
        e_y_b = -spsi * e_n + cpsi * e_e

        pos_err = np.linalg.norm(ref_arr[..., :2] - eta_arr[..., :2], axis=-1)
        pos_err_prev = np.linalg.norm(ref_prev_arr[..., :2] - eta_prev_arr[..., :2], axis=-1)
        yaw_err = np.abs(ssa(ref_arr[..., 2] - eta_arr[..., 2]))
        yaw_err_prev = np.abs(ssa(ref_prev_arr[..., 2] - eta_prev_arr[..., 2]))

        u = nu_arr[..., 0]
        v = nu_arr[..., 1]
        r = nu_arr[..., 2]
        v_lin = np.sqrt(u * u + v * v)
        v_yaw = np.abs(r)

        nu_err = nu_arr - nu_ref_arr
        u_err = nu_err[..., 0]
        v_err = nu_err[..., 1]
        r_err = nu_err[..., 2]
        v_lin_err = np.sqrt(u_err * u_err + v_err * v_err)
        v_yaw_err = np.abs(r_err)

        return cls(
            eta=eta_arr,
            eta_ref=ref_arr,
            nu=nu_arr,
            n_prop=n_arr,
            n_max=n_max_arr,
            n_norm=n_arr / n_max_arr,
            action=act_arr,
            prev_action=prev_act_arr,
            action_diff=act_arr - prev_act_arr,
            tau_thr=tau_arr,
            pos_err=pos_err,
            pos_err_prev=pos_err_prev,
            pos_progress=pos_err_prev - pos_err,
            e_x_b=e_x_b,
            e_y_b=e_y_b,
            yaw_err=yaw_err,
            yaw_err_prev=yaw_err_prev,
            yaw_progress=yaw_err_prev - yaw_err,
            u=u,
            v=v,
            r=r,
            v_lin=v_lin,
            v_yaw=v_yaw,
            nu_ref=nu_ref_arr,
            u_err=u_err,
            v_err=v_err,
            r_err=r_err,
            v_lin_err=v_lin_err,
            v_yaw_err=v_yaw_err,
        )


def _term_pos_error(ctx: RewardContext):
    return -ctx.pos_err


def _term_pos_exp(ctx: RewardContext, scale: float = 1.0):
    return -(1.0 - np.exp(-ctx.pos_err / scale))


def _term_pos_sq(ctx: RewardContext):
    return -(ctx.pos_err * ctx.pos_err)


def _term_surge_error(ctx: RewardContext):
    return -np.abs(ctx.e_x_b)


def _term_sway_error(ctx: RewardContext):
    return -np.abs(ctx.e_y_b)


def _term_yaw_error(ctx: RewardContext):
    return -ctx.yaw_err


def _term_yaw_exp(ctx: RewardContext, scale: float = 0.15):
    return -(1.0 - np.exp(-ctx.yaw_err / scale))


def _term_yaw_sq(ctx: RewardContext):
    return -(ctx.yaw_err * ctx.yaw_err)


def _term_pos_progress(ctx: RewardContext):
    return ctx.pos_progress


def _term_yaw_progress(ctx: RewardContext):
    return ctx.yaw_progress


def _term_station_hold(
    ctx: RewardContext,
    pos_scale: float = 0.6,
    yaw_scale_deg: float = 4.0,
    v_lin_scale: float = 0.3,
    v_yaw_scale: float = 0.03,
):
    return np.exp(
        -((ctx.pos_err / pos_scale) ** 2)
        - ((ctx.yaw_err / np.deg2rad(yaw_scale_deg)) ** 2)
    ) * np.exp(-ctx.v_lin_err / v_lin_scale - ctx.v_yaw_err / v_yaw_scale)


def _term_vel_lin(ctx: RewardContext):
    return -(ctx.u_err * ctx.u_err + ctx.v_err * ctx.v_err)


def _term_vel_yaw(ctx: RewardContext):
    return -(ctx.r_err * ctx.r_err)


def _term_energy(ctx: RewardContext):
    return -np.mean(ctx.action * ctx.action, axis=-1)


def _term_power_cubic(ctx: RewardContext):
    return -np.mean(np.abs(ctx.n_norm) ** 3, axis=-1)


def _term_smoothness(ctx: RewardContext):
    return -np.mean(ctx.action_diff * ctx.action_diff, axis=-1)


REWARD_TERMS: dict[str, dict[str, Any]] = {
    "pos_error": {
        "fn": _term_pos_error,
        "kind": "penalty",
        "description": "Linear position error penalty: -pos_err [m]",
        "default_params": {},
    },
    "pos_exp": {
        "fn": _term_pos_exp,
        "kind": "penalty",
        "description": "Shaped exponential position penalty: -(1 - exp(-pos_err / scale))",
        "default_params": {"scale": 1.0},
    },
    "pos_sq": {
        "fn": _term_pos_sq,
        "kind": "penalty",
        "description": "Quadratic position error penalty: -pos_err^2 [m^2]",
        "default_params": {},
    },
    "surge_error": {
        "fn": _term_surge_error,
        "kind": "penalty",
        "description": "Body-frame surge error penalty: -|e_x_b| [m]",
        "default_params": {},
    },
    "sway_error": {
        "fn": _term_sway_error,
        "kind": "penalty",
        "description": "Body-frame sway error penalty: -|e_y_b| [m]",
        "default_params": {},
    },
    "yaw_error": {
        "fn": _term_yaw_error,
        "kind": "penalty",
        "description": "Linear heading error penalty: -yaw_err [rad]",
        "default_params": {},
    },
    "yaw_exp": {
        "fn": _term_yaw_exp,
        "kind": "penalty",
        "description": "Shaped exponential heading penalty: -(1 - exp(-yaw_err / scale))",
        "default_params": {"scale": 0.15},
    },
    "yaw_sq": {
        "fn": _term_yaw_sq,
        "kind": "penalty",
        "description": "Quadratic heading error penalty: -yaw_err^2 [rad^2]",
        "default_params": {},
    },
    "pos_progress": {
        "fn": _term_pos_progress,
        "kind": "bonus",
        "description": "Position reduction bonus: pos_err_prev - pos_err [m]",
        "default_params": {},
    },
    "yaw_progress": {
        "fn": _term_yaw_progress,
        "kind": "bonus",
        "description": "Heading reduction bonus: yaw_err_prev - yaw_err [rad]",
        "default_params": {},
    },
    "station_hold": {
        "fn": _term_station_hold,
        "kind": "bonus",
        "description": "Gaussian precision pose + low-velocity station-keeping bonus",
        "default_params": {
            "pos_scale": 0.6,
            "yaw_scale_deg": 4.0,
            "v_lin_scale": 0.3,
            "v_yaw_scale": 0.03,
        },
    },
    "vel_lin": {
        "fn": _term_vel_lin,
        "kind": "penalty",
        "description": "Linear velocity damping penalty: -(u^2 + v^2) [m^2/s^2]",
        "default_params": {},
    },
    "vel_yaw": {
        "fn": _term_vel_yaw,
        "kind": "penalty",
        "description": "Yaw rate damping penalty: -r^2 [rad^2/s^2]",
        "default_params": {},
    },
    "energy": {
        "fn": _term_energy,
        "kind": "penalty",
        "description": "Mean squared thruster command penalty: -mean(action^2)",
        "default_params": {},
    },
    "power_cubic": {
        "fn": _term_power_cubic,
        "kind": "penalty",
        "description": "Approximate propeller power penalty: -mean(|n / n_max|^3)",
        "default_params": {},
    },
    "smoothness": {
        "fn": _term_smoothness,
        "kind": "penalty",
        "description": "Action rate penalty: -mean((action - prev_action)^2)",
        "default_params": {},
    },
}


def list_reward_terms() -> list[dict[str, Any]]:
    """Return metadata for all built-in selectable reward terms."""
    return [
        {
            "name": name,
            "kind": spec["kind"],
            "description": spec["description"],
            "default_params": dict(spec["default_params"]),
        }
        for name, spec in REWARD_TERMS.items()
    ]


@dataclass
class _RewardTermEntry:
    name: str
    weight: float
    params: dict[str, Any] = field(default_factory=dict)
    custom_fn: Callable[[RewardContext], Any] | None = None


class RewardBuilder:
    """Composable DP reward builder supporting built-in terms, weights, and custom functions.

    Each term in `REWARD_TERMS` already carries its physical sign (`penalty` returns
    negative values, `bonus` returns positive values), so weights are normally positive.
    """

    def __init__(
        self,
        terms: dict[str, float] | None = None,
        termination_penalty: float = 10.0,
        name: str = "custom",
    ):
        self.name = str(name)
        self.termination_penalty = float(termination_penalty)
        self._entries: dict[str, _RewardTermEntry] = {}
        if terms is not None:
            for term_name, weight in terms.items():
                self.add(term_name, weight=weight)

    def add(self, term_name: str, weight: float = 1.0, **params: Any) -> "RewardBuilder":
        """Add or update a built-in reward term with custom weight and optional params."""
        if term_name not in REWARD_TERMS:
            valid = ", ".join(REWARD_TERMS.keys())
            raise ValueError(f"Unknown reward term '{term_name}'. Available terms: {valid}")
        merged = dict(REWARD_TERMS[term_name]["default_params"])
        merged.update(params)
        self._entries[term_name] = _RewardTermEntry(
            name=term_name, weight=float(weight), params=merged, custom_fn=None
        )
        return self

    def add_custom(
        self,
        name: str,
        fn: Callable[[RewardContext], Any],
        weight: float = 1.0,
    ) -> "RewardBuilder":
        """Attach a user-defined Python reward term `fn(ctx) -> array | float`."""
        if not callable(fn):
            raise TypeError(f"Custom reward term '{name}' must be callable.")
        self._entries[name] = _RewardTermEntry(
            name=name, weight=float(weight), params={}, custom_fn=fn
        )
        return self

    def remove(self, name: str) -> "RewardBuilder":
        """Remove a term by name (no error if absent)."""
        self._entries.pop(name, None)
        return self

    def set_weight(self, name: str, weight: float) -> "RewardBuilder":
        """Update the weight of an existing term."""
        if name not in self._entries:
            raise KeyError(f"Reward term '{name}' is not in this RewardBuilder.")
        self._entries[name].weight = float(weight)
        return self

    @property
    def term_names(self) -> list[str]:
        return list(self._entries.keys())

    @property
    def is_serializable(self) -> bool:
        """True if all terms are built-in and JSON-serializable."""
        return all(e.custom_fn is None for e in self._entries.values())

    @classmethod
    def default(cls, config: RewardConfig | None = None) -> "RewardBuilder":
        """Create a RewardBuilder numerically identical to `compute_dp_reward`."""
        c = config if config is not None else RewardConfig()
        rb = cls(termination_penalty=c.termination_penalty, name="default")
        rb.add("pos_error", weight=c.pos_lin_coef)
        rb.add("pos_exp", weight=c.pos_exp_coef, scale=c.pos_exp_scale)
        rb.add("yaw_error", weight=c.yaw_lin_coef)
        rb.add("yaw_exp", weight=c.yaw_exp_coef, scale=c.yaw_exp_scale)
        rb.add("pos_progress", weight=c.progress_pos_coef)
        rb.add("yaw_progress", weight=c.progress_yaw_coef)
        rb.add(
            "station_hold",
            weight=c.hold_coef,
            pos_scale=c.hold_pos_scale,
            yaw_scale_deg=c.hold_yaw_scale_deg,
            v_lin_scale=c.hold_v_lin_scale,
            v_yaw_scale=c.hold_v_yaw_scale,
        )
        rb.add("vel_lin", weight=c.vel_lin_coef)
        rb.add("vel_yaw", weight=c.vel_yaw_coef)
        rb.add("energy", weight=c.energy_coef)
        rb.add("smoothness", weight=c.smooth_coef)
        return rb

    def breakdown(self, ctx: RewardContext) -> dict[str, Any]:
        """Compute per-term weighted reward contributions and the `"total"` sum."""
        if not self._entries:
            zero = np.zeros_like(ctx.pos_err, dtype=np.float64)
            return {"total": zero}

        out: dict[str, Any] = {}
        total = np.zeros_like(ctx.pos_err, dtype=np.float64)
        for name, entry in self._entries.items():
            if entry.custom_fn is not None:
                raw = entry.custom_fn(ctx)
            else:
                raw = REWARD_TERMS[name]["fn"](ctx, **entry.params)
            val = entry.weight * np.asarray(raw, dtype=np.float64)
            out[name] = float(val) if np.ndim(ctx.pos_err) == 0 else val
            total = total + val
        out["total"] = float(total) if np.ndim(ctx.pos_err) == 0 else total
        return out

    def __call__(self, ctx: RewardContext):
        return self.breakdown(ctx)["total"]

    def summary(self) -> str:
        """Return a concise readable summary table of configured reward terms."""
        lines = [f"RewardBuilder(name='{self.name}', termination_penalty={self.termination_penalty})"]
        if not self._entries:
            lines.append("  (no terms configured)")
            return "\n".join(lines)
        for entry in self._entries.values():
            kind = "custom" if entry.custom_fn is not None else REWARD_TERMS[entry.name]["kind"]
            params_str = f" params={entry.params}" if entry.params else ""
            lines.append(f"  - {entry.name:<15s} weight={entry.weight:<8.4g} ({kind}){params_str}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize built-in RewardBuilder configuration to a JSON-compatible dict."""
        if not self.is_serializable:
            raise ValueError("Cannot serialize RewardBuilder containing custom Python callables.")
        return {
            "type": "RewardBuilder",
            "name": self.name,
            "termination_penalty": self.termination_penalty,
            "terms": [
                {"name": e.name, "weight": e.weight, "params": dict(e.params)}
                for e in self._entries.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RewardBuilder":
        """Restore a RewardBuilder from a dict produced by `to_dict()`."""
        rb = cls(
            termination_penalty=float(data.get("termination_penalty", 10.0)),
            name=str(data.get("name", "custom")),
        )
        for item in data.get("terms", []):
            rb.add(item["name"], weight=float(item["weight"]), **item.get("params", {}))
        return rb

