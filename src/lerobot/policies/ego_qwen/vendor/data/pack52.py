"""Map the gripper and the Wuji hand onto the 52-d canvas."""

from __future__ import annotations

from typing import Literal

from lerobot.policies.ego_qwen.vendor.data.transform.pi_transforms import make_bool_mask
from lerobot.policies.ego_qwen.vendor.policy.g02_policy import G02Inputs

Kind = Literal["90d", "wuji"]

_KIND_ALIASES: dict[str, Kind] = {
    "90d": "90d",
    "g2a": "90d",
    "wuji": "wuji",
}

_DEFAULT_EFFECTOR: dict[Kind, int] = {
    "90d": 1,
    "wuji": 20,
}


def normalize_kind(kind: str) -> Kind:
    key = str(kind).strip().lower()
    if key not in _KIND_ALIASES:
        raise ValueError(f"Unknown pack kind {kind!r}; expected one of {sorted(_KIND_ALIASES)}")
    return _KIND_ALIASES[key]


def valid_action_mask(kind: str, effector_dim: int | None = None) -> tuple[bool, ...]:
    """Return the 52-d layout mask for this hand."""
    resolved = normalize_kind(kind)
    n = _DEFAULT_EFFECTOR[resolved] if effector_dim is None else int(effector_dim)
    if not 1 <= n <= 20:
        raise ValueError(f"effector_dim must be in [1, 20], got {n}")
    if n == 20:
        return make_bool_mask(26, 26)
    return make_bool_mask(6 + n, -(20 - n), 6 + n, -(20 - n))


def adapter_for(kind: str, *, effector_dim: int | None = None) -> G02Inputs:
    """Return the head-frame adapter for the gripper or the Wuji hand."""
    resolved = normalize_kind(kind)
    n = _DEFAULT_EFFECTOR[resolved] if effector_dim is None else int(effector_dim)
    if not 1 <= n <= 20:
        raise ValueError(f"effector_dim must be in [1, 20], got {n}")
    return G02Inputs(head_frame_delta_eef=True, head_frame_effector_dim=n)
