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


# RoboTwin head-frame EEF slots on the 52-d canvas: left xyz+rotvec+gripper, then right.
ALOHA_EEF_INDICES = (*range(7), *range(26, 33))
_ALOHA_POSE_SLICES = (slice(0, 6), slice(26, 32))


def aloha_eef_mask() -> tuple[bool, ...]:
    """Supervised slots for the RoboTwin head-frame end-effector layout."""
    return tuple(i in ALOHA_EEF_INDICES for i in range(52))


def _select_head_eef(values):
    import numpy as np

    array = np.asarray(values)
    if array.shape[-1] != 26 or not np.isfinite(array).all():
        raise ValueError(f"Expected 26 finite joint+head-EEF channels, got {array.shape}.")
    index = [*range(14, 20), 6, *range(20, 26), 13]
    return array[..., index]


def _eef_delta(current, targets):
    import numpy as np
    from scipy.spatial.transform import Rotation

    current = np.asarray(current)
    result = np.array(targets, dtype=np.float32, copy=True)
    for start in (0, 7):
        result[..., start : start + 3] -= current[..., start : start + 3]
        now, future = np.broadcast_arrays(
            current[..., start + 3 : start + 6],
            targets[..., start + 3 : start + 6],
        )
        relative = Rotation.from_rotvec(future.reshape(-1, 3)) * Rotation.from_rotvec(now.reshape(-1, 3)).inv()
        result[..., start + 3 : start + 6] = relative.as_rotvec().reshape(future.shape)
    return result


def _pack_eef(values):
    import numpy as np

    values = np.asarray(values)
    if values.shape[-1] != 14:
        raise ValueError(f"Expected 14 Aloha EEF channels, got {values.shape}.")
    packed = np.zeros((*values.shape[:-1], 52), dtype=np.float32)
    packed[..., ALOHA_EEF_INDICES] = values
    return packed


class AlohaHeadEefInputs:
    """Pack recorded RoboTwin head-frame EEF onto the 52-d canvas.

    The 26-d vector is joints plus absolute head-frame poses. Training supervises
    the pose delta and keeps the grippers absolute.
    """

    def __call__(self, data: dict) -> dict:
        import numpy as np

        from lerobot.policies.ego_qwen.vendor.data.transform.pi_transforms import (
            action_horizon_pad_mask,
            zero_relative_action_on_pad,
        )

        state = _select_head_eef(data["state"])
        result = {
            "state": _pack_eef(state),
            "robot_type": data.get("robot_type", "agilex_sim"),
        }
        images = G02Inputs().get_images_mask(data)
        result.update(images)
        if "goal_image" in data:
            result.update(G02Inputs().get_images_mask(data, images_key="goal_image", output_key="goal_image"))
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        if "actions" in data:
            actions = _eef_delta(state, _select_head_eef(data["actions"]))
            packed = _pack_eef(actions)
            pad = action_horizon_pad_mask(data, len(np.asarray(data["actions"])))
            if pad is not None:
                zero_relative_action_on_pad(packed, pad, _ALOHA_POSE_SLICES)
            result["actions"] = packed
        return result
