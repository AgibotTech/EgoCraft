"""Action-layout mask selection shared by optional model backends."""

from __future__ import annotations

import torch


def resolve_action_masks(
    robot_types: list[str] | None,
    configured_masks: dict[str, tuple[bool, ...]],
    *,
    action_dim: int,
    device: torch.device,
) -> torch.Tensor:
    if robot_types is None:
        raise ValueError("robot_types are required to select a safe action mask")
    if not configured_masks:
        return torch.ones(
            (len(robot_types), action_dim), dtype=torch.bool, device=device
        )

    masks = []
    for robot_type in robot_types:
        mask = configured_masks.get(str(robot_type))
        if mask is None:
            raise ValueError(f"No action mask configured for robot_type={robot_type!r}")
        if len(mask) != action_dim:
            raise ValueError(
                f"action mask for robot_type={robot_type!r} has {len(mask)} dims, "
                f"but action model expects {action_dim}."
            )
        masks.append(mask)
    return torch.tensor(masks, dtype=torch.bool, device=device)
