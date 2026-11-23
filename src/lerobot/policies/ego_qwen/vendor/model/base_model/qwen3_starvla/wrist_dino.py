"""Logical-example masks for joint future-wrist DINO dropout."""

import math

import torch

GOAL_DINO_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def sample_goal_view_keep_mask(
    available: torch.Tensor,
    *,
    dropout_wrist_dino: bool,
    dropout_prob: float,
    training: bool,
) -> torch.Tensor:
    """Keep the head and jointly drop the available future wrist views.

    Sample before diffusion repetition so all repeats of one example share
    the decision. Missing cameras can never become supervised targets.
    """
    if not math.isfinite(dropout_prob) or not 0.0 <= dropout_prob <= 1.0:
        raise ValueError("wrist_dino_dropout_prob must be finite and in [0, 1]")
    if available.ndim != 2 or available.shape[1] != 3:
        raise ValueError("goal_view_mask must have shape (B, 3): head, left, right")
    keep = available.to(dtype=torch.bool).clone()
    if not bool(keep[:, 0].all()):
        raise ValueError("Every image-flow example must have a valid future head image")
    if training and dropout_wrist_dino and dropout_prob > 0:
        wrist_keep = torch.rand(keep.shape[0], device=keep.device) >= dropout_prob
        keep[:, 1:] &= wrist_keep[:, None]
    return keep


def masked_image_flow_loss(
    prediction: torch.Tensor, target: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    """Average patches/features per valid view, then weight examples equally."""
    if prediction.shape != target.shape or keep.shape != prediction.shape[:2]:
        raise ValueError("Image-flow prediction, target and token mask shapes disagree")
    keep = keep.to(device=prediction.device, dtype=torch.bool)
    # Mask before subtracting: even a non-finite missing placeholder must not
    # enter the loss or its gradients (multiplying NaN by zero is not enough).
    error = torch.where(keep[..., None], prediction.float(), 0.0) - torch.where(
        keep[..., None], target.float(), 0.0
    )
    per_token = error.square().mean(dim=-1)
    return (per_token.sum(dim=-1) / keep.sum(dim=-1).clamp_min(1)).mean()
