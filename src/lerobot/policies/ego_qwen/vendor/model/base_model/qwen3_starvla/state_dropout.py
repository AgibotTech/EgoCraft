"""Training-only state-dropout helpers for Qwen PI action conditioning."""

import torch


def sample_repeated_state_keep_mask(
    batch_size: int,
    repeated_diffusion_steps: int,
    dropout_prob: float,
    device: torch.device,
    *,
    training: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Sample once per logical sample, then share across diffusion repeats."""
    if not 0.0 <= dropout_prob <= 1.0:
        raise ValueError(f"state_dropout_prob must be in [0, 1], got {dropout_prob}")
    if repeated_diffusion_steps < 1:
        raise ValueError(
            f"repeated_diffusion_steps must be positive, got {repeated_diffusion_steps}"
        )
    if not training:
        return None, None
    if dropout_prob == 0.0:
        # Preserve the exact random-number stream of the historical baseline.
        return None, torch.zeros((), dtype=torch.float32, device=device)

    keep_original = torch.rand((batch_size, 1, 1), device=device) >= dropout_prob
    keep_repeated = keep_original.repeat(repeated_diffusion_steps, 1, 1)
    dropout_fraction = (~keep_original).float().mean()
    return keep_repeated, dropout_fraction


def apply_state_keep_mask(
    state_features: torch.Tensor,
    state_keep_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Zero the complete encoded state token for dropped samples."""
    if state_keep_mask is None:
        return state_features
    expected_shape = (state_features.shape[0], 1, 1)
    if state_keep_mask.shape != expected_shape:
        raise ValueError(
            "state_keep_mask must have shape "
            f"{expected_shape}, got {tuple(state_keep_mask.shape)}"
        )
    keep_mask = state_keep_mask.to(device=state_features.device, dtype=torch.bool)
    return state_features.masked_fill(~keep_mask, 0.0)
