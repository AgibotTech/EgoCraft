"""Frozen visual encoders that produce the goal-image flow-matching target.

The goal-image branch predicts the *future* frame in some feature space.  Which
space is the open question this module exists to answer: the baseline reuses the
VLM's own hidden states (zero extra cost, already wired), while external
encoders such as DINOv3 are the main hypothesis (LDA-1B, RSS'26, reports real
robot 20.0% -> 55.4% swapping a VAE-latent target for a DINO target on an
architecture nearly identical to ours).

Design contract for every encoder here:

* **Frozen and eval-only.**  The target side of a flow-matching loss must not be
  shaped by the loss.  A trainable target admits a degenerate optimum (see
  ``LayerwiseActionHeader._register_goal_img_target_space``), and even a
  *stop-gradient* trainable encoder would drift under other objectives and make
  the target non-stationary.
* **Uniform token layout.**  Every encoder emits ``(B, T_v, D_z)`` on a square
  ``token_grid``.  Holding ``T_v`` fixed across encoders is what makes the
  target-space comparison controlled: token count would otherwise vary with
  patch size and confound the very axis under study.  At 256px input, patch-16
  backbones give a 16x16 grid which pools 2x2 down to the 8x8 / 64-token layout
  the Qwen path already uses at 224px.
* **``D_z`` is free.**  Encoders disagree on width (DINOv3-S 384, SigLIP2-L 1024,
  Qwen 2560).  The head handles this via ``target_flow_space="native"``, which
  runs the flow in the encoder's own width; see the head for why padding to the
  DiT width instead would bias the comparison.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# ImageNet statistics.  DINOv3 and SigLIP2 processors both normalize with these;
# hardcoding avoids constructing a HF image processor per batch just to divide.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class TargetEncoderBase(nn.Module):
    """Frozen encoder mapping goal pixels to flow-matching targets.

    Subclasses set ``out_dim`` (D_z) and ``token_grid`` (square), and implement
    ``_encode``.  ``encode`` wraps it with the no_grad / eval guarantees.
    """

    out_dim: int
    token_grid: tuple[int, int]

    def __init__(self, *, image_size: int, pool: int) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.pool = int(pool)
        self.register_buffer(
            "_pixel_mean",
            torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_pixel_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    @property
    def num_tokens(self) -> int:
        return self.token_grid[0] * self.token_grid[1]

    def freeze(self) -> None:
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def preprocess(self, goal_pixels: torch.Tensor) -> torch.Tensor:
        """Normalize a ``(B, 3, H, W)`` float tensor in [0, 1] to encoder input.

        The dataloader hands over raw frames; each encoder owns its own resize
        and normalization because they disagree (Qwen's processor, ImageNet
        stats, VAE's [-1, 1] convention).  Multi-frame stacks are flattened
        to this layout in ``encode`` before reaching here.
        """
        if goal_pixels.dim() != 4 or goal_pixels.shape[1] != 3:
            raise ValueError(
                f"goal_pixels must be (B, 3, H, W), got {tuple(goal_pixels.shape)}."
            )
        pixels = goal_pixels.to(dtype=self._pixel_mean.dtype)
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = F.interpolate(
                pixels,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return (pixels - self._pixel_mean) / self._pixel_std

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Average-pool a square token grid by ``self.pool`` in both dims.

        This mirrors the 2x2 merge Qwen applies to its own visual tokens, so the
        spatial granularity of the target matches across encoders.
        """
        if self.pool <= 1:
            return tokens
        B, N, D = tokens.shape
        grid = int(math.isqrt(N))
        if grid * grid != N:
            raise ValueError(f"token count {N} is not a square grid; cannot pool.")
        if grid % self.pool != 0:
            raise ValueError(
                f"token grid {grid}x{grid} is not divisible by pool={self.pool}."
            )
        spatial = tokens.transpose(1, 2).reshape(B, D, grid, grid)
        pooled = F.avg_pool2d(spatial, kernel_size=self.pool, stride=self.pool)
        return pooled.flatten(2).transpose(1, 2)

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def encode(
        self,
        goal_pixels: torch.Tensor,
        microbatch_size: int = 64,
        view_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode goal frames to ``(B, T_v, D_z)`` targets.

        ``goal_pixels`` is ``(B, 3, H, W)`` for the 1 Hz single-future path, or
        ``(B, T, 3, H, W)`` for a multi-frame future stack.  The latter is
        encoded frame-wise and concatenated to ``(B, T * num_tokens, D_z)``.

        Chunked because the goal branch runs inside the training forward: the
        full action batch times the encoder's activation footprint is a needless
        memory spike when the result is a detached constant either way.
        """
        # Explicit view/time axes avoid confusing three views with three
        # future timesteps. Only real, retained views enter the frozen encoder.
        if goal_pixels.dim() == 6:
            batch, views, frames, channels, height, width = goal_pixels.shape
            if channels != 3:
                raise ValueError("Multiview goal pixels must be (B, V, T, 3, H, W)")
            if view_mask is None or view_mask.shape != (batch, views):
                raise ValueError("Multiview goal pixels require a (B, V) view_mask")
            valid = view_mask.to(device=goal_pixels.device, dtype=torch.bool)
            indices = valid.reshape(-1).repeat_interleave(frames).nonzero().flatten()
            if indices.numel() == 0:
                raise ValueError("At least one future image must be valid")
            flat = goal_pixels.reshape(batch * views * frames, channels, height, width)
            encoded = self.encode(flat.index_select(0, indices), microbatch_size)
            tokens = encoded.new_zeros(
                batch * views * frames, self.num_tokens, self.out_dim
            )
            tokens.index_copy_(0, indices, encoded)
            return tokens.reshape(batch, views * frames * self.num_tokens, self.out_dim)
        if view_mask is not None:
            raise ValueError(
                "view_mask requires explicit (B, V, T, 3, H, W) goal pixels"
            )
        num_frames = 1
        if goal_pixels.dim() == 5:
            if goal_pixels.shape[2] != 3:
                raise ValueError(
                    f"goal_pixels must be (B, T, 3, H, W), got {tuple(goal_pixels.shape)}."
                )
            batch, num_frames = int(goal_pixels.shape[0]), int(goal_pixels.shape[1])
            goal_pixels = goal_pixels.reshape(
                batch * num_frames, *goal_pixels.shape[2:]
            )
        pixels = self.preprocess(goal_pixels)
        chunks = [
            self._encode(pixels[i : i + microbatch_size])
            for i in range(0, pixels.shape[0], microbatch_size)
        ]
        tokens = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        if tokens.shape[1] != self.num_tokens:
            raise RuntimeError(
                f"{type(self).__name__} produced {tokens.shape[1]} tokens, "
                f"expected {self.num_tokens} for grid {self.token_grid}."
            )
        if tokens.shape[-1] != self.out_dim:
            raise RuntimeError(
                f"{type(self).__name__} produced width {tokens.shape[-1]}, "
                f"expected out_dim={self.out_dim}."
            )
        if num_frames > 1:
            tokens = tokens.reshape(-1, num_frames * self.num_tokens, self.out_dim)
        return tokens.detach()


class DINOv3TargetEncoder(TargetEncoderBase):
    """Frozen DINOv3 ViT patch tokens (LDA-1B's target space).

    Uses the ``transformers`` implementation rather than a vendored copy: DINOv3
    positions patches with RoPE, so it accepts 256px input directly without
    interpolating a learned position table.

    The leading CLS and register tokens are dropped.  They carry no spatial
    position, so keeping them would break the square grid the head's 2D sin-cos
    encoding assumes, and only DINOv3 has them at all -- including them would
    make this cell differ from the others by more than its feature space.
    """

    def __init__(
        self,
        model_path: str,
        *,
        image_size: int = 256,
        pool: int = 2,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(image_size=image_size, pool=pool)
        from transformers import DINOv3ViTModel

        self.model = DINOv3ViTModel.from_pretrained(model_path, dtype=dtype)
        cfg = self.model.config
        self.out_dim = int(cfg.hidden_size)
        self._num_prefix = 1 + int(cfg.num_register_tokens)

        patch_grid, remainder = divmod(image_size, int(cfg.patch_size))
        if remainder:
            raise ValueError(
                f"image_size={image_size} is not divisible by DINOv3 patch_size="
                f"{cfg.patch_size}."
            )
        if patch_grid % pool:
            raise ValueError(
                f"patch grid {patch_grid} is not divisible by pool={pool}; pick an "
                f"image_size that leaves a poolable square grid."
            )
        self._patch_grid = patch_grid
        grid = patch_grid // pool
        self.token_grid = (grid, grid)
        self.freeze()

    def _encode(self, pixels: torch.Tensor) -> torch.Tensor:
        params = next(self.model.parameters())
        out = self.model(
            pixel_values=pixels.to(dtype=params.dtype, device=params.device)
        )
        patch_tokens = out.last_hidden_state[:, self._num_prefix :, :]
        return self._pool_tokens(patch_tokens.float())


_TARGET_ENCODERS: dict[str, type[TargetEncoderBase]] = {
    "dinov3": DINOv3TargetEncoder,
}


def build_target_encoder(
    name: str,
    model_path: str,
    *,
    image_size: int = 256,
    pool: int = 2,
) -> TargetEncoderBase:
    """Instantiate a frozen target encoder by registry name.

    ``name="qwen_self"`` is handled by the framework rather than this registry:
    it reuses the VLM forward already running on the goal frame and never sees
    raw pixels.
    """
    if name not in _TARGET_ENCODERS:
        raise ValueError(
            f"unknown target_encoder={name!r}; available: "
            f"{sorted(_TARGET_ENCODERS)} (plus 'qwen_self', handled by the framework)."
        )
    if not model_path:
        raise ValueError(f"target_encoder={name!r} requires target_encoder_path.")
    return _TARGET_ENCODERS[name](model_path, image_size=image_size, pool=pool)


def attach_target_encoder(
    owner: object,
    action_cfg,
    *,
    use_goal_img_flow: bool,
) -> None:
    """Set ``_target_encoder`` / ``_target_encoder_name`` on ``owner``.

    Lives here so tests can exercise the post-init contract without importing
    ``qwen_pi`` (that module pulls Qwen3-VL, which CI's transformers lacks).
    ``name="qwen_self"`` leaves ``_target_encoder`` as ``None``; anything else
    builds a frozen encoder and requires ``use_goal_img_flow``.
    """
    name = str(action_cfg.get("target_encoder", "qwen_self") or "qwen_self")
    owner._target_encoder_name = name
    owner._target_encoder = None
    if name == "qwen_self":
        return
    if not use_goal_img_flow:
        raise ValueError(f"target_encoder={name!r} requires use_goal_img_flow=True.")
    encoder = build_target_encoder(
        name,
        str(action_cfg.get("target_encoder_path", "") or ""),
        image_size=int(action_cfg.get("target_encoder_image_size", 256)),
        pool=int(action_cfg.get("target_encoder_pool", 2)),
    )
    expected_tokens = int(action_cfg.num_target_vision_tokens)
    num_future = int(action_cfg.get("num_future_frames", 1) or 1)
    num_views = 3 if action_cfg.get("use_wrist_dino", False) else 1
    if encoder.num_tokens * num_future * num_views != expected_tokens:
        raise ValueError(
            f"{name} yields {encoder.num_tokens} tokens "
            f"(grid {encoder.token_grid}) x {num_future} future frames x {num_views} views = "
            f"{encoder.num_tokens * num_future * num_views}, but num_target_vision_tokens="
            f"{expected_tokens}. Adjust num_future_frames / "
            f"target_encoder_image_size / target_encoder_pool so the "
            f"layouts match."
        )
    expected_dim = int(action_cfg.get("target_encoder_dim", 0) or 0)
    if encoder.out_dim != expected_dim:
        raise ValueError(
            f"{name} has width {encoder.out_dim} but "
            f"target_encoder_dim={expected_dim}; the head's projections "
            f"were built for the latter."
        )
    owner._target_encoder = encoder
