# Copyright 2025 starVLA community. All rights reserved.
# Verbatim port of starVLA/model/modules/action_model/LayerwiseFM_ActionHeader.py
# Only the import paths for `SinusoidalPositionalEncoding`, `swish`, and `DiT`
# were adjusted to the lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla namespace.
"""Layer-wise cross-attention DiT flow-matching action head (Pi variant).

NOTE on configuration boundary:
    This module is intentionally decoupled from any specific VLM backbone.
    It ONLY reads from ``global_config.framework.action_model`` (and its
    ``diffusion_model_cfg`` sub-tree). The framework (``Qwen_PI``) is
    responsible for populating ``diffusion_model_cfg`` with the correct DiT
    shape **before** calling ``get_action_model``:

        diffusion_model_cfg.num_layers           = <DiT depth>
        diffusion_model_cfg.input_embedding_dim  = <DiT internal hidden>
        diffusion_model_cfg.cross_attention_dim  = <DiT internal hidden>
        diffusion_model_cfg.num_attention_heads  = input_embedding_dim // attention_head_dim

    See ``share_tools.populate_layerwise_dit_cfg`` for the helper.
"""

import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.flow_matching_head.action_encoder import (
    SinusoidalPositionalEncoding,
    swish,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.flow_matching_head.cross_attention_dit import (
    BasicTransformerBlock,
    DiT,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.state_dropout import (
    apply_state_keep_mask,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.wrist_dino import (
    masked_image_flow_loss,
)
from lerobot.policies.ego_qwen.vendor.model.loss.grouped_action_loss import (
    grouped_flow_matching_loss,
    validate_action_loss_groups,
)


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MLP(nn.Module):
    """Pi-variant MLP: 2-arg signature with default hidden=1024, output=2048.

    Distinct from gr00t_action_header.MLP (3-arg signature). Kept local so
    state_dict keys match starVLA Pi checkpoints byte-for-byte.
    """

    def __init__(self, input_dim, hidden_dim=1024, output_dim=2048):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps):
        B, T, _ = actions.shape

        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))
        x = self.layer3(x)
        return x


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size=1024, num_embodiments=8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        B, T, _ = actions.shape

        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        a_emb = self.W1(actions, cat_ids)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head."""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(
        default=1024, metadata={"help": "Input embedding dimension."}
    )
    max_seq_len: int = field(default=1024, metadata={"help": "Maximum Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )
    tokens_per_embodiment: int = field(
        default=32,
        metadata={
            "help": "Learnable DiT tokens looked up per domain_id. "
            "Independent of num_target_vision_tokens (goal-image slots)."
        },
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


def _build_img_pos_embed(
    num_tokens: int, dim: int, num_frames: int = 1, num_views: int = 1
) -> torch.Tensor:
    """2D sin-cos over each future frame's square grid, plus time when T>1.

    ``num_frames=1`` is the original 1 Hz construction (``T_v`` must be square).
    ``num_frames>1`` requires ``T_v = num_frames * grid^2`` and adds a temporal
    encoding so slots at the same (h, w) on different future frames differ.
    """
    if num_views < 1 or num_tokens % num_views:
        raise ValueError("num_target_vision_tokens must be divisible by num_goal_views")
    if num_views > 1:
        per_view = _build_img_pos_embed(num_tokens // num_views, dim, num_frames)
        view_ids = torch.arange(num_views).float() * (num_frames + 1)
        view_pos = SinusoidalPositionalEncoding(dim)(view_ids.unsqueeze(0))
        # Head view retains its original spatial/temporal encoding. Camera IDs
        # are separate from future time, with view-major then time-major order.
        view_pos = view_pos - view_pos[:, :1]
        return per_view.repeat(1, num_views, 1) + view_pos.repeat_interleave(
            num_tokens // num_views, dim=1
        )
    if num_frames <= 0:
        raise ValueError(f"num_future_frames must be >= 1, got {num_frames}.")
    if num_tokens % num_frames != 0:
        raise ValueError(
            f"num_target_vision_tokens={num_tokens} is not divisible by "
            f"num_future_frames={num_frames}."
        )
    tokens_per_frame = num_tokens // num_frames
    grid = int(math.isqrt(tokens_per_frame))
    if grid * grid != tokens_per_frame:
        raise ValueError(
            f"tokens per future frame {tokens_per_frame} is not a perfect "
            f"square; 2D positional encoding needs a square merged grid."
        )
    if dim % 4 != 0:
        raise ValueError(
            f"input_embedding_dim={dim} must be divisible by 4 for 2D sin-cos encoding."
        )
    # Qwen visual tokens arrive row-major over the merged grid — see the
    # h_index/w_index construction in Qwen3VL's get_rope_index.
    slot_ids = torch.arange(tokens_per_frame)
    sincos_hw = SinusoidalPositionalEncoding(dim // 2)
    spatial = torch.cat(
        [
            sincos_hw((slot_ids // grid).unsqueeze(0).float()),
            sincos_hw((slot_ids % grid).unsqueeze(0).float()),
        ],
        dim=-1,
    )  # (1, tokens_per_frame, dim)
    if num_frames == 1:
        return spatial
    spatial = spatial.repeat(1, num_frames, 1)
    t_ids = torch.arange(num_frames).repeat_interleave(tokens_per_frame)
    temporal = SinusoidalPositionalEncoding(dim)(t_ids.unsqueeze(0).float())
    return spatial + temporal


def _action_self_attention_positions(
    num_layers: int, interval: int | None
) -> list[int]:
    if interval is None:
        return []

    interval = int(interval)
    if interval <= 0:
        raise ValueError(
            f"action_self_attention_interval must be a positive integer or None, got {interval}."
        )
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")

    positions = list(range(interval, num_layers + 1, interval))

    if not positions or positions[-1] != num_layers:
        positions.append(num_layers)

    return positions


def dit_token_offsets(
    *,
    has_state: bool,
    has_embodiment: bool,
    num_embodiment_tokens: int = 1,
    num_img_tokens: int = 0,
    action_horizon: int = 0,
) -> tuple[int, int, int]:
    """Offsets for ``[state?] [emb K?] [img T?] [action H]``.

    Returns ``(img_offset, action_offset, total_len)``.  ``img_offset`` is
    where the goal-image / future-query block starts; it is unused when
    ``num_img_tokens == 0``.
    """
    emb = 0
    if has_embodiment:
        emb = int(num_embodiment_tokens)
        if emb < 1:
            raise ValueError(
                f"num_embodiment_tokens must be >= 1 when has_embodiment, got {emb}."
            )
    prefix = int(bool(has_state)) + emb
    img_tokens = int(num_img_tokens)
    if img_tokens < 0:
        raise ValueError(f"num_img_tokens must be >= 0, got {img_tokens}.")
    horizon = int(action_horizon)
    if horizon < 0:
        raise ValueError(f"action_horizon must be >= 0, got {horizon}.")
    return prefix, prefix + img_tokens, prefix + img_tokens + horizon


# Default DiT config for Qwen2.5-VL (overridden at runtime by populate_layerwise_dit_cfg).
DiTConfig = {
    "num_layers": 36,
    "input_embedding_dim": 2048,
    "attention_head_dim": 64,
    "num_attention_heads": 32,
}


class LayerwiseFlowmatchingActionHead(nn.Module):
    """Layer-wise cross-attention DiT action head."""

    def __init__(
        self,
        global_config,
        **kwargs,
    ):
        super().__init__()
        action_config = global_config.framework.action_model
        diffusion_model_cfg = action_config.diffusion_model_cfg

        # Pure consumer: trust diffusion_model_cfg. Apply DiTConfig only as a
        # fallback for keys the framework forgot to set.
        for k, v in DiTConfig.items():
            if diffusion_model_cfg.get(k, None) is None:
                diffusion_model_cfg[k] = v

        # Build a plain dict view and drop framework-side hints that are NOT
        # DiT constructor kwargs (e.g. `action_dit_hidden_dim`).
        _DIT_NON_KWARGS = {
            "action_dit_hidden_dim",
            "action_self_attention_interval",
        }
        diffusion_model_cfg_kwargs = {
            k: v for k, v in diffusion_model_cfg.items() if k not in _DIT_NON_KWARGS
        }

        self.input_embedding_dim = diffusion_model_cfg_kwargs["input_embedding_dim"]
        self.model = DiT(**diffusion_model_cfg_kwargs)
        self.action_self_attention_positions = _action_self_attention_positions(
            num_layers=len(self.model.transformer_blocks),
            interval=diffusion_model_cfg.get("action_self_attention_interval", None),
        )
        self._action_self_attention_position_to_block_idx = {
            position: block_idx
            for block_idx, position in enumerate(self.action_self_attention_positions)
        }
        self.action_self_attention_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.model.inner_dim,
                    self.model.config.num_attention_heads,
                    self.model.config.attention_head_dim,
                    dropout=self.model.config.dropout,
                    activation_fn=self.model.config.activation_fn,
                    attention_bias=self.model.config.attention_bias,
                    upcast_attention=self.model.config.upcast_attention,
                    norm_type=self.model.config.norm_type,
                    norm_elementwise_affine=self.model.config.norm_elementwise_affine,
                    norm_eps=self.model.config.norm_eps,
                    positional_embeddings=self.model.config.positional_embeddings,
                    num_positional_embeddings=self.model.config.max_num_positional_embeddings,
                    final_dropout=self.model.config.final_dropout,
                    cross_attention_dim=None,
                )
                for _ in self.action_self_attention_positions
            ]
        )

        # The layerwise loop bypasses DiT.forward and with it the DiT exit
        # (norm_out + timestep adaLN from proj_out_1).  Without it the output
        # heads read the raw pre-norm residual stream, whose scale is free to
        # drift.  Off by default so existing checkpoints load unchanged.
        self._layerwise_final_norm = bool(
            action_config.get("layerwise_final_norm", False)
        )
        self._last_diag: dict[str, torch.Tensor] | None = None

        self.dit_out_hidden_size = self.input_embedding_dim
        self.action_dim = action_config.action_dim
        self.action_loss_groups = validate_action_loss_groups(
            action_config.get("action_loss_groups", []), self.action_dim
        )
        self.action_horizon = int(action_config.action_horizon)
        self.num_inference_timesteps = action_config.num_inference_timesteps

        self.state_encoder = (
            MLP(
                input_dim=action_config.state_dim,
                output_dim=self.input_embedding_dim,
            )
            if action_config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(
            action_dim=action_config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        # LDA-style video-gen slots: a (horizon, D_dit) table, not encoder(0).
        # Only training rows with an all-False action_mask use it.  Inference
        # and every supervised row still go through action_encoder.
        self._use_action_learnable_tokens = bool(
            action_config.get("use_action_learnable_tokens", False)
        )
        if self._use_action_learnable_tokens:
            self.action_learnable_tokens = nn.Embedding(
                self.action_horizon, self.input_embedding_dim
            )
            nn.init.normal_(self.action_learnable_tokens.weight, mean=0.0, std=0.02)
        else:
            self.action_learnable_tokens = None
        # Same idea for the single state slot: keep the length so mixed
        # batches align, but do not send 32-D zeros through state_encoder.
        # Defaults to the action-table flag when unset.
        _state_table = action_config.get("use_state_learnable_tokens", None)
        self._use_state_learnable_tokens = (
            bool(_state_table)
            if _state_table is not None
            else bool(
                self._use_action_learnable_tokens and self.state_encoder is not None
            )
        )
        if self._use_state_learnable_tokens:
            if self.state_encoder is None:
                raise ValueError(
                    "use_state_learnable_tokens=True requires action_model.state_dim > 0."
                )
            self.state_learnable_tokens = nn.Embedding(1, self.input_embedding_dim)
            nn.init.normal_(self.state_learnable_tokens.weight, mean=0.0, std=0.02)
        else:
            self.state_learnable_tokens = None
        self.action_decoder = MLP(
            input_dim=self.input_embedding_dim,
            hidden_dim=1024,
            output_dim=self.action_dim,
        )
        self.hand_proxy_dim = int(action_config.get("hand_proxy_dim", 0) or 0)
        self.hand_proxy_decoder = (
            MLP(
                input_dim=self.input_embedding_dim,
                hidden_dim=1024,
                output_dim=self.hand_proxy_dim,
            )
            if self.hand_proxy_dim > 0
            else None
        )
        self._use_embodiment_tokens = bool(
            action_config.get("use_embodiment_tokens", False)
        )
        self._use_future_vision_tokens = bool(
            action_config.get("use_future_vision_tokens", True)
        )
        # When True, the image slots are a flow-matching target
        # (noisy_img → clean goal_img_tokens).  They sit *after* the K-token
        # embodiment block when that flag is also on:
        #   [state?] [emb K?] [noisy_img T | future T?] [action H]
        self._use_goal_img_flow = bool(action_config.get("use_goal_img_flow", False))
        # Overwritten by _register_goal_img_target_space; predeclared so the
        # non-goal-img paths can branch on it without an attribute check.
        self._target_flow_space = "pca"

        self.embodiment_tokens = None
        self.embodiment_learnable_tokens = None
        self.future_tokens = None
        self._tokens_per_embodiment = int(
            action_config.get("tokens_per_embodiment", 32) or 0
        )
        if self._use_embodiment_tokens:
            # S1-B style: each domain_id owns K independent rows, not one
            # token copied K times.  K is *not* num_target_vision_tokens —
            # that length is the goal-image / DINO block.
            num_embodiments = int(action_config["num_embodiments"])
            if num_embodiments <= 0:
                raise ValueError(
                    "use_embodiment_tokens=True requires num_embodiments > 0."
                )
            if self._tokens_per_embodiment < 1:
                raise ValueError(
                    "use_embodiment_tokens=True requires tokens_per_embodiment >= 1."
                )
            self.embodiment_tokens = nn.Embedding(
                num_embodiments * self._tokens_per_embodiment,
                self.input_embedding_dim,
            )
            nn.init.normal_(self.embodiment_tokens.weight, mean=0.0, std=0.02)
            if bool(action_config.get("use_embodiment_learnable_tokens", False)):
                self.embodiment_learnable_tokens = nn.Embedding(
                    self._tokens_per_embodiment, self.input_embedding_dim
                )
                nn.init.normal_(
                    self.embodiment_learnable_tokens.weight, mean=0.0, std=0.02
                )

        if self._use_goal_img_flow:
            self._register_goal_img_target_space(action_config)

            # Fixed 2D sin-cos encoding for the image prefix slots. Without it
            # the DiT is permutation-equivariant over those slots: at inference
            # they start as iid Gaussian, so no slot can be tied to a specific
            # patch of the goal frame.  T=1 keeps the original square-grid
            # encoding bit-identical; T>1 tiles that grid and adds a temporal
            # sin-cos so 192 tokens (3 x 8x8) are not required to be square.
            self.register_buffer(
                "img_pos_embed",
                _build_img_pos_embed(
                    num_tokens=int(action_config.num_target_vision_tokens),
                    dim=self.input_embedding_dim,
                    num_frames=int(action_config.get("num_future_frames", 1) or 1),
                    num_views=3 if action_config.get("use_wrist_dino", False) else 1,
                ),
                persistent=False,
            )
        elif self._use_future_vision_tokens:
            # Static learnable embeddings (original starVLA behaviour).
            # Not built alongside goal-image: those slots *are* the regression
            # space, so a second 64-token query table would be dead weight.
            self.future_tokens = nn.Embedding(
                action_config.num_target_vision_tokens, self.input_embedding_dim
            )
            nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        if action_config.add_pos_embed:
            self.position_embedding = nn.Embedding(
                action_config.max_seq_len, self.input_embedding_dim
            )
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(
            action_config.noise_beta_alpha, action_config.noise_beta_beta
        )
        self.num_timestep_buckets = action_config.num_timestep_buckets
        self.config = action_config

        # Optional per-VLM-layer encoder projection. starVLA Pi feeds the DiT
        # the VLM's already-RMSNormed last hidden state directly, so no
        # projection / norm is needed. When the framework requests downsampling
        # via ``build_encoder_proj``, we register a per-layer
        # LayerNorm + Linear module here so the cross-attn invariant
        # ("encoder_hidden_states is normalized") is preserved.
        self.encoder_proj: nn.ModuleList | None = None

    def _register_goal_img_target_space(self, action_config) -> None:
        """Register the frozen map from goal-image tokens to flow targets.

        Two spaces are supported, selected by ``target_flow_space``:

        ``"pca"`` (the original path, VLM-self target)
            The target is ``u = scale * proj @ (z - mean)`` with ``proj`` the
            top-``input_embedding_dim`` PCA basis, so the flow runs directly in
            the DiT's own width and no projection surrounds the DiT.

        ``"native"`` (external encoders)
            The flow runs in the encoder's own width ``D_z``, with the target
            only centered and scaled per channel, and learnable projections on
            the DiT's input and output.  PCA cannot be reused here because it
            only reduces, and ``D_z < input_embedding_dim`` for most external
            encoders (DINOv3-S is 384).  Zero-padding up to the DiT width
            instead would leave ``1 - D_z/width`` of each token as dimensions
            whose flow target is pure noise -- an irreducible loss floor that
            varies *with D_z*, i.e. precisely along the axis being compared.

        In both cases the map is frozen buffers, never parameters.  A trainable
        map on the *target* side admits a degenerate optimum: with ``u = W z``,
        driving ``W -> 0`` makes the target ``v = u - eps`` collapse to
        ``-eps = -x_t / (1 - t)``, an exact linear function of the DiT input, so
        the loss reaches 0 with nothing learned.  The ``native`` projections are
        safe because they sit on the DiT's input/output rather than the target:
        shrinking the output projection leaves ``||v||^2``, not zero.  Buffers
        also keep the map out of the optimizer, weight decay, and DDP/FSDP
        gradient machinery, while still travelling with the checkpoint.
        """
        self._target_flow_space = str(
            action_config.get("target_flow_space", "pca") or "pca"
        )
        if self._target_flow_space not in ("pca", "native"):
            raise ValueError(
                f"target_flow_space must be 'pca' or 'native', got "
                f"{self._target_flow_space!r}."
            )
        if self._target_flow_space == "native":
            self._register_native_target_space(action_config)
            return

        stats_path = str(action_config.get("goal_img_stats_path", "") or "")
        if not stats_path:
            raise ValueError(
                "use_goal_img_flow=True requires action_model.goal_img_stats_path; "
                "generate it with scripts/compute_goal_img_stats.py."
            )
        stats = torch.load(stats_path, map_location="cpu", weights_only=True)

        mean = stats["mean"].float().flatten()
        proj = stats["proj"].float()
        scale = stats["scale"].float().reshape(())

        vlm_hidden_dim = int(action_config.get("goal_img_vlm_dim", 0) or 0) or int(
            mean.numel()
        )
        expected = (self.input_embedding_dim, vlm_hidden_dim)
        if tuple(proj.shape) != expected:
            raise ValueError(
                f"goal_img_stats 'proj' has shape {tuple(proj.shape)}, expected "
                f"{expected} (input_embedding_dim, goal_img_vlm_dim). Re-run "
                f"compute_goal_img_stats.py with --target-dim "
                f"{self.input_embedding_dim}."
            )
        if mean.numel() != vlm_hidden_dim:
            raise ValueError(
                f"goal_img_stats 'mean' has {mean.numel()} entries, expected "
                f"{vlm_hidden_dim}."
            )

        self.register_buffer("goal_img_mean", mean)
        self.register_buffer("goal_img_proj_w", proj)
        self.register_buffer("goal_img_scale", scale)

    def _register_native_target_space(self, action_config) -> None:
        """Set up a flow that runs in the target encoder's own width.

        ``target_standardize`` defaults to False, matching LDA-1B, which mixes
        raw encoder features straight into the flow.

        Turning it on is a live ablation.  The noise side of the flow has a
        fixed scale (unit-variance Gaussian) while the encoder side does not:
        measured on real goal frames, the part of a frozen DINOv3-S token that
        varies with the image has norm 3.63 against 19.6 for the noise it is
        mixed with, so the DiT recovers a signal at a fifth of the amplitude of
        its own noise.  Standardizing lifts the same information to 19.4 via an
        affine, invertible map.  Whether that helps in practice is untested
        here -- LDA reached its reported numbers without it.
        """
        target_dim = int(action_config.get("target_encoder_dim", 0) or 0)
        if target_dim <= 0:
            raise ValueError(
                "target_flow_space='native' requires action_model.target_encoder_dim "
                "(the encoder's feature width, e.g. 384 for DINOv3-ViT-S)."
            )
        self._target_dim = target_dim
        self._target_standardize = bool(action_config.get("target_standardize", False))

        if self._target_standardize:
            stats_path = str(action_config.get("goal_img_stats_path", "") or "")
            if not stats_path:
                raise ValueError(
                    "target_standardize=True requires action_model.goal_img_stats_path; "
                    "generate it with scripts/compute_goal_img_stats.py --mode standardize."
                )
            stats = torch.load(stats_path, map_location="cpu", weights_only=True)
            mean = stats["mean"].float().flatten()
            std = stats["std"].float().flatten()
            if mean.numel() != target_dim or std.numel() != target_dim:
                raise ValueError(
                    f"goal_img_stats mean/std have {mean.numel()}/{std.numel()} "
                    f"entries, expected target_encoder_dim={target_dim}. The stats "
                    f"file must be built with the same encoder as the run."
                )
            self.register_buffer("goal_img_mean", mean)
            self.register_buffer("goal_img_std", std.clamp(min=1e-6))

        # Bridges between the target space and the DiT.  Learnable, and safe to
        # be so: both sit on the DiT side of the loss, never on the target.
        self.img_in_proj = nn.Linear(target_dim, self.input_embedding_dim)
        self.img_out_proj = nn.Linear(self.input_embedding_dim, target_dim)

    def _project_goal_img(self, goal_img_tokens: torch.Tensor) -> torch.Tensor:
        """Map raw goal tokens into the frozen flow target space.

        Detached here rather than trusting the caller.  Every producer of these
        tokens is supposed to hand over a constant, but there are now several of
        them (the VLM-self path and each external encoder); enforcing it at the
        one place the target is built means a future producer that forgets
        cannot silently let img_loss pull its encoder toward representations
        that happen to be easy to predict.
        """
        tokens = goal_img_tokens.detach().float()
        if self._target_flow_space == "native":
            if self._target_standardize:
                tokens = (
                    tokens - self.goal_img_mean.float()
                ) / self.goal_img_std.float()
            return tokens
        centered = tokens - self.goal_img_mean.float()
        return (
            F.linear(centered, self.goal_img_proj_w.float())
            * self.goal_img_scale.float()
        )

    def _lookup_embodiment_tokens(
        self, domain_ids: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """S1-B lookup: domain ``i`` takes rows ``[iK, iK+K)``."""
        ids = domain_ids.to(device=device, dtype=torch.long).reshape(-1, 1)
        k = self._tokens_per_embodiment
        offsets = torch.arange(k, device=device).unsqueeze(0)
        return self.embodiment_tokens(ids * k + offsets)

    def _encode_embodiment_slots(
        self,
        B: int,
        device: torch.device,
        domain_ids: torch.Tensor | None,
        action_mask_3d: torch.Tensor | None,
    ) -> torch.Tensor:
        """``[B, K, D]`` prefix: domain table, or the no-action learnable block.

        Vision-only rows (all-False ``action_mask``) must not write into the
        ego / gripper tables.  They share one ``Embedding(K, D)`` the same
        way unsupervised action / state slots use their learnable tables.
        """
        no_action = None
        if action_mask_3d is not None and self.embodiment_learnable_tokens is not None:
            no_action = self._rows_without_action(action_mask_3d)
        if no_action is not None and bool(no_action.all()):
            return self.embodiment_learnable_tokens.weight.unsqueeze(0).expand(
                B, -1, -1
            )
        if domain_ids is None:
            raise ValueError(
                "use_embodiment_tokens=True requires domain_ids for rows "
                "that supervise action."
            )
        looked_up = self._lookup_embodiment_tokens(domain_ids, device)
        if no_action is None or not bool(no_action.any()):
            return looked_up
        out = looked_up.clone()
        out[no_action] = self.embodiment_learnable_tokens.weight.to(dtype=out.dtype)
        return out

    def _dit_prefix_tokens(
        self,
        B: int,
        device: torch.device,
        domain_ids: torch.Tensor | None = None,
        noisy_img: torch.Tensor | None = None,
        action_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Build ``[emb K?] [noisy_img T | future T?]``. State is prepended later."""
        parts: list[torch.Tensor] = []
        if self.embodiment_tokens is not None:
            parts.append(
                self._encode_embodiment_slots(B, device, domain_ids, action_mask_3d)
            )
        if noisy_img is not None:
            if parts:
                parts[0] = parts[0].to(dtype=noisy_img.dtype, device=noisy_img.device)
            parts.append(noisy_img)
        elif self.future_tokens is not None:
            future = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
            if parts:
                parts[0] = parts[0].to(dtype=future.dtype, device=future.device)
            parts.append(future)
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=1)

    def _img_token_offset(self, state_features: torch.Tensor | None) -> int:
        img_offset, _, _ = dit_token_offsets(
            has_state=state_features is not None,
            has_embodiment=self.embodiment_tokens is not None,
            num_embodiment_tokens=self._tokens_per_embodiment,
        )
        return img_offset

    def _get_extra_tokens(
        self,
        B: int,
        device: torch.device,
        domain_ids: torch.Tensor | None = None,
        action_mask_3d: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Learnable prefix without a goal-image tensor (tests / infer)."""
        return self._dit_prefix_tokens(
            B, device, domain_ids, action_mask_3d=action_mask_3d
        )

    def _rows_without_action(self, action_mask_3d: torch.Tensor) -> torch.Tensor:
        """True for rows whose action_mask is all False (no supervised dims)."""
        return ~action_mask_3d.bool().any(dim=(-1, -2))

    def _encode_action_slots(
        self,
        noisy_trajectory: torch.Tensor,
        t_discretized: torch.Tensor,
        action_mask_3d: torch.Tensor,
    ) -> torch.Tensor:
        """Map each row's action slots into DiT width.

        Supervised rows: ``action_encoder(noisy_action, t)``, same as before.
        Unsupervised rows (MI / video-gen): LDA's ``Embedding(horizon, D)``
        table, expanded — the zeros never enter the shared encoder.

        The table is trained by ``img_loss`` through the inserted action
        self-attention (``action_self_attention_interval``).  Cross-attn to
        the VLM alone cannot move it: image slots never see action slots.
        """
        if self.action_learnable_tokens is None:
            return self.action_encoder(noisy_trajectory, t_discretized)

        no_action = self._rows_without_action(action_mask_3d)
        has_action = ~no_action
        if not no_action.any():
            return self.action_encoder(noisy_trajectory, t_discretized)

        B = noisy_trajectory.shape[0]
        out = noisy_trajectory.new_zeros(
            B, self.action_horizon, self.input_embedding_dim
        )
        table = self.action_learnable_tokens.weight.to(dtype=out.dtype)
        out[no_action] = table
        if has_action.any():
            idx = has_action.nonzero(as_tuple=True)[0]
            out[idx] = self.action_encoder(noisy_trajectory[idx], t_discretized[idx])
        return out

    def _encode_state_slots(
        self,
        state: torch.Tensor | None,
        action_mask_3d: torch.Tensor,
    ) -> torch.Tensor | None:
        """Map each row's state slot into DiT width.

        Supervised rows: ``state_encoder(state)``.  Unsupervised rows look up
        ``Embedding(1, D)`` so the shared MLP never sees the dummy zeros.
        """
        if state is None or self.state_encoder is None:
            return None
        if state.dim() == 2:
            state = state.unsqueeze(1)
        if self.state_learnable_tokens is None:
            return self.state_encoder(state)

        no_action = self._rows_without_action(action_mask_3d)
        if not no_action.any():
            return self.state_encoder(state)

        B = state.shape[0]
        out = state.new_zeros(B, 1, self.input_embedding_dim)
        out[no_action] = self.state_learnable_tokens.weight.to(dtype=out.dtype)
        has_action = ~no_action
        if has_action.any():
            idx = has_action.nonzero(as_tuple=True)[0]
            out[idx] = self.state_encoder(state[idx])
        return out

    def build_encoder_proj(
        self,
        in_dim: int,
        out_dim: int,
        num_layers: int,
        target_dtype: torch.dtype | None = None,
    ) -> None:
        """Register ``self.encoder_proj`` as ``num_layers`` independent
        ``nn.Linear`` blocks (one per picked VLM layer).

        starVLA Pi feeds DiT cross-attention raw transformer-block outputs
        (no norm); we keep the same convention here. ``target_dtype``
        (optional) casts the projection weights to match the VLM's weight
        dtype, mirroring ``model/base_model/pi/libra_pytorch.py``'s post-init
        dtype alignment.
        """
        blocks = []
        for _ in range(num_layers):
            ln_proj = nn.Linear(in_dim, out_dim)
            if target_dtype is not None:
                ln_proj = ln_proj.to(dtype=target_dtype)
            blocks.append(ln_proj)
        self.encoder_proj = nn.ModuleList(blocks)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.config.noise_s * (1 - sample)

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def _run_layerwise_transformer(
        self,
        hidden_states: torch.Tensor,
        vl_embs_list: list[torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
        temb: torch.Tensor,
        self_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        conditioning_batch = vl_embs_list[0].shape[0]
        repeats, remainder = divmod(hidden_states.shape[0], conditioning_batch)
        if (
            remainder
            or repeats < 1
            or (
                repeats != 1
                and not self.config.get("share_diffusion_conditioning", False)
            )
        ):
            raise ValueError(
                "DiT batch must match its conditioning or enabled diffusion repeats"
            )
        if any(h.shape[0] != conditioning_batch for h in vl_embs_list):
            raise ValueError(
                "All VLM conditioning layers must have the same batch size"
            )
        if (
            encoder_attention_mask is not None
            and encoder_attention_mask.shape[0] != conditioning_batch
        ):
            raise ValueError("Encoder attention mask must match the conditioning batch")
        compact = self.config.get("compact_wrist_dino", False)
        if compact and self_attention_mask is not None:
            # Each view is either wholly present or absent. Group equal masks
            # so dense kernels process only real tokens, without padding wrists.
            # Noise/dropout decisions have already been made for the full batch.
            valid = self_attention_mask[:, 0, :] == 0
            if repeats != 1:
                base_valid = valid[:conditioning_batch]
                if not torch.equal(valid, base_valid.repeat(repeats, 1)):
                    raise ValueError(
                        "Shared diffusion repeats must have identical view masks"
                    )
                valid = base_valid
            patterns, membership = torch.unique(valid, dim=0, return_inverse=True)
            model_output = torch.zeros_like(hidden_states)
            for group in range(patterns.shape[0]):
                rows = (membership == group).nonzero(as_tuple=True)[0]
                query_rows = (
                    (
                        rows[None, :]
                        + torch.arange(repeats, device=rows.device)[:, None]
                        * conditioning_batch
                    ).flatten()
                    if repeats != 1
                    else rows
                )
                positions = patterns[group].nonzero(as_tuple=True)[0]
                if positions.numel() == 0:
                    raise ValueError("A compact DiT sequence must contain valid tokens")
                group_output = self._run_transformer_blocks(
                    hidden_states.index_select(0, query_rows).index_select(
                        1, positions
                    ),
                    [h.index_select(0, rows) for h in vl_embs_list],
                    None
                    if encoder_attention_mask is None
                    else encoder_attention_mask.index_select(0, rows),
                    temb.index_select(0, query_rows),
                    position_ids=positions,
                    conditioning_repeats=repeats,
                )
                # Restore the external layout for the unchanged loss reduction.
                # Absent slots are never read by either supervised loss.
                model_output[query_rows[:, None], positions[None, :]] = group_output
        else:
            model_output = self._run_transformer_blocks(
                hidden_states,
                vl_embs_list,
                encoder_attention_mask,
                temb,
                self_attention_mask=self_attention_mask,
                conditioning_repeats=repeats,
            )
        if self.training:
            self._last_diag = {
                "dit_resid_rms": model_output.detach().float().pow(2).mean().sqrt()
            }
        if self._layerwise_final_norm:
            shift, scale = self.model.proj_out_1(F.silu(temb)).chunk(2, dim=1)
            model_output = (
                self.model.norm_out(model_output) * (1 + scale[:, None])
                + shift[:, None]
            )
        return model_output

    def _run_transformer_blocks(
        self,
        hidden_states: torch.Tensor,
        vl_embs_list: list[torch.Tensor],
        encoder_attention_mask: torch.Tensor | None,
        temb: torch.Tensor,
        self_attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        conditioning_repeats: int = 1,
    ) -> torch.Tensor:
        if len(vl_embs_list) != len(self.model.transformer_blocks):
            raise ValueError(
                f"Expected {len(self.model.transformer_blocks)} VLM hidden-state "
                f"layers, got {len(vl_embs_list)}."
            )

        _interleave = self.model.config.interleave_self_attention
        checkpoint_mode = self.config.get("checkpoint_mode") or os.environ.get(
            "S2_ACTION_CHECKPOINT_MODE", "blocks"
        )
        if checkpoint_mode not in {"blocks", "ffn", "hybrid", "none"}:
            raise ValueError("checkpoint_mode must be blocks, ffn, hybrid or none")
        use_checkpoint = (
            self.training
            and torch.is_grad_enabled()
            and self.model.gradient_checkpointing
            and checkpoint_mode != "none"
        )

        def run_block(block, hidden_states, **kwargs):
            block_mode = checkpoint_mode
            if block_mode == "hybrid":
                # Cross-attention retains large VLM K/V activations unless the
                # whole block is recomputed. Compact self-attention is smaller.
                block_mode = (
                    "ffn" if kwargs.get("encoder_hidden_states") is None else "blocks"
                )
            block.checkpoint_ffn = use_checkpoint and block_mode == "ffn"
            # This layerwise path bypasses DiT.forward. Honor the existing
            # trainer switch here, including the inserted self-attention blocks.
            # hidden_states must stay positional: torch checkpoint only stashes
            # CUDA RNG for devices of positional tensors, so an all-kwargs call
            # recomputes dropout with a different mask and corrupts gradients.
            if use_checkpoint and block_mode == "blocks":
                return checkpoint(block, hidden_states, use_reentrant=False, **kwargs)
            return block(hidden_states, **kwargs)

        model_output = hidden_states
        for layer_idx, layer in enumerate(self.model.transformer_blocks):
            is_self_attn_layer = _interleave and layer_idx % 2 == 1
            model_output = run_block(
                layer,
                hidden_states=model_output,
                encoder_hidden_states=None
                if is_self_attn_layer
                else vl_embs_list[layer_idx],
                encoder_attention_mask=self_attention_mask
                if is_self_attn_layer
                else encoder_attention_mask,
                temb=temb,
                position_ids=position_ids,
                conditioning_repeats=1 if is_self_attn_layer else conditioning_repeats,
            )

            block_idx = self._action_self_attention_position_to_block_idx.get(
                layer_idx + 1
            )
            if block_idx is not None:
                model_output = run_block(
                    self.action_self_attention_blocks[block_idx],
                    hidden_states=model_output,
                    encoder_hidden_states=None,
                    encoder_attention_mask=self_attention_mask,
                    temb=temb,
                    position_ids=position_ids,
                )
        return model_output

    def forward(
        self,
        vl_embs_list: list,
        actions: torch.Tensor,
        state: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        action_mask: torch.Tensor = None,
        domain_ids: torch.Tensor | None = None,
        goal_img_tokens: torch.Tensor | None = None,
        goal_img_token_mask: torch.Tensor | None = None,
        hand_proxy_target: torch.Tensor | None = None,
        hand_proxy_mask: torch.Tensor | None = None,
        state_keep_mask: torch.Tensor | None = None,
    ):
        """vl_embs_list: tensors of shape (B, seq_length, feature_dim), or base
        batch B/R when share_diffusion_conditioning is enabled for R repeats.
        actions: shape (B, action_horizon, D_action)
        encoder_attention_mask: optional bool tensor (B, seq_length), True=keep,
            False=mask. Applied to every per-layer cross-attn over vl_embs_list.
        action_mask: required bool tensor (B, D_action) or (B, T, D_action).
            True marks a supervised coordinate at that timestep.
            (supervised) action dim, False = layout-pad dim.
        state_keep_mask: optional bool tensor (B, 1, 1). False zeroes the
            complete encoded state token for that logical sample.
        goal_img_tokens: optional (B, T_v, D) tensor of goal-image visual
            token embeddings (detached, from VLM encoder).  Required when
            ``use_goal_img_flow=True``; ignored otherwise.
        """
        device = actions.device
        if action_mask is None:
            raise ValueError("action_mask is required for flow-matching training.")
        if action_mask.dim() not in (2, 3):
            raise ValueError(
                f"action_mask must be 2-D or 3-D, got shape {tuple(action_mask.shape)}."
            )
        expected = (
            (actions.shape[0], actions.shape[-1])
            if action_mask.dim() == 2
            else actions.shape
        )
        if tuple(action_mask.shape) != tuple(expected):
            raise ValueError(
                "action_mask shape must match batch/action dimensions: "
                f"expected {tuple(expected)}, got "
                f"{tuple(action_mask.shape)}."
            )
        # Keep layout-pad slots exactly zero throughout the diffusion path.
        action_mask_3d = (
            action_mask[:, None, :] if action_mask.dim() == 2 else action_mask
        ).to(device=device, dtype=actions.dtype)
        actions = actions * action_mask_3d
        B = actions.shape[0]

        # ── Shared diffusion timestep (coupled for image + action) ─────────
        noise_action = torch.randn(actions.shape, device=device, dtype=actions.dtype)
        noise_action = noise_action * action_mask_3d
        t = self.sample_time(B, device=device, dtype=actions.dtype)
        t = t[:, None, None]  # (B,1,1)

        noisy_trajectory = (1 - t) * noise_action + t * actions
        velocity_action = actions - noise_action

        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self._encode_action_slots(
            noisy_trajectory, t_discretized, action_mask_3d
        )

        # ── Goal-image flow-matching prefix ────────────────────────────────
        # When use_goal_img_flow=True and goal_img_tokens is provided, prepend
        # noisy goal-image tokens (same t, same noise schedule) so that the DiT
        # jointly denoises image and action with a shared velocity field.
        noisy_img = None
        noise_img = None
        goal_img_projected = None
        if self._use_goal_img_flow and goal_img_tokens is not None:
            if goal_img_tokens.shape[1] != self.config.num_target_vision_tokens:
                raise ValueError(
                    "Goal-image token count does not match the configured layout"
                )
            if self.config.get("use_wrist_dino", False) and goal_img_token_mask is None:
                raise ValueError("Multiview DINO training requires goal_img_token_mask")
            if goal_img_token_mask is not None:
                if goal_img_token_mask.shape != goal_img_tokens.shape[:2]:
                    raise ValueError(
                        "goal_img_token_mask must have shape (B, image_tokens)"
                    )
                goal_img_token_mask = goal_img_token_mask.to(
                    device=device, dtype=torch.bool
                )
                goal_img_tokens = goal_img_tokens.masked_fill(
                    ~goal_img_token_mask[..., None], 0
                )
            # Frozen, centered, unit-scale target on the same footing as the
            # unit-variance flow noise below.  Width is input_embedding_dim in
            # "pca" mode and the encoder's D_z in "native" mode.
            goal_img_projected = self._project_goal_img(goal_img_tokens)
            noise_img = torch.randn_like(goal_img_projected)
            noisy_img = (1 - t) * noise_img + t * goal_img_projected
            if self._target_flow_space == "native":
                # Lift into the DiT's width first: the positional encoding has
                # to be added in the space the DiT actually attends over, and
                # the flow itself stays in the target space so the Euler
                # updates at inference integrate in that space too.
                noisy_img = self.img_in_proj(
                    noisy_img.to(self.img_in_proj.weight.dtype)
                )
            # Safe to fold in place: the flow target below is built from
            # goal_img_projected and noise_img, so it never sees the encoding.
            noisy_img = noisy_img + self.img_pos_embed.to(noisy_img.dtype)
            if goal_img_token_mask is not None:
                noisy_img = noisy_img.masked_fill(~goal_img_token_mask[..., None], 0)

        # Embed state. MI rows use the 1×D table when it is enabled; then
        # drop the whole token for sampled logical examples (training-only).
        state_features = self._encode_state_slots(state, action_mask_3d)
        if state_features is not None:
            state_features = apply_state_keep_mask(state_features, state_keep_mask)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                action_features.shape[1], dtype=torch.long, device=device
            )
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Build full sequence: [state?] [emb K?] [img T?] [action]
        extra_toks = self._dit_prefix_tokens(
            B,
            device,
            domain_ids,
            noisy_img=noisy_img,
            action_mask_3d=action_mask_3d,
        )

        if state_features is None and extra_toks is None:
            sa_embs = action_features
        elif state_features is None:
            sa_embs = torch.cat((extra_toks, action_features), dim=1)
        elif extra_toks is None:
            sa_embs = torch.cat((state_features, action_features), dim=1)
        else:
            sa_embs = torch.cat((state_features, extra_toks, action_features), dim=1)

        # Missing/dropped future views are never keys/values in any DiT self
        # attention. A loss-only mask would still leak noisy future targets.
        self_attention_mask = None
        if noisy_img is not None and goal_img_token_mask is not None:
            valid_tokens = torch.ones(
                sa_embs.shape[:2], dtype=torch.bool, device=device
            )
            offset = self._img_token_offset(state_features)
            valid_tokens[:, offset : offset + noisy_img.shape[1]] = goal_img_token_mask
            self_attention_mask = torch.zeros(
                B, 1, sa_embs.shape[1], dtype=sa_embs.dtype, device=device
            ).masked_fill(~valid_tokens[:, None, :], torch.finfo(sa_embs.dtype).min)

        # Encode timesteps
        temb = self.model.timestep_encoder(t_discretized)

        # Layerwise cross-attention with optional inserted action self-attention.
        model_output = self._run_layerwise_transformer(
            hidden_states=sa_embs,
            vl_embs_list=vl_embs_list,
            encoder_attention_mask=encoder_attention_mask,
            temb=temb,
            self_attention_mask=self_attention_mask,
        )

        # ── Action loss ─────────────────────────────────────────────────────
        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1] :]
        if self.training and self._last_diag is not None:
            self._last_diag["head_in_rms"] = (
                model_output[:, -actions.shape[1] :]
                .detach()
                .float()
                .pow(2)
                .mean()
                .sqrt()
            )

        mask = action_mask_3d.to(pred_actions.dtype)  # (B, 1, D)
        if self.action_loss_groups:
            action_loss, group_metrics = grouped_flow_matching_loss(
                pred_actions, velocity_action, mask, self.action_loss_groups
            )
            if self.training:
                if self._last_diag is None:
                    self._last_diag = {}
                self._last_diag.update(group_metrics)
        else:
            sq = (pred_actions - velocity_action) ** 2  # (B, T, D)
            weighted = sq * mask
            denom = mask.expand_as(sq).sum().clamp(min=1.0)
            action_loss = weighted.sum() / denom

        # ── Image flow loss (only when goal_img_tokens provided) ────────────
        # Image-prefix output lives at model_output[:, offset:offset+T_v].
        # offset = int(state) + K*int(embodiment), then the T_v goal-image slots.
        img_loss = None
        if noisy_img is not None and noise_img is not None:
            img_prefix_len = noisy_img.shape[1]
            img_offset = self._img_token_offset(state_features)
            img_out = model_output[
                :, img_offset : img_offset + img_prefix_len, :
            ]  # (B, T_v, input_embedding_dim)
            if self._target_flow_space == "native":
                # Back to the target space, so the loss is measured where the
                # flow lives rather than in the DiT's width.
                img_out = self.img_out_proj(img_out.to(self.img_out_proj.weight.dtype))
            velocity_img = goal_img_projected - noise_img
            img_loss = (
                F.mse_loss(img_out.float(), velocity_img.float())
                if goal_img_token_mask is None
                else masked_image_flow_loss(img_out, velocity_img, goal_img_token_mask)
            )

        hand_proxy_loss = None
        if hand_proxy_target is not None:
            if self.hand_proxy_decoder is None:
                raise ValueError("hand proxy target provided but hand_proxy_dim=0")
            proxy_pred = self.hand_proxy_decoder(model_output)[:, -actions.shape[1] :]
            if proxy_pred.shape != hand_proxy_target.shape:
                raise ValueError(
                    f"hand proxy shape mismatch: pred={tuple(proxy_pred.shape)} "
                    f"target={tuple(hand_proxy_target.shape)}"
                )
            if hand_proxy_mask is None or hand_proxy_mask.shape != (
                hand_proxy_target.shape[0],
                hand_proxy_target.shape[1],
                2,
            ):
                raise ValueError(
                    "hand_proxy_mask must have shape (B, horizon, 2), got "
                    f"{None if hand_proxy_mask is None else tuple(hand_proxy_mask.shape)}"
                )
            proxy_dim_mask = torch.cat(
                [
                    hand_proxy_mask[..., :1].expand(*hand_proxy_mask.shape[:-1], 60),
                    hand_proxy_mask[..., 1:2].expand(*hand_proxy_mask.shape[:-1], 60),
                ],
                dim=-1,
            ).to(device=proxy_pred.device, dtype=proxy_pred.dtype)
            proxy_sq = (proxy_pred - hand_proxy_target) ** 2 * proxy_dim_mask
            hand_proxy_loss = proxy_sq.sum() / proxy_dim_mask.sum().clamp_min(1.0)

        return action_loss, img_loss, hand_proxy_loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs_list: list,
        state: torch.Tensor = None,
        encoder_attention_mask: torch.Tensor = None,
        domain_ids: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        return_img_slots: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        # Set initial actions as the sampled noise.
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        dtype = vl_embs_list[0].dtype
        if action_mask is None:
            raise ValueError("action_mask is required for flow-matching inference.")
        if action_mask.shape != (batch_size, self.action_dim):
            raise ValueError(
                "action_mask shape must be (batch_size, action_dim): "
                f"expected {(batch_size, self.action_dim)}, got "
                f"{tuple(action_mask.shape)}."
            )
        action_mask_3d = action_mask[:, None, :].to(device=device, dtype=dtype)
        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=dtype,
            device=device,
        )
        actions = actions * action_mask_3d

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        # When use_goal_img_flow is active, image prefix slots are also
        # denoised jointly from pure noise — same step schedule as actions.
        img_slots = None
        if self._use_goal_img_flow:
            T_v = self.config.num_target_vision_tokens
            # Integrate in whichever space the flow was trained in.
            D = (
                self._target_dim
                if self._target_flow_space == "native"
                else self.input_embedding_dim
            )
            img_slots = torch.randn(
                size=(batch_size, T_v, D), dtype=dtype, device=device
            )

        state_features = self.state_encoder(state) if state is not None else None

        for t in range(num_steps):
            t_cont = t / float(num_steps)
            t_discretized_int = int(t_cont * self.num_timestep_buckets)
            timesteps_tensor = torch.full(
                size=(batch_size,),
                fill_value=t_discretized_int,
                device=device,
                dtype=torch.long,
            )

            action_features = self.action_encoder(actions, timesteps_tensor)

            if self.config.add_pos_embed:
                pos_ids = torch.arange(
                    action_features.shape[1], dtype=torch.long, device=device
                )
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Feed the encoding into the DiT only; img_slots stays in the
            # un-encoded target space so the Euler updates below integrate
            # cleanly.  Mirrors the training forward: lift, then encode.
            noisy_img = None
            if img_slots is not None:
                img_toks = (
                    self.img_in_proj(img_slots.to(self.img_in_proj.weight.dtype))
                    if self._target_flow_space == "native"
                    else img_slots
                )
                noisy_img = img_toks + self.img_pos_embed.to(img_toks.dtype)
            extra_toks = self._dit_prefix_tokens(
                batch_size,
                device,
                domain_ids,
                noisy_img=noisy_img,
                action_mask_3d=action_mask_3d,
            )
            if state_features is None and extra_toks is None:
                sa_embs = action_features
            elif state_features is None:
                sa_embs = torch.cat((extra_toks, action_features), dim=1)
            elif extra_toks is None:
                sa_embs = torch.cat((state_features, action_features), dim=1)
            else:
                sa_embs = torch.cat(
                    (state_features, extra_toks, action_features), dim=1
                )

            temb = self.model.timestep_encoder(timesteps_tensor)

            model_output = self._run_layerwise_transformer(
                hidden_states=sa_embs,
                vl_embs_list=vl_embs_list,
                encoder_attention_mask=encoder_attention_mask,
                temb=temb,
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.action_horizon :]
            # Decoder pad coordinates never become diffusion state or control.
            actions = (actions + dt * pred_velocity) * action_mask_3d

            # Advance image slots along their denoising trajectory so the
            # next step sees them at the correct noise level.
            if img_slots is not None:
                img_offset = self._img_token_offset(state_features)
                img_out = model_output[
                    :,
                    img_offset : img_offset + self.config.num_target_vision_tokens,
                    :,
                ]
                if self._target_flow_space == "native":
                    img_out = self.img_out_proj(
                        img_out.to(self.img_out_proj.weight.dtype)
                    )
                img_slots = img_slots + dt * img_out.to(img_slots.dtype)

        if return_img_slots:
            return actions, img_slots
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def get_action_model(config=None):
    """Factory: build LayerwiseFlowmatchingActionHead from global framework config."""
    return LayerwiseFlowmatchingActionHead(global_config=config)
