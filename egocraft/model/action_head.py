# Copyright 2026 The EgoCraft Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Layerwise flow-matching action expert.

Every DiT block cross-attends to one Qwen3.5-VL layer. The DiT blocks follow the
GR00T N1.5 flow-matching head (NVIDIA, Apache-2.0); the layerwise head that
cross-attends one DiT block per VLM layer follows starVLA's QwenPI.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import Tensor, nn
from torch.distributions import Beta
from torch.utils.checkpoint import checkpoint

CHECKPOINT_MODES = ("ffn", "blocks", "none")


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


class SinusoidalPositionalEncoding(nn.Module):
    """Sin/cos encoding of shape ``(B, T, dim)`` for positions of shape ``(B, T)``."""

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps: Tensor) -> Tensor:
        timesteps = timesteps.float()
        half_dim = self.embedding_dim // 2
        exponent = -torch.arange(half_dim, dtype=torch.float, device=timesteps.device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        freqs = timesteps.unsqueeze(-1) * exponent.exp()
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1)


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps: Tensor) -> Tensor:
        dtype = next(self.parameters()).dtype
        return self.timestep_embedder(self.time_proj(timesteps).to(dtype))


class AdaLayerNorm(nn.Module):
    def __init__(self, embedding_dim: int, norm_eps: float = 1e-5):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim * 2)
        self.norm = nn.LayerNorm(embedding_dim, norm_eps, elementwise_affine=False)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        scale, shift = self.linear(self.silu(temb)).chunk(2, dim=1)
        return self.norm(x) * (1 + scale[:, None]) + shift[:, None]


class BasicTransformerBlock(nn.Module):
    """AdaLN attention block. Cross-attention when ``cross_attention_dim`` is set."""

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout: float,
        cross_attention_dim: int | None = None,
        activation_fn: str = "gelu-approximate",
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.norm1 = AdaLayerNorm(dim, norm_eps)
        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=True,
            cross_attention_dim=cross_attention_dim,
            out_bias=True,
        )
        self.norm3 = nn.LayerNorm(dim, norm_eps, elementwise_affine=False)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn, final_dropout=True)
        self.final_dropout = nn.Dropout(dropout)
        self.checkpoint_ffn = False

    def forward(
        self,
        hidden_states: Tensor,
        temb: Tensor,
        encoder_hidden_states: Tensor | None = None,
        encoder_attention_mask: Tensor | None = None,
        conditioning_repeats: int = 1,
    ) -> Tensor:
        norm_hidden_states = self.norm1(hidden_states, temb)

        # Cross-attention queries are independent, so the diffusion repeats of one example
        # are concatenated along the query axis and the VLM keys/values are projected once.
        attention_input = norm_hidden_states
        if conditioning_repeats != 1:
            batch, tokens, width = norm_hidden_states.shape
            conditioning_batch = encoder_hidden_states.shape[0]
            if batch != conditioning_batch * conditioning_repeats:
                raise ValueError("Query batch must match the repeated conditioning batch.")
            attention_input = (
                norm_hidden_states.reshape(conditioning_repeats, conditioning_batch, tokens, width)
                .transpose(0, 1)
                .reshape(conditioning_batch, conditioning_repeats * tokens, width)
            )
        attn_output = self.attn1(
            attention_input,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        if conditioning_repeats != 1:
            attn_output = (
                attn_output.reshape(conditioning_batch, conditioning_repeats, tokens, width)
                .transpose(0, 1)
                .reshape(batch, tokens, width)
            )
        hidden_states = self.final_dropout(attn_output) + hidden_states

        norm_hidden_states = self.norm3(hidden_states)
        if self.checkpoint_ffn and self.training and torch.is_grad_enabled():
            ff_output = checkpoint(self.ff, norm_hidden_states, use_reentrant=False)
        else:
            ff_output = self.ff(norm_hidden_states)
        return ff_output + hidden_states


class DiT(nn.Module):
    """Timestep encoder plus the cross-attention blocks, one per VLM layer."""

    def __init__(self, num_layers: int, num_attention_heads: int, attention_head_dim: int, dropout: float):
        super().__init__()
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_encoder = TimestepEncoder(self.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    self.inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    dropout=dropout,
                    cross_attention_dim=self.inner_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.gradient_checkpointing = False


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions: Tensor, timesteps: Tensor) -> Tensor:
        _, horizon, _ = actions.shape
        timesteps = timesteps.unsqueeze(1).expand(-1, horizon)
        a_emb = self.layer1(actions)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)
        x = swish(self.layer2(torch.cat([a_emb, tau_emb], dim=-1)))
        return self.layer3(x)


def image_position_embedding(num_tokens: int, dim: int) -> Tensor:
    """2D sin-cos encoding over the square goal-token grid, row-major like the encoder output."""
    grid = math.isqrt(num_tokens)
    if grid * grid != num_tokens or dim % 4:
        raise ValueError(f"Need a square token grid and dim divisible by 4, got {num_tokens} and {dim}.")
    slot_ids = torch.arange(num_tokens)
    encoding = SinusoidalPositionalEncoding(dim // 2)
    return torch.cat(
        [
            encoding((slot_ids // grid).unsqueeze(0).float()),
            encoding((slot_ids % grid).unsqueeze(0).float()),
        ],
        dim=-1,
    )


class LayerwiseFlowMatchingHead(nn.Module):
    """Flow-matching action head with one DiT block per VLM layer.

    The DiT sequence is ``[state, goal-image tokens (optional), action chunk]``. Every
    ``self_attention_interval`` cross-attention blocks, an extra self-attention block
    mixes the whole sequence.
    """

    def __init__(
        self,
        *,
        vlm_hidden_dim: int,
        num_vlm_layers: int,
        hidden_dim: int,
        action_dim: int,
        state_dim: int,
        action_horizon: int,
        goal_token_dim: int = 0,
        num_goal_tokens: int = 0,
        attention_head_dim: int = 64,
        dropout: float = 0.2,
        self_attention_interval: int = 4,
        max_seq_len: int = 1024,
        noise_beta_alpha: float = 1.5,
        noise_beta_beta: float = 1.0,
        noise_s: float = 0.999,
        num_timestep_buckets: int = 1000,
        num_inference_steps: int = 4,
        checkpoint_mode: str = "ffn",
        vlm_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if checkpoint_mode not in CHECKPOINT_MODES:
            raise ValueError(f"checkpoint_mode must be one of {CHECKPOINT_MODES}, got {checkpoint_mode!r}.")
        self.input_embedding_dim = hidden_dim
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.num_goal_tokens = num_goal_tokens
        self.goal_token_dim = goal_token_dim
        self.noise_s = noise_s
        self.num_timestep_buckets = num_timestep_buckets
        self.num_inference_steps = num_inference_steps
        self.checkpoint_mode = checkpoint_mode

        self.model = DiT(num_vlm_layers, hidden_dim // attention_head_dim, attention_head_dim, dropout)
        positions = list(range(self_attention_interval, num_vlm_layers + 1, self_attention_interval))
        if not positions or positions[-1] != num_vlm_layers:
            positions.append(num_vlm_layers)
        self._self_attention_after = {position - 1: index for index, position in enumerate(positions)}
        self.action_self_attention_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(hidden_dim, hidden_dim // attention_head_dim, attention_head_dim, dropout)
                for _ in positions
            ]
        )

        self.state_encoder = MLP(state_dim, 1024, hidden_dim)
        self.action_encoder = ActionEncoder(action_dim, hidden_dim)
        self.action_decoder = MLP(hidden_dim, 1024, action_dim)
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        if num_goal_tokens:
            self.img_in_proj = nn.Linear(goal_token_dim, hidden_dim)
            self.img_out_proj = nn.Linear(hidden_dim, goal_token_dim)
            self.register_buffer(
                "img_pos_embed", image_position_embedding(num_goal_tokens, hidden_dim), persistent=False
            )
        # One projection per VLM layer, from the VLM width down to the DiT width.
        self.encoder_proj = nn.ModuleList(
            [nn.Linear(vlm_hidden_dim, hidden_dim, dtype=vlm_dtype) for _ in range(num_vlm_layers)]
        )
        self.beta_dist = Beta(noise_beta_alpha, noise_beta_beta)

    def sample_time(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.noise_s * (1 - sample)

    def _run_blocks(
        self,
        hidden_states: Tensor,
        vl_embs_list: list[Tensor],
        encoder_attention_mask: Tensor,
        temb: Tensor,
    ) -> Tensor:
        conditioning_batch = vl_embs_list[0].shape[0]
        repeats, remainder = divmod(hidden_states.shape[0], conditioning_batch)
        if remainder or repeats < 1:
            raise ValueError("The DiT batch must be a multiple of the conditioning batch.")
        if len(vl_embs_list) != len(self.model.transformer_blocks):
            raise ValueError(f"Expected {len(self.model.transformer_blocks)} VLM layers, got {len(vl_embs_list)}.")
        use_checkpoint = (
            self.training
            and torch.is_grad_enabled()
            and self.model.gradient_checkpointing
            and self.checkpoint_mode != "none"
        )

        def run_block(block: BasicTransformerBlock, hidden_states: Tensor, **kwargs) -> Tensor:
            block.checkpoint_ffn = use_checkpoint and self.checkpoint_mode == "ffn"
            # hidden_states stays positional: checkpoint only restores the CUDA RNG for
            # positional tensors, and dropout must replay the same mask.
            if use_checkpoint and self.checkpoint_mode == "blocks":
                return checkpoint(block, hidden_states, use_reentrant=False, **kwargs)
            return block(hidden_states, **kwargs)

        output = hidden_states
        for layer_idx, layer in enumerate(self.model.transformer_blocks):
            output = run_block(
                layer,
                output,
                temb=temb,
                encoder_hidden_states=vl_embs_list[layer_idx],
                encoder_attention_mask=encoder_attention_mask,
                conditioning_repeats=repeats,
            )
            block_idx = self._self_attention_after.get(layer_idx)
            if block_idx is not None:
                output = run_block(self.action_self_attention_blocks[block_idx], output, temb=temb)
        return output

    def _sequence(self, state_features: Tensor, goal_tokens: Tensor | None, action_features: Tensor) -> Tensor:
        positions = torch.arange(action_features.shape[1], dtype=torch.long, device=action_features.device)
        action_features = action_features + self.position_embedding(positions).unsqueeze(0)
        parts = (
            (state_features, action_features) if goal_tokens is None else (state_features, goal_tokens, action_features)
        )
        return torch.cat(parts, dim=1)

    def _embed_goal(self, goal: Tensor) -> Tensor:
        tokens = self.img_in_proj(goal.to(self.img_in_proj.weight.dtype))
        return tokens + self.img_pos_embed.to(tokens.dtype)

    def forward(
        self,
        vl_embs_list: list[Tensor],
        actions: Tensor,
        state: Tensor,
        state_keep_mask: Tensor | None,
        encoder_attention_mask: Tensor,
        action_mask: Tensor,
        goal_tokens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Return ``(action_loss, goal_loss)``; ``goal_loss`` is ``None`` without goal tokens.

        ``actions`` is ``(B, H, D)`` and ``action_mask`` ``(B, D)``; masked dims stay exactly zero.
        ``vl_embs_list`` may hold the base batch ``B / R`` when ``R`` diffusion repeats share it.
        ``state_keep_mask`` is ``(B, 1, 1)``; ``False`` zeroes the whole state token.
        """
        device = actions.device
        mask = action_mask[:, None, :].to(device=device, dtype=actions.dtype)
        actions = actions * mask
        batch_size = actions.shape[0]

        noise = torch.randn(actions.shape, device=device, dtype=actions.dtype) * mask
        t = self.sample_time(batch_size, device=device, dtype=actions.dtype)[:, None, None]
        noisy_actions = (1 - t) * noise + t * actions
        velocity = actions - noise
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_actions, t_discretized)

        noisy_goal = goal = goal_noise = None
        if self.num_goal_tokens:
            if goal_tokens is None:
                raise ValueError("This action head denoises goal-image tokens; pass goal_tokens.")
            goal = goal_tokens.detach().float()
            goal_noise = torch.randn_like(goal)
            noisy_goal = self._embed_goal((1 - t) * goal_noise + t * goal)

        state_features = self.state_encoder(state)
        if state_keep_mask is not None:
            state_features = state_features.masked_fill(~state_keep_mask.to(torch.bool), 0.0)

        sequence = self._sequence(state_features, noisy_goal, action_features)
        temb = self.model.timestep_encoder(t_discretized)
        output = self._run_blocks(sequence, vl_embs_list, encoder_attention_mask, temb)

        pred_actions = self.action_decoder(output)[:, -actions.shape[1] :]
        weights = mask.to(pred_actions.dtype)
        squared = (pred_actions - velocity) ** 2
        action_loss = (squared * weights).sum() / weights.expand_as(squared).sum().clamp(min=1.0)

        if goal is None:
            return action_loss, None
        goal_out = output[:, 1 : 1 + self.num_goal_tokens]
        goal_out = self.img_out_proj(goal_out.to(self.img_out_proj.weight.dtype))
        goal_loss = F.mse_loss(goal_out.float(), (goal - goal_noise).float())
        return action_loss, goal_loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs_list: list[Tensor],
        state: Tensor,
        encoder_attention_mask: Tensor,
        action_mask: Tensor,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Euler-integrate the action chunk (and goal tokens) from noise in ``num_inference_steps``."""
        batch_size = vl_embs_list[0].shape[0]
        device = vl_embs_list[0].device
        dtype = vl_embs_list[0].dtype
        mask = action_mask[:, None, :].to(device=device, dtype=dtype)
        if noise is None:
            noise = torch.randn((batch_size, self.action_horizon, self.action_dim), dtype=dtype, device=device)
        actions = noise.to(device=device, dtype=dtype) * mask
        goal = None
        if self.num_goal_tokens:
            goal = torch.randn((batch_size, self.num_goal_tokens, self.goal_token_dim), dtype=dtype, device=device)
        state_features = self.state_encoder(state)
        dt = 1.0 / self.num_inference_steps
        for step in range(self.num_inference_steps):
            t_discretized = int(step / float(self.num_inference_steps) * self.num_timestep_buckets)
            timesteps = torch.full((batch_size,), t_discretized, device=device, dtype=torch.long)
            action_features = self.action_encoder(actions, timesteps)
            goal_features = None if goal is None else self._embed_goal(goal)
            sequence = self._sequence(state_features, goal_features, action_features)
            temb = self.model.timestep_encoder(timesteps)
            output = self._run_blocks(sequence, vl_embs_list, encoder_attention_mask, temb)
            velocity = self.action_decoder(output)[:, -self.action_horizon :]
            actions = (actions + dt * velocity) * mask
            if goal is not None:
                goal_velocity = self.img_out_proj(
                    output[:, 1 : 1 + self.num_goal_tokens].to(self.img_out_proj.weight.dtype)
                )
                goal = goal + dt * goal_velocity.to(goal.dtype)
        return actions

    @property
    def dtype(self) -> torch.dtype:
        return next(iter(self.parameters())).dtype
