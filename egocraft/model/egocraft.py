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
"""EgoCraft: Qwen3.5-VL with a layerwise flow-matching action expert."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from .action_head import LayerwiseFlowMatchingHead
from .config import EgoCraftConfig
from .goal_encoder import DINOv3GoalEncoder
from .vlm import QwenVLInterface, load_processor

logger = logging.getLogger(__name__)

WEIGHTS_NAME = "model.safetensors"
VLM_DIR = "vlm"
GOAL_ENCODER_DIR = "goal_encoder"

# Module classes sharded as one FSDP unit each.
FSDP_WRAP_CLASSES = ("Qwen3_5DecoderLayer", "Qwen3_5VisionBlock", "BasicTransformerBlock")

# Key prefixes written by other trainers of the same network.
_FOREIGN_PREFIXES = ("module._task_model._backbone.", "_task_model._backbone.", "model.")
# Tensors EgoCraft does not use: frozen goal-encoder copies (restored from the Hub), the
# final-norm projection, and the learnable stand-ins for rows without action labels.
_UNUSED = (
    "goal_encoder.",
    "_target_encoder.",
    "action_model.model.proj_out_1.",
    "action_model.model.proj_out_2.",
    "action_model.action_learnable_tokens.",
    "action_model.state_learnable_tokens.",
)
_GOAL_FLOW = ("action_model.img_in_proj.", "action_model.img_out_proj.")


class EgoCraftModel(nn.Module):
    """Qwen3.5-VL backbone, layerwise flow-matching head and optional frozen DINOv3 goal encoder.

    Args:
        config: Model configuration.
        pretrained_backbones: Load the Qwen3.5-VL (and DINOv3) weights from their Hub ids. When
            False only their architectures are built, for loading a complete EgoCraft checkpoint.
        vlm_source: Directory or Hub id with the Qwen3.5-VL config, defaults to ``qwen_model_name``.
        goal_encoder_source: Same for the DINOv3 goal encoder.
    """

    def __init__(
        self,
        config: EgoCraftConfig,
        *,
        pretrained_backbones: bool = True,
        vlm_source: str | None = None,
        goal_encoder_source: str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.config = config
        self.qwen_vl_interface = QwenVLInterface(
            vlm_source or config.qwen_model_name,
            config.attn_implementation,
            dtype=dtype,
            pretrained=pretrained_backbones,
        )

        self.goal_encoder = None
        goal_dim = num_goal_tokens = 0
        if config.use_goal_image_flow:
            # The frozen encoder carries no trainable state, so its Hub weights are always used.
            self.goal_encoder = DINOv3GoalEncoder(
                goal_encoder_source or config.dino_model_name, image_size=config.goal_image_size
            )
            goal_dim, num_goal_tokens = self.goal_encoder.out_dim, self.goal_encoder.num_tokens

        self.action_model = LayerwiseFlowMatchingHead(
            vlm_hidden_dim=self.qwen_vl_interface.hidden_size,
            num_vlm_layers=self.qwen_vl_interface.num_layers,
            hidden_dim=config.action_expert_dim,
            action_dim=config.action_dim,
            state_dim=config.state_dim,
            action_horizon=config.chunk_size,
            goal_token_dim=goal_dim,
            num_goal_tokens=num_goal_tokens,
            attention_head_dim=config.attention_head_dim,
            dropout=config.dropout,
            self_attention_interval=config.self_attention_interval,
            num_inference_steps=config.num_inference_steps,
            checkpoint_mode=config.checkpoint_mode,
            vlm_dtype=dtype,
        )
        self.register_buffer("action_mask", torch.tensor(config.action_mask, dtype=torch.bool), persistent=False)
        # Tied parameters (Qwen's lm_head / embed_tokens) are stored once, under their first name.
        first_name: dict[int, str] = {}
        self._tied_aliases: dict[str, str] = {}
        for name, param in self.named_parameters(remove_duplicate=False):
            if id(param) in first_name:
                self._tied_aliases[name] = first_name[id(param)]
            else:
                first_name[id(param)] = name
        if config.gradient_checkpointing:
            self.qwen_vl_interface.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            self.action_model.model.gradient_checkpointing = True

    def _vlm_conditioning(self, qwen_inputs: dict[str, Tensor], **kwargs: Any) -> tuple[list[Tensor], Tensor]:
        """Per-layer VLM hidden states projected to the DiT width, and the key padding mask."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.qwen_vl_interface(
                **qwen_inputs, output_attentions=False, output_hidden_states=True, return_dict=True, **kwargs
            )
            hidden_states = outputs.hidden_states[1:]
            layers = [proj(hidden) for proj, hidden in zip(self.action_model.encoder_proj, hidden_states, strict=True)]
            attention_mask = qwen_inputs["attention_mask"]
            if attention_mask.shape[1] != hidden_states[-1].shape[1]:
                raise RuntimeError("Qwen attention_mask and hidden states have different lengths.")
        return layers, attention_mask.to(dtype=torch.bool)

    def forward(
        self,
        qwen_inputs: dict[str, Tensor],
        state: Tensor,
        actions: Tensor,
        goal_pixels: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Training losses for normalized ``state (B, 52)`` and ``actions (B, chunk_size, 52)``.

        Returns ``loss`` (action loss plus the weighted goal loss) and its parts.
        """
        layers, vl_mask = self._vlm_conditioning(qwen_inputs, logits_to_keep=1)
        goal_tokens = None
        if self.goal_encoder is not None:
            if goal_pixels is None:
                raise ValueError("Goal-image flow needs goal_pixels (the future head frame).")
            goal_tokens = self.goal_encoder.encode(goal_pixels)
        repeats = self.config.repeated_diffusion_steps
        with torch.autocast("cuda", dtype=torch.float32):
            device = layers[-1].device
            actions = actions.to(device)[:, -self.config.chunk_size :]
            state = state.to(device)[:, None, :]
            action_mask = self.action_mask.to(device).expand(state.shape[0], -1)
            # State dropout is drawn per example and shared by its diffusion repeats.
            keep = None
            dropout_fraction = torch.zeros((), device=device)
            if self.training and self.config.state_dropout_prob > 0:
                keep = torch.rand((state.shape[0], 1, 1), device=device) >= self.config.state_dropout_prob
                dropout_fraction = (~keep).float().mean()
                keep = keep.repeat(repeats, 1, 1)
            action_loss, goal_loss = self.action_model(
                layers,
                actions.repeat(repeats, 1, 1),
                state.repeat(repeats, 1, 1),
                keep,
                vl_mask,
                action_mask.repeat(repeats, 1),
                None if goal_tokens is None else goal_tokens.repeat(repeats, 1, 1),
            )
        output = {"action_loss": action_loss, "state_dropout_fraction": dropout_fraction}
        loss = action_loss
        if goal_loss is not None:
            output["goal_loss"] = goal_loss
            loss = loss + self.config.goal_loss_weight * goal_loss
        output["loss"] = loss
        return output

    @torch.no_grad()
    def predict_action(self, qwen_inputs: dict[str, Tensor], state: Tensor, noise: Tensor | None = None) -> Tensor:
        """Normalized action chunk ``(B, chunk_size, 52)`` for normalized ``state (B, 52)``."""
        layers, vl_mask = self._vlm_conditioning(qwen_inputs)
        head_dtype = self.action_model.dtype
        state = state.to(device=layers[-1].device, dtype=head_dtype)[:, None, :]
        with torch.autocast("cuda", enabled=False):
            return self.action_model.predict_action(
                [layer.to(dtype=head_dtype) for layer in layers],
                state,
                vl_mask,
                self.action_mask.to(state.device).expand(state.shape[0], -1),
                noise=noise,
            )

    def trainable_state_dict(self) -> dict[str, Tensor]:
        """Weights saved in a checkpoint. The frozen goal encoder is restored from its Hub id."""
        return self._strip_saved_keys(self.state_dict())

    def _strip_saved_keys(self, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        return {k: v for k, v in state_dict.items() if not k.startswith(_UNUSED) and k not in self._tied_aliases}

    def load_weights(self, path: str | Path, *, strict: bool = True) -> None:
        """Load EgoCraft weights, also accepting checkpoints of other trainers of this network.

        Unused tensors of those trainers are dropped. With ``strict`` every trainable tensor of
        this model must be present.
        """
        file = Path(path)
        if file.is_dir():
            file = file / WEIGHTS_NAME
        if not file.is_file():
            raise FileNotFoundError(f"EgoCraft weights not found: {file}")
        expected = set(self.trainable_state_dict())
        weights = {}
        for key, value in load_file(str(file)).items():
            key = _canonical_key(key)
            # Goal-flow projections are dropped when fine-tuning without goal-image flow.
            if key.startswith(_UNUSED) or (key.startswith(_GOAL_FLOW) and key not in expected):
                continue
            weights[self._tied_aliases.get(key, key)] = value
        result = self.load_state_dict(weights, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith("goal_encoder.") and k not in self._tied_aliases]
        if result.unexpected_keys or (strict and missing):
            raise RuntimeError(
                f"{file} does not match EgoCraft: missing={missing[:8]} unexpected={result.unexpected_keys[:8]}"
            )
        logger.info("Loaded %d EgoCraft tensors from %s.", len(weights), file)

    def save_pretrained(
        self,
        directory: str | Path,
        state_dict: dict[str, Tensor] | None = None,
        processor_source: str | None = None,
    ) -> None:
        """Write ``config.json``, ``model.safetensors`` and the VLM config and processor.

        The result loads with :meth:`from_pretrained` without the base Qwen3.5-VL weights.
        ``state_dict`` overrides the module's own (e.g. one gathered from FSDP shards).
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.config.save(directory)
        if state_dict is None:
            state_dict = self.trainable_state_dict()
        state_dict = {k: v.detach().cpu().contiguous() for k, v in self._strip_saved_keys(state_dict).items()}
        save_file(state_dict, str(directory / WEIGHTS_NAME), metadata={"format": "pt"})
        self.qwen_vl_interface.model.config.save_pretrained(directory / VLM_DIR)
        load_processor(processor_source or self.config.qwen_model_name).save_pretrained(directory / VLM_DIR)

    @classmethod
    def from_pretrained(
        cls, directory: str | Path, *, dtype: torch.dtype = torch.float32, **overrides: Any
    ) -> EgoCraftModel:
        """Load a directory written by :meth:`save_pretrained` (``overrides`` patch the config)."""
        directory = Path(directory)
        config = EgoCraftConfig.load(directory)
        for name, value in overrides.items():
            setattr(config, name, value)
        config.__post_init__()
        vlm_dir = directory / VLM_DIR
        model = cls(
            config,
            pretrained_backbones=False,
            vlm_source=str(vlm_dir) if vlm_dir.is_dir() else None,
            dtype=dtype,
        )
        model.load_weights(directory)
        return model


def processor_source(directory: str | Path, config: EgoCraftConfig) -> str:
    """Where the Qwen processor of a saved model lives: its ``vlm/`` copy, else the Hub id."""
    vlm_dir = Path(directory) / VLM_DIR
    return str(vlm_dir) if vlm_dir.is_dir() else config.qwen_model_name


def _canonical_key(key: str) -> str:
    for prefix in _FOREIGN_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key
