"""Qwen-PI framework (port of starVLA/model/framework/VLM4A/QwenPI.py).

Layer-wise cross-DiT flow-matching action prediction conditioned on multi-layer
VLM hidden states.

Top-level nn.Module children (state_dict prefixes match starVLA Pi exactly):
    - qwen_vl_interface: _QWen3_5_VL_Interface.
    - action_model: LayerwiseFlowmatchingActionHead (per-layer cross-attn DiT).

Differences from starVLA source (import / env fixes only, zero behavioural drift):
    - Drops `sys.path.insert(...)`, the `from deployment...image_tools` import
      (replaced with a local `_to_pil_preserve`), the `initialize_overwatch`
      logger (replaced with stdlib logging), the `@FRAMEWORK_REGISTRY.register`
      decorator (no registry in forge), the `from starVLA.model.modules.vlm
      import get_vlm_model` line (replaced with the local
      `_build_qwen_vl_interface(...)` substring dispatcher — same rule as
      Qwen_GR00T), and the `__main__` block.
    - `resize_images(...)` is treated as a no-op (the port config already feeds
      images at the VLM's expected size, identical to Qwen_GR00T's port).

The nn.Module attribute hierarchy matches starVLA so checkpoints from starVLA
Pi training load with `strict=True`.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from lerobot.policies.ego_qwen.vendor.model.action_mask import resolve_action_masks
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.base_framework import baseframework
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.layerwise_action_header import (
    LayerwiseFlowmatchingActionHead,
    get_action_model,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.qwen3_5_vl_interface import (
    _QWen3_5_VL_Interface,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.share_tools import (
    apply_action_model_freeze,
    apply_vit_freeze,
    apply_vlm_freeze,
    merge_framework_config,
    populate_layerwise_dit_cfg,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.state_dropout import (
    sample_repeated_state_keep_mask,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.target_encoders import (
    attach_target_encoder,
)
from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.wrist_dino import (
    GOAL_DINO_CAMERAS,
    sample_goal_view_keep_mask,
)

IGNORE_INDEX = -100


def _build_qwen_vl_interface(config):
    """Build the Qwen3.5-VL wrapper around the transformers subclass."""
    qwenvl_cfg = config.framework.qwenvl
    variant = qwenvl_cfg.get("vlm_variant", None)
    base_vlm = str(qwenvl_cfg.base_vlm)
    if variant is not None and str(variant).lower() not in ("qwen35", "qwen3.5", "qwen3_5"):
        raise NotImplementedError(f"EgoQwen only supports Qwen3.5-VL, got vlm_variant={variant!r}")
    if variant is None and "Qwen3.5" not in base_vlm:
        raise NotImplementedError(f"EgoQwen only supports Qwen3.5-VL, got base_vlm={base_vlm!r}")
    return _QWen3_5_VL_Interface(config=config)


def _to_pil_preserve(images):
    """Local no-resize numpy/PIL normalizer (identical to Qwen_GR00T port)."""
    if isinstance(images, Image.Image):
        return images
    if isinstance(images, np.ndarray):
        arr = images
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        return Image.fromarray(arr)
    if isinstance(images, list | tuple):
        out = [_to_pil_preserve(x) for x in images]
        return out if isinstance(images, list) else tuple(out)
    return images


def _query_num_vl_layers(qwen_vl_interface) -> int:
    """Extract VLM transformer layer count for DiT depth.

    Tries (in order): ``model.config.text_config.num_hidden_layers``,
    ``model.config.num_hidden_layers``, runtime introspection of the language
    model's layer list. Raises if none are available.
    """
    cfg = qwen_vl_interface.model.config
    text_cfg = getattr(cfg, "text_config", None)
    if (
        text_cfg is not None
        and getattr(text_cfg, "num_hidden_layers", None) is not None
    ):
        return int(text_cfg.num_hidden_layers)
    if getattr(cfg, "num_hidden_layers", None) is not None:
        return int(cfg.num_hidden_layers)
    inner = getattr(qwen_vl_interface.model, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    layers = getattr(lm, "layers", None) if lm is not None else None
    if layers is not None:
        return int(len(layers))
    raise RuntimeError(
        "Cannot determine VLM transformer layer count from qwen_vl_interface."
    )


def _strided_layer_indices(num_vl_layers: int, stride: int) -> list[int]:
    """Pick VLM layer indices stepping back from the last layer.

    The last layer (``num_vl_layers - 1``) is always included. Result is
    returned in ascending order so it lines up with DiT block 0 → block N-1.

    ``stride=1`` reproduces the original ``hidden_states[-N:]`` slice exactly.
    """
    if num_vl_layers <= 0:
        raise ValueError(f"num_vl_layers must be positive, got {num_vl_layers}")
    if stride < 1:
        raise ValueError(f"vl_layer_stride must be >= 1, got {stride}")

    picks: list[int] = []
    idx = num_vl_layers - 1
    while idx >= 0:
        picks.append(idx)
        idx -= stride
    picks.reverse()
    return picks


@dataclass
class QwenPIDefaultConfig:
    """QwenPI framework default parameters (verbatim from starVLA).

    ``vl_layer_stride`` and ``vl_downsample_dim`` are forge-side additions
    (absent in starVLA): both default to the no-op values that reproduce the
    original behaviour, so starVLA Pi checkpoints still load strict=True.
    """

    name: str = "QwenPI"

    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct",
            "attn_implementation": "flash_attention_2",
            "vl_hidden_dim": 2048,
            "num_vl_layers": 36,
            # Pick every Nth VLM layer (counted back from the last). 1 = use
            # every layer, matching starVLA Pi default.
            "vl_layer_stride": 1,
            # If set, project each picked layer down to this dim before the DiT.
            # None = no projection, DiT runs at vl_hidden_dim (starVLA default).
            "vl_downsample_dim": None,
            # When True, freeze the VLM submodule: disables grads on all
            # qwen_vl_interface params and pins the submodule to .eval() even
            # after the trainer calls .train(). Default False keeps verbatim
            # starVLA training behaviour.
            "freeze_vlm": False,
        }
    )

    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "LayerwiseFM",
            "action_dim": 7,
            "state_dim": 7,
            "action_horizon": 16,
            "repeated_diffusion_steps": 2,
            "num_inference_timesteps": 4,
            # Gate runtime injection of `state` into the action head's forward.
            # `state_encoder` is built unconditionally (state_dim>0) so toggling
            # this does not change the parameter set / checkpoint shape.
            "use_state": False,
            # Training-only, per-sample full-state feature dropout.
            "state_dropout_prob": 0.0,
        }
    )


class Qwen_PI(baseframework):
    """Multimodal vision-language-action model (PI variant).

    Components:
        - Qwen3-VL / Qwen3.5-VL backbone for fused language/vision token embeddings.
        - Layer-wise cross-DiT flow-matching head fed by multi-layer VLM hidden states.
    """

    def __init__(
        self,
        config: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Merge framework defaults with YAML config (YAML wins on conflicts).
        self.config = merge_framework_config(QwenPIDefaultConfig, config)
        # ``use_state`` only gates the runtime injection of ``state`` into the
        # action head's forward. ``state_encoder`` is built unconditionally so
        # toggling this flag does not change the parameter set / checkpoint
        # shape.
        self._use_state = bool(
            self.config.framework.action_model.get("use_state", False)
        )
        self._state_dropout_prob = float(
            self.config.framework.action_model.get("state_dropout_prob", 0.0)
        )
        if not 0.0 <= self._state_dropout_prob <= 1.0:
            raise ValueError(
                f"state_dropout_prob must be in [0, 1], got {self._state_dropout_prob}"
            )
        self.qwen_vl_interface = _build_qwen_vl_interface(self.config)

        # Resolve VLM shape (hidden_size + transformer layer count) at runtime.
        llm_hidden_size = int(self.qwen_vl_interface.model.config.hidden_size)
        num_vl_layers = _query_num_vl_layers(self.qwen_vl_interface)
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers

        # New (forge-side) knobs, with starVLA-compatible defaults.
        vl_layer_stride = int(
            self.config.framework.qwenvl.get("vl_layer_stride", 1) or 1
        )
        vl_downsample_dim = self.config.framework.qwenvl.get("vl_downsample_dim", None)
        if vl_downsample_dim is not None:
            vl_downsample_dim = int(vl_downsample_dim)

        self._vl_layer_indices: list[int] = _strided_layer_indices(
            num_vl_layers=num_vl_layers, stride=vl_layer_stride
        )
        self._vl_downsample_dim: int | None = vl_downsample_dim
        num_dit_layers = len(self._vl_layer_indices)

        # QwenPI: DiT runs at the LLM hidden size (no compression) by default.
        # When vl_downsample_dim is set, the action head's encoder_proj
        # projects each per-layer VLM tensor down to that dim *before* it
        # reaches the DiT, and the DiT itself runs entirely at vl_downsample_dim.
        populate_layerwise_dit_cfg(
            self.config,
            dit_hidden_dim=llm_hidden_size,
            num_dit_layers=num_dit_layers,
            dit_cross_dim=vl_downsample_dim,
        )

        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(
            config=self.config
        )

        # Per-layer encoder projection lives inside the action head module so
        # the existing two-group LR policy (qwen_vl_interface vs action_model)
        # automatically covers it — no third optimizer group needed.
        # starVLA Pi checkpoints (no projection) keep loading strict=True with
        # the default config (vl_downsample_dim=None ⇒ encoder_proj stays None).
        if vl_downsample_dim is not None:
            # Match the VLM's weight dtype so the cross-attention sees a
            # consistent dtype on encoder_hidden_states. Mirrors libra_pytorch
            # which casts extra_vision_proj to paligemma's dtype.
            target_dtype = self.qwen_vl_interface.model.dtype
            self.action_model.build_encoder_proj(
                in_dim=llm_hidden_size,
                out_dim=vl_downsample_dim,
                num_layers=num_dit_layers,
                target_dtype=target_dtype,
            )

        self.action_horizon = int(self.config.framework.action_model.action_horizon)

        self._freeze_vlm = bool(self.config.framework.qwenvl.get("freeze_vlm", False))
        apply_vlm_freeze(self, freeze=self._freeze_vlm)

        # freeze_vit: freeze only the ViT visual encoder, keeping LLM backbone
        # and action head trainable.  Mutually exclusive with freeze_vlm (if
        # freeze_vlm=True the whole VLM is already frozen).
        self._freeze_vit = bool(self.config.framework.qwenvl.get("freeze_vit", False))
        if self._freeze_vit and not self._freeze_vlm:
            apply_vit_freeze(self, freeze=True)

        self._freeze_action_model = bool(
            self.config.framework.action_model.get("freeze_action_model", False)
        )
        apply_action_model_freeze(self, freeze=self._freeze_action_model)

        # knowledge_isolation: detach VLM hidden states before the action head so
        # continuous-action loss gradient does NOT flow into the VLM.  VLM is then
        # trained only via the VQA / FAST token branch.
        self._knowledge_isolation = bool(
            self.config.framework.get("knowledge_isolation", False)
        )

        self._use_embodiment_tokens = bool(
            self.config.framework.action_model.get("use_embodiment_tokens", False)
        )
        self._num_embodiments = int(
            self.config.framework.action_model.get("num_embodiments", 0)
        )
        self._robot_type_to_id: dict[str, int] = {
            str(robot_type): int(domain_id)
            for robot_type, domain_id in dict(
                self.config.framework.action_model.get("robot_type_to_id", {})
            ).items()
        }
        self._robot_type_to_action_mask: dict[str, tuple[bool, ...]] = {
            str(robot_type): tuple(bool(v) for v in mask)
            for robot_type, mask in dict(
                self.config.framework.action_model.get("robot_type_to_action_mask", {})
            ).items()
        }
        self._domain_id_to_action_mask: dict[int, tuple[bool, ...]] = {
            int(domain_id): tuple(bool(v) for v in mask)
            for domain_id, mask in dict(
                self.config.framework.action_model.get("domain_id_to_action_mask", {})
            ).items()
        }
        self._init_target_encoder()

    def _init_target_encoder(self) -> None:
        """Attach the frozen goal-image target encoder, if one is configured.

        Must run from ``__init__``. ``needs_goal_pixels`` is read while the
        dataloader is being built, so leaving this after an early return in
        ``_get_action_mask`` would raise ``AttributeError`` and skip DINOv3.
        """
        action_cfg = self.config.framework.action_model
        self._use_wrist_dino = bool(action_cfg.get("use_wrist_dino", False))
        self._dropout_wrist_dino = bool(action_cfg.get("dropout_wrist_dino", False))
        self._wrist_dino_dropout_prob = float(
            action_cfg.get("wrist_dino_dropout_prob", 0.5)
        )
        if (
            not math.isfinite(self._wrist_dino_dropout_prob)
            or not 0 <= self._wrist_dino_dropout_prob <= 1
        ):
            raise ValueError("wrist_dino_dropout_prob must be finite and in [0, 1]")
        if (
            self._use_wrist_dino
            and action_cfg.get("target_encoder", "qwen_self") != "dinov3"
        ):
            raise ValueError("use_wrist_dino requires target_encoder='dinov3'")
        if self._dropout_wrist_dino and not self._use_wrist_dino:
            raise ValueError("dropout_wrist_dino requires use_wrist_dino=True")
        attach_target_encoder(
            self,
            self.config.framework.action_model,
            use_goal_img_flow=bool(self.action_model._use_goal_img_flow),
        )

    def _get_action_mask(
        self,
        robot_types: list[str] | None,
        device: torch.device,
        domain_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-sample action-layout masks for diffusion inference."""
        if self._domain_id_to_action_mask:
            if domain_ids is None:
                raise ValueError(
                    "domain_id is required for domain_id_to_action_mask lookup"
                )
            rows = []
            for domain_id in domain_ids.detach().cpu().tolist():
                domain_id = int(domain_id)
                if domain_id not in self._domain_id_to_action_mask:
                    raise ValueError(
                        f"No action mask configured for domain_id={domain_id}"
                    )
                rows.append(self._domain_id_to_action_mask[domain_id])
            mask = torch.tensor(rows, dtype=torch.bool, device=device)
            expected = (len(rows), int(self.action_model.action_dim))
            if tuple(mask.shape) != expected:
                raise ValueError(
                    "domain_id action mask shape mismatch: "
                    f"expected {expected}, got {tuple(mask.shape)}"
                )
            return mask
        return resolve_action_masks(
            robot_types,
            self._robot_type_to_action_mask,
            action_dim=int(self.action_model.action_dim),
            device=device,
        )

    @property
    def goal_image_cameras(self) -> tuple[str, ...] | None:
        """Fixed multiview layout for the dataloader; None keeps legacy packing."""
        return GOAL_DINO_CAMERAS if self._use_wrist_dino else None

    @property
    def needs_goal_pixels(self) -> bool:
        """True when the dataloader must emit ``goal_pixel_values``.

        External target encoders apply their own preprocessing, so they consume
        raw pixels instead of the Qwen processor dict.
        """
        return self._target_encoder is not None

    def _get_domain_ids(
        self,
        domain_ids: torch.Tensor | np.ndarray | list[int] | None,
        *,
        batch_size: int,
        device: torch.device,
        robot_types: list[str] | None = None,
    ) -> torch.Tensor | None:
        """Resolve embodiment IDs, preferring explicit per-sample domain IDs."""
        if not self._use_embodiment_tokens:
            return None
        if domain_ids is None:
            legacy_mapping = getattr(self, "_robot_type_to_id", {})
            if robot_types is None or not legacy_mapping:
                raise ValueError(
                    "use_embodiment_tokens=True requires domain_id from the "
                    "dataloader or a legacy robot_type_to_id mapping."
                )
            if len(robot_types) != batch_size:
                raise ValueError(
                    "robot_type batch length must match the action batch: "
                    f"{len(robot_types)} != {batch_size}"
                )
            unknown = sorted(
                {str(value) for value in robot_types} - set(legacy_mapping)
            )
            if unknown:
                raise ValueError(
                    f"robot_type_to_id has no entry for robot types: {unknown}"
                )
            domain_ids = [legacy_mapping[str(value)] for value in robot_types]
        ids = torch.as_tensor(domain_ids, dtype=torch.long, device=device).reshape(-1)
        if ids.numel() != batch_size:
            raise ValueError(
                "domain_id batch length must match the action batch: "
                f"{ids.numel()} != {batch_size}"
            )
        invalid = (ids < 0) | (ids >= self._num_embodiments)
        if bool(invalid.any()):
            raise ValueError(
                f"domain_id must be in [0, {self._num_embodiments}), got "
                f"{ids.detach().cpu().tolist()}"
            )
        return ids

    def _ids_for_action_mask(
        self,
        domain_ids: torch.Tensor | np.ndarray | list[int] | None,
        *,
        batch_size: int,
        device: torch.device,
        robot_types: list[str] | None = None,
    ) -> torch.Tensor | None:
        """Domain IDs for 52-D action-mask lookup.

        Embodiment embeddings still go through ``_get_domain_ids`` and stay
        off when ``use_embodiment_tokens=False``.  S1 / mix infer still
        needs the raw per-sample ``domain_id`` so ``domain_id_to_action_mask``
        can pick the layout.
        """
        ids = Qwen_PI._get_domain_ids(
            self,
            domain_ids,
            batch_size=batch_size,
            device=device,
            robot_types=robot_types,
        )
        if ids is not None or domain_ids is None:
            return ids
        ids = torch.as_tensor(domain_ids, dtype=torch.long, device=device).reshape(-1)
        if ids.numel() != batch_size:
            raise ValueError(
                "domain_id batch length must match the action batch: "
                f"{ids.numel()} != {batch_size}"
            )
        return ids

    def train(self, mode: bool = True):
        """Re-pin qwen_vl_interface to eval when freeze_vlm is set.

        The forge trainer calls ``model.train()`` per step, which would re-arm
        Dropout / BN running stats on the VLM. Mirrors yolo_model.py's
        train() override pattern.
        """
        super().train(mode)
        if mode:
            if self._freeze_vlm:
                self.qwen_vl_interface.eval()
            elif self._freeze_vit:
                vl_model = getattr(self.qwen_vl_interface, "model", None)
                vit = (
                    getattr(vl_model, "visual", None) if vl_model is not None else None
                )
                if vit is not None:
                    vit.eval()
            if self._freeze_action_model:
                self.action_model.eval()
        return self

    def _gather_vl_embs_list(self, qwenvl_outputs) -> list:
        """Pick strided VLM layers, optionally projected to ``vl_downsample_dim``."""
        all_hidden = qwenvl_outputs.hidden_states
        # ``hidden_states`` is a tuple of length ``num_vl_layers + 1`` (the
        # leading entry is the embedding output). Layer index ``i`` (0-based on
        # transformer blocks) lives at ``all_hidden[i + 1]``.
        picked = [all_hidden[i + 1] for i in self._vl_layer_indices]
        encoder_proj = self.action_model.encoder_proj
        if encoder_proj is None:
            return picked
        return [proj(h) for proj, h in zip(encoder_proj, picked, strict=True)]

    @staticmethod
    def _build_vl_attention_mask(
        qwen_inputs: dict, ref_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Convert HF ``attention_mask`` (1=keep, 0=mask) to a bool mask aligned
        to ``ref_hidden``'s sequence length.

        Qwen3-VL / Qwen3.5-VL's ``apply_chat_template(tokenize=True, ...)``
        already expands ``<image>`` placeholders into per-patch tokens, so the
        returned ``attention_mask`` has the same sequence length as the LM
        ``hidden_states``. Mismatch ⇒ fail-fast (would silently corrupt
        cross-attn).
        """
        mask = qwen_inputs["attention_mask"]
        if mask.shape[1] != ref_hidden.shape[1]:
            raise RuntimeError(
                f"VLM attention_mask seq_len {mask.shape[1]} != hidden_states "
                f"seq_len {ref_hidden.shape[1]}; cross-attn mask alignment is "
                "broken. Check transformers / processor version."
            )
        return mask.to(dtype=torch.bool)

    def _encode_goal_img_tokens(
        self,
        goal_qwen_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Run goal image through VLM, extract visual token hidden states.

        The goal_qwen_inputs contain one or more top-head images per sample
        (1 Hz: one future frame; 3 Hz: T future frames).  Visual token
        positions are taken from every image_pad span and concatenated so
        ``T_v = n_frames * tokens_per_frame``.

        Returns (B, T_v, D). The flow target is a fixed function of the goal
        frame, so this runs under no_grad: the img-flow loss must not reach the
        VLM, and building a graph here would only cost activation memory.
        """
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            goal_outputs = self.qwen_vl_interface(
                **goal_qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
        last_hidden = goal_outputs.hidden_states[-1]  # (B, seq_len, D)

        processor = self.qwen_vl_interface.processor
        merge_size = int(processor.image_processor.merge_size)
        image_token_id = int(processor.image_token_id)
        input_ids = goal_qwen_inputs["input_ids"]  # (B, seq_len)
        batch_size = int(input_ids.shape[0])

        # image_grid_thw is (total_images_in_batch, 3) — one row per image, not
        # per sample.  1 Hz uses one future frame (rows == B); 3 Hz uses T
        # future frames (rows == B * T).
        grid_thw = goal_qwen_inputs["image_grid_thw"]
        n_images = int(grid_thw.shape[0])
        if n_images % batch_size != 0:
            raise RuntimeError(
                f"_encode_goal_img_tokens: {n_images} goal images is not "
                f"divisible by batch size {batch_size}."
            )
        n_visuals = grid_thw.prod(dim=-1) // (merge_size**2)
        if not bool((n_visuals == n_visuals[0]).all()):
            raise RuntimeError(
                f"_encode_goal_img_tokens: visual token count differs across the "
                f"batch ({n_visuals.tolist()}); all goal frames must share "
                f"num_target_vision_tokens."
            )
        n_visual_per = int(n_visuals[0].item())
        n_frames = n_images // batch_size
        n_visual = n_frames * n_visual_per

        # Goal encode uses a fixed placeholder prompt, but Qwen left-pads so
        # the visual span start can still differ if seq lengths differ. Gather
        # every image_pad token (all T frames) instead of assuming one span.
        is_image = input_ids == image_token_id
        if not bool(is_image.any()):
            raise RuntimeError(
                "_encode_goal_img_tokens: no image_pad token found in goal_qwen_inputs. "
                "Check that goal_qwen_inputs was built with a real goal image."
            )
        counts = is_image.sum(dim=1)
        if not bool((counts == n_visual).all()):
            raise RuntimeError(
                f"_encode_goal_img_tokens: image_pad count {counts.tolist()} "
                f"!= n_visual={n_visual} ({n_frames} frames x {n_visual_per})."
            )
        visual_hidden = last_hidden[is_image].reshape(
            batch_size, n_visual, last_hidden.shape[-1]
        )

        T_v = self.config.framework.action_model.num_target_vision_tokens
        if n_visual != T_v:
            raise RuntimeError(
                f"_encode_goal_img_tokens: got {n_visual} visual tokens from VLM "
                f"({n_frames} frames x {n_visual_per}) but "
                f"num_target_vision_tokens={T_v}. Set num_target_vision_tokens="
                f"{n_visual} in the config to match the actual visual token count "
                f"for your image resolution."
            )

        # Redundant under the no_grad above, kept as a guard so that removing
        # no_grad cannot silently let img_loss pull the VLM toward
        # "easy to predict" representations.
        return visual_hidden.detach()  # (B, T_v, D)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Training forward for dataloader-built Qwen processor inputs."""
        qwen_inputs = batch["qwen_inputs"]
        actions = batch["actions"]
        action_mask_tensor = batch["action_mask"]
        state = batch.get("state") if self._use_state else None
        hand_proxy_target = batch.get("hand_pose_proxy_actions")
        hand_proxy_mask = batch.get("hand_pose_proxy_mask")

        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
                logits_to_keep=1,
            )
            vl_embs_list = self._gather_vl_embs_list(qwenvl_outputs)
            base_hidden = vl_embs_list[-1]
            vl_attention_mask = self._build_vl_attention_mask(
                qwen_inputs, ref_hidden=qwenvl_outputs.hidden_states[-1]
            )

        if self._knowledge_isolation:
            vl_embs_list = [h.detach() for h in vl_embs_list]

        # Encode goal image for image-flow supervision (optional).
        # ``goal_qwen_inputs`` is a processor-built dict for the goal frame,
        # produced by the data pipeline when use_goal_img_flow=True.
        goal_img_tokens = None
        goal_img_token_mask = None
        wrist_dino_metrics = {}
        if self.action_model._use_goal_img_flow:
            if self._target_encoder is not None:
                if self._use_wrist_dino:
                    available = batch["goal_view_mask"].to(
                        device=base_hidden.device, dtype=torch.bool
                    )
                    keep = sample_goal_view_keep_mask(
                        available,
                        dropout_wrist_dino=self._dropout_wrist_dino,
                        dropout_prob=self._wrist_dino_dropout_prob,
                        training=self.training,
                    )
                    goal_img_tokens = self._target_encoder.encode(
                        batch["goal_pixel_values"], view_mask=keep
                    )
                    tokens_per_view = goal_img_tokens.shape[1] // len(GOAL_DINO_CAMERAS)
                    goal_img_token_mask = keep.repeat_interleave(tokens_per_view, dim=1)
                    eligible = available[:, 1:].any(dim=1)
                    supervised = keep[:, 1:].any(dim=1)
                    wrist_dino_metrics = {
                        "wrist_dino_dropout_fraction": (eligible & ~supervised)
                        .float()
                        .sum()
                        / eligible.sum().clamp_min(1),
                        "wrist_dino_supervised_fraction": supervised.float().mean(),
                    }
                else:
                    goal_img_tokens = self._target_encoder.encode(
                        batch["goal_pixel_values"]
                    )
            else:
                goal_qwen_inputs = batch["goal_qwen_inputs"]
                goal_img_tokens = self._encode_goal_img_tokens(goal_qwen_inputs)

        with torch.autocast("cuda", dtype=torch.float32):
            actions = actions.to(device=base_hidden.device)
            actions_target = actions[:, -self.action_horizon :, :]

            action_mask_tensor = action_mask_tensor.to(
                device=base_hidden.device, dtype=torch.bool
            )

            repeated_diffusion_steps = (
                self.config.framework.action_model.get("repeated_diffusion_steps", 4)
                if self.config and hasattr(self.config, "framework")
                else 4
            )
            actions_target_repeated = actions_target.repeat(
                repeated_diffusion_steps, 1, 1
            )
            if self.config.framework.action_model.get(
                "share_diffusion_conditioning", False
            ):
                vl_embs_list_repeated = vl_embs_list
                vl_attention_mask_repeated = vl_attention_mask
            else:
                vl_embs_list_repeated = [
                    h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list
                ]
                vl_attention_mask_repeated = vl_attention_mask.repeat(
                    repeated_diffusion_steps, 1
                )
            action_mask_repeated = action_mask_tensor.repeat(
                repeated_diffusion_steps,
                *([1] * (action_mask_tensor.dim() - 1)),
            )

            state_repeated = None
            state_keep_mask_repeated = None
            state_dropout_fraction = None
            if state is not None:
                state = state.to(device=base_hidden.device)
                if state.dim() == 2:
                    state = state.unsqueeze(1)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)
                (
                    state_keep_mask_repeated,
                    state_dropout_fraction,
                ) = sample_repeated_state_keep_mask(
                    batch_size=state.shape[0],
                    repeated_diffusion_steps=repeated_diffusion_steps,
                    dropout_prob=self._state_dropout_prob,
                    device=state.device,
                    training=self.training,
                )

            domain_ids = self._get_domain_ids(
                batch.get("domain_id"),
                batch_size=actions_target.shape[0],
                device=base_hidden.device,
                robot_types=batch.get("robot_type"),
            )
            domain_ids_repeated = (
                domain_ids.repeat(repeated_diffusion_steps)
                if domain_ids is not None
                else None
            )

            goal_img_tokens_repeated = (
                goal_img_tokens.repeat(repeated_diffusion_steps, 1, 1)
                if goal_img_tokens is not None
                else None
            )

            hand_proxy_target_repeated = None
            hand_proxy_mask_repeated = None
            if hand_proxy_target is not None:
                hand_proxy_target_repeated = hand_proxy_target.to(
                    device=base_hidden.device, dtype=actions_target.dtype
                ).repeat(repeated_diffusion_steps, 1, 1)
                hand_proxy_mask_repeated = hand_proxy_mask.to(
                    device=base_hidden.device, dtype=torch.bool
                ).repeat(repeated_diffusion_steps, 1, 1)

            action_loss, img_loss, hand_proxy_loss = self.action_model(
                vl_embs_list_repeated,
                actions_target_repeated,
                state_repeated,
                state_keep_mask=state_keep_mask_repeated,
                encoder_attention_mask=vl_attention_mask_repeated,
                action_mask=action_mask_repeated,
                domain_ids=domain_ids_repeated,
                goal_img_tokens=goal_img_tokens_repeated,
                goal_img_token_mask=(
                    goal_img_token_mask.repeat(repeated_diffusion_steps, 1)
                    if goal_img_token_mask is not None
                    else None
                ),
                hand_proxy_target=hand_proxy_target_repeated,
                hand_proxy_mask=hand_proxy_mask_repeated,
            )

        out = {"action_loss": action_loss}
        if img_loss is not None:
            out["img_loss"] = img_loss
        if hand_proxy_loss is not None:
            out["hand_proxy_loss"] = hand_proxy_loss
        if state_dropout_fraction is not None:
            out["state_dropout_fraction"] = state_dropout_fraction.detach()
        out.update({key: value.detach() for key, value in wrist_dino_metrics.items()})
        if self.training and getattr(self.action_model, "_last_diag", None) is not None:
            self.action_model._last_diag.update(wrist_dino_metrics)
        return out

    @torch.inference_mode()
    def predict_action(
        self,
        examples: list[dict],
        **kwargs: str,
    ) -> np.ndarray:
        if type(examples) is not list:
            examples = [examples]
        # Qwen3.5 linear-attn only applies padding mask when batch>1
        # (attention_mask.shape[0] > 1). Openloop is batch=1 + left-pad,
        # which lets pad tokens into gated-delta and can CUDA-IMA.
        squeeze_batch = False
        if len(examples) == 1:
            examples = [examples[0], examples[0]]
            squeeze_batch = True
        batch_images = [_to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]

        state = (
            [example["state"] for example in examples]
            if self._use_state and "state" in examples[0]
            else None
        )

        image_mask = [example["image_mask"] for example in examples]
        robot_types = (
            [example["robot_type"] for example in examples]
            if "robot_type" in examples[0]
            else None
        )

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images,
            instructions=instructions,
            image_mask=image_mask,
            robot_types=robot_types,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            vl_embs_list = self._gather_vl_embs_list(qwenvl_outputs)
            base_hidden = vl_embs_list[-1]
            vl_attention_mask = self._build_vl_attention_mask(
                qwen_inputs, ref_hidden=qwenvl_outputs.hidden_states[-1]
            )

        state = (
            torch.from_numpy(np.array(state)).to(
                device=base_hidden.device, dtype=self.action_model.dtype
            )
            if state is not None
            else None
        )
        if state is not None and state.dim() == 2:
            state = state.unsqueeze(1)

        raw_domain_ids = (
            [example["domain_id"] for example in examples]
            if examples and "domain_id" in examples[0]
            else None
        )
        domain_ids = self._get_domain_ids(
            raw_domain_ids,
            batch_size=len(examples),
            device=base_hidden.device,
            robot_types=robot_types,
        )
        action_mask = self._get_action_mask(
            [example["robot_type"] for example in examples],
            device=base_hidden.device,
            domain_ids=self._ids_for_action_mask(
                raw_domain_ids,
                batch_size=len(examples),
                device=base_hidden.device,
                robot_types=robot_types,
            ),
        )

        # S4 inference uses its stored parameter precision. Qwen/encoder_proj
        # conditioning is bf16; normalized NumPy state can be float64.
        # Align both explicitly instead of relying on an outer autocast scope.
        with torch.autocast("cuda", enabled=False):
            pred = self.action_model.predict_action(
                [h.to(dtype=self.action_model.dtype) for h in vl_embs_list],
                state,
                encoder_attention_mask=vl_attention_mask,
                domain_ids=domain_ids,
                action_mask=action_mask,
                return_img_slots=self.action_model._use_goal_img_flow,
            )
            if self.action_model._use_goal_img_flow:
                pred_actions, pred_img_slots = pred
            else:
                pred_actions, pred_img_slots = pred, None

        normalized_actions = pred_actions.detach().float().cpu().numpy()
        if squeeze_batch:
            normalized_actions = normalized_actions[:1]
        out = {"normalized_actions": normalized_actions}
        if pred_img_slots is not None:
            img_tokens = pred_img_slots.detach().float().cpu().numpy()
            if squeeze_batch:
                img_tokens = img_tokens[:1]
            out["pred_img_tokens"] = img_tokens
        return out

    @torch.inference_mode()
    def predict_action_fast(
        self,
        examples: list[dict] | None = None,
        *,
        qwen_inputs: dict[str, torch.Tensor] | None = None,
        state: torch.Tensor | np.ndarray | None = None,
        fast_tokenizer,
        action_horizon: int,
        action_dim: int,
    ) -> dict:
        """Autoregressive FAST-token inference.

        Two input modes:
        - Pre-built ``qwen_inputs``: produced by QwenVLChatTemplateTransform.
          Pass ``qwen_inputs`` (and optionally ``state``).
        - Legacy ``examples``: list of dicts with ``image``, ``lang``,
          ``image_mask``, ``robot_type``, ``state``.
        """
        if qwen_inputs is None:
            if not isinstance(examples, list):
                examples = [examples]
            batch_images = [_to_pil_preserve(ex["image"]) for ex in examples]
            instructions = [ex["lang"] for ex in examples]
            image_mask = [ex.get("image_mask") for ex in examples]
            robot_types = (
                [ex["robot_type"] for ex in examples]
                if examples and "robot_type" in examples[0]
                else None
            )
            qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
                images=batch_images,
                instructions=instructions,
                image_mask=image_mask,
                robot_types=robot_types,
            )
        else:
            device = self.qwen_vl_interface.model.device
            qwen_inputs = {
                key: (value.to(device) if isinstance(value, torch.Tensor) else value)
                for key, value in qwen_inputs.items()
            }

        max_new = action_horizon * action_dim + 20
        generated_ids = self.qwen_vl_interface.model.generate(
            **qwen_inputs,
            max_new_tokens=max_new,
            eos_token_id=self.qwen_vl_interface.processor.tokenizer.eos_token_id,
        )

        act_min = self.qwen_vl_interface._ACTION_TOKEN_MIN
        act_max = self.qwen_vl_interface._ACTION_TOKEN_MAX

        batch_actions: list[np.ndarray] = []
        for b in range(generated_ids.size(0)):
            ids = generated_ids[b]
            action_ids = ids[(ids >= act_min) & (ids <= act_max)].cpu().numpy()
            if len(action_ids) == 0:
                batch_actions.append(
                    np.zeros((action_horizon, action_dim), dtype=np.float32)
                )
            else:
                batch_actions.append(
                    fast_tokenizer.decode_actions(
                        action_ids, action_horizon, action_dim
                    )
                )

        return {"normalized_actions": np.stack(batch_actions, axis=0)}
