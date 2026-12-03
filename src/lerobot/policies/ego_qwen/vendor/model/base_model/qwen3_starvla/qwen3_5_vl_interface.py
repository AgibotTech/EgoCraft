# Copyright 2025 starVLA community. All rights reserved.
# The Qwen3.5-VL stack comes from transformers. This module only subclasses that
# class for EgoQwen's autocast and keeps the processor wrapper. Checkpoint keys
# stay under ``qwen_vl_interface.model.*``.

import logging
import os

import torch
import torch.nn as nn
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast

from lerobot.policies.ego_qwen.vendor.data.qwen35_cpu_inputs import (
    _ACTION_TOKEN_MAX,
    _ACTION_TOKEN_MIN,
    Qwen35CPUInputBuilder,
)
from lerobot.policies.ego_qwen.vendor.utils import fine_profile
from lerobot.utils.import_utils import require_package

logger = logging.getLogger(__name__)


class Qwen35VLBackbone(Qwen3_5ForConditionalGeneration):
    """Qwen3.5-VL from transformers, with EgoQwen's training autocast.

    No Qwen modeling file is copied into this repository. The interface stores
    this module as ``model``, so S5 checkpoints still match
    ``qwen_vl_interface.model.*``.
    """

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().forward(**kwargs)

    def generate(self, **kwargs):
        with torch.autocast("cuda", dtype=torch.float16):
            return super().generate(**kwargs)


class _QWen3_5_VL_Interface(nn.Module, Qwen35CPUInputBuilder):
    """Processor wrapper around :class:`Qwen35VLBackbone`."""

    def __init__(self, config: dict | None = None, **kwargs):
        super().__init__()
        require_package("transformers", extra="egoqwen")

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3.5-VL-4B-Instruct")
        attn_implementation = qwenvl_config.get("attn_implementation", "sdpa")

        if attn_implementation == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except ImportError:
                print("[WARNING] flash_attn not installed, falling back to sdpa")
                attn_implementation = "sdpa"

        model = Qwen35VLBackbone.from_pretrained(
            model_id,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        # Cap max_pixels to bound vision-token count and prevent OOM / NCCL hangs
        # Override via config.framework.qwenvl.max_pixels or env QWEN_MAX_PIXELS.
        _cfg_max_pixels = int(qwenvl_config.get("max_pixels", 0) or 0)
        _env_max_pixels = int(os.environ.get("QWEN_MAX_PIXELS", 0) or 0)
        _max_pixels = _env_max_pixels or _cfg_max_pixels or (1024 * 1024)
        processor.image_processor.max_pixels = _max_pixels
        logger.info(
            "_QWen3_5_VL_Interface: image_processor.max_pixels set to %d", _max_pixels
        )

        self.model = model
        self.processor = processor
        self.config = config

        # align qwen3.5 with qwen2.5
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

        # Resolve action token range from the tokenizer vocab.
        # The offline script (scripts/add_fast_tokens_to_qwen.py) appends
        # <robot_action_0> … <robot_action_2047> via add_special_tokens, so
        # their IDs start at old len(tokenizer) = 248077 for Qwen3.5-2B.
        # We read the offset from the tokenizer directly instead of hardcoding it,
        # so any base model variant (2B / 4B / etc.) works after running the script.
        _first_id = processor.tokenizer.convert_tokens_to_ids("<robot_action_0>")
        _unk_id = processor.tokenizer.unk_token_id
        if _first_id is not None and _first_id != _unk_id:
            self._ACTION_TOKEN_MIN = int(_first_id)
            self._ACTION_TOKEN_MAX = int(_first_id) + 2047
            logger.info(
                "_QWen3_5_VL_Interface: action tokens detected — "
                "_ACTION_TOKEN_MIN=%d, _ACTION_TOKEN_MAX=%d",
                self._ACTION_TOKEN_MIN,
                self._ACTION_TOKEN_MAX,
            )
        else:
            # Base model without action tokens: keep module-level fallback so
            # inference-only usage doesn't break; training will fail loudly if
            # fast tokens are needed but absent.
            self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
            self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX
            logger.warning(
                "_QWen3_5_VL_Interface: <robot_action_0> not found in tokenizer "
                "(model_id=%r). Using hardcoded fallback _ACTION_TOKEN_MIN=%d. "
                "Run scripts/add_fast_tokens_to_qwen.py to extend the model.",
                model_id,
                _ACTION_TOKEN_MIN,
            )

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        return self.model(**kwargs)

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def make_cpu_input_builder(self):
        """Snapshot the configured processor without capturing model weights."""
        import copy

        return Qwen35CPUInputBuilder(copy.deepcopy(self.processor))

    def build_qwenvl_inputs(self, *args, **kwargs):
        batch_inputs = Qwen35CPUInputBuilder.build_qwenvl_inputs(self, *args, **kwargs)
        fine_profile.record_bytes("qwen/h2d_payload", dict(batch_inputs))
        with fine_profile.region("qwen/h2d"):
            return batch_inputs.to(self.model.device)
