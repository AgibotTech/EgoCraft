#!/usr/bin/env python

from typing import Any

import torch

from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    make_default_pre_post_processors,
)

from .configuration_ego_qwen import EgoQwenConfig


def make_egoqwen_pre_post_processors(
    config: EgoQwenConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Device move only.

    State and action quantiles are computed on the padded 52-d canvas after the hand
    adapter, so they are applied inside the policy. The mapping on the config is
    IDENTITY and this pipeline must not add a second normalizer.
    """
    return make_default_pre_post_processors(config, dataset_stats=dataset_stats)
