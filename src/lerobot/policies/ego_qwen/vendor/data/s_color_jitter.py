"""Default S-series SFT input augmentation, sharing the S5 PIL implementation."""
from __future__ import annotations

from dataclasses import dataclass

from lerobot.policies.ego_qwen.vendor.data.s5_color_jitter import ColorJitterImages


@dataclass(frozen=True)
class SFTColorJitterImages(ColorJitterImages):
    """Augment current RGB inputs before ActionDataset tags the sample.

    Leave future targets, masks, state, actions and prompt untouched. The S5
    implementation samples one set of factors for all cameras in the sample.
    """

    def __call__(self, data):
        if data.get("modality") not in (None, "action"):
            raise ValueError("S-series SFT color jitter requires an action sample")
        augmented = super().__call__({**data, "modality": "action"})
        return {**data, "image": augmented["image"]}


def sft_color_jitter_policy():
    """JSON-serializable provenance for the default training-only policy."""
    return dict(
        version="s-series-sft-pil-input-color-jitter-v1",
        implementation="lerobot.policies.ego_qwen.vendor.data.s5_color_jitter.ColorJitterImages",
        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0,
        probability=1.0, order=["brightness", "contrast", "saturation"],
        shared_across_sample_cameras=True, future_targets=False,
        evaluation=False, normalization=False,
        rng="existing seeded training DataLoader workers (Python random)",
    )
