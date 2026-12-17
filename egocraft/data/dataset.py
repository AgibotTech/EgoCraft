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
"""Training samples from one or more LeRobot v3 datasets of one embodiment."""

from __future__ import annotations

import logging
import random
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..model.config import EgoCraftConfig
from .embodiments import Embodiment
from .normalize import QuantileNormalizer
from .transforms import SampleTransform

logger = logging.getLogger(__name__)


def delta_timestamps(config: EgoCraftConfig, embodiment: Embodiment) -> dict[str, list[float]]:
    """LeRobot ``delta_timestamps``: the action chunk and the camera history (plus the goal frame)."""
    fps = embodiment.fps
    history = [offset / fps for offset in config.observation_history_offsets]
    timestamps = {"action": [step / fps for step in range(config.chunk_size)]}
    for index, camera in enumerate(embodiment.cameras):
        goal = [config.chunk_size / fps] if index == 0 and config.use_goal_image_flow else []
        timestamps[f"observation.images.{camera}"] = history + goal
    return timestamps


class EgoCraftDataset(Dataset):
    """Concatenation of LeRobot datasets, each frame turned into a model sample.

    Every root is a local LeRobot v3 dataset with ``observation.state``, ``action``, the
    embodiment's cameras and a task string per frame.
    """

    def __init__(
        self,
        roots: Sequence[str],
        config: EgoCraftConfig,
        embodiment: Embodiment,
        normalizer: QuantileNormalizer,
        *,
        training: bool = True,
        color_jitter: float = 0.2,
        video_backend: str = "pyav",
        tolerance_s: float = 0.01,
    ):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if not roots:
            raise ValueError("Give at least one dataset root.")
        timestamps = delta_timestamps(config, embodiment)
        self.datasets = []
        for root in roots:
            dataset = LeRobotDataset(
                f"local/{Path(root).name}",
                root=root,
                delta_timestamps=timestamps,
                tolerance_s=tolerance_s,
                return_uint8=True,
                video_backend=video_backend,
            )
            if dataset.meta.fps != embodiment.fps:
                raise ValueError(
                    f"{root} is stored at {dataset.meta.fps} fps, the config sets data.fps={embodiment.fps}."
                )
            self.datasets.append(dataset)
        self.ends = np.cumsum([len(dataset) for dataset in self.datasets]).tolist()
        self.transform = SampleTransform(config, embodiment, normalizer, training=training, color_jitter=color_jitter)
        self.embodiment = embodiment
        logger.info(
            "EgoCraft dataset: %d frames, %d episodes from %d roots.",
            len(self),
            sum(dataset.num_episodes for dataset in self.datasets),
            len(self.datasets),
        )

    def __len__(self) -> int:
        return self.ends[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect_right(self.ends, index)
        start = self.ends[part - 1] if part else 0
        item = self.datasets[part][index - start]
        frames = {camera: item[f"observation.images.{camera}"] for camera in self.embodiment.cameras}
        return self.transform(
            frames,
            item["observation.state"].numpy(),
            item["task"],
            actions=item["action"].numpy(),
            action_is_pad=item["action_is_pad"].numpy(),
        )


class ResumableDistributedSampler(Sampler[int]):
    """Shuffled, rank-sharded indices; every epoch reshuffles with ``seed + epoch``.

    ``skip`` drops the first indices of this rank, to resume mid-epoch.
    """

    def __init__(self, size: int, *, rank: int, world_size: int, seed: int, epoch: int = 0, skip: int = 0):
        self.size, self.rank, self.world_size, self.seed = size, rank, world_size, seed
        self.epoch, self.skip = epoch, skip
        self.per_rank = size // world_size

    def __len__(self) -> int:
        return self.per_rank - self.skip

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator)[: self.per_rank * self.world_size]
        yield from order[self.rank :: self.world_size][self.skip :].tolist()

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy from the per-worker torch seed (itself derived from the rank seed)."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
