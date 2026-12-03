"""Frozen atomic+composite concatenation for the RoboCasa365 EgoQwen recipe."""

import hashlib
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

import datasets
import torch
from torch.utils.data import Dataset

from lerobot.datasets.lerobot_dataset import LeRobotDataset


class FrozenRoboCasa365Dataset(Dataset):
    def __init__(self, roots: tuple[str, ...], *, video_backend: str = "pyav", tolerance_s: float = 0.01):
        if len(roots) != 2 or {Path(p).name for p in roots} != {
            "robocasa365-pretrain-atomic",
            "robocasa365-pretrain-composite",
        }:
            raise ValueError("The recipe requires exactly the frozen atomic and composite views.")
        signatures = {
            "robocasa365-pretrain-atomic": "4f4a3e268048849ec1d359ad88013aefe7693d075058d2cc86e81c18e2a4c5a0",
            "robocasa365-pretrain-composite": "362fb0eabd7260e77e7ae2f45c4ab47f740673fe6af961bbba8ac4dc56b3b6c4",
        }
        for path in roots:
            source = Path(path) / "meta/forge_robocasa365_source.json"
            if hashlib.sha256(source.read_bytes()).hexdigest() != signatures[Path(path).name]:
                raise ValueError(f"Frozen dataset identity changed: {path}")
        timestamps = {"action": [i / 20 for i in range(30)]}
        from .robocasa365 import CAMERAS, OFFSETS

        timestamps.update({f"observation.images.{cam}": [i / 20 for i in OFFSETS] for cam in CAMERAS})
        self._datasets = [
            LeRobotDataset(
                f"local/{Path(path).name}",
                root=path,
                delta_timestamps=timestamps,
                tolerance_s=tolerance_s,
                return_uint8=True,
                video_backend=video_backend,
            )
            for path in roots
        ]
        self._ends = []
        starts, ends, episode_indices = [], [], []
        frame_offset = episode_offset = 0
        for ds in self._datasets:
            meta = ds.meta
            if (
                meta.fps != 20
                or meta.features["action"]["shape"] != (15,)
                and list(meta.features["action"]["shape"]) != [15]
            ):
                raise ValueError("Expected native action15 at 20 FPS.")
            if list(meta.features["observation.state"]["shape"]) != [19]:
                raise ValueError("Expected native state19.")
            starts.extend(int(x) + frame_offset for x in meta.episodes["dataset_from_index"])
            ends.extend(int(x) + frame_offset for x in meta.episodes["dataset_to_index"])
            episode_indices.extend(range(episode_offset, episode_offset + ds.num_episodes))
            frame_offset += len(ds)
            episode_offset += ds.num_episodes
            self._ends.append(frame_offset)
        if (frame_offset, episode_offset) != (29106226, 32043):
            raise ValueError("Frozen RoboCasa365 frame/episode counts changed.")
        first = self._datasets[0].meta
        self.meta = SimpleNamespace(
            features=first.features,
            stats=first.stats,
            fps=20,
            robot_type="robocasa365",
            camera_keys=first.camera_keys,
            depth_keys=first.depth_keys,
            has_language_columns=first.has_language_columns,
            total_frames=frame_offset,
            total_episodes=episode_offset,
            episodes=datasets.Dataset.from_dict(
                {"dataset_from_index": starts, "dataset_to_index": ends, "episode_index": episode_indices}
            ),
        )
        self.num_frames, self.num_episodes = frame_offset, episode_offset
        self.episodes = None
        self.absolute_to_relative_idx = None
        self.image_transforms = None
        self.features = first.features
        self.repo_id = "local/robocasa365-frozen-atomic-composite"

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        part = bisect_right(self._ends, index)
        frame_offset = self._ends[part - 1] if part else 0
        item = self._datasets[part][index - frame_offset]
        episode_offset = sum(ds.num_episodes for ds in self._datasets[:part])
        item["episode_index"] = item["episode_index"] + episode_offset
        item["index"] = torch.tensor(index)
        return item
