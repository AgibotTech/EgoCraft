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
"""Checkpoints: sharded training state for resuming, plus a consolidated model for inference.

Layout of ``<output_dir>/checkpoints/<step>/``:

* ``state/``: model and optimizer shards (``torch.distributed.checkpoint``).
* ``trainer_state.json``: step, data position and scheduler state.
* ``rng/rank_<r>.pt``: per-rank random states.
* ``pretrained/``: ``config.json``, ``model.safetensors``, ``norm_stats.json`` and ``vlm/``,
  loadable with ``EgoCraftModel.from_pretrained`` / ``EgoCraftPolicy.from_pretrained``.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from ..data.normalize import QuantileNormalizer
from ..model.egocraft import EgoCraftModel

logger = logging.getLogger(__name__)

PRETRAINED_DIR = "pretrained"


def checkpoint_dir(output_dir: str | Path, step: int) -> Path:
    return Path(output_dir) / "checkpoints" / f"{step:07d}"


def latest_checkpoint(output_dir: str | Path) -> Path | None:
    root = Path(output_dir) / "checkpoints"
    done = [p for p in root.glob("[0-9]" * 7) if (p / "trainer_state.json").is_file()] if root.is_dir() else []
    return max(done, key=lambda p: int(p.name)) if done else None


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def _set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(
    directory: Path,
    model: EgoCraftModel,
    optimizer: torch.optim.Optimizer,
    trainer_state: dict[str, Any],
    normalizer: QuantileNormalizer,
    *,
    rank: int,
    processor_source: str,
) -> None:
    """Collective: every rank must call it."""
    directory.mkdir(parents=True, exist_ok=True)
    dcp.save(
        {"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, optimizer)},
        checkpoint_id=str(directory / "state"),
    )
    (directory / "rng").mkdir(exist_ok=True)
    torch.save(_rng_state(), directory / "rng" / f"rank_{rank}.pt")

    full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        pretrained = directory / PRETRAINED_DIR
        model.save_pretrained(
            pretrained,
            state_dict={k: v for k, v in full.items() if not k.startswith("goal_encoder.")},
            processor_source=processor_source,
        )
        normalizer.save(pretrained)
        # Written last: its presence marks a complete checkpoint.
        (directory / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2) + "\n")
    del full
    dist.barrier()


def load_checkpoint(
    directory: Path, model: EgoCraftModel, optimizer: torch.optim.Optimizer, *, rank: int
) -> dict[str, Any]:
    state = {"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, optimizer)}
    dcp.load(state, checkpoint_id=str(directory / "state"))
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, optimizer, state["optim"])
    rng_file = directory / "rng" / f"rank_{rank}.pt"
    if rng_file.is_file():
        _set_rng_state(torch.load(rng_file, weights_only=False))
    return json.loads((directory / "trainer_state.json").read_text())


def prune_checkpoints(output_dir: str | Path, keep: int) -> None:
    root = Path(output_dir) / "checkpoints"
    done = sorted(
        (p for p in root.glob("[0-9]" * 7) if (p / "trainer_state.json").is_file()), key=lambda p: int(p.name)
    )
    for old in done[:-keep] if keep > 0 else []:
        shutil.rmtree(old, ignore_errors=True)
        logger.info("Removed old checkpoint %s", old)
