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
"""Train EgoCraft with FSDP2.

    torchrun --nproc-per-node=8 -m egocraft.training.train --config configs/lerobot.yaml \
        data.roots=[/path/to/lerobot_dataset] init_checkpoint=/path/to/pretrained
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from ..data import (
    EgoCraftCollator,
    EgoCraftDataset,
    QuantileNormalizer,
    ResumableDistributedSampler,
    seed_worker,
)
from ..model import EgoCraftModel
from .checkpoint import checkpoint_dir, latest_checkpoint, load_checkpoint, prune_checkpoints, save_checkpoint
from .config import TrainConfig, load_config
from .distributed import all_reduce_mean, init_distributed, seed_everything, shard_model
from .optim import build_optimizer, build_scheduler

logger = logging.getLogger("egocraft.train")


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            out[key] = _to_device(value, device)
        elif isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


class _Batches:
    """Endless micro-batches over epochs, tracking the position for resuming."""

    def __init__(self, dataset, sampler: ResumableDistributedSampler, config: TrainConfig, collate):
        self.dataset, self.sampler, self.config, self.collate = dataset, sampler, config, collate
        self.epoch, self.consumed = sampler.epoch, sampler.skip // config.batch_size
        self._iterator = None

    def _loader(self) -> DataLoader:
        data = self.config.data
        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            sampler=self.sampler,
            num_workers=data.num_workers,
            collate_fn=self.collate,
            pin_memory=True,
            drop_last=True,
            prefetch_factor=data.prefetch_factor if data.num_workers else None,
            persistent_workers=False,
            worker_init_fn=seed_worker,
            multiprocessing_context="spawn" if data.num_workers else None,
        )

    def next(self) -> dict[str, Any]:
        while True:
            if self._iterator is None:
                self._iterator = iter(self._loader())
            try:
                batch = next(self._iterator)
                self.consumed += 1
                return batch
            except StopIteration:
                self.epoch, self.consumed = self.epoch + 1, 0
                self.sampler.set_epoch(self.epoch)
                self._iterator = None


def train(config: TrainConfig) -> None:
    info = init_distributed()
    logging.basicConfig(
        level=logging.INFO if info.is_main else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    torch.backends.cuda.matmul.allow_tf32 = config.tf32
    torch.backends.cudnn.allow_tf32 = config.tf32
    output_dir = Path(config.output_dir)
    if info.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "train_config.json").write_text(json.dumps(config.to_dict(), indent=2) + "\n")
    seed_everything(config.seed, info.rank)

    embodiment = config.embodiment
    if not config.data.norm_stats_path:
        raise ValueError("Set data.norm_stats_path (see scripts/compute_norm_stats.py).")
    normalizer = QuantileNormalizer.load(config.data.norm_stats_path)
    dataset = EgoCraftDataset(
        config.data.roots,
        config.model,
        embodiment,
        normalizer,
        training=True,
        color_jitter=config.data.color_jitter,
        video_backend=config.data.video_backend,
        tolerance_s=config.data.tolerance_s,
    )

    model = EgoCraftModel(config.model)
    if config.init_checkpoint and not config.resume:
        model.load_weights(config.init_checkpoint)
    model = shard_model(model, info.mesh, info.device)
    model.train()
    optimizer = build_optimizer(model, config.optim)
    scheduler = build_scheduler(optimizer, config.optim)

    step, epoch, skip = 0, 0, 0
    resume_from = latest_checkpoint(output_dir) if config.resume else None
    if resume_from is not None:
        state = load_checkpoint(resume_from, model, optimizer, rank=info.rank)
        step, epoch = state["step"], state["epoch"]
        skip = state["batches_in_epoch"] * config.batch_size
        scheduler.load_state_dict(state["scheduler"])
        logger.info("Resumed from %s at step %d.", resume_from, step)
    elif config.resume:
        logger.info("No checkpoint in %s; starting from scratch.", output_dir)

    sampler = ResumableDistributedSampler(
        len(dataset), rank=info.rank, world_size=info.world_size, seed=config.seed, epoch=epoch, skip=skip
    )
    batches = _Batches(dataset, sampler, config, EgoCraftCollator(config.model.qwen_model_name))
    wandb_run = None
    if info.is_main and config.wandb_project:
        import wandb

        wandb_run = wandb.init(project=config.wandb_project, config=config.to_dict(), dir=str(output_dir))

    global_batch = config.batch_size * config.grad_accum_steps * info.world_size
    logger.info(
        "Training %d steps, global batch %d (%d GPUs x %d x %d accumulation).",
        config.max_steps,
        global_batch,
        info.world_size,
        config.batch_size,
        config.grad_accum_steps,
    )
    window: dict[str, float] = defaultdict(float)
    window_steps, window_start = 0, time.perf_counter()
    while step < config.max_steps:
        for micro in range(config.grad_accum_steps):
            batch = _to_device(batches.next(), info.device)
            model.set_requires_gradient_sync(micro == config.grad_accum_steps - 1)
            output = model(**batch)
            (output["loss"] / config.grad_accum_steps).backward()
            for name, value in output.items():
                window[name] += float(value.detach()) / config.grad_accum_steps
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.optim.grad_clip_norm)
        if hasattr(grad_norm, "full_tensor"):
            grad_norm = grad_norm.full_tensor()
        window["grad_norm"] += float(grad_norm)
        lrs = {f"lr/{group['name']}": group["lr"] for group in optimizer.param_groups}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        window_steps += 1

        if step % config.log_every == 0 or step == config.max_steps:
            metrics = all_reduce_mean({k: v / window_steps for k, v in window.items()}, info.device)
            elapsed = time.perf_counter() - window_start
            metrics.update(lrs)
            metrics["sec_per_step"] = elapsed / window_steps
            metrics["samples_per_sec"] = global_batch * window_steps / elapsed
            metrics["epoch"] = batches.epoch
            if info.is_main:
                logger.info(
                    "step %d | loss %.4f | grad_norm %.3f | lr(vlm) %.2e | %.2f s/step",
                    step,
                    metrics["loss"],
                    metrics["grad_norm"],
                    metrics["lr/vlm"],
                    metrics["sec_per_step"],
                )
                with (output_dir / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps({"step": step, **metrics}) + "\n")
                if wandb_run is not None:
                    wandb_run.log(metrics, step=step)
            window.clear()
            window_steps, window_start = 0, time.perf_counter()

        if step % config.save_every == 0 or step == config.max_steps:
            directory = checkpoint_dir(output_dir, step)
            trainer_state = {
                "step": step,
                "epoch": batches.epoch,
                "batches_in_epoch": batches.consumed,
                "scheduler": scheduler.state_dict(),
                "world_size": info.world_size,
            }
            save_checkpoint(
                directory,
                model,
                optimizer,
                trainer_state,
                normalizer,
                rank=info.rank,
                processor_source=config.model.qwen_model_name,
            )
            logger.info("Saved %s", directory)
            if info.is_main:
                prune_checkpoints(output_dir, config.keep_last_checkpoints)
            dist.barrier()

    if wandb_run is not None:
        wandb_run.finish()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML training config.")
    parser.add_argument("overrides", nargs="*", help="key=value overrides, e.g. max_steps=10 data.num_workers=2")
    args = parser.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
