"""Forge's warmup/cosine/constant tail on LeRobot's microbatch clock."""

import math
from dataclasses import dataclass

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from lerobot.optim.schedulers import LRSchedulerConfig


@LRSchedulerConfig.register_subclass("egoqwen_optimizer_clock")
@dataclass
class EgoQwenOptimizerClockSchedulerConfig(LRSchedulerConfig):
    num_warmup_steps: int = 1000
    num_decay_steps: int = 100000
    accumulation_steps: int = 2
    min_lr_ratio: float = 0.1

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        del num_training_steps  # A shorter run must not silently rescale the recipe.
        if self.accumulation_steps < 1 or not 0 <= self.num_warmup_steps < self.num_decay_steps:
            raise ValueError("Expected positive accumulation and 0 <= warmup < decay.")

        def factor(micro_step: int) -> float:
            step = micro_step // self.accumulation_steps
            if step < self.num_warmup_steps:
                return step / max(1, self.num_warmup_steps)
            progress = min(
                1.0, (step - self.num_warmup_steps) / (self.num_decay_steps - self.num_warmup_steps)
            )
            return self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        return LambdaLR(optimizer, factor)
