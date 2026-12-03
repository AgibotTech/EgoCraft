"""Write the pinned LeRobot train recipe. This script does not start training."""

import argparse
import json
from pathlib import Path

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.ego_qwen.configuration_ego_qwen import robocasa365_config

BEST_RUN = Path(
    "/mnt/public/zhonglinqing/code/forge-universal/outputs/exp_qwen3_config/robocasa365_history4_s5_34k_nomodebalance_4node_gbs128_1000k_20261126"
)
INITIALIZATION = "/mnt/public/huangyan/outputs/exp_s5_g2_reset_resume_10000_20261119_r11/hy_s5_qwen_original_200k_160gpu_g2reset10k_gs_1119r11/ckpt/50000"
NORM = "/mnt/public/zhonglinqing/data/RoboCasa365_OpenWAM_512_forge/norm/norm_stats.json"
VIEWS = Path("/mnt/huangyan/projects/Ego4Lerobot/robocasa365_frozen_views_20261202")


def recipe() -> TrainPipelineConfig:
    policy = robocasa365_config(
        qwen_model_name="/mnt/public/huangyan/models/Qwen/Qwen3.5-VL-4B-Instruct",
        init_checkpoint=INITIALIZATION,
        norm_stats_path=NORM,
        robocasa365_dataset_roots=tuple(
            str(VIEWS / name) for name in ("robocasa365-pretrain-atomic", "robocasa365-pretrain-composite")
        ),
    )
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="local/robocasa365", use_imagenet_stats=False, video_backend="pyav"),
        policy=policy,
        batch_size=2,
        seed=42,
        steps=2_000_000,
        save_freq=60_000,
        env_eval_freq=0,
        log_freq=200,
        tolerance_s=0.01,
        output_dir=Path("/mnt/huangyan/outputs/lerobot_robocasa365_history4_s5_50k_20261203"),
        job_name="lerobot_robocasa365_history4_s5_50k",
        num_workers=4,
    )
    cfg.accelerator.mixed_precision = "bf16"
    cfg.accelerator.gradient_accumulation.steps = 2
    cfg.parallelism.dp_shard = 32
    cfg.optimizer = policy.get_optimizer_preset()
    cfg.scheduler = policy.get_scheduler_preset()
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(recipe().to_dict(), indent=2) + "\n")
    print(args.output)
