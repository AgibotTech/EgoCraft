<div align="center">

# EgoCraft: A Recipe for Turning Human Experience into Robot Skills

[![Project Page](https://img.shields.io/badge/Project-Page-4572E7)](https://egocraft-research.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b)](https://egocraft-research.github.io/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow)](https://huggingface.co/agibot-world/EgoCraft)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

</div>

<p align="center"><img src="assets/figures/teaser.webp" width="95%"></p>

EgoCraft turns egocentric human video into robot skills. We pre-train a single policy on
**100K+ hours** of human and robot trajectories and **33M+ embodied question–answer pairs**.
Human and robot motion share one action space, and every clip supervises only what it can
support reliably: actions, future visual prediction, or embodied VQA.

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Environment Setup](#-environment-setup)
- [Fine-tuning on LeRobot Data](#-fine-tuning-on-lerobot-data)
- [Citation](#%EF%B8%8F-citation)

## 🏗 Architecture

<p align="center"><img src="assets/figures/figure6.webp" width="95%"></p>

<p align="center"><em>Training objectives, Qwen3.5-VL + flow-matching DiT, joint vision–action denoising, and the layerwise attention pattern.</em></p>

A Qwen3.5-VL backbone reads the cameras and the task string. A layerwise flow-matching DiT
cross-attends to each VLM layer and jointly denoises the action chunk with future head-view
DINOv3 tokens. Action + vision, vision-only and VQA samples share the same model: only the
supervised channels contribute to the loss.

## 🛠 Environment Setup

```bash
git clone https://github.com/AgibotTech/EgoCraft.git && cd EgoCraft
conda create -n egocraft python=3.10 -y && conda activate egocraft
pip install -e ".[kernels]"     # PyTorch >= 2.7 with CUDA

# pretrained EgoCraft, and DINOv3 (only needed with model.use_goal_image_flow=true)
huggingface-cli download agibot-world/EgoCraft --local-dir checkpoints/egocraft-pretrained
huggingface-cli download facebook/dinov3-vits16-pretrain-lvd1689m
```

## 🚀 Fine-tuning on LeRobot Data

EgoCraft trains on local [LeRobot v3](https://github.com/huggingface/lerobot) datasets. Each dataset
needs `observation.state`, `action`, a task string and `observation.images.<camera>` for every
camera; the first camera listed is the head camera.

Per arm, `observation.state` and `action` are `[xyz, rotvec, effector]` in the head-camera frame. State is
the current absolute pose and action the absolute target. EgoCraft places every arm in its own 26-d
block of the 52-d action space and learns pose deltas relative to the current state, while effector
channels stay absolute.

```bash
# 1. normalization statistics (computed on relative action chunks)
python scripts/compute_norm_stats.py --config configs/lerobot.yaml --output assets/my_data \
    data.roots=[/path/to/lerobot_dataset] data.num_arms=2 data.effector_dim=1

# 2. training (per node; drop NNODES/NODE_RANK on a single node)
NNODES=4 NODE_RANK=<0..3> MASTER_ADDR=<node-0 address> \
bash scripts/train.sh configs/lerobot.yaml \
    data.roots=[/path/to/lerobot_dataset] data.cameras=[head,left_wrist,right_wrist] \
    data.fps=30 data.num_arms=2 data.effector_dim=1 \
    data.norm_stats_path=assets/my_data/norm_stats.json \
    init_checkpoint=checkpoints/egocraft-pretrained
```

```python
from egocraft.serving import EgoCraftPolicy

policy = EgoCraftPolicy.from_pretrained("outputs/egocraft/checkpoints/0100000/pretrained")
actions = policy.predict(frames, state, "fold the towel")  # absolute targets, (chunk_size, num_arms * (6 + effector_dim))
```

`frames` maps each camera to its `(T, H, W, 3)` uint8 frames at `model.observation_history_offsets`.
`egocraft.data.ObservationHistory` builds those stacks over a closed-loop rollout.
`python -m egocraft.serving.server --checkpoint <pretrained dir>` serves the same policy over WebSocket.

## ✍️ Citation

The technical report will appear on arXiv soon. If you find this work useful, please cite:

```bibtex
@misc{egocraft2026,
  title  = {EgoCraft: A Recipe for Turning Human Experience into Robot Skills},
  author = {Huang, Yan and Zhong, Linqing and Zhao, Yang and Wang, Yingqiao and
            Zhang, Xinyue and Xu, Yuan and Xiong, Ziyu and Wu, Jing and Wan, Renxue and
            Peng, Bingcheng and Niyazi, Aogelijiang and Lyu, Daizhen and Ye, Lianjin and
            Hou, Zhiwen and Jiang, Bowen and Yu, Kunyu and Ren, Guanghui and Ding, Wenbo and
            Yao, Maoqing},
  year   = {2026},
  note   = {Technical Report}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
