# EgoQwen

EgoQwen is a 4B vision-language-action policy. It combines a Qwen3.5-VL
backbone with a layerwise flow-matching action expert and a frozen DINOv3 goal
encoder. The action expert is the Forge `Qwen_PI` model. LeRobot trains and
saves it. Forge still owns the head-frame hand adapter, the pad-to-52 layout,
and the quantile statistics.

LeRobot provides EgoQwen through the `egoqwen` policy type. `EgoQwen` and
`egoqwen` are placeholder names. Replace them together before submission.

<Tip>

One `lerobot-train` job is one hand. Set `--policy.embodiment=gripper` for the
1-DoF gripper, or `--policy.embodiment=wuji` for the 20-DoF Wuji hand. Both use
the same head-frame adapter and the same 52-d canvas. Wrist DINO stays off.

</Tip>

## Model Overview

EgoQwen conditions action generation on three cameras, the robot state, and the
dataset task string. It predicts a 30-step chunk of continuous actions with
flow matching. The future `top_head` frame, one second ahead at 30 fps, is the
goal image for the frozen DINO encoder. Wrist cameras stay on the current
frame.

The SFT recipe uses:

- Qwen3.5-VL-4B and DINOv3 ViT-S/16;
- a 52-dimensional padded state and action canvas;
- 30-step action chunks and a 4-step flow sampler;
- q01/q99 normalization after the hand adapter, not before it;
- flash attention, with SDPA as the fallback when `flash_attn` is missing;
- VLM learning rate 0.4× the base rate, and action-expert learning rate 4×.

The Forge step-50000 checkpoint is the initialization for this task. It is not
a task-specific policy until it is fine-tuned on task 203983.

### What the LeRobot Integration Covers

- Standard `policy.type=egoqwen` configuration.
- Fine-tuning with `lerobot-train` and the LeRobot checkpoint layout.
- Loading a Forge task-model safetensors file through `--policy.init_checkpoint`.
- The Forge hand pipeline inside the policy: reindex, head-frame adapter,
  resize to 448, training-only color jitter, pad to 52, layout mask, and
  quantile normalization. The gripper keeps 7 supervised dims per arm. The
  Wuji hand keeps all 26.
- Forge's SFT color jitter on the current cameras only. Brightness, contrast,
  and saturation are each 0.2, hue stays 0, and one factor set is shared by
  the three cameras. The future head goal is not jittered. Inference skips it.
- Current-frame wrists and a future head goal. LeRobot loads the same time
  indices for every camera; the policy drops the future wrist frames.
- Identity LeRobot preprocessors and postprocessors. Quantiles are applied
  inside the policy because they are computed on the padded canvas.

The integration does not cover text or VQA co-training, mixture datasets, or
an inverse of the head-frame adapter. `predict_action_chunk` returns the
unnormalized 52-d head-frame canvas. That tensor has the dataset action width,
and it is not the raw dataset field order.

## Installation Requirements

EgoQwen needs an NVIDIA GPU and the Forge runtime that can import `Qwen_PI`,
`pinocchio`, and `ik_7d`. The interpreter used for the SFT is
`/mnt/huangyan/envs/wuji_qwen_gs/bin/python`. It has PyTorch 2.8, Transformers
5.3, and flash attention 2.7.4. Point `PYTHONPATH` at this LeRobot checkout and
at the Forge sources:

```bash
export PYTHONPATH=/mnt/huangyan/projects/Ego4Lerobot/lerobot/src:/mnt/huangyan/projects/Ego4Lerobot/forge/src
```

Run training with that interpreter:

```bash
/mnt/huangyan/envs/wuji_qwen_gs/bin/python -m lerobot.scripts.lerobot_train ...
```

`/mnt/huangyan/projects/Ego4Lerobot/lerobot_env` can import LeRobot, but it does
not have the Forge stack. Do not mix the two environments' site-packages.

There is no `lerobot[egoqwen]` extra. The policy is registered by importing
this checkout.

## Checkpoints

| Role | Path | What it is |
| ---- | ---- | ---------- |
| Initialization | `/mnt/huangyan/outputs/exp_ego_ablation_text256_bs16_20261112/hy_ego_6d_graded_50k_32gpu_nogc_gs_1112mntstep0r4/ckpt/50000` | Forge task-model safetensors. Loaded by `--policy.init_checkpoint`. |
| Qwen3.5-VL-4B | `/mnt/huangyan/models/Qwen/Qwen3.5-VL-4B-Instruct` | Backbone. `Qwen_PI` loads it, then the Forge weights overwrite it. |
| DINOv3 ViT-S/16 | `/mnt/huangyan/models/Dino/dinov3-vits16-pretrain-lvd1689m` | Frozen goal encoder. |
| LeRobot resume | `checkpoints/<step>/pretrained_model` | Written by `lerobot-train`. Load it with `--policy.path`. |

Pass the Forge directory to `--policy.init_checkpoint`. Do not pass it as
`--policy.path`. A LeRobot resume clears `init_checkpoint` while it loads, so
the Forge file is not applied a second time.

A saved LeRobot checkpoint contains `config.json`, `model.safetensors`, the
identity processors, and `training_state/` with the optimizer and scheduler.
The quantile file is not copied into the checkpoint. Inference still needs
`--policy.norm_stats_path`.

## Usage

Select the policy with:

```bash
--policy.type=egoqwen
```

Start from the Forge checkpoint with:

```bash
--policy.init_checkpoint=/mnt/huangyan/outputs/exp_ego_ablation_text256_bs16_20261112/hy_ego_6d_graded_50k_32gpu_nogc_gs_1112mntstep0r4/ckpt/50000
--policy.norm_stats_path=/mnt/public/zhaoyang/bread_203962_train/qwen_abc/norm_stats/task_203983
```

Resume or evaluate a LeRobot checkpoint with `--policy.path` pointing at its
`pretrained_model` directory, and keep the same `norm_stats_path`.

## Data Requirements

The SFT dataset is
`/mnt/huangyan/datasets/ego_atomic/task_203983_dataset_902680`
(the same tree is also under `/mnt/public/huangyan/datasets/...`). It is G2A,
30 fps, 120 episodes, and 53102 frames. The task string stored in the dataset
is the language prompt. This task is "Stack the three bowls."

The train split is
`/mnt/public/zhaoyang/bread_203962_train/qwen_abc/splits/task_203983.json`.
Train on `selected_episode_indices` (100 episodes). Do not train on
`held_out_episode_indices` (20 episodes). Pass the train indices with
`--dataset.episodes`.

Required image keys:

- `observation.images.top_head`
- `observation.images.hand_left`
- `observation.images.hand_right`

The dataset also needs `observation.state` and `action`. Raw state is 290-d
and raw action is 52-d for the gripper. A Wuji episode is wider, because each
hand carries 20 finger joints. The policy reindexes those fields, runs the
head-frame adapter, and pads both to 52. The gripper mask has 14 valid action
dimensions. The Wuji mask uses all 52. Quantile statistics live in
`/mnt/public/zhaoyang/bread_203962_train/qwen_abc/norm_stats/task_203983`
and are applied to the padded canvas. LeRobot's own normalizer stays
`IDENTITY`, so dataset stats are not a substitute for that file.

`image_observation_delta_indices` is `[0, chunk_size]`. At 30 fps, index 30 is
the head image one second ahead. The same indices are loaded for the wrists,
and the policy keeps only their current frame.

## Training

The task recipe is 8 GPUs, batch size 16 on each GPU, and gradient accumulation
2. That is an effective batch of 256. LeRobot counts micro-steps, so
`--steps=20000` is 10000 optimizer updates. The config's warmup of 2000 and
decay of 20000 are already in micro-steps. `--save_freq=4000` saves every 2000
optimizer updates. A shorter `--steps` scales the schedule down automatically.

### Training Command Example

```bash
lerobot-train \
  --policy.type=egoqwen \
  --policy.embodiment=gripper \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --policy.attn_implementation=flash_attention_2 \
  --policy.norm_stats_path=/mnt/public/zhaoyang/bread_203962_train/qwen_abc/norm_stats/task_203983 \
  --policy.init_checkpoint=/mnt/huangyan/outputs/exp_ego_ablation_text256_bs16_20261112/hy_ego_6d_graded_50k_32gpu_nogc_gs_1112mntstep0r4/ckpt/50000 \
  --dataset.repo_id=local/task_203983_dataset_902680 \
  --dataset.root=/mnt/huangyan/datasets/ego_atomic/task_203983_dataset_902680 \
  --dataset.episodes='[...selected_episode_indices...]' \
  --batch_size=16 \
  --steps=20000 \
  --save_freq=4000 \
  --accelerator.mixed_precision=bf16 \
  --accelerator.gradient_accumulation.steps=2 \
  --output_dir=outputs/train/egoqwen_203983 \
  --job_name=egoqwen_203983
```

Fill `--dataset.episodes` from `selected_episode_indices` in the split file.
Launch the same command on 8 GPUs.

A single H200 at batch size 4 used about 52 GB with gradient checkpointing and
finished 100 steps with a LeRobot checkpoint. Batch size 16 is the recipe, not
the single-GPU check.

## Key Configuration Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `qwen_model_name` | local Qwen3.5-VL-4B directory | Backbone directory or Hub id |
| `dino_model_name` | local DINOv3 ViT-S/16 directory | Frozen goal encoder |
| `chunk_size` | `30` | Actions predicted per chunk. At 30 fps this is one second |
| `n_action_steps` | `30` | Actions executed before replanning |
| `embodiment` | `gripper` | `gripper` or `wuji`. One job trains one hand |
| `max_state_dim` | `52` | State width after the head-frame pad |
| `max_action_dim` | `52` | Action width after the head-frame pad |
| `image_resolution` | `(448, 448)` | Qwen image size |
| `attn_implementation` | `flash_attention_2` | Falls back to SDPA inside Forge when flash attention is absent |
| `use_wrist_dino` | `false` | This SFT does not use wrist DINO |
| `state_dropout_prob` | `0.5` | Dropout on the state token |
| `checkpoint_mode` | `ffn` | `ffn` checkpoints the action feed-forward. `blocks` checkpoints whole blocks |
| `norm_stats_path` | empty | Required. Task quantile stats, applied after padding |
| `init_checkpoint` | empty | Forge safetensors directory. Leave empty when resuming a LeRobot checkpoint |
| `optimizer_lr` | `2.5e-5` | Base AdamW rate. VLM uses 0.4× and the action expert uses 4× |
| `optimizer_weight_decay` | `0.05` | Applied to action matrices. VLM decay is 0 |
| `scheduler_warmup_steps` | `2000` | Warmup in trainer micro-steps |
| `scheduler_decay_steps` | `20000` | Decay in trainer micro-steps |
| `scheduler_decay_lr` | `1e-6` | Final learning rate |

## Evaluation and Inference

`select_action` queues `n_action_steps` and returns one action at a time.
`predict_action_chunk` returns a float32 tensor of shape
`[batch, chunk_size, 52]` on the unnormalized head-frame canvas.

Do not send that tensor to the robot as a raw dataset action. The inverse of
the head-frame adapter is not implemented, and `lerobot-eval` has no
environment for this task. A LeRobot checkpoint can be loaded for a forward
pass. Task success still needs the inverse adapter and a matching robot
runtime.

## References

- SFT dataset: `/mnt/huangyan/datasets/ego_atomic/task_203983_dataset_902680`
- Train split: `/mnt/public/zhaoyang/bread_203962_train/qwen_abc/splits/task_203983.json`
- Quantile stats: `/mnt/public/zhaoyang/bread_203962_train/qwen_abc/norm_stats/task_203983`
- Forge initialization: `/mnt/huangyan/outputs/exp_ego_ablation_text256_bs16_20261112/hy_ego_6d_graded_50k_32gpu_nogc_gs_1112mntstep0r4/ckpt/50000`

## License

The LeRobot wrapper follows the license of this LeRobot checkout. Qwen, DINOv3,
and the Forge checkpoint keep the licenses of their own weights.
