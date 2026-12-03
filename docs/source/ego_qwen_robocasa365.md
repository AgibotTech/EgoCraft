# EgoQwen: RoboCasa365 S5-50k / history4 recipe

This is an opt-in reproduction of the RoboCasa365 recipe whose original
step-150000 checkpoint scored 1447/2500 (57.88%). Reusing that checkpoint for
inference and retraining from S5 are separate workflows. The default training
initializer was changed to S5-50000 on 2026-12-03 at the user's request.
The original score belongs to S5-34000 initialization; it does not describe
the new50k variant. A reproduced configuration is not, by itself, a reproduced
benchmark score. `train_s5_34k_reference.json` preserves the original recipe.

## Reference contract

| Setting | Value |
| --- | --- |
| Training data | Frozen atomic + composite views; 32043 episodes, 29106226 frames, 20 FPS |
| Training initialization | Huangyan S5 step50000, fresh LeRobot optimizer/scheduler; original reference used34000 |
| Model | Qwen3.5-VL-4B, SDPA, 448 square RGB |
| Inputs | Four images per camera, offsets `[-6,-4,-2,0]`; three views; current state19 only |
| Image order | Three old exterior-left images, three old wrist images, three old exterior-right images, then the three current views |
| Targets | Native action15 converted to rotvec pack52; 12 valid controller channels; horizon30 |
| Loss | Standard uniform masked action flow matching; train VLM + action expert; no mode-balanced loss, no future-image loss |
| Augmentation | PIL brightness/contrast/saturation 0.2 in that order, one set of factors shared by all 12 images |
| State dropout | 0 |
| Weight decay | 1e-8 on every trainable VLM and action parameter, including biases/norms |
| Batch | 4 nodes × 8 H200; local2 × accumulation2 = global128 |
| Seed | 42 |
| Peak learning rates | VLM 1e-5, action 1e-4 |
| Schedule | Optimizer-step clock; linear warmup1000, cosine to100000, constant 10% tail |
| Training length | 1000000 optimizer updates = 2000000 LeRobot microsteps |
| Saving | Every30000 optimizer updates = `save_freq=60000` |
| Gradient checkpointing | Disabled, matching the reference |
| Evaluation | Frozen 50 tasks, pretrain split, seeds0–49, render512/input448, denoise4 |
| Control | Predict30/execute15; capture RGB at every control step, including queued-action steps |
| Horizon | `round(get_task_horizon(task) * 4/3)` for the pinned RoboCasa1.0.1 registry |
| Gate | In predicted arm mode (`native12[11] < 0`), zero base channels7:10, preserving torso and other channels |
| Noise | `42 + seed*100003 + query`, reset Python/NumPy/Torch/CUDA RNGs per query |

The action conversion does not multiply by OSC's physical .05/.5 scales and
does not subtract the current achieved pose. Gripper and controller mode use
the original sign/threshold rules. The simulator's state19 gripper input is
`clip(2*(finger0-finger1)/0.1 - 1, -1, 1)`.

The `embodiment=robocasa365` path is action-only: its target encoder is
`qwen_self`, with goal-image flow disabled. The final model has1373 tensors.
Loading S5-34000 or S5-50000 explicitly discards only its211 DINO tensors and four unused
image-flow projection tensors; all retained VLM/action weights must match.
Loading the150000 model requires all1373 tensors. This is initialization, not
an optimizer-equivalent resume of the Forge run.

## Code and environment

Repository: `/mnt/huangyan/projects/Ego4Lerobot/lerobot`

The environment used for model checks is
`/mnt/huangyan/envs/wuji_qwen_gs/bin/python` (Torch2.8 NVIDIA build,
Transformers5.3.0), matching the existing Forge runtime family. The separate
`lerobot_env` has newer Torch/Transformers and is not the numerical-parity
reference environment. The example network scripts additionally require `websockets` and `msgpack`.
The reused environment has draccus0.10.0; current LeRobot requires0.11.6.
An isolated dependency overlay is installed at
`/mnt/huangyan/projects/Ego4Lerobot/robocasa365_runtime_deps`; prepend it to
`PYTHONPATH` for recipe parsing and training, without modifying the shared
model environment. The simulator's missing network dependencies are isolated
at `/mnt/huangyan/projects/Ego4Lerobot/robocasa365_sim_deps`.

To recreate the overlays (no source or shared-environment changes):

```bash
UV_CACHE_DIR=/mnt/huangyan/caches/uv uv pip install \
  --python /mnt/huangyan/envs/wuji_qwen_gs/bin/python \
  --target /mnt/huangyan/projects/Ego4Lerobot/robocasa365_runtime_deps \
  --no-deps 'draccus>=0.11.6,<0.12.0'
UV_CACHE_DIR=/mnt/huangyan/caches/uv uv pip install \
  --python /mnt/public/zhonglinqing/environments/robocasa365/bin/python \
  --target /mnt/huangyan/projects/Ego4Lerobot/robocasa365_sim_deps \
  --no-deps msgpack 'websockets>=14,<18'
```

Before importing training/model code, keep all writable caches and temporary
files under `/mnt/huangyan`, with run/rank-private compiler and IPC locations
on actual Workers. The existing production startup gates still apply: trainer
UID20566, only IPC_LOCK, simultaneous rank import/FD checks, and real
production-saver step0 readback before the first optimizer update. These
configuration examples do not allocate resources or launch a GS Job.

## Frozen data

The original `/mnt/public/zhonglinqing/.../views` trees retain absolute links
to `/mnt/zhonglinqing/...`. `prepare_views.py` creates an independent tree of
links under our project and resolves only this mount alias. It verifies the
link targets before writing and refuses conflicting existing links. It does
not convert or copy videos or alter the original data.

```bash
cd /mnt/huangyan/projects/Ego4Lerobot/lerobot
uv run --no-project --python /mnt/huangyan/envs/wuji_qwen_gs/bin/python python \
  examples/egoqwen/robocasa365/prepare_views.py \
  --source /mnt/public/zhonglinqing/data/RoboCasa365_OpenWAM_512_forge/views \
  --destination /mnt/huangyan/projects/Ego4Lerobot/robocasa365_frozen_views_20261202
```

The dataset factory activates this concatenation only when
`policy.robocasa365_dataset_roots` is provided for RoboCasa365. Both frozen
source-manifest SHA values, schema and total counts are checked. Native
LeRobot readers retain episode-bounded history and action padding. The policy
zeros padded EEF/base/torso velocities while retaining padded discrete controls,
matching the reference. It applies the original q01/q99 normalization once,
on the packed52 layout, with epsilon1e-6 and clipping to[-1,1]. The norm SHA
is pinned to `e43de1675eaa637fa74e11e65d32b0b7ffea293f8498831852e784e049de83ed`.

## Training configuration

`examples/egoqwen/robocasa365/train.json` is a complete LeRobot training config.
Regenerate it with `make_recipe.py --output <path>` (defaults to S5-50000). The initializer, both
frozen dataset paths, schedule and optimizer settings are included. The
`egoqwen_optimizer_clock` scheduler floors the microbatch count by GA2, so both
microbatches in one optimizer update use the same learning rate. It retains
the100k decay horizon even if a shorter diagnostic run is requested.

After the actual32-GPU production gates, the normal LeRobot entry point uses:

```bash
# On each of the four allocated Workers, with their own NODE_RANK and caches:
PYTHONPATH=/mnt/huangyan/projects/Ego4Lerobot/robocasa365_runtime_deps:/mnt/huangyan/projects/Ego4Lerobot/lerobot/src \
/mnt/huangyan/envs/wuji_qwen_gs/bin/python -m torch.distributed.run \
  --nnodes=4 --nproc_per_node=8 --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  -m lerobot.scripts.lerobot_train \
  --config_path=/mnt/huangyan/projects/Ego4Lerobot/lerobot/examples/egoqwen/robocasa365/train.json
```

LeRobot uses its FSDP2/AdamW trainer here, while the reference used Forge and
DeepSpeed. The model/data/loss/LR/batch contract is reproduced; sampler/RNG
ordering and distributed floating-point reductions can differ, so a fresh
training run is not expected to reproduce the original weights bit-for-bit.
Do not call a Forge model-only checkpoint a LeRobot optimizer resume.

## Inference with the existing best checkpoint

The model server imports only this LeRobot checkout. It binds to localhost;
the simulator can retain its existing separate Python environment. Set MNT
cache/TMP paths before running it.

```bash
cd /mnt/huangyan/projects/Ego4Lerobot/lerobot
PYTHONPATH=src uv run --no-project --python /mnt/huangyan/envs/wuji_qwen_gs/bin/python python \
  examples/egoqwen/robocasa365/serve.py \
  --checkpoint=/mnt/public/zhonglinqing/code/forge-universal/outputs/exp_qwen3_config/robocasa365_history4_s5_34k_nomodebalance_4node_gbs128_1000k_20261126/ckpt/150000 \
  --norm=/mnt/public/zhonglinqing/data/RoboCasa365_OpenWAM_512_forge/norm/norm_stats.json \
  --qwen=/mnt/public/huangyan/models/Qwen/Qwen3.5-VL-4B-Instruct \
  --port=29635
```

For a LeRobot-exported `pretrained_model` directory, add
`--lerobot-checkpoint` and pass that directory. `predict_action_chunk` returns
unnormalized pack52; `predict_native_action_chunk` returns the executable
native12 representation. The example client applies the base-mode gate after
choosing each executable command, exactly as the original client does.

The simulator's editable package paths need the `/mnt/public` aliases on this
host:

```bash
PYTHONPATH=/mnt/huangyan/projects/Ego4Lerobot/robocasa365_sim_deps:/mnt/public/zhonglinqing/code/robocasa365:/mnt/public/zhonglinqing/code/robosuite-robocasa365 \
MUJOCO_GL=egl /mnt/public/zhonglinqing/environments/robocasa365/bin/python \
  examples/egoqwen/robocasa365/evaluate.py \
  --port=29635 --output=/mnt/huangyan/outputs/lerobot_robocasa365_eval150k_20261202
```

Because the public asset mount is read-only, the client routes `MJCFObject`
XML inputs through `<output>/sim_assets`: requested XML bytes are copied and
SHA recorded, adjacent meshes/textures remain links to the original files.
Only the per-process constructor path is redirected, so RoboCasa's temporary
XML writes stay in our output directory. The original simulator sources,
assets and physics parameters are preserved.

Omitting `--task` evaluates all50 frozen tasks with50 seeds each. For a small
integration check use `--task=CloseFridge --trials=1` and a separate output
folder. `protocol.json` and `task_groups.json` are copied from the original
150k evaluation artifacts. The client records the actual server checkpoint,
norm and protocol identity, resumes matching completed episodes, and rejects
an output directory with a different identity. It produces one JSON per
trial and a grouped summary. A small integration check is not a2500-episode
benchmark reproduction.

## Validation evidence

Development receipts and logs:
`/mnt/huangyan/experiment_records/lerobot_robocasa365_20261202`.
The local mirrored audit is under `artifacts/lerobot_robocasa365_20261202`.
Completed checks:

- Twelve policy tests passed; full training JSON parsed and validated; trainer import passed with the isolated draccus overlay.
- Strict S5-34k initialization and strict150k loading; 12-image CUDA inference,
  finite training loss/gradients, zero optimizer updates.
- Original Forge prediction versus LeRobot: maximum absolute difference
  `5.790548662787387e-08` on the fixed synthetic input/RNG check.
- Training ColorJitter pixels match the original under a fixed seed;100 synthetic raw simulator states map identically to state19.
- Four real samples (first/last in each view): identical images, normalized
  state/actions and tail padding under original and migrated transforms.
- All5040 frozen dataset task strings fit the pure-text256-token policy;
  the maximum is49 tokens with the actual Qwen tokenizer.
- Actual CloseFridge seed0 closed-loop integration succeeded:170 control steps,
  12 policy queries,1200-step allowed horizon, predict30/execute15. The temporary
  localhost server was stopped afterward; no other process was touched.
  Results: `/mnt/huangyan/outputs/lerobot_robocasa365_integration150k_20261203`.

See `model_validation.json`, `parity_validation.json`, `dataset_receipt.json`
`config_validation.json`, and `integration_validation.json` in the evidence directory.
Refer to the final receipts for which CPU, GPU, reference-parity and simulator
checks actually completed. The previous150k numerical/closed-loop checks are historical reference-model checks,
not performance validation of a newly trained50k variant. See
`s5_50k_initialization_20261203.json` for the new initializer identity check.
No32-GPU training or2500-episode benchmark is
implicitly launched by generating the configuration.
