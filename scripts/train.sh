#!/usr/bin/env bash
# Launch EgoCraft training with torchrun on one or more nodes.
#
# Single node:  bash scripts/train.sh configs/lerobot.yaml init_checkpoint=/path/to/pretrained
# Multi node (run on every node):
#   NNODES=4 NODE_RANK=<0..3> MASTER_ADDR=<node 0 address> bash scripts/train.sh configs/lerobot.yaml ...
# Everything after the config is a key=value override.
set -euo pipefail

config=${1:?Usage: scripts/train.sh CONFIG [key=value ...]}
shift

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TOKENIZERS_PARALLELISM=false

exec "${PYTHON:-python}" -m torch.distributed.run \
    --nnodes="${NNODES:-1}" \
    --nproc-per-node="${NPROC_PER_NODE:-8}" \
    --node-rank="${NODE_RANK:-0}" \
    --master-addr="${MASTER_ADDR:-127.0.0.1}" \
    --master-port="${MASTER_PORT:-29500}" \
    -m egocraft.training.train --config "$config" "$@"
