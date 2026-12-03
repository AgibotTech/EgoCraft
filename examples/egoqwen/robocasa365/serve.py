"""Serve the standalone LeRobot policy to the pinned RoboCasa365 simulator client."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import msgpack_numpy
import numpy as np
import torch
from websockets.sync.server import serve

from lerobot.policies.ego_qwen.configuration_ego_qwen import robocasa365_config
from lerobot.policies.ego_qwen.modeling_ego_qwen import EgoQwenPolicy
from lerobot.policies.ego_qwen.robocasa365 import CAMERAS, NORM_SHA256, state19_from_observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--norm", type=Path, required=True)
    parser.add_argument("--qwen", required=True)
    parser.add_argument("--port", type=int, default=29635)
    parser.add_argument("--lerobot-checkpoint", action="store_true")
    args = parser.parse_args()
    norm_file = args.norm / "norm_stats.json" if args.norm.is_dir() else args.norm
    norm_sha = hashlib.sha256(norm_file.read_bytes()).hexdigest()
    if norm_sha != NORM_SHA256:
        raise ValueError("The normalization file differs from the frozen 150k protocol.")
    config = robocasa365_config(
        qwen_model_name=args.qwen,
        norm_stats_path=str(args.norm),
        init_checkpoint="" if args.lerobot_checkpoint else str(args.checkpoint),
    )
    policy = (
        (
            EgoQwenPolicy.from_pretrained(args.checkpoint, config=config, strict=True)
            if args.lerobot_checkpoint
            else EgoQwenPolicy(config)
        )
        .cuda()
        .eval()
    )
    metadata = {
        "checkpoint": str(args.checkpoint),
        "strict_load": True,
        "norm_sha256": norm_sha,
        "horizon": 30,
        "execute_steps": 15,
        "denoise": 4,
        "image_count": 12,
        "domain_id": 10,
        "observation_history": {"offsets": [-6, -4, -2, 0]},
        "action_space": "native12",
        "render_size": 512,
        "model_image_size": 448,
    }
    print("READY " + json.dumps(metadata), flush=True)

    def connection(socket):
        socket.send(msgpack_numpy.packb(metadata))
        for message in socket:
            data = msgpack_numpy.unpackb(message)
            state = data.get("observation.state")
            if state is None:
                state = state19_from_observation(data["raw_state"])
            batch = {"observation.state": torch.as_tensor(state).unsqueeze(0), "task": [data["prompt"]]}
            for cam in CAMERAS:
                pixels = np.array(data[f"observation.images.{cam}"], dtype=np.uint8, copy=True)
                batch[f"observation.images.{cam}"] = torch.from_numpy(pixels).permute(0, 3, 1, 2).unsqueeze(0)
            seed = int(data["_eval_noise_seed"]) % (2**32)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            start = time.perf_counter()
            commands = policy.predict_native_action_chunk(batch, base_mode_gate=False).cpu().numpy()[0]
            if commands.shape != (30, 12) or not np.isfinite(commands).all():
                raise RuntimeError("Invalid native command chunk.")
            socket.send(
                msgpack_numpy.packb(
                    {"actions": commands, "server_timing": {"infer_ms": (time.perf_counter() - start) * 1000}}
                )
            )

    with serve(connection, "127.0.0.1", args.port, compression=None, max_size=None) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
