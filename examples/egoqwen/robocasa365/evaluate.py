"""Run the frozen 50-task protocol in the existing RoboCasa365 simulator environment.

The simulator and LeRobot model may use different Python environments. The
model server owns preprocessing and weights; this client captures every RGB
control step, queries every 15 steps, and applies the original base-mode gate.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import msgpack_numpy
import numpy as np
from sim_assets import enable_writable_assets
from websockets.sync.client import connect

CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
OFFSETS = (-6, -4, -2, 0)


def run_episode(env, socket, *, seed, horizon):
    obs, info = env.reset(seed=seed)
    prompt = str(obs["annotation.human.task_description"])
    success = bool(info.get("success", False))
    history = deque(maxlen=7)
    query, steps = 0, 0
    for step in range(horizon):
        if success:
            break
        history.append({cam: np.array(obs[f"video.{cam}"], dtype=np.uint8, copy=True) for cam in CAMERAS})
        if step % 15 == 0:
            data = {
                "prompt": prompt,
                "raw_state": {k: v for k, v in obs.items() if k.startswith("state.")},
                "_eval_noise_seed": 42 + seed * 100003 + query,
            }
            data.update(
                {
                    f"observation.images.{cam}": np.stack(
                        [history[max(0, len(history) - 1 + offset)][cam] for offset in OFFSETS]
                    )
                    for cam in CAMERAS
                }
            )
            socket.send(msgpack_numpy.packb(data))
            response = socket.recv(timeout=600)
            if isinstance(response, str):
                raise RuntimeError(response)
            chunk = np.asarray(msgpack_numpy.unpackb(response)["actions"])
            if chunk.shape != (30, 12) or not np.isfinite(chunk).all():
                raise ValueError("Invalid action chunk from server.")
            query += 1
        command = chunk[step % 15].copy()
        if command[11] < 0:
            command[7:10] = 0
        action = {
            name: command[start:end]
            for name, start, end in (
                ("action.end_effector_position", 0, 3),
                ("action.end_effector_rotation", 3, 6),
                ("action.gripper_close", 6, 7),
                ("action.base_motion", 7, 11),
                ("action.control_mode", 11, 12),
            )
        }
        obs, _, done, truncated, info = env.step(action)
        steps = step + 1
        success = success or bool(info.get("success", False))
        if success or done or truncated:
            break
    return {"seed": seed, "success": success, "steps": steps, "horizon": horizon, "queries": query}


def main():
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # noqa: F401
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=29635)
    parser.add_argument("--task", help="One of the frozen tasks; omit for all 50.")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    if args.task is not None and args.task not in protocol["tasks"]:
        raise ValueError("Task is outside the frozen 50-task protocol.")
    if not 1 <= args.trials <= 50:
        raise ValueError("Trials must be between 1 and 50.")
    tasks = [args.task] if args.task else protocol["tasks"]
    args.output.mkdir(parents=True, exist_ok=True)
    enable_writable_assets(args.output / "sim_assets")
    with connect(
        f"ws://127.0.0.1:{args.port}", compression=None, max_size=None, ping_interval=None
    ) as socket:
        metadata = msgpack_numpy.unpackb(socket.recv(timeout=600))
        if (metadata["horizon"], metadata["execute_steps"], metadata["denoise"], metadata["image_count"]) != (
            30,
            15,
            4,
            12,
        ):
            raise ValueError("Server inference protocol mismatch.")
        receipt = {
            "protocol": protocol,
            "server": metadata,
            "selected_tasks": tasks,
            "seeds": list(range(args.trials)),
        }
        receipt_path = args.output / "protocol.json"
        if receipt_path.exists() and json.loads(receipt_path.read_text()) != receipt:
            raise ValueError("Output directory belongs to a different evaluation identity.")
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        for task in tasks:
            horizon = int(round(int(get_task_horizon(task)) * protocol["horizon_scale"]))
            env = gym.make(
                f"robocasa/{task}",
                split="pretrain",
                enable_render=True,
                camera_widths=512,
                camera_heights=512,
            )
            try:
                for seed in range(args.trials):
                    path = args.output / task / f"{seed:03d}.json"
                    if path.exists():
                        continue
                    result = dict(task=task, **run_episode(env, socket, seed=seed, horizon=horizon))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    partial = path.with_suffix(".tmp")
                    partial.write_text(json.dumps(result, indent=2) + "\n")
                    partial.replace(path)
                    print(json.dumps(result), flush=True)
            finally:
                env.close()
        records = [
            json.loads(path.read_text()) for task in tasks for path in (args.output / task).glob("*.json")
        ]
        groups = json.loads(Path(__file__).with_name("task_groups.json").read_text())
        summary = {"completed": len(records), "successes": sum(r["success"] for r in records)}
        summary["success_rate"] = summary["successes"] / len(records)
        summary["groups"] = {
            name: {
                "completed": sum(r["task"] in task_names for r in records),
                "successes": sum(r["success"] for r in records if r["task"] in task_names),
            }
            for name, task_names in groups.items()
            if isinstance(task_names, list)
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
