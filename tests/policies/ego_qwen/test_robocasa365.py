"""RoboCasa365 controller, history and LR-clock regressions without loading Qwen."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.policies.ego_qwen.configuration_ego_qwen import robocasa365_config
from lerobot.policies.ego_qwen.robocasa365 import (
    CAMERAS,
    PACK_INDICES,
    RoboCasa365History,
    action_mask,
    native_actions,
    pack_actions,
    pack_state,
    state19_from_observation,
)


def _obs(step=0):
    obs = {f"video.{cam}": np.full((8, 8, 3), step, np.uint8) for cam in CAMERAS}
    obs.update(
        {
            "state.end_effector_position_relative": [1, 2, 3],
            "state.end_effector_rotation_relative": [0, 0, 0, 1],
            "state.base_position": [4, 5, 6],
            "state.base_rotation": [0, 0, 0, 1],
            "state.gripper_qpos": [0.025, -0.025],
            "annotation.human.task_description": "Open drawer",
        }
    )
    return obs


def test_recipe_modalities_and_clock():
    config = robocasa365_config(device="cpu")
    assert config.image_observation_delta_indices == [-6, -4, -2, 0]
    assert config.observation_delta_indices is None
    assert config.chunk_size == 30 and config.n_action_steps == 15
    assert config.dataset_fps == 20
    assert not config.use_goal_image_flow and not config.gradient_checkpointing
    assert config.state_dropout_prob == 0
    assert config.uniform_weight_decay and config.optimizer_weight_decay == 1e-8
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-5)
    scheduler = config.get_scheduler_preset().build(optimizer, 2_000_000)
    factor = scheduler.lr_lambdas[0]
    assert [factor(x) for x in (0, 1, 2, 3, 2000, 200000, 200001, 2000000)] == pytest.approx(
        [0, 0, 0.001, 0.001, 1, 0.1, 0.1, 0.1]
    )


def test_state_and_action_native_layout():
    raw = state19_from_observation(_obs())
    assert raw.shape == (19,)
    assert raw[9] == pytest.approx(0, abs=1e-7)
    packed = pack_state(raw)
    np.testing.assert_allclose(packed[:7], [1, 2, 3, 0, 0, 0, 0], atol=1e-7)
    np.testing.assert_array_equal(packed[46:52], [4, 5, 6, 0, 0, 0])
    action = np.zeros((2, 15), np.float32)
    action[:, 3:9] = [1, 0, 0, 0, 1, 0]
    action[:, :3] = [0.2, -0.3, 2]
    action[:, 9:] = [-1, 0.1, 0.2, 0.3, 0.4, -1]
    padded = pack_actions(action)
    assert np.flatnonzero(action_mask()).tolist() == list(PACK_INDICES)
    native = native_actions(padded)
    np.testing.assert_allclose(native[0], [0.2, -0.3, 1, 0, 0, 0, 1, 0.1, 0.2, 0.3, 0.4, -1])
    gated = native_actions(padded, base_mode_gate=True)
    np.testing.assert_array_equal(gated[:, 7:10], 0)
    np.testing.assert_array_equal(gated[:, 10:], native[:, 10:])
    assert np.isfinite(gated).all()
    with pytest.raises(ValueError, match="Degenerate"):
        pack_actions(np.zeros(15))


def test_history_pads_episode_start_and_advances_between_queries():
    history = RoboCasa365History()
    history.append(_obs(0))
    assert history.batch(_obs())[f"observation.images.{CAMERAS[0]}"].shape == (1, 4, 3, 8, 8)
    for step in range(1, 16):
        history.append(_obs(step))
    batch = history.batch(_obs(15))
    assert batch[f"observation.images.{CAMERAS[0]}"][0, :, 0, 0, 0].tolist() == [9, 11, 13, 15]
    assert batch["observation.state"].shape == (1, 19)
    history.reset()
    with pytest.raises(ValueError, match="Append"):
        history.batch(_obs())


def test_client_predict30_execute15_and_per_control_step_history(monkeypatch):
    directory = Path(__file__).resolve().parents[3] / "examples/egoqwen/robocasa365"
    monkeypatch.syspath_prepend(str(directory))
    spec = importlib.util.spec_from_file_location("rc365_evaluate", directory / "evaluate.py")
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    class Env:
        step_number = 0
        commands = []

        def reset(self, seed):
            return _obs(), {}

        def step(self, command):
            self.commands.append(command)
            self.step_number += 1
            return _obs(self.step_number), 0, False, False, {}

    class Socket:
        requests = []

        def send(self, data):
            self.requests.append(client.msgpack_numpy.unpackb(data))

        def recv(self, timeout):
            chunk = np.ones((30, 12), np.float32)
            chunk[:, 11] = -1
            return client.msgpack_numpy.packb({"actions": chunk})

    env, socket = Env(), Socket()
    result = client.run_episode(env, socket, seed=2, horizon=31)
    assert result["queries"] == 3 and result["steps"] == 31
    assert [r["_eval_noise_seed"] for r in socket.requests] == [200048, 200049, 200050]
    key = f"observation.images.{CAMERAS[0]}"
    assert socket.requests[0][key][:, 0, 0, 0].tolist() == [0, 0, 0, 0]
    assert socket.requests[1][key][:, 0, 0, 0].tolist() == [9, 11, 13, 15]
    assert socket.requests[2][key][:, 0, 0, 0].tolist() == [24, 26, 28, 30]
    assert all(np.array_equal(c["action.base_motion"][:3], np.zeros(3)) for c in env.commands)
    assert all(c["action.base_motion"][3] == 1 for c in env.commands)


def test_action_inverse_normalization_ignores_state_stats(monkeypatch):
    from types import SimpleNamespace

    from lerobot.policies.ego_qwen.modeling_ego_qwen import EgoQwenPolicy
    from lerobot.policies.ego_qwen.vendor.utils.pi_utils import normalize

    stats = normalize.NormStats(mean=np.zeros(52), std=np.ones(52), q01=np.zeros(52), q99=np.ones(52))
    monkeypatch.setattr(normalize, "load", lambda path: {"state": stats, "actions": stats})
    policy = EgoQwenPolicy.__new__(EgoQwenPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(norm_stats_path="fixture")
    policy._unnormalize = None
    output = policy._unnormalize_actions(np.zeros((1, 30, 52), np.float32))
    np.testing.assert_allclose(output, 0.5000005, atol=1e-7)
