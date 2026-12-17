"""CPU tests that need no model downloads."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from egocraft.data.embodiments import CANVAS_DIM, Embodiment
from egocraft.data.history import ObservationHistory
from egocraft.data.image import color_jitter, resize_with_pad, to_uint8_frames
from egocraft.data.normalize import QuantileNormalizer, quantile_stats
from egocraft.data.transforms import SampleTransform
from egocraft.model.action_head import LayerwiseFlowMatchingHead
from egocraft.model.config import EgoCraftConfig
from egocraft.serving import msgpack_numpy
from egocraft.training.config import load_config
from egocraft.training.optim import OptimConfig, lr_factor, param_groups

EMBODIMENT = Embodiment(("head", "left_wrist", "right_wrist"), num_arms=2, effector_dim=1, fps=30)


def _arm(xyz, rotvec, gripper):
    return [*xyz, *rotvec, gripper]


def test_embodiment_layout_and_relative_actions():
    assert EMBODIMENT.dim == 14 and sum(EMBODIMENT.action_mask) == 14
    assert EMBODIMENT.slots == [*range(7), *range(26, 33)]
    hand = Embodiment(("head",), num_arms=2, effector_dim=20)
    assert hand.slots == list(range(52))
    assert Embodiment.from_action_mask(("head",), EMBODIMENT.action_mask) == Embodiment(("head",), 2, 1)
    assert Embodiment.from_action_mask(("head",), Embodiment(("head",), 1, 1).action_mask).num_arms == 1

    state = np.array(_arm([0.1, 0.2, 0.3], [0, 0, 0.5], 0.2) + _arm([0.4, 0.5, 0.6], [0.3, 0, 0], 0.9), np.float32)
    packed = EMBODIMENT.pack_state(state)
    np.testing.assert_allclose(packed[EMBODIMENT.slots], state)
    assert not packed[7:26].any() and not packed[33:].any()

    targets = np.stack([state, state + np.float32(0.05)])
    actions = EMBODIMENT.pack_actions(targets, np.array([False, True]), state)
    # The current pose is a zero delta; effectors stay absolute.
    np.testing.assert_allclose(actions[0, [0, 1, 2, 3, 4, 5]], 0, atol=1e-6)
    assert actions[0, 6] == pytest.approx(0.2) and actions[0, 32] == pytest.approx(0.9)
    # Padded steps command no pose change but keep the effector.
    np.testing.assert_array_equal(actions[1, [*range(6), *range(26, 32)]], 0)
    assert actions[1, 6] == pytest.approx(0.25)

    unpadded = EMBODIMENT.pack_actions(targets, None, state)
    np.testing.assert_allclose(EMBODIMENT.to_native(unpadded, state), targets, atol=1e-5)


def test_observation_history_repeats_oldest():
    history = ObservationHistory((-6, -4, -2, 0), ("cam",))
    for value in range(3):
        history.append({"cam": np.full((2, 2, 3), value, np.uint8)})
    stacked = history.stacked()["cam"]
    assert [int(frame[0, 0, 0]) for frame in stacked] == [0, 0, 0, 2]


def test_normalizer_roundtrip(tmp_path):
    values = np.random.default_rng(0).normal(size=(1000, 4))
    normalizer = QuantileNormalizer({"x": quantile_stats(values)})
    normalizer.save(tmp_path)
    loaded = QuantileNormalizer.load(tmp_path)
    inside = np.clip(values[:10], *np.quantile(values, [0.01, 0.99], axis=0))
    np.testing.assert_allclose(loaded.unnormalize("x", loaded.normalize("x", inside)), inside, atol=1e-5)
    assert np.abs(loaded.normalize("x", values * 100)).max() <= 1.0


def test_images():
    frames = to_uint8_frames(torch.rand(4, 3, 30, 40))
    assert frames.shape == (4, 30, 40, 3) and frames.dtype == np.uint8
    resized = resize_with_pad(frames[0], 16, 16)
    assert resized.shape == (16, 16, 3)
    assert resized[0].sum() == 0  # padded rows
    jittered = color_jitter([frames[0], frames[1]], 0.2, random.Random(0))
    assert all(j.shape == f.shape for j, f in zip(jittered, frames[:2], strict=False))


def test_sample_transform_image_order():
    embodiment = EMBODIMENT
    config = EgoCraftConfig(
        cameras=embodiment.cameras,
        action_mask=embodiment.action_mask,
        observation_history_offsets=(-6, -4, -2, 0),
        image_resolution=(8, 8),
    )
    stats = {"q01": [-1.0] * CANVAS_DIM, "q99": [1.0] * CANVAS_DIM}
    transform = SampleTransform(
        config, embodiment, QuantileNormalizer({"state": stats, "actions": stats}), training=False
    )
    frames = {
        camera: np.stack([np.full((8, 8, 3), 10 * c + t, np.uint8) for t in range(4)])
        for c, camera in enumerate(embodiment.cameras)
    }
    sample = transform(frames, np.zeros(14, np.float32), " pick ", actions=np.zeros((30, 14), np.float32))
    order = [int(image[0, 0, 0]) for image in sample["images"]]
    # Camera-major history (oldest first), then the current frame of every camera.
    assert order == [0, 1, 2, 10, 11, 12, 20, 21, 22, 3, 13, 23]
    assert sample["prompt"] == "pick"
    assert sample["actions"].shape == (30, CANVAS_DIM)


def _tiny_head(goal_tokens=0):
    return LayerwiseFlowMatchingHead(
        vlm_hidden_dim=16,
        num_vlm_layers=4,
        hidden_dim=64,
        action_dim=CANVAS_DIM,
        state_dim=CANVAS_DIM,
        action_horizon=5,
        goal_token_dim=8 if goal_tokens else 0,
        num_goal_tokens=goal_tokens,
        attention_head_dim=16,
        self_attention_interval=2,
    )


@pytest.mark.parametrize("goal_tokens", [0, 4])
def test_action_head_shapes(goal_tokens):
    torch.manual_seed(0)
    head = _tiny_head(goal_tokens)
    batch, repeats = 2, 3
    vl = [proj(torch.randn(batch, 7, 16)) for proj in head.encoder_proj]
    mask = torch.tensor(EMBODIMENT.action_mask).expand(batch * repeats, -1)
    action_loss, goal_loss = head(
        vl,
        torch.randn(batch * repeats, 5, CANVAS_DIM),
        torch.randn(batch * repeats, 1, CANVAS_DIM),
        None,
        torch.ones(batch, 7, dtype=torch.bool),
        mask,
        torch.randn(batch * repeats, goal_tokens, 8) if goal_tokens else None,
    )
    assert action_loss.ndim == 0 and torch.isfinite(action_loss)
    assert (goal_loss is None) == (goal_tokens == 0)
    head.eval()
    actions = head.predict_action(
        vl, torch.randn(batch, 1, CANVAS_DIM), torch.ones(batch, 7, dtype=torch.bool), mask[:batch]
    )
    assert actions.shape == (batch, 5, CANVAS_DIM)
    assert torch.all(actions[:, :, ~mask[0]] == 0)


def test_shared_conditioning_matches_repeated():
    torch.manual_seed(0)
    head = _tiny_head().eval()
    batch, repeats = 2, 3
    vl = [torch.randn(batch, 7, 64) for _ in range(4)]
    key_mask = torch.ones(batch, 7, dtype=torch.bool)
    key_mask[0, :2] = False
    hidden = torch.randn(batch * repeats, 6, 64)
    temb = torch.randn(batch * repeats, 64)
    shared = head._run_blocks(hidden, vl, key_mask, temb)
    repeated = head._run_blocks(hidden, [v.repeat(repeats, 1, 1) for v in vl], key_mask.repeat(repeats, 1), temb)
    torch.testing.assert_close(shared, repeated, atol=1e-5, rtol=1e-5)


def test_param_groups_and_schedule():
    model = nn.Module()
    model.qwen_vl_interface = nn.Linear(4, 4)
    model.action_model = _tiny_head()
    config = OptimConfig(action_no_decay_split=True)
    groups = param_groups(model, config)
    assert [g["name"] for g in groups] == ["vlm", "action", "action_no_decay"]
    assert groups[0]["lr"] == pytest.approx(1e-5) and groups[1]["lr"] == pytest.approx(1e-4)
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(p.numel() for p in model.parameters())
    assert lr_factor(0, config) == 0 and lr_factor(500, config) == pytest.approx(0.5)
    assert lr_factor(1000, config) == pytest.approx(1.0)
    assert lr_factor(100_000, config) == pytest.approx(0.1) == lr_factor(500_000, config)


def test_load_config(tmp_path):
    overrides = [
        "optim.lr=1e-5",
        "max_steps=10",
        "data.roots=[a, b]",
        "model.observation_history_offsets=[-6, -4, -2, 0]",
    ]
    config = load_config("configs/lerobot.yaml", overrides)
    assert config.optim.lr == pytest.approx(1e-5) and config.max_steps == 10
    assert config.data.roots == ["a", "b"]
    assert config.model.observation_history_offsets == (-6, -4, -2, 0)
    assert config.model.num_images == 12
    assert sum(config.model.action_mask) == config.embodiment.dim == 14
    config.model.save(tmp_path)
    assert EgoCraftConfig.load(tmp_path) == config.model
    with pytest.raises(ValueError):
        load_config("configs/lerobot.yaml", ["optim.unknown=1"])


def test_msgpack_numpy():
    payload = {"actions": np.arange(6, dtype=np.float32).reshape(2, 3), "seed": np.int64(3), "prompt": "x"}
    decoded = msgpack_numpy.unpackb(msgpack_numpy.packb(payload))
    np.testing.assert_array_equal(decoded["actions"], payload["actions"])
    assert decoded["seed"] == 3 and decoded["prompt"] == "x"
