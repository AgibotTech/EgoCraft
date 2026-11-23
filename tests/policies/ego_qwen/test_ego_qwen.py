"""Registration, processor, and FSDP surface for EgoQwen. Does not load Qwen weights."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from torch import nn

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.distributed.factory import set_fsdp_wrap_modules
from lerobot.policies.ego_qwen.configuration_ego_qwen import EgoQwenConfig
from lerobot.policies.ego_qwen.modeling_ego_qwen import EgoQwenPolicy
from lerobot.policies.ego_qwen.processor_ego_qwen import make_egoqwen_pre_post_processors
from lerobot.policies.factory import get_policy_class


def _config() -> EgoQwenConfig:
    return EgoQwenConfig(push_to_hub=False)


def test_policy_package_does_not_import_forge():
    root = Path(__file__).resolve().parents[3] / "src/lerobot/policies/ego_qwen"
    offenders = []
    for path in root.rglob("*.py"):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("from forge_universal") or stripped.startswith("import forge_universal"):
                offenders.append(f"{path.name}:{number}")
    assert offenders == []


def test_egoqwen_is_registered_and_discovered():
    assert "egoqwen" in PreTrainedConfig.get_known_choices()
    assert get_policy_class("egoqwen") is EgoQwenPolicy
    assert EgoQwenPolicy.name == "egoqwen"
    assert EgoQwenPolicy.config_class is EgoQwenConfig


def test_embodiment_selects_one_hand():
    gripper = _config()
    wuji = EgoQwenConfig(push_to_hub=False, embodiment="wuji")
    assert gripper.embodiment == "gripper"
    assert gripper.robot_type == "g2a"
    assert gripper.pack_kind == "90d"
    assert wuji.robot_type == "g2a_wuji"
    assert wuji.pack_kind == "wuji"
    assert gripper.chunk_size == 30
    assert gripper.action_delta_indices == list(range(30))
    assert gripper.image_observation_delta_indices == [0, 30]
    assert set(gripper.normalization_mapping.values()) == {NormalizationMode.IDENTITY}
    with pytest.raises(ValueError, match="embodiment"):
        EgoQwenConfig(push_to_hub=False, embodiment="90d")


def test_processors_stay_identity():
    preprocessor, postprocessor = make_egoqwen_pre_post_processors(_config())
    assert preprocessor.name == "policy_preprocessor"
    assert postprocessor.name == "policy_postprocessor"


def test_fsdp_declaration_is_applied_to_the_plugin():
    assert EgoQwenPolicy._fsdp_wrap_modules == [
        "Qwen3_5DecoderLayer",
        "Qwen3_5VisionBlock",
        "BasicTransformerBlock",
    ]
    plugin = SimpleNamespace(min_num_params=None, transformer_cls_names_to_wrap=None)
    policy = EgoQwenPolicy.__new__(EgoQwenPolicy)
    nn.Module.__init__(policy)
    set_fsdp_wrap_modules(SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin)), policy)
    assert plugin.transformer_cls_names_to_wrap == list(EgoQwenPolicy._fsdp_wrap_modules)


def test_wrap_units_name_real_classes():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    assert transformers is not None
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5VisionBlock

    from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.flow_matching_head.cross_attention_dit import (
        BasicTransformerBlock,
    )

    assert Qwen3_5DecoderLayer.__name__ in EgoQwenPolicy._fsdp_wrap_modules
    assert Qwen3_5VisionBlock.__name__ in EgoQwenPolicy._fsdp_wrap_modules
    assert BasicTransformerBlock.__name__ in EgoQwenPolicy._fsdp_wrap_modules


def test_constructor_asks_for_the_extra(monkeypatch):
    import lerobot.policies.ego_qwen.modeling_ego_qwen as modeling

    def missing(pkg_name, extra, import_name=None):
        raise ImportError(f"'{pkg_name}' is required. Install it with: pip install 'lerobot[{extra}]'")

    monkeypatch.setattr(modeling, "require_package", missing)
    with pytest.raises(ImportError, match=r"lerobot\[egoqwen\]"):
        EgoQwenPolicy(_config())
