from __future__ import annotations

import dataclasses
import logging
import re
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Protocol, TypeVar, runtime_checkable

import numpy as np
import torch
from PIL import Image

from lerobot.policies.ego_qwen.vendor.utils import image_utils
from lerobot.policies.ego_qwen.vendor.utils.common_utils import normalize_robot_type
from lerobot.policies.ego_qwen.vendor.utils.pi_utils import array_typing as at
from lerobot.policies.ego_qwen.vendor.utils.pi_utils import normalize as _normalize

type DataDict = at.PyTree
type NormStats = _normalize.NormStats

T = TypeVar("T")
S = TypeVar("S")

logger = logging.getLogger(__name__)


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


def _build_reindex_indices(features: dict) -> tuple[list[int], list[int]]:
    """Build state and action reindex indices from features dict."""
    state_desc = features["observation.state"]["field_descriptions"]
    action_desc = features["action"]["field_descriptions"]
    # A2D joint dim：14; left_effector dim: 1; right_effector dim: 1; head dim: 2; waist dim: 2; end/wrench dim: 12
    # G02 joint dim：14; left_effector dim: 1; right_effector dim: 1; head dim: 3; waist dim: 5; velocity dim: 2
    state_idxs = (
        state_desc.get("state/joint/position", {}).get("indices", [])
        + state_desc.get("state/left_effector/position", {}).get("indices", [])
        + state_desc.get("state/right_effector/position", {}).get("indices", [])
        + state_desc.get("state/head/position", {}).get("indices", [])
        + state_desc.get("state/waist/position", {}).get("indices", [])
        + state_desc.get("state/end/wrench", {}).get("indices", [])
        + state_desc.get("state/end/arm_position", {}).get("indices", [])
        + state_desc.get("state/end/arm_orientation", {}).get("indices", [])
    )
    action_idxs = (
        action_desc.get("action/joint/position", {}).get("indices", [])
        + action_desc.get("action/left_effector/position", {}).get("indices", [])
        + action_desc.get("action/right_effector/position", {}).get("indices", [])
        + action_desc.get("action/head/position", {}).get("indices", [])
        + action_desc.get("action/waist/position", {}).get("indices", [])
        + action_desc.get("action/robot/velocity", {}).get("indices", [])
        + action_desc.get("action/end/position", {}).get("indices", [])
        + action_desc.get("action/end/orientation", {}).get("indices", [])
    )
    return state_idxs, action_idxs


@dataclasses.dataclass(frozen=False)
class ReindexStatesAndActions(DataTransformFn):
    """Reorganize to align with old dataset order according to field_descriptions.
    Only partial data will be use because of masks in LerobotGo1DataConfig and G01Inputs.

    Supports both single features dict and multiple features list (for MultiLeRobotDataset).
    When using multiple features, the transform will use `dataset_index` field in data
    to select the correct indices.

    Args:
        features: Either a single features dict, or a list of features dicts
                  (one per dataset in MultiLeRobotDataset).
    """

    features: dict | list[dict]

    def __post_init__(self):
        if isinstance(self.features, list):
            # Multiple datasets: build indices for each
            self._multi_mode = True
            self._indices_list = []
            for feat in self.features:
                if (
                    feat.get("observation.state", {}).get("field_descriptions")
                    is not None
                ):
                    state_idxs, action_idxs = _build_reindex_indices(feat)
                    self._indices_list.append((state_idxs, action_idxs))
                else:
                    # No field_descriptions, use None to skip reindexing
                    self._indices_list.append(None)
        else:
            # Single dataset mode
            self._multi_mode = False
            self.state_idxs, self.action_idxs = _build_reindex_indices(self.features)

    def __call__(self, data: DataDict) -> DataDict:
        if self._multi_mode:
            # Get dataset index from data
            dataset_idx = int(data.get("dataset_index", 0))
            indices = self._indices_list[dataset_idx]
            if indices is None:
                # No reindexing needed for this dataset
                return data
            state_idxs, action_idxs = indices
        else:
            state_idxs, action_idxs = self.state_idxs, self.action_idxs

        data["observation.state"] = data["observation.state"][state_idxs]
        if "action" in data:
            data["action"] = data["action"][:, action_idxs]
        return data


@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }

    When ``actions`` is remapped from LeRobot ``action``, ``action_is_pad`` is
    forwarded automatically so relative-action adapters can LDA-zero OOB steps.
    """

    structure: at.PyTree[str]

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = flatten_dict(data)

        def _repack(node: at.PyTree[str]) -> DataDict | None:
            if isinstance(node, str):
                if node not in flat_item:
                    return None
                return flat_item[node]
            if isinstance(node, dict):
                result = {}
                for k, v in node.items():
                    repacked = _repack(v)
                    if repacked is not None:
                        result[k] = repacked
                return result if result else None
            return node

        out = _repack(self.structure)
        if out is None:
            return {}
        _forward_action_is_pad(out, flat_item)
        return out


def action_horizon_pad_mask(data: DataDict, horizon: int) -> np.ndarray | None:
    """LeRobot ``action_is_pad`` as a ``(T,)`` bool mask, or ``None`` if absent."""
    raw = data.get("action_is_pad")
    if raw is None:
        raw = data.get("actions_is_pad")
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().numpy()
    mask = np.asarray(raw, dtype=np.bool_).reshape(-1)
    if mask.shape[0] != horizon:
        raise ValueError(
            f"action_is_pad length {mask.shape[0]} != action horizon {horizon}"
        )
    return mask


def zero_relative_action_on_pad(
    actions: np.ndarray,
    pad: np.ndarray,
    relative_slices: tuple[slice, ...],
) -> None:
    """LDA-style relative pad: out-of-episode steps are 0 (stay), not last-pose hold."""
    if not pad.any():
        return
    for sl in relative_slices:
        actions[pad, sl] = 0


def _forward_action_is_pad(out: DataDict, flat_item: dict[str, Any]) -> None:
    """Keep LeRobot ``action_is_pad`` after remapping ``action`` → ``actions``."""
    if "actions" not in out or "action_is_pad" in out:
        return
    for src in ("action_is_pad", "actions_is_pad"):
        if src in flat_item:
            out["action_is_pad"] = flat_item[src]
            return


@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will use min/max normalization (starVLA parity). Mutually exclusive with use_quantiles.
    use_min_max: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    def __post_init__(self):
        if self.use_quantiles and self.use_min_max:
            raise ValueError(
                "Normalize: use_quantiles and use_min_max are mutually exclusive."
            )
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)
        if self.norm_stats is not None and self.use_min_max:
            _assert_min_max_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        if self.use_min_max:
            fn = self._normalize_min_max
        elif self.use_quantiles:
            fn = self._normalize_quantile
        else:
            fn = self._normalize
        return apply_tree(data, self.norm_stats, fn, strict=self.strict)

    def _normalize(self, x, stats: NormStats):
        mean, std = stats.mean, stats.std
        return (x - mean) / (std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        q01, q99 = stats.q01, stats.q99
        normalized = (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        res = np.clip(normalized, -1.0, 1.0)
        return res

    def _normalize_min_max(self, x, stats: NormStats):
        # starVLA parity: starVLA/dataloader/gr00t_lerobot/transform/state_action.py
        # lines 154-174 implement `2 * (x - min) / (max - min) - 1` WITHOUT clip.
        # We match that behavior exactly.
        lo, hi = stats.min, stats.max
        normalized = (x - lo) / (hi - lo + 1e-6) * 2.0 - 1.0
        return normalized


@dataclasses.dataclass(frozen=True)
class NormalizeByRobotType(Normalize):
    """Normalize using per-robot-type norm stats.

    Inherits normalization logic from :class:`Normalize` and selects the
    appropriate norm stats at runtime based on the sample's ``robot_type``.

    Args:
        norm_stats_paths: Mapping from robot_type to the directory containing norm_stats.json.
        use_quantiles: If true, use quantile normalization; otherwise z-score.
        strict: If true, raise an error if norm stat keys are missing from data.
        fallback_robot_type: Optional default robot type when data has no robot_type field.
    """

    norm_stats: at.PyTree[NormStats] | None = (
        None  # Not used; stats loaded per robot_type.
    )
    norm_stats_paths: dict[str, str] = dataclasses.field(default_factory=dict)
    fallback_robot_type: str | None = None

    def __post_init__(self):
        norm_stats_map: dict[str, at.PyTree[NormStats] | None] = {}
        for robot_type, path in self.norm_stats_paths.items():
            if path is None:  # 路径传入None代表不参与norm
                norm_stats_map[robot_type] = None
                continue

            stats = _normalize.load(path)
            if stats is not None and self.use_quantiles:
                _assert_quantile_stats(stats)
            if stats is not None and self.use_min_max:
                _assert_min_max_stats(stats)
            norm_stats_map[robot_type] = stats
        object.__setattr__(self, "_norm_stats_map", norm_stats_map)

    def __call__(self, data: DataDict) -> DataDict:
        robot_type = data.get("robot_type", self.fallback_robot_type)
        if robot_type is None:
            raise ValueError("robot_type should not be None")

        norm_stats = self._norm_stats_map.get(normalize_robot_type(robot_type))
        if norm_stats is None:
            logger.warning(
                f"Unknown robot type {normalize_robot_type(robot_type)} in {self._norm_stats_map.keys()} for normalization"
            )
            return data

        if self.use_min_max:
            fn = self._normalize_min_max
        elif self.use_quantiles:
            fn = self._normalize_quantile
        else:
            fn = self._normalize
        return apply_tree(data, norm_stats, fn, strict=self.strict)


@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: at.PyTree[NormStats] | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will use min/max normalization (starVLA parity). Mutually exclusive with use_quantiles.
    use_min_max: bool = False

    def __post_init__(self):
        if self.use_quantiles and self.use_min_max:
            raise ValueError(
                "Unnormalize: use_quantiles and use_min_max are mutually exclusive."
            )
        if self.norm_stats is not None and self.use_quantiles:
            _assert_quantile_stats(self.norm_stats)
        if self.norm_stats is not None and self.use_min_max:
            _assert_min_max_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        if self.use_min_max:
            fn = self._unnormalize_min_max
        elif self.use_quantiles:
            fn = self._unnormalize_quantile
        else:
            fn = self._unnormalize
        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(data, self.norm_stats, fn, strict=True)

    def _unnormalize(self, x, stats: NormStats):
        mean, std = stats.mean, stats.std
        return x * (std + 1e-6) + mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        q01, q99 = stats.q01, stats.q99
        res = (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        return res

    def _unnormalize_min_max(self, x, stats: NormStats):
        lo, hi = stats.min, stats.max
        res = (x + 1.0) / 2.0 * (hi - lo + 1e-6) + lo
        return res

def _to_uint8_hwc(img: np.ndarray | torch.Tensor) -> np.ndarray:
    """Normalize a camera tensor to uint8 HWC or THWC."""
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    if np.issubdtype(img.dtype, np.floating):
        img = (255 * img).astype(np.uint8)
    if img.ndim == 3:
        if img.shape[0] == 3 and img.shape[-1] != 3:
            img = np.transpose(img, (1, 2, 0))
        return img
    if img.ndim == 4:
        if img.shape[-1] == 3:
            return img
        if img.shape[1] == 3:
            return np.transpose(img, (0, 2, 3, 1))
        raise ValueError(f"expected TCHW or THWC, got {img.shape}")
    raise ValueError(f"expected a 3-D or 4-D image, got {img.shape}")


@dataclasses.dataclass(frozen=True)
class VideoGenPlaceholders(DataTransformFn):
    """No-action video sample: dummy actions/state, G02 image keys.

    Used for observation-only rows in a mixed action batch (MaxInsights
    coarse, or delivery G2A treated as video).  Does **not** run
    MaxInsightsInputs / 717→14 / G02 FK.

    After this transform the sample collates with a G02 action row:
      * ``image`` / ``goal_image``: present cameras kept real; missing
        cameras (typically MI wrists, or goal wrists) are stub + mask False
      * ``actions`` / ``state``: zeros of model dim
      * ``action_mask``: all False so diffusion action loss is 0

    ``force_robot_type`` overrides the dataset meta type so a later
    ``AddActionMaskByRobotType`` cannot revive a real-robot action mask
    (delivery parquet is ``g2a``).
    """

    action_horizon: int = 30
    action_dim: int = 32
    state_dim: int = 32
    stub_shape: tuple[int, int, int] = (448, 448, 3)
    force_robot_type: str | None = None

    _EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "top_head",
        "hand_left",
        "hand_right",
    )
    _RENAME_MAP: ClassVar[dict[str, str]] = {
        "top_head": "base_0_rgb",
        "hand_left": "left_wrist_0_rgb",
        "hand_right": "right_wrist_0_rgb",
    }

    def _pack_images(
        self, data: DataDict, images_key: str, output_key: str
    ) -> dict[str, Any]:
        images: dict[str, np.ndarray] = {}
        image_mask: dict[str, np.bool_] = {}
        src = data.get(images_key, {})
        for camera in self._EXPECTED_CAMERAS:
            renamed = self._RENAME_MAP[camera]
            if camera in src:
                images[renamed] = _to_uint8_hwc(src[camera])
                image_mask[renamed] = np.asarray(True, dtype=np.bool_)
            else:
                images[renamed] = np.zeros(self.stub_shape, dtype=np.uint8)
                image_mask[renamed] = np.asarray(False, dtype=np.bool_)
        mask_key = f"{output_key}_mask" if output_key != "image" else "image_mask"
        return {output_key: images, mask_key: image_mask}

    def __call__(self, data: DataDict) -> DataDict:
        out: DataDict = {
            "robot_type": self.force_robot_type
            or data.get("robot_type", "maxinsights_human"),
            "state": np.zeros(self.state_dim, dtype=np.float32),
            "actions": np.zeros(
                (self.action_horizon, self.action_dim), dtype=np.float32
            ),
            "action_mask": np.zeros(self.action_dim, dtype=np.bool_),
        }
        out.update(self._pack_images(data, "images", "image"))
        if "goal_image" in data:
            out.update(self._pack_images(data, "goal_image", "goal_image"))
        if "prompt" in data:
            out["prompt"] = data["prompt"]
        return out


@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int
    use_top_fisheye: bool = False
    crop_box: tuple[int, int, int, int] | None = None

    def _resize_image_dict(self, image_dict: dict) -> dict:
        result = {}
        for k, v in image_dict.items():
            if self.use_top_fisheye and "base_0_rgb" in k:
                img = Image.fromarray(v)
                img = img.resize((960, 768))
                x, y, w, h = self.crop_box
                img = img.crop((x, y, x + w, y + h))
                img = image_utils._resize_with_pad_pil(
                    img, self.height, self.width, Image.BILINEAR
                )
                result[k] = np.array(img)
            else:
                result[k] = image_utils.resize_with_pad(v, self.height, self.width)
        return result

    def __call__(self, data: DataDict) -> DataDict:
        data["image"] = self._resize_image_dict(data["image"])
        if "goal_image" in data:
            data["goal_image"] = self._resize_image_dict(data["goal_image"])
        if "history_image" in data:
            data["history_image"] = self._resize_image_dict(data["history_image"])
        return data
def make_bool_mask(*dims: int) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)


@dataclasses.dataclass(frozen=True)
class AddActionMaskByRobotType(DataTransformFn):
    """Attach a per-dim action_mask based on ``data["robot_type"]``.

    Each robot type's action layout (after G01Inputs / similar layout
    adapters) has a known set of valid (supervised) dims and pad dims.
    This transform looks up the layout-mask for the row's robot_type
    and pads it (with False) to match the current ``actions`` length so
    downstream loss can apply it directly.

    Must run **after** the layout adapter (e.g. G01Inputs) and **before**
    PadStatesAndActions. Adding mask here keeps layout knowledge in one
    place (this table) instead of spread across each *Inputs class.

    Mask convention: ``True`` = real / supervised dim, ``False`` = layout
    pad (intermediate or trailing) dim.
    """

    # 16-dim joint layout (post-G01Inputs):
    #   [joint_L×7, joint_R×7, gripper_L, gripper_R]
    # For each robot_type we declare which of those 16 are real via
    # ``make_bool_mask`` (positive count = real dims, negative = pad dims).
    # The trailing dims (16 → model_action_dim) are filled with False at
    # call time using the actions tensor's own length as the target.
    robot_type_to_layout_mask: dict[str, tuple[bool, ...]] = dataclasses.field(
        default_factory=lambda: {
            # a2d / g2a / g2a_*: 14 joint + 2 eef = 16 all-valid
            "a2d": make_bool_mask(16),
            "a2d_sim": make_bool_mask(16),
            "g2a": make_bool_mask(16),
            "g2a_sim": make_bool_mask(16),
            "g2a_real": make_bool_mask(16),
            # arx / agilex (14 → 16):
            #   [pad, L6, pad, R6, gripper_L, gripper_R]
            "arx_acone": make_bool_mask(-1, 6, -1, 6, 2),
            "arx_vr": make_bool_mask(-1, 6, -1, 6, 2),
            "agilex": make_bool_mask(-1, 6, -1, 6, 2),
            # franka_libero (7 → 16):
            #   [pad, EEF6, R_arm_pad×7, gripper_L, gripper_R_pad]
            "franka_libero": make_bool_mask(-1, 6, -7, 1, -1),
        }
    )

    oracle_action_mask: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data:
            return data
        actions = np.asarray(data["actions"])
        target_dim = int(actions.shape[-1])

        if self.oracle_action_mask:
            data["action_mask"] = np.ones(target_dim, dtype=bool)
            return data

        if "robot_type" not in data:
            raise KeyError(
                "AddActionMaskByRobotType: data is missing 'robot_type'; "
                "ensure the dataset / layout stage propagates it."
            )
        key = str(data["robot_type"])
        if key not in self.robot_type_to_layout_mask:
            raise ValueError(
                f"robot_type_to_layout_mask: unknown robot_type={key!r}. "
                f"Known: {sorted(self.robot_type_to_layout_mask)}"
            )

        layout_mask = np.asarray(self.robot_type_to_layout_mask[key], dtype=bool)
        if target_dim < layout_mask.shape[0]:
            raise ValueError(
                f"robot_type_to_layout_mask: actions last-dim {target_dim} is "
                f"shorter than layout mask length {layout_mask.shape[0]}; the "
                "layout adapter must run before this transform."
            )

        data["action_mask"] = pad_to_dim(
            layout_mask, target_dim, axis=-1, value=0
        ).astype(bool)
        return data


@dataclasses.dataclass(frozen=True)
class PadStatesAndActions(DataTransformFn):
    """Zero-pads states and actions to their respective model dimensions."""

    model_state_dim: int
    model_action_dim: int

    def __call__(self, data: DataDict) -> DataDict:
        data["state"] = pad_to_dim(data["state"], self.model_state_dim, axis=-1)
        if "actions" in data:
            data["actions"] = pad_to_dim(
                data["actions"], self.model_action_dim, axis=-1
            )
        if "raw_action_gts" in data:
            data["raw_action_gts"] = pad_to_dim(
                data["raw_action_gts"], self.model_action_dim, axis=-1
            )
        if "action_mask" in data:
            # Idempotent: already-correct length is a no-op. Pads with 0
            # (→ False after astype) so any tail-pad dims are masked out.
            data["action_mask"] = pad_to_dim(
                data["action_mask"], self.model_action_dim, axis=-1, value=0
            ).astype(bool)
        return data


def flatten_dict(tree: at.PyTree, sep: str = "/") -> dict[str, Any]:
    """将嵌套字典扁平化。使用指定的 sep（默认为 '/'）连接键名。
    兼容 flax.traverse_util.flatten_dict(tree, sep="/") 的行为。
    """
    items = {}

    def _recurse(current_dict: dict[str, Any], parent_key: str = ""):
        for k, v in current_dict.items():
            # 拼接键名
            new_key = f"{parent_key}{sep}{k}" if parent_key else k

            if isinstance(v, dict) and v:
                # 如果值是字典且不为空，继续递归
                _recurse(v, new_key)
            else:
                # 叶子节点
                items[new_key] = v

    if isinstance(tree, dict):
        _recurse(tree)
    return items


def unflatten_dict(flat_tree: dict[str, Any], sep: str = "/") -> at.PyTree:
    """将扁平化的字典还原为嵌套结构。假设使用了指定的 sep 分隔。
    兼容 flax.traverse_util.unflatten_dict(flat_tree, sep="/") 的行为。
    """
    result = {}
    for k, v in flat_tree.items():
        parts = k.split(sep)
        current = result
        # 逐级创建字典
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        # 设置最后一个键的值
        current[parts[-1]] = v
    return result


def transform_dict(patterns: Mapping[str, str | None], tree: at.PyTree) -> at.PyTree:
    """Transform the structure of a nested dictionary using a set of patterns.

    The transformation is defined using the `patterns` dictionary. The keys are the
    input keys that should be matched and the values are the new names inside the output
    dictionary. If the value is None, the input key is removed.

    Both keys and values should represent flattened paths using '/' as the separator.
    Keys can be regular expressions and values can include backreferences to the
    matched groups (see `re.sub` for more details). Note that the regular expression
    must match the entire key.

    The order inside the `patterns` dictionary is important. Only the first pattern that
    matches the input key will be used.

    See unit tests for more examples.

    Args:
        patterns: A mapping from old keys to new keys.
        tree: The nested dictionary to transform.

    Returns:
        The transformed nested dictionary.
    """
    data = flatten_dict(tree)

    # Compile the patterns.
    compiled = {re.compile(k): v for k, v in patterns.items()}

    output = {}
    for k in data:
        for pattern, repl in compiled.items():
            if pattern.fullmatch(k):
                new_k = pattern.sub(repl, k, count=1) if repl is not None else None
                break
        else:
            # Use the original key if no match is found.
            new_k = k

        if new_k is not None:
            if new_k in output:
                raise ValueError(f"Key '{new_k}' already exists in output")
            output[new_k] = data[k]

    # Validate the output structure to make sure that it can be unflattened.
    names = sorted(output)
    for i in range(len(names) - 1):
        name, next_name = names[i : i + 2]
        if next_name.startswith(name + "/"):
            raise ValueError(f"Leaf '{name}' aliases a node of '{next_name}'")

    return unflatten_dict(output)


def apply_tree(
    tree: at.PyTree[T],
    selector: at.PyTree[S],
    fn: Callable[[T, S], T],
    *,
    strict: bool = False,
) -> at.PyTree[T]:
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v: T) -> T:
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})


def pad_to_dim(
    x: np.ndarray, target_dim: int, axis: int = -1, value: float = 0.0
) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width, constant_values=value)
    return x


def _assert_quantile_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )


def _assert_min_max_stats(norm_stats: at.PyTree[NormStats]) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.min is None or v.max is None:
            raise ValueError(
                f"min/max stats must be provided if use_min_max is True. Key {k} is missing min or max."
            )

