import dataclasses
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from lerobot.policies.ego_qwen.vendor.data.transform import pi_transforms
from lerobot.policies.ego_qwen.vendor.robot.G2.G2_description.kinematics import G2Kinematics

_URDF_PATH = (
    Path(__file__).parent.parent / "robot/G2/G2_description/urdf/G2_t2_crsB.urdf"
)


def _to_uint8_hwc(img: np.ndarray | torch.Tensor) -> np.ndarray:
    """Normalize a camera tensor to uint8 HWC or THWC.

    Accepts CHW / HWC (3-D) or TCHW / THWC (4-D).  Distinguishes a 3-frame
    video from a CHW image by rank: ``shape[0] == 3`` is only treated as
    channels when the array is 3-D.
    """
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
        raise ValueError(f"expected TCHW or THWC goal/history stack, got {img.shape}")
    raise ValueError(f"expected a 3-D or 4-D image, got {img.shape}")



@dataclasses.dataclass(frozen=True)
class G02Inputs(pi_transforms.DataTransformFn):
    drop_missing_cameras: bool = False
    head_frame_delta_eef: bool = False
    head_frame_effector_dim: int = 1

    def get_action_mask(
        self, action_dim: int, *, apply_action_mask: bool = True
    ) -> tuple[bool, ...]:
        """Return this policy's layout mask, padded to the model action width.

        The same mask can drive data transforms and model inference. Disabling
        masking preserves legacy all-coordinate supervision, including padding.
        """
        n = int(self.head_frame_effector_dim)
        if n == 20:
            layout = pi_transforms.make_bool_mask(26, 26)
        else:
            layout = pi_transforms.make_bool_mask(6 + n, -(20 - n), 6 + n, -(20 - n))
        if action_dim < len(layout):
            raise ValueError(
                f"G02 policy needs {len(layout)} action dims, got {action_dim}"
            )
        if not apply_action_mask:
            return (True,) * action_dim
        return tuple(layout) + (False,) * (action_dim - len(layout))

    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = (
        "top_head",
        "hand_left",
        "hand_right",
    )

    _STUB_SHAPE: ClassVar[tuple[int, int, int]] = (448, 448, 3)

    rename_map = {
        "top_head": "base_0_rgb",
        "hand_left": "left_wrist_0_rgb",
        "hand_right": "right_wrist_0_rgb",
    }

    _kinematics: ClassVar[G2Kinematics | None] = None

    @classmethod
    def _get_kinematics(cls) -> G2Kinematics:
        if cls._kinematics is None:
            cls._kinematics = G2Kinematics(_URDF_PATH.as_posix())
        return cls._kinematics

    @staticmethod
    def _pose(position, quaternion) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = R.from_quat(quaternion).as_matrix()
        pose[:3, 3] = position
        return pose

    def _get_head_frame_state_action(self, data: dict, state) -> dict:
        """Pack fixed-head-frame EEF deltas plus config-selected effectors."""
        state_np = (
            state.detach().cpu().numpy()
            if isinstance(state, torch.Tensor)
            else np.asarray(state)
        )
        effector_dim = int(self.head_frame_effector_dim)
        if not 1 <= effector_dim <= 20:
            raise ValueError(
                f"Invalid head_frame_effector_dim={self.head_frame_effector_dim}"
            )

        full_state_dim = 60 + 2 * effector_dim
        compact_state_dim = 48 + 2 * effector_dim
        if state_np.shape[0] not in (compact_state_dim, full_state_dim):
            raise ValueError(
                "head-frame EEF state has an unexpected size: expected "
                f"{compact_state_dim}D or {full_state_dim}D for "
                f"effector_dim={effector_dim}, got {state_np.shape[0]}D"
            )
        eef_pos, eef_quat = state_np[-14:-8], state_np[-8:]

        kin = self._get_kinematics()
        head_start = 14 + 2 * effector_dim
        waist_start = head_start + 3
        base_arm, base_head = kin.compute_base_frames(
            state_np[head_start:waist_start],
            state_np[waist_start : waist_start + 5],
        )
        head_base = np.linalg.inv(base_head)
        current = [
            head_base @ base_arm @ self._pose(eef_pos[:3], eef_quat[:4]),
            head_base @ base_arm @ self._pose(eef_pos[3:], eef_quat[4:]),
        ]
        effectors = (
            state_np[14 : 14 + effector_dim],
            state_np[14 + effector_dim : 14 + 2 * effector_dim],
        )

        canonical_state = np.zeros(52, dtype=np.float32)
        for side, pose, effector in zip((0, 26), current, effectors, strict=True):
            canonical_state[side : side + 3] = pose[:3, 3]
            canonical_state[side + 3 : side + 6] = R.from_matrix(
                pose[:3, :3]
            ).as_rotvec()
            canonical_state[side + 6 : side + 6 + effector_dim] = effector

        ret = {
            "state": torch.as_tensor(canonical_state, dtype=state.dtype)
            if isinstance(state, torch.Tensor)
            else canonical_state
        }
        if "actions" in data:
            actions = data["actions"]
            actions_np = (
                actions.detach().cpu().numpy()
                if isinstance(actions, torch.Tensor)
                else np.asarray(actions)
            )
            expected_action_dim = 42 + 2 * effector_dim
            if actions_np.shape[1] != expected_action_dim:
                raise ValueError(
                    "head-frame EEF actions have an unexpected size: expected "
                    f"{expected_action_dim}D for effector_dim={effector_dim}, "
                    f"got {actions_np.shape[1]}D"
                )

            canonical_actions = np.zeros((len(actions_np), 52), dtype=np.float32)
            for t, row in enumerate(actions_np):
                base_arm_t, _ = kin.compute_base_frames(
                    row[head_start:waist_start],
                    row[waist_start : waist_start + 5],
                )
                future = [
                    head_base @ base_arm_t @ self._pose(row[-14:-11], row[-8:-4]),
                    head_base @ base_arm_t @ self._pose(row[-11:-8], row[-4:]),
                ]
                action_effectors = (
                    row[14 : 14 + effector_dim],
                    row[14 + effector_dim : 14 + 2 * effector_dim],
                )
                for side, now, target, effector in zip(
                    (0, 26), current, future, action_effectors, strict=True
                ):
                    canonical_actions[t, side : side + 3] = target[:3, 3] - now[:3, 3]
                    delta_rotation = target[:3, :3] @ now[:3, :3].T
                    canonical_actions[t, side + 3 : side + 6] = R.from_matrix(
                        delta_rotation
                    ).as_rotvec()
                    canonical_actions[t, side + 6 : side + 6 + effector_dim] = effector
            pad = pi_transforms.action_horizon_pad_mask(data, len(actions_np))
            if pad is not None:
                # Relative EEF xyz/rotvec → 0 on OOB (LDA). Absolute grippers stay.
                pi_transforms.zero_relative_action_on_pad(
                    canonical_actions,
                    pad,
                    (slice(0, 6), slice(26, 32)),
                )
            ret["actions"] = (
                torch.as_tensor(canonical_actions, dtype=actions.dtype)
                if isinstance(actions, torch.Tensor)
                else canonical_actions
            )

        ret["action_mask"] = np.asarray(
            pi_transforms.make_bool_mask(
                6 + effector_dim,
                -(20 - effector_dim),
                6 + effector_dim,
                -(20 - effector_dim),
            ),
            dtype=np.bool_,
        )
        return ret

    def get_images_mask(
        self,
        data: dict,
        images_key: str = "images",
        output_key: str = "image",
    ) -> dict:
        images: dict[str, np.ndarray] = {}
        image_mask: dict[str, np.bool_] = {}

        for camera in self.EXPECTED_CAMERAS:
            renamed = self.rename_map[camera]
            if camera in data.get(images_key, {}):
                img = _to_uint8_hwc(data[images_key][camera])
                images[renamed] = img
                image_mask[renamed] = np.asarray(True, dtype=np.bool_)
            elif self.drop_missing_cameras:
                continue
            else:
                images[renamed] = np.zeros(self._STUB_SHAPE, dtype=np.uint8)
                image_mask[renamed] = np.asarray(False, dtype=np.bool_)

        mask_key = f"{output_key}_mask" if output_key != "image" else "image_mask"
        return {output_key: images, mask_key: image_mask}

    @staticmethod
    def _pad_g2a_sim_actions_to_44(data: dict) -> dict:
        """Insert 4 zero velocity dims so g2a_sim 40D matches the G2 44D slices."""
        if data.get("robot_type") != "g2a_sim" or "actions" not in data:
            return data
        actions = data["actions"]
        width = int(actions.shape[-1])
        if width == 44:
            return data
        if width != 40:
            raise ValueError(
                f"g2a_sim head-frame actions must be 40D or 44D, got {width}"
            )
        pad = np.zeros((*actions.shape[:-1], 4), dtype=np.float32)
        if isinstance(actions, torch.Tensor):
            pad = torch.zeros(
                (*actions.shape[:-1], 4), dtype=actions.dtype, device=actions.device
            )
            padded = torch.cat((actions[..., :26], pad, actions[..., 26:40]), dim=-1)
        else:
            padded = np.concatenate(
                (np.asarray(actions)[..., :26], pad, np.asarray(actions)[..., 26:40]),
                axis=-1,
            )
        return {**data, "actions": padded}

    def get_state_action(self, data: dict) -> dict:
        if not self.head_frame_delta_eef:
            raise ValueError("This adapter only packs head-frame end-effector actions.")
        return self._get_head_frame_state_action(
            self._pad_g2a_sim_actions_to_44(data), data["state"]
        )

    def __call__(self, data: dict) -> dict:
        inputs = {"robot_type": data["robot_type"]}
        inputs.update(self.get_images_mask(data))
        inputs.update(self.get_state_action(data))
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        if "goal_image" in data:
            goal_result = self.get_images_mask(
                data, images_key="goal_image", output_key="goal_image"
            )
            inputs["goal_image"] = goal_result["goal_image"]
            inputs["goal_image_mask"] = goal_result["goal_image_mask"]
        return inputs

