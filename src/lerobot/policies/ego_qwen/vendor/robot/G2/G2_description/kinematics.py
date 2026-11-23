"""Pinocchio forward kinematics for the G2 head-frame adapter."""

from pathlib import Path

import numpy as np
import pinocchio as pin

DEFAULT_ROBOT_NAME = "G2_t2_crsB"
DEMO_ROOT = Path(__file__).resolve().parent
DEFAULT_URDF_FILE = DEMO_ROOT / "urdf" / f"{DEFAULT_ROBOT_NAME}.urdf"


class G2Kinematics:
    """Base-frame poses of the arm base and the head camera link."""

    def __init__(self, urdf_file: str | None = None, robot_name: str = DEFAULT_ROBOT_NAME):
        if urdf_file is None:
            urdf_file = str(DEFAULT_URDF_FILE)
        self._urdf_file = Path(urdf_file)
        self._robot_name = robot_name
        self._pin_model = None
        self._pin_data = None

    def compute_base_frames(
        self, head_joints: np.ndarray, waist_joints: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``T_base_armbase`` and ``T_base_head``."""
        if self._pin_model is None:
            self._pin_model = pin.buildModelFromUrdf(str(self._urdf_file))
            self._pin_data = self._pin_model.createData()
        q = pin.neutral(self._pin_model)
        q[:5] = waist_joints
        q[5:8] = head_joints
        pin.forwardKinematics(self._pin_model, self._pin_data, q)
        pin.updateFramePlacements(self._pin_model, self._pin_data)

        def frame(name: str) -> np.ndarray:
            pose = self._pin_data.oMf[self._pin_model.getFrameId(name)]
            out = np.eye(4)
            out[:3, :3] = pose.rotation
            out[:3, 3] = pose.translation
            return out

        return frame("arm_base_link"), frame("head_link3")
