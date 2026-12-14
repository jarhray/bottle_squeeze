"""
Unified Sim-to-Real Robot Observation / Action Contract and RH5DG2 Hardware Joint Mapper.

Crucial Sim-to-Real Guarantee:
  - `RobotObservation` contains ONLY quantities measurable on the REAL FR3 + RH5DG2 robot!
    (NO privileged simulation quantities such as internal gauge pressure, true fill ratio,
     true viscosity, or fluid flow rate!)
  - `RobotAction` contains ONLY commands executable identically by MuJoCo AND real hardware!
  - `RH5DG2JointMapper` enforces the EXACT register limits (`kAngleMin`..`kAngleMax`) and
    zero/direction mapping from `ws_rh5dg2/src/rh5dg2_driver/include/rh5dg2_driver/registers.hpp`.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .config import (
    RH5DG2_DIRECTIONS,
    RH5DG2_RAW_MAX,
    RH5DG2_RAW_MIN,
    RH5DG2_WIRE_JOINT_SUFFIXES,
    RH5DG2_ZERO_RAW,
)

RAW_TO_RAD = math.pi / 1800.0


@dataclass
class RobotObservation:
    """
    Strictly real-robot-observable state snapshot at a single control tick.
    Populated identically by MuJoCoFR3RH5DG2Backend AND RealFR3RH5DG2Backend.
    """

    timestamp_s: float
    # Franka FR3 7-DoF arm state
    q_arm: np.ndarray               # (7,) rad, fr3_joint1..fr3_joint7
    dq_arm: np.ndarray              # (7,) rad/s
    ee_pos_m: np.ndarray            # (3,) fr3_link8 position in fr3_link0 (base) frame
    ee_quat_wxyz: np.ndarray        # (4,) fr3_link8 orientation (wxyz) in base frame
    ee_wrench_ext_n_nm: np.ndarray  # (6,) [fx, fy, fz, tx, ty, tz] external wrench on EE in base frame
    # Inspiring RH5DG2 13-DoF right hand state (exact driver wire order)
    q_hand_rad: np.ndarray          # (13,) rad
    # 8-zone tactile array (exact TouchState.msg layout)
    touch_normal_n: np.ndarray      # (5,) [pinky, ring, middle, index, thumb] normal force (N)
    touch_tangential_n: np.ndarray  # (5,) [pinky, ring, middle, index, thumb] tangential force (N)
    palm_normal_n: np.ndarray       # (3,) [thumb_side, center, pinky_side] palm normal force (N)
    # Optional delayed camera bead width (mm), None if camera absent or not yet visible
    camera_bead_width_mm: Optional[float] = None
    # Third-person RGB-D camera detection (BottleDetection3D) and optional raw RGB-D frame
    bottle_detection: Optional[Any] = None
    third_person_rgb: Optional[np.ndarray] = None
    third_person_depth_m: Optional[np.ndarray] = None
    # Health flags
    arm_valid: bool = True
    hand_valid: bool = True
    touch_valid: bool = True


@dataclass
class RobotAction:
    """
    Unified executable action for FR3 + RH5DG2.
    """

    q_arm_target: np.ndarray              # (7,) target FR3 joint angles (rad)
    q_hand_target_rad: np.ndarray         # (13,) target RH5DG2 active joint angles in wire order (rad)
    hand_skip_mask: Optional[np.ndarray] = None  # (13,) bool; True -> emit raw=-1 skip sentinel
    # Target FR3 flange pose T_{base, fr3_link8} (4x4) for native franky CartesianMotion / CartesianImpedanceTracker!
    target_flange_T: Optional[np.ndarray] = None
    # Diagnostic / telemetry metadata (not required by low-level actuators)
    phase: str = ""
    hold_level: float = 0.0
    squeeze_level: float = 0.0
    arm_speed_m_s: float = 0.0
    est_p_kpa: float = 0.0
    est_flow_ml_s: float = 0.0
    est_fill_ratio: float = 0.5
    est_viscosity_scale: float = 1.0
    target_nozzle_xyz_m: Optional[np.ndarray] = None
    extra: Dict[str, float] = field(default_factory=dict)


class RH5DG2JointMapper:
    """
    Exact bidirectional converter between URDF active joint angles (radians) and
    RH5DG2 hardware int16 registers (0.1 deg), strictly matching `registers.hpp` & `hand_node.cpp`.
    """

    def __init__(self, side: str = "right"):
        if side not in ("left", "right"):
            raise ValueError(f"Unsupported side: {side}")
        self.side = side
        self.joint_names: Tuple[str, ...] = tuple(f"{side}_{s}" for s in RH5DG2_WIRE_JOINT_SUFFIXES)
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.joint_names)}
        self.zero_raw = np.asarray(RH5DG2_ZERO_RAW, dtype=np.float64)
        self.directions = np.asarray(RH5DG2_DIRECTIONS, dtype=np.float64)
        self.raw_min = np.asarray(RH5DG2_RAW_MIN, dtype=np.int32)
        self.raw_max = np.asarray(RH5DG2_RAW_MAX, dtype=np.int32)

        q1 = (self.raw_min - self.zero_raw) * self.directions * RAW_TO_RAD
        q2 = (self.raw_max - self.zero_raw) * self.directions * RAW_TO_RAD
        self.q_lower = np.minimum(q1, q2)
        self.q_upper = np.maximum(q1, q2)

    def raw_to_rad(self, raw_values: Sequence[int]) -> np.ndarray:
        raw = np.asarray(raw_values, dtype=np.float64)
        if raw.shape != (13,):
            raise ValueError(f"Expected 13 raw values, got {raw.shape}")
        return (raw - self.zero_raw) * self.directions * RAW_TO_RAD

    def rad_to_raw(
        self,
        q_rad: Sequence[float],
        skip_mask: Optional[Sequence[bool]] = None,
        clamp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert 13 URDF joint angles (rad, wire order) to int16 register values (0.1 deg).
        Returns (raw_int16_array, was_clamped_bool_array).
        Never emits -1 for a non-skipped channel (since -1 is the hardware skip sentinel!).
        """
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (13,):
            raise ValueError(f"Expected 13 joint angles, got {q.shape}")
        raw_float = self.zero_raw + self.directions * (q / RAW_TO_RAD)
        raw_int = np.rint(raw_float).astype(np.int32)
        clamped = np.zeros(13, dtype=bool)
        for i in range(13):
            if skip_mask is not None and bool(skip_mask[i]):
                raw_int[i] = -1
                continue
            lo, hi = int(self.raw_min[i]), int(self.raw_max[i])
            if raw_int[i] < lo or raw_int[i] > hi:
                if not clamp:
                    raise ValueError(
                        f"{self.joint_names[i]} raw {raw_int[i]} outside hardware [{lo}, {hi}]"
                    )
                clamped[i] = True
                raw_int[i] = max(lo, min(hi, int(raw_int[i])))
            # Avoid the reserved -1 skip sentinel on splay channels [-150, 150]!
            if raw_int[i] == -1:
                raw_int[i] = 0 if raw_float[i] >= -1.0 else -2
        return raw_int.astype(np.int16), clamped

    def clamp_rad(self, q_rad: Sequence[float], margin_rad: float = 0.0) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float64)
        lo = self.q_lower + margin_rad
        hi = self.q_upper - margin_rad
        return np.clip(q, lo, hi)

    def dict_to_wire_rad(self, joint_dict: Dict[str, float]) -> np.ndarray:
        out = np.zeros(13, dtype=np.float64)
        for i, name in enumerate(self.joint_names):
            if name not in joint_dict:
                raise KeyError(f"Missing RH5DG2 active joint: {name}")
            out[i] = float(joint_dict[name])
        return out


class RobotBackend(abc.ABC):
    """Abstract robot interface implemented by both MuJoCo simulation and Real FR3+RH5DG2."""

    @abc.abstractmethod
    def get_observation(self) -> RobotObservation:
        """Read current real-observable robot state."""

    @abc.abstractmethod
    def send_action(self, action: RobotAction) -> None:
        """Apply unified FR3 + RH5DG2 action and advance one control interval (in sim) or transmit (on real)."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Safe stop / cleanup."""
