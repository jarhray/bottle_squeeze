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
    PAXINI_GMH15_RAW_MAX,
    PAXINI_GMH15_TENDON_COEF_MCP,
    PAXINI_GMH15_TENDON_COEF_PIP,
    PAXINI_GMH15_THUMB_MAX_RAD,
    PAXINI_H15_ACTUATOR_NAMES,
    PAXINI_H15_JOINT_SUFFIXES,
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
    # Optional in-palm eye-in-hand camera RGB frame (H, W, 3) uint8 (PaXini DexH15 UVC camera / MuJoCo cam_dexh15_palm)
    palm_rgb: Optional[np.ndarray] = None
    # Optional distributed fingertip tactile diagnostics (real PaXini 327-taxel PX6AX-GEN3 / MuJoCo pad contact frames)
    # Canonical finger order: [pinky, ring, middle, index, thumb]
    touch_cop_uv: Optional[np.ndarray] = None         # (5, 2) normalized CoP (u=lateral, v=prox->distal) in [-1, 1]
    touch_active_taxels: Optional[np.ndarray] = None  # (5,) active taxel coverage fraction in [0, 1]
    touch_shear_xy_n: Optional[np.ndarray] = None     # (5, 2) signed local tangential shear (fx, fy) in N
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


class PaxiniH15MotorMapper:
    """
    Exact bidirectional converter between canonical PaXini GMH15-E / DexH15 7-motor command space
    `[L_pinky, L_ring, L_middle, L_index, thumb_cmc_rad, thumb_mcp_rad, thumb_ip_rad]`
    and real GMH15-E hardware motor units `int32[7]` in `[0, 10000]`.

    Also converts the 15 real observed revolute joint angles (7 motors + 8 magnetic encoders via
    `forwardKinematicParse`) into canonical 7-motor equivalents using exact calibrated GMH15-E
    linear tendon coefficients (`L = 0.466848 * q_mcp + 0.247175 * q_pip`).
    """

    def __init__(self, side: str = "right"):
        if side not in ("left", "right"):
            raise ValueError(f"Unsupported side: {side}")
        self.side = side
        self.joint_names: Tuple[str, ...] = tuple(f"{side}_{s}" for s in PAXINI_H15_JOINT_SUFFIXES)
        self.actuator_names: Tuple[str, ...] = PAXINI_H15_ACTUATOR_NAMES
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.joint_names)}
        self.raw_min = np.zeros(7, dtype=np.int32)
        self.raw_max = np.full(7, PAXINI_GMH15_RAW_MAX, dtype=np.int32)
        self.q_lower = np.zeros(7, dtype=np.float64)
        self.q_upper = np.array(
            [1.0, 1.0, 1.0, 1.0, *PAXINI_GMH15_THUMB_MAX_RAD], dtype=np.float64
        )
        self.scale_to_raw = float(PAXINI_GMH15_RAW_MAX) / self.q_upper

    def raw_to_rad(self, raw_values: Sequence[int]) -> np.ndarray:
        raw = np.asarray(raw_values, dtype=np.float64)
        if raw.shape != (7,):
            raise ValueError(f"Expected 7 PaXini GMH15-E motor values, got {raw.shape}")
        return raw / self.scale_to_raw

    def rad_to_raw(
        self,
        q_cmd: Sequence[float],
        skip_mask: Optional[Sequence[bool]] = None,
        clamp: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q = np.asarray(q_cmd, dtype=np.float64)
        if q.shape != (7,):
            raise ValueError(f"Expected 7 PaXini GMH15-E motor commands, got {q.shape}")
        raw_float = q * self.scale_to_raw
        raw_int = np.rint(raw_float).astype(np.int32)
        clamped = np.zeros(7, dtype=bool)
        for i in range(7):
            if skip_mask is not None and bool(skip_mask[i]):
                raw_int[i] = -1
                continue
            lo, hi = int(self.raw_min[i]), int(self.raw_max[i])
            if raw_int[i] < lo or raw_int[i] > hi:
                if not clamp:
                    raise ValueError(
                        f"{self.actuator_names[i]} raw {raw_int[i]} outside GMH15-E [{lo}, {hi}]"
                    )
                clamped[i] = True
                raw_int[i] = max(lo, min(hi, int(raw_int[i])))
        return raw_int.astype(np.int32), clamped

    def clamp_rad(self, q_cmd: Sequence[float], margin_rad: float = 0.0) -> np.ndarray:
        q = np.asarray(q_cmd, dtype=np.float64)
        # Keep tendon margin scaled cleanly to [0, 1] while thumb joints use radian margin
        margins = np.array([margin_rad] * 4 + [margin_rad] * 3, dtype=np.float64)
        return np.clip(q, self.q_lower + margins, self.q_upper - margins)

    def joints15_to_motor7(self, q_joints_15: Sequence[float]) -> np.ndarray:
        """Project 15 real DexH15 joint angles (rad) to exact 7-motor space [L_p, L_r, L_m, L_i, t0, t1, t2]."""
        q = np.asarray(q_joints_15, dtype=np.float64)
        if q.shape == (7,):
            return q.copy()
        if q.shape != (15,):
            raise ValueError(f"Expected 15 DexH15 joint angles, got {q.shape}")
        c_mcp = PAXINI_GMH15_TENDON_COEF_MCP
        c_pip = PAXINI_GMH15_TENDON_COEF_PIP
        return np.array(
            [
                c_mcp * q[0] + c_pip * q[1],   # pinky tendon L
                c_mcp * q[3] + c_pip * q[4],   # ring tendon L
                c_mcp * q[6] + c_pip * q[7],   # middle tendon L
                c_mcp * q[9] + c_pip * q[10],  # index tendon L
                q[12],                         # thumb_0 (CMC)
                q[13],                         # thumb_1 (MCP)
                q[14],                         # thumb_2 (IP)
            ],
            dtype=np.float64,
        )


def _make_taxel_grid_uv(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Canonical normalized 2D taxel coordinates (u=lateral in [-1,1], v=proximal->distal in [-1,1])
    for PaXini PX6AX-GEN3 fingertip arrays (50 taxels on 4 fingers = 5x10; 127 taxels on thumb = 11x12 crop).
    """
    if n_points == 50:
        cols, rows = 5, 10
        us = np.linspace(-1.0, 1.0, cols, dtype=np.float64)
        vs = np.linspace(-1.0, 1.0, rows, dtype=np.float64)
        uu, vv = np.meshgrid(us, vs)
        return uu.ravel(), vv.ravel()
    cols = int(round(math.sqrt(n_points)))
    rows = int(math.ceil(n_points / max(1, cols)))
    us = np.linspace(-1.0, 1.0, cols, dtype=np.float64)
    vs = np.linspace(-1.0, 1.0, rows, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)
    return uu.ravel()[:n_points], vv.ravel()[:n_points]


_PAXINI_GRID_50 = _make_taxel_grid_uv(50)
_PAXINI_GRID_127 = _make_taxel_grid_uv(127)
# PaXini SDK finger order: [0:index, 1:middle, 2:ring, 3:pinky, 4:thumb]
# Canonical RobotObservation order: [0:pinky, 1:ring, 2:middle, 3:index, 4:thumb]
PAXINI_SDK_FINGER_TO_CANONICAL = (3, 2, 1, 0, 4)
PAXINI_SDK_TAXEL_SLICES_CANONICAL = (
    (150, 200),  # canonical 0 = pinky  (50 pts)
    (100, 150),  # canonical 1 = ring   (50 pts)
    (50, 100),   # canonical 2 = middle (50 pts)
    (0, 50),     # canonical 3 = index  (50 pts)
    (200, 327),  # canonical 4 = thumb  (127 pts)
)


def compute_paxini_327_tactile_summary(
    resultant_5: Sequence[Any],
    distributed_327: Optional[Sequence[Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert raw PaXini DexH15 SDK `getAllTactileData()` outputs (units: 0.1 N, SDK finger order
    [index, middle, ring, pinky, thumb]) into canonical `RobotObservation` arrays (units: N,
    finger order [pinky, ring, middle, index, thumb]):
      - touch_normal_n:      (5,) normal force (N)
      - touch_tangential_n:  (5,) tangential force magnitude (N)
      - touch_shear_xy_n:    (5, 2) signed tangential shear (fx, fy) in N
      - touch_cop_uv:        (5, 2) normalized Center of Pressure (u, v) in [-1, 1]
      - touch_active_taxels: (5,) active taxel coverage fraction in [0, 1]
    """
    fn_5 = np.zeros(5, dtype=np.float64)
    ft_5 = np.zeros(5, dtype=np.float64)
    shear_52 = np.zeros((5, 2), dtype=np.float64)
    cop_52 = np.zeros((5, 2), dtype=np.float64)
    cov_5 = np.zeros(5, dtype=np.float64)

    if resultant_5 is not None and len(resultant_5) >= 5:
        for c_idx, sdk_idx in enumerate(PAXINI_SDK_FINGER_TO_CANONICAL):
            fp = resultant_5[sdk_idx]
            fx = float(getattr(fp, "x", 0.0)) * 0.1
            fy = float(getattr(fp, "y", 0.0)) * 0.1
            fz = max(0.0, float(getattr(fp, "z", 0.0)) * 0.1)
            fn_5[c_idx] = fz
            ft_5[c_idx] = float(math.hypot(fx, fy))
            shear_52[c_idx, 0] = fx
            shear_52[c_idx, 1] = fy

    if distributed_327 is not None and len(distributed_327) >= 327:
        for c_idx, (s0, s1) in enumerate(PAXINI_SDK_TAXEL_SLICES_CANONICAL):
            seg = distributed_327[s0:s1]
            n_pts = s1 - s0
            grid_u, grid_v = _PAXINI_GRID_127 if n_pts == 127 else _PAXINI_GRID_50
            wz = np.array([max(0.0, float(getattr(p, "z", 0.0)) * 0.1) for p in seg], dtype=np.float64)
            w_sum = float(np.sum(wz))
            active_cnt = int(np.sum(wz >= 0.05))
            cov_5[c_idx] = float(active_cnt) / float(max(1, n_pts))
            if w_sum >= 0.15:
                cop_52[c_idx, 0] = float(np.clip(np.dot(wz, grid_u) / w_sum, -1.0, 1.0))
                cop_52[c_idx, 1] = float(np.clip(np.dot(wz, grid_v) / w_sum, -1.0, 1.0))
            if fn_5[c_idx] < 1e-6 and w_sum > 0.0:
                fn_5[c_idx] = w_sum

    return fn_5, ft_5, shear_52, cop_52, cov_5


# Official PaXini DexH15 SDK `getPressPositionForce()` `model_name` -> canonical finger index
# (`libdexhand_control_cpp.so.3.9.0`: 30 points = 6 slots x [index_tip, middle_tip, ring_tip, pinky_tip, thumb_tip])
PAXINI_PRESS_MODEL_TO_CANONICAL = {
    "pinky_tip": 0,
    "little_tip": 0,
    "ring_tip": 1,
    "middle_tip": 2,
    "index_tip": 3,
    "thumb_tip": 4,
    "thumb_pad": 4,
}


def compute_paxini_press_position_tactile_summary(
    resultant_5: Sequence[Any],
    press_points_30: Optional[Sequence[Any]] = None,
    *,
    coord_scale_mm: float = 1.0,
    four_center_xy_mm: Tuple[float, float] = (0.0, 0.0),
    four_half_xy_mm: Tuple[float, float] = (7.65, 11.07),
    thumb_center_xy_mm: Tuple[float, float] = (0.0, 0.0),
    thumb_half_xy_mm: Tuple[float, float] = (13.21, 20.14),
    axis_signs_uv: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly Sim-to-Real aligned PaXini DexH15 tactile parser combining:
      - Mode 1 `getFingerResultantForce()` (~2537 Hz USB): 5 fingertip 3-axis resultant forces (0.1 N)
      - Mode 3 `getPressPositionForce()`   (~1198 Hz USB): 30 physical press-position force points
        (6 slots/finger, `model_name` in {index_tip, middle_tip, ring_tip, pinky_tip, thumb_tip})

    Outputs canonical `RobotObservation` arrays in `[pinky, ring, middle, index, thumb]` order,
    with CoP `(u, v) in [-1, 1]` directly aligned to the URDF `*_tactile_link_0` frame (+X lateral, +Y distal).
    """
    fn_5 = np.zeros(5, dtype=np.float64)
    ft_5 = np.zeros(5, dtype=np.float64)
    shear_52 = np.zeros((5, 2), dtype=np.float64)
    cop_52 = np.zeros((5, 2), dtype=np.float64)
    cov_5 = np.zeros(5, dtype=np.float64)

    if resultant_5 is not None and len(resultant_5) >= 5:
        for c_idx, sdk_idx in enumerate(PAXINI_SDK_FINGER_TO_CANONICAL):
            fp = resultant_5[sdk_idx]
            fx = float(getattr(fp, "x", 0.0)) * 0.1
            fy = float(getattr(fp, "y", 0.0)) * 0.1
            fz = max(0.0, float(getattr(fp, "z", 0.0)) * 0.1)
            fn_5[c_idx] = fz
            ft_5[c_idx] = float(math.hypot(fx, fy))
            shear_52[c_idx, 0] = fx
            shear_52[c_idx, 1] = fy

    if press_points_30 is not None and len(press_points_30) > 0:
        cop_num = np.zeros((5, 2), dtype=np.float64)
        cop_w = np.zeros(5, dtype=np.float64)
        active_cnt = np.zeros(5, dtype=np.float64)
        # Positional 6-slot fallback order from SDK: [0:6]=index(3), [6:12]=middle(2), [12:18]=ring(1), [18:24]=pinky(0), [24:30]=thumb(4)
        slot_to_canon = (3, 2, 1, 0, 4)
        sc_mm = float(coord_scale_mm)
        su, sv = float(axis_signs_uv[0]), float(axis_signs_uv[1])
        c4x, c4y = float(four_center_xy_mm[0]), float(four_center_xy_mm[1])
        h4x, h4y = max(1e-3, float(four_half_xy_mm[0])), max(1e-3, float(four_half_xy_mm[1]))
        ctx, cty = float(thumb_center_xy_mm[0]), float(thumb_center_xy_mm[1])
        htx, hty = max(1e-3, float(thumb_half_xy_mm[0])), max(1e-3, float(thumb_half_xy_mm[1]))

        for p_idx, pt in enumerate(press_points_30):
            f_n = max(0.0, float(getattr(pt, "force_value", 0.0)) * 0.1)
            if f_n < 0.05:
                continue
            mname = str(getattr(pt, "model_name", "") or "").strip().lower()
            c_idx = PAXINI_PRESS_MODEL_TO_CANONICAL.get(mname, -1)
            if c_idx < 0 and mname:
                if "pinky" in mname or "little" in mname:
                    c_idx = 0
                elif "ring" in mname:
                    c_idx = 1
                elif "middle" in mname:
                    c_idx = 2
                elif "index" in mname:
                    c_idx = 3
                elif "thumb" in mname:
                    c_idx = 4
            if c_idx < 0:
                grp = p_idx // 6
                if 0 <= grp < 5:
                    c_idx = slot_to_canon[grp]
                else:
                    continue

            x_mm = float(getattr(pt, "x", 0.0)) * sc_mm
            y_mm = float(getattr(pt, "y", 0.0)) * sc_mm
            if c_idx == 4:
                u_norm = float(np.clip(su * (x_mm - ctx) / htx, -1.0, 1.0))
                v_norm = float(np.clip(sv * (y_mm - cty) / hty, -1.0, 1.0))
            else:
                u_norm = float(np.clip(su * (x_mm - c4x) / h4x, -1.0, 1.0))
                v_norm = float(np.clip(sv * (y_mm - c4y) / h4y, -1.0, 1.0))
            cop_num[c_idx, 0] += f_n * u_norm
            cop_num[c_idx, 1] += f_n * v_norm
            cop_w[c_idx] += f_n
            active_cnt[c_idx] += 1.0

        for c_idx in range(5):
            cov_5[c_idx] = float(np.clip(active_cnt[c_idx] / 6.0, 0.0, 1.0))
            if cop_w[c_idx] >= 0.15:
                cop_52[c_idx, 0] = float(np.clip(cop_num[c_idx, 0] / cop_w[c_idx], -1.0, 1.0))
                cop_52[c_idx, 1] = float(np.clip(cop_num[c_idx, 1] / cop_w[c_idx], -1.0, 1.0))
            if fn_5[c_idx] < 1e-6 and cop_w[c_idx] > 0.0:
                fn_5[c_idx] = cop_w[c_idx]

    return fn_5, ft_5, shear_52, cop_52, cov_5


def create_hand_mapper(cfg) -> RH5DG2JointMapper | PaxiniH15MotorMapper:
    if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15":
        return PaxiniH15MotorMapper(cfg.side)
    return RH5DG2JointMapper(cfg.side)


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
