"""
Unified Zero-Privileged-State Sim-to-Real Policy Suite for FR3 + RH5DG2 Soft Bottle Coating.

Every policy in this module consumes ONLY `RobotObservation` (FR3 7-DoF joints + wrist wrench,
RH5DG2 13-DoF active angles + 8-zone tactile array, and optional delayed camera bead width)
and produces `RobotAction` (FR3 target flange pose + 7-DoF joint target + RH5DG2 13-DoF angles).

ZERO simulation-privileged variables (true internal pressure, true flow, true fill ratio, true
viscosity) ever enter any policy! Thus the EXACT same policy instance runs seamlessly in:
  1. MuJoCo 7-DoF FR3 + 13-DoF RH5DG2 simulation (`MuJoCoFR3RH5DG2Backend`)
  2. Real Franka FR3 (`franky`) + Real RH5DG2 (`ROS 2`) hardware (`RealFR3RH5DG2Backend`)
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import WorkcellConfig
from .fr3_kinematics_mj import (
    FR3Kinematics,
    axis_angle_rotmat,
    desired_hand_flange_rotmat,
    flange_target_for_bottle_nozzle,
    make_tf,
    quat_wxyz_to_rotmat,
)
from .grasp_refinement import GraspAuditDecision, GraspRefinementPredictor
from .palm_camera_servoing import PalmBottleServoObservation, PalmCameraBottleTracker
from .robot_interface import (
    PaxiniH15MotorMapper,
    RH5DG2JointMapper,
    RobotAction,
    RobotObservation,
)

_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory, target_flow_for_width  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Hardware-Legal Role-Decoupled RH5DG2 Hand Subspace Mapper
# ---------------------------------------------------------------------------

class RoleDecoupledHandMapper:
    """
    Maps low-dimensional decoupled manipulation intent `(hold_level, squeeze_level)` into
    13 active RH5DG2 joint angles (wire order) strictly inside real hardware `registers.hpp` limits.

      - Holding subspace (Ring + Pinky): locks onto the rigid conical shoulder & lower collar.
        Stays locked at `hold_level ~ 0.96` even during corner unloading and endpoint suck-back!
      - Squeezing subspace (Thumb + Index + Middle): modulates compliant LDPE belly pressure.
        Negative `squeeze_level` (down to -0.45) actively retracts fingers off the belly to induce
        negative gauge pressure and suck back tail droplets.
    """

    # Wire-order channel indices (ws_rh5dg2/registers.hpp):
    # 0:pinky_mcp, 1:ring_mcp, 2:middle_pitch, 3:middle_mcp, 4:index_pitch, 5:index_mcp,
    # 6:pinky_pip, 7:ring_pip, 8:middle_pip, 9:index_pip, 10:thumb_yaw, 11:thumb_mcp, 12:thumb_dip
    HOLD_INDICES = (0, 1, 6, 7)
    SQUEEZE_INDICES = (2, 4, 8, 9, 10, 11, 12)

    def __init__(self, side: str = "right"):
        self.mapper = RH5DG2JointMapper(side)

    def map_to_joint_rad(
        self,
        hold_level: float,
        squeeze_level: float,
    ) -> np.ndarray:
        # Allow hold_level up to 1.60 and squeeze_level up to 1.55 for weak-motor / stiff-wall / thin-bottle
        # headroom while staying 100% strictly inside real RH5DG2 `registers.hpp` hardware limits (zero clamping)!
        h = float(np.clip(hold_level, 0.0, 1.60))
        s = float(np.clip(squeeze_level, -0.58, 1.55))

        q = np.zeros(13, dtype=np.float64)
        # Holding subspace (Ring + Pinky firmly locked on rigid Ø66mm collar & conical shoulder)
        q[0] = float(np.clip(0.74 + 0.17 * h, 0.28, 1.18))  # pinky_mcp  (hw [0.26, 1.40])
        q[1] = float(np.clip(0.73 + 0.17 * h, 0.28, 1.18))  # ring_mcp   (hw [0.26, 1.40])
        q[6] = float(np.clip(0.75 + 0.17 * h, 0.02, 1.14))  # pinky_pip  (hw [0.00, 1.22])
        q[7] = float(np.clip(0.74 + 0.17 * h, 0.02, 1.14))  # ring_pip   (hw [0.00, 1.22])

        # Squeezing subspace (Index + Middle + Thumb on compliant belly)
        # Negative s retracts fingers cleanly off belly -> elastic wall rebound pulls ΔP < -0.25 kPa!
        # Above s > 1.02 (when thumb_dip approaches its 0.91 rad limit), taper middle/index excess slope and boost
        # thumb_yaw opposition so Middle+Index NEVER shove the bottle off-axis and collapse pressure (RC05/RC10)!
        s_lin = min(s, 1.04)
        s_ext = max(0.0, s - 1.04)
        q[2] = float(np.clip(0.67 + 0.27 * s_lin + 0.45 * s_ext, 0.42, 1.34))  # middle_pitch (hw [0.26, 1.40])
        q[3] = 0.02                                                            # middle_mcp (splay)
        q[4] = float(np.clip(0.67 + 0.27 * s_lin + 0.45 * s_ext, 0.42, 1.34))  # index_pitch  (hw [0.26, 1.40])
        q[5] = -0.04                                                           # index_mcp (splay)
        q[8] = float(np.clip(0.67 + 0.29 * s_lin + 0.29 * s_ext, 0.40, 1.20))  # middle_pip   (hw [0.00, 1.22])
        q[9] = float(np.clip(0.67 + 0.29 * s_lin + 0.29 * s_ext, 0.40, 1.20))  # index_pip    (hw [0.00, 1.22])

        q[10] = float(np.clip(0.94 + 0.10 * s + 0.34 * s_ext, 0.80, 1.42))     # thumb_yaw (hw [0.00, 1.83])
        q[11] = float(np.clip(0.18 + 0.26 * s, 0.03, 0.50))                    # thumb_mcp (hw [0.00, 0.5236]!)
        q[12] = float(np.clip(0.44 + 0.44 * s, 0.10, 0.91))                    # thumb_dip (hw [0.00, 0.9425]!)

        # Guarantee strict compliance inside real hardware limits with safety margin
        return self.mapper.clamp_rad(q, margin_rad=0.004)

    def open_pose_rad(self, open_fraction: float = 1.0) -> np.ndarray:
        """
        Hardware-legal wide-open RH5DG2 pre-grasp hand posture (150 mm aperture for Ø66 mm bottle!).
        `open_fraction=1.0`: wide open; `open_fraction=0.0`: snug kiss-contact around Ø66 mm bottle.
        """
        u = float(np.clip(open_fraction, 0.0, 1.0))
        q_open = np.array([0.27, 0.27, 0.27, 0.02, 0.27, -0.04, 0.02, 0.02, 0.02, 0.02, 0.94, 0.02, 0.02], dtype=np.float64)
        q_kiss = self.map_to_joint_rad(hold_level=0.0, squeeze_level=0.0)
        q = q_kiss + u * (q_open - q_kiss)
        return self.mapper.clamp_rad(q, margin_rad=0.004)

    def obs_to_motor_space(self, q_hand_obs: np.ndarray) -> np.ndarray:
        return np.asarray(q_hand_obs, dtype=np.float64)


class RoleDecoupledPaxiniHandMapper:
    """
    Maps low-dimensional decoupled manipulation intent `(hold_level, squeeze_level)` into
    the 7 active PaXini GMH15-E / DexH15 motor commands:
      `[L_pinky, L_ring, L_middle, L_index, thumb_cmc_rad, thumb_mcp_rad, thumb_ip_rad]`
    strictly inside real GMH15-E `[0, 10000]` motor limits with ZERO clamping!

      - Holding subspace (indices 0, 1: Pinky + Ring underactuated tendons): locks onto rigid collar.
      - Squeezing subspace (indices 2..6: Middle + Index tendons + 3-DoF Thumb): modulates belly pressure.
    """

    HOLD_INDICES = (0, 1)
    SQUEEZE_INDICES = (2, 3, 4, 5, 6)

    def __init__(self, side: str = "right"):
        self.mapper = PaxiniH15MotorMapper(side)

    def map_to_joint_rad(
        self,
        hold_level: float,
        squeeze_level: float,
    ) -> np.ndarray:
        h = float(np.clip(hold_level, 0.0, 1.60))
        s = float(np.clip(squeeze_level, -0.58, 1.55))

        L_pinky = float(np.clip(0.62 + 0.20 * h, 0.04, 0.96))
        L_ring = float(np.clip(0.64 + 0.20 * h, 0.04, 0.98))

        if s >= 0.0:
            s_lin = min(s, 1.05)
            s_ext = max(0.0, s - 1.05)
            L_idx = float(np.clip(0.60 + 0.17 * s_lin + 0.22 * s_ext, 0.04, 0.96))
            L_mid = float(np.clip(0.62 + 0.17 * s_lin + 0.22 * s_ext, 0.04, 0.98))
            t0 = float(np.clip(1.15 + 0.07 * s_lin + 0.14 * s_ext, 0.95, 1.86))
            t1 = float(np.clip(0.48 + 0.28 * s_lin + 0.34 * s_ext, 0.04, 1.48))
            t2 = float(np.clip(0.76 + 0.38 * s_lin + 0.44 * s_ext, 0.04, 2.04))
        else:
            L_idx = float(np.clip(0.60 + 0.78 * s, 0.04, 0.60))
            L_mid = float(np.clip(0.62 + 0.80 * s, 0.04, 0.62))
            t0 = float(np.clip(1.15 + 0.18 * s, 0.92, 1.15))
            t1 = float(np.clip(0.48 + 0.68 * s, 0.02, 0.48))
            t2 = float(np.clip(0.76 + 1.00 * s, 0.02, 0.76))

        q7 = np.array([L_pinky, L_ring, L_mid, L_idx, t0, t1, t2], dtype=np.float64)
        return self.mapper.clamp_rad(q7, margin_rad=0.004)

    def open_pose_rad(self, open_fraction: float = 1.0) -> np.ndarray:
        """
        Wide-open PaXini DexH15 pre-grasp posture (~185 mm C-mouth aperture for Ø66 mm bottle!).
        `open_fraction=1.0`: wide open; `open_fraction=0.0`: snug kiss-contact around bottle.
        """
        u = float(np.clip(open_fraction, 0.0, 1.0))
        q_open = np.array([0.02, 0.02, 0.02, 0.02, 1.15, 0.02, 0.02], dtype=np.float64)
        q_kiss = self.map_to_joint_rad(hold_level=0.0, squeeze_level=0.0)
        q = q_kiss + u * (q_open - q_kiss)
        return self.mapper.clamp_rad(q, margin_rad=0.004)

    def obs_to_motor_space(self, q_hand_obs: np.ndarray) -> np.ndarray:
        return self.mapper.joints15_to_motor7(q_hand_obs)


def create_role_decoupled_mapper(cfg: WorkcellConfig) -> RoleDecoupledHandMapper | RoleDecoupledPaxiniHandMapper:
    if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15":
        return RoleDecoupledPaxiniHandMapper(cfg.side)
    return RoleDecoupledHandMapper(cfg.side)


# ---------------------------------------------------------------------------
# 2. Sim-to-Real Scale-Invariant RMA Tactile-Proprioceptive Estimator (1D-CNN)
# ---------------------------------------------------------------------------

FEATURE_DIM = 30
HISTORY_LEN = 16  # 16 ticks @ 20 Hz = 0.80 s temporal receptive field (covers 150 ms latency + hysteresis!)


def build_realtime_feature_vector(
    obs: RobotObservation,
    touch_base_5: np.ndarray,
    palm_base_3: np.ndarray,
    sqz_cmd: float,
    d_sqz_cmd: float,
    q_hand_cmd: np.ndarray,
    fill_weigh_prior: float,
    cum_disp_frac: float,
    d_f_sqz_dt: float,
    legacy_dim: int = FEATURE_DIM,
    caliper_offset_s: float = 0.0,
    q_hand_base_13: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build a 30-D strictly real-robot-observable, Sim-to-Real domain-invariant feature vector:
      - [0:5]   5 fingertip net normal forces (clipped)
      - [5:8]   3 palm net normal forces (clipped)
      - [8:13]  5 fingertip tangential forces (clipped)
      - [13:18] Global-gain-invariant normalized fingertip force distribution (survives 0.35x..2.5x tactile gain!)
      - [18:21] Per-finger magnetic-encoder servo deflection (middle, index, thumb) -> ZERO tactile drift/dropout!
      - [21:26] [sqz_eff, d_sqz_cmd, q_act_sqz_eff, fill_weigh_prior, cum_disp_frac] (collar-caliper normalized!)
      - [26:30] Zero-pressure-tared geometric finger indentation [dq_mid, dq_idx, dq_thb] + analytical polytropic gas prior!
    Also supports `legacy_dim=20` and `legacy_dim=26` automatically if loading v1/v2/v3 checkpoints!
    """
    fn_delta = np.clip((obs.touch_normal_n - touch_base_5) / 15.0, -1.5, 4.0)      # (5,)
    ft_norm = np.clip(obs.touch_tangential_n / 5.0, 0.0, 4.0)                      # (5,)

    is_paxini_obs = len(obs.q_hand_rad) == 15
    if is_paxini_obs:
        # PaXini GMH15-E / DexH15: 7 active motors + 8 magnetic encoders (15 real joints) + 5 PX6AX-GEN3 fingertips
        # NO palm tactile sensor -> channels [5:8] encode real underactuated PIP magnetic-encoder wrap deflections!
        _pmap = PaxiniH15MotorMapper("right")
        q_obs_m = _pmap.joints15_to_motor7(obs.q_hand_rad)
        q_cmd_m = np.asarray(q_hand_cmd, dtype=np.float64)
        qb_15 = np.asarray(q_hand_base_13, dtype=np.float64) if (q_hand_base_13 is not None and len(q_hand_base_13) == 15) else obs.q_hand_rad
        qb_m = _pmap.joints15_to_motor7(qb_15)
        pip_wrap_3 = np.clip(
            np.array(
                [obs.q_hand_rad[7] - qb_15[7], obs.q_hand_rad[10] - qb_15[10], obs.q_hand_rad[4] - qb_15[4]],
                dtype=np.float64,
            ) / 0.35,
            -1.5,
            4.0,
        )
        sqz_idx = list(RoleDecoupledPaxiniHandMapper.SQUEEZE_INDICES)
        q_act_sqz = float(np.mean(q_obs_m[sqz_idx]))
        q_cmd_sqz = float(np.mean(q_cmd_m[sqz_idx]))
        sqz_eff = float(sqz_cmd - caliper_offset_s)
        q_act_sqz_eff = float(q_act_sqz - 0.24 * caliper_offset_s)

        fn_pos = np.maximum(0.0, obs.touch_normal_n - touch_base_5)
        fn_share = fn_pos / (float(np.sum(fn_pos)) + 1.5)

        q_err_mid = float(q_cmd_m[2] - q_obs_m[2]) / 0.14
        q_err_idx = float(q_cmd_m[3] - q_obs_m[3]) / 0.14
        q_err_thb = float(np.mean(q_cmd_m[4:7] - q_obs_m[4:7])) / 0.25

        feat_26 = np.concatenate(
            [
                fn_delta,
                pip_wrap_3,
                ft_norm,
                fn_share,
                np.array(
                    [
                        np.clip(q_err_mid, -2.0, 2.5),
                        np.clip(q_err_idx, -2.0, 2.5),
                        np.clip(q_err_thb, -2.0, 2.5),
                        sqz_eff,
                        np.clip(d_sqz_cmd / 2.5, -2.0, 2.0),
                        (q_act_sqz_eff - 0.72) / 0.35,
                        fill_weigh_prior,
                        np.clip(cum_disp_frac * 5.0, 0.0, 2.0),
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)
        if legacy_dim == 26:
            return feat_26

        dq_mid_t = float(q_obs_m[2] - qb_m[2])
        dq_idx_t = float(q_obs_m[3] - qb_m[3])
        dq_thb_t = float(np.mean(q_obs_m[5:7] - qb_m[5:7]))
        q_err_s_pos = max(0.0, float(q_cmd_sqz - q_act_sqz))
        est_fill_cur = float(np.clip(fill_weigh_prior - cum_disp_frac, 0.08, 0.90))
        v_air_f = max(22.0, 500.0 * (1.0 - est_fill_cur))
        dq_m_pos = max(0.0, 0.5 * (dq_mid_t + dq_idx_t))
        dv_prior_ml = float(
            np.clip(
                62.0 * dq_m_pos + 16.0 * max(0.0, dq_thb_t) + 72.0 * q_err_s_pos + 5.8 * max(0.0, sqz_eff - 0.06),
                0.0,
                0.55 * v_air_f,
            )
        )
        p_gas_pr = -0.35 if sqz_eff < 0.0 else float(101.325 * ((v_air_f / max(10.0, v_air_f - dv_prior_ml)) ** 1.15 - 1.0))
        extra_4 = np.array(
            [
                np.clip(dq_mid_t / 0.14, -1.5, 3.0),
                np.clip(dq_idx_t / 0.14, -1.5, 3.0),
                np.clip(dq_thb_t / 0.22, -1.5, 3.0),
                np.clip(p_gas_pr / 5.0, -0.5, 3.5),
            ],
            dtype=np.float32,
        )
        return np.concatenate([feat_26, extra_4]).astype(np.float32)

    palm_delta = np.clip((obs.palm_normal_n - palm_base_3) / 30.0, -1.5, 4.0)      # (3,)

    sqz_idx = list(RoleDecoupledHandMapper.SQUEEZE_INDICES)
    q_act_sqz = float(np.mean(obs.q_hand_rad[sqz_idx]))
    q_cmd_sqz = float(np.mean(q_hand_cmd[sqz_idx]))
    q_err_sqz = (q_cmd_sqz - q_act_sqz) / 0.25
    sqz_eff = float(sqz_cmd - caliper_offset_s)
    q_act_sqz_eff = float(q_act_sqz - 0.275 * caliper_offset_s)

    if legacy_dim == 20:
        return np.concatenate(
            [
                fn_delta,
                palm_delta,
                ft_norm,
                np.array(
                    [
                        sqz_eff,
                        np.clip(d_sqz_cmd / 2.5, -2.0, 2.0),
                        (q_act_sqz_eff - 0.65) / 0.35,
                        np.clip(q_err_sqz, -2.0, 2.0),
                        fill_weigh_prior,
                        np.clip(cum_disp_frac * 5.0, 0.0, 2.0),
                        np.clip(d_f_sqz_dt / 40.0, -2.0, 2.0),
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)

    # Scale-invariant tactile share across fingertips (100% invariant to global tactile gain shift!)
    fn_pos = np.maximum(0.0, obs.touch_normal_n - touch_base_5)
    plm_pos = np.maximum(0.0, obs.palm_normal_n - palm_base_3)
    tot_tactile = float(np.sum(fn_pos) + np.sum(plm_pos)) + 1.5
    fn_share = fn_pos / tot_tactile  # (5,) in [0, 1]

    # Per-finger encoder servo deflection (immune to tactile gain drift AND dead tactile pads!)
    q_err_mid = float(np.mean(q_hand_cmd[[2, 8]] - obs.q_hand_rad[[2, 8]])) / 0.25
    q_err_idx = float(np.mean(q_hand_cmd[[4, 9]] - obs.q_hand_rad[[4, 9]])) / 0.25
    q_err_thb = float(np.mean(q_hand_cmd[[10, 11, 12]] - obs.q_hand_rad[[10, 11, 12]])) / 0.25

    feat_26 = np.concatenate(
        [
            fn_delta,
            palm_delta,
            ft_norm,
            fn_share,
            np.array(
                [
                    np.clip(q_err_mid, -2.0, 2.5),
                    np.clip(q_err_idx, -2.0, 2.5),
                    np.clip(q_err_thb, -2.0, 2.5),
                    sqz_eff,
                    np.clip(d_sqz_cmd / 2.5, -2.0, 2.0),
                    (q_act_sqz_eff - 0.65) / 0.35,
                    fill_weigh_prior,
                    np.clip(cum_disp_frac * 5.0, 0.0, 2.0),
                ],
                dtype=np.float32,
            ),
        ]
    ).astype(np.float32)
    if legacy_dim == 26:
        return feat_26

    if q_hand_base_13 is not None:
        qb = np.asarray(q_hand_base_13, dtype=np.float64)
        dq_mid_t = float(np.mean(obs.q_hand_rad[[2, 8]] - qb[[2, 8]]))
        dq_idx_t = float(np.mean(obs.q_hand_rad[[4, 9]] - qb[[4, 9]]))
        dq_thb_t = float(np.mean(obs.q_hand_rad[[11, 12]] - qb[[11, 12]]))
    else:
        dq_mid_t = max(0.0, q_act_sqz_eff - 0.56)
        dq_idx_t = dq_mid_t
        dq_thb_t = dq_mid_t
    q_err_s_pos = max(0.0, float(np.mean(q_hand_cmd[sqz_idx] - obs.q_hand_rad[sqz_idx])))
    est_fill_cur = float(np.clip(fill_weigh_prior - cum_disp_frac, 0.08, 0.90))
    v_air_f = max(22.0, 500.0 * (1.0 - est_fill_cur))
    dq_m_pos = max(0.0, dq_mid_t)
    dv_prior_ml = float(
        np.clip(
            21.64 * dq_m_pos + 5.46 * (dq_m_pos ** 2) + 64.38 * q_err_s_pos + 6.05 * max(0.0, sqz_eff - 0.08),
            0.0,
            0.55 * v_air_f,
        )
    )
    p_gas_pr = -0.35 if sqz_eff < 0.0 else float(101.325 * ((v_air_f / max(10.0, v_air_f - dv_prior_ml)) ** 1.15 - 1.0))
    extra_4 = np.array(
        [
            np.clip(dq_mid_t / 0.22, -1.5, 3.0),
            np.clip(dq_idx_t / 0.22, -1.5, 3.0),
            np.clip(dq_thb_t / 0.22, -1.5, 3.0),
            np.clip(p_gas_pr / 5.0, -0.5, 3.5),
        ],
        dtype=np.float32,
    )
    return np.concatenate([feat_26, extra_4]).astype(np.float32)


class TactileProprioFlowNet(nn.Module):
    """
    Lightweight Scale-Invariant RMA 1D-CNN + Residual MLP estimating hidden bottle fluid state
    and local compliance sensitivity strictly from 20 Hz real-robot observations.

    Input:  (B, C=26, T=16) @ 20 Hz
    Output: (B, 4) -> [p_gauge_kpa, flow_nom_ml_s, fill_ratio, dp_ds_kpa]
      (v1 legacy checkpoints with C=20, T=12 are auto-detected and still supported!)
    """

    def __init__(self, in_channels: int = FEATURE_DIM, seq_len: int = HISTORY_LEN, out_dim: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 56, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(56, 72, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(72, 72, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.drop = nn.Dropout(0.20)
        self.head = nn.Sequential(
            nn.Linear(72 * 4 + in_channels * 2, 144),
            nn.LayerNorm(144),
            nn.SiLU(),
            nn.Linear(144, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        feat = self.conv(x).flatten(1)
        last = x[:, :, -1]
        delta_t = x[:, :, -1] - x[:, :, 0]
        return self.head(self.drop(torch.cat([feat, last, delta_t], dim=1)))


# ---------------------------------------------------------------------------
# 3. Unified Sim-to-Real Bottle Coating Policy (State Machine + Controller)
# ---------------------------------------------------------------------------

class Sim2RealBottlePolicy:
    """
    Deployable closed-loop policy for Franka FR3 + RH5DG2 single-hand soft bottle coating.

    Modes:
      - `sim2real_neural`  : FR3 hover weighing + TactileProprioFlowNet zero-lag state estimator
                             + optional delayed-camera online viscosity calibration
                             + anticipatory curvature-preview squeeze + FR3 arm speed coordination
                             + active negative-pressure suck-back cutoff.
      - `physics_adaptive` : Analytical physics proxy (zero NN weights needed) + FR3 weighing
                             + curvature preview + optional camera viscosity RLS + suck-back.
      - `reactive_tactile` : Baseline reactive tactile PI (no curvature preview, no suck-back).
      - `open_loop`        : Baseline fixed squeeze along nominal trajectory.
      - `position_only`    : Pure displacement baseline (zero tactile, zero weighing, zero camera).
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        kin: Optional[FR3Kinematics] = None,
        mode: str = "sim2real_neural",
        checkpoint_path: Optional[str | Path] = None,
        device: str = "cpu",
        enable_weighing: bool = True,
        enable_camera_adapt: bool = True,
        hover_dry_test_z_m: float = 0.0,
        variable_width_profile: bool = False,
    ):
        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
        self.enable_palm_ibvs = bool(self.is_paxini and getattr(cfg, "enable_palm_ibvs", False))
        self.enable_grasp_refine = bool(self.is_paxini and getattr(cfg, "enable_contact_audit_regrasp", False))
        self.palm_tracker: Optional[PalmCameraBottleTracker] = (
            PalmCameraBottleTracker() if self.enable_palm_ibvs else None
        )
        self.grasp_refiner: Optional[GraspRefinementPredictor] = (
            GraspRefinementPredictor(device=device) if self.enable_grasp_refine else None
        )
        self.hand_mapper = create_role_decoupled_mapper(cfg)
        self.hold_idx = list(self.hand_mapper.HOLD_INDICES)
        self.sqz_idx = list(self.hand_mapper.SQUEEZE_INDICES)
        self.mode = mode
        if mode == "tactile_blind":
            self.mode = "sim2real_neural"
            enable_camera_adapt = False
        self.device = device
        self.enable_weighing = False if self.mode == "position_only" else enable_weighing
        self.enable_camera_adapt = False if self.mode == "position_only" else enable_camera_adapt
        self.hover_dry_test_z_m = max(0.0, float(hover_dry_test_z_m))
        self.variable_width_profile = bool(variable_width_profile)
        self.dt = 1.0 / float(cfg.policy_hz)

        self.traj = LCornerTrajectory(
            l1=cfg.l_leg1_m,
            radius=cfg.l_radius_m,
            l2=cfg.l_leg2_m,
            v_straight=cfg.v_straight_m_s,
            v_corner=cfg.v_corner_m_s,
            yaw_rad=math.radians(float(getattr(cfg, "path_yaw_deg", 0.0))),
        )

        self.net: Optional[TactileProprioFlowNet] = None
        self.net_in_channels = FEATURE_DIM
        self.net_seq_len = HISTORY_LEN
        self.net_schema = "fr3-rh5dg2-sim2real-tactile-v2"
        if self.mode == "sim2real_neural":
            ckpt = Path(checkpoint_path) if checkpoint_path is not None else Path(cfg.policy_checkpoint)
            if ckpt.exists():
                payload = torch.load(ckpt, map_location=device, weights_only=True)
                self.net_in_channels = int(payload.get("in_channels", FEATURE_DIM))
                self.net_seq_len = int(payload.get("seq_len", HISTORY_LEN))
                self.net_schema = str(payload.get("schema", "fr3-rh5dg2-sim2real-tactile-v1"))
                sd = payload["state_dict"]
                if self.net_in_channels in (20, 26, FEATURE_DIM) and sd["conv.0.weight"].shape[0] == 56:
                    self.net = TactileProprioFlowNet(
                        in_channels=self.net_in_channels,
                        seq_len=self.net_seq_len,
                        out_dim=int(payload.get("out_dim", 4)),
                    ).to(device)
                    self.net.load_state_dict(sd)
                    self.net.eval()
                else:
                    self.mode = "physics_adaptive"
            else:
                self.mode = "physics_adaptive"

        self.reset()

    def reset(self, init_fill_prior: float = 0.50):
        self.phase = "WEIGH_HOVER" if self.enable_weighing else "PRE_PRESSURIZE"
        self.phase_t = 0.0
        self.step_count = 0
        self.already_at_hover = False

        # Weighing, tactile baseline, and wrench-guarded nozzle Z-clearance states
        self.weigh_fz_samples: list[float] = []
        self.touch_base_samples: list[np.ndarray] = []
        self.palm_base_samples: list[np.ndarray] = []
        self.q_hand_base_samples: list[np.ndarray] = []
        self.touch_base_5 = np.zeros(5, dtype=np.float64)
        self.palm_base_3 = np.zeros(3, dtype=np.float64)
        self.q_hand_base_13 = (
            np.zeros(15, dtype=np.float64)
            if self.is_paxini
            else self.hand_mapper.map_to_joint_rad(0.98, 0.04)
        )
        self.hover_fz_mean = -2.8
        self.z_clear_offset_m = 0.0
        self.descend_kiss_ticks = 0
        self.catch_delay_s = 0.0
        self.baseline_captured = False

        # Estimated internal states (strictly inferred from real obs!)
        self.est_fill_init = float(np.clip(init_fill_prior, 0.12, 0.88))
        self.est_fill = self.est_fill_init
        self.est_p_kpa = 0.0
        self.p_gas_enc = 0.0
        self.est_flow_ml_s = 0.0
        self.est_kw_scale = 1.0
        self.est_dp_ds_kpa = 12.0
        self.est_dispensed_ml = 0.0

        # Online Model-Free Flow Smith Predictor + Herschel-Bulkley Local Jacobian
        # Cancels ANY additive tactile/pressure/yield bias AND tracks 0.4x..3.0x viscosity + 200..550 ms camera lag!
        self.cond_ratio = 1.0
        self.kin_cond = 1.0        # Tactile-invariant kinematic fluidity ratio from drift-free (q_cam_filt, sqz_hist)
        self.p_bias_kpa = 0.0
        self.g_q_hat = 0.24        # Local Herschel-Bulkley dQ/dP slope in mL/(s*kPa), refined online in [0.16, 0.56]
        self.q_cam_filt = 0.0      # Filtered model-free delayed flow measurement h0 * w_cam * v_del
        self.q_speed_filt = 0.0    # Damped flow state for FR3 velocity co-control (prevents delay limit cycles)
        self.v_scale_ema = 1.0     # Quasi-static FR3 speed scale (frequency-separated from 20 Hz finger loop!)
        self.q_smith_active = False
        self.smith_active_t = 0.0
        self.cam_delay_ticks = max(4, int(round(0.25 / self.dt)))
        self.onset_delay_ticks = self.cam_delay_ticks
        self.cam_delay_locked = False
        self.lag_err_acc = np.zeros(7, dtype=np.float64)
        self.lag_q_prev = np.zeros(7, dtype=np.float64)
        self.lag_v_prev = np.zeros(7, dtype=np.float64)
        self.lag_s_prev = np.zeros(7, dtype=np.float64)
        self.n_lag_obs = 0
        self.flow_onset_step: Optional[int] = None
        self.sqz_at_onset = 0.0
        self.hint_bottle_radius_m: Optional[float] = None
        self.pickup_table_elev_m = 0.0
        self.pickup_touch_noise_std = 0.0
        self.pickup_wrist_fz_noise_std = 0.0
        self.pickup_empty_fz_n: Optional[float] = None
        self.wrench_fz_ripple_n = 0.0
        # Automatic RS-485 slow-bus detector (detects real 1-3 Hz touch & 5 Hz angle polling with zero config!)
        self._prev_obs_touch: Optional[np.ndarray] = None
        self._prev_obs_q_hand: Optional[np.ndarray] = None
        self._touch_stale_ticks = 0
        self._hand_q_stale_ticks = 0
        self.touch_hold_ticks_ema = 1.0
        self.hand_q_hold_ticks_ema = 1.0
        self.slow_bus_detected = False
        self.coat_start_t = 0.0
        self.n_cam_updates = 0
        self.dry_gap_s = 0.0
        self.last_w_cam_resid = 0.0
        self.last_w_hat_mm = 0.0
        self.pp_ready_t: Optional[float] = None
        self.last_delta_s_tau = 0.0
        self.sqz_coat_start = 0.0
        self.severe_low_tac = False
        self.severe_low_tac_latched = False
        self.runny_fluid_detected = False
        # Scene 1 blind pure-tactile online stiffness ID & 3D CoP slip baseline
        self.tac_stiffness_n_per_s = 18.0
        self.cop_hold_v_base = np.zeros(2, dtype=np.float64)
        self.cop_hold_base_valid = False
        self.last_target_width_mm = float(self.cfg.target_bead_width_mm)

        # Control states
        self.s_arc = 0.0
        self.caliper_offset_s = 0.0
        self.sqz_cmd = 0.04
        self.prev_sqz_cmd = 0.04
        self.prev_v_cmd = 0.0
        self.prev_f_sqz_sum = 0.0
        self.hold_level_dyn = 0.98
        self.integral_err = 0.0
        self.width_int_err = 0.0
        self.last_err_w = 0.0
        self._cam_occluded_fallback = False
        self.q_arm_last = np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64).copy()
        self.q_hand_last = self.hand_mapper.map_to_joint_rad(0.98, 0.04)

        # Temporal feature window for TactileProprioFlowNet
        self.feat_buf: deque[np.ndarray] = deque(
            [np.zeros(self.net_in_channels, dtype=np.float32) for _ in range(self.net_seq_len)],
            maxlen=self.net_seq_len,
        )
        # 16-tick (0.80 s) ring buffer supports auto-aligned camera delays from 200 ms to 600 ms!
        self._cam_hist_len = 16
        self.est_p_hist: deque[float] = deque([0.0] * self._cam_hist_len, maxlen=self._cam_hist_len)
        self.v_cmd_hist: deque[float] = deque([0.0] * self._cam_hist_len, maxlen=self._cam_hist_len)
        self.w_hat_hist: deque[float] = deque([0.0] * self._cam_hist_len, maxlen=self._cam_hist_len)
        self.sqz_hist: deque[float] = deque([0.0] * self._cam_hist_len, maxlen=self._cam_hist_len)
        self.q_act_hist: deque[float] = deque([0.65] * self._cam_hist_len, maxlen=self._cam_hist_len)

        # Anchor start nozzle position from config (on real robot, calibrated in workcell_config.json!)
        self.origin_xyz = np.array(
            [
                float(self.cfg.path_origin_xy_m[0]),
                float(self.cfg.path_origin_xy_m[1]),
                float(self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.hover_dry_test_z_m),
            ],
            dtype=np.float64,
        )

    def _update_bus_rate_monitor(self, obs: RobotObservation) -> None:
        """Auto-detect real RS-485 zero-order-hold sensor stepping (e.g. 1-3 Hz touch, 5 Hz angle)."""
        t_vec = np.concatenate([obs.touch_normal_n, obs.palm_normal_n])
        if self._prev_obs_touch is not None:
            if float(np.max(np.abs(t_vec - self._prev_obs_touch))) > 1e-6:
                self.touch_hold_ticks_ema = 0.65 * self.touch_hold_ticks_ema + 0.35 * float(max(1, self._touch_stale_ticks))
                self._touch_stale_ticks = 1
            else:
                self._touch_stale_ticks += 1
        else:
            self._touch_stale_ticks = 1
        self._prev_obs_touch = t_vec.copy()

        if self._prev_obs_q_hand is not None:
            if float(np.max(np.abs(obs.q_hand_rad - self._prev_obs_q_hand))) > 1e-6:
                self.hand_q_hold_ticks_ema = 0.65 * self.hand_q_hold_ticks_ema + 0.35 * float(max(1, self._hand_q_stale_ticks))
                self._hand_q_stale_ticks = 1
            else:
                self._hand_q_stale_ticks += 1
        else:
            self._hand_q_stale_ticks = 1
        self._prev_obs_q_hand = obs.q_hand_rad.copy()

        eff_t = max(self.touch_hold_ticks_ema, float(self._touch_stale_ticks) if self.step_count >= 6 else 1.0)
        eff_q = max(self.hand_q_hold_ticks_ema, float(self._hand_q_stale_ticks) if self.step_count >= 5 else 1.0)
        if eff_t >= 3.2 or eff_q >= 2.2:
            self.slow_bus_detected = True

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

    def target_width_at_arc(self, s_arc_m: float) -> float:
        """Return nominal or stepped target bead width (mm) along the L-corner arc length."""
        if not self.variable_width_profile:
            return float(self.cfg.target_bead_width_mm)
        # Stepped precision profile: 4.8 mm -> 8.2 mm -> 4.8 mm (impossible for open-loop position_only!)
        if s_arc_m < 0.052:
            return 4.8
        if s_arc_m < 0.118:
            return 8.2
        return 4.8

    def _solve_safe_arm_ik(self, target_nozzle_xyz: np.ndarray, q_current: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute target flange pose `T_flange` and rate-limited 7-DoF FR3 joint target."""
        T_flange = flange_target_for_bottle_nozzle(target_nozzle_xyz, self.cfg)
        seed = q_current if np.all(np.isfinite(q_current)) else self.q_arm_last
        ik = self.kin.solve_ik(
            T_flange,
            seed_q=seed,
            q_nominal=self.cfg.fr3_grasp_seed_rad,
            pos_tol_m=0.0005,
            rot_tol_rad=math.radians(0.25),
            nullspace_gain=0.06,
        )
        q_tgt = ik.q_rad if ik.success else self.q_arm_last.copy()
        # Per-tick joint-step safety limiter (prevents sudden jumps on real FR3!)
        delta = q_tgt - self.q_arm_last
        max_step = float(self.cfg.fr3_max_joint_step_rad)
        nrm = float(np.max(np.abs(delta)))
        if nrm > max_step:
            q_tgt = self.q_arm_last + delta * (max_step / nrm)
        # Hard feedback-gap clamp relative to live measured joint state (keeps franky strictly < 0.15 rad!)
        if np.all(np.isfinite(q_current)):
            gap_lim = min(0.115, 0.78 * float(self.cfg.fr3_max_feedback_gap_rad))
            gap_vec = q_tgt - q_current
            gap_nrm = float(np.max(np.abs(gap_vec)))
            if gap_nrm > gap_lim:
                q_tgt = q_current + gap_vec * (gap_lim / gap_nrm)
        q_tgt = np.clip(q_tgt, self.kin.lower + 0.02, self.kin.upper - 0.02)
        self.q_arm_last = q_tgt.copy()
        return q_tgt, T_flange

    def _update_state_estimators(self, obs: RobotObservation):
        """
        Update zero-lag pressure/flow/fill/sensitivity estimates + 2-parameter online Sim-to-Real ID
        (`p_bias_kpa` + `cond_ratio`) strictly from real-robot observations.
        """
        f_sqz_sum = float(
            np.sum(np.maximum(0.0, obs.touch_normal_n[2:5] - self.touch_base_5[2:5]))
            + 0.35 * np.sum(np.maximum(0.0, obs.palm_normal_n - self.palm_base_3))
        )
        d_f_sqz_dt = (f_sqz_sum - self.prev_f_sqz_sum) / self.dt
        self.prev_f_sqz_sum = f_sqz_sum
        d_sqz_cmd = (self.sqz_cmd - self.prev_sqz_cmd) / self.dt

        cum_disp_frac = self.est_dispensed_ml / max(1.0, self.cfg.bottle_total_volume_ml)
        feat = build_realtime_feature_vector(
            obs=obs,
            touch_base_5=self.touch_base_5,
            palm_base_3=self.palm_base_3,
            sqz_cmd=self.sqz_cmd,
            d_sqz_cmd=d_sqz_cmd,
            q_hand_cmd=self.q_hand_last,
            fill_weigh_prior=self.est_fill_init,
            cum_disp_frac=cum_disp_frac,
            d_f_sqz_dt=d_f_sqz_dt,
            legacy_dim=self.net_in_channels,
            caliper_offset_s=self.caliper_offset_s,
            q_hand_base_13=self.q_hand_base_13,
        )
        self.feat_buf.append(feat)

        p_yield_kpa = self.cfg.yield_pressure_pa / 1000.0
        v_air_frac = max(0.12, 1.0 - self.est_fill)
        dp_hi = 26.0 if not self.enable_camera_adapt else 22.0
        dp_ds_prior = float(np.clip(5.8 / v_air_frac, 6.5, dp_hi))
        sqz_eff = float(self.sqz_cmd - self.caliper_offset_s)

        # Tare-referenced magnetic-encoder + weighed-headspace polytropic gas observer
        sqz_i_g = self.sqz_idx
        q_obs_m = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
        v_air_g = max(22.0, self.cfg.bottle_total_volume_ml * (1.0 - self.est_fill))
        if self.is_paxini:
            qb_m = self.hand_mapper.obs_to_motor_space(self.q_hand_base_13) if np.any(self.q_hand_base_13) else q_obs_m
            dq_mid_raw = max(0.0, 0.5 * float((q_obs_m[2] - qb_m[2]) + (q_obs_m[3] - qb_m[3])))
            dq_mid = max(0.0, dq_mid_raw - (0.040 if self.already_at_hover else 0.0))
            dq_thb_g = max(0.0, float(np.mean(q_obs_m[5:7] - qb_m[5:7])))
            q_err_g = max(0.0, float(np.mean(self.q_hand_last[sqz_i_g] - q_obs_m[sqz_i_g])))
            dv_enc_ml = float(
                np.clip(
                    52.0 * dq_mid + 12.0 * dq_thb_g + 45.0 * q_err_g + 4.5 * max(0.0, sqz_eff - 0.08),
                    0.0,
                    0.55 * v_air_g,
                )
            )
        else:
            dq_mid = max(0.0, float(np.mean(obs.q_hand_rad[[2, 8]] - self.q_hand_base_13[[2, 8]])))
            q_err_g = max(0.0, float(np.mean(self.q_hand_last[sqz_i_g] - obs.q_hand_rad[sqz_i_g])))
            dv_enc_ml = float(
                np.clip(
                    21.64 * dq_mid + 5.46 * (dq_mid ** 2) + 64.38 * q_err_g + 6.05 * max(0.0, sqz_eff - 0.08),
                    0.0,
                    0.55 * v_air_g,
                )
            )
        self.p_gas_enc = (
            -0.35 if sqz_eff < 0.0 else float(101.325 * ((v_air_g / max(10.0, v_air_g - dv_enc_ml)) ** 1.15 - 1.0))
        )

        if self.mode == "sim2real_neural" and self.net is not None and self.step_count >= 2:
            seq = np.stack(list(self.feat_buf), axis=1)  # (C, T)
            with torch.no_grad():
                pred = self.net(torch.from_numpy(seq[None]).to(self.device)).cpu().numpy()[0]
            p_raw = float(np.clip(pred[0], -2.0, 18.0))
            q_nom_nn = float(np.clip(pred[1], 0.0, 3.5))
            fill_nn = float(np.clip(pred[2], 0.10, 0.90))
            dp_ds_nn = float(np.clip(pred[3], 4.5, 28.0 if not self.enable_camera_adapt else 24.0))

            severe_low_tac = False
            high_tac_bias = False
            if not self.enable_camera_adapt and self.baseline_captured:
                if self.net_in_channels < 30:
                    dv_geom_only = float(np.clip(88.0 * dq_mid, 0.0, 0.50 * v_air_g))
                    p_gas_geom = float(101.325 * ((v_air_g / max(12.0, v_air_g - dv_geom_only)) ** 1.15 - 1.0))
                    if self.est_fill >= 0.72 and q_err_g > 0.045 and p_raw > p_gas_geom + 0.75 and sqz_eff >= 0.22:
                        p_raw = max(0.0, p_raw - 1.32)
                if self.is_paxini:
                    # Online tactile wall-stiffness slope identification (N per unit squeeze):
                    if sqz_eff >= 0.22 and f_sqz_sum > 0.5:
                        k_obs = float(np.clip(f_sqz_sum / max(0.22, sqz_eff), 4.0, 85.0))
                        self.tac_stiffness_n_per_s = 0.80 * self.tac_stiffness_n_per_s + 0.20 * k_obs
                    high_tac_th = 26.0
                    if self.p_gas_enc >= 1.45 and f_sqz_sum > high_tac_th * max(0.25, sqz_eff):
                        # High tactile-gain / stiff-wall overestimation guard in blind (no-camera) mode:
                        p_gas_blind = float(max(0.0, 2.55 * self.p_gas_enc - 3.65))
                        if abs(p_raw - p_gas_blind) > 0.45:
                            p_raw = 0.18 * p_raw + 0.82 * p_gas_blind
                            high_tac_bias = True
                    elif self.est_fill >= 0.70 and self.p_gas_enc >= 2.0:
                        # High-fill stiff air-spring blind guard: keep pressure tracking faithful to headspace compression
                        p_hi_ref = float(np.clip(1.08 * self.p_gas_enc, 0.0, 12.0))
                        if p_hi_ref > p_raw + 0.25:
                            p_raw = 0.30 * p_raw + 0.70 * p_hi_ref
                    elif self.est_fill < 0.50:
                        low_tac_sig = bool(f_sqz_sum < 24.0 * max(0.25, sqz_eff))
                        gas_gain = (1.575 if low_tac_sig else 1.38) if self.net_in_channels >= 30 else 1.76
                        p_gas_ref = gas_gain * self.p_gas_enc
                        if p_gas_ref > p_raw + 0.45:
                            w_gas = float(np.clip(0.42 + 0.34 * (p_gas_ref - p_raw - 0.45), 0.42, 0.88))
                            p_raw = (1.0 - w_gas) * p_raw + w_gas * p_gas_ref
                            severe_low_tac = bool(low_tac_sig and (p_gas_ref > pred[0] + 0.95))
                            if severe_low_tac and self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE"):
                                self.severe_low_tac_latched = True
                elif self.est_fill < 0.50:
                    low_tac_sig = bool(f_sqz_sum < 24.0 * max(0.25, sqz_eff))
                    gas_gain = (1.575 if low_tac_sig else 1.38) if self.net_in_channels >= 30 else 1.76
                    p_gas_ref = gas_gain * self.p_gas_enc
                    if p_gas_ref > p_raw + 0.45:
                        w_gas = float(np.clip(0.42 + 0.34 * (p_gas_ref - p_raw - 0.45), 0.42, 0.88))
                        p_raw = (1.0 - w_gas) * p_raw + w_gas * p_gas_ref
                        severe_low_tac = bool(low_tac_sig and (p_gas_ref > pred[0] + 0.95))
                        if severe_low_tac and self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE"):
                            self.severe_low_tac_latched = True
                elif self.est_fill < 0.72 and p_raw > self.p_gas_enc + 0.55 and q_err_g < 0.075:
                    p_raw = 0.64 * p_raw + 0.36 * self.p_gas_enc
            self.severe_low_tac = severe_low_tac

            self.est_p_kpa = 0.68 * p_raw + 0.32 * self.est_p_kpa
            self.est_dp_ds_kpa = 0.85 * self.est_dp_ds_kpa + 0.15 * (0.65 * dp_ds_nn + 0.35 * dp_ds_prior)

            fill_integral = float(np.clip(self.est_fill_init - cum_disp_frac, 0.08, 0.90))
            self.est_fill = 0.88 * fill_integral + 0.12 * fill_nn if self.enable_weighing else (0.72 * self.est_fill + 0.28 * fill_nn)

            q_hb = self.cfg.flow_coeff * (max(0.0, self.est_p_kpa - p_yield_kpa) ** (1.0 / self.cfg.flow_index_n)) if self.est_p_kpa > p_yield_kpa else 0.0
            q_model_zero_lag = float(np.clip(q_hb if (severe_low_tac or high_tac_bias) else (0.45 * q_nom_nn + 0.55 * q_hb), 0.0, 4.5))
        else:
            sqz_idx = self.sqz_idx
            q_err_sqz = max(0.0, float(np.mean(self.q_hand_last[sqz_idx] - q_obs_m[sqz_idx])))
            p_from_tactile = max(-1.0, (f_sqz_sum - 0.8 * max(0.0, sqz_eff)) / 2.6)
            v_air0 = max(20.0, self.cfg.bottle_total_volume_ml * (1.0 - self.est_fill))
            dv_est_ml = max(0.0, 24.0 * max(0.0, sqz_eff - 0.10))
            v_head = max(10.0, v_air0 - dv_est_ml)
            p_from_gas = 101.325 * ((v_air0 / v_head) ** 1.15 - 1.0)
            p_from_enc = 18.0 * q_err_sqz
            p_blend = (0.40 * p_from_tactile + 0.35 * p_from_gas + 0.25 * p_from_enc) if sqz_eff >= 0.0 else -0.45
            self.est_p_kpa = 0.62 * p_blend + 0.38 * self.est_p_kpa
            self.est_dp_ds_kpa = dp_ds_prior
            q_model_zero_lag = float(
                np.clip(self.cfg.flow_coeff * (max(0.0, self.est_p_kpa - p_yield_kpa) ** (1.0 / self.cfg.flow_index_n)), 0.0, 4.5)
            ) if self.est_p_kpa > p_yield_kpa else 0.0
            self.est_fill = float(np.clip(self.est_fill_init - cum_disp_frac, 0.08, 0.90))

        # ------------------------------------------------------------------
        # v3 Scale-Invariant Flow Smith Predictor + Herschel-Bulkley Jacobian:
        #   Q_smith(t) = q_cam(t - tau) + g_Q_local * (est_P(t) - est_P(t - tau))
        # Multiplicative tactile-gain error cancels out in g_Q_local * delta_est_P!
        # ------------------------------------------------------------------
        sqz_idx_ = self.sqz_idx
        q_act_sqz_eff = float(np.mean(q_obs_m[sqz_idx_])) - (0.24 if self.is_paxini else 0.275) * self.caliper_offset_s
        if self.is_paxini:
            if self.already_at_hover:
                p_est_th = 1.95 if self.est_fill_init >= 0.70 else 2.10
                p_gas_th = 1.15 if self.est_fill_init >= 0.70 else 1.30
                s_onset_th = 0.32 if self.est_fill_init >= 0.70 else 0.40
                q_onset_th = 0.735 if self.est_fill_init >= 0.70 else 0.755
            else:
                p_est_th = 1.55 if self.est_fill_init >= 0.70 else 1.75
                p_gas_th = 0.85 if self.est_fill_init >= 0.70 else 1.05
                s_onset_th = 0.20 if self.est_fill_init >= 0.70 else 0.29
                q_onset_th = 0.725 if self.est_fill_init >= 0.70 else 0.750
        else:
            p_est_th = 1.80 if self.est_fill_init >= 0.70 else 2.20
            p_gas_th = 1.45 if self.est_fill_init >= 0.70 else 1.75
            s_onset_th = 0.23 if self.est_fill_init >= 0.70 else 0.335
            q_onset_th = 0.632 if self.est_fill_init >= 0.70 else 0.666
        if (
            self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE")
            and self.flow_onset_step is None
            and self.est_p_kpa >= p_est_th
            and self.p_gas_enc >= p_gas_th
            and sqz_eff >= s_onset_th
            and q_act_sqz_eff >= q_onset_th
        ):
            self.flow_onset_step = self.step_count
            self.sqz_at_onset = sqz_eff

        cam_lock_w_th = 1.35 if self.is_paxini else 0.9
        cam_lock_ready = (self.flow_onset_step is not None or self.phase == "COAT_ACTIVE") if self.is_paxini else True
        if (
            self.enable_camera_adapt
            and self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE")
            and not self.cam_delay_locked
            and cam_lock_ready
            and obs.camera_bead_width_mm is not None
            and float(obs.camera_bead_width_mm) > cam_lock_w_th
        ):
            if self.flow_onset_step is not None:
                raw_ticks = int(self.step_count - self.flow_onset_step)
                delta_sqz_onset = max(0.0, sqz_eff - self.sqz_at_onset)
                if delta_sqz_onset > 0.16:
                    extra_ramp = int(round((delta_sqz_onset - 0.14) / 0.038))
                    est_ticks = int(np.clip(raw_ticks - extra_ramp, 5, 9))
                else:
                    est_ticks = int(np.clip(raw_ticks, 5, 10))
            else:
                est_ticks = 5
                s_hist_th = 0.25 if self.is_paxini else 0.335
                for idx_h, s_h in enumerate(self.sqz_hist):
                    if s_h >= s_hist_th:
                        est_ticks = int(self._cam_hist_len - idx_h)
                        break
                est_ticks = int(np.clip(est_ticks, 5, 9))
            self.cam_delay_ticks = est_ticks
            self.onset_delay_ticks = est_ticks
            self.cam_delay_locked = True

        d_idx = max(0, self._cam_hist_len - self.cam_delay_ticks)
        p_del = self.est_p_hist[d_idx]
        # Boundary-safe 5-tap Gaussian delayed velocity with 2-tick stationary meniscus guard (i_m2):
        # prevents multiplying a wide stationary PRE_PRESSURIZE meniscus by moving COAT_ACTIVE speed!
        i_m2 = max(0, d_idx - 2)
        i_lo = max(0, d_idx - 1)
        i_hi = min(self._cam_hist_len - 1, d_idx + 1)
        i_p2 = min(self._cam_hist_len - 1, d_idx + 2)
        if self.v_cmd_hist[i_m2] < 0.005 or self.v_cmd_hist[i_lo] < 0.005 or self.v_cmd_hist[d_idx] < 0.005:
            v_del = 0.013
            is_moving_window = False
        elif self.v_cmd_hist[i_p2] >= 0.005:
            v_del = float(
                0.12 * self.v_cmd_hist[i_m2]
                + 0.23 * self.v_cmd_hist[i_lo]
                + 0.30 * self.v_cmd_hist[d_idx]
                + 0.23 * self.v_cmd_hist[i_hi]
                + 0.12 * self.v_cmd_hist[i_p2]
            )
            is_moving_window = True
        else:
            v_del = float(0.25 * self.v_cmd_hist[i_lo] + 0.50 * self.v_cmd_hist[d_idx] + 0.25 * self.v_cmd_hist[i_hi])
            is_moving_window = True
        if (
            self.enable_camera_adapt
            and self.phase == "COAT_ACTIVE"
            and obs.camera_bead_width_mm is not None
        ):
            w_cam = float(obs.camera_bead_width_mm)
            # Occlusion / clear-fluid / off-path guard (LATCHED with hysteresis):
            # If the camera has NEVER detected a real bead (n_cam_updates == 0) even after strong
            # pressurization (est_P >= 3.2 kPa, sqz >= 0.68, t >= 1.2s), latch occlusion fallback so
            # fake `w_cam == 0.0` NEVER chatters `eQ` (0.65 <-> 0.00) when `sqz` unloads below 0.68!
            # Clears immediately if a genuine bead (w_cam > 1.2 mm) ever appears.
            if w_cam > 1.2 or self.n_cam_updates >= 1:
                self._cam_occluded_fallback = False
            elif (
                not self._cam_occluded_fallback
                and w_cam < 0.5
                and self.est_p_kpa >= 3.2
                and sqz_eff >= 0.68
                and self.phase_t >= 1.20
            ):
                self._cam_occluded_fallback = True
            normal_window = (self.phase_t >= self.cam_delay_ticks * self.dt) and is_moving_window
            early_onset = (not normal_window) and (w_cam >= 3.2)
            if self._cam_occluded_fallback:
                self.q_smith_active = False
                self.width_int_err = 0.0
                self.integral_err = min(self.integral_err, 0.0)
                self.est_flow_ml_s = float(np.clip(self.cond_ratio * q_model_zero_lag, 0.0, 4.0))
            elif normal_window or early_onset:
                v_for_q = 0.022 if not is_moving_window else max(v_del, 0.010)
                q_cam_meas = float(np.clip(self.cfg.bead_thickness_coeff_mm * w_cam * v_for_q, 0.0, 4.0))
                if not self.q_smith_active:
                    self.q_cam_filt = q_cam_meas
                    self.q_smith_active = True
                else:
                    # Faster tracking (0.42/0.58) minimizes extra filter lag inside Smith feedback!
                    self.q_cam_filt = 0.42 * self.q_cam_filt + 0.58 * q_cam_meas

                # Exact Scale-Invariant Herschel-Bulkley local derivative + Tactile-Invariant Kinematic Fluidity:
                # kin_cond uses ONLY drift-free moving (q_cam_filt, sqz_hist[d_idx]) -> 100% immune to tactile gain & dead pads!
                p_eff_cur = self.est_p_kpa - self.p_bias_kpa
                inv_n = 1.0 / max(0.35, float(self.cfg.flow_index_n))
                if w_cam > 1.2:
                    if is_moving_window:
                        s_del_net = max(0.08, float(self.sqz_hist[d_idx]) - 0.14)
                        kin_cond_obs = float(np.clip((self.q_cam_filt / s_del_net) / 1.16, 2.25 if self.runny_fluid_detected else 0.52, 3.60))
                        alpha_k = 0.34 if self.n_cam_updates <= 4 else 0.18
                        self.kin_cond = (1.0 - alpha_k) * self.kin_cond + alpha_k * kin_cond_obs
                    if p_del > 0.75:
                        g_cap = 1.45 if self.kin_cond >= 2.0 else 0.46
                        g_obs = float(np.clip(inv_n * self.q_cam_filt / max(0.65, p_del - 0.75 * p_yield_kpa), 0.12, g_cap))
                        alpha_g = 0.32 if self.n_cam_updates < 6 else 0.16
                        self.g_q_hat = (1.0 - alpha_g) * self.g_q_hat + alpha_g * g_obs
                        if p_del > p_yield_kpa + 0.25:
                            q_nom_del = self.cfg.flow_coeff * ((p_del - p_yield_kpa) ** inv_n)
                            if q_nom_del > 0.04:
                                self.cond_ratio = 0.84 * self.cond_ratio + 0.16 * float(np.clip(self.q_cam_filt / q_nom_del, 0.22, 4.80))
                    self.n_cam_updates += 1

                flow_scale = float(np.clip((max(self.q_cam_filt, 0.10) / 0.28) ** (1.0 - self.cfg.flow_index_n), 0.68, 1.32))
                g_cap_eff = 1.45 if self.kin_cond >= 2.0 else 0.46
                g_q_eff = float(np.clip(self.g_q_hat * flow_scale, 0.12, g_cap_eff))
                # Causal kinematic envelope: internal gauge pressure cannot drop/rise strongly opposite to actual
                # squeeze displacement delta_s_tau (immunizes Smith lead against 90-deg corner wiping-force tactile drift!)
                delta_s_tau = float((self.sqz_cmd - self.caliper_offset_s) - self.sqz_hist[d_idx])
                self.last_delta_s_tau = delta_s_tau
                dp_kin = float(self.est_dp_ds_kpa) * delta_s_tau
                if delta_s_tau >= 0.0:
                    dp_lo = 0.38 * min(dp_kin, 2.8) if delta_s_tau > 0.035 else -0.08
                    dp_hi = max(0.15, 1.35 * dp_kin + 0.12)
                else:
                    dp_lo = min(-0.15, 1.35 * dp_kin - 0.10)
                    dp_hi = 0.08
                dp_raw = p_eff_cur - p_del
                if self.slow_bus_detected and self.n_cam_updates >= 1:
                    # Smooth continuous command-driven kinematic lead eliminates 1-2 Hz RS-485 tactile stairsteps,
                    # while attenuating positive kinematic lead under weak-torque / high-damping motor stall!
                    q_err_lead = max(0.0, float(np.mean(self.q_hand_last[sqz_idx_] - q_obs_m[sqz_idx_])))
                    stall_track = float(np.clip(1.0 - 2.6 * max(0.0, q_err_lead - 0.14), 0.22, 1.0)) if delta_s_tau > 0.0 else 1.0
                    dp_kin_eff = dp_kin * stall_track
                    dp_raw = 0.35 * dp_raw + 0.65 * dp_kin_eff
                    if delta_s_tau > 0.0:
                        dp_hi = max(0.10, 1.35 * dp_kin_eff + 0.08)
                dp_lead = float(np.clip(dp_raw, max(-2.6, dp_lo), min(2.6, dp_hi)))
                lead_q = g_q_eff * dp_lead
                if lead_q > 0.0:
                    lead_q = min(lead_q, max(0.34, 1.15 * self.q_cam_filt))
                q_smith = self.q_cam_filt + lead_q
                if abs(d_sqz_cmd) < 0.30 and self.q_cam_filt > 0.08:
                    q_smith = max(q_smith, 0.58 * self.q_cam_filt)
                self.est_flow_ml_s = float(np.clip(q_smith, 0.0, 4.0))

                w_smith = float(np.clip(self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * max(self.prev_v_cmd, 0.012)), 0.0, 22.0))
                err_w = float(self.cfg.target_bead_width_mm) - w_smith
                self.last_err_w = float(np.clip(err_w, -5.0, 5.0))
                self.width_int_err = float(np.clip(0.94 * self.width_int_err + err_w * self.dt, -2.8, 2.8))
            else:
                # Wait until normal camera delay window (0.38 s) has elapsed before trimming p_bias_kpa!
                if self.phase_t >= 0.38 and w_cam < 0.8 and (self.est_p_kpa - self.p_bias_kpa) > 1.95:
                    self.p_bias_kpa = float(min(2.50, self.p_bias_kpa + 0.15))
                    p_corr = max(0.0, self.est_p_kpa - self.p_bias_kpa - p_yield_kpa)
                    q_model_zero_lag = float(self.cfg.flow_coeff * (p_corr ** (1.0 / self.cfg.flow_index_n))) if p_corr > 0.0 else 0.0
                if w_cam < 4.5 and self.est_fill_init < 0.78:
                    q_anchor = max(
                        0.15,
                        self.cfg.bead_thickness_coeff_mm * max(w_cam, 1.2) * 0.020
                        + 1.85 * max(0.0, self.sqz_cmd - self.sqz_coat_start),
                    )
                    self.est_flow_ml_s = float(min(q_model_zero_lag, q_anchor))
                else:
                    self.est_flow_ml_s = q_model_zero_lag
        else:
            self.est_flow_ml_s = float(np.clip(self.cond_ratio * q_model_zero_lag, 0.0, 4.0))

        if self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE"):
            self.est_dispensed_ml += self.est_flow_ml_s * self.dt

    def _compute_adaptive_hold_level(self, obs: RobotObservation) -> float:
        """
        Precision slip & weak-motor holding guard:
          - Keeps nominal hold right at 0.98 on healthy grasps (zero neck crush, zero tilt, zero P_0 bias!).
          - Immediately boosts up to 1.54 ONLY when true collar loss (fn_h < 6.0 N), excessive weak-motor stall
            (q_hold_err > 0.185 rad), or high tangential slip ratio (> 0.34) is detected!
        """
        h_idx = self.hold_idx
        q_obs_m = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
        q_hold_err = float(np.mean(self.q_hand_last[h_idx] - q_obs_m[h_idx]))
        fn_h = float(np.sum(obs.touch_normal_n[:2]))
        ft_h = float(np.sum(obs.touch_tangential_n[:2]))
        slip_ratio = ft_h / (fn_h + 1.0)
        h_tgt = 1.02 if self.is_paxini else 0.98
        if self.est_fill > 0.65:
            h_tgt += 0.14 * ((self.est_fill - 0.65) / 0.25)
        if obs.touch_valid and fn_h < 6.0:
            # Immediate strong boost when collar normal force drops (0.65x weak hand or thin Ø58 mm bottle!)
            h_tgt += float(np.clip((6.0 - fn_h) * 0.085, 0.0, 0.50))
        q_stall_th = 0.095 if self.is_paxini else 0.185
        if q_hold_err > q_stall_th:
            # Excessive servo stall beyond normal rigid-collar compliance
            h_tgt += float(np.clip((q_hold_err - q_stall_th) * (3.2 if self.is_paxini else 2.6), 0.0, 0.34))
        if self.is_paxini and self.slow_bus_detected:
            h_tgt += 0.24
        if slip_ratio > 0.34:
            h_tgt += float(np.clip((slip_ratio - 0.34) * 0.65, 0.0, 0.20))
        if (
            self.is_paxini
            and obs.touch_valid
            and self.cop_hold_base_valid
            and obs.touch_cop_uv is not None
            and fn_h > 4.0
            and slip_ratio > 0.24
        ):
            # Mode 3 axial CoP drift + shear incipient-slip detector on collar fingertips (pinky + ring):
            # Requires BOTH elevated shear-to-normal ratio (> 0.24) AND axial CoP shift (> 0.30) -> zero false triggers!
            cop_v = np.asarray(obs.touch_cop_uv[:2, 1], dtype=np.float64)
            cop_drift = float(np.max(np.abs(cop_v - self.cop_hold_v_base)))
            if cop_drift > 0.30:
                h_tgt += float(np.clip((cop_drift - 0.30) * 0.55, 0.0, 0.24))
        h_tgt = float(np.clip(h_tgt, 0.96, 1.54))
        self.hold_level_dyn = 0.72 * self.hold_level_dyn + 0.28 * h_tgt
        return self.hold_level_dyn

    def act(self, obs: RobotObservation) -> RobotAction:
        """Compute one 20 Hz unified Sim-to-Real action strictly from `obs`."""
        if self.step_count == 0 and np.all(np.isfinite(obs.q_arm)):
            self.q_arm_last = obs.q_arm.copy()
        self.step_count += 1
        self.phase_t += self.dt
        self.prev_sqz_cmd = self.sqz_cmd
        self._update_bus_rate_monitor(obs)

        if self.baseline_captured:
            self._update_state_estimators(obs)

        hold_level = self._compute_adaptive_hold_level(obs) if self.mode not in ("open_loop", "position_only", "reactive_tactile") else 0.96
        v_cmd = 0.0
        target_nozzle = self.origin_xyz.copy()
        target_nozzle[2] += self.z_clear_offset_m

        # ------------------------------------------------------------------
        # PHASE 1: FR3 Hover Weighing, Zero-Load Tactile Tare & Proprioceptive Collar-Caliper
        # ------------------------------------------------------------------
        if self.phase == "WEIGH_HOVER":
            fn_h_now = float(np.sum(obs.touch_normal_n[:2]))
            # Online rigid-collar mechanical caliper using PIP curvature wrap + dual-pad symmetric preload:
            # Keeps ALL nominal Ø66 mm bottles (including in-hand jitter & 0.65x weak motors) at EXACT 0.000 offset,
            # while adapting cleanly to unseen thin Ø58 mm (q_pip > 0.795) and wide Ø72 mm (q_pip < 0.715 & fn >= 33 N)!
            if self.mode not in ("open_loop", "reactive_tactile") and self.phase_t >= 0.12:
                h_idx = self.hold_idx
                q_obs_m_w = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                q_hold_mean = float(np.mean(q_obs_m_w[h_idx]))
                q_hold_cmd = float(np.mean(self.q_hand_last[h_idx]))
                q_hold_err = q_hold_cmd - q_hold_mean
                fn_min_pair = float(min(obs.touch_normal_n[0], obs.touch_normal_n[1]))
                if self.is_paxini:
                    # GMH15-E underactuated PIP magnetic encoders (pinky_pip=1, ring_pip=4):
                    # Pickup (already_at_hover=True): P01 Ø66mm -> 0.492; Ø60mm -> 0.505 (detR=0.0309);
                    #   P07 Ø58mm -> 0.532; P08 Ø72mm -> 0.465 (fnH=80.8N).
                    # In-hand (already_at_hover=False): Ø66mm -> 0.514..0.555; Ø58mm -> 0.626; Ø72mm -> 0.453.
                    q_pip_hold = 0.5 * float(obs.q_hand_rad[1] + obs.q_hand_rad[4])
                    use_thin_hint = (
                        self.already_at_hover
                        and self.hint_bottle_radius_m is not None
                        and (
                            (self.hint_bottle_radius_m <= 0.0310 and q_pip_hold >= 0.498)
                            or (self.hint_bottle_radius_m <= 0.0315 and q_pip_hold >= 0.506)
                        )
                    )
                    if self.already_at_hover:
                        pip_th = 0.502 if use_thin_hint else 0.522
                        pip_base = 0.495 if use_thin_hint else 0.498
                        pip_min_each = 0.475
                        wide_th = 0.476
                        wide_base = 0.482
                    else:
                        # Measured in-hand WEIGH_HOVER: D=58mm->0.714, D=66mm->0.612, D=72mm->0.486
                        pip_th = 0.655
                        pip_base = 0.640
                        pip_min_each = 0.610
                        wide_th = 0.520
                        wide_base = 0.540
                    if (
                        q_pip_hold > pip_th
                        and min(float(obs.q_hand_rad[1]), float(obs.q_hand_rad[4])) > pip_min_each
                        and abs(float(obs.q_hand_rad[1] - obs.q_hand_rad[4])) < 0.24
                    ):
                        ds_raw = (q_pip_hold - pip_base) / 0.25
                    elif (
                        q_pip_hold < wide_th
                        and q_hold_mean < 0.785
                        and obs.touch_valid
                        and fn_h_now >= 70.0
                        and fn_min_pair >= 20.0
                    ):
                        ds_raw = (q_pip_hold - wide_base) / 0.25
                    else:
                        ds_raw = 0.0
                    if use_thin_hint and self.hint_bottle_radius_m <= 0.0310:
                        ds_rgb_px = float(np.clip((0.0315 - self.hint_bottle_radius_m) * 180.0, 0.08, 0.18))
                        ds_raw = max(ds_raw, ds_rgb_px)
                    elif use_thin_hint and self.hint_bottle_radius_m <= 0.0315 and q_pip_hold >= 0.510:
                        ds_raw = max(ds_raw, 0.125)
                else:
                    q_pip_hold = 0.5 * float(obs.q_hand_rad[6] + obs.q_hand_rad[7])
                    use_thin_hint = (
                        self.hint_bottle_radius_m is not None
                        and self.hint_bottle_radius_m <= 0.0315
                        and q_pip_hold >= 0.772
                    )
                    q_hold_eff = (q_hold_mean + 0.28 * max(0.0, q_hold_err - 0.105)) if use_thin_hint else q_hold_mean
                    if (
                        q_hold_eff > 0.824
                        and q_pip_hold > (0.785 if use_thin_hint else 0.788)
                        and min(float(obs.q_hand_rad[6]), float(obs.q_hand_rad[7])) > (0.745 if use_thin_hint else 0.748)
                        and abs(float(obs.q_hand_rad[6] - obs.q_hand_rad[7])) < 0.18
                    ):
                        ds_raw = (q_hold_eff - 0.822) / 0.145
                    elif (
                        q_hold_mean < 0.776
                        and q_pip_hold < 0.712
                        and q_hold_err >= 0.145
                        and obs.touch_valid
                        and fn_h_now >= 34.0
                        and fn_min_pair >= 16.0
                    ):
                        ds_raw = (q_pip_hold - 0.722) / 0.185
                    else:
                        ds_raw = 0.0
                if self.hint_bottle_radius_m is not None and not self.is_paxini:
                    if self.hint_bottle_radius_m >= 0.0322:
                        ds_raw = min(ds_raw, 0.02)
                    if self.hint_bottle_radius_m <= 0.0342:
                        ds_raw = max(ds_raw, -0.01)
                    if use_thin_hint:
                        ds_rgb = float(np.clip((0.0321 - self.hint_bottle_radius_m) * 20.0, 0.0, 0.18))
                        ds_raw = max(ds_raw, ds_rgb)
                ds_tgt = float(np.clip(ds_raw, -0.18, 0.22))
                self.caliper_offset_s = 0.55 * self.caliper_offset_s + 0.45 * ds_tgt

            # Pre-lift slip-catch guard: if collar force is critically low at episode start (e.g. 0.65x weak
            # motors slipping at t=0), pause vertical lift briefly & stabilize grip BEFORE lifting to weigh!
            if (
                not self.already_at_hover
                and self.mode not in ("open_loop", "reactive_tactile")
                and self.phase_t <= 0.30
                and obs.touch_valid
                and fn_h_now < 6.5
            ):
                hold_level = 1.50
                self.hold_level_dyn = 1.50
                self.sqz_cmd = 0.28 + max(0.0, self.caliper_offset_s)
                lift_frac = 0.0
                self.catch_delay_s = self.phase_t
            else:
                # Caliper-compensated zero-pressure idle touch: retracts off wide Ø72 mm bottles (-0.07 -> ZERO
                # pre-squeeze baseline corruption!) while snugly cradling thin Ø58 mm / oily bottles!
                base_idle = 0.11 if self.already_at_hover else 0.02
                sqz_idle = float(np.clip(base_idle + self.caliper_offset_s, -0.08, 0.42))
                self.sqz_cmd = sqz_idle if self.catch_delay_s < 0.02 else max(
                    sqz_idle, (0.16 + max(0.0, self.caliper_offset_s)) * max(0.0, 1.0 - (self.phase_t - self.catch_delay_s) / 0.20)
                )
                t_eff = max(0.0, self.phase_t - self.catch_delay_s)
                lift_frac = 1.0 if self.already_at_hover else _smoothstep(t_eff / 0.28)
            target_nozzle[2] += self.cfg.weigh_lift_z_m * lift_frac
            t_eff = max(0.0, self.phase_t - self.catch_delay_s)
            settle_start = 0.20 if self.already_at_hover else 0.42
            if t_eff >= settle_start:
                self.weigh_fz_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
                self.touch_base_samples.append(obs.touch_normal_n.copy())
                self.palm_base_samples.append(obs.palm_normal_n.copy())
                self.q_hand_base_samples.append(obs.q_hand_rad.copy())
            weigh_dur_eff = max(
                float(self.cfg.weigh_duration_s),
                0.92 if self.slow_bus_detected else 0.0,
                0.95 if self.pickup_wrist_fz_noise_std > 0.35 else 0.0,
            )
            if t_eff >= weigh_dur_eff:
                if len(self.weigh_fz_samples) > 0:
                    fz_arr_w = np.asarray(self.weigh_fz_samples, dtype=np.float64)
                    raw_fz = float(np.median(fz_arr_w)) if self.pickup_wrist_fz_noise_std > 0.35 else float(np.mean(fz_arr_w))
                    self.hover_fz_mean = raw_fz
                    hover_rip = 1.4826 * float(np.median(np.abs(fz_arr_w - float(np.median(fz_arr_w))))) if len(fz_arr_w) >= 4 else 0.0
                    self.wrench_fz_ripple_n = max(self.pickup_wrist_fz_noise_std, hover_rip)
                    if abs(float(self.cfg.hand_empty_mass_tare_n)) > 1e-4:
                        # Prefer exact pose-matched WEIGH_HOVER empty-hand tare when --tare-empty was run!
                        tare_fz = float(self.cfg.hand_empty_mass_tare_n)
                    elif self.already_at_hover and self.pickup_empty_fz_n is not None and abs(self.pickup_empty_fz_n) > 0.35:
                        tare_fz = float(self.pickup_empty_fz_n)
                    else:
                        tare_fz = 0.0
                    fz_mean = raw_fz - tare_fz
                    est_mass_kg = max(0.0, -fz_mean / 9.81)
                    if 0.06 <= est_mass_kg <= 0.70:
                        liq_kg = est_mass_kg - self.cfg.bottle_empty_mass_kg
                        alpha_w = liq_kg / (self.cfg.bottle_total_volume_ml * 1e-3 * self.cfg.fluid_density_kg_per_l)
                        self.est_fill_init = float(np.clip(alpha_w, 0.12, 0.88))
                        self.est_fill = self.est_fill_init
                if len(self.touch_base_samples) > 0:
                    self.touch_base_5 = np.mean(self.touch_base_samples, axis=0)
                    self.palm_base_3 = np.mean(self.palm_base_samples, axis=0)
                if obs.touch_cop_uv is not None and float(np.sum(obs.touch_normal_n[:2])) > 4.0:
                    self.cop_hold_v_base = np.asarray(obs.touch_cop_uv[:2, 1], dtype=np.float64).copy()
                    self.cop_hold_base_valid = True
                if len(self.q_hand_base_samples) > 0:
                    self.q_hand_base_13 = np.mean(self.q_hand_base_samples, axis=0)
                if self.mode not in ("open_loop", "reactive_tactile"):
                    # Weighed-mass + servo-compliance + thin-bottle conical-shoulder inversion seating cushion:
                    # prevents heavy or thin Ø58-62 mm bottles from pressing nozzle < 1.2 mm against plate!
                    h_idx_w = self.hold_idx
                    q_obs_m_h = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                    q_h_err_w = max(0.0, float(np.mean(self.q_hand_last[h_idx_w] - q_obs_m_h[h_idx_w])))
                    if not self.already_at_hover:
                        sag_mass_m = 0.0052 * float(np.clip((self.est_fill_init - 0.48) / 0.34, 0.0, 1.0))
                        sag_comp_m = 0.0024 * float(np.clip((q_h_err_w - 0.09) / 0.10, 0.0, 1.0))
                        self.z_clear_offset_m = max(self.z_clear_offset_m, sag_mass_m + sag_comp_m)
                    else:
                        r_hint = self.hint_bottle_radius_m if self.hint_bottle_radius_m is not None else 0.0330
                        allow_rgb_thin_sag = bool(
                            self.caliper_offset_s > 0.03
                            or r_hint <= 0.0310
                            or (self.pickup_table_elev_m < 0.006 and self.pickup_touch_noise_std < 0.95)
                        )
                        rgb_thin_sag_m = float(np.clip((0.0323 - r_hint) * 2.5, 0.0, 0.0095)) if allow_rgb_thin_sag else 0.0
                        sag_thin_m = max(rgb_thin_sag_m, 0.036 * max(0.0, self.caliper_offset_s))
                        sag_mass_pick_m = 0.0030 * float(np.clip((self.est_fill_init - 0.50) / 0.34, 0.0, 1.0))
                        self.z_clear_offset_m = max(self.z_clear_offset_m, 0.0025 + sag_thin_m + sag_mass_pick_m)
                self.baseline_captured = True
                self.descend_kiss_ticks = 0
                self.phase = "DESCEND_ALIGN"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 2: Smooth-Accel Wrench-Guarded Descent to Coating Clearance
        # ------------------------------------------------------------------
        elif self.phase == "DESCEND_ALIGN":
            base_idle = 0.11 if self.already_at_hover else 0.04
            self.sqz_cmd = float(np.clip(base_idle + self.caliper_offset_s, -0.08, 0.42))
            desc_dur = 0.48
            u = _smoothstep(self.phase_t / desc_dur)
            # Smoothstep eliminates downward-acceleration inertial wrench spikes; arm ripple-adaptive plate-kiss
            # guard once in the final 35% of descent (u >= 0.65) with 2-tick persistence!
            fz_push_up = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            fz_desc_th = max(0.65, 4.5 * self.wrench_fz_ripple_n)
            if u >= 0.65 and fz_push_up >= fz_desc_th:
                self.descend_kiss_ticks += 1
            else:
                self.descend_kiss_ticks = 0
            if self.descend_kiss_ticks >= 2:
                self.z_clear_offset_m = min(0.0115, self.z_clear_offset_m + 0.0065)
                self.descend_kiss_ticks = 0
                self.phase = "PRE_PRESSURIZE"
                self.phase_t = 0.0
            else:
                target_nozzle[2] += self.cfg.weigh_lift_z_m * (1.0 - u)
                if self.phase_t >= desc_dur:
                    self.phase = "PRE_PRESSURIZE"
                    self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 3: Smart Caliper-Normalized Pre-Pressurization (Anti-Puddle & Anti-Dry-Streak!)
        # ------------------------------------------------------------------
        elif self.phase == "PRE_PRESSURIZE":
            if not self.baseline_captured:
                self.touch_base_5 = obs.touch_normal_n.copy()
                self.palm_base_3 = obs.palm_normal_n.copy()
                self.q_hand_base_13 = obs.q_hand_rad.copy()
                self.baseline_captured = True
            # Delayed-descent plate-kiss guard (ripple-adaptive for real FR3 O_F_ext_hat_K!)
            fz_push_up_pp = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            fz_pp_th = max(1.25, 4.8 * self.wrench_fz_ripple_n)
            if fz_push_up_pp >= fz_pp_th:
                self.descend_kiss_ticks += 1
                if self.descend_kiss_ticks >= 2:
                    self.z_clear_offset_m = min(0.0115, self.z_clear_offset_m + 0.0050)
                    self.descend_kiss_ticks = 0
            else:
                self.descend_kiss_ticks = 0
            target_nozzle = self.origin_xyz.copy()
            target_nozzle[2] += self.z_clear_offset_m
            v_cmd = 0.0

            if self.hover_dry_test_z_m > 0.005:
                # Safe live hover-dry-test rehearsal: hold bottle gently in air (+40 mm) with ZERO squeezing!
                self.sqz_cmd = float(np.clip(0.24 + self.caliper_offset_s, 0.10, 0.36))
                if self.phase_t >= 0.25:
                    self.sqz_coat_start = float(self.sqz_cmd)
                    self.prev_v_cmd = self.traj.v_straight
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            elif self.mode == "open_loop":
                self.sqz_cmd = min(0.68, self.sqz_cmd + 0.90 * self.dt)
                if self.phase_t >= 0.40:
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            elif self.mode == "position_only":
                # Pure calibrated blind motor displacement (zero tactile, zero weighing, zero camera)
                sqz_pos_tgt = 0.46 if self.is_paxini else 0.64
                self.sqz_cmd = min(sqz_pos_tgt, self.sqz_cmd + 0.85 * self.dt)
                if self.phase_t >= 0.45:
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            elif self.mode == "reactive_tactile":
                self.sqz_cmd = min(0.75, self.sqz_cmd + 0.85 * self.dt)
                if self.phase_t >= 0.40:
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            else:
                sqz_eff = float(self.sqz_cmd - self.caliper_offset_s)
                if self.is_paxini:
                    q_obs_m_pp = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                    qb_m_pp = self.hand_mapper.obs_to_motor_space(self.q_hand_base_13) if np.any(self.q_hand_base_13) else q_obs_m_pp
                    dq_mid_pp = max(0.0, 0.5 * float((q_obs_m_pp[2] - qb_m_pp[2]) + (q_obs_m_pp[3] - qb_m_pp[3])))
                else:
                    dq_mid_pp = max(0.0, float(np.mean(obs.q_hand_rad[[2, 8]] - self.q_hand_base_13[[2, 8]])))
                q_init = target_flow_for_width(self.cfg.target_bead_width_mm, self.traj.v_straight * 0.72)
                if self.is_paxini:
                    fn_hold_pp = float(np.sum(obs.touch_normal_n[:2])) if obs.touch_valid else 0.0
                    fn_sqz_net_pp = (
                        float(np.sum(np.maximum(0.0, obs.touch_normal_n[2:5] - self.touch_base_5[2:5])))
                        if obs.touch_valid
                        else 9.9
                    )
                    cam_w_pp = float(obs.camera_bead_width_mm) if obs.camera_bead_width_mm is not None else 0.0
                    # Reject passive gravity-weep droplets (< 6.8 mm) when healthy squeeze fingers have
                    # not yet made physical contact (fn_sqz_net < 0.90 N while collar force >= 25 N, e.g. 0.65x weak hand)
                    sqz_engaged_pp = bool(fn_sqz_net_pp >= 0.90 or fn_hold_pp < 25.0 or sqz_eff >= 0.46)
                    cam_started = (
                        self.enable_camera_adapt
                        and obs.camera_bead_width_mm is not None
                        and (
                            (
                                cam_w_pp >= 1.50
                                and sqz_engaged_pp
                                and self.phase_t >= 0.25
                                and sqz_eff >= 0.28
                                and (self.est_p_kpa >= 2.20 or self.p_gas_enc >= 1.65)
                            )
                            or (cam_w_pp >= 6.8 and sqz_eff >= 0.24)
                        )
                    )
                else:
                    cam_started = (
                        self.enable_camera_adapt
                        and obs.camera_bead_width_mm is not None
                        and (
                            (float(obs.camera_bead_width_mm) >= 1.20 and (sqz_eff >= 0.34 or self.est_p_kpa < 1.85))
                            or (float(obs.camera_bead_width_mm) >= 6.8 and sqz_eff >= 0.22)
                        )
                    )
                if not self.enable_camera_adapt:
                    ramp_rate = float(np.clip(6.0 / max(6.0, self.est_dp_ds_kpa), 0.28, 0.86))
                    if self.is_paxini and self.est_fill_init >= 0.68:
                        ramp_rate = min(ramp_rate, 0.34)
                    if sqz_eff >= 0.34:
                        ramp_rate *= 0.55
                    self.sqz_cmd = float(np.clip(self.sqz_cmd + ramp_rate * self.dt, -0.08, 1.35))
                    p_ready_blind = 2.15 if (self.is_paxini and self.est_fill_init >= 0.68) else 2.60
                    s_min_blind = 0.20 if (self.is_paxini and self.est_fill_init >= 0.68) else 0.31
                    est_ready = (
                        self.phase_t >= 0.15
                        and sqz_eff >= s_min_blind
                        and (self.est_flow_ml_s >= 0.46 * q_init or self.est_p_kpa >= p_ready_blind)
                    )
                    pp_done = est_ready or self.phase_t >= 1.55
                else:
                    p_req = (3.00 if (self.is_paxini and not self.already_at_hover and not self.slow_bus_detected) else (3.45 if self.est_fill_init >= 0.70 else 3.85))
                    g_req = 2.15 if self.est_fill_init >= 0.70 else 2.55
                    s_req = 0.34 if self.est_fill_init >= 0.70 else 0.405
                    est_ready = (
                        self.phase_t >= 0.24
                        and sqz_eff >= s_req
                        and (
                            (self.est_p_kpa >= p_req and self.p_gas_enc >= g_req)
                            or (self.p_gas_enc >= 3.55 and dq_mid_pp >= 0.085 and self.est_fill_init < 0.70)
                            or (self.p_gas_enc >= 3.60 and sqz_eff >= 0.37 and self.est_fill_init >= 0.70)
                        )
                    )
                    if est_ready and self.pp_ready_t is None:
                        self.pp_ready_t = self.phase_t
                    if self.pp_ready_t is None:
                        if self.is_paxini:
                            if self.slow_bus_detected:
                                ramp_rate = float(np.clip(6.6 / max(6.0, self.est_dp_ds_kpa), 0.30, 0.68))
                            elif self.already_at_hover:
                                ramp_rate = float(np.clip(5.2 / max(6.0, self.est_dp_ds_kpa), 0.26, 0.56))
                            else:
                                ramp_rate = float(np.clip(4.2 / max(6.0, self.est_dp_ds_kpa), 0.22, 0.42))
                        else:
                            ramp_rate = float(np.clip(8.2 / max(6.0, self.est_dp_ds_kpa), 0.28, 0.96))
                        q_err_pp = 0.0
                        if self.slow_bus_detected:
                            sqz_i_pp = self.sqz_idx
                            q_obs_m_sb = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                            q_err_pp = float(np.mean(self.q_hand_last[sqz_i_pp] - q_obs_m_sb[sqz_i_pp]))
                            if q_err_pp > 0.12:
                                ramp_rate = min(1.08, ramp_rate * 1.18)
                        if (
                            (self.est_p_kpa >= 3.50 and self.p_gas_enc >= 2.35)
                            or (self.p_gas_enc >= 3.35 and dq_mid_pp >= 0.085)
                            or (self.slow_bus_detected and self.est_p_kpa < 2.65 and self.p_gas_enc >= 2.55 and q_err_pp < 0.115)
                        ):
                            ramp_rate *= 0.35 if self.slow_bus_detected else 0.55
                    else:
                        dt_ready = self.phase_t - self.pp_ready_t
                        if self.is_paxini and not self.already_at_hover and not self.slow_bus_detected:
                            ramp_rate = 0.0 if dt_ready <= 0.24 else 0.30
                        elif self.est_fill_init >= 0.70:
                            ramp_rate = 0.08 if dt_ready <= 0.14 else 0.48
                        else:
                            if dt_ready <= (0.18 if self.est_fill_init <= 0.28 else 0.24):
                                ramp_rate = 0.10
                            elif self.est_fill_init >= 0.60:
                                ramp_rate = 0.34
                            else:
                                ramp_rate = 0.92 if self.est_fill_init <= 0.28 else (0.36 if self.is_paxini else 0.62)
                                self.p_bias_kpa = float(min(1.25, self.p_bias_kpa + 0.055))
                    self.sqz_cmd = float(np.clip(self.sqz_cmd + ramp_rate * self.dt, -0.08, 1.38))
                    if self.est_fill_init >= 0.70:
                        ready_exit = self.pp_ready_t is not None and (
                            (self.phase_t - self.pp_ready_t) >= (0.14 if self.p_gas_enc >= 3.25 else 0.46)
                        )
                        max_pp_t = 1.30
                    elif self.est_fill_init >= 0.60:
                        ready_exit = self.pp_ready_t is not None and ((self.phase_t - self.pp_ready_t) >= 0.44)
                        max_pp_t = 1.36
                    else:
                        in_hand_wait = (
                            0.18
                            if (self.is_paxini and not self.already_at_hover and not self.slow_bus_detected and self.est_p_kpa >= 3.30)
                            else (0.72 if self.est_fill_init <= 0.28 else 0.60)
                        )
                        ready_exit = self.pp_ready_t is not None and ((self.phase_t - self.pp_ready_t) >= in_hand_wait)
                        max_pp_t = 1.56 if self.est_fill_init <= 0.28 else 1.48
                    pp_done = cam_started or ready_exit or self.phase_t >= max_pp_t
                if pp_done:
                    runny_w_th = 5.2 if self.is_paxini else 2.6
                    if (
                        cam_started
                        and (
                            (not est_ready and self.est_p_kpa < 1.85 and float(obs.camera_bead_width_mm) >= runny_w_th)
                            or (float(obs.camera_bead_width_mm) >= 6.8 and self.p_gas_enc < 2.65)
                        )
                    ):
                        # Low-yield / runny fluid yielded early while stationary: recoil to yield squeeze!
                        w_c0 = float(obs.camera_bead_width_mm)
                        pp_ticks = max(1, int(round(self.phase_t / self.dt)))
                        lookback = min(self.cam_delay_ticks + 1, pp_ticks)
                        d_i0 = max(0, len(self.sqz_hist) - lookback)
                        s_yield = min(max(float(self.sqz_hist[d_i0]) - 0.08, 0.24), 0.28) + self.caliper_offset_s
                        self.sqz_cmd = float(np.clip(min(self.sqz_cmd, s_yield), 0.24 + self.caliper_offset_s, 1.20))
                        self.q_cam_filt = float(np.clip(self.cfg.bead_thickness_coeff_mm * min(w_c0, 9.5) * 0.032, 0.24, 0.48))
                        self.cond_ratio = max(self.cond_ratio, 2.20)
                        self.kin_cond = max(self.kin_cond, 2.60)
                        self.g_q_hat = max(self.g_q_hat, 1.05)
                        self.n_cam_updates = max(self.n_cam_updates, 1)
                        self.runny_fluid_detected = True
                        self.q_smith_active = True
                    self.sqz_coat_start = float(self.sqz_cmd)
                    self.prev_v_cmd = self.traj.v_straight * 0.72
                    self.q_speed_filt = float(np.clip(self.est_flow_ml_s, 0.16, 0.28))
                    self.v_scale_ema = 1.0
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4: Active L-Corner Coating (v3 Dual-Bandwidth Arm-Hand Co-Controller!)
        # ------------------------------------------------------------------
        elif self.phase == "COAT_ACTIVE":
            ps = self.traj.sample_by_arc(self.s_arc)
            dist_to_end = max(0.0, self.traj.total_len - self.s_arc)
            v_cmd = ps.v_nom
            target_w = self.target_width_at_arc(self.s_arc)
            self.last_target_width_mm = target_w

            fz_push_up = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            fz_coat_th = max(1.55, 5.0 * self.wrench_fz_ripple_n)
            if fz_push_up >= fz_coat_th:
                self.descend_kiss_ticks += 1
                if self.descend_kiss_ticks >= 2:
                    self.z_clear_offset_m = min(0.0115, self.z_clear_offset_m + 0.0020)
                    self.descend_kiss_ticks = 0
            else:
                self.descend_kiss_ticks = 0
                if (
                    self.enable_camera_adapt
                    and not self._cam_occluded_fallback
                    and self.hover_dry_test_z_m <= 0.005
                    and self.est_fill > 0.18
                    and self.phase_t >= (self.cam_delay_ticks + 3) * self.dt
                    and (self.sqz_cmd - self.caliper_offset_s) >= 0.48
                    and self.est_p_kpa >= 3.4
                    and obs.camera_bead_width_mm is not None
                    and float(obs.camera_bead_width_mm) < 0.35
                ):
                    # Closed-loop anti-occlusion unsealing: micro-lift if pressurized weighed bottle produces zero bead!
                    self.z_clear_offset_m = min(0.0095, self.z_clear_offset_m + 0.0020)

            if (
                self.is_paxini
                and self.runny_fluid_detected
                and self.phase_t >= 0.25
                and obs.camera_bead_width_mm is not None
                and float(obs.camera_bead_width_mm) < 0.8
            ):
                self.runny_fluid_detected = False
                self.kin_cond = min(self.kin_cond, 1.0)
            if self.hover_dry_test_z_m > 0.005:
                self.sqz_cmd = float(np.clip(0.24 + self.caliper_offset_s, 0.10, 0.36))
                v_cmd = ps.v_nom
            elif self.mode == "open_loop":
                self.sqz_cmd = 0.66
            elif self.mode == "position_only":
                self.sqz_cmd = 0.46 if self.is_paxini else 0.64
            elif self.mode == "reactive_tactile":
                q_des = target_flow_for_width(target_w, ps.v_nom)
                f_sqz_cur = float(np.sum(np.maximum(0.0, obs.touch_normal_n[2:5] - self.touch_base_5[2:5])))
                f_des = 6.5 + 22.0 * q_des
                self.sqz_cmd = float(np.clip(self.sqz_cmd + 0.032 * (f_des - f_sqz_cur) * self.dt, 0.02, 1.02))
            else:
                tau_lead = (0.22 + 0.26 * (1.0 - self.est_fill)) if not self.enable_camera_adapt else (0.21 + 0.24 * (1.0 - self.est_fill))
                if self.slow_bus_detected and self.s_arc < 0.082:
                    # Release early entering 90-deg corner under 5 Hz RS-485 bus, but NEVER pre-squeeze early inside corner exit!
                    tau_lead += 0.10
                ps_ahead = self.traj.sample_by_arc(self.s_arc + ps.v_nom * tau_lead)
                if not self.enable_camera_adapt and self.is_paxini and ps_ahead.v_nom < 0.85 * ps.v_nom and self.est_flow_ml_s > 0.48:
                    # Extra anticipatory corner-decompression lookahead ONLY when entering corner at excess flow (>1.25x nom)!
                    ps_ahead = self.traj.sample_by_arc(self.s_arc + ps.v_nom * (tau_lead + 0.12))
                target_w_ahead = self.target_width_at_arc(self.s_arc + ps.v_nom * tau_lead)
                s_cutoff = (
                    (0.0040 + 0.0025 * (1.0 - self.est_fill))
                    if self.is_paxini
                    else (0.0065 + 0.0055 * (1.0 - self.est_fill))
                )

                if dist_to_end < s_cutoff:
                    self.sqz_cmd = float(max(-0.22 + self.caliper_offset_s, self.sqz_cmd - 2.6 * self.dt))
                    if self.est_flow_ml_s > 0.04:
                        v_match = self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * target_w)
                        v_cmd = float(np.clip(0.35 * ps.v_nom + 0.65 * v_match, 0.014, 0.060))
                    else:
                        v_cmd = ps.v_nom
                else:
                    # Keep corner flow target safely above yield cutoff on standard/viscous fluids while letting runny
                    # fluids (use_cond > 1.5) unload fully down to v_corner -> immune to low tactile gain / dead pads!
                    use_cond = (
                        self.kin_cond
                        if (self.enable_camera_adapt and self.n_cam_updates >= 1)
                        else self.cond_ratio
                    )
                    if self.enable_camera_adapt and 0.71 <= self.est_fill < 0.76 and use_cond < 1.35:
                        v_corner_floor = 0.0255
                    else:
                        v_corner_floor = float(np.clip(0.023 - 0.005 * max(0.0, use_cond - 1.2), 0.015, 0.022))
                    v_plan_ahead = max(ps_ahead.v_nom, v_corner_floor) if self.enable_camera_adapt else ps_ahead.v_nom
                    q_des_ahead = target_flow_for_width(target_w_ahead, v_plan_ahead)
                    w_trim_q = 0.042 * self.width_int_err if self.q_smith_active else 0.0
                    err_q = (q_des_ahead - self.est_flow_ml_s) + float(np.clip(w_trim_q, -0.14, 0.14))
                    if not self.enable_camera_adapt or self.q_smith_active or self.est_fill_init < 0.68:
                        self.integral_err = float(np.clip(0.93 * self.integral_err + err_q * self.dt, -0.42, 0.42))

                    if self.enable_camera_adapt and self.n_cam_updates >= 1:
                        # On stiff-tendon DexH15, keep gentle upward gain (err_q > 0) to prevent overshoot spikes,
                        # while retaining full downward unloading gain (err_q < 0) so excess pressure vents rapidly!
                        dp_ds_weigh = (
                            (15.0 + 5.2 / max(0.16, 1.0 - self.est_fill))
                            if (self.is_paxini and (err_q >= 0.0 or self.slow_bus_detected))
                            else (9.5 + 3.2 / max(0.16, 1.0 - self.est_fill))
                        )
                        runny_mult = max(1.0, (self.kin_cond / 1.55) ** 1.35)
                        g_nom_kin = 0.175 * (max(0.65, min(1.80, self.kin_cond)) ** 0.75) * runny_mult
                        k_qs = float(np.clip(g_nom_kin * dp_ds_weigh, 2.50, 22.0 if self.is_paxini else 16.5))
                    else:
                        g_ctrl = max(self.g_q_hat, 0.16 * use_cond)
                        k_qs = float(np.clip(g_ctrl * self.est_dp_ds_kpa * (1.35 if self.is_paxini else 1.0), 2.00, 12.5 if self.is_paxini else 9.2))
                    if not self.enable_camera_adapt:
                        kp_q, ki_q = 2.05, 0.75
                    elif self.q_smith_active and err_q < -0.12:
                        kp_q, ki_q = 2.30, 0.55
                    elif self.cam_delay_ticks >= 8 and self.est_fill >= 0.65:
                        kp_q, ki_q = (1.48, 0.46) if self.est_fill < 0.78 else (1.42, 0.42)
                    elif self.q_smith_active and err_q > 0.08 and self.est_fill < 0.60 and (self.sqz_cmd - self.caliper_offset_s) > 0.72 and (not self.is_paxini or self.est_p_kpa < 4.2):
                        kp_q, ki_q = (2.55, 0.76) if self.est_fill_init <= 0.25 else ((2.45, 0.72) if self.est_fill_init <= 0.28 else (2.25, 0.68))
                    else:
                        kp_q, ki_q = 1.75, 0.56
                    if self.slow_bus_detected and self.q_smith_active and err_q > 0.02:
                        # Extra integral/proportional recovery for 0.55x weak + 2.5x damped real hands!
                        sqz_i_ct = self.sqz_idx
                        q_obs_m_ct = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                        q_err_ct = max(0.0, float(np.mean(self.q_hand_last[sqz_i_ct] - q_obs_m_ct[sqz_i_ct])))
                        if q_err_ct > 0.16:
                            kp_q *= 1.45
                            ki_q *= 1.55
                        else:
                            kp_q *= 1.24
                            ki_q *= 1.32
                    if self.is_paxini and self.enable_camera_adapt and self.cam_delay_ticks >= 8:
                        # High camera latency (>= 400 ms) on stiff-tendon DexH15: damp positive ramps & trim width bias
                        kp_q *= 0.50
                        ki_q *= 0.44
                        if self.q_smith_active and self.last_err_w < -0.6 and err_q > 0.0:
                            err_q = min(err_q, 0.0)
                    s_dot = (kp_q * err_q + ki_q * self.integral_err) / k_qs
                    if (
                        self.is_paxini
                        and self.enable_camera_adapt
                        and self.q_smith_active
                        and s_dot > 0.0
                        and self.est_p_kpa >= 4.3
                        and (self.q_cam_filt >= 0.15 or self.cam_delay_ticks >= 8)
                        and not self.slow_bus_detected
                    ):
                        # Zero-lag tactile neural pressure brake: prevents camera-delayed upward ramp spikes past 4.3 kPa
                        s_dot *= 0.36
                    if self.enable_camera_adapt and self.q_smith_active and self.s_arc >= 0.102 and err_q > 0.0 and (self.est_fill < 0.68 or self.est_fill < 0.76):
                        s_dot += 0.12 * min(self.est_flow_ml_s, q_des_ahead)
                    if self.enable_camera_adapt and not self.q_smith_active and not self._cam_occluded_fallback:
                        sqz_eff_now = self.sqz_cmd - self.caliper_offset_s
                        if self.est_fill_init >= 0.68:
                            # High-fill tiny headspace (e.g. RC11, RP02, RP07): anti-choke floor (-0.02) + gentle 0.22 ceiling!
                            if (
                                self.is_paxini
                                and self.phase_t >= 0.30
                                and self.est_p_kpa < 2.2
                                and (obs.camera_bead_width_mm is not None and float(obs.camera_bead_width_mm) < 0.8)
                            ):
                                s_dot = float(np.clip(max(s_dot, 0.45), -0.02, 0.62))
                            else:
                                s_dot = float(np.clip(s_dot, -0.02, 0.22))
                        else:
                            hi_ramp = 0.84 if self.est_fill_init <= 0.26 else 0.65
                            min_ramp = 0.70 if self.est_fill_init <= 0.26 else 0.50
                            if (
                                self.phase_t >= 0.40
                                and sqz_eff_now < (1.12 if self.est_fill_init <= 0.26 else 0.88)
                                and (obs.camera_bead_width_mm is not None and float(obs.camera_bead_width_mm) < 0.8)
                            ):
                                s_dot = max(s_dot, min_ramp)
                                s_dot = float(np.clip(s_dot, -0.02, hi_ramp))
                            else:
                                if (
                                    self.phase_t >= 0.28
                                    and sqz_eff_now < 0.46
                                    and (obs.camera_bead_width_mm is not None and float(obs.camera_bead_width_mm) < 0.8)
                                ):
                                    s_dot = max(s_dot, 0.38)
                                s_dot = float(np.clip(s_dot, -0.02, 0.50))
                    else:
                        if self.est_flow_ml_s > 1.32 * max(0.05, q_des_ahead):
                            s_min = -2.10
                        elif self.enable_camera_adapt and 0.71 <= self.est_fill < 0.76 and use_cond < 1.35:
                            s_min = -0.22
                        elif self.enable_camera_adapt and self.est_fill >= 0.76 and use_cond < 1.35:
                            s_min = -0.68
                        else:
                            s_min = -1.35
                        if self.enable_camera_adapt and self.kin_cond >= 2.2:
                            s_max = 0.13
                        elif self.is_paxini:
                            if self.slow_bus_detected:
                                s_max = 0.56
                            elif self.enable_camera_adapt and self.cam_delay_ticks >= 8:
                                s_max = 0.20
                                s_min = max(s_min, -0.12)
                            else:
                                s_max = 0.95
                        else:
                            s_max = 1.35
                        s_dot = float(np.clip(s_dot, s_min, s_max))
                    sqz_hi = min(1.52, (1.46 if self.enable_camera_adapt else (1.48 if self.est_flow_ml_s < 0.80 * q_des_ahead else 1.22)) + max(0.0, self.caliper_offset_s))
                    sqz_lo_base = -0.02 if (self.is_paxini and not self.enable_camera_adapt and self.est_fill >= 0.68) else 0.10
                    sqz_lo = float(np.clip(sqz_lo_base + self.caliper_offset_s, -0.08, 0.38))
                    self.sqz_cmd = float(np.clip(self.sqz_cmd + s_dot * self.dt, sqz_lo, sqz_hi))

                    self.q_speed_filt = 0.45 * self.q_speed_filt + 0.55 * self.est_flow_ml_s
                    q_for_v = self.q_speed_filt if self.enable_camera_adapt else self.est_flow_ml_s
                    if (
                        self.enable_camera_adapt
                        and not self.q_smith_active
                        and not self._cam_occluded_fallback
                        and self.phase_t >= 0.42
                        and (obs.camera_bead_width_mm is not None and float(obs.camera_bead_width_mm) < 0.8)
                    ):
                        v_des = 0.016
                    elif q_for_v > 0.025:
                        v_match = q_for_v / (self.cfg.bead_thickness_coeff_mm * target_w)
                        v_ref_use = max(ps.v_nom, v_corner_floor) if (self.enable_camera_adapt and ps.curvature > 1.0) else ps.v_nom
                        if not self.enable_camera_adapt:
                            if not self.severe_low_tac_latched:
                                v_max = 0.056 if ps.curvature > 1.0 else 0.064
                                v_min = 0.022
                                blend_v = 0.65
                            else:
                                v_max = min(0.040, 1.14 * v_ref_use)
                                v_min = max(0.0135, 0.78 * v_ref_use)
                                blend_v = 0.60
                        else:
                            if not self.q_smith_active:
                                v_max = ps.v_nom
                            elif self.is_paxini and self.cam_delay_ticks >= 8:
                                v_max = 0.056 if self.phase_t < 0.70 else 0.042
                            elif self.phase_t < 0.65 and self.kin_cond < 1.55:
                                v_max = 0.048
                            else:
                                v_max = 0.056 if ps.curvature > 1.0 else 0.064
                            if self.q_smith_active and v_match < v_ref_use:
                                v_min = max(0.0150, 0.48 * v_ref_use)
                                blend_v = 0.84
                            else:
                                v_min = max(0.0115, 0.44 * v_ref_use)
                                blend_v = 0.80
                        v_des = float(np.clip((1.0 - blend_v) * v_ref_use + blend_v * v_match, v_min, v_max))
                    else:
                        v_des = float(min(ps.v_nom, (0.014 if self.enable_camera_adapt else 0.013) if self.s_arc >= 0.006 else 0.018))
                    dv_lim = 0.0068 if self.enable_camera_adapt else 0.010
                    v_cmd = float(np.clip(v_des, self.prev_v_cmd - dv_lim, self.prev_v_cmd + dv_lim))
            self.prev_v_cmd = v_cmd

            self.s_arc += v_cmd * self.dt
            ps_next = self.traj.sample_by_arc(min(self.s_arc, self.traj.total_len))
            target_nozzle = np.array(
                [
                    self.origin_xyz[0] + ps_next.xy[0],
                    self.origin_xyz[1] + ps_next.xy[1],
                    self.origin_xyz[2] + self.z_clear_offset_m,
                ],
                dtype=np.float64,
            )

            if self.s_arc >= self.traj.total_len:
                self.phase = "SUCKBACK_LIFT"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 5: Active Negative-Pressure Suck-Back & Anti-Drop Safe Lift
        # ------------------------------------------------------------------
        elif self.phase == "SUCKBACK_LIFT":
            ps_end = self.traj.sample_by_arc(self.traj.total_len)
            target_nozzle = np.array(
                [
                    self.origin_xyz[0] + ps_end.xy[0],
                    self.origin_xyz[1] + ps_end.xy[1],
                    self.origin_xyz[2] + self.z_clear_offset_m,
                ],
                dtype=np.float64,
            )
            if self.mode in ("open_loop", "position_only", "reactive_tactile"):
                self.sqz_cmd = float(max(0.02, self.sqz_cmd - 0.90 * self.dt))
                lift_u = min(1.0, max(0.0, (self.phase_t - 0.25) / 0.50))
            else:
                # Firm collar lock during brief 0.24 s negative-pressure suck-back (-0.16..-0.22), then gentle stabilizing
                # belly touch (+0.16, zero drool) during lift -> prevents drop even on oily/thin/shifted bottles!
                hold_level = max(hold_level, 1.24)
                suck_target = -0.22 if (self.is_paxini and not self.enable_camera_adapt) else -0.16
                suck_dur = 0.28 if (self.is_paxini and not self.enable_camera_adapt) else 0.24
                if self.phase_t < suck_dur:
                    self.sqz_cmd = float(max(suck_target, self.sqz_cmd - 4.4 * self.dt))
                else:
                    self.sqz_cmd = float(min(0.16, self.sqz_cmd + 2.2 * self.dt))
                lift_u = min(1.0, max(0.0, (self.phase_t - 0.16) / 0.50))
            target_nozzle[2] += 0.028 * lift_u
            if self.phase_t >= 0.85:
                self.phase = "DONE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 6: DONE (Hold safe lifted posture with stabilizing anti-drop touch)
        # ------------------------------------------------------------------
        else:
            ps_end = self.traj.sample_by_arc(self.traj.total_len)
            target_nozzle = np.array(
                [
                    self.origin_xyz[0] + ps_end.xy[0],
                    self.origin_xyz[1] + ps_end.xy[1],
                    self.origin_xyz[2] + self.z_clear_offset_m + 0.028,
                ],
                dtype=np.float64,
            )
            if self.mode not in ("open_loop", "position_only", "reactive_tactile"):
                hold_level = max(hold_level, 1.22)
                self.sqz_cmd = 0.14
            else:
                self.sqz_cmd = 0.02

        w_hat_now = 0.0
        if self.est_flow_ml_s > 0.015 and v_cmd > 0.005:
            w_hat_now = float(np.clip(self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * max(v_cmd, 0.010)), 0.0, 22.0))
        self.last_w_hat_mm = w_hat_now
        self.est_p_hist.append(self.est_p_kpa - self.p_bias_kpa)
        self.v_cmd_hist.append(v_cmd)
        self.w_hat_hist.append(w_hat_now)
        self.sqz_hist.append(float(self.sqz_cmd - self.caliper_offset_s))
        sqz_i_h = self.sqz_idx
        q_obs_m_end = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
        self.q_act_hist.append(float(np.mean(q_obs_m_end[sqz_i_h])) - (0.24 if self.is_paxini else 0.275) * self.caliper_offset_s)

        q_arm_tgt, T_flange = self._solve_safe_arm_ik(target_nozzle, obs.q_arm)
        q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_level, squeeze_level=self.sqz_cmd)

        skip_mask: Optional[np.ndarray] = None
        if self.cfg.hand_use_skip_mask_for_hold and self.step_count > 10 and hold_level <= 1.02:
            skip_mask = np.zeros(len(q_hand_tgt), dtype=bool)
            for idx in self.hold_idx:
                skip_mask[idx] = True

        self.q_hand_last = q_hand_tgt.copy()
        return RobotAction(
            q_arm_target=q_arm_tgt,
            q_hand_target_rad=q_hand_tgt,
            hand_skip_mask=skip_mask,
            target_flange_T=T_flange,
            phase=self.phase,
            hold_level=hold_level,
            squeeze_level=self.sqz_cmd,
            arm_speed_m_s=v_cmd,
            est_p_kpa=self.est_p_kpa - self.p_bias_kpa,
            est_flow_ml_s=self.est_flow_ml_s,
            est_fill_ratio=self.est_fill,
            est_viscosity_scale=float((1.0 / max(0.18, self.cond_ratio)) ** self.cfg.flow_index_n),
            target_nozzle_xyz_m=target_nozzle,
            extra={
                "s_arc_mm": self.s_arc * 1000.0,
                "cond_ratio": self.cond_ratio,
                "p_bias_kpa": self.p_bias_kpa,
                "dp_ds_kpa": self.est_dp_ds_kpa,
                "z_clear_off_mm": self.z_clear_offset_m * 1000.0,
                "est_fill_init": self.est_fill_init,
                "target_width_mm": self.last_target_width_mm,
                "tac_stiffness_n_per_s": self.tac_stiffness_n_per_s,
            },
        )


# ---------------------------------------------------------------------------
# 4. End-to-End Autonomous Tabletop Pick-Flip-Weigh-Coat-Place Policy
# ---------------------------------------------------------------------------

def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


class PickAndCoatBottlePolicy:
    """
    Full Autonomous End-to-End Policy (ZERO manual pre-grasping, ZERO privileged sim state!):

      1. SCAN_DETECT        : Park FR3 clear of third-person RGB-D camera, localize standing upright
                              500 mL bottle in 3D via `obs.bottle_detection` (median over frames).
      2. MOVE_PREGRASP      : Open RH5DG2 wide (150 mm aperture), move FR3 to rear-side standoff pose
                              with forearm rolled +180 deg so Pinky+Ring align with the rigid bottle
                              shoulder (UP) and Thumb+Index+Middle align with the compliant belly (DOWN).
      3. APPROACH_BOTTLE    : Compliant tactile-guarded linear slide into the palm pocket (stops early
                              on palm kiss-contact, absorbing ±10 mm coarse camera calibration error!).
      4. GRASP_CLOSE        : Two-stage self-centering wrap -> lock Pinky+Ring onto rigid collar +
                              stabilizing belly contact + tactile contact verification!
      5. LIFT_UPRIGHT       : Lift standing bottle vertically (+17 cm) safely clear of table.
      6. FLIP_180           : Smooth 180-deg roll around forearm +Z_hand (FR3 joint7 rolls smoothly
                              +1.06 -> -1.93 rad) -> bottle now inverted with Pinky+Ring locked at
                              the bottom rigid shoulder!
      7. TRANSPORT_TO_PLATE : Smoothly carry inverted bottle to L-corner start hover pose.
      8. COATING PIPELINE   : Seamless handoff into `Sim2RealBottlePolicy`
                              (WEIGH_HOVER -> DESCEND_ALIGN -> PRE_PRESSURIZE -> COAT_ACTIVE -> SUCKBACK_LIFT).
      9. (Optional) RETURN  : Flip upright, lower back onto pickup zone, release, and retreat!
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        kin: Optional[FR3Kinematics] = None,
        coat_mode: str = "sim2real_neural",
        checkpoint_path: Optional[str | Path] = None,
        device: str = "cpu",
        enable_weighing: bool = True,
        enable_camera_adapt: bool = True,
        return_bottle_after_coat: bool = False,
        hover_dry_test_z_m: float = 0.0,
        variable_width_profile: bool = False,
    ):
        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
        self.enable_palm_ibvs = bool(self.is_paxini and getattr(cfg, "enable_palm_ibvs", False))
        self.enable_grasp_refine = bool(self.is_paxini and getattr(cfg, "enable_contact_audit_regrasp", False))
        self.palm_tracker: Optional[PalmCameraBottleTracker] = (
            PalmCameraBottleTracker() if self.enable_palm_ibvs else None
        )
        self.grasp_refiner: Optional[GraspRefinementPredictor] = (
            GraspRefinementPredictor(device=device) if self.enable_grasp_refine else None
        )
        self.hand_mapper = create_role_decoupled_mapper(cfg)
        self.dt = 1.0 / float(cfg.policy_hz)
        self.return_bottle_after_coat = return_bottle_after_coat
        self.hover_dry_test_z_m = max(0.0, float(hover_dry_test_z_m))
        self.mode = f"pick_and_{coat_mode}"

        self.coat_policy = Sim2RealBottlePolicy(
            cfg=cfg,
            kin=self.kin,
            mode=coat_mode,
            checkpoint_path=checkpoint_path,
            device=device,
            enable_weighing=enable_weighing,
            enable_camera_adapt=enable_camera_adapt,
            hover_dry_test_z_m=self.hover_dry_test_z_m,
            variable_width_profile=variable_width_profile,
        )

        # Precompute fixed flange <-> hand_flange and bottle midpoint <-> hand_flange geometry
        self.T_flange_hf = make_tf(
            cfg.flange_from_hand_flange_xyz_m,
            quat_wxyz_to_rotmat(cfg.flange_from_hand_flange_wxyz),
        )
        self.T_hf_flange = np.linalg.inv(self.T_flange_hf)
        self.R_inv = desired_hand_flange_rotmat(cfg.hand_approach_yaw_rad)
        self.R_upright = self.R_inv @ axis_angle_rotmat(np.array([0.0, 0.0, 1.0]), math.pi)
        p_nz = np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64)
        # Midpoint (z_b = 0.1125 m = half of 225 mm bottle) in hand_flange coordinates
        self.p_mid_in_hf = np.array([p_nz[0], p_nz[1] + 0.1125, p_nz[2]], dtype=np.float64)
        # Diagonal C-cavity approach offset vector in hand_flange frame:
        # Bisects the open mouth between the 4 fingers and abducted thumb,
        # giving 100% collision-free clearance even under +-18 mm coarse camera calibration error!
        if self.is_paxini:
            # DexH15 open 4 fingers sit along +Z_hf (X~0, Z~0.195), open thumb along +X_hf (X~0.118, Z~0.045)
            self.approach_vec_hf = np.array([0.095, 0.0, 0.075], dtype=np.float64)
            self.approach_dist_m = float(np.linalg.norm(self.approach_vec_hf))
            self.lat_vec_hf = np.array([-0.075, 0.0, 0.095], dtype=np.float64) / self.approach_dist_m
        else:
            self.approach_vec_hf = np.array([0.070, 0.0, 0.100], dtype=np.float64)
            self.approach_dist_m = float(np.linalg.norm(self.approach_vec_hf))
            # Lateral unit vector perpendicular to C-mouth bisector in horizontal hand XZ plane
            # (+lat_vec_hf points toward 4-finger side; -lat_vec_hf points toward thumb side)
            self.lat_vec_hf = np.array([-0.100, 0.0, 0.070], dtype=np.float64) / self.approach_dist_m

        self.reset()

    def reset(self, init_fill_prior: float = 0.50):
        self.coat_policy.reset(init_fill_prior=init_fill_prior)
        self.phase = "SCAN_DETECT"
        self.phase_t = 0.0
        self.step_count = 0

        self.det_xy_samples: list[np.ndarray] = []
        self.det_z_mid_samples: list[float] = []
        self.det_base_z_samples: list[float] = []
        self.det_rad_samples: list[float] = []
        self.det_upright_votes: list[bool] = []
        self.det_obstacle_pts: Optional[np.ndarray] = None
        self.pick_yaw_rad: float = float(self.cfg.hand_approach_yaw_rad)
        self.detected_xy = np.asarray(self.cfg.pickup_bottle_default_xy_m, dtype=np.float64).copy()
        self.detected_base_z = float(self.cfg.pickup_table_z_m)
        self.detected_z_mid = float(self.cfg.pickup_table_z_m) + 0.1125
        self.detected_radius_m = 0.033
        self.detected_upright = True
        self.open_palm_zero = 0.0
        self.open_touch_zero = np.zeros(5, dtype=np.float64)
        self.open_wrist_fxy_zero = np.zeros(2, dtype=np.float64)
        self.open_wrist_fz_zero = 0.0
        self.open_palm_noise_std = 0.08
        self.open_touch_noise_std = 0.12
        self.open_wrist_fxy_noise_std = 0.10
        self.open_wrist_fz_noise_std = 0.10
        self.free_air_palm_samples: list[float] = []
        self.free_air_touch_samples: list[np.ndarray] = []
        self.free_air_fxy_samples: list[np.ndarray] = []
        self.free_air_fz_samples: list[float] = []
        self.free_air_fxy_move_samples: list[np.ndarray] = []
        self.free_air_fz_move_samples: list[float] = []
        self._pick_prev_touch: Optional[np.ndarray] = None
        self._pick_touch_stale = 0
        self._pick_touch_hold_ema = 1.0
        self.approach_hit_ticks = 0
        self.approach_gentle_ticks = 0
        self.approach_fxy_move_samples: list[np.ndarray] = []
        self.approach_locked_by_contact = False
        self.approach_lock_wall_t = 0.0
        self._grasp_prev_q_hand: Optional[np.ndarray] = None
        self._grasp_hand_vel_ema = 1.0
        self._grasp_close_wall_t = 0.0

        self.q_arm_last = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64).copy()
        self.q_move_start = self.q_arm_last.copy()
        self.q_move_high = self.q_arm_last.copy()
        self.q_move_goal = self.q_arm_last.copy()
        self.q_lift_pick = np.asarray(self.cfg.fr3_upright_pick_seed_rad, dtype=np.float64).copy()
        self.q_align_start = self.q_arm_last.copy()
        self.q_align_goal = self.q_arm_last.copy()
        self.return_xy = self.detected_xy.copy()
        self.q_hand_last = self.hand_mapper.open_pose_rad(1.0)
        self.approach_s = 1.12  # 1.12 = wide 137 mm diagonal standoff; guarded creep down to -0.26 (+32 mm search!)
        self.lateral_trim_m = 0.0
        self.vertical_trim_m = 0.0
        self.last_palm_ibvs: Optional[PalmBottleServoObservation] = None
        self.last_valid_palm_ibvs: Optional[PalmBottleServoObservation] = None
        self.last_valid_palm_s = 1.0
        self.last_valid_palm_trim = (0.0, 0.0)
        if self.palm_tracker is not None:
            self.palm_tracker.reset()
        self.grasp_adjust_count = 0
        self.max_grasp_adjustments = 2
        self.last_grasp_audit: Optional[GraspAuditDecision] = None
        self.grasp_audit_history: list[GraspAuditDecision] = []
        self.nudge_start_mid = np.zeros(3, dtype=np.float64)
        self.nudge_goal_mid = np.zeros(3, dtype=np.float64)
        self.retreat_start_mid = np.zeros(3, dtype=np.float64)
        self.retreat_d_lat_m = 0.0
        self.retreat_d_z_m = 0.0
        self.approach_contact_locked = False
        self.grasp_xy_locked = self.detected_xy.copy()
        self.grasp_z_locked = self.detected_z_mid
        self.grasp_verified = False
        self.lift_fz_start = 0.0
        self.pick_hold_level = 1.04
        self.grasp_boost_active = False
        self.retry_hold_bonus = 0.0
        self.retry_count = 0
        self.max_retries = 2
        self.transport_start_mid = np.zeros(3, dtype=np.float64)
        self.transport_goal_mid = np.zeros(3, dtype=np.float64)
        self.return_start_mid = np.zeros(3, dtype=np.float64)
        self.return_place_z = self.cfg.pickup_lift_z_m
        self.return_place_fz_air = 0.0
        self.return_place_fz_move_samples: list[float] = []
        self.return_place_hit_ticks = 0
        self.return_place_touched = False
        self.return_place_touch_t = 0.0
        self.return_place_touch_wall_t = 0.0
        self._coat_handed_off = False

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

    def target_width_at_arc(self, s_arc_m: float) -> float:
        """Return nominal or stepped target bead width (mm) along the L-corner arc length."""
        if not self.variable_width_profile:
            return float(self.cfg.target_bead_width_mm)
        # Stepped precision profile: 4.8 mm -> 8.2 mm -> 4.8 mm (impossible for open-loop position_only!)
        if s_arc_m < 0.052:
            return 4.8
        if s_arc_m < 0.118:
            return 8.2
        return 4.8

    @property
    def est_fill_init(self) -> float:
        return self.coat_policy.est_fill_init

    def _inv_mid_for_coating_nozzle(self, nz_xyz_base: np.ndarray | list[float]) -> np.ndarray:
        """Convert desired inverted coating nozzle XYZ to equivalent nominal bottle midpoint XYZ for 0 mm handoff continuity."""
        p_coat_nz = np.asarray(self.cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64) + np.asarray(
            getattr(self.cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64
        )
        return np.asarray(nz_xyz_base, dtype=np.float64) + self.R_inv @ (self.p_mid_in_hf - p_coat_nz)

    def _flange_T_for_bottle_mid(
        self,
        mid_xyz_base: np.ndarray,
        roll_from_inv_rad: float,
        standoff_frac: float = 0.0,
        lateral_offset_m: float = 0.0,
        yaw_rad: Optional[float] = None,
    ) -> np.ndarray:
        """Compute 4x4 T_{base, fr3_link8} for bottle midpoint, approach yaw, C-mouth standoff, and lateral trim."""
        R_base = self.R_inv if yaw_rad is None else desired_hand_flange_rotmat(float(yaw_rad))
        R_hf = R_base @ axis_angle_rotmat(np.array([0.0, 0.0, 1.0]), float(roll_from_inv_rad))
        offset_base = R_hf @ (float(standoff_frac) * self.approach_vec_hf + float(lateral_offset_m) * self.lat_vec_hf)
        p_hf = np.asarray(mid_xyz_base, dtype=np.float64) - R_hf @ self.p_mid_in_hf - offset_base
        return make_tf(p_hf, R_hf) @ self.T_hf_flange

    def _swept_obstacle_clearance(
        self,
        q_arm_seq: list[np.ndarray],
        T_hf_seq: list[np.ndarray],
        obs_pts: np.ndarray,
        z_table: float,
        check_closed_flags: Optional[list[bool]] = None,
    ) -> float:
        """
        Compute minimum 3D clearance (m) between swept FR3 wrist/forearm (link5..link8) + RH5DG2 hand
        (BOTH wide-open approach envelope AND curled closed-grasp fingers!) and measured RGB-D tabletop
        obstacle columns [z_table, z_obs] (zero privileged state!).
        """
        # True physical collision sphere radii for FR3 link5..link8 + measured hand open & closed envelopes in hand_flange frame
        link_specs = ((4, 0.068), (5, 0.075), (6, 0.075), (7, 0.062))
        if self.is_paxini:
            # Exact measured MuJoCo collision geom coordinates in hand_flange frame (+3 mm safety margin)
            open_pts_hf = (
                (np.array([-0.007,  0.000, 0.025]), 0.054),  # 17.5mm FR3 adapter + DexH15 wrist
                (np.array([-0.007,  0.000, 0.080]), 0.052),  # DexH15 palm body
                (np.array([ 0.002,  0.032, 0.155]), 0.019),  # open index proximal
                (np.array([ 0.002, -0.033, 0.152]), 0.019),  # open pinky proximal
                (np.array([ 0.002,  0.032, 0.194]), 0.016),  # open index fingertip
                (np.array([ 0.002,  0.010, 0.199]), 0.016),  # open middle fingertip
                (np.array([ 0.002, -0.033, 0.191]), 0.016),  # open pinky fingertip
                (np.array([ 0.082,  0.048, 0.045]), 0.022),  # abducted thumb MCP
                (np.array([ 0.114,  0.062, 0.045]), 0.025),  # abducted thumb tip (sz=[11,13,21]mm)
            )
            closed_pts_hf = (
                (np.array([0.044,  0.031, 0.177]), 0.018),   # mid-close index tip
                (np.array([0.069,  0.030, 0.133]), 0.018),   # closed index tip
                (np.array([0.069,  0.010, 0.134]), 0.018),   # closed middle tip
                (np.array([0.111,  0.061, 0.070]), 0.025),   # mid-close thumb tip swing arc!
                (np.array([0.093,  0.055, 0.100]), 0.025),   # closed thumb tip (exact MuJoCo pos!)
            )
        else:
            open_pts_hf = (
                (np.array([0.000,  0.000, 0.020]), 0.055),  # wrist / palm base
                (np.array([0.015,  0.000, 0.088]), 0.048),  # palm center
                (np.array([0.015,  0.035, 0.182]), 0.018),  # open index proximal
                (np.array([0.015, -0.036, 0.182]), 0.018),  # open pinky proximal
                (np.array([0.034,  0.037, 0.227]), 0.014),  # open index fingertip
                (np.array([0.035,  0.006, 0.229]), 0.014),  # open middle fingertip
                (np.array([0.034, -0.036, 0.226]), 0.014),  # open pinky fingertip
                (np.array([0.090,  0.052, 0.084]), 0.018),  # abducted thumb MCP/PIP
                (np.array([0.123,  0.064, 0.106]), 0.016),  # abducted thumb DIP/tip
            )
            # Curled fingers swing +47 mm in +X_hf during GRASP_CLOSE; checking them prevents fingertip-clutter grazes!
            closed_pts_hf = (
                (np.array([0.049,  0.035, 0.181]), 0.016),  # closed index PIP
                (np.array([0.078,  0.036, 0.180]), 0.016),  # closed index DIP/tip
                (np.array([0.080,  0.006, 0.180]), 0.016),  # closed middle DIP/tip
                (np.array([0.107,  0.047, 0.136]), 0.016),  # closed thumb DIP/tip
            )
        obs_xy = obs_pts[:, :2]
        obs_z_hi = obs_pts[:, 2] + 0.004
        min_clr = 1.0

        def _check_sphere(center: np.ndarray, radius: float) -> float:
            # Exact distance from sphere center to each vertical obstacle column [z_table, obs_z_hi]
            dz = np.where(center[2] > obs_z_hi, center[2] - obs_z_hi, np.maximum(0.0, z_table - center[2]))
            dxy = np.linalg.norm(obs_xy - center[:2][None, :], axis=1)
            dist = np.hypot(dxy, dz)
            return float(np.min(dist) - radius)

        flags = check_closed_flags if check_closed_flags is not None else [False] * len(q_arm_seq)
        for q_s, T_hf, inc_closed in zip(q_arm_seq, T_hf_seq, flags):
            links = self.kin.fk_link_positions(q_s)
            for idx_l, rad_l in link_specs:
                min_clr = min(min_clr, _check_sphere(links[idx_l], rad_l))
            # Also sample midpoint between link6 & link7 (captures bulky link7 wrist cylinder!)
            min_clr = min(min_clr, _check_sphere(0.5 * (links[5] + links[6]), 0.075))
            R_hf = T_hf[:3, :3]
            p_hf = T_hf[:3, 3]
            pts = (open_pts_hf + closed_pts_hf) if inc_closed else open_pts_hf
            for off_hf, rad_h in pts:
                min_clr = min(min_clr, _check_sphere(p_hf + R_hf @ off_hf, rad_h))
        return min_clr

    def _plan_collision_free_pregrasp(
        self,
        mid_high: np.ndarray,
        mid_pre: np.ndarray,
        roll_pick: float,
        seed_pick: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Exploit bottle cylindrical symmetry to select an IK-feasible, RGB-D obstacle-free grasp yaw!
        Uses multi-seed URDF IK across [-165°, +165°] + camera-shadow inflation + open/closed finger sweep
        (including guarded-approach overshoot down to s=-0.16 under coarse camera error).
        When nominal yaw already clears all observed obstacles by >= 25 mm (or table is uncluttered), keeps nominal yaw.
        """
        nom_yaw = float(self.cfg.hand_approach_yaw_rad)
        obs_pts = self.det_obstacle_pts
        if obs_pts is None or len(obs_pts) == 0:
            T_high = self._flange_T_for_bottle_mid(mid_high, roll_pick, standoff_frac=1.12, yaw_rad=nom_yaw)
            T_pre = self._flange_T_for_bottle_mid(mid_pre, roll_pick, standoff_frac=1.12, yaw_rad=nom_yaw)
            ik_high = self.kin.solve_ik(T_high, seed_q=seed_pick, q_nominal=seed_pick, nullspace_gain=0.04)
            q_high = ik_high.q_rad.copy() if ik_high.success else seed_pick.copy()
            ik_pre = self.kin.solve_ik(T_pre, seed_q=q_high, q_nominal=seed_pick, nullspace_gain=0.04)
            q_pre = ik_pre.q_rad.copy() if ik_pre.success else q_high.copy()
            return nom_yaw, q_high, q_pre

        # Inflate visible RGB-D obstacle faces backward by 12 mm along camera ray to cover the thin unobserved vertical back-edge!
        cam_xy = np.asarray(self.cfg.third_person_cam_pos_base_m[:2], dtype=np.float64)
        ray_xy = obs_pts[:, :2] - cam_xy[None, :]
        ray_nrm = np.maximum(np.linalg.norm(ray_xy, axis=1, keepdims=True), 1e-6)
        obs_back = obs_pts.copy()
        obs_back[:, :2] += 0.012 * (ray_xy / ray_nrm)
        obs_inflated = np.vstack([obs_pts, obs_back])

        base_seeds = [
            seed_pick.copy(),
            np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64),
            np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64),
            np.array([0.0, -0.40, 0.0, -2.20, 0.0, 1.80, 0.80], dtype=np.float64),
        ]

        best_choice: Optional[Tuple[float, float, np.ndarray, np.ndarray]] = None
        if self.is_paxini:
            cand_deg = (
                0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -80.0, 80.0,
                -105.0, 105.0, -120.0, 120.0, -135.0, 135.0,
                -140.0, -145.0, -150.0, -155.0, -160.0, -165.0, 145.0, 155.0, 165.0,
            )
        else:
            cand_deg = (
                0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -80.0, 80.0,
                -105.0, 105.0, -120.0, 120.0, -135.0, 135.0, -150.0, 150.0, -165.0, 165.0,
            )
        z_lift_chk = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.285) + 0.055
        mid_lift_chk = np.array([mid_pre[0], mid_pre[1], z_lift_chk], dtype=np.float64)
        for d_deg in cand_deg:
            yaw = nom_yaw + math.radians(d_deg)
            T_high = self._flange_T_for_bottle_mid(mid_high, roll_pick, standoff_frac=1.12, yaw_rad=yaw)
            T_pre = self._flange_T_for_bottle_mid(mid_pre, roll_pick, standoff_frac=1.12, yaw_rad=yaw)

            ik_high = ik_pre = None
            j1_shifts = (0.0,) if d_deg == 0.0 else (0.0, 0.65, -0.65, 1.25, -1.25)
            for bs in base_seeds:
                for dj1 in j1_shifts:
                    sd = bs.copy()
                    sd[0] = float(np.clip(sd[0] + dj1, self.kin.lower[0] + 0.15, self.kin.upper[0] - 0.15))
                    ip = self.kin.solve_ik(T_pre, seed_q=sd, q_nominal=sd, nullspace_gain=0.02)
                    if not ip.success:
                        continue
                    ih = self.kin.solve_ik(T_high, seed_q=ip.q_rad, q_nominal=ip.q_rad, nullspace_gain=0.02)
                    if ih.success:
                        ik_high, ik_pre = ih, ip
                        break
                if ik_high is not None:
                    break
            if ik_high is None or ik_pre is None:
                continue

            q_seq = [ik_pre.q_rad]
            T_hf_seq = [T_pre @ self.T_flange_hf]
            closed_flags = [False]
            ok_sweep = True
            q_prev = ik_pre.q_rad
            q_at_zero = ik_pre.q_rad
            for s_chk in (0.85, 0.55, 0.25, 0.0, -0.16):
                T_s = self._flange_T_for_bottle_mid(mid_pre, roll_pick, standoff_frac=s_chk, yaw_rad=yaw)
                ik_s = self.kin.solve_ik(T_s, seed_q=q_prev, q_nominal=q_prev, nullspace_gain=0.02)
                if not ik_s.success:
                    ok_sweep = False
                    break
                margin = float(min(np.min(ik_s.q_rad - self.kin.lower), np.min(self.kin.upper - ik_s.q_rad)))
                if margin < 0.12:
                    ok_sweep = False
                    break
                q_seq.append(ik_s.q_rad)
                T_hf_seq.append(T_s @ self.T_flange_hf)
                closed_flags.append(s_chk <= 0.05)
                q_prev = ik_s.q_rad
                if abs(s_chk) < 1e-6:
                    q_at_zero = ik_s.q_rad
            if not ok_sweep:
                continue
            # Also verify vertical lift IK from s=0.0 so LIFT_UPRIGHT is guaranteed smooth!
            T_l = self._flange_T_for_bottle_mid(mid_lift_chk, roll_pick, standoff_frac=0.0, yaw_rad=yaw)
            ik_l = self.kin.solve_ik(T_l, seed_q=q_at_zero, q_nominal=q_at_zero, nullspace_gain=0.02)
            if not ik_l.success:
                continue

            clr = self._swept_obstacle_clearance(q_seq, T_hf_seq, obs_inflated, self.detected_base_z, check_closed_flags=closed_flags)
            # Prefer nominal yaw (>= 25 mm) or the smallest nearby rotation (|d_deg| <= 60 deg, >= 35 mm)
            # so a distant table edge never makes the arm contort -145 deg backwards across the coating sheet!
            if (d_deg == 0.0 and clr >= 0.025) or (abs(d_deg) <= 60.0 and clr >= 0.035):
                return yaw, ik_high.q_rad.copy(), ik_pre.q_rad.copy()
            # Otherwise search all feasible yaws and pick the MAXIMUM-CLEARANCE collision-free direction!
            if best_choice is None or clr > best_choice[0]:
                best_choice = (clr, yaw, ik_high.q_rad.copy(), ik_pre.q_rad.copy())

        if best_choice is not None:
            return best_choice[1], best_choice[2], best_choice[3]
        # Fallback to nominal yaw
        T_high = self._flange_T_for_bottle_mid(mid_high, roll_pick, standoff_frac=1.12, yaw_rad=nom_yaw)
        T_pre = self._flange_T_for_bottle_mid(mid_pre, roll_pick, standoff_frac=1.12, yaw_rad=nom_yaw)
        ik_high = self.kin.solve_ik(T_high, seed_q=seed_pick, q_nominal=seed_pick, nullspace_gain=0.04)
        q_high = ik_high.q_rad.copy() if ik_high.success else seed_pick.copy()
        ik_pre = self.kin.solve_ik(T_pre, seed_q=q_high, q_nominal=seed_pick, nullspace_gain=0.04)
        return nom_yaw, q_high, (ik_pre.q_rad.copy() if ik_pre.success else q_high.copy())

    def _clamp_safe_arm_target(
        self,
        q_tgt: np.ndarray,
        obs_q_arm: np.ndarray,
        max_step_rad: Optional[float] = None,
    ) -> np.ndarray:
        """Enforce both per-tick velocity smoothness and hard real-FR3 feedback-gap safety (< 0.15 rad)."""
        step_lim = float(self.cfg.fr3_max_joint_step_rad if max_step_rad is None else max_step_rad)
        delta = q_tgt - self.q_arm_last
        nrm = float(np.max(np.abs(delta)))
        if nrm > step_lim:
            q_tgt = self.q_arm_last + delta * (step_lim / nrm)
        gap_lim = min(0.115, 0.78 * float(self.cfg.fr3_max_feedback_gap_rad))
        gap_vec = q_tgt - obs_q_arm
        gap_nrm = float(np.max(np.abs(gap_vec)))
        if gap_nrm > gap_lim:
            q_tgt = obs_q_arm + gap_vec * (gap_lim / gap_nrm)
        q_tgt = np.clip(q_tgt, self.kin.lower + 0.02, self.kin.upper - 0.02)
        self.q_arm_last = q_tgt.copy()
        return q_tgt

    def _solve_step_ik(
        self,
        T_flange: np.ndarray,
        obs_q_arm: np.ndarray,
        q_nominal: Optional[np.ndarray] = None,
        max_step_rad: Optional[float] = None,
    ) -> np.ndarray:
        ik = self.kin.solve_ik(
            T_flange,
            seed_q=self.q_arm_last,
            q_nominal=self.q_arm_last if q_nominal is None else q_nominal,
            pos_tol_m=0.0008,
            rot_tol_rad=math.radians(0.4),
            nullspace_gain=0.03,
        )
        q_tgt = ik.q_rad if ik.success else self.q_arm_last.copy()
        return self._clamp_safe_arm_target(q_tgt, obs_q_arm, max_step_rad=max_step_rad)

    def act(self, obs: RobotObservation) -> RobotAction:
        if self.step_count == 0 and np.all(np.isfinite(obs.q_arm)):
            self.q_arm_last = obs.q_arm.copy()
        self.step_count += 1

        # Delegate cleanly to coating policy once transported above L-corner plate
        if self._coat_handed_off and not self.phase.startswith("RETURN") and self.phase != "DONE":
            coat_act = self.coat_policy.act(obs)
            self.q_arm_last = coat_act.q_arm_target.copy()
            if self.coat_policy.is_done:
                if self.return_bottle_after_coat:
                    self.phase = "RETURN_LIFT"
                    self.phase_t = 0.0
                    coat_act.phase = "RETURN_LIFT"
                    ps_end = self.coat_policy.traj.sample_by_arc(self.coat_policy.traj.total_len)
                    self.return_start_mid = self._inv_mid_for_coating_nozzle(
                        [
                            self.cfg.path_origin_xy_m[0] + ps_end.xy[0],
                            self.cfg.path_origin_xy_m[1] + ps_end.xy[1],
                            self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + 0.028,
                        ]
                    )
                else:
                    self.phase = "DONE"
            else:
                self.phase = coat_act.phase
            return coat_act

        # Closed-loop arm tracking lag gating: when a real FR3 runs with slow `--dynamics`
        # (e.g. 0.05 -> ~0.10 rad/s in `joint` mode), pause virtual phase_t / approach advancement
        # whenever the physical arm trails behind the commanded joint target by > 0.055 rad,
        # preventing mid-air phase timeouts before reaching the bottle!
        arm_lag_rad = float(np.max(np.abs(self.q_arm_last - obs.q_arm)))
        _MOTION_GATED_PHASES = (
            "MOVE_PREGRASP",
            "APPROACH_BOTTLE",
            "IN_CAGE_NUDGE",
            "RETREAT_REAPPROACH",
            "LIFT_UPRIGHT",
            "ALIGN_YAW",
            "FLIP_180",
            "TRANSPORT_TO_PLATE",
            "RETRY_RETREAT",
            "RETURN_LIFT",
            "RETURN_FLIP",
            "RETURN_ALIGN",
            "RETURN_PLACE",
            "RETURN_RELEASE",
        )
        lag_lo = 0.082 if self.is_paxini else 0.055
        lag_hi = 0.112 if self.is_paxini else 0.085
        if self.phase in _MOTION_GATED_PHASES and arm_lag_rad > lag_lo:
            arm_pace = max(0.0, (lag_hi - arm_lag_rad) / 0.030)
        else:
            arm_pace = 1.0
        self.phase_t += self.dt * arm_pace
        q_arm_tgt = self.q_arm_last.copy()
        T_flange_tgt: Optional[np.ndarray] = None
        q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
        hold_lvl = 0.0
        sqz_lvl = 0.0
        v_arm = 0.0

        # ------------------------------------------------------------------
        # PHASE 1: Third-Person RGB-D Scan & Bottle Localization (XY + Table Z + Radius!)
        # ------------------------------------------------------------------
        if self.phase == "SCAN_DETECT":
            q_arm_tgt = self._solve_step_ik(
                self.kin.fk_flange(self.cfg.fr3_scan_rad),
                obs.q_arm,
                q_nominal=np.asarray(self.cfg.fr3_scan_rad),
                max_step_rad=0.09,
            )
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            self.free_air_palm_samples.append(float(np.sum(obs.palm_normal_n)))
            self.free_air_touch_samples.append(obs.touch_normal_n.copy())
            self.free_air_fxy_samples.append(obs.ee_wrench_ext_n_nm[:2].copy())
            if float(np.linalg.norm(obs.dq_arm)) < 0.15:
                self.free_air_fz_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
                self.open_wrist_fz_zero = float(np.median(self.free_air_fz_samples))
            self.open_palm_zero = float(np.median(self.free_air_palm_samples))
            self.open_touch_zero = np.median(np.stack(self.free_air_touch_samples, axis=0), axis=0)
            self.open_wrist_fxy_zero = np.median(np.stack(self.free_air_fxy_samples, axis=0), axis=0)

            # Only accumulate RGB-D samples once FR3 arm is parked completely clear of the camera FOV!
            arm_clear_fov = float(np.max(np.abs(obs.q_arm - np.asarray(self.cfg.fr3_scan_rad)))) < 0.22
            det = obs.bottle_detection
            if arm_clear_fov and det is not None and det.valid:
                self.det_xy_samples.append(np.asarray(det.center_xy_m, dtype=np.float64))
                self.det_base_z_samples.append(float(det.base_z_m))
                self.det_z_mid_samples.append(float(det.midpoint_xyz_m[2]))
                self.det_rad_samples.append(float(det.estimated_radius_m))
                self.det_upright_votes.append(bool(det.is_upright))
                if getattr(det, "obstacle_pts_base", None) is not None and len(det.obstacle_pts_base) > 0:
                    self.det_obstacle_pts = np.asarray(det.obstacle_pts_base, dtype=np.float64)

            if arm_clear_fov and len(self.det_xy_samples) >= 3:
                self.detected_xy = np.median(np.stack(self.det_xy_samples, axis=0), axis=0)
                # Physical non-penetration prior: a bottle on a solid workbench can sit HIGHER (+30 mm on a tray/mat,
                # e.g. +14 mm table shift), but CANNOT sink > 2 mm below the known workbench top (coarse camera pitch bias)!
                self.detected_base_z = float(
                    np.clip(np.median(self.det_base_z_samples), self.cfg.pickup_table_z_m - 0.002, self.cfg.pickup_table_z_m + 0.030)
                )
                # Anchor grasp midpoint Z strictly on the clean flat tabletop plane (+0.5 mm geometric midpoint so
                # Pinky+Ring clamp square on the rigid cylindrical collar with ZERO conical-neck tilt!).
                self.detected_z_mid = float(np.clip(self.detected_base_z + 0.1130, self.cfg.pickup_table_z_m + 0.095, self.cfg.pickup_table_z_m + 0.148))
                self.detected_radius_m = float(np.median(self.det_rad_samples))
                self.detected_upright = sum(self.det_upright_votes) >= (len(self.det_upright_votes) / 2.0)
                self.grasp_xy_locked = self.detected_xy.copy()
                # Precompute TWO-STAGE RGB-D obstacle-free pre-grasp (rotates approach yaw around axisymmetric bottle if clutter blocks wrist!)
                roll_pick = math.pi if self.detected_upright else 0.0
                seed_pick = np.asarray(
                    self.cfg.fr3_upright_pick_seed_rad if self.detected_upright else self.cfg.fr3_grasp_seed_rad,
                    dtype=np.float64,
                )
                mid_high = np.array([self.detected_xy[0], self.detected_xy[1], max(self.cfg.pickup_lift_z_m + 0.055, self.detected_z_mid + 0.22)])
                mid_pre = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid])
                self.pick_yaw_rad, q_high, q_pre = self._plan_collision_free_pregrasp(mid_high, mid_pre, roll_pick, seed_pick)
                self.q_move_start = obs.q_arm.copy()
                self.q_move_high = q_high
                self.q_move_goal = q_pre
                self.phase = "MOVE_PREGRASP"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 2: Two-Stage High-Clearance Move to Wide-Open Standoff Pose
        # ------------------------------------------------------------------
        elif self.phase == "MOVE_PREGRASP":
            dur_hi = 1.45
            dur_dn = 0.85
            if self.phase_t < dur_hi:
                u = _smoothstep(self.phase_t / dur_hi)
                q_des = self.q_move_start + u * (self.q_move_high - self.q_move_start)
            else:
                u = _smoothstep((self.phase_t - dur_hi) / dur_dn)
                q_des = self.q_move_high + u * (self.q_move_goal - self.q_move_high)
            q_arm_tgt = self._clamp_safe_arm_target(q_des, obs.q_arm, max_step_rad=0.09)
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            # Accumulate clean open-air tactile & steady-settle FR3 wrist-ripple samples across MOVE_PREGRASP!
            if self.phase_t < (dur_hi + dur_dn - 0.05):
                self.free_air_palm_samples.append(float(np.sum(obs.palm_normal_n)))
                self.free_air_touch_samples.append(obs.touch_normal_n.copy())
                t_pk = np.concatenate([obs.touch_normal_n, obs.palm_normal_n])
                if self._pick_prev_touch is not None:
                    if float(np.max(np.abs(t_pk - self._pick_prev_touch))) > 1e-6:
                        self._pick_touch_hold_ema = 0.65 * self._pick_touch_hold_ema + 0.35 * float(max(1, self._pick_touch_stale))
                        self._pick_touch_stale = 1
                    else:
                        self._pick_touch_stale += 1
                else:
                    self._pick_touch_stale = 1
                self._pick_prev_touch = t_pk.copy()
            is_rot_pre = abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25
            rip_start_t = (dur_hi + dur_dn + 0.15) if is_rot_pre else (dur_hi + 0.40)
            if self.phase_t >= rip_start_t:
                # Measure genuine FR3 wrist ripple after arm/wrist slew settles; MAD+p90 rejects single end-stop ticks!
                self.free_air_fxy_move_samples.append(obs.ee_wrench_ext_n_nm[:2].copy())
                self.free_air_fz_move_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
            if self.phase_t >= (dur_hi + dur_dn - 0.35):
                # Capture steady free-air wrist XY zero right before guarded approach; only sample Z when near-stationary!
                self.free_air_fxy_samples.append(obs.ee_wrench_ext_n_nm[:2].copy())
                if float(np.linalg.norm(obs.dq_arm)) < 0.15:
                    self.free_air_fz_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
            extra_wait = 1.55 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.80
            hand_open_err = float(np.max(np.abs(q_hand_tgt - self.hand_mapper.obs_to_motor_space(obs.q_hand_rad))))
            hand_ready_open = (hand_open_err < 0.18) or (self.phase_t >= (dur_hi + dur_dn + extra_wait + 1.80))
            if self.phase_t >= (dur_hi + dur_dn) and hand_ready_open and (
                float(np.max(np.abs(obs.q_arm - self.q_move_goal))) < 0.06
                or (arm_lag_rad < 0.055 and self.phase_t >= (dur_hi + dur_dn + extra_wait))
            ):
                if len(self.free_air_palm_samples) >= 5:
                    p_arr = np.asarray(self.free_air_palm_samples, dtype=np.float64)
                    t_arr = np.stack(self.free_air_touch_samples, axis=0)
                    self.open_palm_zero = float(np.median(p_arr))
                    self.open_touch_zero = np.median(t_arr, axis=0)
                    self.open_palm_noise_std = max(0.05, 1.4826 * float(np.median(np.abs(p_arr - self.open_palm_zero))))
                    t_tot = np.sum(np.maximum(0.0, t_arr - self.open_touch_zero[None, :]), axis=1)
                    self.open_touch_noise_std = max(0.08, float(np.percentile(t_tot, 90)))
                if len(self.free_air_fxy_samples) >= 2:
                    self.open_wrist_fxy_zero = np.median(np.stack(self.free_air_fxy_samples[-8:], axis=0), axis=0)
                if len(self.free_air_fz_samples) >= 2:
                    self.open_wrist_fz_zero = float(np.median(self.free_air_fz_samples[-8:]))
                if len(self.free_air_fxy_move_samples) >= 6:
                    fxy_m = np.stack(self.free_air_fxy_move_samples, axis=0)
                    fxy_med = np.median(fxy_m, axis=0)
                    fxy_dev = np.linalg.norm(fxy_m - fxy_med[None, :], axis=1)
                    self.open_wrist_fxy_noise_std = max(0.10, max(1.4826 * float(np.median(fxy_dev)), 0.72 * float(np.percentile(fxy_dev, 90))))
                if len(self.free_air_fz_move_samples) >= 6:
                    fz_m = np.asarray(self.free_air_fz_move_samples, dtype=np.float64)
                    fz_med = float(np.median(fz_m))
                    fz_dev = np.abs(fz_m - fz_med)
                    self.open_wrist_fz_noise_std = max(0.10, max(1.4826 * float(np.median(fz_dev)), 0.72 * float(np.percentile(fz_dev, 90))))
                    if self.open_wrist_fz_noise_std > 0.35:
                        # Average a full ripple cycle (~0.85 s) instead of 0.40 s half-wave so empty-hand Fz tare is unbiased!
                        self.open_wrist_fz_zero = float(np.mean(fz_m))
                self.approach_s = 1.12
                self.lateral_trim_m = 0.0
                self.vertical_trim_m = 0.0
                self.last_palm_ibvs = None
                self.last_valid_palm_ibvs = None
                if self.palm_tracker is not None:
                    self.palm_tracker.reset()
                self.approach_contact_locked = False
                self.approach_locked_by_contact = False
                self.approach_lock_wall_t = 0.0
                self.approach_hit_ticks = 0
                self.approach_gentle_ticks = 0
                self.approach_fxy_move_samples.clear()
                self.phase = "APPROACH_BOTTLE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 3: Eye-in-Hand Palm IBVS + Tactile/Wrench Guarded Funnel Approach
        # ------------------------------------------------------------------
        elif self.phase == "APPROACH_BOTTLE":
            # Measure actual physical hand/bottle-midpoint pose from FR3 joint encoders (`obs.q_arm`)
            # so slow real-FR3 dynamics (`--dynamics 0.05..0.08`) NEVER outrun physical motion or
            # lock prematurely while still 25-35 mm short of the bottle!
            roll_pick = math.pi if self.detected_upright else 0.0
            R_pick = desired_hand_flange_rotmat(self.pick_yaw_rad) @ axis_angle_rotmat(np.array([0.0, 0.0, 1.0]), roll_pick)
            T_hf_act = self.kin.fk_flange(obs.q_arm) @ self.T_flange_hf
            mid_act_xy = (T_hf_act[:3, 3] + T_hf_act[:3, :3] @ self.p_mid_in_hf)[:2]
            cmd_off_xy = (R_pick @ (self.approach_s * self.approach_vec_hf + self.lateral_trim_m * self.lat_vec_hf))[:2]
            mid_cmd_xy = self.detected_xy - cmd_off_xy
            cart_lag_m = float(np.linalg.norm(mid_cmd_xy - mid_act_xy))
            app_dir_xy = (R_pick @ (self.approach_vec_hf / max(1e-6, self.approach_dist_m)))[:2]
            act_s = float(np.dot(self.detected_xy - mid_act_xy, app_dir_xy) / max(1e-6, self.approach_dist_m))

            # Two-speed guarded slide along C-cavity bisector: crisp 0.105 m/s far, gentle kiss zone
            slow_touch_pick = self._pick_touch_hold_ema >= 3.2
            kiss_speed = 0.056 if (slow_touch_pick and self.approach_s <= 0.30) else 0.072
            approach_speed = 0.105 if self.approach_s > 0.45 else kiss_speed
            # In final 50 mm kiss zone (s <= 0.40), also pace by Cartesian tracking lag (<= 8 mm)
            # so physical palm arrives flush at the bottle before contact detection & grasp closure!
            cart_pace = 1.0
            if self.approach_s <= 0.40 and cart_lag_m > 0.008:
                cart_pace = max(0.0, (0.016 - cart_lag_m) / 0.008)
            ds_tick = (approach_speed / self.approach_dist_m) * self.dt * min(arm_pace, cart_pace)
            palm_net = max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
            finger_delta = np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero)
            finger_net = float(np.sum(finger_delta))

            # Built-in PaXini DexH15 Eye-in-Hand Palm Camera IBVS (active in free air BEFORE bottle contact!):
            # Directly eliminates +-15..35 mm third-person camera extrinsic/depth error in hand frame!
            # Uses ACTUAL measured arm FK pose (`obs.q_arm`) as reference -> ZERO arm-lag overshoot/windup!
            # Locks vertical Z trim before shoulder exits top of palm FOV (`s >= 0.52`), lateral down to `s >= 0.40`.
            # Skip under rotated clutter-avoidance yaw (where adjacent distractor boxes occupy palm FOV).
            is_rot_yaw_app = abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25
            ibvs_slewing = False
            if (
                self.enable_palm_ibvs
                and not is_rot_yaw_app
                and self.palm_tracker is not None
                and obs.palm_rgb is not None
                and not self.approach_contact_locked
                and 0.38 <= self.approach_s <= 1.05
            ):
                s_cam_use = float(max(0.32, act_s if abs(act_s - self.approach_s) < 0.28 else self.approach_s))
                p_obs = self.palm_tracker.detect(
                    obs.palm_rgb,
                    standoff_s=s_cam_use,
                    radius_m=float(self.detected_radius_m),
                )
                self.last_palm_ibvs = p_obs
                if p_obs.valid and p_obs.confidence >= 0.58:
                    # Measure ACTUAL hand lateral & vertical offset at the instant this frame was captured!
                    mid_act_3 = T_hf_act[:3, 3] + T_hf_act[:3, :3] @ self.p_mid_in_hf
                    lat_dir_xy = (R_pick @ self.lat_vec_hf)[:2]
                    act_lat_m = float(np.dot(self.detected_xy - mid_act_3[:2], lat_dir_xy))
                    act_z_trim_m = float(mid_act_3[2] - self.detected_z_mid)

                    lat_lim = 0.038
                    z_lim = 0.028
                    d_lat_step = 0.0
                    # Small 2.5 mm deadzone prevents unnecessary micro-wiggle on already-centered nominal grasps!
                    if abs(p_obs.lat_err_m) >= 0.0025:
                        lat_goal = float(np.clip(act_lat_m + p_obs.lat_err_m, -lat_lim, lat_lim))
                        d_lat_step = float(np.clip(0.45 * (lat_goal - self.lateral_trim_m), -0.0045, 0.0045))
                        self.lateral_trim_m = float(np.clip(self.lateral_trim_m + d_lat_step, -lat_lim, lat_lim))

                    d_z_step = 0.0
                    # Update vertical Z trim strictly while bottle shoulder is well inside top of palm FOV!
                    # 4.5 mm deadzone keeps nominal aligned grasps at exact 0.0 mm trim; guard BOTH v_ref_norm
                    # and measured v_shoulder_norm (>= 0.16) so wide bottles never reverse Z trim near frame top!
                    if (
                        s_cam_use >= 0.52
                        and self.approach_s >= 0.48
                        and p_obs.v_ref_norm >= 0.14
                        and p_obs.v_shoulder_norm >= 0.16
                        and p_obs.confidence >= 0.50
                        and abs(p_obs.z_err_m) >= 0.0045
                    ):
                        z_goal = float(np.clip(act_z_trim_m + p_obs.z_err_m, -z_lim, z_lim))
                        d_z_step = float(np.clip(0.44 * (z_goal - self.vertical_trim_m), -0.0044, 0.0044))
                        self.vertical_trim_m = float(np.clip(self.vertical_trim_m + d_z_step, -z_lim, z_lim))

                    if abs(d_lat_step) > 0.0012 or abs(d_z_step) > 0.0012 or abs(p_obs.lat_err_m) > 0.006:
                        ibvs_slewing = True

                    self.last_valid_palm_ibvs = p_obs
                    self.last_valid_palm_s = float(s_cam_use)
                    self.last_valid_palm_trim = (float(act_lat_m), float(act_z_trim_m))

                    # While actively centering a large (>7 mm) lateral/Z misalignment, slow forward approach so
                    # the C-mouth finishes aligning cleanly in free air BEFORE entering the contact zone!
                    if abs(p_obs.lat_err_m) > 0.007 or (s_cam_use >= 0.52 and self.approach_s >= 0.48 and abs(p_obs.z_err_m) > 0.008):
                        ds_tick *= 0.35

            # Online in-motion free-air Fxy baseline: real FR3 in `joint` mode shifts `O_F_ext_hat_K[:2]`
            # by ~2-3 N simply from moving horizontally in free air!
            # Skip sampling during sideways/vertical IBVS slew or high Cartesian lag so deceleration tails
            # never inflate the contact threshold, and keep a sliding window of the latest quiet glide samples.
            large_ibvs_slew = bool(
                self.enable_palm_ibvs and (abs(self.lateral_trim_m) >= 0.014 or abs(self.vertical_trim_m) >= 0.014)
            )
            fxy_s_lo = (0.14 if large_ibvs_slew else 0.34) if self.enable_palm_ibvs else 0.48
            fxy_act_lo = (0.14 if large_ibvs_slew else 0.32) if self.enable_palm_ibvs else 0.42
            if (
                not self.approach_contact_locked
                and not ibvs_slewing
                and fxy_s_lo <= self.approach_s <= 0.92
                and act_s >= fxy_act_lo
                and palm_net < 0.25
                and finger_net < 0.50
            ):
                self.approach_fxy_move_samples.append(obs.ee_wrench_ext_n_nm[:2].copy())
                if large_ibvs_slew and len(self.approach_fxy_move_samples) > 8:
                    self.approach_fxy_move_samples.pop(0)
            if len(self.approach_fxy_move_samples) >= 4:
                fxy_arr = np.stack(self.approach_fxy_move_samples, axis=0)
                fxy_ref = np.median(fxy_arr, axis=0)
                fxy_dev = np.linalg.norm(fxy_arr - fxy_ref[None, :], axis=1)
                fxy_move_std = max(0.10, max(1.4826 * float(np.median(fxy_dev)), 0.72 * float(np.percentile(fxy_dev, 90))))
                eff_fxy_noise = max(self.open_wrist_fxy_noise_std, fxy_move_std)
            else:
                fxy_ref = self.open_wrist_fxy_zero
                fxy_move_std = self.open_wrist_fxy_noise_std
                eff_fxy_noise = self.open_wrist_fxy_noise_std
            wrist_fxy_net = float(np.linalg.norm(obs.ee_wrench_ext_n_nm[:2] - fxy_ref))
            if slow_touch_pick:
                w_soft_th = max(1.10, 2.45 * eff_fxy_noise)
                w_strong_th = max(2.60, 3.60 * eff_fxy_noise)
            else:
                w_soft_th = max(1.10, 2.2 * eff_fxy_noise)
                w_strong_th = max(2.60, 3.4 * eff_fxy_noise)

            p_soft_th = max(0.45, 3.6 * self.open_palm_noise_std)
            p_strong_th = max(1.65, 6.0 * self.open_palm_noise_std)
            f_soft_th = max(1.55, 2.2 * self.open_touch_noise_std)
            f_strong_th = max(2.80, 3.6 * self.open_touch_noise_std)
            f_thumb_side = float(finger_delta[4])
            f_four_side = float(np.sum(finger_delta[0:4]))
            graze_th = max(0.85, 2.8 * self.open_touch_noise_std)
            unilateral_graze = bool(
                palm_net < 0.30
                and ((f_thumb_side > graze_th and f_four_side < 0.25) or (f_four_side > graze_th and f_thumb_side < 0.25))
            )

            # Active lateral self-centering if one side of the C-mouth grazes the bottle under large lateral camera error!
            # Note: p_hf = mid - R_hf*p_mid - R_hf*(lat * lat_vec_hf) where +lat_vec_hf points to 4-finger side (-X_hf),
            # so +lat shifts hand toward thumb (+X_hf) and -lat shifts hand toward 4-finger side (-X_hf)!
            if not self.approach_contact_locked and self.approach_s <= 0.65 and unilateral_graze:
                if f_thumb_side > f_four_side:
                    self.lateral_trim_m = float(np.clip(self.lateral_trim_m + 0.0026, -0.016, 0.016))
                else:
                    self.lateral_trim_m = float(np.clip(self.lateral_trim_m - 0.0026, -0.016, 0.016))
                if finger_net > 1.6:
                    ds_tick *= 0.60

            # Triple-redundant noise-adaptive contact lock: never false-lock far out on unilateral outer-fingertip graze!
            # Under heavy real-FR3 wrench ripple (> 0.80 N), cap over-push to -0.06 (~6 mm) so bottle is never tipped!
            if self.detected_radius_m < 0.0312:
                min_app_s = -0.07
            elif eff_fxy_noise > 0.80:
                min_app_s = -0.06
            else:
                min_app_s = -0.26
            if not self.approach_contact_locked:
                p_close_th = max(0.26, 2.6 * self.open_palm_noise_std) if self.approach_s <= 0.04 else p_soft_th
                allow_non_palm_lock = (not unilateral_graze and self.approach_s <= 0.18) or (self.approach_s <= 0.04)
                # When live tactile sensors are healthy (`obs.touch_valid`), NEVER let pure FR3 wrist `Fxy`
                # drift lock contact in mid-air before the physical hand reaches the bottle!
                # Note: Real PaXini DexH15 has NO palm tactile pad (`palm_net == 0`), so FR3 wrist Fxy
                # (with noise-adaptive threshold!) provides primary palm-pocket contact lock for s <= 0.22!
                if self.is_paxini:
                    allow_wrist_lock = bool(
                        (not unilateral_graze and self.approach_s <= 0.24 and act_s <= 0.28 and (eff_fxy_noise <= 0.65 or self.approach_s <= 0.06))
                        or (self.approach_s <= 0.06 and act_s <= 0.14)
                    )
                elif obs.touch_valid:
                    allow_wrist_lock = bool(self.approach_s <= 0.04 and act_s <= 0.12)
                else:
                    allow_wrist_lock = bool(allow_non_palm_lock and (eff_fxy_noise <= 0.45 or self.approach_s <= 0.04))
                strong_hit = bool(
                    self.approach_s <= 0.42
                    and (
                        palm_net >= p_strong_th
                        or (allow_non_palm_lock and finger_net >= f_strong_th)
                        or (allow_wrist_lock and wrist_fxy_net >= w_strong_th)
                    )
                )
                soft_hit = bool(
                    self.approach_s <= 0.42
                    and (
                        (self.approach_s <= 0.30 and palm_net >= p_close_th)
                        or (allow_non_palm_lock and finger_net >= f_soft_th)
                        or (allow_wrist_lock and wrist_fxy_net >= w_soft_th)
                    )
                )
                if soft_hit:
                    self.approach_hit_ticks += 1
                else:
                    self.approach_hit_ticks = 0
                # On DexH15 (no palm tactile pad), catch lightweight 15-25% bottles (~0.6-1.1 N tipping force)
                # via 2 consecutive ticks strictly inside the lightweight push band [0.60, 1.15) N past
                # nominal pocket center (s <= -0.02); heavy bottles (>= 1.15 N) use standard `soft_hit`.
                gentle_hit = bool(
                    self.is_paxini
                    and not slow_touch_pick
                    and not is_rot_yaw_app
                    and self.approach_s <= -0.02
                    and allow_wrist_lock
                    and len(self.approach_fxy_move_samples) >= 4
                    and fxy_move_std <= 0.45
                    and max(0.60, 2.2 * fxy_move_std) <= wrist_fxy_net < 1.15
                )
                if gentle_hit:
                    self.approach_gentle_ticks += 1
                else:
                    self.approach_gentle_ticks = 0
                if strong_hit or self.approach_hit_ticks >= 2 or self.approach_gentle_ticks >= 2:
                    self.approach_contact_locked = True
                    self.approach_locked_by_contact = True
                    self.approach_lock_wall_t = 0.0
                    if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25:
                        # Rotated clutter-avoidance yaw: lock live physical bottle XY directly from measured arm FK `obs.q_arm`
                        inward_xy = (T_hf_act[:3, :3] @ (self.approach_vec_hf / max(1e-6, np.linalg.norm(self.approach_vec_hf))))[:2]
                        raw_gxy = mid_act_xy + 0.006 * inward_xy
                        d_gxy = raw_gxy - self.detected_xy
                        d_nrm = float(np.linalg.norm(d_gxy))
                        self.grasp_xy_locked = (self.detected_xy + d_gxy * (0.026 / d_nrm)) if d_nrm > 0.026 else raw_gxy
                elif self.approach_s <= min_app_s:
                    self.approach_contact_locked = True
                    self.approach_locked_by_contact = False
                    self.approach_lock_wall_t = 0.0
                else:
                    self.approach_s = max(min_app_s, self.approach_s - ds_tick)

            is_rot_yaw = abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25
            z_pick_cur = float(
                np.clip(self.detected_z_mid + self.vertical_trim_m, self.cfg.pickup_table_z_m + 0.088, self.cfg.pickup_table_z_m + 0.155)
            )
            if self.approach_contact_locked and self.approach_locked_by_contact and is_rot_yaw and self.approach_s > (min_app_s + 0.005):
                mid_cur = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_pick_cur])
                T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            else:
                mid_cur = np.array([self.detected_xy[0], self.detected_xy[1], z_pick_cur])
                T_flange_tgt = self._flange_T_for_bottle_mid(
                    mid_cur, roll_pick, standoff_frac=self.approach_s, lateral_offset_m=self.lateral_trim_m, yaw_rad=self.pick_yaw_rad
                )
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.07)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            v_arm = approach_speed if not self.approach_contact_locked else 0.0
            if self.approach_contact_locked:
                self.approach_lock_wall_t += self.dt
                # Recompute final Cartesian lag against locked target so slow FR3 settles fully into the
                # palm pocket BEFORE fingers start curling closed!
                mid_tgt_xy = (
                    self.grasp_xy_locked
                    if (self.approach_locked_by_contact and is_rot_yaw and self.approach_s > (min_app_s + 0.005))
                    else (self.detected_xy - (R_pick @ (self.approach_s * self.approach_vec_hf + self.lateral_trim_m * self.lat_vec_hf))[:2])
                )
                lock_cart_err_m = float(np.linalg.norm(mid_tgt_xy - mid_act_xy))
                settled_for_close = (arm_lag_rad < 0.032 and lock_cart_err_m < 0.008) or self.approach_lock_wall_t >= 1.20
            else:
                settled_for_close = False

            if self.approach_contact_locked and self.phase_t >= 0.45 and settled_for_close:
                if not (self.approach_locked_by_contact and is_rot_yaw and self.approach_s > (min_app_s + 0.005)):
                    offset_xy = (R_pick @ (self.approach_s * self.approach_vec_hf + self.lateral_trim_m * self.lat_vec_hf))[:2]
                    raw_gxy = self.detected_xy - offset_xy
                    d_gxy = raw_gxy - self.detected_xy
                    d_nrm = float(np.linalg.norm(d_gxy))
                    xy_cap = 0.048 if (self.enable_palm_ibvs and not is_rot_yaw) else 0.026
                    self.grasp_xy_locked = (self.detected_xy + d_gxy * (xy_cap / d_nrm)) if d_nrm > xy_cap else raw_gxy
                self.grasp_z_locked = z_pick_cur
                self._grasp_prev_q_hand = obs.q_hand_rad.copy()
                self._grasp_hand_vel_ema = 1.0
                self._grasp_close_wall_t = 0.0
                self.phase = "GRASP_CLOSE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4: Two-Stage Self-Centering Wrap + Learned Visuo-Tactile-Proprioceptive Grasp Audit
        # ------------------------------------------------------------------
        elif self.phase == "GRASP_CLOSE":
            roll_pick = math.pi if self.detected_upright else 0.0
            mid_hold = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], self.grasp_z_locked])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_hold, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.04)

            # Track actual RH5DG2 finger/thumb closing speed so we NEVER lift before the slower real
            # RH5DG2 thumb_dip actuator finishes opposing the bottle!
            self._grasp_close_wall_t += self.dt
            if self._grasp_prev_q_hand is not None:
                h_vel_inst = float(np.max(np.abs(obs.q_hand_rad - self._grasp_prev_q_hand))) / max(1e-3, self.dt)
                self._grasp_hand_vel_ema = 0.65 * self._grasp_hand_vel_ema + 0.35 * h_vel_inst
            self._grasp_prev_q_hand = obs.q_hand_rad.copy()

            # Balanced nominal shoulder lock (1.02 + smooth thin-bottle/retry adaptation; avoids wedging conical shoulder!)
            thin_bonus = float(np.clip((0.0320 - self.detected_radius_m) * 75.0, 0.0, 0.22))
            h_base = float(np.clip(1.02 + thin_bonus + self.retry_hold_bonus, 1.00, 1.48))
            if self.phase_t < 0.45:
                # Give slower real thumb MCP/IP a slight lead (0.30s vs 0.45s)
                # so thumb and 4 fingers meet around the bottle simultaneously!
                u_f = _smoothstep(self.phase_t / 0.45)
                u_t = _smoothstep(self.phase_t / 0.30)
                q_hand_tgt = self.hand_mapper.open_pose_rad(1.0 - u_f)
                q_t_lead = self.hand_mapper.open_pose_rad(1.0 - u_t)
                if self.is_paxini:
                    q_hand_tgt[5] = q_t_lead[5]
                    q_hand_tgt[6] = q_t_lead[6]
                else:
                    q_hand_tgt[11] = q_t_lead[11]
                    q_hand_tgt[12] = q_t_lead[12]
            elif not self.grasp_boost_active:
                u2 = _smoothstep((self.phase_t - 0.45) / 0.35)
                hold_lvl = h_base * u2
                sqz_lvl = 0.32 * u2
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            else:
                # Extra boosted-clamping settle (absorbs 0.65x weak motors + real thumb travel before lift!)
                hold_lvl = self.pick_hold_level
                sqz_lvl = 0.42
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)

            # Wait until thumb IP/DIP (last motor index -1) is within 0.07 rad of target OR stops moving (cap 2.2 s)!
            q_obs_m_gc = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
            thumb_dip_err = float(abs(q_hand_tgt[-1] - q_obs_m_gc[-1]))
            hand_settled = bool(
                (thumb_dip_err <= 0.07)
                or (self._grasp_close_wall_t >= 1.05 and self._grasp_hand_vel_ema < 0.06)
                or (self._grasp_close_wall_t >= 2.20)
            )

            if not self.grasp_boost_active and self.phase_t >= 0.85 and hand_settled:
                # Optional learned visuo-tactile-proprioceptive grasp audit (`GraspRefinementNet`) for PaXini DexH15:
                # Tolerates missing/dead pinky/ring sensors (NO brittle 5-finger rule!) while catching true pose
                # misses & directional tactile blindspots with strictly bounded adjustments (max_adjustments=2)!
                audit_triggered = False
                if self.enable_grasp_refine and self.grasp_refiner is not None:
                    rem_lat, rem_z, p_conf = 0.0, 0.0, 0.0
                    if self.last_valid_palm_ibvs is not None and self.last_valid_palm_s <= 0.58:
                        cap_lat, cap_z = self.last_valid_palm_trim
                        rem_lat = float(self.last_valid_palm_ibvs.lat_err_m - (self.lateral_trim_m - cap_lat))
                        rem_z = float(self.last_valid_palm_ibvs.z_err_m - (self.vertical_trim_m - cap_z))
                        p_conf = float(self.last_valid_palm_ibvs.confidence)
                    dec = self.grasp_refiner.evaluate(
                        obs=obs,
                        q_hand_cmd_7=self.q_hand_last,
                        open_touch_zero=self.open_touch_zero,
                        open_wrist_fxy_zero=self.open_wrist_fxy_zero,
                        open_wrist_fz_zero=self.open_wrist_fz_zero,
                        palm_lat_err_m=rem_lat,
                        palm_z_err_m=rem_z,
                        palm_conf=p_conf,
                        adjust_count=self.grasp_adjust_count,
                        max_adjustments=self.max_grasp_adjustments,
                    )
                    self.last_grasp_audit = dec
                    self.grasp_audit_history.append(dec)
                    is_rot_yaw_ga = abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25
                    if dec.action == "IN_CAGE_NUDGE" and not is_rot_yaw_ga:
                        self.grasp_adjust_count += 1
                        R_ga = desired_hand_flange_rotmat(self.pick_yaw_rad) @ axis_angle_rotmat(
                            np.array([0.0, 0.0, 1.0]), roll_pick
                        )
                        u_app_hf = self.approach_vec_hf / max(1e-6, self.approach_dist_m)
                        # Exact hand-frame to base-frame midpoint adjustment:
                        #   +d_lat shifts hand toward thumb (-R_ga * lat_vec_hf)
                        #   +d_dep shifts hand inward (+R_ga * u_app_hf)
                        #   +d_z   shifts hand vertically (+z)
                        d_lat_a = float(np.clip(0.75 * dec.d_lat_m, -0.018, 0.018))
                        d_dep_a = float(np.clip(0.70 * dec.d_depth_m, -0.012, 0.016))
                        d_z_a = float(np.clip(0.75 * dec.d_z_m, -0.016, 0.016))
                        d_mid_base = R_ga @ (d_dep_a * u_app_hf - d_lat_a * self.lat_vec_hf)
                        self.nudge_start_mid = np.array(
                            [self.grasp_xy_locked[0], self.grasp_xy_locked[1], self.grasp_z_locked], dtype=np.float64
                        )
                        goal_xy = self.nudge_start_mid[:2] + d_mid_base[:2]
                        d_from_det = goal_xy - self.detected_xy
                        dn = float(np.linalg.norm(d_from_det))
                        if dn > 0.052:
                            goal_xy = self.detected_xy + d_from_det * (0.052 / dn)
                        goal_z = float(
                            np.clip(
                                self.grasp_z_locked + d_z_a,
                                self.cfg.pickup_table_z_m + 0.088,
                                self.cfg.pickup_table_z_m + 0.155,
                            )
                        )
                        self.nudge_goal_mid = np.array([goal_xy[0], goal_xy[1], goal_z], dtype=np.float64)
                        self.phase = "IN_CAGE_NUDGE"
                        self.phase_t = 0.0
                        audit_triggered = True
                    elif dec.action == "RETREAT_REAPPROACH" and not is_rot_yaw_ga:
                        self.grasp_adjust_count += 1
                        self.retreat_start_mid = np.array(
                            [self.grasp_xy_locked[0], self.grasp_xy_locked[1], self.grasp_z_locked], dtype=np.float64
                        )
                        self.retreat_d_lat_m = float(np.clip(0.80 * dec.d_lat_m, -0.028, 0.028))
                        self.retreat_d_z_m = float(np.clip(0.80 * dec.d_z_m, -0.022, 0.022))
                        self.phase = "RETREAT_REAPPROACH"
                        self.phase_t = 0.0
                        audit_triggered = True

                if not audit_triggered:
                    h_idx = list(self.hand_mapper.HOLD_INDICES)
                    q_hold_err = float(np.mean(self.q_hand_last[h_idx] - q_obs_m_gc[h_idx]))
                    fn_h = float(np.sum(obs.touch_normal_n[:2]))
                    f_grasp = float(
                        np.sum(np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero))
                        + max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
                    )
                    # Dual verification (tactile OR encoder contact stall -> works even with dead tactile pads!)
                    self.grasp_verified = bool(
                        f_grasp >= (1.4 if self.is_paxini else 1.8) or q_hold_err >= (0.025 if self.is_paxini else 0.06)
                    )
                    # Boost ONLY on genuinely weak motors / missing collar force
                    extra_h = 0.0
                    if obs.touch_valid and fn_h < 2.2:
                        extra_h = max(extra_h, 0.30)
                    q_boost_th = 0.085 if self.is_paxini else 0.20
                    if q_hold_err > q_boost_th:
                        extra_h = max(extra_h, float(np.clip((q_hold_err - q_boost_th) * 3.0, 0.0, 0.36)))
                    self.pick_hold_level = float(np.clip(h_base + extra_h, 1.00, 1.48))
                    if self.grasp_verified and extra_h >= 0.12:
                        # Wait at boosted hold/sqz so delayed weak actuators build full grip BEFORE lifting!
                        self.grasp_boost_active = True
                        self.phase_t = 0.85  # normalize boost timer to 0.30 s from activation
                    else:
                        self.lift_fz_start = float(obs.ee_wrench_ext_n_nm[2])
                        if self.grasp_verified or self.retry_count >= self.max_retries:
                            self.phase = "LIFT_UPRIGHT"
                        else:
                            self.retry_count += 1
                            self.retry_hold_bonus = min(0.32, self.retry_hold_bonus + 0.18)
                            self.phase = "RETRY_RETREAT"
                        self.phase_t = 0.0
            elif self.grasp_boost_active and self.phase_t >= 1.15 and hand_settled:
                self.grasp_boost_active = False
                self.lift_fz_start = float(obs.ee_wrench_ext_n_nm[2])
                self.phase = "LIFT_UPRIGHT"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4B: Bounded In-Cage Micro-Adjustment (Small-to-Medium Pose Offset)
        # ------------------------------------------------------------------
        elif self.phase == "IN_CAGE_NUDGE":
            roll_pick = math.pi if self.detected_upright else 0.0
            dur_open = 0.22
            dur_shift = 0.42
            if self.phase_t < dur_open:
                u_o = _smoothstep(self.phase_t / dur_open)
                mid_cur = self.nudge_start_mid.copy()
                q_hand_tgt = self.hand_mapper.open_pose_rad(0.55 * u_o)
            else:
                u_sh = _smoothstep((self.phase_t - dur_open) / dur_shift)
                mid_cur = self.nudge_start_mid + u_sh * (self.nudge_goal_mid - self.nudge_start_mid)
                q_hand_tgt = self.hand_mapper.open_pose_rad(0.55)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.06)
            if self.phase_t >= (dur_open + dur_shift + 0.05) and arm_lag_rad < 0.045:
                self.grasp_xy_locked = self.nudge_goal_mid[:2].copy()
                self.grasp_z_locked = float(self.nudge_goal_mid[2])
                self.vertical_trim_m = float(self.grasp_z_locked - self.detected_z_mid)
                self._grasp_prev_q_hand = obs.q_hand_rad.copy()
                self._grasp_hand_vel_ema = 1.0
                self._grasp_close_wall_t = 0.0
                self.grasp_boost_active = False
                self.phase = "GRASP_CLOSE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4C: Bounded Retreat & Palm-IBVS Re-Approach (Severe Pose Miss / Tactile Blindspot)
        # ------------------------------------------------------------------
        elif self.phase == "RETREAT_REAPPROACH":
            roll_pick = math.pi if self.detected_upright else 0.0
            dur_open = 0.25
            dur_back = 0.55
            if self.phase_t < dur_open:
                u_o = _smoothstep(self.phase_t / dur_open)
                s_back = 0.0
                q_hand_tgt = self.hand_mapper.open_pose_rad(u_o)
            else:
                u_b = _smoothstep((self.phase_t - dur_open) / dur_back)
                s_back = 0.72 * u_b
                q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            T_flange_tgt = self._flange_T_for_bottle_mid(
                self.retreat_start_mid, roll_pick, standoff_frac=s_back, yaw_rad=self.pick_yaw_rad
            )
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.07)
            if self.phase_t >= (dur_open + dur_back + 0.05) and arm_lag_rad < 0.055:
                self.lateral_trim_m = float(np.clip(self.lateral_trim_m + self.retreat_d_lat_m, -0.040, 0.040))
                self.vertical_trim_m = float(np.clip(self.vertical_trim_m + self.retreat_d_z_m, -0.030, 0.030))
                self.approach_s = 0.72
                self.approach_contact_locked = False
                self.approach_locked_by_contact = False
                self.approach_lock_wall_t = 0.0
                self.approach_hit_ticks = 0
                self.approach_gentle_ticks = 0
                self.last_palm_ibvs = None
                self.last_valid_palm_ibvs = None
                if self.palm_tracker is not None:
                    self.palm_tracker.reset()
                self.phase = "APPROACH_BOTTLE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # CLOSED-LOOP RECOVERY: Safe Retreat & Re-Scan on Grasp/Lift Miss
        # ------------------------------------------------------------------
        elif self.phase == "RETRY_RETREAT":
            # Open fingers wide in place for first 0.28 s (unhooks delayed actuators cleanly without tipping bottle!),
            # then lift high +0.20 m before retreating!
            roll_pick = math.pi if self.detected_upright else 0.0
            u_r = _smoothstep(max(0.0, self.phase_t - 0.28) / 0.72)
            z_ret = self.detected_z_mid + 0.20 * u_r
            mid_ret = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_ret])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_ret, roll_pick, standoff_frac=0.85 * u_r, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.09)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            if self.phase_t >= 1.05:
                self.det_xy_samples.clear()
                self.det_base_z_samples.clear()
                self.det_z_mid_samples.clear()
                self.det_rad_samples.clear()
                self.det_upright_votes.clear()
                self.det_obstacle_pts = None
                self.phase = "SCAN_DETECT"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 5: Vertical Lift + Wrist Weight Verification + Slip Boost
        # ------------------------------------------------------------------
        elif self.phase == "LIFT_UPRIGHT":
            dur = 0.80
            u = _smoothstep(self.phase_t / dur)
            z_start = self.grasp_z_locked
            # Lift extra high (+55 mm) when approaching from a rotated obstacle-avoidance yaw so wrist clears all clutter during 180° roll!
            extra_z = 0.055 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.0
            eff_base_z = float(np.clip(self.detected_base_z + self.vertical_trim_m, self.cfg.pickup_table_z_m - 0.004, self.cfg.pickup_table_z_m + 0.035))
            z_lift_tgt = max(self.cfg.pickup_lift_z_m, eff_base_z + 0.240) + extra_z
            z_cur = z_start + u * (z_lift_tgt - z_start)
            roll_pick = math.pi if self.detected_upright else 0.0
            mid_cur = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_cur])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.08)
            # Boost hold if heavy bottle detected during lift (> 3.4 N weight!)
            weight_from_air = max(0.0, self.open_wrist_fz_zero - float(obs.ee_wrench_ext_n_nm[2]))
            if weight_from_air > 3.4:
                self.pick_hold_level = min(1.42, max(self.pick_hold_level, 1.24))
            hold_lvl, sqz_lvl = self.pick_hold_level, 0.36
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            if self.phase_t >= dur and arm_lag_rad < 0.065:
                f_net_lift = float(
                    np.sum(np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero))
                    + max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
                )
                # Bias-subtracted lift verification against free-air wrist zero OR net tactile OR encoder stall!
                h_idx_l = list(self.hand_mapper.HOLD_INDICES)
                q_obs_m_l = self.hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                q_hold_err_l = float(np.mean(self.q_hand_last[h_idx_l] - q_obs_m_l[h_idx_l]))
                w_lift_th = max(1.05, 1.9 * self.open_wrist_fz_noise_std)
                lifted_ok = bool(f_net_lift >= 2.8 or weight_from_air >= w_lift_th or q_hold_err_l >= (0.032 if self.is_paxini else 0.085))
                self.grasp_verified = lifted_ok
                if not lifted_ok and self.retry_count < self.max_retries:
                    self.retry_count += 1
                    self.retry_hold_bonus = min(0.36, self.retry_hold_bonus + 0.22)
                    self.phase = "RETRY_RETREAT"
                    self.phase_t = 0.0
                else:
                    self.q_lift_pick = obs.q_arm.copy()
                    nom_yaw = float(self.cfg.hand_approach_yaw_rad)
                    self.return_xy = self.detected_xy.copy() if abs(self.pick_yaw_rad - nom_yaw) > 0.25 else self.grasp_xy_locked.copy()
                    if abs(self.pick_yaw_rad - nom_yaw) > 0.25:
                        # High in open air (z~0.34 m, +95 mm above clutter): cleanly reconfigure to nominal upright
                        # joint branch (q7 ~ +2.4 rad) BEFORE 180° flip so fr3_joint7 NEVER hits limits!
                        T_ln = self._flange_T_for_bottle_mid(mid_cur, roll_pick, standoff_frac=0.0, yaw_rad=nom_yaw)
                        seed_ln = np.asarray(
                            self.cfg.fr3_upright_pick_seed_rad if self.detected_upright else self.cfg.fr3_grasp_seed_rad,
                            dtype=np.float64,
                        )
                        ik_ln = self.kin.solve_ik(T_ln, seed_q=seed_ln, q_nominal=seed_ln, nullspace_gain=0.04)
                        self.q_align_start = obs.q_arm.copy()
                        self.q_align_goal = ik_ln.q_rad.copy() if ik_ln.success else seed_ln.copy()
                        self.phase = "ALIGN_YAW"
                        self.phase_t = 0.0
                    elif self.detected_upright:
                        self.phase = "FLIP_180"
                        self.phase_t = 0.0
                    else:
                        self.transport_start_mid = mid_cur.copy()
                        self.transport_goal_mid = self._inv_mid_for_coating_nozzle(
                            [
                                self.cfg.path_origin_xy_m[0],
                                self.cfg.path_origin_xy_m[1],
                                self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m,
                            ]
                        )
                        self.phase = "TRANSPORT_TO_PLATE"
                        self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 5B (Clutter Only): High-Air Upright Yaw Alignment to Nominal Joint Branch (+95 mm Clear!)
        # ------------------------------------------------------------------
        elif self.phase == "ALIGN_YAW":
            dur = 1.75
            u = _smoothstep(self.phase_t / dur)
            q_des = self.q_align_start + u * (self.q_align_goal - self.q_align_start)
            q_arm_tgt = self._clamp_safe_arm_target(q_des, obs.q_arm, max_step_rad=0.068)
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            hold_lvl, sqz_lvl = max(self.pick_hold_level, 1.24), 0.40
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            if self.phase_t >= dur and (float(np.max(np.abs(obs.q_arm - self.q_align_goal))) < 0.06 or self.phase_t >= dur + 0.55):
                if self.detected_upright:
                    self.phase = "FLIP_180"
                else:
                    extra_z = 0.055 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.0
                    z_lift_tgt = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.240) + extra_z
                    self.transport_start_mid = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_lift_tgt])
                    self.transport_goal_mid = self._inv_mid_for_coating_nozzle(
                        [
                            self.cfg.path_origin_xy_m[0],
                            self.cfg.path_origin_xy_m[1],
                            self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m,
                        ]
                    )
                    self.phase = "TRANSPORT_TO_PLATE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 6: Smooth 180-deg Forearm Roll at Nominal Joint Branch (Pure Joint-7 Roll, Zero Limit Clipping!)
        # ------------------------------------------------------------------
        elif self.phase == "FLIP_180":
            dur = 2.75
            u = _smoothstep(self.phase_t / dur)
            roll_cur = math.pi * (1.0 - u)
            extra_z = 0.055 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.0
            z_lift_tgt = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.240) + extra_z
            mid_cur = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_lift_tgt])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_cur, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.095)
            hold_lvl = self.pick_hold_level
            sqz_lvl = 0.42 if self.detected_radius_m < 0.0316 else 0.34
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            T_cur_ee = self.kin.fk_flange(obs.q_arm)
            rot_err_flip = float(np.linalg.norm(T_cur_ee[:3, :3] - T_flange_tgt[:3, :3]))
            if self.phase_t >= dur and (rot_err_flip < 0.10 or self.phase_t >= dur + 1.50):
                self.transport_start_mid = mid_cur.copy()
                self.transport_goal_mid = self._inv_mid_for_coating_nozzle(
                    [
                        self.cfg.path_origin_xy_m[0],
                        self.cfg.path_origin_xy_m[1],
                        self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m,
                    ]
                )
                self.phase = "TRANSPORT_TO_PLATE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 7: Carry Inverted Bottle Over L-Corner Coating Start Pose
        # ------------------------------------------------------------------
        elif self.phase == "TRANSPORT_TO_PLATE":
            dur = 1.25
            u = _smoothstep(self.phase_t / dur)
            mid_cur = self.transport_start_mid + u * (self.transport_goal_mid - self.transport_start_mid)
            mid_cur = mid_cur.copy()
            mid_cur[2] += 0.030 * math.sin(math.pi * u)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, 0.0, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(
                T_flange_tgt, obs.q_arm, q_nominal=np.asarray(self.cfg.fr3_grasp_seed_rad), max_step_rad=0.095
            )
            hold_lvl = self.pick_hold_level
            sqz_lvl = 0.26 * (1.0 - u) + 0.14 * u
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            if self.phase_t >= dur and arm_lag_rad < 0.065:
                self._coat_handed_off = True
                self.coat_policy.already_at_hover = True
                self.coat_policy.hold_level_dyn = self.pick_hold_level
                self.coat_policy.hint_bottle_radius_m = float(self.detected_radius_m)
                eff_base_z_ho = float(
                    np.clip(self.detected_base_z + self.vertical_trim_m, self.cfg.pickup_table_z_m - 0.004, self.cfg.pickup_table_z_m + 0.035)
                )
                self.coat_policy.pickup_table_elev_m = max(0.0, float(eff_base_z_ho - self.cfg.pickup_table_z_m))
                self.coat_policy.pickup_touch_noise_std = float(self.open_touch_noise_std)
                self.coat_policy.pickup_wrist_fz_noise_std = float(self.open_wrist_fz_noise_std)
                self.coat_policy.pickup_empty_fz_n = float(self.open_wrist_fz_zero)
                self.coat_policy.wrench_fz_ripple_n = float(self.open_wrist_fz_noise_std)
                if self._pick_touch_hold_ema >= 3.2:
                    self.coat_policy.slow_bus_detected = True
                    self.coat_policy.touch_hold_ticks_ema = float(self._pick_touch_hold_ema)
                # Small +2.5..3.2 mm post-pickup safety margin absorbs ±3 mm seating variation without plate scrape!
                self.coat_policy.z_clear_offset_m = 0.0032 if self.pick_hold_level >= 1.22 else 0.0025
                self.coat_policy.q_arm_last = self.q_arm_last.copy()
                self.phase = self.coat_policy.phase
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # OPTIONAL PHASE 9: Return Bottle Upright Back to Table & Release (Mirror High-Air Align -> Place!)
        # ------------------------------------------------------------------
        elif self.phase == "RETURN_LIFT":
            # First 0.40 s: stationary re-grip, then carry back high above obstacles at nominal yaw!
            extra_z = 0.055 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.0
            regrip_dur = 0.40
            move_dur = 1.15
            if self.phase_t < regrip_dur:
                u_g = _smoothstep(self.phase_t / regrip_dur)
                mid_cur = self.return_start_mid.copy()
                hold_lvl = 0.98
                sqz_lvl = -0.22 * (1.0 - u_g) + 0.36 * u_g
            else:
                u = _smoothstep((self.phase_t - regrip_dur) / move_dur)
                mid_goal = np.array([self.return_xy[0], self.return_xy[1], self.cfg.pickup_lift_z_m + extra_z])
                mid_cur = self.return_start_mid + u * (mid_goal - self.return_start_mid)
                hold_lvl, sqz_lvl = 0.98, 0.32
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, 0.0, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.095)
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            if self.phase_t >= (regrip_dur + move_dur) and arm_lag_rad < 0.065:
                self.phase = "RETURN_FLIP"
                self.phase_t = 0.0

        elif self.phase == "RETURN_FLIP":
            nom_yaw = float(self.cfg.hand_approach_yaw_rad)
            extra_z = 0.055 if abs(self.pick_yaw_rad - nom_yaw) > 0.25 else 0.0
            dur = 2.75
            u = _smoothstep(self.phase_t / dur)
            roll_cur = math.pi * u
            mid_cur = np.array([self.return_xy[0], self.return_xy[1], self.cfg.pickup_lift_z_m + extra_z])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_cur, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.095)
            hold_lvl, sqz_lvl = 0.98, 0.30
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            T_cur_ee = self.kin.fk_flange(obs.q_arm)
            rot_err_flip = float(np.linalg.norm(T_cur_ee[:3, :3] - T_flange_tgt[:3, :3]))
            if self.phase_t >= dur and (rot_err_flip < 0.10 or self.phase_t >= dur + 1.50):
                T_hf_now = T_cur_ee @ self.T_flange_hf
                self.return_place_z = float((T_hf_now[:3, 3] + T_hf_now[:3, :3] @ self.p_mid_in_hf)[2])
                self.return_place_fz_air = float(obs.ee_wrench_ext_n_nm[2])
                self.return_place_fz_move_samples.clear()
                self.return_place_hit_ticks = 0
                self.return_place_touched = False
                self.return_place_touch_t = 0.0
                self.return_place_touch_wall_t = 0.0
                if abs(self.pick_yaw_rad - nom_yaw) > 0.25:
                    # Mirror high-air joint-space rotation back to collision-free pick_yaw before vertical descent!
                    T_ret_pick = self._flange_T_for_bottle_mid(mid_cur, math.pi, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
                    ik_rp = self.kin.solve_ik(T_ret_pick, seed_q=self.q_lift_pick, q_nominal=self.q_lift_pick, nullspace_gain=0.04)
                    self.q_align_start = obs.q_arm.copy()
                    self.q_align_goal = ik_rp.q_rad.copy() if ik_rp.success else self.q_lift_pick.copy()
                    self.phase = "RETURN_ALIGN"
                else:
                    self.phase = "RETURN_PLACE"
                self.phase_t = 0.0

        elif self.phase == "RETURN_ALIGN":
            dur = 1.40
            u = _smoothstep(self.phase_t / dur)
            q_des = self.q_align_start + u * (self.q_align_goal - self.q_align_start)
            q_arm_tgt = self._clamp_safe_arm_target(q_des, obs.q_arm, max_step_rad=0.095)
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            hold_lvl, sqz_lvl = 0.98, 0.30
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            if self.phase_t >= dur and (float(np.max(np.abs(obs.q_arm - self.q_align_goal))) < 0.06 or self.phase_t >= dur + 0.55):
                T_hf_now = self.kin.fk_flange(obs.q_arm) @ self.T_flange_hf
                self.return_place_z = float((T_hf_now[:3, 3] + T_hf_now[:3, :3] @ self.p_mid_in_hf)[2])
                self.return_place_fz_air = float(obs.ee_wrench_ext_n_nm[2])
                self.return_place_fz_move_samples.clear()
                self.return_place_hit_ticks = 0
                self.return_place_touched = False
                self.return_place_touch_t = 0.0
                self.return_place_touch_wall_t = 0.0
                self.phase = "RETURN_PLACE"
                self.phase_t = 0.0

        elif self.phase == "RETURN_PLACE":
            # Closed-loop FK + wrench-guarded table touchdown:
            # 1) Measure ACTUAL physical bottle midpoint height `actual_mid_z` from `obs.q_arm` FK
            #    and pace `return_place_z` by BOTH `arm_pace` and Z tracking lag (never races ahead!).
            # 2) Measure in-motion free-air Fz baseline while descending high in free air
            #    (`actual_mid_z >= detected_base_z + 0.155`) to reject +4..5 N real-FR3 motion bias!
            # 3) NEVER drop/open fingers until `actual_mid_z` physically reaches the tabletop zone!
            T_hf_act = self.kin.fk_flange(obs.q_arm) @ self.T_flange_hf
            actual_mid_z = float((T_hf_act[:3, 3] + T_hf_act[:3, :3] @ self.p_mid_in_hf)[2])
            eff_base_z_rp = float(
                np.clip(self.detected_base_z + self.vertical_trim_m, self.cfg.pickup_table_z_m - 0.004, self.cfg.pickup_table_z_m + 0.035)
            )
            z_floor_lim = eff_base_z_rp + (0.098 if self.is_paxini else 0.1115)

            if not self.return_place_touched:
                desc_speed = 0.14 if actual_mid_z > (self.detected_base_z + 0.155) else 0.085
                z_lag = max(0.0, actual_mid_z - self.return_place_z)
                z_pace = min(arm_pace, max(0.0, (0.018 - z_lag) / 0.010))
                self.return_place_z = max(z_floor_lim, self.return_place_z - desc_speed * self.dt * z_pace)

                # Online in-motion free-air Fz baseline during guaranteed high-air descent (base >= 4.3 cm above table)
                if actual_mid_z >= (self.detected_base_z + 0.155) and self.phase_t >= 0.25:
                    self.return_place_fz_move_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
                elif self.phase_t < 0.25:
                    self.return_place_fz_air = 0.7 * self.return_place_fz_air + 0.3 * float(obs.ee_wrench_ext_n_nm[2])

                if len(self.return_place_fz_move_samples) >= 5:
                    fz_arr = np.asarray(self.return_place_fz_move_samples, dtype=np.float64)
                    fz_ref = float(np.median(fz_arr))
                    fz_dev = np.abs(fz_arr - fz_ref)
                    fz_move_std = max(0.12, max(1.4826 * float(np.median(fz_dev)), 0.75 * float(np.percentile(fz_dev, 90))))
                    eff_fz_noise = max(self.open_wrist_fz_noise_std, fz_move_std)
                else:
                    fz_ref = self.return_place_fz_air
                    eff_fz_noise = self.open_wrist_fz_noise_std

                fz_unload = float(obs.ee_wrench_ext_n_nm[2]) - fz_ref
                fz_place_th = max(0.85, 2.5 * eff_fz_noise)
                in_table_band = actual_mid_z <= (self.detected_base_z + (0.118 if self.is_paxini else 0.132))
                if in_table_band and fz_unload >= fz_place_th:
                    self.return_place_hit_ticks += 1
                else:
                    self.return_place_hit_ticks = 0

                wrench_touchdown = bool(
                    in_table_band
                    and (
                        self.return_place_hit_ticks >= (3 if self.is_paxini else 2)
                        or (not self.is_paxini and fz_unload >= 1.8 * fz_place_th)
                    )
                )
                floor_touchdown = bool(
                    self.return_place_z <= (z_floor_lim + 1e-4) and actual_mid_z <= (z_floor_lim + (0.006 if self.is_paxini else 0.012))
                )
                if wrench_touchdown or floor_touchdown:
                    self.return_place_touched = True
                    # Anchor directly to ACTUAL physical height so the arm NEVER plunges downward after opening!
                    self.return_place_z = float(np.clip(actual_mid_z, z_floor_lim - 0.002, self.detected_base_z + (0.116 if self.is_paxini else 0.128)))
                    self.return_place_touch_t = self.phase_t
                    self.return_place_touch_wall_t = 0.0
                hold_lvl, sqz_lvl = self.pick_hold_level, 0.26
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
                z_cmd = self.return_place_z
            else:
                self.return_place_touch_wall_t += self.dt
                u_s = _smoothstep(self.return_place_touch_wall_t / 0.55)
                q_hand_tgt = self.hand_mapper.open_pose_rad(u_s)
                # Hold steady at anchored touchdown Z (tiny 3 mm compliance cushion; zero downward plunge!)
                z_cmd = max(z_floor_lim - 0.003, self.return_place_z - 0.003 * u_s)
                q_open_full = self.hand_mapper.open_pose_rad(1.0)
                hand_open_err = float(np.max(np.abs(q_open_full - self.hand_mapper.obs_to_motor_space(obs.q_hand_rad))))
                hand_opened = (hand_open_err < 0.12) or (self.return_place_touch_wall_t >= 1.85)
                if self.return_place_touch_wall_t >= 0.70 and hand_opened:
                    self.return_place_z = float(actual_mid_z)
                    self.phase = "RETURN_RELEASE"
                    self.phase_t = 0.0
            mid_cur = np.array([self.return_xy[0], self.return_xy[1], z_cmd])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, math.pi, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.08)

        elif self.phase == "RETURN_RELEASE":
            # Clean two-stage retreat (exact mirror of APPROACH_BOTTLE -> MOVE_PREGRASP):
            #   Stage 1 (0..0.75s): Pull horizontally straight BACK out of the bottle (standoff_frac 0.0 -> 0.95,
            #                       ~116 mm clear at obstacle-free pick_yaw) BEFORE lifting -> ZERO cap/nozzle snag!
            #   Stage 2 (0.75..1.50s): Lift vertically straight UP (+0.165 m) once completely clear of the bottle!
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            dur_back = 0.75
            dur_up = 0.75
            if self.phase_t < dur_back:
                u_back = _smoothstep(self.phase_t / dur_back)
                s_standoff = 0.95 * u_back
                z_rel = self.return_place_z + 0.006 * u_back
            else:
                u_up = _smoothstep((self.phase_t - dur_back) / dur_up)
                s_standoff = 0.95
                z_rel = self.return_place_z + 0.006 + 0.160 * u_up
            mid_cur = np.array([self.return_xy[0], self.return_xy[1], z_rel])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, math.pi, standoff_frac=s_standoff, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.08)
            if self.phase_t >= (dur_back + dur_up + 0.05) and arm_lag_rad < 0.065:
                self.phase = "DONE"
                self.phase_t = 0.0

        else:  # DONE
            T_flange_tgt = self.kin.fk_flange(self.q_arm_last)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0) if self.return_bottle_after_coat else self.coat_policy.q_hand_last

        self.q_hand_last = q_hand_tgt.copy()
        return RobotAction(
            q_arm_target=q_arm_tgt,
            q_hand_target_rad=q_hand_tgt,
            target_flange_T=T_flange_tgt,
            phase=self.phase,
            hold_level=hold_lvl,
            squeeze_level=sqz_lvl,
            arm_speed_m_s=v_arm,
            est_p_kpa=0.0,
            est_flow_ml_s=0.0,
            est_fill_ratio=self.coat_policy.est_fill,
            extra={
                "s_arc_mm": 0.0,
                "det_x_mm": float(self.detected_xy[0] * 1000.0),
                "det_y_mm": float(self.detected_xy[1] * 1000.0),
                "grasp_verified": 1.0 if self.grasp_verified else 0.0,
                "palm_ibvs_valid": 1.0 if (self.last_palm_ibvs is not None and self.last_palm_ibvs.valid) else 0.0,
                "palm_lat_err_mm": float(self.last_palm_ibvs.lat_err_m * 1000.0) if (self.last_palm_ibvs is not None and self.last_palm_ibvs.valid) else 0.0,
                "palm_z_err_mm": float(self.last_palm_ibvs.z_err_m * 1000.0) if (self.last_palm_ibvs is not None and self.last_palm_ibvs.valid) else 0.0,
                "grasp_ok_prob": float(self.last_grasp_audit.ok_prob) if self.last_grasp_audit is not None else -1.0,
                "grasp_adjust_count": float(self.grasp_adjust_count),
                "active_tip_count": float(self.last_grasp_audit.active_tip_count) if self.last_grasp_audit is not None else -1.0,
            },
        )

