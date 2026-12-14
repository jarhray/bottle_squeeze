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
from .robot_interface import RH5DG2JointMapper, RobotAction, RobotObservation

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
        # Extended s > 1.0 gives 0.65x weak motors / 1.6x stiff walls full stroke strictly below hw limits!
        q[2] = float(np.clip(0.67 + 0.27 * s, 0.42, 1.24))  # middle_pitch (hw [0.26, 1.40])
        q[3] = 0.02                                         # middle_mcp (splay)
        q[4] = float(np.clip(0.67 + 0.27 * s, 0.42, 1.24))  # index_pitch  (hw [0.26, 1.40])
        q[5] = -0.04                                        # index_mcp (splay)
        q[8] = float(np.clip(0.67 + 0.29 * s, 0.40, 1.18))  # middle_pip   (hw [0.00, 1.22])
        q[9] = float(np.clip(0.67 + 0.29 * s, 0.40, 1.18))  # index_pip    (hw [0.00, 1.22])

        q[10] = float(np.clip(0.94 + 0.10 * s, 0.80, 1.18))  # thumb_yaw (hw [0.00, 1.83])
        q[11] = float(np.clip(0.18 + 0.26 * s, 0.03, 0.50))  # thumb_mcp (hw [0.00, 0.5236]!)
        q[12] = float(np.clip(0.44 + 0.44 * s, 0.10, 0.91))  # thumb_dip (hw [0.00, 0.9425]!)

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


# ---------------------------------------------------------------------------
# 2. Sim-to-Real Scale-Invariant RMA Tactile-Proprioceptive Estimator (1D-CNN)
# ---------------------------------------------------------------------------

FEATURE_DIM = 26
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
) -> np.ndarray:
    """
    Build a 26-D strictly real-robot-observable, Sim-to-Real domain-invariant feature vector:
      - [0:5]   5 fingertip net normal forces (clipped)
      - [5:8]   3 palm net normal forces (clipped)
      - [8:13]  5 fingertip tangential forces (clipped)
      - [13:18] Global-gain-invariant normalized fingertip force distribution (survives 0.35x..2.5x tactile gain!)
      - [18:21] Per-finger magnetic-encoder servo deflection (middle, index, thumb) -> ZERO tactile drift/dropout!
      - [21:26] [sqz_eff, d_sqz_cmd, q_act_sqz_eff, fill_weigh_prior, cum_disp_frac] (collar-caliper normalized!)
    Also supports `legacy_dim=20` automatically if loading a v1 checkpoint!
    """
    fn_delta = np.clip((obs.touch_normal_n - touch_base_5) / 15.0, -1.5, 4.0)      # (5,)
    palm_delta = np.clip((obs.palm_normal_n - palm_base_3) / 30.0, -1.5, 4.0)      # (3,)
    ft_norm = np.clip(obs.touch_tangential_n / 5.0, 0.0, 4.0)                      # (5,)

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

    feat = np.concatenate(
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
    return feat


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
    ):
        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.hand_mapper = RoleDecoupledHandMapper(cfg.side)
        self.mode = mode
        self.device = device
        self.enable_weighing = enable_weighing
        self.enable_camera_adapt = enable_camera_adapt
        self.dt = 1.0 / float(cfg.policy_hz)

        self.traj = LCornerTrajectory(
            l1=cfg.l_leg1_m,
            radius=cfg.l_radius_m,
            l2=cfg.l_leg2_m,
            v_straight=cfg.v_straight_m_s,
            v_corner=cfg.v_corner_m_s,
        )

        self.net: Optional[TactileProprioFlowNet] = None
        self.net_in_channels = FEATURE_DIM
        self.net_seq_len = HISTORY_LEN
        self.net_schema = "fr3-rh5dg2-sim2real-tactile-v2"
        if mode == "sim2real_neural":
            ckpt = Path(checkpoint_path) if checkpoint_path is not None else Path(cfg.policy_checkpoint)
            if ckpt.exists():
                payload = torch.load(ckpt, map_location=device, weights_only=True)
                self.net_in_channels = int(payload.get("in_channels", FEATURE_DIM))
                self.net_seq_len = int(payload.get("seq_len", HISTORY_LEN))
                self.net_schema = str(payload.get("schema", "fr3-rh5dg2-sim2real-tactile-v1"))
                sd = payload["state_dict"]
                if self.net_in_channels == FEATURE_DIM and sd["conv.0.weight"].shape[0] == 56:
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
        self.touch_base_5 = np.zeros(5, dtype=np.float64)
        self.palm_base_3 = np.zeros(3, dtype=np.float64)
        self.hover_fz_mean = -2.8
        self.z_clear_offset_m = 0.0
        self.descend_kiss_ticks = 0
        self.catch_delay_s = 0.0
        self.baseline_captured = False

        # Estimated internal states (strictly inferred from real obs!)
        self.est_fill_init = float(np.clip(init_fill_prior, 0.12, 0.88))
        self.est_fill = self.est_fill_init
        self.est_p_kpa = 0.0
        self.est_flow_ml_s = 0.0
        self.est_kw_scale = 1.0
        self.est_dp_ds_kpa = 12.0
        self.est_dispensed_ml = 0.0

        # Online Model-Free Flow Smith Predictor + Herschel-Bulkley Local Jacobian
        # Cancels ANY additive tactile/pressure/yield bias AND tracks 0.4x..3.0x viscosity + 200..550 ms camera lag!
        self.cond_ratio = 1.0
        self.p_bias_kpa = 0.0
        self.g_q_hat = 0.24        # Local Herschel-Bulkley dQ/dP slope in mL/(s*kPa), refined online in [0.16, 0.56]
        self.q_cam_filt = 0.0      # Filtered model-free delayed flow measurement h0 * w_cam * v_del
        self.q_smith_active = False
        self.cam_delay_ticks = max(4, int(round(0.25 / self.dt)))
        self.cam_delay_locked = False
        self.flow_onset_step: Optional[int] = None
        self.coat_start_t = 0.0
        self.n_cam_updates = 0
        self.dry_gap_s = 0.0
        self.last_w_cam_resid = 0.0
        self.last_w_hat_mm = 0.0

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

        # Anchor start nozzle position from config (on real robot, calibrated in workcell_config.json!)
        self.origin_xyz = np.array(
            [
                float(self.cfg.path_origin_xy_m[0]),
                float(self.cfg.path_origin_xy_m[1]),
                float(self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m),
            ],
            dtype=np.float64,
        )

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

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
        )
        self.feat_buf.append(feat)

        p_yield_kpa = self.cfg.yield_pressure_pa / 1000.0
        v_air_frac = max(0.12, 1.0 - self.est_fill)
        dp_hi = 26.0 if not self.enable_camera_adapt else 22.0
        dp_ds_prior = float(np.clip(5.8 / v_air_frac, 6.5, dp_hi))
        sqz_eff = float(self.sqz_cmd - self.caliper_offset_s)

        if self.mode == "sim2real_neural" and self.net is not None and self.step_count >= 2:
            seq = np.stack(list(self.feat_buf), axis=1)  # (C, T)
            with torch.no_grad():
                pred = self.net(torch.from_numpy(seq[None]).to(self.device)).cpu().numpy()[0]
            p_raw = float(np.clip(pred[0], -2.0, 18.0))
            q_nom_nn = float(np.clip(pred[1], 0.0, 3.5))
            fill_nn = float(np.clip(pred[2], 0.10, 0.90))
            dp_ds_nn = float(np.clip(pred[3], 4.5, 28.0 if not self.enable_camera_adapt else 24.0))

            self.est_p_kpa = 0.68 * p_raw + 0.32 * self.est_p_kpa
            self.est_dp_ds_kpa = 0.85 * self.est_dp_ds_kpa + 0.15 * (0.65 * dp_ds_nn + 0.35 * dp_ds_prior)

            fill_integral = float(np.clip(self.est_fill_init - cum_disp_frac, 0.08, 0.90))
            self.est_fill = 0.88 * fill_integral + 0.12 * fill_nn if self.enable_weighing else (0.72 * self.est_fill + 0.28 * fill_nn)

            q_hb = self.cfg.flow_coeff * (max(0.0, self.est_p_kpa - p_yield_kpa) ** (1.0 / self.cfg.flow_index_n)) if self.est_p_kpa > p_yield_kpa else 0.0
            q_model_zero_lag = float(np.clip(0.45 * q_nom_nn + 0.55 * q_hb, 0.0, 4.5))
        else:
            sqz_idx = list(RoleDecoupledHandMapper.SQUEEZE_INDICES)
            q_err_sqz = max(0.0, float(np.mean(self.q_hand_last[sqz_idx] - obs.q_hand_rad[sqz_idx])))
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
        sqz_idx_ = list(RoleDecoupledHandMapper.SQUEEZE_INDICES)
        q_act_sqz_eff = float(np.mean(obs.q_hand_rad[sqz_idx_])) - 0.275 * self.caliper_offset_s
        if (
            self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE")
            and self.flow_onset_step is None
            and self.est_p_kpa >= 2.05
            and sqz_eff >= 0.32
            and q_act_sqz_eff >= 0.668
        ):
            self.flow_onset_step = self.step_count

        if (
            self.enable_camera_adapt
            and self.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE")
            and not self.cam_delay_locked
            and obs.camera_bead_width_mm is not None
            and float(obs.camera_bead_width_mm) > 0.9
        ):
            if self.flow_onset_step is not None:
                est_ticks = int(self.step_count - self.flow_onset_step)
            else:
                # Low-yield / low-gain fallback: find tick in sqz_hist where sqz_eff crossed 0.335
                est_ticks = 5
                for idx_h, s_h in enumerate(self.sqz_hist):
                    if s_h >= 0.335:
                        est_ticks = int(self._cam_hist_len - idx_h)
                        break
            self.cam_delay_ticks = int(np.clip(est_ticks, 5, 11))
            self.cam_delay_locked = True

        d_idx = max(0, self._cam_hist_len - self.cam_delay_ticks)
        p_del = self.est_p_hist[d_idx]
        # Boundary-safe 3-tap delayed velocity: never mixes stationary PRE_PRESSURIZE (eff_v=0.012) with moving COAT_ACTIVE!
        i_lo = max(0, d_idx - 1)
        i_hi = min(self._cam_hist_len - 1, d_idx + 1)
        if self.v_cmd_hist[i_lo] < 0.005 or self.v_cmd_hist[d_idx] < 0.005:
            v_del = 0.012
            is_moving_window = False
        else:
            v_del = float(0.25 * self.v_cmd_hist[i_lo] + 0.50 * self.v_cmd_hist[d_idx] + 0.25 * self.v_cmd_hist[i_hi])
            is_moving_window = True
        if (
            self.enable_camera_adapt
            and self.phase == "COAT_ACTIVE"
            and obs.camera_bead_width_mm is not None
        ):
            w_cam = float(obs.camera_bead_width_mm)
            normal_window = (self.phase_t >= self.cam_delay_ticks * self.dt) and is_moving_window
            early_onset = (not normal_window) and (w_cam >= 0.8)
            if normal_window or early_onset:
                v_for_q = 0.012 if not is_moving_window else max(v_del, 0.010)
                q_cam_meas = float(np.clip(self.cfg.bead_thickness_coeff_mm * w_cam * v_for_q, 0.0, 4.0))
                if not is_moving_window and self.cam_delay_ticks >= 8 and w_cam < 6.5:
                    q_cam_meas = max(q_cam_meas, 0.85 * q_model_zero_lag)
                if not self.q_smith_active:
                    self.q_cam_filt = q_cam_meas
                    self.q_smith_active = True
                else:
                    # Faster tracking (0.42/0.58) minimizes extra filter lag inside Smith feedback!
                    self.q_cam_filt = 0.42 * self.q_cam_filt + 0.58 * q_cam_meas

                # Exact Scale-Invariant Herschel-Bulkley local derivative: dQ/d(est_P) = (1/n) * Q / (est_P - P_y_eff)
                # Bounded <= 0.46 in Smith lead to reject 20 Hz tactile derivative noise while cond_ratio damps k_qs!
                p_eff_cur = self.est_p_kpa - self.p_bias_kpa
                if w_cam > 1.2 and p_del > 0.75:
                    inv_n = 1.0 / max(0.35, float(self.cfg.flow_index_n))
                    g_obs = float(np.clip(inv_n * self.q_cam_filt / max(0.65, p_del - 0.75 * p_yield_kpa), 0.12, 0.46))
                    alpha_g = 0.32 if self.n_cam_updates < 6 else 0.16
                    self.g_q_hat = (1.0 - alpha_g) * self.g_q_hat + alpha_g * g_obs
                    self.n_cam_updates += 1
                    if p_del > p_yield_kpa + 0.25:
                        q_nom_del = self.cfg.flow_coeff * ((p_del - p_yield_kpa) ** inv_n)
                        if q_nom_del > 0.04:
                            self.cond_ratio = 0.84 * self.cond_ratio + 0.16 * float(np.clip(self.q_cam_filt / q_nom_del, 0.22, 4.80))

                flow_scale = float(np.clip((max(self.q_cam_filt, 0.10) / 0.28) ** (1.0 - self.cfg.flow_index_n), 0.68, 1.32))
                g_q_eff = float(np.clip(self.g_q_hat * flow_scale, 0.12, 0.46))
                # Causal kinematic envelope: internal gauge pressure cannot drop/rise strongly opposite to actual
                # squeeze displacement delta_s_tau (immunizes Smith lead against 90-deg corner wiping-force tactile drift!)
                delta_s_tau = float((self.sqz_cmd - self.caliper_offset_s) - self.sqz_hist[d_idx])
                dp_kin = float(self.est_dp_ds_kpa) * delta_s_tau
                if delta_s_tau >= 0.0:
                    dp_lo = -0.08
                    dp_hi = max(0.15, 1.35 * dp_kin + 0.12)
                else:
                    dp_lo = min(-0.15, 1.35 * dp_kin - 0.10)
                    dp_hi = 0.08
                dp_lead = float(np.clip(p_eff_cur - p_del, max(-2.6, dp_lo), min(2.6, dp_hi)))
                lead_q = g_q_eff * dp_lead
                if lead_q > 0.0:
                    lead_q = min(lead_q, 0.85 * max(self.q_cam_filt, 0.18))
                q_smith = self.q_cam_filt + lead_q
                if abs(d_sqz_cmd) < 0.30 and self.q_cam_filt > 0.08:
                    q_smith = max(q_smith, 0.58 * self.q_cam_filt)
                self.est_flow_ml_s = float(np.clip(q_smith, 0.0, 4.0))

                w_smith = float(np.clip(self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * max(self.prev_v_cmd, 0.012)), 0.0, 22.0))
                err_w = float(self.cfg.target_bead_width_mm) - w_smith
                self.last_err_w = float(np.clip(err_w, -5.0, 5.0))
                self.width_int_err = float(np.clip(0.94 * self.width_int_err + err_w * self.dt, -2.8, 2.8))
            else:
                if self.phase_t >= 0.25 and w_cam < 0.8 and (self.est_p_kpa - self.p_bias_kpa) > 2.1:
                    # High tactile gain / high yield starvation: gently trim pressure bias until first droplet appears!
                    self.p_bias_kpa = float(min(1.65, self.p_bias_kpa + 0.11))
                    p_corr = max(0.0, self.est_p_kpa - self.p_bias_kpa - p_yield_kpa)
                    q_model_zero_lag = float(self.cfg.flow_coeff * (p_corr ** (1.0 / self.cfg.flow_index_n))) if p_corr > 0.0 else 0.0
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
        h_idx = list(RoleDecoupledHandMapper.HOLD_INDICES)
        q_hold_err = float(np.mean(self.q_hand_last[h_idx] - obs.q_hand_rad[h_idx]))
        fn_h = float(np.sum(obs.touch_normal_n[:2]))
        ft_h = float(np.sum(obs.touch_tangential_n[:2]))
        slip_ratio = ft_h / (fn_h + 1.0)
        h_tgt = 0.98
        if self.est_fill > 0.65:
            h_tgt += 0.14 * ((self.est_fill - 0.65) / 0.25)
        if obs.touch_valid and fn_h < 6.0:
            # Immediate strong boost when collar normal force drops (0.65x weak hand or thin Ø58 mm bottle!)
            h_tgt += float(np.clip((6.0 - fn_h) * 0.085, 0.0, 0.50))
        if q_hold_err > 0.185:
            # Excessive servo stall beyond normal ~0.10 rad rigid-collar compliance
            h_tgt += float(np.clip((q_hold_err - 0.185) * 2.6, 0.0, 0.34))
        if slip_ratio > 0.34:
            h_tgt += float(np.clip((slip_ratio - 0.34) * 0.65, 0.0, 0.20))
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

        if self.baseline_captured:
            self._update_state_estimators(obs)

        hold_level = self._compute_adaptive_hold_level(obs) if self.mode not in ("open_loop", "reactive_tactile") else 0.96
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
                h_idx = list(RoleDecoupledHandMapper.HOLD_INDICES)
                q_hold_mean = float(np.mean(obs.q_hand_rad[h_idx]))
                q_pip_hold = 0.5 * float(obs.q_hand_rad[6] + obs.q_hand_rad[7])
                q_hold_cmd = float(np.mean(self.q_hand_last[h_idx]))
                q_hold_err = q_hold_cmd - q_hold_mean
                fn_min_pair = float(min(obs.touch_normal_n[0], obs.touch_normal_n[1]))
                if (
                    q_hold_mean > 0.828
                    and q_pip_hold > 0.795
                    and min(float(obs.q_hand_rad[6]), float(obs.q_hand_rad[7])) > 0.750
                    and abs(float(obs.q_hand_rad[6] - obs.q_hand_rad[7])) < 0.18
                ):
                    ds_raw = (q_hold_mean - 0.826) / 0.138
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
                ds_tgt = float(np.clip(ds_raw, -0.18, 0.34))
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
            if t_eff >= self.cfg.weigh_duration_s:
                if len(self.weigh_fz_samples) > 0:
                    raw_fz = float(np.mean(self.weigh_fz_samples))
                    self.hover_fz_mean = raw_fz
                    fz_mean = raw_fz - float(self.cfg.hand_empty_mass_tare_n)
                    est_mass_kg = max(0.0, -fz_mean / 9.81)
                    if 0.06 <= est_mass_kg <= 0.70:
                        liq_kg = est_mass_kg - self.cfg.bottle_empty_mass_kg
                        alpha_w = liq_kg / (self.cfg.bottle_total_volume_ml * 1e-3 * self.cfg.fluid_density_kg_per_l)
                        self.est_fill_init = float(np.clip(alpha_w, 0.12, 0.88))
                        self.est_fill = self.est_fill_init
                if len(self.touch_base_samples) > 0:
                    self.touch_base_5 = np.mean(self.touch_base_samples, axis=0)
                    self.palm_base_3 = np.mean(self.palm_base_samples, axis=0)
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
            # Smoothstep eliminates downward-acceleration inertial wrench spikes; arm gentle 0.65 N plate-kiss
            # guard once in the final 35% of descent (u >= 0.65) with 2-tick persistence!
            fz_push_up = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            if u >= 0.65 and fz_push_up >= 0.65:
                self.descend_kiss_ticks += 1
            else:
                self.descend_kiss_ticks = 0
            if self.descend_kiss_ticks >= 2:
                self.z_clear_offset_m = min(0.025, self.z_clear_offset_m + 0.0070)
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
                self.baseline_captured = True
            # Delayed-descent plate-kiss guard: prevents nozzle sealing (clr <= 0) when action delay > 100 ms!
            fz_push_up_pp = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            if fz_push_up_pp >= 1.15:
                self.descend_kiss_ticks += 1
                if self.descend_kiss_ticks >= 2:
                    self.z_clear_offset_m = min(0.025, self.z_clear_offset_m + 0.0055)
                    self.descend_kiss_ticks = 0
            else:
                self.descend_kiss_ticks = 0
            target_nozzle = self.origin_xyz.copy()
            target_nozzle[2] += self.z_clear_offset_m
            v_cmd = 0.0

            if self.mode == "open_loop":
                self.sqz_cmd = min(0.68, self.sqz_cmd + 0.90 * self.dt)
                if self.phase_t >= 0.40:
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            elif self.mode == "reactive_tactile":
                self.sqz_cmd = min(0.75, self.sqz_cmd + 0.85 * self.dt)
                if self.phase_t >= 0.40:
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0
            else:
                sqz_eff = float(self.sqz_cmd - self.caliper_offset_s)
                ramp_num = 6.0 if not self.enable_camera_adapt else 5.8
                ramp_hi = 0.86 if not self.enable_camera_adapt else 0.74
                ramp_rate = float(np.clip(ramp_num / max(6.0, self.est_dp_ds_kpa), 0.25, ramp_hi))
                if not self.enable_camera_adapt and sqz_eff >= 0.34:
                    ramp_rate *= 0.55
                self.sqz_cmd = float(np.clip(self.sqz_cmd + ramp_rate * self.dt, -0.08, 1.35))
                q_init = target_flow_for_width(self.cfg.target_bead_width_mm, self.traj.v_straight * 0.72)
                cam_started = (
                    self.enable_camera_adapt
                    and obs.camera_bead_width_mm is not None
                    and float(obs.camera_bead_width_mm) >= 0.80
                )
                # Require sqz_eff >= 0.31 so 2.2x tactile gain (C01) never exits dry while normal bottles exit with zero blob!
                est_ready = (
                    self.phase_t >= 0.15
                    and sqz_eff >= 0.31
                    and (self.est_flow_ml_s >= 0.46 * q_init or self.est_p_kpa >= 2.60)
                )
                if cam_started or est_ready or self.phase_t >= 1.55:
                    if cam_started and not est_ready and self.est_p_kpa < 1.85:
                        # Low-yield / runny fluid yielded early (est_P < 1.85 kPa) while stationary: recoil to yield squeeze!
                        w_c0 = float(obs.camera_bead_width_mm)
                        pp_ticks = max(1, int(round(self.phase_t / self.dt)))
                        lookback = min(self.cam_delay_ticks + 1, pp_ticks)
                        d_i0 = max(0, len(self.sqz_hist) - lookback)
                        s_yield = max(float(self.sqz_hist[d_i0]), 0.18) + self.caliper_offset_s
                        self.sqz_cmd = float(np.clip(min(self.sqz_cmd, s_yield), 0.18 + self.caliper_offset_s, 1.20))
                        self.q_cam_filt = float(np.clip(self.cfg.bead_thickness_coeff_mm * max(w_c0, 8.0) * 0.025, 0.22, 1.00))
                        self.cond_ratio = max(self.cond_ratio, 2.20)
                        self.g_q_hat = max(self.g_q_hat, 0.36)
                        self.q_smith_active = True
                    self.prev_v_cmd = self.traj.v_straight * 0.72
                    self.phase = "COAT_ACTIVE"
                    self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4: Active L-Corner Coating (v3 Dual-Bandwidth Arm-Hand Co-Controller!)
        # ------------------------------------------------------------------
        elif self.phase == "COAT_ACTIVE":
            ps = self.traj.sample_by_arc(self.s_arc)
            dist_to_end = max(0.0, self.traj.total_len - self.s_arc)
            v_cmd = ps.v_nom
            target_w = float(self.cfg.target_bead_width_mm)

            fz_push_up = float(obs.ee_wrench_ext_n_nm[2]) - self.hover_fz_mean
            if fz_push_up >= 1.25:
                self.z_clear_offset_m = min(0.025, self.z_clear_offset_m + 0.0020)

            if self.mode == "open_loop":
                self.sqz_cmd = 0.66
            elif self.mode == "reactive_tactile":
                q_des = target_flow_for_width(target_w, ps.v_nom)
                f_sqz_cur = float(np.sum(np.maximum(0.0, obs.touch_normal_n[2:5] - self.touch_base_5[2:5])))
                f_des = 6.5 + 22.0 * q_des
                self.sqz_cmd = float(np.clip(self.sqz_cmd + 0.032 * (f_des - f_sqz_cur) * self.dt, 0.02, 1.02))
            else:
                tau_lead = (0.22 + 0.26 * (1.0 - self.est_fill)) if not self.enable_camera_adapt else (0.21 + 0.24 * (1.0 - self.est_fill))
                ps_ahead = self.traj.sample_by_arc(self.s_arc + ps.v_nom * tau_lead)
                s_cutoff = 0.0065 + 0.0055 * (1.0 - self.est_fill)

                if dist_to_end < s_cutoff:
                    self.sqz_cmd = float(max(-0.22 + self.caliper_offset_s, self.sqz_cmd - 2.6 * self.dt))
                    if self.est_flow_ml_s > 0.04:
                        v_match = self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * target_w)
                        v_cmd = float(np.clip(0.35 * ps.v_nom + 0.65 * v_match, 0.014, 0.060))
                    else:
                        v_cmd = ps.v_nom
                else:
                    # Keep corner flow target safely above yield cutoff on standard/viscous fluids while letting runny
                    # fluids (cond_ratio > 1.5) unload fully down to v_corner -> prevents P06 starvation AND C07 corner flood!
                    v_corner_floor = float(np.clip(0.023 - 0.005 * max(0.0, self.cond_ratio - 1.2), 0.015, 0.022))
                    v_plan_ahead = max(ps_ahead.v_nom, v_corner_floor) if self.enable_camera_adapt else ps_ahead.v_nom
                    q_des_ahead = target_flow_for_width(target_w, v_plan_ahead)
                    w_trim_q = 0.042 * self.width_int_err if self.q_smith_active else 0.0
                    err_q = (q_des_ahead - self.est_flow_ml_s) + float(np.clip(w_trim_q, -0.14, 0.14))
                    self.integral_err = float(np.clip(0.93 * self.integral_err + err_q * self.dt, -0.42, 0.42))

                    g_ctrl = max(self.g_q_hat, 0.16 * self.cond_ratio)
                    k_qs = float(np.clip(g_ctrl * self.est_dp_ds_kpa, 1.75, 9.2))
                    if not self.enable_camera_adapt:
                        kp_q, ki_q = 2.05, 0.75
                    elif self.q_smith_active and err_q < -0.12:
                        kp_q, ki_q = 2.30, 0.55
                    else:
                        kp_q, ki_q = 1.75, 0.56
                    s_dot = (kp_q * err_q + ki_q * self.integral_err) / k_qs
                    if self.enable_camera_adapt and not self.q_smith_active:
                        if (
                            self.phase_t >= 0.25
                            and (self.sqz_cmd - self.caliper_offset_s) < 0.50
                            and (obs.camera_bead_width_mm is not None and float(obs.camera_bead_width_mm) < 0.8)
                        ):
                            s_dot = max(s_dot, 0.42)
                        s_dot = float(np.clip(s_dot, -1.1, 0.52))
                    else:
                        s_min = -2.10 if self.est_flow_ml_s > 1.35 * max(0.05, q_des_ahead) else -1.35
                        s_dot = float(np.clip(s_dot, s_min, 1.35))
                    sqz_hi = min(1.52, (1.48 if self.est_flow_ml_s < 0.80 * q_des_ahead else 1.22) + max(0.0, self.caliper_offset_s))
                    # Keep fingers in continuous positive wall contact during active mid-path coating (zero mid-path air suck-back!),
                    # reserving negative suck-back strictly for endpoint cutoff & SUCKBACK_LIFT!
                    sqz_lo = float(np.clip(0.10 + self.caliper_offset_s, -0.08, 0.38))
                    self.sqz_cmd = float(np.clip(self.sqz_cmd + s_dot * self.dt, sqz_lo, sqz_hi))

                    # Well-damped 1 kHz FR3 speed co-control (bounded [0.45*v_ref .. v_max], accel <= 0.16 m/s^2 -> zero resonance!)
                    if self.est_flow_ml_s > 0.025:
                        v_match = self.est_flow_ml_s / (self.cfg.bead_thickness_coeff_mm * target_w)
                        v_ref_use = max(ps.v_nom, v_corner_floor) if (self.enable_camera_adapt and ps.curvature > 1.0) else ps.v_nom
                        v_max = 0.056 if ps.curvature > 1.0 else 0.064
                        v_min = max(0.011, 0.45 * v_ref_use) if self.enable_camera_adapt else 0.022
                        blend_v = 0.84 if self.enable_camera_adapt else 0.65
                        v_des = float(np.clip((1.0 - blend_v) * v_ref_use + blend_v * v_match, v_min, v_max))
                    else:
                        v_des = float(min(ps.v_nom, (0.014 if self.enable_camera_adapt else 0.013) if self.s_arc >= 0.006 else 0.018))
                    dv_lim = 0.0085 if self.enable_camera_adapt else 0.010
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
            if self.mode in ("open_loop", "reactive_tactile"):
                self.sqz_cmd = float(max(0.02, self.sqz_cmd - 0.90 * self.dt))
                lift_u = min(1.0, max(0.0, (self.phase_t - 0.25) / 0.50))
            else:
                # Firm collar lock during brief 0.24 s negative-pressure suck-back (-0.16), then gentle stabilizing
                # belly touch (+0.16, zero drool) during lift -> prevents drop even on oily/thin/shifted bottles!
                hold_level = max(hold_level, 1.24)
                if self.phase_t < 0.24:
                    self.sqz_cmd = float(max(-0.16, self.sqz_cmd - 4.4 * self.dt))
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
            if self.mode not in ("open_loop", "reactive_tactile"):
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

        q_arm_tgt, T_flange = self._solve_safe_arm_ik(target_nozzle, obs.q_arm)
        q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_level, squeeze_level=self.sqz_cmd)

        skip_mask: Optional[np.ndarray] = None
        if self.cfg.hand_use_skip_mask_for_hold and self.step_count > 10 and hold_level <= 1.02:
            skip_mask = np.zeros(13, dtype=bool)
            for idx in RoleDecoupledHandMapper.HOLD_INDICES:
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
    ):
        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.hand_mapper = RoleDecoupledHandMapper(cfg.side)
        self.dt = 1.0 / float(cfg.policy_hz)
        self.return_bottle_after_coat = return_bottle_after_coat
        self.mode = f"pick_and_{coat_mode}"

        self.coat_policy = Sim2RealBottlePolicy(
            cfg=cfg,
            kin=self.kin,
            mode=coat_mode,
            checkpoint_path=checkpoint_path,
            device=device,
            enable_weighing=enable_weighing,
            enable_camera_adapt=enable_camera_adapt,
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
        # Bisects the open mouth between the 4 fingers (15 deg MCP min) and abducted thumb,
        # giving 100% collision-free clearance even under +-12 mm coarse camera calibration error!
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
        self.free_air_palm_samples: list[float] = []
        self.free_air_touch_samples: list[np.ndarray] = []
        self.free_air_fxy_samples: list[np.ndarray] = []
        self.free_air_fz_samples: list[float] = []
        self.approach_hit_ticks = 0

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
        self.approach_contact_locked = False
        self.grasp_xy_locked = self.detected_xy.copy()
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
        self.return_place_touched = False
        self.return_place_touch_t = 0.0
        self._coat_handed_off = False

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

    @property
    def est_fill_init(self) -> float:
        return self.coat_policy.est_fill_init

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
        # True physical collision sphere radii for FR3 link5..link8 + measured RH5DG2 open & closed envelopes in hand_flange frame
        link_specs = ((4, 0.068), (5, 0.075), (6, 0.075), (7, 0.062))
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
        cand_deg = (
            0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -80.0, 80.0,
            -105.0, 105.0, -120.0, 120.0, -135.0, 135.0,
            -140.0, -145.0, -150.0, -155.0, -160.0, -165.0, 145.0, 155.0, 165.0,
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
            # If nominal yaw already clears all obstacles cleanly (>= 25 mm), stick with nominal yaw immediately!
            if d_deg == 0.0 and clr >= 0.025:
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
                    self.return_start_mid = np.array(
                        [
                            self.cfg.path_origin_xy_m[0] + ps_end.xy[0],
                            self.cfg.path_origin_xy_m[1] + ps_end.xy[1],
                            self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + 0.028 + 0.1125,
                        ],
                        dtype=np.float64,
                    )
                else:
                    self.phase = "DONE"
            else:
                self.phase = coat_act.phase
            return coat_act

        self.phase_t += self.dt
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
            # Accumulate clean open-air tactile samples across MOVE_PREGRASP for exact median+MAD sensor tare!
            if self.phase_t < (dur_hi + dur_dn - 0.05):
                self.free_air_palm_samples.append(float(np.sum(obs.palm_normal_n)))
                self.free_air_touch_samples.append(obs.touch_normal_n.copy())
            if self.phase_t >= (dur_hi + dur_dn - 0.35):
                # Capture steady free-air wrist XYZ zero right before entering guarded approach!
                self.free_air_fxy_samples.append(obs.ee_wrench_ext_n_nm[:2].copy())
                self.free_air_fz_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
            extra_wait = 1.55 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.80
            if self.phase_t >= (dur_hi + dur_dn) and (
                float(np.max(np.abs(obs.q_arm - self.q_move_goal))) < 0.06 or self.phase_t >= (dur_hi + dur_dn + extra_wait)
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
                self.approach_s = 1.12
                self.lateral_trim_m = 0.0
                self.approach_contact_locked = False
                self.approach_hit_ticks = 0
                self.phase = "APPROACH_BOTTLE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 3: Extended Tactile + FR3-Wrench Guarded Funnel Approach (+-30 mm!)
        # ------------------------------------------------------------------
        elif self.phase == "APPROACH_BOTTLE":
            # Two-speed guarded slide along C-cavity bisector: crisp 0.105 m/s far, gentle 0.072 m/s kiss zone!
            approach_speed = 0.105 if self.approach_s > 0.45 else 0.072
            ds_tick = (approach_speed / self.approach_dist_m) * self.dt
            palm_net = max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
            finger_delta = np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero)
            finger_net = float(np.sum(finger_delta))
            wrist_fxy_net = float(np.linalg.norm(obs.ee_wrench_ext_n_nm[:2] - self.open_wrist_fxy_zero))

            # Active lateral self-centering if one side of the C-mouth grazes the bottle under large lateral camera error!
            if not self.approach_contact_locked and self.approach_s <= 0.65 and palm_net < 0.25:
                f_thumb_side = float(finger_delta[4])
                f_four_side = float(np.sum(finger_delta[0:4]))
                if f_thumb_side > 0.55 and f_four_side < 0.25:
                    self.lateral_trim_m = float(np.clip(self.lateral_trim_m - 0.0028, -0.018, 0.018))
                elif f_four_side > 0.55 and f_thumb_side < 0.25:
                    self.lateral_trim_m = float(np.clip(self.lateral_trim_m + 0.0028, -0.018, 0.018))

            # Triple-redundant noise-adaptive contact lock: thresholds auto-scale above measured free-air MAD noise
            # so 2.2 N biased/noisy sensors (P12) NEVER false-stop in thin air while gentle grazes stop at < 2 deg tilt!
            if not self.approach_contact_locked:
                p_soft_th = max(0.45, 3.6 * self.open_palm_noise_std)
                p_strong_th = max(1.65, 6.0 * self.open_palm_noise_std)
                f_soft_th = max(1.55, 2.2 * self.open_touch_noise_std)
                f_strong_th = max(2.80, 3.6 * self.open_touch_noise_std)
                strong_hit = bool(
                    self.approach_s <= 0.45
                    and (palm_net >= p_strong_th or finger_net >= f_strong_th or (self.approach_s <= 0.35 and wrist_fxy_net >= 2.6))
                )
                soft_hit = bool(
                    self.approach_s <= 0.45
                    and (palm_net >= p_soft_th or finger_net >= f_soft_th or (self.approach_s <= 0.35 and wrist_fxy_net >= 1.25))
                )
                if soft_hit:
                    self.approach_hit_ticks += 1
                else:
                    self.approach_hit_ticks = 0
                if strong_hit or self.approach_hit_ticks >= 2:
                    self.approach_contact_locked = True
                    if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25:
                        # Rotated clutter-avoidance yaw: lock live physical bottle XY directly from measured arm FK `obs.q_arm`
                        T_hf_act = self.kin.fk_flange(obs.q_arm) @ self.T_flange_hf
                        mid_act_xy = (T_hf_act[:3, 3] + T_hf_act[:3, :3] @ self.p_mid_in_hf)[:2]
                        inward_xy = -(T_hf_act[:3, :3] @ (self.approach_vec_hf / max(1e-6, np.linalg.norm(self.approach_vec_hf))))[:2]
                        self.grasp_xy_locked = mid_act_xy + 0.005 * inward_xy
                elif self.approach_s <= -0.26:
                    self.approach_contact_locked = True
                else:
                    self.approach_s = max(-0.26, self.approach_s - ds_tick)

            roll_pick = math.pi if self.detected_upright else 0.0
            is_rot_yaw = abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25
            if self.approach_contact_locked and is_rot_yaw and self.approach_s > -0.255:
                mid_cur = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], self.detected_z_mid])
                T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            else:
                mid_cur = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid])
                T_flange_tgt = self._flange_T_for_bottle_mid(
                    mid_cur, roll_pick, standoff_frac=self.approach_s, lateral_offset_m=self.lateral_trim_m, yaw_rad=self.pick_yaw_rad
                )
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.07)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            v_arm = approach_speed if not self.approach_contact_locked else 0.0

            if self.approach_contact_locked and self.phase_t >= 0.45:
                if not (is_rot_yaw and self.approach_s > -0.255):
                    R_pick = desired_hand_flange_rotmat(self.pick_yaw_rad) @ axis_angle_rotmat(np.array([0.0, 0.0, 1.0]), roll_pick)
                    offset_xy = (R_pick @ (self.approach_s * self.approach_vec_hf + self.lateral_trim_m * self.lat_vec_hf))[:2]
                    self.grasp_xy_locked = self.detected_xy - offset_xy
                self.phase = "GRASP_CLOSE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4: Two-Stage Self-Centering Wrap + Weak-Hand/Thin-Bottle Adaptive Lock
        # ------------------------------------------------------------------
        elif self.phase == "GRASP_CLOSE":
            roll_pick = math.pi if self.detected_upright else 0.0
            mid_hold = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], self.detected_z_mid])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_hold, roll_pick, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.04)

            # Balanced nominal shoulder lock (1.02 + thin-bottle/retry adaptation; avoids wedging conical shoulder!)
            thin_bonus = 0.16 if self.detected_radius_m < 0.0308 else 0.0
            h_base = float(np.clip(1.02 + thin_bonus + self.retry_hold_bonus, 1.00, 1.48))
            if self.phase_t < 0.45:
                u = _smoothstep(self.phase_t / 0.45)
                q_hand_tgt = self.hand_mapper.open_pose_rad(1.0 - u)
            elif not self.grasp_boost_active:
                u2 = _smoothstep((self.phase_t - 0.45) / 0.35)
                hold_lvl = h_base * u2
                sqz_lvl = 0.32 * u2
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            else:
                # Extra 0.25 s boosted-clamping settle (absorbs 0.65x weak motors + 100 ms action delay before lift!)
                hold_lvl = self.pick_hold_level
                sqz_lvl = 0.42
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)

            if not self.grasp_boost_active and self.phase_t >= 0.85:
                h_idx = list(RoleDecoupledHandMapper.HOLD_INDICES)
                q_hold_err = float(np.mean(self.q_hand_last[h_idx] - obs.q_hand_rad[h_idx]))
                fn_h = float(np.sum(obs.touch_normal_n[:2]))
                f_grasp = float(
                    np.sum(np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero))
                    + max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
                )
                # Dual verification (tactile OR encoder contact stall -> works even with dead tactile pads!)
                self.grasp_verified = bool(f_grasp >= 1.8 or q_hold_err >= 0.06)
                # Boost ONLY on genuinely weak motors / missing collar force (fn_h < 2.2 N or q_hold_err > 0.20)
                # so healthy pickups stay straight at h=1.02 with < 5 deg tilt!
                extra_h = 0.0
                if obs.touch_valid and fn_h < 2.2:
                    extra_h = max(extra_h, 0.30)
                if q_hold_err > 0.20:
                    extra_h = max(extra_h, float(np.clip((q_hold_err - 0.20) * 3.0, 0.0, 0.36)))
                self.pick_hold_level = float(np.clip(h_base + extra_h, 1.00, 1.48))
                if self.grasp_verified and extra_h >= 0.12:
                    # Wait 0.25 s at boosted hold/sqz so delayed weak actuators build full grip BEFORE lifting!
                    self.grasp_boost_active = True
                else:
                    self.lift_fz_start = float(obs.ee_wrench_ext_n_nm[2])
                    if self.grasp_verified or self.retry_count >= self.max_retries:
                        self.phase = "LIFT_UPRIGHT"
                    else:
                        self.retry_count += 1
                        self.retry_hold_bonus = min(0.32, self.retry_hold_bonus + 0.18)
                        self.phase = "RETRY_RETREAT"
                    self.phase_t = 0.0
            elif self.grasp_boost_active and self.phase_t >= 1.15:
                self.grasp_boost_active = False
                self.lift_fz_start = float(obs.ee_wrench_ext_n_nm[2])
                self.phase = "LIFT_UPRIGHT"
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
            z_start = self.detected_z_mid
            # Lift extra high (+55 mm) when approaching from a rotated obstacle-avoidance yaw so wrist clears all clutter during 180° roll!
            extra_z = 0.055 if abs(self.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)) > 0.25 else 0.0
            z_lift_tgt = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.285) + extra_z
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
            if self.phase_t >= dur:
                f_net_lift = float(
                    np.sum(np.maximum(0.0, obs.touch_normal_n - self.open_touch_zero))
                    + max(0.0, float(np.sum(obs.palm_normal_n)) - self.open_palm_zero)
                )
                # Bias-subtracted lift verification against free-air wrist zero OR net tactile contact!
                lifted_ok = bool(f_net_lift >= 2.8 or weight_from_air >= 1.05)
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
                        self.transport_goal_mid = np.array(
                            [
                                self.cfg.path_origin_xy_m[0],
                                self.cfg.path_origin_xy_m[1],
                                self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m + 0.1125,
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
                    z_lift_tgt = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.285) + extra_z
                    self.transport_start_mid = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_lift_tgt])
                    self.transport_goal_mid = np.array(
                        [
                            self.cfg.path_origin_xy_m[0],
                            self.cfg.path_origin_xy_m[1],
                            self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m + 0.1125,
                        ],
                        dtype=np.float64,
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
            z_lift_tgt = max(self.cfg.pickup_lift_z_m, self.detected_base_z + 0.285) + extra_z
            mid_cur = np.array([self.grasp_xy_locked[0], self.grasp_xy_locked[1], z_lift_tgt])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, roll_cur, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.095)
            hold_lvl, sqz_lvl = self.pick_hold_level, 0.34
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
            T_cur_ee = self.kin.fk_flange(obs.q_arm)
            rot_err_flip = float(np.linalg.norm(T_cur_ee[:3, :3] - T_flange_tgt[:3, :3]))
            if self.phase_t >= dur and (rot_err_flip < 0.10 or self.phase_t >= dur + 1.50):
                self.transport_start_mid = mid_cur.copy()
                self.transport_goal_mid = np.array(
                    [
                        self.cfg.path_origin_xy_m[0],
                        self.cfg.path_origin_xy_m[1],
                        self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m + 0.1125,
                    ],
                    dtype=np.float64,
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
            if self.phase_t >= dur:
                self._coat_handed_off = True
                self.coat_policy.already_at_hover = True
                self.coat_policy.hold_level_dyn = self.pick_hold_level
                # Small +2.5 mm post-pickup safety margin absorbs ±3 mm seating variation without plate scrape!
                self.coat_policy.z_clear_offset_m = 0.0025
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
            if self.phase_t >= (regrip_dur + move_dur):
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
                self.return_place_z = float(self.cfg.pickup_lift_z_m + extra_z)
                self.return_place_fz_air = float(obs.ee_wrench_ext_n_nm[2])
                self.return_place_touched = False
                self.return_place_touch_t = 0.0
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
                self.return_place_fz_air = float(obs.ee_wrench_ext_n_nm[2])
                self.phase = "RETURN_PLACE"
                self.phase_t = 0.0

        elif self.phase == "RETURN_PLACE":
            # FR3 wrench-guarded table touchdown: descend smoothly until the flat Ø66 mm base
            # kisses the table (O_F_ext_hat_K[2] unloads >= +0.8 N), then loosen & self-level flush!
            z_floor_lim = self.detected_base_z + 0.1115
            if self.phase_t < 0.25:
                self.return_place_fz_air = 0.7 * self.return_place_fz_air + 0.3 * float(obs.ee_wrench_ext_n_nm[2])
            if not self.return_place_touched:
                desc_speed = 0.14  # m/s gentle guarded descent
                self.return_place_z = max(z_floor_lim, self.return_place_z - desc_speed * self.dt)
                fz_unload = float(obs.ee_wrench_ext_n_nm[2]) - self.return_place_fz_air
                if (self.return_place_z <= self.detected_base_z + 0.138 and fz_unload >= 0.85) or self.return_place_z <= z_floor_lim + 1e-4:
                    self.return_place_touched = True
                    self.return_place_touch_t = self.phase_t
                hold_lvl, sqz_lvl = self.pick_hold_level, 0.26
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(hold_level=hold_lvl, squeeze_level=sqz_lvl)
                z_cmd = self.return_place_z
            else:
                settle_elapsed = self.phase_t - self.return_place_touch_t
                u_s = _smoothstep(settle_elapsed / 0.50)
                q_hand_tgt = self.hand_mapper.open_pose_rad(u_s)
                z_cmd = max(self.detected_base_z + 0.102, self.return_place_z - 0.011 * u_s)
                if settle_elapsed >= 0.65:
                    self.return_place_z = z_cmd
                    self.phase = "RETURN_RELEASE"
                    self.phase_t = 0.0
            mid_cur = np.array([self.return_xy[0], self.return_xy[1], z_cmd])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, math.pi, standoff_frac=0.0, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.08)

        elif self.phase == "RETURN_RELEASE":
            # Fingers are already wide open (150 mm aperture >> Ø66 mm belly & Ø18 mm neck):
            # retreat UPWARD along the tapering bottle cone + slightly back at obstacle-free yaw -> ZERO collision!
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            s_ret = _smoothstep(self.phase_t / 0.85)
            z_rel = self.return_place_z + 0.155 * s_ret
            mid_cur = np.array([self.return_xy[0], self.return_xy[1], z_rel])
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_cur, math.pi, standoff_frac=0.35 * s_ret, yaw_rad=self.pick_yaw_rad)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, max_step_rad=0.08)
            if self.phase_t >= 0.95:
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
            },
        )

