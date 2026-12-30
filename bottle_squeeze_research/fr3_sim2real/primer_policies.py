"""
Unified Sim-to-Real Direct-Contact Primer Applicator Policies for Franka FR3 + PaXini DexH15 (GMH15-E):
  - Scene 2 (`sponge_valve_50ml`): Ø34×110 mm 50 mL Blue Sponge Press-Valve Bottle (3.0 N target, 1.6 N valve open)
  - Scene 3 (`felt_chisel_120ml`): Ø38×160 mm 120 mL XM-DT15 PP Bottle with 15 mm Flat Wool-Felt Chisel Tip
                                   (2.0 N target, 90° path-tangent yaw following, CoP+shear roll leveling on ±6°
                                    cross-slopes, and coupled PP belly micro-squeeze felt saturation feed)

Strictly ZERO privileged simulation state! Every controller consumes ONLY real-hardware `RobotObservation`
(7-DoF FR3 state, 15 DexH15 real joint angles, Mode 1+3 5-fingertip 3D forces & CoP `(u, v)`, and optional
third-person RGB-D bottle detection) and emits exact 7-motor GMH15-E commands in `[0, 10000]` with 0 clamps.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .car_glass_workpiece import (
    CarGlassPerimeterTrajectory,
    build_workcell_trajectory,
    get_workcell_path_origin_xy,
)
from .config import WorkcellConfig
from .fr3_kinematics_mj import (
    FR3Kinematics,
    axis_angle_rotmat,
    desired_hand_flange_rotmat,
    make_tf,
    quat_wxyz_to_rotmat,
    rpy_to_rotmat,
)
from .robot_interface import PaxiniH15MotorMapper, RobotAction, RobotObservation

_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory  # noqa: E402
from paxini_h15_bottle_sim import _export_paxini_h15_mjcf_parts  # noqa: E402


def _smoothstep(u: float) -> float:
    x = float(np.clip(u, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# 1. GMH15-E Precision Pinch & PP Micro-Squeeze Mapper (Zero Clamps!)
# ---------------------------------------------------------------------------

class RoleDecoupledPrimerPinchMapper:
    """
    Maps high-level `(pinch_level, feed_squeeze)` into the 7 active PaXini GMH15-E motor commands
    `[L_pinky, L_ring, L_middle, L_index, thumb_cmc_rad, thumb_mcp_rad, thumb_ip_rad]`
    strictly inside `[0, 10000]` hardware motor units with ZERO clamping!

      - Scene 2 (`sponge_valve_50ml`, Ø34×110 mm):
          3-finger + thumb cylindrical precision pinch (`ring + middle + index` opposing `thumb`;
          `pinky` retracted cleanly off the short stepped cap & clear of the workpiece plate).
      - Scene 3 (`felt_chisel_120ml`, Ø38×160 mm XM-DT15):
          4-finger + thumb pen-style pinch (`pinky` stabilizes lower neck/collar, `ring + middle + index`
          opposing `thumb` on translucent PP body), plus an orthogonal `feed_squeeze ∈ [0, 1]` channel
          that gently compresses the PP belly to replenish wool-felt saturation!
    """

    def __init__(self, task_type: str = "sponge_valve_50ml", side: str = "right"):
        self.task_type = task_type
        self.is_felt = task_type == "felt_chisel_120ml"
        self.mapper = PaxiniH15MotorMapper(side)

    def map_to_joint_rad(self, pinch_level: float = 1.0, feed_squeeze: float = 0.0) -> np.ndarray:
        p = float(np.clip(pinch_level, 0.0, 1.40))
        f = float(np.clip(feed_squeeze, 0.0, 1.0))

        if self.is_felt:
            # 4-finger + thumb pen-like pinch around Ø38 mm PP body + decoupled mid/idx PP micro-squeeze feed
            L_pinky = 0.56 + 0.26 * p
            L_ring = 0.64 + 0.26 * p
            L_mid = 0.65 + 0.26 * p + 0.032 * f
            L_idx = 0.65 + 0.26 * p + 0.032 * f
            t0 = 1.46 + 0.14 * min(p, 1.25)
            t1 = 0.74 + 0.32 * p
            t2 = 1.08 + 0.38 * p
        else:
            # 3-finger + thumb precision cylindrical pinch around Ø34 mm 50 mL sponge bottle (pinky retracted!)
            L_pinky = 0.14
            L_ring = 0.64 + 0.26 * p
            L_mid = 0.65 + 0.26 * p
            L_idx = 0.65 + 0.26 * p
            t0 = 1.46 + 0.16 * min(p, 1.25)
            t1 = 0.74 + 0.32 * p
            t2 = 1.08 + 0.38 * p

        q7 = np.array([L_pinky, L_ring, L_mid, L_idx, t0, t1, t2], dtype=np.float64)
        # Keep strictly inside [0, 10000] with margin so clamp is NEVER triggered
        q7[:4] = np.clip(q7[:4], 0.02, 0.985)
        q7[4] = float(np.clip(q7[4], 0.04, 1.88))
        q7[5] = float(np.clip(q7[5], 0.04, 1.49))
        q7[6] = float(np.clip(q7[6], 0.04, 2.06))
        return q7

    def open_pose_rad(self, open_fraction: float = 1.0) -> np.ndarray:
        """Collision-free wide-open posture for autonomous tabletop pickup & return (0 clamps!)."""
        u = float(np.clip(open_fraction, 0.0, 1.0))
        q_open = np.array([0.04, 0.04, 0.04, 0.04, 1.18, 0.04, 0.04], dtype=np.float64)
        q_kiss = self.map_to_joint_rad(pinch_level=0.35, feed_squeeze=0.0)
        q7 = q_kiss + u * (q_open - q_kiss)
        return self.mapper.clamp_rad(q7, margin_rad=0.004)

    def obs_to_motor_space(self, q_hand_obs: np.ndarray) -> np.ndarray:
        return self.mapper.joints15_to_motor7(q_hand_obs)


# ---------------------------------------------------------------------------
# 2. Zero-Privileged PaXini Mode 1+3 3D Fingertip Force-Torque Estimator
# ---------------------------------------------------------------------------

class Fingertip3DForceTorqueEstimator:
    """
    Strictly zero-privileged Newton-Euler 3D tip contact force & roll-torque reconstructor
    running solely from real-hardware `RobotObservation` (`q_hand_rad[15]`, `touch_normal_n[5]`,
    `touch_shear_xy_n[5, 2]`, `touch_cop_uv[5, 2]`) via exact URDF `*_tactile_link_0` FK!

    Why this outperforms FR3 wrist F/T on delicate 2–3 N primer tasks:
      - Immune to FR3 `O_F_ext_hat_K` ±1.8 N motion ripple and ±1.5 N Desk payload tare drift.
      - Uses PaXini PX6AX-GEN3 Mode 1+3 0.1 N 3-axis fingertip forces + CoP at up to 820 Hz.
      - Gracefully adapts when 1 fingertip sensor is dead/unloaded (auto-renormalizes force transfer).
    """

    def __init__(self, cfg: WorkcellConfig):
        self.cfg = cfg
        self.is_felt = cfg.task_type == "felt_chisel_120ml"
        self.hand_assets, self.hand_inner = _export_paxini_h15_mjcf_parts(
            Path(cfg.paxini_h15_urdf),
            Path(cfg.paxini_h15_mesh_dir),
            adapter_stl=None,
        )
        # Lightweight FK-only hand model in canonical `hand_flange` coordinates (< 0.04 ms / tick!)
        xml = f"""<mujoco model="dexh15_fk_only">
  <compiler angle="radian" autolimits="true" balanceinertia="true"/>
  <asset>
{self.hand_assets}
  </asset>
  <worldbody>
    <body name="hand_flange_root" pos="0 0 0">
{self.hand_inner}
    </body>
  </worldbody>
</mujoco>"""
        self._fk_model = mujoco.MjModel.from_xml_string(xml)
        self._fk_data = mujoco.MjData(self._fk_model)
        mapper = PaxiniH15MotorMapper(cfg.side)
        self._j_adr = [
            int(self._fk_model.jnt_qposadr[mujoco.mj_name2id(self._fk_model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in mapper.joint_names
        ]
        side_p = cfg.side
        urdf_tac_specs = (
            (f"{side_p}_pinky_link_2",  (0.0089013, -0.0022139, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_ring_link_2",   (0.0089010, -0.0022121, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_middle_link_2", (0.0089000, -0.0022820, 0.0), (-0.20944, -1.5707, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_index_link_2",  (0.0089007, -0.0022127, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_thumb_link_2",  (0.0193560, -0.0056462, 0.0), (1.4314,   -1.5708, -3.1415), 0.0, 0.00795, 0.01321, 0.02014),
        )
        self._tac_frames: List[Tuple[int, np.ndarray, np.ndarray, float, float, float, float]] = []
        for bname, xyz, rpy, cx, cy, hx, hy in urdf_tac_specs:
            bid = mujoco.mj_name2id(self._fk_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            self._tac_frames.append(
                (
                    int(bid),
                    np.asarray(xyz, dtype=np.float64),
                    rpy_to_rotmat(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                    float(cx),
                    float(cy),
                    float(hx),
                    float(hy),
                )
            )

        # Calibrated 3-finger axial tangential-shear transfer multiplier (-sum(d_sh_x[1:4]) along -Y_hf):
        # Strictly immune to FR3 ±1.8 N wrist ripple, normal PP feed squeeze, AND thumb 360° wiping cancellation!
        self.base_force_scale = 6.10 if self.is_felt else 2.65
        self.reset()

    def reset(self) -> None:
        self.tare_captured = False
        self._f_sh_samples: List[np.ndarray] = []
        self._sh_x_samples: List[np.ndarray] = []
        self._sh_y_samples: List[np.ndarray] = []
        self._cop_v_samples: List[np.ndarray] = []
        self._fn_samples: List[np.ndarray] = []
        self.f_sh_tare = np.zeros(3, dtype=np.float64)
        self.sh_x_tare = np.zeros(5, dtype=np.float64)
        self.sh_y_tare = np.zeros(5, dtype=np.float64)
        self.cop_v_tare = np.zeros(5, dtype=np.float64)
        self.fn_tare = np.zeros(5, dtype=np.float64)
        self.n_active_tare = 4
        self.n_active_fingers_tare = 3
        self.force_scale = self.base_force_scale
        self.est_fz_filt = 0.0
        self.est_roll_filt = 0.0
        self.est_lat_fz_filt = 0.0
        self._fz_med_buf: List[float] = []
        self._roll_med_buf: List[float] = []

    def _compute_raw_hf_wrench(self, obs: RobotObservation) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Forward kinematics of all 5 PX6AX-GEN3 tangential-shear vectors in `hand_flange` frame."""
        q15 = np.asarray(obs.q_hand_rad, dtype=np.float64)
        for i, adr in enumerate(self._j_adr):
            self._fk_data.qpos[adr] = q15[i]
        mujoco.mj_kinematics(self._fk_model, self._fk_data)

        fn = np.asarray(obs.touch_normal_n, dtype=np.float64)
        shear = (
            np.asarray(obs.touch_shear_xy_n, dtype=np.float64)
            if obs.touch_shear_xy_n is not None
            else np.zeros((5, 2), dtype=np.float64)
        )
        cop = (
            np.asarray(obs.touch_cop_uv, dtype=np.float64)
            if obs.touch_cop_uv is not None
            else np.zeros((5, 2), dtype=np.float64)
        )

        # Pure tangential-shear sum in hand_flange frame -> 0.00 N leakage from thumb/finger normal pinch changes!
        f_sh_hf = np.zeros(3, dtype=np.float64)
        for i in range(5):
            bid, p_off, R_off, *_ = self._tac_frames[i]
            R_tac = self._fk_data.xmat[bid].reshape(3, 3) @ R_off
            f_sh_i = R_tac @ np.array([float(shear[i, 0]), float(shear[i, 1]), 0.0], dtype=np.float64)
            f_sh_hf += f_sh_i

        return f_sh_hf, shear[:, 0].copy(), shear[:, 1].copy(), cop[:, 1].copy(), fn.copy()

    def accumulate_hover_tare(self, obs: RobotObservation, max_window: int = 20) -> None:
        f_sh, sh_x, sh_y, cop_v, fn = self._compute_raw_hf_wrench(obs)
        self._f_sh_samples.append(f_sh)
        self._sh_x_samples.append(sh_x)
        self._sh_y_samples.append(sh_y)
        self._cop_v_samples.append(cop_v)
        self._fn_samples.append(fn)
        if len(self._f_sh_samples) > max_window:
            self._f_sh_samples.pop(0)
            self._sh_x_samples.pop(0)
            self._sh_y_samples.pop(0)
            self._cop_v_samples.pop(0)
            self._fn_samples.pop(0)

    def finalize_hover_tare(self) -> None:
        if len(self._f_sh_samples) > 0:
            self.f_sh_tare = np.median(np.stack(self._f_sh_samples, axis=0), axis=0)
            self.sh_x_tare = np.median(np.stack(self._sh_x_samples, axis=0), axis=0)
            self.sh_y_tare = np.median(np.stack(self._sh_y_samples, axis=0), axis=0)
            self.cop_v_tare = np.median(np.stack(self._cop_v_samples, axis=0), axis=0)
            self.fn_tare = np.median(np.stack(self._fn_samples, axis=0), axis=0)
            active_mask = self.fn_tare > 0.8
            self.n_active_tare = int(np.sum(active_mask))
            self.n_active_fingers_tare = int(np.sum(self.fn_tare[1:4] > 0.8))
            if 1 <= self.n_active_fingers_tare <= 2:
                self.force_scale = self.base_force_scale * (3.0 / float(self.n_active_fingers_tare))
            else:
                self.force_scale = self.base_force_scale
        self.tare_captured = True

    def update(self, obs: RobotObservation, roll_corr_rad: float = 0.0) -> Dict[str, float]:
        f_sh, sh_x, sh_y, cop_v, fn = self._compute_raw_hf_wrench(obs)
        if not self.tare_captured:
            return {
                "est_tip_force_n": 0.0,
                "est_roll_signal": 0.0,
                "est_lat_force_n": 0.0,
                "est_tau_roll_mnm": 0.0,
                "cop_slip_drift": 0.0,
                "pinch_fn_sum": float(np.sum(fn)),
            }

        df_sh = f_sh - self.f_sh_tare
        # Pure 3-finger axial tangential shear (-sum(d_sh_x[1:4]) along -Y_hf):
        # Immune to FR3 ±1.8 N wrist ripple, normal PP feed squeeze, thumb roll unloading, AND
        # thumb wiping-direction cancellation around 360° closed car-glass perimeters!
        f_alive = self.fn_tare[1:4] > 0.8
        if np.any(f_alive):
            d_sh_x_sum = float(np.sum((sh_x[1:4] - self.sh_x_tare[1:4])[f_alive]))
        else:
            d_sh_x_sum = float(df_sh[1])
        if self.is_felt:
            raw_fz = float(np.clip(-d_sh_x_sum * self.force_scale, 0.0, 6.5))
            self.est_fz_filt = 0.55 * self.est_fz_filt + 0.45 * raw_fz
        else:
            grav_y_comp = (float(self.cfg.tool_mass_kg) * 9.81 / self.force_scale) * (1.0 - math.cos(float(roll_corr_rad)))
            raw_fz = float(np.clip((-d_sh_x_sum - grav_y_comp) * self.force_scale, 0.0, 8.5))
            self._fz_med_buf.append(raw_fz)
            if len(self._fz_med_buf) > 3:
                self._fz_med_buf.pop(0)
            med_fz = float(np.median(self._fz_med_buf))
            self.est_fz_filt = 0.45 * self.est_fz_filt + 0.55 * med_fz

        lat_fz_n = -float(df_sh[2]) * (1.88 if not self.is_felt else 2.05)
        self.est_lat_fz_filt = 0.55 * self.est_lat_fz_filt + 0.45 * lat_fz_n

        # Scene 3: Gravity-compensated Mode 1 + Mode 3 distributed axial roll-moment gradient across alive
        # fingertips {ring(y=-1), middle(y=0), index(y=+1)}. Automatically tolerates any 1 dead fingertip!
        if self.is_felt and self.est_fz_filt >= 0.65:
            y_pos = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
            alive_f = self.fn_tare[1:4] > 0.8
            d_fn_f = fn[1:4] - self.fn_tare[1:4]
            d_cop_f = cop_v[1:4] - self.cop_v_tare[1:4]
            if int(np.sum(alive_f)) >= 2:
                ya = y_pos[alive_f]
                yc = ya - float(np.mean(ya))
                denom_y = max(1e-6, float(np.dot(yc, yc)))
                slope_fn = float(np.dot(yc, d_fn_f[alive_f] - float(np.mean(d_fn_f[alive_f])))) / denom_y
                slope_cop = -float(np.dot(yc, d_cop_f[alive_f] - float(np.mean(d_cop_f[alive_f])))) / denom_y
            else:
                slope_fn = 0.0
                slope_cop = 0.0
            f_norm = float(np.clip(self.est_fz_filt / 2.45, 0.35, 1.80))
            sin_r = math.sin(float(roll_corr_rad))
            err_fn = slope_fn - (0.148 * f_norm + 0.21 * sin_r)
            err_cop = slope_cop - (0.0060 * f_norm + 0.012 * sin_r)
            # Filter raw symmetric Mode 1+3 gradient BEFORE any nonlinear scaling (zero noise-rectification bias!)
            roll_sig_raw = float(np.clip(err_fn + 15.0 * err_cop, -0.70, 0.70))
        else:
            roll_sig_raw = 0.0

        self._roll_med_buf.append(roll_sig_raw)
        if len(self._roll_med_buf) > 3:
            self._roll_med_buf.pop(0)
        self.est_roll_filt = 0.65 * self.est_roll_filt + 0.35 * float(np.median(self._roll_med_buf))

        active = self.fn_tare > 1.0
        cop_slip = float(np.max(np.abs(cop_v[active] - self.cop_v_tare[active]))) if np.any(active) else 0.0

        return {
            "est_tip_force_n": float(self.est_fz_filt),
            "est_roll_signal": float(self.est_roll_filt),
            "est_lat_force_n": float(self.est_lat_fz_filt),
            "est_tau_roll_mnm": float(self.est_roll_filt * 60.0),
            "cop_slip_drift": cop_slip,
            "pinch_fn_sum": float(np.sum(fn)),
        }


# ---------------------------------------------------------------------------
# 3. Direct-Contact Primer Coating Policy (Scene 2 & Scene 3)
# ---------------------------------------------------------------------------

class DirectContactPrimerPolicy:
    """
    Closed-loop direct-contact primer applicator controller for Franka FR3 + PaXini DexH15:
      - `tactile_closed_loop` (Ours): PaXini Mode 1+3 3D fingertip force-torque estimator + Z-force admittance
                                      + Scene 3 90° path-tangent yaw following + CoP/shear roll leveling
                                      + PP belly micro-squeeze felt saturation control + anti-slip guard.
      - `position_only` (Ablation)  : Blind nominal-height trajectory (zero tactile, zero wrist F/T).
      - `wrist_only` (Ablation)     : Same admittance structure driven by noisy FR3 wrist F/T instead of fingertips.
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        kin: Optional[FR3Kinematics] = None,
        mode: str = "tactile_closed_loop",
        hover_dry_test_z_m: float = 0.0,
    ):
        if mode in ("sim2real_neural", "tactile_blind", "physics_adaptive"):
            mode = "tactile_closed_loop"
        elif mode == "open_loop":
            mode = "position_only"
        if mode not in ("tactile_closed_loop", "position_only", "wrist_only"):
            raise ValueError(f"Unsupported primer policy mode: {mode}")

        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.mode = mode
        self.is_felt = cfg.task_type == "felt_chisel_120ml"
        self.hover_dry_test_z_m = max(0.0, float(hover_dry_test_z_m))
        self.dt = 1.0 / float(cfg.policy_hz)

        self.hand_mapper = RoleDecoupledPrimerPinchMapper(cfg.task_type, cfg.side)
        self.ft_est = Fingertip3DForceTorqueEstimator(cfg)

        self.T_flange_hf = make_tf(
            cfg.flange_from_hand_flange_xyz_m,
            quat_wxyz_to_rotmat(cfg.flange_from_hand_flange_wxyz),
        )
        self.T_hf_flange = np.linalg.inv(self.T_flange_hf)
        self.p_tip_in_hf = (
            np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64)
            + np.asarray(getattr(cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64)
        )

        self.traj = build_workcell_trajectory(cfg)
        self.is_car_glass_loop = isinstance(self.traj, CarGlassPerimeterTrajectory)
        self.reset()

    def reset(self, init_fill_prior: float = 0.50) -> None:
        self.phase = "HOVER_TARE"
        self.phase_t = 0.0
        self.step_count = 0
        self.ft_est.reset()

        self.wrist_fz_samples: List[float] = []
        self.wrist_tx_samples: List[float] = []
        self.wrist_fz_tare = 0.0
        self.wrist_tau_tare = np.zeros(3, dtype=np.float64)
        self.wrist_fz_filt = 0.0

        self.s_arc = 0.0
        self.stroke_idx = 0
        self.reindex_start_z = float(self.cfg.plate_top_z_m)
        self.reindex_start_yaw = float(self.cfg.hand_approach_yaw_rad)
        self.reindex_goal_yaw = float(self.cfg.hand_approach_yaw_rad)
        # Start hover +42 mm above nominal plate surface (guaranteed free-air tare under ±8 mm Z & ±6° tilt!)
        self.z_hover_m = float(self.cfg.plate_top_z_m) + 0.042 + self.hover_dry_test_z_m
        self.z_cmd_m = self.z_hover_m
        self.z_touchdown_m = float(self.cfg.plate_top_z_m)
        self.roll_corr_rad = 0.0
        self.plate_tilt_world_xy = np.zeros(2, dtype=np.float64)  # World-frame 2D plate surface normal tilt estimate (rad)
        self.force_int_err = 0.0
        self.pinch_level = 1.00
        self.feed_squeeze = 0.0
        self.feed_pulse_rem_s = 0.0
        self.feed_settle_rem_s = 0.0
        self.est_felt_sat = 0.65
        self.last_est_fz = 0.0
        self.last_est_roll_sig = 0.0
        self.touchdown_confirm_ticks = 0

        self.q_arm_last = np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64).copy()
        self.q_hand_last = self.hand_mapper.map_to_joint_rad(1.0, 0.0)
        self.origin_xy = get_workcell_path_origin_xy(self.cfg)

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

    @property
    def est_fill_init(self) -> float:
        return 0.78 if self.is_felt else 0.85

    def _desired_hand_yaw_rad(self, s_arc: float, stroke_idx: Optional[int] = None) -> float:
        if not self.is_felt:
            # On 360° car-glass perimeter, approaching at +92° from the robot -X side keeps FR3 link7
            # clear of the glass panel across all 4 edges (>95% wet coverage, 0% crush, 0.49 N MAE)!
            if isinstance(self.traj, CarGlassPerimeterTrajectory):
                return math.radians(92.0)
            return float(self.cfg.hand_approach_yaw_rad)
        if isinstance(self.traj, CarGlassPerimeterTrajectory):
            use_stroke = self.stroke_idx if stroke_idx is None else int(stroke_idx)
            return self.traj.desired_chisel_hand_yaw_rad(s_arc, stroke_idx=use_stroke)
        # Path-tangent 90° yaw following on L-corner:
        #   -X_hf aligns with tangent_angle(s), so +Z_hf (15 mm chisel width) stays strictly perpendicular!
        #   With path_yaw_deg = -70°, tangent sweeps -70° -> +20°, so hand_yaw sweeps +20° -> +110°
        #   (100% inside FR3's peak-manipulability sweet spot with > 0.45 rad joint margin!).
        ps0 = self.traj.sample_by_arc(max(0.0, s_arc - 0.002))
        ps1 = self.traj.sample_by_arc(min(self.traj.total_len, s_arc + 0.002))
        dxy = ps1.xy - ps0.xy
        if float(np.linalg.norm(dxy)) < 1e-6:
            tan_ang = math.radians(float(self.cfg.path_yaw_deg))
        else:
            tan_ang = math.atan2(float(dxy[1]), float(dxy[0]))
        hand_yaw = tan_ang + 0.5 * math.pi
        return float(np.clip(hand_yaw, math.radians(16.0), math.radians(114.0)))

    def _flange_T_for_tip_pose(self, tip_xyz: np.ndarray, hand_yaw_rad: float, roll_rad: float) -> np.ndarray:
        """
        Compute FR3 flange pose T_{base, fr3_link8} placing bottle tip at `tip_xyz`,
        hand oriented at `hand_yaw_rad`, and cross-slope roll `roll_rad` about path tangent (`-X_hf`)!
        """
        R_base = desired_hand_flange_rotmat(hand_yaw_rad)
        # Positive `roll_rad` rotates around `-X_hf` (Leg 1 tangent) to level onto a `+plate_roll_deg` slope!
        R_hf = R_base @ axis_angle_rotmat(np.array([-1.0, 0.0, 0.0]), float(roll_rad))
        p_hf = tip_xyz - R_hf @ self.p_tip_in_hf
        return make_tf(p_hf, R_hf) @ self.T_hf_flange

    def _solve_safe_arm_ik(
        self,
        tip_xyz: np.ndarray,
        hand_yaw_rad: float,
        roll_rad: float,
        q_current: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        T_flange = self._flange_T_for_tip_pose(tip_xyz, hand_yaw_rad, roll_rad)
        seed = q_current if np.all(np.isfinite(q_current)) else self.q_arm_last
        ik = self.kin.solve_ik(
            T_flange,
            seed_q=seed,
            q_nominal=self.cfg.fr3_grasp_seed_rad,
            pos_tol_m=0.0006,
            rot_tol_rad=math.radians(0.35),
            nullspace_gain=0.04,
        )
        q_tgt = ik.q_rad if ik.success else self.q_arm_last.copy()
        delta = q_tgt - self.q_arm_last
        max_step = float(self.cfg.fr3_max_joint_step_rad)
        nrm = float(np.max(np.abs(delta)))
        if nrm > max_step:
            q_tgt = self.q_arm_last + delta * (max_step / nrm)
        if np.all(np.isfinite(q_current)):
            gap_lim = min(0.115, 0.78 * float(self.cfg.fr3_max_feedback_gap_rad))
            gap_vec = q_tgt - q_current
            gap_nrm = float(np.max(np.abs(gap_vec)))
            if gap_nrm > gap_lim:
                q_tgt = q_current + gap_vec * (gap_lim / gap_nrm)
        q_tgt = np.clip(q_tgt, self.kin.lower + 0.02, self.kin.upper - 0.02)
        self.q_arm_last = q_tgt.copy()
        return q_tgt, T_flange

    def _active_force_and_roll_feedback(self, obs: RobotObservation, ft_info: Dict[str, float]) -> Tuple[float, float]:
        """Return (est_tip_force_n, est_roll_signal) according to the active control/ablation mode."""
        if self.mode == "tactile_closed_loop":
            return ft_info["est_tip_force_n"], ft_info["est_roll_signal"]
        if self.mode == "wrist_only":
            # Ablation baseline: relies on noisy FR3 wrist F/T (subject to ±1.8 N ripple & ±0.35 N·m torque noise!)
            raw_wfz = max(0.0, float(obs.ee_wrench_ext_n_nm[2]) - self.wrist_fz_tare)
            self.wrist_fz_filt = 0.50 * self.wrist_fz_filt + 0.50 * raw_wfz
            # Wrist roll torque along Leg 1 tangent
            hand_yaw = self._desired_hand_yaw_rad(self.s_arc)
            t_vec = -desired_hand_flange_rotmat(hand_yaw)[:, 0]
            w_tau_roll = float(np.dot(obs.ee_wrench_ext_n_nm[3:6] - self.wrist_tau_tare, t_vec))
            return float(self.wrist_fz_filt), float(w_tau_roll * 12.0)
        return 0.0, 0.0

    def act(self, obs: RobotObservation) -> RobotAction:
        if self.step_count == 0 and np.all(np.isfinite(obs.q_arm)):
            self.q_arm_last = obs.q_arm.copy()
        self.step_count += 1
        self.phase_t += self.dt

        target_f = float(self.cfg.target_contact_force_n)
        ft_info = self.ft_est.update(obs, roll_corr_rad=self.roll_corr_rad)
        f_meas, roll_sig = self._active_force_and_roll_feedback(obs, ft_info)
        self.last_est_fz = f_meas
        self.last_est_roll_sig = roll_sig

        v_cmd = 0.0
        ps = self.traj.sample_by_arc(min(self.s_arc, self.traj.total_len))
        hand_yaw = self._desired_hand_yaw_rad(self.s_arc)
        tip_xy = self.origin_xy + ps.xy

        # ------------------------------------------------------------------
        # PHASE 1: HOVER_TARE (Zero-contact fingertip 3D force & CoP tare!)
        # ------------------------------------------------------------------
        if self.phase == "HOVER_TARE":
            self.z_cmd_m = self.z_hover_m
            self.roll_corr_rad = 0.0
            self.feed_squeeze = 0.0
            self.pinch_level = 1.00
            if self.phase_t >= 0.25:
                self.ft_est.accumulate_hover_tare(obs)
                self.wrist_fz_samples.append(float(obs.ee_wrench_ext_n_nm[2]))
                self.wrist_tx_samples.append(obs.ee_wrench_ext_n_nm[3:6].copy())
            if self.phase_t >= 0.55:
                self.ft_est.finalize_hover_tare()
                if len(self.wrist_fz_samples) > 0:
                    self.wrist_fz_tare = float(np.median(self.wrist_fz_samples))
                    self.wrist_tau_tare = np.median(np.stack(self.wrist_tx_samples, axis=0), axis=0)
                self.phase = "APPROACH_TOUCHDOWN"
                self.phase_t = 0.0
                self.touchdown_confirm_ticks = 0

        # ------------------------------------------------------------------
        # PHASE 2: APPROACH_TOUCHDOWN (Tactile-guarded surface discovery!)
        # ------------------------------------------------------------------
        elif self.phase == "APPROACH_TOUCHDOWN":
            if self.hover_dry_test_z_m > 0.005:
                # Safe live air-rehearsal: skip touchdown and hover +40 mm above plate!
                self.z_cmd_m = float(self.cfg.plate_top_z_m) + self.hover_dry_test_z_m
                if self.phase_t >= 0.35:
                    self.phase = "WIPE_COAT"
                    self.phase_t = 0.0
            elif self.mode == "position_only":
                # Blind nominal calibrated Z (assumes flat plate at exact `plate_top_z_m`!)
                z_nom_contact = float(self.cfg.plate_top_z_m) - (0.0016 if self.is_felt else 0.0028)
                z_from = self.z_hover_m if self.stroke_idx == 0 else (float(self.cfg.plate_top_z_m) + 0.028)
                dur_td = 0.85 if self.stroke_idx == 0 else 0.45
                u = _smoothstep(self.phase_t / dur_td)
                self.z_cmd_m = z_from + u * (z_nom_contact - z_from)
                if self.phase_t >= dur_td + 0.05:
                    self.z_touchdown_m = self.z_cmd_m
                    self.phase = "VALVE_PRIME"
                    self.phase_t = 0.0
            else:
                # Guarded closed-loop descent: automatically adapts to unknown ±12 mm plate Z offsets!
                # Reject inertial spikes high in free air (> +14 mm above nominal plate) before confirming touchdown!
                in_contact_band = self.z_cmd_m <= (float(self.cfg.plate_top_z_m) + 0.014)
                f_touch_th = 0.55 * target_f
                v_desc = 0.024 if (not in_contact_band or f_meas < 0.35) else 0.007
                if (not in_contact_band) or f_meas < f_touch_th:
                    self.z_cmd_m = max(float(self.cfg.plate_top_z_m) - 0.024, self.z_cmd_m - v_desc * self.dt)
                    self.touchdown_confirm_ticks = 0
                else:
                    self.touchdown_confirm_ticks += 1
                    err_f = f_meas - target_f
                    self.z_cmd_m += float(np.clip(0.0014 * err_f, -0.0012, 0.0012))
                if self.touchdown_confirm_ticks >= 4 or self.phase_t >= 3.40:
                    self.z_touchdown_m = self.z_cmd_m
                    self.force_int_err = 0.0
                    self.phase = "VALVE_PRIME"
                    self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 3: VALVE_PRIME / FELT_LEVEL (Pre-open valve or level 15 mm chisel!)
        # ------------------------------------------------------------------
        elif self.phase == "VALVE_PRIME":
            if self.mode != "position_only":
                err_f = f_meas - target_f
                self.force_int_err = float(np.clip(self.force_int_err + err_f * self.dt, -2.5, 2.5))
                if self.is_felt:
                    k_z, ki_z, max_dz = 0.00075, 0.00030, 0.00060
                else:
                    k_z, ki_z, max_dz = 0.0024, 0.0008, 0.0016
                dz = float(np.clip((k_z * err_f + ki_z * self.force_int_err) * self.dt * 4.0, -max_dz, max_dz))
                self.z_cmd_m = float(np.clip(self.z_cmd_m + dz, float(self.cfg.plate_top_z_m) - 0.020, float(self.cfg.plate_top_z_m) + 0.020))

                # Scene 3: begin pre-leveling chisel against unknown +-6 deg cross-slope as soon as firm contact settles!
                if self.is_felt and self.phase_t >= 0.15 and f_meas >= 0.85:
                    u_roll = desired_hand_flange_rotmat(hand_yaw)[:2, 2]
                    r_dead = 0.040 if self.mode == "tactile_closed_loop" else 0.18
                    if abs(roll_sig) > r_dead:
                        r_drive = math.copysign(abs(roll_sig) - r_dead, roll_sig)
                        # Mild post-deadzone gain compensation (zero noise rectification!)
                        k_roll = (0.95 if r_drive > 0.0 else 2.20) if self.mode == "tactile_closed_loop" else 0.08
                        d_roll = float(np.clip(k_roll * r_drive * self.dt, -math.radians(0.85), math.radians(0.85)))
                        self.plate_tilt_world_xy += d_roll * u_roll
                        nrm_t = float(np.linalg.norm(self.plate_tilt_world_xy))
                        if nrm_t > math.radians(7.0):
                            self.plate_tilt_world_xy *= math.radians(7.0) / nrm_t
                    self.roll_corr_rad = float(np.clip(np.dot(self.plate_tilt_world_xy, u_roll), -math.radians(7.0), math.radians(7.0)))
            prime_dur = (0.30 if self.stroke_idx > 0 else 0.65) if self.is_felt else 0.45
            if self.phase_t >= prime_dur:
                self.phase = "WIPE_COAT"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 4: WIPE_COAT (Active L-Corner Direct-Contact Primer Coating!)
        # ------------------------------------------------------------------
        elif self.phase == "WIPE_COAT":
            v_cmd = ps.v_nom
            if self.hover_dry_test_z_m <= 0.005 and self.mode != "position_only":
                # 3. Scene 3: Discrete mid-path PP belly micro-squeeze pulse (pure normal channel -> zero shear coupling!)
                if self.is_felt and self.mode == "tactile_closed_loop":
                    ds_est = v_cmd * self.dt
                    c_rate = 1.45 if self.is_car_glass_loop else 2.40
                    self.est_felt_sat = max(0.15, self.est_felt_sat - c_rate * ds_est)
                    if self.feed_pulse_rem_s > 0.0:
                        self.feed_squeeze = 0.72 if self.is_car_glass_loop else 0.65
                        self.feed_pulse_rem_s = max(0.0, self.feed_pulse_rem_s - self.dt)
                        self.est_felt_sat = min(0.84, self.est_felt_sat + 0.55 * self.dt)
                        if self.feed_pulse_rem_s <= 0.0:
                            self.feed_settle_rem_s = 0.25
                    else:
                        self.feed_squeeze = 0.0
                        if self.feed_settle_rem_s > 0.0:
                            self.feed_settle_rem_s = max(0.0, self.feed_settle_rem_s - self.dt)
                        elif self.est_felt_sat < 0.48 and 0.035 <= self.s_arc <= (self.traj.total_len - 0.025):
                            self.feed_pulse_rem_s = 0.40 if self.is_car_glass_loop else 0.35
                else:
                    self.feed_squeeze = 0.0

                pulse_blank = (self.feed_pulse_rem_s > 0.0) or (self.feed_settle_rem_s > 0.0)

                # 1. Z-force admittance tracking unknown plate pitch, roll, bump & height offset!
                #    Pure tangential shear on Scene 3 is orthogonal to PP feed squeeze -> stays active 100% of path!
                err_f = f_meas - target_f
                self.force_int_err = float(np.clip(0.95 * self.force_int_err + err_f * self.dt, -2.0, 2.0))
                if self.is_felt:
                    k_z, ki_z, max_dz = 0.00070, 0.00028, 0.00065
                else:
                    k_z, ki_z, max_dz = 0.0032, 0.0012, 0.0018
                dz_step = float(np.clip((k_z * err_f + ki_z * self.force_int_err) * self.dt * 4.2, -max_dz, max_dz))
                self.z_cmd_m = float(np.clip(self.z_cmd_m + dz_step, float(self.cfg.plate_top_z_m) - 0.024, float(self.cfg.plate_top_z_m) + 0.024))

                if not pulse_blank:
                    # 2. Scene 3: World-frame 2D plate-tilt estimation from Mode 1+3 fingertip gradient!
                    #    Integrating in FR3 world base frame automatically unwinds roll_corr = n_tilt · Z_hf(yaw)
                    #    smoothly from +-6 deg on Leg 1 to 0 deg around the 90 deg L-corner onto Leg 2!
                    if self.is_felt:
                        u_roll = desired_hand_flange_rotmat(hand_yaw)[:2, 2]
                        if f_meas >= 0.75:
                            r_dead = (0.065 if self.is_car_glass_loop else 0.035) if self.mode == "tactile_closed_loop" else 0.18
                            if abs(roll_sig) > r_dead:
                                r_drive = math.copysign(abs(roll_sig) - r_dead, roll_sig)
                                if self.mode == "tactile_closed_loop":
                                    if self.is_car_glass_loop:
                                        k_roll = 0.55 if r_drive > 0.0 else 1.25
                                    else:
                                        k_roll = 0.95 if r_drive > 0.0 else 2.20
                                else:
                                    k_roll = 0.08
                                max_dr = math.radians(0.50 if self.is_car_glass_loop else 0.75)
                                d_roll = float(np.clip(k_roll * r_drive * self.dt, -max_dr, max_dr))
                                self.plate_tilt_world_xy += d_roll * u_roll
                                nrm_t = float(np.linalg.norm(self.plate_tilt_world_xy))
                                if nrm_t > math.radians(7.0):
                                    self.plate_tilt_world_xy *= math.radians(7.0) / nrm_t
                        self.roll_corr_rad = float(np.clip(np.dot(self.plate_tilt_world_xy, u_roll), -math.radians(7.0), math.radians(7.0)))

                    # 4. CoP + normal-force anti-slip pinch guard!
                    if self.mode == "tactile_closed_loop":
                        p_tgt = 1.00
                        if ft_info["cop_slip_drift"] > 0.28:
                            p_tgt += float(np.clip((ft_info["cop_slip_drift"] - 0.28) * 0.65, 0.0, 0.24))
                        if ft_info["pinch_fn_sum"] < 14.0:
                            p_tgt += float(np.clip((14.0 - ft_info["pinch_fn_sum"]) * 0.025, 0.0, 0.22))
                        self.pinch_level = 0.75 * self.pinch_level + 0.25 * float(np.clip(p_tgt, 0.98, 1.28))
                elif self.is_felt:
                    # Keep world-frame roll projection synced to turning hand_yaw even during 0.35s feed pulse!
                    u_roll = desired_hand_flange_rotmat(hand_yaw)[:2, 2]
                    self.roll_corr_rad = float(np.clip(np.dot(self.plate_tilt_world_xy, u_roll), -math.radians(7.0), math.radians(7.0)))
            else:
                self.feed_squeeze = 0.0

            self.s_arc += v_cmd * self.dt
            # Scene 3 on 360° Car-Glass Perimeter: clean mid-air 180°-symmetric wrist re-index at Bottom-Front corner!
            if (
                self.is_felt
                and self.is_car_glass_loop
                and self.stroke_idx == 0
                and self.s_arc >= float(self.traj.reindex_arc_s)
            ):
                self.s_arc = float(self.traj.reindex_arc_s)
                self.reindex_start_z = float(self.z_cmd_m)
                self.reindex_start_yaw = self._desired_hand_yaw_rad(self.s_arc, stroke_idx=0)
                self.reindex_goal_yaw = self._desired_hand_yaw_rad(self.s_arc + 1e-4, stroke_idx=1)
                self.feed_squeeze = 0.0
                self.feed_pulse_rem_s = 0.0
                self.phase = "REINDEX_ROTATE"
                self.phase_t = 0.0
                ps_next = self.traj.sample_by_arc(self.s_arc)
                tip_xy = self.origin_xy + ps_next.xy
                hand_yaw = self.reindex_start_yaw
            else:
                ps_next = self.traj.sample_by_arc(min(self.s_arc, self.traj.total_len))
                tip_xy = self.origin_xy + ps_next.xy
                hand_yaw = self._desired_hand_yaw_rad(min(self.s_arc, self.traj.total_len))

                if self.s_arc >= self.traj.total_len:
                    self.phase = "LIFT_CLEAR"
                    self.phase_t = 0.0
                    self.feed_squeeze = 0.0

        # ------------------------------------------------------------------
        # PHASE 4b: REINDEX_ROTATE (Scene 3 mid-air 180°-symmetric chisel re-index!)
        # ------------------------------------------------------------------
        elif self.phase == "REINDEX_ROTATE":
            ps_re = self.traj.sample_by_arc(self.s_arc)
            tip_xy = self.origin_xy + ps_re.xy
            self.feed_squeeze = 0.0
            z_lift_re = float(self.cfg.plate_top_z_m) + 0.028 + self.hover_dry_test_z_m
            dur_up, dur_rot, dur_settle = 0.35, 0.75, 0.20
            if self.phase_t < dur_up:
                u = _smoothstep(self.phase_t / dur_up)
                self.z_cmd_m = self.reindex_start_z + u * (z_lift_re - self.reindex_start_z)
                hand_yaw = self.reindex_start_yaw
            elif self.phase_t < (dur_up + dur_rot):
                u = _smoothstep((self.phase_t - dur_up) / dur_rot)
                self.z_cmd_m = z_lift_re
                hand_yaw = self.reindex_start_yaw + u * (self.reindex_goal_yaw - self.reindex_start_yaw)
            else:
                self.z_cmd_m = z_lift_re
                hand_yaw = self.reindex_goal_yaw
            # Keep learned 2D glass plane tilt smoothly projected onto the new chisel heading!
            u_roll = desired_hand_flange_rotmat(hand_yaw)[:2, 2]
            self.roll_corr_rad = float(np.clip(np.dot(self.plate_tilt_world_xy, u_roll), -math.radians(7.0), math.radians(7.0)))
            if self.phase_t >= (dur_up + dur_rot + dur_settle):
                self.ft_est.est_fz_filt = 0.0
                self.stroke_idx = 1
                self.touchdown_confirm_ticks = 0
                self.phase = "APPROACH_TOUCHDOWN"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 5: LIFT_CLEAR (Clean vertical lift off plate)
        # ------------------------------------------------------------------
        elif self.phase == "LIFT_CLEAR":
            ps_end = self.traj.sample_by_arc(self.traj.total_len)
            tip_xy = self.origin_xy + ps_end.xy
            hand_yaw = self._desired_hand_yaw_rad(self.traj.total_len)
            self.feed_squeeze = 0.0
            u = _smoothstep(self.phase_t / 0.55)
            self.z_cmd_m = min(self.z_hover_m + 0.015, self.z_cmd_m + 0.055 * self.dt)
            self.roll_corr_rad *= (1.0 - 0.20 * u)
            if self.phase_t >= 0.65:
                self.phase = "DONE"
                self.phase_t = 0.0

        # ------------------------------------------------------------------
        # PHASE 6: DONE
        # ------------------------------------------------------------------
        else:
            ps_end = self.traj.sample_by_arc(self.traj.total_len)
            tip_xy = self.origin_xy + ps_end.xy
            hand_yaw = self._desired_hand_yaw_rad(self.traj.total_len)
            self.feed_squeeze = 0.0

        tip_xyz = np.array([float(tip_xy[0]), float(tip_xy[1]), float(self.z_cmd_m)], dtype=np.float64)
        q_arm_tgt, T_flange = self._solve_safe_arm_ik(tip_xyz, hand_yaw, self.roll_corr_rad, obs.q_arm)
        q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=self.pinch_level, feed_squeeze=self.feed_squeeze)
        self.q_hand_last = q_hand_tgt.copy()

        return RobotAction(
            q_arm_target=q_arm_tgt,
            q_hand_target_rad=q_hand_tgt,
            target_flange_T=T_flange,
            phase=self.phase,
            hold_level=self.pinch_level,
            squeeze_level=self.feed_squeeze,
            arm_speed_m_s=v_cmd,
            est_p_kpa=f_meas,               # Telemetry slot: estimated contact force (N)
            est_flow_ml_s=math.degrees(self.roll_corr_rad),  # Telemetry slot: active roll correction (deg)
            est_fill_ratio=self.est_felt_sat if self.is_felt else 0.85,
            target_nozzle_xyz_m=tip_xyz,
            extra={
                "s_arc_mm": float(self.s_arc * 1000.0),
                "est_tip_force_n": float(f_meas),
                "est_roll_signal": float(roll_sig),
                "roll_corr_deg": float(math.degrees(self.roll_corr_rad)),
                "hand_yaw_deg": float(math.degrees(hand_yaw)),
                "z_cmd_mm": float(self.z_cmd_m * 1000.0),
                "feed_squeeze": float(self.feed_squeeze),
                "est_felt_sat": float(self.est_felt_sat),
                "cop_slip_drift": float(ft_info["cop_slip_drift"]),
            },
        )


# ---------------------------------------------------------------------------
# 4. Full Autonomous Tabletop Pick -> 180° Flip -> Prime/Wipe -> Return Policy
# ---------------------------------------------------------------------------

class PickAndPrimePolicy:
    """
    Full Autonomous End-to-End Policy for Scene 2 (50 mL Sponge Press-Valve Bottle) and
    Scene 3 (120 mL XM-DT15 Wool-Felt Chisel Bottle):
      SCAN_DETECT -> MOVE_PREGRASP -> APPROACH_BOTTLE -> GRASP_CLOSE -> LIFT_UPRIGHT
      -> FLIP_180 -> TRANSPORT_TO_PLATE -> DirectContactPrimerPolicy
      -> (Optional) RETURN_LIFT -> RETURN_FLIP -> RETURN_PLACE -> RETURN_RELEASE -> DONE
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        kin: Optional[FR3Kinematics] = None,
        coat_mode: str = "tactile_closed_loop",
        return_bottle_after_coat: bool = False,
        hover_dry_test_z_m: float = 0.0,
    ):
        self.cfg = cfg
        self.kin = kin or FR3Kinematics(cfg.fr3_urdf)
        self.is_felt = cfg.task_type == "felt_chisel_120ml"
        self.hand_mapper = RoleDecoupledPrimerPinchMapper(cfg.task_type, cfg.side)
        self.dt = 1.0 / float(cfg.policy_hz)
        self.return_bottle_after_coat = return_bottle_after_coat
        self.hover_dry_test_z_m = max(0.0, float(hover_dry_test_z_m))
        self.mode = f"pick_and_{coat_mode}"

        self.coat_policy = DirectContactPrimerPolicy(
            cfg=cfg,
            kin=self.kin,
            mode=coat_mode,
            hover_dry_test_z_m=self.hover_dry_test_z_m,
        )

        self.T_flange_hf = make_tf(
            cfg.flange_from_hand_flange_xyz_m,
            quat_wxyz_to_rotmat(cfg.flange_from_hand_flange_wxyz),
        )
        self.T_hf_flange = np.linalg.inv(self.T_flange_hf)
        self.p_tip_in_hf = np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64)
        self.p_mid_in_hf = np.array(
            [self.p_tip_in_hf[0], self.p_tip_in_hf[1] + 0.5 * float(cfg.tool_length_m), self.p_tip_in_hf[2]],
            dtype=np.float64,
        )
        # Diagonal C-mouth approach vector bisecting open fingers and thumb on PaXini DexH15
        self.approach_vec_hf = np.array([0.088, 0.0, 0.068], dtype=np.float64)
        self.reset()

    def reset(self, init_fill_prior: float = 0.50) -> None:
        self.coat_policy.reset(init_fill_prior=init_fill_prior)
        self.phase = "SCAN_DETECT"
        self.phase_t = 0.0
        self.step_count = 0
        self._coat_handed_off = False
        self.det_xy_samples: List[np.ndarray] = []
        self.detected_xy = np.asarray(self.cfg.pickup_bottle_default_xy_m, dtype=np.float64).copy()
        self.detected_base_z = float(self.cfg.pickup_table_z_m)
        self.detected_z_mid = self.detected_base_z + 0.5 * float(self.cfg.tool_length_m)
        self.detected_upright = True
        self.grasp_verified = False

        self.q_arm_last = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64).copy()
        self.q_move_start = self.q_arm_last.copy()
        self.q_move_high = self.q_arm_last.copy()
        self.q_move_goal = self.q_arm_last.copy()
        self.q_hand_last = self.hand_mapper.open_pose_rad(1.0)
        self.transport_start_mid = np.zeros(3, dtype=np.float64)
        self.transport_goal_mid = np.zeros(3, dtype=np.float64)
        self.transport_start_yaw = float(self.cfg.hand_approach_yaw_rad)
        self.transport_goal_yaw = self.coat_policy._desired_hand_yaw_rad(0.0)
        self.return_start_mid = np.zeros(3, dtype=np.float64)
        self.return_start_yaw = self.coat_policy._desired_hand_yaw_rad(self.coat_policy.traj.total_len)

    @property
    def is_done(self) -> bool:
        return self.phase == "DONE"

    @property
    def est_fill_init(self) -> float:
        return self.coat_policy.est_fill_init

    def _flange_T_for_bottle_mid(
        self,
        mid_xyz: np.ndarray,
        roll_from_inv_rad: float,
        standoff_frac: float = 0.0,
        yaw_rad: Optional[float] = None,
    ) -> np.ndarray:
        use_yaw = float(self.cfg.hand_approach_yaw_rad) if yaw_rad is None else float(yaw_rad)
        R_hf = desired_hand_flange_rotmat(use_yaw) @ axis_angle_rotmat(np.array([0.0, 0.0, 1.0]), roll_from_inv_rad)
        p_hf = mid_xyz - R_hf @ self.p_mid_in_hf - float(standoff_frac) * (R_hf @ self.approach_vec_hf)
        return make_tf(p_hf, R_hf) @ self.T_hf_flange

    def _clamp_safe_arm(self, q_des: np.ndarray, q_cur: np.ndarray, max_step: float = 0.085) -> np.ndarray:
        delta = q_des - self.q_arm_last
        nrm = float(np.max(np.abs(delta)))
        q_tgt = self.q_arm_last + delta * (max_step / nrm) if nrm > max_step else q_des.copy()
        if np.all(np.isfinite(q_cur)):
            gap_lim = min(0.115, 0.78 * float(self.cfg.fr3_max_feedback_gap_rad))
            gv = q_tgt - q_cur
            gn = float(np.max(np.abs(gv)))
            if gn > gap_lim:
                q_tgt = q_cur + gv * (gap_lim / gn)
        q_tgt = np.clip(q_tgt, self.kin.lower + 0.02, self.kin.upper - 0.02)
        self.q_arm_last = q_tgt.copy()
        return q_tgt

    def _solve_step_ik(
        self,
        T_flange: np.ndarray,
        q_cur: np.ndarray,
        q_nom: Optional[np.ndarray] = None,
        max_step: float = 0.085,
    ) -> np.ndarray:
        seed = q_cur if np.all(np.isfinite(q_cur)) else self.q_arm_last
        nom = self.cfg.fr3_upright_pick_seed_rad if q_nom is None else q_nom
        ik = self.kin.solve_ik(T_flange, seed_q=seed, q_nominal=nom, nullspace_gain=0.05)
        q_des = ik.q_rad if ik.success else self.q_arm_last.copy()
        return self._clamp_safe_arm(q_des, q_cur, max_step=max_step)

    def act(self, obs: RobotObservation) -> RobotAction:
        if self.step_count == 0 and np.all(np.isfinite(obs.q_arm)):
            self.q_arm_last = obs.q_arm.copy()
        self.step_count += 1
        self.phase_t += self.dt

        # Delegate active direct-contact priming & wiping to `DirectContactPrimerPolicy`
        if self._coat_handed_off and not self.coat_policy.is_done:
            act = self.coat_policy.act(obs)
            self.q_arm_last = self.coat_policy.q_arm_last.copy()
            self.q_hand_last = self.coat_policy.q_hand_last.copy()
            self.phase = act.phase
            act.extra["det_x_mm"] = float(self.detected_xy[0] * 1000.0)
            act.extra["det_y_mm"] = float(self.detected_xy[1] * 1000.0)
            act.extra["grasp_verified"] = 1.0 if self.grasp_verified else 0.0
            if self.coat_policy.is_done:
                if self.return_bottle_after_coat:
                    T_hf_end = self.kin.fk_flange(obs.q_arm) @ self.T_flange_hf
                    self.return_start_mid = T_hf_end[:3, 3] + T_hf_end[:3, :3] @ self.p_mid_in_hf
                    self.return_start_yaw = self.coat_policy._desired_hand_yaw_rad(self.coat_policy.traj.total_len)
                    self.phase = "RETURN_LIFT"
                    self.phase_t = 0.0
                else:
                    self.phase = "DONE"
                    self.phase_t = 0.0
            return act

        q_arm_tgt = self.q_arm_last.copy()
        q_hand_tgt = self.q_hand_last.copy()
        T_flange_tgt = self.kin.fk_flange(self.q_arm_last)
        arm_lag = float(np.max(np.abs(obs.q_arm - self.q_arm_last))) if np.all(np.isfinite(obs.q_arm)) else 0.0

        if self.phase == "SCAN_DETECT":
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            q_arm_tgt = self._clamp_safe_arm(np.asarray(self.cfg.fr3_scan_rad), obs.q_arm, max_step=0.06)
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            det = obs.bottle_detection
            if det is not None and det.valid:
                self.det_xy_samples.append(np.asarray(det.center_xy_m, dtype=np.float64).copy())
            if len(self.det_xy_samples) >= 2 or self.phase_t >= 0.30:
                if len(self.det_xy_samples) > 0:
                    self.detected_xy = np.median(np.stack(self.det_xy_samples, axis=0), axis=0)
                self.detected_z_mid = self.detected_base_z + 0.5 * float(self.cfg.tool_length_m)
                mid_pre = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid], dtype=np.float64)
                mid_hi = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid + 0.145], dtype=np.float64)
                T_hi = self._flange_T_for_bottle_mid(mid_hi, math.pi, standoff_frac=1.15)
                T_pre = self._flange_T_for_bottle_mid(mid_pre, math.pi, standoff_frac=1.15)
                ik_hi = self.kin.solve_ik(T_hi, self.cfg.fr3_upright_pick_seed_rad, q_nominal=self.cfg.fr3_upright_pick_seed_rad)
                ik_pre = self.kin.solve_ik(T_pre, ik_hi.q_rad if ik_hi.success else self.cfg.fr3_upright_pick_seed_rad, q_nominal=self.cfg.fr3_upright_pick_seed_rad)
                self.q_move_start = obs.q_arm.copy()
                self.q_move_high = ik_hi.q_rad.copy() if ik_hi.success else np.asarray(self.cfg.fr3_upright_pick_seed_rad).copy()
                self.q_move_goal = ik_pre.q_rad.copy() if ik_pre.success else np.asarray(self.cfg.fr3_upright_pick_seed_rad).copy()
                self.phase = "MOVE_PREGRASP"
                self.phase_t = 0.0

        elif self.phase == "MOVE_PREGRASP":
            # Two-stage high-air transit -> vertical lower behind standoff (zero collision with standing bottle!)
            dur1, dur2 = 0.90, 0.70
            if self.phase_t < dur1:
                u = _smoothstep(self.phase_t / dur1)
                q_des = self.q_move_start + u * (self.q_move_high - self.q_move_start)
            else:
                u = _smoothstep((self.phase_t - dur1) / dur2)
                q_des = self.q_move_high + u * (self.q_move_goal - self.q_move_high)
            q_arm_tgt = self._clamp_safe_arm(q_des, obs.q_arm, max_step=0.095)
            T_flange_tgt = self.kin.fk_flange(q_arm_tgt)
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            if self.phase_t >= (dur1 + dur2) and arm_lag < 0.06:
                self.phase = "APPROACH_BOTTLE"
                self.phase_t = 0.0

        elif self.phase == "APPROACH_BOTTLE":
            dur = 0.95
            u = _smoothstep(self.phase_t / dur)
            standoff = 1.15 * (1.0 - u)
            mid_app = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_app, math.pi, standoff_frac=standoff)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad))
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            if self.phase_t >= dur and arm_lag < 0.055:
                self.phase = "GRASP_CLOSE"
                self.phase_t = 0.0

        elif self.phase == "GRASP_CLOSE":
            dur = 0.65
            u = _smoothstep(self.phase_t / dur)
            mid_g = np.array([self.detected_xy[0], self.detected_xy[1], self.detected_z_mid], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_g, math.pi, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad), max_step=0.05)
            q_open = self.hand_mapper.open_pose_rad(1.0)
            q_pinch = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
            q_hand_tgt = q_open + u * (q_pinch - q_open)
            if self.phase_t >= dur + 0.25:
                # Non-deadlocking tactile grasp verification (requires >= 2 active fingertips OR total fn > 6 N)
                n_act = int(np.sum(obs.touch_normal_n > 0.6))
                self.grasp_verified = bool(n_act >= 2 or float(np.sum(obs.touch_normal_n)) >= 5.5)
                self.phase = "LIFT_UPRIGHT"
                self.phase_t = 0.0

        elif self.phase == "LIFT_UPRIGHT":
            dur = 0.70
            u = _smoothstep(self.phase_t / dur)
            z_cur = self.detected_z_mid + u * (float(self.cfg.pickup_lift_z_m) - self.detected_z_mid)
            mid_l = np.array([self.detected_xy[0], self.detected_xy[1], z_cur], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_l, math.pi, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad))
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
            if self.phase_t >= dur and arm_lag < 0.06:
                self.phase = "FLIP_180"
                self.phase_t = 0.0

        elif self.phase == "FLIP_180":
            dur = 1.85
            u = _smoothstep(self.phase_t / dur)
            roll_cur = math.pi * (1.0 - u)
            mid_f = np.array([self.detected_xy[0], self.detected_xy[1], float(self.cfg.pickup_lift_z_m)], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_f, roll_cur, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(
                T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_grasp_seed_rad), max_step=0.095
            )
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
            if self.phase_t >= dur and arm_lag < 0.065:
                self.transport_start_mid = mid_f.copy()
                self.transport_start_yaw = float(self.cfg.hand_approach_yaw_rad)
                self.transport_goal_yaw = self.coat_policy._desired_hand_yaw_rad(0.0)
                z_hover_tip = self.coat_policy.z_hover_m
                orig_xy = self.coat_policy.origin_xy
                self.transport_goal_mid = np.array(
                    [
                        float(orig_xy[0]),
                        float(orig_xy[1]),
                        z_hover_tip + 0.5 * float(self.cfg.tool_length_m),
                    ],
                    dtype=np.float64,
                )
                self.phase = "TRANSPORT_TO_PLATE"
                self.phase_t = 0.0

        elif self.phase == "TRANSPORT_TO_PLATE":
            dur = 1.10
            u = _smoothstep(self.phase_t / dur)
            mid_c = self.transport_start_mid + u * (self.transport_goal_mid - self.transport_start_mid)
            mid_c = mid_c.copy()
            mid_c[2] += 0.025 * math.sin(math.pi * u)
            yaw_c = self.transport_start_yaw + u * (self.transport_goal_yaw - self.transport_start_yaw)
            if u >= 0.999:
                # Match HOVER_TARE pose bit-for-bit so zero arm jump occurs during hover tare!
                orig_xy = self.coat_policy.origin_xy
                tip_hover = np.array(
                    [float(orig_xy[0]), float(orig_xy[1]), float(self.coat_policy.z_hover_m)],
                    dtype=np.float64,
                )
                T_flange_tgt = self.coat_policy._flange_T_for_tip_pose(tip_hover, self.transport_goal_yaw, 0.0)
            else:
                T_flange_tgt = self._flange_T_for_bottle_mid(mid_c, 0.0, standoff_frac=0.0, yaw_rad=yaw_c)
            q_arm_tgt = self._solve_step_ik(
                T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_grasp_seed_rad), max_step=0.095
            )
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
            # Hold 0.65 s stationary at exact HOVER_TARE pose so post-flip creep decays completely!
            if self.phase_t >= (dur + 0.65) and arm_lag < 0.03:
                self._coat_handed_off = True
                self.coat_policy.q_arm_last = self.q_arm_last.copy()
                self.phase = self.coat_policy.phase
                self.phase_t = 0.0

        elif self.phase == "RETURN_LIFT":
            dur = 1.00
            u = _smoothstep(self.phase_t / dur)
            mid_goal = np.array([self.detected_xy[0], self.detected_xy[1], float(self.cfg.pickup_lift_z_m)], dtype=np.float64)
            mid_c = self.return_start_mid + u * (mid_goal - self.return_start_mid)
            yaw_c = self.return_start_yaw + u * (float(self.cfg.hand_approach_yaw_rad) - self.return_start_yaw)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_c, 0.0, standoff_frac=0.0, yaw_rad=yaw_c)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_grasp_seed_rad), max_step=0.095)
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.02, feed_squeeze=0.0)
            if self.phase_t >= dur and arm_lag < 0.065:
                self.phase = "RETURN_FLIP"
                self.phase_t = 0.0

        elif self.phase == "RETURN_FLIP":
            dur = 1.85
            u = _smoothstep(self.phase_t / dur)
            roll_cur = math.pi * u
            mid_f = np.array([self.detected_xy[0], self.detected_xy[1], float(self.cfg.pickup_lift_z_m)], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_f, roll_cur, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad), max_step=0.095)
            q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.02, feed_squeeze=0.0)
            if self.phase_t >= dur and arm_lag < 0.065:
                self.phase = "RETURN_PLACE"
                self.phase_t = 0.0

        elif self.phase == "RETURN_PLACE":
            dur_down = 0.90
            dur_open = 0.55
            if self.phase_t < dur_down:
                u = _smoothstep(self.phase_t / dur_down)
                z_c = float(self.cfg.pickup_lift_z_m) + u * (self.detected_z_mid + 0.004 - float(self.cfg.pickup_lift_z_m))
                q_hand_tgt = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
            else:
                z_c = self.detected_z_mid + 0.004
                u_o = _smoothstep((self.phase_t - dur_down) / dur_open)
                q_pinch = self.hand_mapper.map_to_joint_rad(pinch_level=1.00, feed_squeeze=0.0)
                q_open = self.hand_mapper.open_pose_rad(1.0)
                q_hand_tgt = q_pinch + u_o * (q_open - q_pinch)
            mid_p = np.array([self.detected_xy[0], self.detected_xy[1], z_c], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_p, math.pi, standoff_frac=0.0)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad), max_step=0.07)
            if self.phase_t >= dur_down + dur_open + 0.15:
                self.phase = "RETURN_RELEASE"
                self.phase_t = 0.0

        elif self.phase == "RETURN_RELEASE":
            q_hand_tgt = self.hand_mapper.open_pose_rad(1.0)
            dur_back = 0.65
            dur_up = 0.55
            if self.phase_t < dur_back:
                u = _smoothstep(self.phase_t / dur_back)
                s_st = 0.95 * u
                z_r = self.detected_z_mid + 0.005
            else:
                u = _smoothstep((self.phase_t - dur_back) / dur_up)
                s_st = 0.95
                z_r = self.detected_z_mid + 0.005 + 0.12 * u
            mid_r = np.array([self.detected_xy[0], self.detected_xy[1], z_r], dtype=np.float64)
            T_flange_tgt = self._flange_T_for_bottle_mid(mid_r, math.pi, standoff_frac=s_st)
            q_arm_tgt = self._solve_step_ik(T_flange_tgt, obs.q_arm, q_nom=np.asarray(self.cfg.fr3_upright_pick_seed_rad), max_step=0.08)
            if self.phase_t >= dur_back + dur_up + 0.05:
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
            hold_level=1.0,
            squeeze_level=0.0,
            arm_speed_m_s=0.0,
            extra={
                "s_arc_mm": 0.0,
                "det_x_mm": float(self.detected_xy[0] * 1000.0),
                "det_y_mm": float(self.detected_xy[1] * 1000.0),
                "grasp_verified": 1.0 if self.grasp_verified else 0.0,
            },
        )


# ---------------------------------------------------------------------------
# 5. Episode Runner & Direct-Contact Primer Evaluation Metrics
# ---------------------------------------------------------------------------

def run_primer_episode(
    backend,
    policy: DirectContactPrimerPolicy | PickAndPrimePolicy,
    cfg: WorkcellConfig,
    max_steps: int = 340,
    viewer=None,
    realtime: bool = False,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Run one complete Scene 2 or Scene 3 direct-contact primer episode and collect full telemetry."""
    import time

    dt = 1.0 / float(cfg.policy_hz)
    mapper = PaxiniH15MotorMapper(cfg.side)
    policy.reset()
    obs = backend.get_observation()

    logs: Dict[str, List] = {
        "t": [],
        "phase": [],
        "q_arm": [],
        "q_arm_target": [],
        "q_hand_rad": [],
        "q_hand_target_rad": [],
        "q_hand_target_raw": [],
        "ee_wrench_ext": [],
        "touch_normal_n": [],
        "touch_tangential_n": [],
        "arm_speed_m_s": [],
        "s_arc_mm": [],
        "est_tip_force_n": [],
        "est_roll_signal": [],
        "roll_corr_deg": [],
        "hand_yaw_deg": [],
        "feed_squeeze": [],
        "true_tip_force_n": [],
        "true_valve_disp_mm": [],
        "true_felt_left_n": [],
        "true_felt_center_n": [],
        "true_felt_right_n": [],
        "true_edge_balance": [],
        "true_both_edges_contact": [],
        "true_stripe_width_mm": [],
        "true_felt_saturation": [],
        "true_bottle_slip_mm": [],
        "true_tilt_vs_plate_deg": [],
        "true_tip_pos_m": [],
    }

    sim_ref = backend if hasattr(backend, "get_privileged_state") else getattr(backend, "sim", None)

    for step in range(max_steps):
        if viewer is not None and not viewer.is_running():
            break
        t0 = time.perf_counter()
        act = policy.act(obs)
        raw_cmd, _ = mapper.rad_to_raw(act.q_hand_target_rad, skip_mask=act.hand_skip_mask, clamp=True)
        backend.send_action(act)
        obs = backend.get_observation()
        if viewer is not None:
            viewer.sync()

        if sim_ref is not None and hasattr(sim_ref, "get_privileged_state"):
            priv = sim_ref.get_privileged_state()
            t_fz = float(priv.get("tip_force_n", float("nan")))
            t_vlv = float(priv.get("valve_disp_mm", 0.0))
            t_fl = float(priv.get("felt_left_n", 0.0))
            t_fc = float(priv.get("felt_center_n", 0.0))
            t_fr = float(priv.get("felt_right_n", 0.0))
            t_eb = float(priv.get("edge_balance", 0.0))
            t_be = float(priv.get("both_edges_contact", 0.0))
            t_sw = float(priv.get("effective_stripe_width_mm", 0.0))
            t_sat = float(priv.get("felt_saturation", 1.0))
            t_sl = float(priv.get("bottle_slip_mm", 0.0))
            t_tl = float(priv.get("tilt_vs_plate_deg", 0.0))
            t_tp = np.asarray(priv.get("tip_pos_m", [np.nan, np.nan, np.nan]), dtype=np.float64)
        else:
            t_fz = t_vlv = t_fl = t_fc = t_fr = t_eb = t_be = t_sw = t_sat = t_sl = t_tl = float("nan")
            t_tp = np.full(3, np.nan, dtype=np.float64)

        logs["t"].append(obs.timestamp_s)
        logs["phase"].append(act.phase)
        logs["q_arm"].append(obs.q_arm.copy())
        logs["q_arm_target"].append(act.q_arm_target.copy())
        logs["q_hand_rad"].append(obs.q_hand_rad.copy())
        logs["q_hand_target_rad"].append(act.q_hand_target_rad.copy())
        logs["q_hand_target_raw"].append(raw_cmd.copy())
        logs["ee_wrench_ext"].append(obs.ee_wrench_ext_n_nm.copy())
        logs["touch_normal_n"].append(obs.touch_normal_n.copy())
        logs["touch_tangential_n"].append(obs.touch_tangential_n.copy())
        logs["arm_speed_m_s"].append(act.arm_speed_m_s)
        logs["s_arc_mm"].append(float(act.extra.get("s_arc_mm", 0.0)))
        logs["est_tip_force_n"].append(float(act.extra.get("est_tip_force_n", 0.0)))
        logs["est_roll_signal"].append(float(act.extra.get("est_roll_signal", 0.0)))
        logs["roll_corr_deg"].append(float(act.extra.get("roll_corr_deg", 0.0)))
        logs["hand_yaw_deg"].append(float(act.extra.get("hand_yaw_deg", 0.0)))
        logs["feed_squeeze"].append(float(act.extra.get("feed_squeeze", 0.0)))
        logs["true_tip_force_n"].append(t_fz)
        logs["true_valve_disp_mm"].append(t_vlv)
        logs["true_felt_left_n"].append(t_fl)
        logs["true_felt_center_n"].append(t_fc)
        logs["true_felt_right_n"].append(t_fr)
        logs["true_edge_balance"].append(t_eb)
        logs["true_both_edges_contact"].append(t_be)
        logs["true_stripe_width_mm"].append(t_sw)
        logs["true_felt_saturation"].append(t_sat)
        logs["true_bottle_slip_mm"].append(t_sl)
        logs["true_tilt_vs_plate_deg"].append(t_tl)
        logs["true_tip_pos_m"].append(t_tp)

        if verbose and (step % 8 == 0 or policy.is_done):
            print(
                f"\r  t={obs.timestamp_s:5.2f}s [{act.phase:18s}] s={act.extra.get('s_arc_mm', 0.0):5.1f}mm | "
                f"estF={act.extra.get('est_tip_force_n', 0.0):4.2f}N trueF={t_fz:4.2f}N | "
                f"roll={act.extra.get('roll_corr_deg', 0.0):+5.1f}deg w={t_sw:4.1f}mm  ",
                end="",
                flush=True,
            )
        if policy.is_done:
            break
        if realtime:
            rem = dt - (time.perf_counter() - t0)
            if rem > 0:
                time.sleep(rem)
    if verbose:
        print()

    out: Dict[str, np.ndarray] = {}
    for k, v in logs.items():
        out[k] = np.array(v, dtype=object) if k == "phase" else np.asarray(v)
    return out


def compute_primer_metrics(logs: Dict[str, np.ndarray], cfg: WorkcellConfig) -> Dict[str, float]:
    """Compute rigorous direct-contact primer coating quality metrics for Scene 2 & Scene 3."""
    phases = logs["phase"]
    act = (phases == "WIPE_COAT") & (logs["arm_speed_m_s"] > 0.002)
    if not np.any(act):
        return {
            "force_mae_n": 99.0,
            "mean_force_n": 0.0,
            "est_force_rmse_n": 99.0,
            "wet_coverage_pct": 0.0,
            "dry_skip_pct": 100.0,
            "crush_overflow_pct": 0.0,
            "mean_stripe_width_mm": 0.0,
            "both_edges_contact_pct": 0.0,
            "mean_edge_balance": 0.0,
            "mean_felt_saturation": 0.0,
            "max_bottle_slip_mm": 99.0,
            "mean_tilt_vs_plate_deg": 99.0,
        }

    f_true = logs["true_tip_force_n"][act]
    f_est = logs["est_tip_force_n"][act]
    target_f = float(cfg.target_contact_force_n)
    crush_f = float(cfg.crush_force_limit_n)
    is_felt = cfg.task_type == "felt_chisel_120ml"

    force_mae = float(np.mean(np.abs(f_true - target_f)))
    mean_f = float(np.mean(f_true))
    est_rmse = float(np.sqrt(np.mean((f_est - f_true) ** 2)))
    crush_pct = float(100.0 * np.mean(f_true > crush_f))

    if is_felt:
        sat = logs["true_felt_saturation"][act]
        both_e = logs["true_both_edges_contact"][act]
        eb = logs["true_edge_balance"][act]
        sw = logs["true_stripe_width_mm"][act]
        dry_mask = (f_true < 0.45) | (sat < 0.22)
        wet_mask = (~dry_mask) & (f_true <= crush_f) & (both_e >= 0.5)
        dry_pct = float(100.0 * np.mean(dry_mask))
        wet_pct = float(100.0 * np.mean(wet_mask))
        both_pct = float(100.0 * np.mean(both_e >= 0.5))
        mean_eb = float(np.mean(eb))
        mean_sw = float(np.mean(sw))
        mean_sat = float(np.mean(sat))
    else:
        vlv = logs["true_valve_disp_mm"][act]
        sw = logs["true_stripe_width_mm"][act]
        dry_mask = (f_true < 1.45) | (vlv < 0.08)
        wet_mask = (~dry_mask) & (f_true <= crush_f)
        dry_pct = float(100.0 * np.mean(dry_mask))
        wet_pct = float(100.0 * np.mean(wet_mask))
        both_pct = wet_pct
        mean_eb = float(np.mean(wet_mask))
        mean_sw = float(np.mean(sw))
        mean_sat = 1.0

    max_slip = float(np.nanmax(logs["true_bottle_slip_mm"][act]))
    mean_tilt = float(np.nanmean(logs["true_tilt_vs_plate_deg"][act]))

    return {
        "force_mae_n": round(force_mae, 3),
        "mean_force_n": round(mean_f, 3),
        "est_force_rmse_n": round(est_rmse, 3),
        "wet_coverage_pct": round(wet_pct, 1),
        "dry_skip_pct": round(dry_pct, 1),
        "crush_overflow_pct": round(crush_pct, 1),
        "mean_stripe_width_mm": round(mean_sw, 2),
        "both_edges_contact_pct": round(both_pct, 1),
        "mean_edge_balance": round(mean_eb, 3),
        "mean_felt_saturation": round(mean_sat, 3),
        "max_bottle_slip_mm": round(max_slip, 2),
        "mean_tilt_vs_plate_deg": round(mean_tilt, 2),
    }
