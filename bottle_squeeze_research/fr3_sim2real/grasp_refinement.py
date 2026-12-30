"""
Learned Visuo-Tactile-Proprioceptive Grasp Quality & Residual 3D Pose Corrector (`GraspRefinementNet`)
for PaXini DexH15 (GMH15-E).

Why a Learned Cross-Modal Predictor instead of Brittle 5-Finger Tactile Rules?
  - On real anthropomorphic dexterous hands (like PaXini DexH15), pinky/ring geometry, bottle diameter
    variation (Ø58..72 mm), conical shoulders, or 1-2 noisy/occluded tactile pads mean ALL 5 fingertips
    will NOT always read tactile force simultaneously — even on a rock-solid grasp!
  - Hard rules ("require all 5 fingertips > 0.5 N or regrasp") deadlock into infinite regrasp loops.
  - Instead, `GraspRefinementNet` is trained directly on MuJoCo physics grasps with:
      * Realistic directional fingertip pad masking (side/back/phalanx strikes read ~0 N!)
      * Random 0-2 dropped/missing fingertip sensors & [0.45x, 2.1x] global tactile gain shift
      * Random bottle diameter (Ø58..72 mm), fill (20%..85%), wall stiffness, and friction
      * 50% palm-camera dropout so it ALSO works purely from 15 magnetic encoders + partial tactile + wrist F/T!
    It learns the true physical manifold of DexH15:
      1. `grasp_ok_prob` in [0, 1]: probability the bottle lifts stably AND has healthy squeeze-zone tactile
         observability (explicitly tolerating missing pinky/ring or 1-2 dead sensors!).
      2. `(d_lat_m, d_depth_m, d_z_m)`: continuous 3D pose residual in hand frame to recenter misaligned grasps.

Usage (train checkpoint):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES="" \
    python3 -m bottle_squeeze_research.fr3_sim2real.grasp_refinement --train --samples 1200 --workers 3
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import DEFAULT_PAXINI_WORKCELL_CONFIG, PACKAGE_DIR, WorkcellConfig
from .robot_interface import PaxiniH15MotorMapper, RobotObservation

GRASP_AUDIT_FEAT_DIM = 48
DEFAULT_GRASP_REFINE_CKPT = PACKAGE_DIR / "checkpoints/grasp_refinement_paxini_h15.pt"


@dataclass
class GraspAuditDecision:
    """Output of learned visuo-tactile-proprioceptive grasp audit + bounded adjustment gate."""

    ok_prob: float
    d_lat_m: float
    d_depth_m: float
    d_z_m: float
    action: str  # "PROCEED" | "IN_CAGE_NUDGE" | "RETREAT_REAPPROACH"
    reason: str
    active_tip_count: int = 0
    squeeze_force_n: float = 0.0
    encoder_stall_mean: float = 0.0


def extract_grasp_audit_features(
    obs: RobotObservation,
    q_hand_cmd_7: np.ndarray,
    open_touch_zero: np.ndarray,
    open_wrist_fxy_zero: np.ndarray,
    open_wrist_fz_zero: float,
    palm_lat_err_m: float = 0.0,
    palm_z_err_m: float = 0.0,
    palm_conf: float = 0.0,
    mapper: Optional[PaxiniH15MotorMapper] = None,
) -> np.ndarray:
    """
    Build strictly real-hardware-observable 48-D grasp audit feature vector for PaXini DexH15:
      [0:15]  15 real magnetic-encoder joint angles q_hand_rad (normalized by 1.5 rad)
      [15:22] 7 motor tracking errors (q_cmd_7 - q_obs_motor7) (detects mechanical stall even at 0 N tactile!)
      [22:27] 5 fingertip normal forces (tare-subtracted, log-compressed / 10 N)
      [27:32] 5 fingertip tangential force magnitudes (/ 5 N)
      [32:42] 5x2 fingertip Center of Pressure (u, v) in [-1, 1] (from 327-taxel distributed array)
      [42:45] 3 FR3 wrist external force (Fx, Fy, Fz) tared (/ 5 N)
      [45:48] 3 Palm-camera IBVS cues (lat_err_m / 0.03, z_err_m / 0.03, conf)
    """
    feat = np.zeros(GRASP_AUDIT_FEAT_DIM, dtype=np.float32)

    q_obs = np.asarray(obs.q_hand_rad, dtype=np.float64)
    if q_obs.shape[0] == 15:
        q15 = q_obs
    else:
        q15 = np.zeros(15, dtype=np.float64)
        n = min(15, q_obs.shape[0])
        q15[:n] = q_obs[:n]
    feat[0:15] = np.clip(q15 / 1.5, -1.5, 2.0)

    mp_use = mapper or PaxiniH15MotorMapper("right")
    q_m7 = mp_use.joints15_to_motor7(q15)
    q_c7 = np.asarray(q_hand_cmd_7, dtype=np.float64)
    if q_c7.shape[0] != 7:
        q_c7 = q_m7.copy()
    feat[15:22] = np.clip((q_c7 - q_m7) / 0.5, -1.5, 2.0)

    fn_net = np.maximum(0.0, np.asarray(obs.touch_normal_n, dtype=np.float64) - np.asarray(open_touch_zero, dtype=np.float64))
    ft_net = np.maximum(0.0, np.asarray(obs.touch_tangential_n, dtype=np.float64))
    # Smooth log1p compression preserves sensitivity both at 0.3..2 N light contact and 15..25 N firm wrap
    feat[22:27] = np.clip(np.log1p(fn_net) / 3.0, 0.0, 1.5)
    feat[27:32] = np.clip(np.log1p(ft_net) / 2.2, 0.0, 1.5)

    if obs.touch_cop_uv is not None and np.asarray(obs.touch_cop_uv).shape == (5, 2):
        cop = np.asarray(obs.touch_cop_uv, dtype=np.float64).copy()
        # Zero CoP on fingers with negligible tared normal load so sensor noise doesn't inject bogus CoP
        cop[fn_net < 0.20] = 0.0
        feat[32:42] = np.clip(cop.ravel(), -1.0, 1.0)

    w_ext = np.asarray(obs.ee_wrench_ext_n_nm, dtype=np.float64)
    dfx = float(w_ext[0] - open_wrist_fxy_zero[0])
    dfy = float(w_ext[1] - open_wrist_fxy_zero[1])
    dfz = float(w_ext[2] - open_wrist_fz_zero)
    feat[42:45] = np.clip(np.array([dfx, dfy, dfz]) / 5.0, -3.0, 3.0)

    if palm_conf > 0.25:
        feat[45] = float(np.clip(palm_lat_err_m / 0.030, -2.0, 2.0))
        feat[46] = float(np.clip(palm_z_err_m / 0.030, -2.0, 2.0))
        feat[47] = float(np.clip(palm_conf, 0.0, 1.0))

    return feat


class GraspRefinementNet(nn.Module):
    """Lightweight LayerNorm + SiLU Residual MLP (< 0.15 ms CPU) for grasp quality & 3D pose correction."""

    def __init__(self, in_dim: int = GRASP_AUDIT_FEAT_DIM, hidden: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.res1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head_ok = nn.Linear(hidden, 1)      # grasp_ok logit
        self.head_delta = nn.Linear(hidden, 3)   # [d_lat_mm, d_depth_mm, d_z_mm]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        h = self.act(h + self.res1(h))
        logit_ok = self.head_ok(h).squeeze(-1)
        delta_mm = self.head_delta(h)
        return logit_ok, delta_mm


class GraspRefinementPredictor:
    """Runtime CPU inference + bounded non-deadlock decision gate for PickAndCoatBottlePolicy."""

    def __init__(self, ckpt_path: Optional[Path | str] = None, device: str = "cpu"):
        self.device = torch.device(device)
        self.net: Optional[GraspRefinementNet] = None
        self.mean = np.zeros(GRASP_AUDIT_FEAT_DIM, dtype=np.float32)
        self.std = np.ones(GRASP_AUDIT_FEAT_DIM, dtype=np.float32)
        self.mapper = PaxiniH15MotorMapper("right")
        p = Path(ckpt_path) if ckpt_path is not None else DEFAULT_GRASP_REFINE_CKPT
        if p.exists():
            payload = torch.load(p, map_location=self.device, weights_only=True)
            in_dim = int(payload.get("in_dim", GRASP_AUDIT_FEAT_DIM))
            hidden = int(payload.get("hidden", 128))
            self.net = GraspRefinementNet(in_dim=in_dim, hidden=hidden).to(self.device)
            self.net.load_state_dict(payload["state_dict"])
            self.net.eval()
            fm = payload["feat_mean"]
            fs = payload["feat_std"]
            self.mean = fm.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(fm) else np.asarray(fm, dtype=np.float32)
            self.std = np.maximum(
                fs.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(fs) else np.asarray(fs, dtype=np.float32),
                1e-4,
            )

    @property
    def is_loaded(self) -> bool:
        return self.net is not None

    def evaluate(
        self,
        obs: RobotObservation,
        q_hand_cmd_7: np.ndarray,
        open_touch_zero: np.ndarray,
        open_wrist_fxy_zero: np.ndarray,
        open_wrist_fz_zero: float,
        palm_lat_err_m: float = 0.0,
        palm_z_err_m: float = 0.0,
        palm_conf: float = 0.0,
        adjust_count: int = 0,
        max_adjustments: int = 2,
    ) -> GraspAuditDecision:
        """
        Evaluate current grasp pose using cross-modal evidence (15 encoders + partial 327-taxel CoP
        + FR3 wrist wrench + optional palm camera IBVS) WITHOUT requiring all 5 fingertips to touch!
        """
        feat = extract_grasp_audit_features(
            obs=obs,
            q_hand_cmd_7=q_hand_cmd_7,
            open_touch_zero=open_touch_zero,
            open_wrist_fxy_zero=open_wrist_fxy_zero,
            open_wrist_fz_zero=open_wrist_fz_zero,
            palm_lat_err_m=palm_lat_err_m,
            palm_z_err_m=palm_z_err_m,
            palm_conf=palm_conf,
            mapper=self.mapper,
        )

        fn_net = np.maximum(0.0, np.asarray(obs.touch_normal_n, dtype=np.float64) - np.asarray(open_touch_zero, dtype=np.float64))
        active_tips = int(np.sum(fn_net >= 0.35))
        f_thumb = float(fn_net[4])
        f_4f_sqz = float(fn_net[2] + fn_net[3])  # middle + index
        f_4f_hold = float(fn_net[0] + fn_net[1])  # pinky + ring
        f_sqz_tot = f_thumb + f_4f_sqz
        q_m7 = self.mapper.joints15_to_motor7(obs.q_hand_rad)
        q_stall = np.maximum(0.0, np.asarray(q_hand_cmd_7, dtype=np.float64) - q_m7)
        stall_mean = float(np.mean(q_stall[:4]))

        if self.net is not None:
            x_norm = (feat - self.mean) / self.std
            with torch.no_grad():
                xt = torch.from_numpy(x_norm[None, :]).to(self.device)
                logit_ok, delta_mm_t = self.net(xt)
                ok_prob = float(torch.sigmoid(logit_ok).item())
                delta_mm = delta_mm_t[0].cpu().numpy().astype(np.float64)
            d_lat_m = float(np.clip(delta_mm[0] / 1000.0, -0.032, 0.032))
            d_depth_m = float(np.clip(delta_mm[1] / 1000.0, -0.022, 0.024))
            d_z_m = float(np.clip(delta_mm[2] / 1000.0, -0.024, 0.024))
        else:
            # Physics fallback if checkpoint not yet trained (still NEVER requires all 5 fingertips!)
            has_opposition = (f_thumb >= 0.4 or q_stall[5] >= 0.06) and ((f_4f_sqz + f_4f_hold) >= 0.6 or stall_mean >= 0.04)
            has_squeeze_obs = f_sqz_tot >= 1.5
            ok_prob = 0.85 if (has_opposition and has_squeeze_obs) else (0.45 if has_opposition else 0.15)
            d_lat_m = float(np.clip(palm_lat_err_m, -0.025, 0.025)) if palm_conf > 0.35 else 0.0
            d_z_m = float(np.clip(palm_z_err_m, -0.020, 0.020)) if palm_conf > 0.35 else 0.0
            d_depth_m = 0.012 if (not has_opposition and stall_mean < 0.02) else 0.0

        # Non-deadlock guarantee: strictly bounded retry budget!
        if adjust_count >= max_adjustments:
            return GraspAuditDecision(
                ok_prob=ok_prob,
                d_lat_m=0.0,
                d_depth_m=0.0,
                d_z_m=0.0,
                action="PROCEED",
                reason=f"max_adjustments_reached(p={ok_prob:.2f})",
                active_tip_count=active_tips,
                squeeze_force_n=f_sqz_tot,
                encoder_stall_mean=stall_mean,
            )

        # Total tactile blindspot: ALL 5 fingertips read ~0 N despite clear mechanical stall or wrist push
        # (NOTE: NEVER require all 5 fingertips or even middle/index at GRASP_CLOSE — healthy DexH15 upright
        # grasps naturally load pinky+ring strongly while middle+index wait lightly for PRE_PRESSURIZE!)
        f_tot = float(np.sum(fn_net))
        wrist_fxy = float(np.linalg.norm(obs.ee_wrench_ext_n_nm[:2] - open_wrist_fxy_zero))
        total_tactile_blind = (f_tot < 1.0) and (stall_mean >= 0.045 or wrist_fxy >= 1.8)
        shift_norm_mm = float(math.sqrt((d_lat_m * 1000.0) ** 2 + (d_depth_m * 1000.0) ** 2 + (d_z_m * 1000.0) ** 2))

        # Cross-modal dead-sensor guard: if the eye-in-hand palm camera ALREADY confirmed tight centering
        # right before closure AND at least one collar fingertip carries firm preload (>= 15 N), relax
        # the learned proceed threshold so a dead ring/pinky pad NEVER causes a false retreat!
        ibvs_confirmed_centered = bool(
            palm_conf >= 0.55 and abs(palm_lat_err_m) < 0.006 and abs(palm_z_err_m) < 0.007 and f_tot >= 15.0
        )
        ok_proceed_th = 0.18 if ibvs_confirmed_centered else 0.44

        if ok_prob >= ok_proceed_th and not total_tactile_blind:
            return GraspAuditDecision(
                ok_prob=ok_prob,
                d_lat_m=d_lat_m,
                d_depth_m=d_depth_m,
                d_z_m=d_z_m,
                action="PROCEED",
                reason=f"grasp_ok(p={ok_prob:.2f},tips={active_tips},tot={f_tot:.1f}N)",
                active_tip_count=active_tips,
                squeeze_force_n=f_sqz_tot,
                encoder_stall_mean=stall_mean,
            )

        if shift_norm_mm < 6.5 and ok_prob >= 0.30 and not total_tactile_blind:
            return GraspAuditDecision(
                ok_prob=ok_prob,
                d_lat_m=0.0,
                d_depth_m=0.0,
                d_z_m=0.0,
                action="PROCEED",
                reason=f"small_residual(p={ok_prob:.2f},shift={shift_norm_mm:.1f}mm)",
                active_tip_count=active_tips,
                squeeze_force_n=f_sqz_tot,
                encoder_stall_mean=stall_mean,
            )

        # Distinguish small-to-medium in-cage nudge vs severe miss requiring retreat & re-approach
        if ok_prob >= 0.22 and shift_norm_mm < 19.0 and not total_tactile_blind:
            return GraspAuditDecision(
                ok_prob=ok_prob,
                d_lat_m=d_lat_m,
                d_depth_m=d_depth_m,
                d_z_m=d_z_m,
                action="IN_CAGE_NUDGE",
                reason=f"nudge(p={ok_prob:.2f},dLat={d_lat_m*1000:+.1f},dDep={d_depth_m*1000:+.1f},dZ={d_z_m*1000:+.1f}mm)",
                active_tip_count=active_tips,
                squeeze_force_n=f_sqz_tot,
                encoder_stall_mean=stall_mean,
            )

        return GraspAuditDecision(
            ok_prob=ok_prob,
            d_lat_m=d_lat_m,
            d_depth_m=d_depth_m,
            d_z_m=d_z_m,
            action="RETREAT_REAPPROACH",
            reason=f"blind_or_miss(p={ok_prob:.2f},blind={int(total_tactile_blind)},dLat={d_lat_m*1000:+.1f},dDep={d_depth_m*1000:+.1f},dZ={d_z_m*1000:+.1f}mm)",
            active_tip_count=active_tips,
            squeeze_force_n=f_sqz_tot,
            encoder_stall_mean=stall_mean,
        )


# ---------------------------------------------------------------------------
# Fast Physics Dataset Generation & Training (MuJoCo Ground-Truth Labels)
# ---------------------------------------------------------------------------

def _collect_worker(args_tuple: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker collecting physically realistic misaligned & centered DexH15 grasp snapshots in MuJoCo."""
    worker_id, n_samples, base_seed = args_tuple
    import mujoco
    from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
    from .palm_camera_servoing import PalmCameraBottleTracker
    from .policies import PickAndCoatBottlePolicy

    rng = np.random.default_rng(base_seed + worker_id * 997)
    cfg = WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG)
    mapper = PaxiniH15MotorMapper("right")
    tracker = PalmCameraBottleTracker()

    X_list: List[np.ndarray] = []
    y_ok_list: List[float] = []
    y_delta_list: List[np.ndarray] = []

    # Cache environments across 3 bottle diameters (Ø58 / Ø66 / Ø72 mm) so XML compilation happens only 3 times!
    r_scales = (0.879, 1.0, 1.091)
    envs = {}
    pols = {}
    for rs in r_scales:
        dr = DomainRandomizationConfig(
            enabled=True,
            tactile_noise_std_n=0.22,
            tactile_bias_std_n=0.18,
            tactile_gain_range=(0.75, 1.25),
            tactile_global_gain_range=(0.50, 2.00),
            tactile_dead_pad_prob=0.18,  # Explicitly train with 0-2 random missing fingertip pads!
            wrist_force_noise_std_n=0.16,
            wrist_force_ripple_n=0.35,
            hand_angle_noise_std_rad=0.010,
            bottle_friction_scale_range=(0.65, 1.20),
            hand_torque_scale_range=(0.72, 1.15),
            bottle_radius_scale=rs,
            tactile_directional_pad_mask=True,  # Real directional PX6AX-GEN3 sensing face!
        )
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=0.50,
            dr_cfg=dr,
            enable_camera=False,
            update_visuals=False,
            start_mode="table_upright",
            seed=base_seed + worker_id * 100 + int(rs * 100),
        )
        env.enable_palm_camera = True
        pol = PickAndCoatBottlePolicy(cfg=cfg, kin=env.kin, coat_mode="sim2real_neural")
        envs[rs] = env
        pols[rs] = pol

    b_nom_xy = np.asarray(cfg.pickup_bottle_default_xy_m, dtype=np.float64)
    q_seed = np.asarray(cfg.fr3_upright_pick_seed_rad, dtype=np.float64)

    for idx in range(n_samples):
        rs = float(r_scales[int(rng.integers(0, len(r_scales)))])
        env = envs[rs]
        pol = pols[rs]
        fill = float(rng.uniform(0.20, 0.85))
        kw = float(rng.uniform(0.65, 1.85))
        b_xy = b_nom_xy + rng.uniform(-0.045, 0.045, size=2)
        b_yaw = float(rng.uniform(-math.pi, math.pi))
        env.reset(
            fill_ratio=fill,
            wall_stiffness_scale=kw,
            start_mode="table_upright",
            bottle_pickup_xy=b_xy,
            bottle_yaw_rad=b_yaw,
        )
        pol.reset()

        # Sample realistic hand pose offset relative to true bottle center in hand frame:
        #   lat_off > 0 => hand shifted toward +X_cam (thumb) => correction needed is -lat_off!
        #   dep_off > 0 => hand further back (standoff > 0, too shallow) => correction needed is +dep_off inward!
        #   z_off > 0   => hand shifted UP => correction needed is -z_off!
        u_mode = float(rng.random())
        if u_mode < 0.34:
            # Well-centered grasps (positives, including thin/wide bottles & missing sensors!)
            lat_off = float(rng.uniform(-0.007, 0.007))
            dep_off = float(rng.uniform(-0.006, 0.007))
            z_off = float(rng.uniform(-0.008, 0.008))
        elif u_mode < 0.68:
            # Single-axis or moderate real-world misalignments (8..24 mm)
            lat_off = float(rng.uniform(-0.026, 0.026))
            dep_off = float(rng.uniform(-0.012, 0.024))
            z_off = float(rng.uniform(-0.022, 0.022))
        else:
            # Severe multi-axis misalignment / shallow / high / lateral misses (causes tactile blindspots!)
            lat_off = float(rng.uniform(-0.036, 0.036))
            dep_off = float(rng.uniform(-0.015, 0.032))
            z_off = float(rng.uniform(-0.026, 0.026))

        b_mid_z = float(cfg.pickup_table_z_m) + 0.1125
        standoff_close = float(dep_off / max(1e-6, pol.approach_dist_m))
        mid_tgt = np.array([b_xy[0], b_xy[1], b_mid_z + z_off], dtype=np.float64)

        # Optional palm camera snapshot at approach standoff s = 0.65 (dropped 45% of time for camera-free robustness!)
        palm_lat_est = 0.0
        palm_z_est = 0.0
        palm_conf = 0.0
        if float(rng.random()) < 0.55:
            T_pre = pol._flange_T_for_bottle_mid(mid_tgt, math.pi, standoff_frac=0.65, lateral_offset_m=lat_off)
            ik_pre = env.kin.solve_ik(T_pre, seed_q=q_seed, q_nominal=q_seed)
            if ik_pre.success:
                for k, adr in enumerate(env.arm_qpos_adr):
                    env.data.qpos[adr] = ik_pre.q_rad[k]
                q_op = pol.hand_mapper.open_pose_rad(1.0)
                for adr in env.hand_qpos_adr:
                    env.data.qpos[adr] = 0.0
                env.data.qpos[env.hand_qpos_adr[12]] = q_op[4]
                env.data.qpos[env.hand_qpos_adr[13]] = q_op[5]
                env.data.qpos[env.hand_qpos_adr[14]] = q_op[6]
                mujoco.mj_forward(env.model, env.data)
                rgb_p = env.capture_palm_rgb(width=320, height=240)
                tracker.reset()
                p_obs = tracker.detect(rgb_p, standoff_s=0.65, radius_m=0.033 * rs)
                if p_obs.valid:
                    palm_lat_est = p_obs.lat_err_m + float(rng.normal(0.0, 0.002))
                    palm_z_est = p_obs.z_err_m + float(rng.normal(0.0, 0.0025))
                    palm_conf = p_obs.confidence

        # Sample free-air open baseline at s = 0.55 before closing
        T_close = pol._flange_T_for_bottle_mid(mid_tgt, math.pi, standoff_frac=standoff_close, lateral_offset_m=lat_off)
        ik_c = env.kin.solve_ik(T_close, seed_q=q_seed, q_nominal=q_seed)
        if not ik_c.success:
            continue

        # Reset bottle strictly upright on table at b_xy, place open hand at closing pose, and run physics GRASP_CLOSE!
        b_jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        b_adr = int(env.model.jnt_qposadr[b_jid])
        env.data.qpos[b_adr : b_adr + 3] = [b_xy[0], b_xy[1], float(cfg.pickup_table_z_m) + 0.2252]
        # Upright bottle quaternion (180 deg around X, yaw = b_yaw)
        c_y, s_y = math.cos(0.5 * b_yaw), math.sin(0.5 * b_yaw)
        env.data.qpos[b_adr + 3 : b_adr + 7] = [0.0, c_y, s_y, 0.0]
        env.data.qvel[:] = 0.0
        for k, adr in enumerate(env.arm_qpos_adr):
            env.data.qpos[adr] = ik_c.q_rad[k]
            env.data.ctrl[env.arm_act_ids[k]] = ik_c.q_rad[k]
        env.last_arm_ctrl = ik_c.q_rad.copy()
        q_op = pol.hand_mapper.open_pose_rad(1.0)
        for adr in env.hand_qpos_adr:
            env.data.qpos[adr] = 0.0
        env.data.qpos[env.hand_qpos_adr[12]] = q_op[4]
        env.data.qpos[env.hand_qpos_adr[13]] = q_op[5]
        env.data.qpos[env.hand_qpos_adr[14]] = q_op[6]
        for k, aid in enumerate(env.hand_act_ids):
            env.data.ctrl[aid] = q_op[k]
        env.last_hand_ctrl = q_op.copy()
        env.action_queue.clear()
        mujoco.mj_forward(env.model, env.data)

        # Free-air baseline bias snapshot (simulate tared open readings)
        open_touch_zero = np.maximum(0.0, env.episode_tactile_bias[:5])
        open_fxy_zero = env.episode_wrist_bias[:2].copy()
        open_fz_zero = float(env.episode_wrist_bias[2])

        # Close fingers with EXACT 2-stage GRASP_CLOSE profile matching PickAndCoatBottlePolicy!
        from .robot_interface import RobotAction
        h_target = float(np.clip(1.02 + max(0.0, (0.0320 - 0.033 * rs) * 75.0), 1.00, 1.24))
        for tk in range(18):
            t_c = (tk + 1) * 0.05
            if t_c < 0.45:
                uf = t_c / 0.45
                uf = uf * uf * (3.0 - 2.0 * uf)
                ut = min(1.0, t_c / 0.30)
                ut = ut * ut * (3.0 - 2.0 * ut)
                q_h_tgt = pol.hand_mapper.open_pose_rad(1.0 - uf)
                q_tl = pol.hand_mapper.open_pose_rad(1.0 - ut)
                q_h_tgt[5] = q_tl[5]
                q_h_tgt[6] = q_tl[6]
            else:
                u2 = min(1.0, (t_c - 0.45) / 0.35)
                u2 = u2 * u2 * (3.0 - 2.0 * u2)
                q_h_tgt = pol.hand_mapper.map_to_joint_rad(hold_level=h_target * u2, squeeze_level=0.32 * u2)
            env.send_action(RobotAction(q_arm_target=ik_c.q_rad, q_hand_target_rad=q_h_tgt))

        obs_closed = env.get_observation()
        q_cmd_final = pol.hand_mapper.map_to_joint_rad(hold_level=h_target, squeeze_level=0.32)
        # Privileged ground-truth contact & stability check BEFORE lift
        fn_true, _, _, _, _, _ = env._read_tactile_full()
        rot_b = env.data.xmat[env.bottle_bid].reshape(3, 3)
        tilt_closed_deg = float(math.degrees(math.acos(float(np.clip(-rot_b[2, 2], -1.0, 1.0)))))
        hold_true_n = float(fn_true[0] + fn_true[1])

        # Run short physical lift test (10 ticks = 0.50 s, +75 mm upward) to get TRUE lift stability ground truth!
        mid_lift = mid_tgt + np.array([0.0, 0.0, 0.075])
        T_lift = pol._flange_T_for_bottle_mid(mid_lift, math.pi, standoff_frac=standoff_close, lateral_offset_m=lat_off)
        ik_l = env.kin.solve_ik(T_lift, seed_q=ik_c.q_rad, q_nominal=q_seed)
        lifted_ok = False
        if ik_l.success:
            q_h_lift = pol.hand_mapper.map_to_joint_rad(hold_level=h_target, squeeze_level=0.36)
            for tk in range(10):
                al = float(tk + 1) / 10.0
                q_a = (1.0 - al) * ik_c.q_rad + al * ik_l.q_rad
                env.send_action(RobotAction(q_arm_target=q_a, q_hand_target_rad=q_h_lift))
            b_z_after = float(env.data.xpos[env.bottle_bid][2])
            rot_after = env.data.xmat[env.bottle_bid].reshape(3, 3)
            tilt_after_deg = float(math.degrees(math.acos(float(np.clip(-rot_after[2, 2], -1.0, 1.0)))))
            lifted_ok = bool(b_z_after >= (float(cfg.pickup_table_z_m) + 0.225 + 0.048) and tilt_after_deg < 20.0)

        # Ground-truth physical label:
        #   Healthy grasp = lifts stably + stays upright + collar contact + centered within tolerance
        #   (explicitly does NOT require all 5 fingertips — tolerates 0-2 dead pads and hovering squeeze fingers!)
        is_ok = bool(
            lifted_ok
            and tilt_closed_deg < 18.0
            and hold_true_n >= 4.0
            and abs(lat_off) <= 0.013
            and abs(z_off) <= 0.015
            and dep_off <= 0.014
        )

        # Exact metric correction vector to recenter the hand onto the bottle (mm):
        #   d_lat_corr = -lat_off  (if hand was at -25mm, shift +25mm!)
        #   d_dep_corr = +dep_off  (if hand was too shallow dep_off > 0, move inward +dep_off!)
        #   d_z_corr   = -z_off    (if hand was too high z_off > 0, move down -z_off!)
        feat = extract_grasp_audit_features(
            obs=obs_closed,
            q_hand_cmd_7=q_cmd_final,
            open_touch_zero=open_touch_zero,
            open_wrist_fxy_zero=open_fxy_zero,
            open_wrist_fz_zero=open_fz_zero,
            palm_lat_err_m=palm_lat_est,
            palm_z_err_m=palm_z_est,
            palm_conf=palm_conf,
            mapper=mapper,
        )
        X_list.append(feat)
        y_ok_list.append(1.0 if is_ok else 0.0)
        y_delta_list.append(np.array([-lat_off * 1000.0, +dep_off * 1000.0, -z_off * 1000.0], dtype=np.float32))

    for env in envs.values():
        env.stop()

    return (
        np.stack(X_list, axis=0),
        np.asarray(y_ok_list, dtype=np.float32),
        np.stack(y_delta_list, axis=0),
    )


def train_grasp_refinement_net(
    n_samples: int = 1200,
    workers: int = 3,
    seed: int = 2026,
    epochs: int = 90,
    out_ckpt: Path = DEFAULT_GRASP_REFINE_CKPT,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    print(f"[GraspRefinement] Collecting {n_samples} physics grasp-audit trials across {workers} workers...", flush=True)
    per_w = [n_samples // workers + (1 if i < (n_samples % workers) else 0) for i in range(workers)]
    tasks = [(i, per_w[i], seed) for i in range(workers) if per_w[i] > 0]
    if workers <= 1:
        parts = [_collect_worker(tasks[0])]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            parts = pool.map(_collect_worker, tasks)

    X = np.concatenate([p[0] for p in parts], axis=0)
    y_ok = np.concatenate([p[1] for p in parts], axis=0)
    y_delta = np.concatenate([p[2] for p in parts], axis=0)
    n_tot = X.shape[0]
    pos_rate = float(np.mean(y_ok))
    print(
        f"[GraspRefinement] Collected {n_tot} trials in {time.perf_counter()-t0:.1f}s | "
        f"positive grasp rate = {pos_rate*100:.1f}%",
        flush=True,
    )

    rng = np.random.default_rng(seed + 77)
    perm = rng.permutation(n_tot)
    n_val = min(max(8, int(round(0.18 * n_tot))), max(1, n_tot // 3))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    feat_mean = np.mean(X[tr_idx], axis=0).astype(np.float32)
    feat_std = np.maximum(np.std(X[tr_idx], axis=0), 1e-4).astype(np.float32)
    X_tr = (X[tr_idx] - feat_mean) / feat_std
    X_va = (X[val_idx] - feat_mean) / feat_std

    torch.manual_seed(seed)
    net = GraspRefinementNet(in_dim=GRASP_AUDIT_FEAT_DIM, hidden=128)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()
    huber = nn.SmoothL1Loss(beta=3.0)

    X_tr_t = torch.from_numpy(X_tr)
    y_ok_tr_t = torch.from_numpy(y_ok[tr_idx])
    y_d_tr_t = torch.from_numpy(y_delta[tr_idx])
    X_va_t = torch.from_numpy(X_va)
    y_ok_va_t = torch.from_numpy(y_ok[val_idx])
    y_d_va_t = torch.from_numpy(y_delta[val_idx])

    best_score = 1e9
    best_sd = None
    best_metrics: Dict[str, float] = {}
    batch_sz = 64

    for ep in range(epochs):
        net.train()
        order = torch.randperm(X_tr_t.shape[0])
        for s0 in range(0, X_tr_t.shape[0], batch_sz):
            bi = order[s0 : s0 + batch_sz]
            bx = X_tr_t[bi]
            # Mild feature jitter augmentation during training
            bx = bx + 0.04 * torch.randn_like(bx)
            logit_ok, d_mm = net(bx)
            loss_cls = bce(logit_ok, y_ok_tr_t[bi])
            loss_reg = huber(d_mm, y_d_tr_t[bi])
            loss = 1.6 * loss_cls + 0.08 * loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        net.eval()
        with torch.no_grad():
            v_log, v_d = net(X_va_t)
            v_prob = torch.sigmoid(v_log)
            v_acc = float(((v_prob >= 0.5).float() == y_ok_va_t).float().mean().item())
            v_mae = torch.abs(v_d - y_d_va_t).mean(dim=0).numpy()
            # Separate false-negative rate on healthy grasps (critical: never cause regrasp deadlocks!)
            pos_mask = y_ok_va_t > 0.5
            fnr = float((v_prob[pos_mask] < 0.56).float().mean().item()) if torch.any(pos_mask) else 0.0
            neg_mask = y_ok_va_t < 0.5
            tpr_bad = float((v_prob[neg_mask] < 0.56).float().mean().item()) if torch.any(neg_mask) else 0.0
            val_loss = float(1.6 * bce(v_log, y_ok_va_t).item() + 0.08 * huber(v_d, y_d_va_t).item())
            if val_loss < best_score:
                best_score = val_loss
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_metrics = {
                    "n_samples": float(n_tot),
                    "val_acc_pct": round(v_acc * 100.0, 2),
                    "val_healthy_false_regrasp_pct": round(fnr * 100.0, 2),
                    "val_bad_grasp_recall_pct": round(tpr_bad * 100.0, 2),
                    "val_lat_mae_mm": round(float(v_mae[0]), 2),
                    "val_depth_mae_mm": round(float(v_mae[1]), 2),
                    "val_z_mae_mm": round(float(v_mae[2]), 2),
                }

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "schema": "fr3-paxini-h15-grasp-refinement-v1",
            "in_dim": GRASP_AUDIT_FEAT_DIM,
            "hidden": 128,
            "state_dict": best_sd,
            "feat_mean": feat_mean.tolist(),
            "feat_std": feat_std.tolist(),
            "metrics": best_metrics,
        },
        out_ckpt,
    )
    metrics_json = out_ckpt.with_suffix(".metrics.json")
    metrics_json.write_text(json.dumps(best_metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[GraspRefinement] Saved -> {out_ckpt} | metrics = {best_metrics}", flush=True)
    return best_metrics


def main():
    parser = argparse.ArgumentParser(description="Train GraspRefinementNet for PaXini DexH15")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=DEFAULT_GRASP_REFINE_CKPT)
    args = parser.parse_args()
    if args.train:
        train_grasp_refinement_net(
            n_samples=args.samples,
            workers=args.workers,
            seed=args.seed,
            epochs=args.epochs,
            out_ckpt=args.out,
        )


if __name__ == "__main__":
    main()
