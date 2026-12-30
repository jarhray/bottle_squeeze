"""
Domain-Randomized Sim-to-Real Policy Training on Full 7-DoF Franka FR3 + 13-DoF RH5DG2 MuJoCo Scene.

How it works:
  1. Spawns parallel MuJoCo workers running the FULL 7-DoF FR3 + 13-DoF RH5DG2 + 500 mL two-way FSI
     soft bottle simulation under rich Domain Randomization:
       - Fill ratio:       20% .. 85%
       - Wall stiffness:   0.65x .. 2.00x
       - Fluid viscosity:  0.72x .. 1.55x
       - Yield pressure:   1050 .. 1850 Pa
       - Nozzle flow coef: 0.82x .. 1.22x
       - 8-pad tactile noise (0.22 N std), per-pad gain (0.82..1.18), bias (±0.20 N)
       - Wrist weighing force noise (0.08 N), joint angle feedback noise (0.008 rad), 0-50 ms latency
       - Diverse excitation trajectories:
           (a) Closed-loop teacher coating rollouts (L-corner with corner pre-release & suck-back)
           (b) Random chirp/triangular/step squeeze probes (teaches hysteresis, suck-back & wall compliance!)
           (c) Off-policy perturbed squeeze trajectories (DAgger-style state coverage so closed-loop errors stay in-distribution!)
  2. Trains `TactileProprioFlowNet` (1D-CNN + Residual MLP) on CUDA GPU to predict zero-lag
     [p_gauge_kpa, flow_ml_s, fill_ratio, wall_stiffness_scale] strictly from 20 Hz real-observable
     8-pad tactile + 13-DoF proprioceptive + FR3 weighing history.
  3. Performs a second DAgger refinement round using the trained student policy in the loop to eliminate
     covariate shift!
  4. Saves self-contained checkpoint `checkpoints/sim2real_tactile_policy.pt` ready for immediate
     simulation AND real FR3 + RH5DG2 deployment!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Tuple

# Keep BLAS/OpenMP single-threaded and prevent CPU simulation workers from initializing CUDA contexts!
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
if os.environ.get("FR3_SIM_CPU_WORKER") == "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import DEFAULT_WORKCELL_CONFIG, PACKAGE_DIR, WorkcellConfig
from .fr3_kinematics_mj import flange_target_for_bottle_nozzle
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .policies import (
    FEATURE_DIM,
    HISTORY_LEN,
    PickAndCoatBottlePolicy,
    RoleDecoupledHandMapper,
    Sim2RealBottlePolicy,
    TactileProprioFlowNet,
    build_realtime_feature_vector,
    create_role_decoupled_mapper,
)
from .robot_interface import RobotAction

_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory, target_flow_for_width  # noqa: E402


def _read_mem_gib() -> Tuple[float, float]:
    """Return (total_gib, available_gib) from /proc/meminfo on Linux, or (16.0, 8.0) fallback."""
    total_kb = 16 * 1024 * 1024
    avail_kb = 8 * 1024 * 1024
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
    except Exception:
        pass
    return total_kb / (1024.0 * 1024.0), avail_kb / (1024.0 * 1024.0)


def _cap_safe_workers(requested: int, allow_high_ram: bool = False) -> int:
    """Prevent multi-worker PyTorch+MuJoCo OOM on 16 GB workstations."""
    total_gib, avail_gib = _read_mem_gib()
    req = max(1, int(requested))
    if allow_high_ram:
        return req
    if total_gib <= 24.0:
        max_safe = 1 if avail_gib < 4.5 else 2
    elif total_gib <= 48.0:
        max_safe = 2 if avail_gib < 8.0 else 4
    else:
        max_safe = 6
    if req > max_safe:
        print(
            f"  [RAM Guard] System RAM={total_gib:.1f} GiB (avail={avail_gib:.1f} GiB): "
            f"clamping --workers {req} -> {max_safe} to prevent OOM/reboot "
            f"(pass --allow-high-ram to override).",
            flush=True,
        )
        return max_safe
    return req


def _make_robust_train_dr(bottle_radius_scale: float = 1.0) -> DomainRandomizationConfig:
    """Ultra-wide Sim-to-Real Domain Randomization covering real tactile gain/dropout, latency, and OOD bottles."""
    return DomainRandomizationConfig(
        enabled=True,
        fill_ratio_range=(0.15, 0.88),
        wall_stiffness_range=(0.42, 2.30),
        viscosity_range=(0.42, 2.30),
        yield_pressure_range_pa=(780.0, 2350.0),
        flow_coeff_scale_range=(0.78, 1.28),
        tactile_global_gain_range=(0.38, 2.40),
        tactile_gain_range=(0.78, 1.22),
        tactile_bias_std_n=0.65,
        tactile_noise_std_n=0.30,
        tactile_dead_pad_prob=0.32,
        bottle_friction_scale_range=(0.45, 1.25),
        hand_torque_scale_range=(0.62, 1.20),
        wrist_force_noise_std_n=0.10,
        hand_angle_noise_std_rad=0.008,
        wiping_force_range_n=(0.60, 1.95),
        camera_delay_range_s=(0.20, 0.50),
        camera_width_noise_std_mm=0.30,
        action_delay_steps_max=3,
        cam_extrinsic_pos_std_m=0.008,
        cam_extrinsic_rot_std_rad=0.015,
        cam_depth_noise_std_m=0.004,
        cam_depth_dropout_prob=0.25,
        cam_depth_flying_pixel_prob=0.015,
        bottle_radius_scale=float(bottle_radius_scale),
    )


def _make_rma_target(priv: dict, env: MuJoCoFR3RH5DG2Backend, cfg: WorkcellConfig) -> np.ndarray:
    """
    Build 4-D observable RMA supervised label:
      [p_gauge_kpa, flow_nom_ml_s, fill_ratio, dp_ds_kpa]
    `flow_nom_ml_s` uses nominal conductance (removing unobservable viscosity label noise, which online camera RLS tracks);
    `dp_ds_kpa` is the analytical local bottle pressure sensitivity dP/ds (kPa per squeeze unit)!
    """
    p_kpa = float(priv["p_kpa"])
    p_y_nom = cfg.yield_pressure_pa / 1000.0
    q_nom = float(cfg.flow_coeff * (max(0.0, p_kpa - p_y_nom) ** (1.0 / cfg.flow_index_n))) if p_kpa > p_y_nom else 0.0
    fill = float(priv["fill_ratio"])
    kw = float(priv["wall_stiffness_scale"])
    tq_scale = float(env.model.actuator_gainprm[env.hand_act_ids[2], 0] / max(1e-6, env.base_actuator_gainprm[env.hand_act_ids[2], 0]))
    dp_ds = float(np.clip((6.2 / max(0.12, 1.0 - fill)) * (1.0 / (0.70 + 0.30 * kw)) * tq_scale, 4.5, 28.0))
    return np.array([p_kpa, q_nom, fill, dp_ds], dtype=np.float32)


def _collect_worker_episodes(args_tuple) -> Tuple[np.ndarray, np.ndarray]:
    """Worker process: collect domain-randomized (X_seq, Y_target) samples across nominal + thin/wide bottle radii."""
    torch.set_num_threads(1)
    worker_id, n_episodes, seed_base, mode_mix, ckpt_path, config_path = args_tuple
    cfg = WorkcellConfig.load(config_path)
    # Multi-radius curriculum: 70% nominal Ø66 mm, 15% thin Ø58 mm, 15% wide Ø72 mm
    n_thin = max(1, int(round(0.15 * n_episodes))) if n_episodes >= 6 else 0
    n_wide = max(1, int(round(0.15 * n_episodes))) if n_episodes >= 6 else 0
    n_nom = max(1, n_episodes - n_thin - n_wide)
    buckets = [(1.0, n_nom, 0), (0.88, n_thin, 300), (1.09, n_wide, 600)]
    xs, ys = [], []
    for r_scale, n_ep_b, s_off in buckets:
        if n_ep_b <= 0:
            continue
        dr = _make_robust_train_dr(bottle_radius_scale=r_scale)
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            dr_cfg=dr,
            enable_camera=True,
            update_visuals=False,
            seed=seed_base + 1000 * worker_id + s_off,
        )
        try:
            xb, yb = _run_worker_episodes(env, cfg, worker_id, n_ep_b, seed_base + s_off, mode_mix, ckpt_path)
            if len(xb) > 0:
                xs.append(xb)
                ys.append(yb)
        finally:
            env.stop()
            gc.collect()
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _run_worker_episodes(env, cfg, worker_id, n_episodes, seed_base, mode_mix, ckpt_path) -> Tuple[np.ndarray, np.ndarray]:
    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    hand_mapper = create_role_decoupled_mapper(cfg)
    traj = LCornerTrajectory(cfg.l_leg1_m, cfg.l_radius_m, cfg.l_leg2_m, cfg.v_straight_m_s, cfg.v_corner_m_s)
    rng = np.random.default_rng(seed_base + 7919 * worker_id)
    dt = env.control_dt

    student_pol = None
    if ckpt_path is not None and Path(ckpt_path).exists():
        student_pol = Sim2RealBottlePolicy(cfg=cfg, kin=env.kin, mode="sim2real_neural", checkpoint_path=ckpt_path, device="cpu")

    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []

    for ep in range(n_episodes):
        obs = env.reset(randomize=True)
        ep_type = mode_mix[ep % len(mode_mix)]

        # Quick hover weighing (identical to real policy phase 1!)
        nz0 = np.array([cfg.path_origin_xy_m[0], cfg.path_origin_xy_m[1], cfg.plate_top_z_m + cfg.nozzle_clearance_m])
        nz_hover = nz0 + np.array([0.0, 0.0, cfg.weigh_lift_z_m])
        T_hover = flange_target_for_bottle_nozzle(nz_hover, cfg)
        ik_hover = env.kin.solve_ik(T_hover, obs.q_arm, q_nominal=cfg.fr3_grasp_seed_rad)
        q_arm_cur = obs.q_arm.copy()
        hold_ep = float(rng.uniform(1.00, 1.24) if is_paxini else rng.uniform(0.96, 1.24))
        q_hand_hold = hand_mapper.map_to_joint_rad(hold_ep, 0.02)

        fzs, tb_s, pb_s, qhb_s = [], [], [], []
        caliper_off = 0.0
        h_idx = list(hand_mapper.HOLD_INDICES)
        for k in range(15):
            u = min(1.0, (k + 1) / 5.0)
            q_a = q_arm_cur + u * (ik_hover.q_rad - q_arm_cur)
            env.send_action(RobotAction(q_arm_target=q_a, q_hand_target_rad=q_hand_hold, phase="WEIGH_HOVER"))
            obs = env.get_observation()
            if k >= 8:
                fzs.append(float(obs.ee_wrench_ext_n_nm[2]))
                tb_s.append(obs.touch_normal_n.copy())
                pb_s.append(obs.palm_normal_n.copy())
                qhb_s.append(obs.q_hand_rad.copy())
                q_obs_m = hand_mapper.obs_to_motor_space(obs.q_hand_rad)
                q_hm = float(np.mean(q_obs_m[h_idx]))
                q_herr = float(np.mean(q_hand_hold[h_idx])) - q_hm
                fn_h_now = float(np.sum(obs.touch_normal_n[:2]))
                fn_min_p = float(min(obs.touch_normal_n[0], obs.touch_normal_n[1]))
                if is_paxini:
                    q_pip = 0.5 * float(obs.q_hand_rad[1] + obs.q_hand_rad[4])
                    if (
                        q_pip > 0.575
                        and min(float(obs.q_hand_rad[1]), float(obs.q_hand_rad[4])) > 0.530
                        and abs(float(obs.q_hand_rad[1] - obs.q_hand_rad[4])) < 0.22
                    ):
                        ds_r = (q_pip - 0.565) / 0.38
                    elif q_pip < 0.478 and q_hm < 0.778 and fn_h_now >= 66.0 and fn_min_p >= 20.0:
                        ds_r = (q_pip - 0.485) / 0.35
                    else:
                        ds_r = 0.0
                else:
                    q_pip = 0.5 * float(obs.q_hand_rad[6] + obs.q_hand_rad[7])
                    if (
                        q_hm > 0.824
                        and q_pip > 0.788
                        and min(float(obs.q_hand_rad[6]), float(obs.q_hand_rad[7])) > 0.748
                        and abs(float(obs.q_hand_rad[6] - obs.q_hand_rad[7])) < 0.18
                    ):
                        ds_r = (q_hm - 0.822) / 0.145
                    elif q_hm < 0.776 and q_pip < 0.712 and q_herr >= 0.145 and fn_h_now >= 34.0 and fn_min_p >= 16.0:
                        ds_r = (q_pip - 0.722) / 0.185
                    else:
                        ds_r = 0.0
                caliper_off = 0.55 * caliper_off + 0.45 * float(np.clip(ds_r, -0.18, 0.22))

        m_est = max(0.0, -(float(np.mean(fzs)) - float(cfg.hand_empty_mass_tare_n)) / 9.81)
        est_fill_init = float(
            np.clip(
                (m_est - cfg.bottle_empty_mass_kg) / (cfg.bottle_total_volume_ml * 1e-3 * cfg.fluid_density_kg_per_l),
                0.15,
                0.88,
            )
        )
        touch_base = np.mean(tb_s, axis=0)
        palm_base = np.mean(pb_s, axis=0)
        q_hand_base = np.mean(qhb_s, axis=0)

        # Descend back to path start
        T_start = flange_target_for_bottle_nozzle(nz0, cfg)
        ik_start = env.kin.solve_ik(T_start, obs.q_arm, q_nominal=cfg.fr3_grasp_seed_rad)
        for k in range(6):
            u = (k + 1) / 6.0
            q_a = ik_hover.q_rad + u * (ik_start.q_rad - ik_hover.q_rad)
            env.send_action(RobotAction(q_arm_target=q_a, q_hand_target_rad=q_hand_hold, phase="DESCEND_ALIGN"))
            obs = env.get_observation()

        feat_buf: deque[np.ndarray] = deque(
            [np.zeros(FEATURE_DIM, dtype=np.float32) for _ in range(HISTORY_LEN)],
            maxlen=HISTORY_LEN,
        )

        if ep_type == "student_dagger" and student_pol is not None:
            # Roll out current student policy in closed loop to collect on-policy states!
            student_pol.reset(init_fill_prior=est_fill_init)
            student_pol.phase = "PRE_PRESSURIZE"
            student_pol.phase_t = 0.0
            student_pol.touch_base_5 = touch_base.copy()
            student_pol.palm_base_3 = palm_base.copy()
            student_pol.q_hand_base_13 = q_hand_base.copy()
            student_pol.caliper_offset_s = caliper_off
            student_pol.baseline_captured = True
            student_pol.q_arm_last = obs.q_arm.copy()
            # Small random exploration jitter on squeeze during DAgger collection
            jitter_amp = float(rng.uniform(0.0, 0.05))
            for _ in range(185):
                act = student_pol.act(obs)
                if act.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE") and jitter_amp > 0:
                    s_jit = float(np.clip(act.squeeze_level + rng.normal(0.0, jitter_amp), -0.45, 1.05))
                    act.q_hand_target_rad = hand_mapper.map_to_joint_rad(act.hold_level, s_jit)
                    act.squeeze_level = s_jit
                env.send_action(act)
                obs = env.get_observation()
                priv = env.get_privileged_state()
                seq = np.stack(list(student_pol.feat_buf), axis=1)
                X_list.append(seq)
                Y_list.append(_make_rma_target(priv, env, cfg))
                if student_pol.is_done:
                    break
            continue

        # Teacher coating or diverse probe excitation
        sqz_cmd = 0.04 + caliper_off
        prev_sqz = sqz_cmd
        prev_fsqz = 0.0
        q_hand_cmd = hand_mapper.map_to_joint_rad(hold_ep, sqz_cmd)
        q_arm_seed = obs.q_arm.copy()
        s_arc = 0.0
        t_post = 0.0
        int_err = 0.0
        pre_done = False
        est_disp_ml = 0.0

        # Random target width & excitation parameters for rich training distribution
        target_w = float(rng.uniform(5.0, 8.2))
        probe_freq = float(rng.uniform(0.28, 0.75))
        probe_amp = float(rng.uniform(0.38, 0.96))
        n_steps = 155 if ep_type == "probe_wave" else 185

        for k in range(n_steps):
            priv = env.get_privileged_state()
            t_cur = k * dt
            v_cmd = 0.0
            phase = "COAT_ACTIVE"

            if ep_type == "probe_wave":
                # Rich multi-frequency ramp + hold + suck-back wave (hovering stationary!)
                if t_cur < 2.2:
                    sqz_cmd = float(np.clip(probe_amp * 0.5 * (1.0 - math.cos(2.0 * math.pi * probe_freq * t_cur)), -0.45, 1.04))
                elif t_cur < 3.6:
                    sqz_cmd = float(np.clip(probe_amp * 0.85, 0.25, 1.02))
                elif t_cur < 5.2:
                    sqz_cmd = float(np.clip(probe_amp * 0.85 - 0.95 * (t_cur - 3.6), -0.55, 1.02))
                else:
                    sqz_cmd = float(np.clip(0.35 + 0.50 * math.sin(2.5 * (t_cur - 5.2)), -0.52, 1.00))
                target_nz = nz0.copy()
                phase = "SUCKBACK_LIFT" if sqz_cmd < -0.15 else "COAT_ACTIVE"
            else:
                # Teacher closed-loop L-corner coating with realistic variations + active suck-back!
                ps = traj.sample_by_arc(s_arc)
                is_active = s_arc < traj.total_len
                dist_end = max(0.0, traj.total_len - s_arc)
                cur_q = float(priv["flow_ml_s"])
                cur_p = float(priv["p_kpa"])
                cur_fill = float(priv["fill_ratio"])

                if not pre_done:
                    phase = "PRE_PRESSURIZE"
                    v_cmd = 0.0
                    sqz_cmd = float(min(1.00, sqz_cmd + (0.75 + 0.45 * (1.0 - cur_fill)) * dt))
                    q_init = target_flow_for_width(target_w, traj.v_straight * 0.72)
                    if (k >= 4 and (cur_q >= 0.68 * q_init or cur_p >= 3.6)) or k >= 24:
                        pre_done = True
                    target_nz = nz0.copy()
                elif is_active:
                    phase = "COAT_ACTIVE"
                    tau_lead = 0.16 + 0.30 * (1.0 - cur_fill)
                    ps_ahead = traj.sample_by_arc(s_arc + ps.v_nom * tau_lead)
                    s_cut = 0.010 + 0.012 * (1.0 - cur_fill)
                    if dist_end < s_cut:
                        sqz_cmd = float(max(-0.45, sqz_cmd - 3.0 * dt))
                        v_cmd = float(np.clip(cur_q / (cfg.bead_thickness_coeff_mm * target_w), 0.014, 0.058)) if cur_q > 0.04 else ps.v_nom
                    else:
                        q_des = target_flow_for_width(target_w, ps_ahead.v_nom)
                        err_q = q_des - cur_q
                        int_err = float(np.clip(int_err + err_q * dt, -0.45, 0.45))
                        gain = 0.90 + 1.50 * (1.0 - cur_fill)
                        noise_u = float(rng.normal(0.0, 0.025)) if ep_type == "teacher_noisy" else 0.0
                        sqz_cmd = float(np.clip(sqz_cmd + gain * (1.40 * err_q + 0.55 * int_err) * dt + noise_u, -0.15, 1.05))
                        if cur_q > 0.04:
                            v_match = cur_q / (cfg.bead_thickness_coeff_mm * target_w)
                            v_max = ps.v_nom * 1.50 if ps.curvature > 1.0 else 0.062
                            v_cmd = float(np.clip(0.20 * ps.v_nom + 0.80 * v_match, 0.010, v_max))
                        else:
                            v_cmd = ps.v_nom
                    s_arc += v_cmd * dt
                    ps_n = traj.sample_by_arc(min(s_arc, traj.total_len))
                    target_nz = np.array([nz0[0] + ps_n.xy[0], nz0[1] + ps_n.xy[1], nz0[2]])
                else:
                    phase = "SUCKBACK_LIFT"
                    t_post += dt
                    sqz_cmd = float(max(-0.58, sqz_cmd - 4.4 * dt))
                    lift_u = min(1.0, max(0.0, (t_post - 0.20) / 0.50))
                    ps_e = traj.sample_by_arc(traj.total_len)
                    target_nz = np.array([nz0[0] + ps_e.xy[0], nz0[1] + ps_e.xy[1], nz0[2] + 0.028 * lift_u])
                    if t_post >= 0.85:
                        break

            # Build real-observable feature vector BEFORE stepping (causal!)
            f_sqz_sum = float(
                np.sum(np.maximum(0.0, obs.touch_normal_n[2:5] - touch_base[2:5]))
                + 0.35 * np.sum(np.maximum(0.0, obs.palm_normal_n - palm_base))
            )
            d_fsqz = (f_sqz_sum - prev_fsqz) / dt
            prev_fsqz = f_sqz_sum
            d_sqz = (sqz_cmd - prev_sqz) / dt
            prev_sqz = sqz_cmd
            feat = build_realtime_feature_vector(
                obs=obs,
                touch_base_5=touch_base,
                palm_base_3=palm_base,
                sqz_cmd=sqz_cmd,
                d_sqz_cmd=d_sqz,
                q_hand_cmd=q_hand_cmd,
                fill_weigh_prior=est_fill_init,
                cum_disp_frac=est_disp_ml / max(1.0, cfg.bottle_total_volume_ml),
                d_f_sqz_dt=d_fsqz,
                caliper_offset_s=caliper_off,
                q_hand_base_13=q_hand_base,
            )
            feat_buf.append(feat)

            T_flange = flange_target_for_bottle_nozzle(target_nz, cfg)
            ik = env.kin.solve_ik(T_flange, q_arm_seed, q_nominal=cfg.fr3_grasp_seed_rad)
            q_arm_tgt = ik.q_rad if ik.success else q_arm_seed
            q_arm_seed = q_arm_tgt
            q_hand_cmd = hand_mapper.map_to_joint_rad(hold_ep, sqz_cmd)

            env.send_action(
                RobotAction(
                    q_arm_target=q_arm_tgt,
                    q_hand_target_rad=q_hand_cmd,
                    target_flange_T=T_flange,
                    phase=phase,
                    hold_level=hold_ep,
                    squeeze_level=sqz_cmd,
                    arm_speed_m_s=v_cmd,
                )
            )
            obs = env.get_observation()
            priv_after = env.get_privileged_state()
            est_disp_ml += float(priv_after["flow_ml_s"]) * dt

            if k >= 3:
                seq = np.stack(list(feat_buf), axis=1)
                X_list.append(seq)
                Y_list.append(_make_rma_target(priv_after, env, cfg))

    return np.asarray(X_list, dtype=np.float32), np.asarray(Y_list, dtype=np.float32)


def collect_parallel(
    total_episodes: int,
    n_workers: int,
    seed_base: int,
    mode_mix: Tuple[str, ...],
    ckpt_path: str | None = None,
    config_path: str = str(DEFAULT_WORKCELL_CONFIG),
) -> Tuple[np.ndarray, np.ndarray]:
    per_w = [total_episodes // n_workers + (1 if i < total_episodes % n_workers else 0) for i in range(n_workers)]
    tasks = [(i, per_w[i], seed_base, mode_mix, ckpt_path, config_path) for i in range(n_workers) if per_w[i] > 0]
    if len(tasks) == 1:
        return _collect_worker_episodes(tasks[0])
    # Spawn CPU-only workers without initializing CUDA contexts in child processes!
    prev_worker_flag = os.environ.get("FR3_SIM_CPU_WORKER")
    prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["FR3_SIM_CPU_WORKER"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(tasks)) as pool:
            results = pool.map(_collect_worker_episodes, tasks)
    finally:
        if prev_worker_flag is None:
            os.environ.pop("FR3_SIM_CPU_WORKER", None)
        else:
            os.environ["FR3_SIM_CPU_WORKER"] = prev_worker_flag
        if prev_cuda_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis
    X = np.concatenate([r[0] for r in results], axis=0)
    Y = np.concatenate([r[1] for r in results], axis=0)
    del results
    gc.collect()
    return X, Y


def _collect_table_pickup_dagger_inproc(args_tuple) -> Tuple[np.ndarray, np.ndarray]:
    """Isolated single-process collector for table_upright EGL RGB-D pickup DAgger trajectories."""
    torch.set_num_threads(1)
    n_episodes, seed_base, ckpt_path, config_path = args_tuple
    if n_episodes <= 0:
        return np.zeros((0, FEATURE_DIM, HISTORY_LEN), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)

    cfg = WorkcellConfig.load(config_path)
    dr = _make_robust_train_dr()
    env = MuJoCoFR3RH5DG2Backend(
        cfg=cfg,
        dr_cfg=dr,
        enable_camera=True,
        update_visuals=False,
        start_mode="table_upright",
        seed=seed_base,
    )
    try:
        pol = PickAndCoatBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            coat_mode="sim2real_neural" if (ckpt_path and Path(ckpt_path).exists()) else "physics_adaptive",
            checkpoint_path=ckpt_path,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=True,
            return_bottle_after_coat=False,
        )
        rng = np.random.default_rng(seed_base + 31337)
        X_list: List[np.ndarray] = []
        Y_list: List[np.ndarray] = []
        ok_eps = 0

        for ep in range(n_episodes):
            obs = env.reset(randomize=True, start_mode="table_upright")
            pol.reset(init_fill_prior=0.50)
            jitter_amp = float(rng.uniform(0.0, 0.04))
            for _ in range(420):
                act = pol.act(obs)
                if act.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE") and jitter_amp > 0:
                    s_jit = float(np.clip(act.squeeze_level + rng.normal(0.0, jitter_amp), -0.45, 1.05))
                    act.q_hand_target_rad = pol.hand_mapper.map_to_joint_rad(act.hold_level, s_jit)
                    act.squeeze_level = s_jit
                env.send_action(act)
                obs = env.get_observation()
                if act.phase in ("PRE_PRESSURIZE", "COAT_ACTIVE", "SUCKBACK_LIFT") and pol.coat_policy.baseline_captured:
                    priv = env.get_privileged_state()
                    seq = np.stack(list(pol.coat_policy.feat_buf), axis=1)
                    X_list.append(seq)
                    Y_list.append(_make_rma_target(priv, env, cfg))
                if pol.is_done:
                    break
            if pol.grasp_verified:
                ok_eps += 1
        print(f"  [Table-Pickup DAgger] {ok_eps}/{n_episodes} grasps verified -> collected {len(X_list)} post-pickup samples", flush=True)
        if not X_list:
            return np.zeros((0, FEATURE_DIM, HISTORY_LEN), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
        return np.asarray(X_list, dtype=np.float32), np.asarray(Y_list, dtype=np.float32)
    finally:
        env.stop()
        gc.collect()


def collect_table_pickup_dagger(
    n_episodes: int,
    seed_base: int,
    ckpt_path: str | None = None,
    config_path: str = str(DEFAULT_WORKCELL_CONFIG),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collect real end-to-end `table_upright` autonomous pickup -> 180-deg flip -> weigh -> coat
    DAgger episodes in an isolated CPU+EGL child process (no CUDA context!) so EGL and CUDA
    never collide in the same process and all MuJoCo memory is reclaimed immediately on exit.
    """
    if n_episodes <= 0:
        return np.zeros((0, FEATURE_DIM, HISTORY_LEN), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    prev_worker_flag = os.environ.get("FR3_SIM_CPU_WORKER")
    prev_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["FR3_SIM_CPU_WORKER"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(1) as pool:
            return pool.apply(_collect_table_pickup_dagger_inproc, ((n_episodes, seed_base, ckpt_path, config_path),))
    finally:
        if prev_worker_flag is None:
            os.environ.pop("FR3_SIM_CPU_WORKER", None)
        else:
            os.environ["FR3_SIM_CPU_WORKER"] = prev_worker_flag
        if prev_cuda_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_vis


def train_network(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    epochs: int = 85,
    batch_size: int = 256,
    lr: float = 1.8e-3,
    device: str = "cuda",
    is_paxini: bool = False,
) -> Tuple[TactileProprioFlowNet, dict]:
    torch.manual_seed(42)
    if device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 2))
    net = TactileProprioFlowNet(in_channels=X_train.shape[1], seq_len=X_train.shape[2], out_dim=4).to(device)
    # Target scales for balanced RMA multi-task Huber loss: [P(kPa), Q_nom(mL/s), fill(0..1), dP/ds(kPa)]
    y_scale = torch.tensor([4.0, 0.65, 0.25, 8.0], device=device, dtype=torch.float32)
    w_loss = torch.tensor([2.8, 1.4, 0.8, 0.7], device=device, dtype=torch.float32)
    w_val_select = torch.tensor([2.8, 1.4, 0.8, 0.5], device=device, dtype=torch.float32)

    ds_tr = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
    xv_t = torch.from_numpy(X_val).to(device)
    yv_t = torch.from_numpy(Y_val).to(device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3.0e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    huber = nn.SmoothL1Loss(reduction="none", beta=0.25)

    best_val = 1e9
    best_state = None
    best_metrics = {}
    train_losses, val_losses = [], []

    for ep in range(1, epochs + 1):
        net.train()
        tot, n_b = 0.0, 0
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            # Wide-range Sim-to-Real tactile augmentation: log-uniform [0.39x, 2.34x] global gain & 18% pad dropout
            # on raw tactile [0:13] + consistent fn_share [13:18] recomputation -> forces fusion of 13-DoF encoders!
            xb_aug = xb.clone()
            log_g = torch.empty((xb.shape[0], 1, 1), device=device).uniform_(-0.94, 0.85)
            tac_gain = torch.exp(log_g)
            if is_paxini:
                # Real DexH15 has 5 fingertip tactile channels ([0:5] normal, [8:13] tangential);
                # [5:8] are GMH15-E PIP magnetic encoders -> keep immune to tactile gain/pad dropout!
                pad_drop_5 = (torch.rand((xb.shape[0], 5, 1), device=device) > 0.18).float()
                xb_aug[:, :5, :] = (xb_aug[:, :5, :] * tac_gain + 0.045 * torch.randn_like(xb_aug[:, :5, :])) * pad_drop_5
                xb_aug[:, 8:13, :] = (xb_aug[:, 8:13, :] * tac_gain + 0.045 * torch.randn_like(xb_aug[:, 8:13, :])) * pad_drop_5
                xb_aug[:, 5:8, :] = xb_aug[:, 5:8, :] + 0.015 * torch.randn_like(xb_aug[:, 5:8, :])
                fn_pos_aug = torch.clamp(xb_aug[:, :5, :], min=0.0) * 15.0
                xb_aug[:, 13:18, :] = fn_pos_aug / (fn_pos_aug.sum(dim=1, keepdim=True) + 1.5)
            else:
                pad_drop = (torch.rand((xb.shape[0], 13, 1), device=device) > 0.18).float()
                xb_aug[:, :13, :] = (xb_aug[:, :13, :] * tac_gain + 0.045 * torch.randn_like(xb_aug[:, :13, :])) * pad_drop
                fn_pos_aug = torch.clamp(xb_aug[:, :5, :], min=0.0) * 15.0
                plm_pos_aug = torch.clamp(xb_aug[:, 5:8, :], min=0.0) * 30.0
                tot_tac_aug = fn_pos_aug.sum(dim=1, keepdim=True) + plm_pos_aug.sum(dim=1, keepdim=True) + 1.5
                xb_aug[:, 13:18, :] = fn_pos_aug / tot_tac_aug
            xb_aug[:, 18:, :] = xb_aug[:, 18:, :] + 0.015 * torch.randn_like(xb_aug[:, 18:, :])
            pred = net(xb_aug)
            loss_vec = huber(pred / y_scale, yb / y_scale) * w_loss
            loss = loss_vec.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tot += float(loss.item()) * len(xb)
            n_b += len(xb)
        sched.step()
        tr_l = tot / max(1, n_b)
        train_losses.append(tr_l)

        net.eval()
        with torch.no_grad():
            pv = net(xv_t)
            vl = float((huber(pv / y_scale, yv_t / y_scale) * w_val_select).mean().item())
            err = (pv - yv_t).abs().cpu().numpy()
            rmse = np.sqrt(np.mean((pv - yv_t).cpu().numpy() ** 2, axis=0))
        val_losses.append(vl)

        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_metrics = {
                "best_epoch": ep,
                "val_loss": vl,
                "p_mae_kpa": float(np.mean(err[:, 0])),
                "p_rmse_kpa": float(rmse[0]),
                "flow_mae_ml_s": float(np.mean(err[:, 1])),
                "flow_rmse_ml_s": float(rmse[1]),
                "fill_mae_pct": float(np.mean(err[:, 2]) * 100.0),
                "dp_ds_mae_kpa": float(np.mean(err[:, 3])),
            }

        if ep in (1, 15, 35, 60, epochs):
            print(
                f"  Epoch {ep:3d}/{epochs} | train={tr_l:.4f} val={vl:.4f} | "
                f"P_RMSE={rmse[0]:.3f}kPa Qnom_RMSE={rmse[1]:.3f}mL/s fill_MAE={np.mean(err[:,2])*100:.2f}% dPds_MAE={np.mean(err[:,3]):.2f}",
                flush=True,
            )

    net.load_state_dict(best_state)
    net.eval()
    best_metrics["train_loss_curve"] = train_losses
    best_metrics["val_loss_curve"] = val_losses
    return net, best_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Sim-to-Real Tactile-Proprioceptive Policy on FR3+(RH5DG2|PaXini DexH15) MuJoCo Scene")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG, help="Workcell config JSON (RH5DG2 or PaXini DexH15)")
    parser.add_argument("--episodes", type=int, default=96, help="Round-1 DR episodes (default 96)")
    parser.add_argument("--dagger-episodes", type=int, default=48, help="Round-2 DAgger on-policy DR episodes (default 48)")
    parser.add_argument("--pickup-dagger-episodes", type=int, default=20, help="End-to-end table_upright pickup DAgger episodes (default 20)")
    parser.add_argument("--val-episodes", type=int, default=24, help="Held-out unseen DR validation episodes (default 24)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel MuJoCo worker processes (default 2, RAM-guarded)")
    parser.add_argument("--allow-high-ram", action="store_true", help="Disable automatic RAM guard capping --workers")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Training device (default auto)")
    parser.add_argument("--epochs", type=int, default=90, help="Training epochs per round")
    parser.add_argument("--out", type=str, default=None, help="Output checkpoint .pt path (defaults to cfg.policy_checkpoint)")
    args = parser.parse_args()
    args.workers = _cap_safe_workers(args.workers, allow_high_ram=args.allow_high_ram)

    cfg = WorkcellConfig.load(args.config)
    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    hand_label = "PaXini DexH15 (7-motor / 15-joint GMH15-E)" if is_paxini else "RH5DG2 (13-DoF)"
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    out_path = Path(args.out) if args.out is not None else Path(cfg.policy_checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_str = str(Path(args.config).resolve())

    print("=" * 80)
    print(f"[Sim2Real Train] FR3 (7-DoF) + {hand_label} Soft Bottle | device={device} | workers={args.workers}")
    print("=" * 80)

    t0 = time.time()
    print(f"\n[Round 1] Collecting {args.episodes} Domain-Randomized full 7-DoF FR3+{cfg.hand_type} episodes...")
    X1, Y1 = collect_parallel(
        total_episodes=args.episodes,
        n_workers=args.workers,
        seed_base=100,
        mode_mix=("teacher_clean", "teacher_noisy", "probe_wave", "teacher_noisy"),
        config_path=cfg_str,
    )
    print(f"  Collected Round-1 dataset: X={X1.shape}, Y={Y1.shape} in {time.time() - t0:.1f}s")

    print(f"\n[Val] Collecting {args.val_episodes} held-out unseen Domain-Randomized validation episodes...")
    t_v = time.time()
    X_val, Y_val = collect_parallel(
        total_episodes=args.val_episodes,
        n_workers=min(args.workers, args.val_episodes),
        seed_base=90000,
        mode_mix=("teacher_clean", "teacher_noisy", "probe_wave"),
        config_path=cfg_str,
    )
    print(f"  Collected Val dataset: X_val={X_val.shape} in {time.time() - t_v:.1f}s")
    if args.pickup_dagger_episodes > 0:
        Xv_p, Yv_p = collect_table_pickup_dagger(n_episodes=4, seed_base=98000, ckpt_path=None, config_path=cfg_str)
        if len(Xv_p) > 0:
            X_val = np.concatenate([X_val, Xv_p], axis=0)
            Y_val = np.concatenate([Y_val, Yv_p], axis=0)

    print("\n[Round 1 Training] Training TactileProprioFlowNet (Stage 1)...")
    net1, metrics1 = train_network(X1, Y1, X_val, Y_val, epochs=max(45, args.epochs // 2), device=device, is_paxini=is_paxini)
    schema_tag = "fr3-paxini-h15-sim2real-tactile-v2" if is_paxini else "fr3-rh5dg2-sim2real-tactile-v2"
    torch.save(
        {
            "schema": schema_tag,
            "hand_type": cfg.hand_type,
            "in_channels": FEATURE_DIM,
            "seq_len": HISTORY_LEN,
            "out_dim": 4,
            "state_dict": net1.cpu().state_dict(),
            "metrics_round1": metrics1,
        },
        out_path,
    )
    print(f"  [Round 1 Best] P_RMSE={metrics1['p_rmse_kpa']:.3f}kPa | Q_RMSE={metrics1['flow_rmse_ml_s']:.3f}mL/s | fill_MAE={metrics1['fill_mae_pct']:.2f}%")
    del net1
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    X_parts = [X1]
    Y_parts = [Y1]
    if args.dagger_episodes > 0:
        print(f"\n[Round 2 DAgger] Collecting {args.dagger_episodes} closed-loop student on-policy DR episodes...")
        t_d = time.time()
        X2, Y2 = collect_parallel(
            total_episodes=args.dagger_episodes,
            n_workers=args.workers,
            seed_base=50000,
            mode_mix=("student_dagger", "student_dagger", "teacher_noisy"),
            ckpt_path=str(out_path),
            config_path=cfg_str,
        )
        print(f"  Collected DAgger dataset: X2={X2.shape} in {time.time() - t_d:.1f}s")
        X_parts.append(X2)
        Y_parts.append(Y2)
    if args.pickup_dagger_episodes > 0:
        print(f"\n[Round 2 Table-Pickup DAgger] Collecting {args.pickup_dagger_episodes} end-to-end table_upright pickup-to-coat DR episodes...")
        t_p = time.time()
        Xp, Yp = collect_table_pickup_dagger(
            n_episodes=args.pickup_dagger_episodes,
            seed_base=70000,
            ckpt_path=str(out_path),
            config_path=cfg_str,
        )
        if len(Xp) > 0:
            # Upweight post-pickup samples 2x so post-pickup seating distribution is strongly represented!
            X_parts.extend([Xp, Xp])
            Y_parts.extend([Yp, Yp])
            print(f"  Collected Table-Pickup DAgger: Xp={Xp.shape} in {time.time() - t_p:.1f}s")
    X_all = np.concatenate(X_parts, axis=0)
    Y_all = np.concatenate(Y_parts, axis=0)

    print(f"\n[Round 2 Final Training] Training final TactileProprioFlowNet on {len(X_all)} samples...")
    net_final, metrics_final = train_network(X_all, Y_all, X_val, Y_val, epochs=args.epochs, device=device, is_paxini=is_paxini)
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "schema": schema_tag,
        "hand_type": cfg.hand_type,
        "in_channels": FEATURE_DIM,
        "seq_len": HISTORY_LEN,
        "out_dim": 4,
        "policy_hz": cfg.policy_hz,
        "n_train_samples": int(len(X_all)),
        "n_val_samples": int(len(X_val)),
        "state_dict": net_final.cpu().state_dict(),
        "metrics": {k: v for k, v in metrics_final.items() if not k.endswith("_curve")},
    }
    torch.save(payload, out_path)

    # Save training metrics JSON alongside checkpoint
    summary_json = out_path.with_suffix(".metrics.json")
    summary_json.write_text(
        json.dumps(
            {
                "n_train_samples": int(len(X_all)),
                "n_val_samples": int(len(X_val)),
                "total_wall_s": round(time.time() - t0, 1),
                "metrics": payload["metrics"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + "=" * 80)
    print(f"[DONE] Saved Sim-to-Real checkpoint -> {out_path} ({time.time() - t0:.1f}s total)")
    print(
        f"       Held-Out DR Val: P_RMSE={metrics_final['p_rmse_kpa']:.3f} kPa (MAE={metrics_final['p_mae_kpa']:.3f}), "
        f"Qnom_RMSE={metrics_final['flow_rmse_ml_s']:.3f} mL/s (MAE={metrics_final['flow_mae_ml_s']:.3f}), "
        f"fill_MAE={metrics_final['fill_mae_pct']:.2f}%, dPds_MAE={metrics_final['dp_ds_mae_kpa']:.2f} kPa"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
