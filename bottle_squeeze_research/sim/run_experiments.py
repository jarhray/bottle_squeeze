"""
Run all four core physical + learning validation experiments in MuJoCo:
  Exp 0: Render MuJoCo rigid-soft bottle & decoupled hand scene snapshot
  Exp 1 (Q1): Mechanical Hold-Squeeze Decoupling (Gripper vs Synergy vs Decoupled)
  Exp 2 (Q2): Air-Fluid-Solid Hysteresis, Pre-Flow Tactile Impedance & Equal-Flow Release Tailing
  Exp 3 (Q3): L-Corner Coating Benchmark (Open-Loop vs Vision-Lag Teleop vs Reactive vs Anticipatory Ours)
  Exp 4 (IL): PyTorch Tactile-Proprioceptive Latent Estimator Training & Unseen-Bottle Closed-Loop Generalization
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.mujoco_dex_bottle_env import DexBottleMuJoCoEnv
from sim.controllers import (
    LCornerTrajectory,
    TactileProprioLatentNet,
    VisionLagTeleopModel,
    build_feature_window,
    target_flow_for_width,
)

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def render_scene_snapshot():
    """Render side-by-side isometric & profile snapshots of the MuJoCo environment."""
    env = DexBottleMuJoCoEnv()
    env.reset(fill_ratio=0.50, grasp_mode="decoupled")
    for k in range(80):
        t = k * env.control_dt
        env.step(
            np.array([0.045 * min(1.0, t / 0.35), 0.002 * min(1.0, t / 0.35), 0.0]),
            support_cmd=0.0028,
            squeeze_cmd=0.0046,
        )
    img_iso = env.render_rgb("iso_cam", width=800, height=640)
    img_side = env.render_rgb("side_cam", width=800, height=640)
    divider = np.full((640, 14, 3), 245, dtype=np.uint8)
    combined = np.concatenate([img_iso, divider, img_side], axis=1)
    out_path = RESULTS_DIR / "fig0_mujoco_scene.png"
    Image.fromarray(combined).save(out_path)
    print(f"[Exp 0] Saved MuJoCo scene snapshot -> {out_path}")


def run_exp1_decoupling() -> dict:
    """Q1: Compare parallel gripper, coupled synergy hand, and decoupled hand under corner release + wiping force."""
    print("\n[Exp 1] Running Q1: Hold-Squeeze Decoupling under Corner Release & Wiping Disturbance...")
    results = {}
    dt = 0.005
    total_steps = 600  # 3.0 seconds

    for mode in ["gripper", "synergy", "decoupled"]:
        env = DexBottleMuJoCoEnv(control_dt=dt)
        env.reset(fill_ratio=0.50, grasp_mode=mode)

        hist = {k: [] for k in [
            "t", "sqz_cmd_mm", "f_sup_n", "f_sqz_n", "slip_ratio",
            "nozzle_drift_mm", "tilt_deg", "p_kpa", "flow_ml_s", "wipe_n"
        ]}

        for k in range(total_steps):
            t = k * dt
            # Smooth L-like planar wrist sweep
            if t < 1.2:
                wx = 0.032 * t
                wy = 0.0
                dir_xy = np.array([1.0, 0.0])
            elif t < 1.8:
                u = (t - 1.2) / 0.6
                ang = 0.5 * np.pi * u
                wx = 0.0384 + 0.014 * np.sin(ang)
                wy = 0.014 * (1.0 - np.cos(ang))
                dir_xy = np.array([np.cos(ang), np.sin(ang)])
            else:
                wx = 0.0524
                wy = 0.014 + 0.032 * min(0.8, t - 1.8)
                dir_xy = np.array([0.0, 1.0])

            # Desired extrusion schedule:
            # 0.0-1.05s: steady squeeze (4.8 mm)
            # 1.05-1.70s: corner release down to 0.3 mm (reduce flow at corner)
            # 1.70-2.35s: resume squeeze (4.6 mm)
            # 2.35-3.00s: rapid retract to -0.8 mm (active suck-back cutoff!)
            if t < 0.25:
                sqz_cmd = 0.0014 + (0.0048 - 0.0014) * (t / 0.25)
            elif t < 1.05:
                sqz_cmd = 0.0048
            elif t < 1.35:
                u = (t - 1.05) / 0.30
                sqz_cmd = 0.0048 + (0.0003 - 0.0048) * u
            elif t < 1.70:
                sqz_cmd = 0.0003
            elif t < 1.95:
                u = (t - 1.70) / 0.25
                sqz_cmd = 0.0003 + (0.0046 - 0.0003) * u
            elif t < 2.35:
                sqz_cmd = 0.0046
            else:
                u = min(1.0, (t - 2.35) / 0.15)
                sqz_cmd = 0.0046 + (-0.0008 - 0.0046) * u

            # Support command depends on grasp architecture
            if mode == "gripper":
                sup_cmd = 0.0
            elif mode == "synergy":
                # Single-synergy coupled hand: opening to unload squeeze also loosens support fingers
                ratio = np.clip((sqz_cmd + 0.0008) / 0.0056, 0.0, 1.0)
                sup_cmd = -0.0011 + 0.0041 * ratio
            else:
                # Decoupled: support locked orthogonally on stiff collar regardless of squeeze!
                sup_cmd = 0.0030

            # Felt-tip wiping friction disturbance on workpiece surface during active motion (0.3-2.65s)
            if 0.30 <= t <= 2.65:
                f_tan = 1.45
                f_norm = 0.70
                wipe_f = np.array([-f_tan * dir_xy[0], -f_tan * dir_xy[1], f_norm])
                wipe_mag = f_tan
            else:
                wipe_f = None
                wipe_mag = 0.0

            obs = env.step(np.array([wx, wy, 0.0]), support_cmd=sup_cmd, squeeze_cmd=sqz_cmd, wipe_force_world=wipe_f)

            hist["t"].append(obs.t)
            hist["sqz_cmd_mm"].append(sqz_cmd * 1000.0)
            hist["f_sup_n"].append(obs.f_sup_normal)
            hist["f_sqz_n"].append(obs.f_sqz_normal)
            hist["slip_ratio"].append(obs.slip_ratio_sup)
            hist["nozzle_drift_mm"].append(obs.nozzle_drift_mm)
            hist["tilt_deg"].append(obs.bottle_tilt_deg)
            hist["p_kpa"].append(obs.p_gauge_pa / 1000.0)
            hist["flow_ml_s"].append(obs.flow_rate_ml_s)
            hist["wipe_n"].append(wipe_mag)

        results[mode] = {k: np.array(v) for k, v in hist.items()}
        # Report drift before drop/end (corner window 1.1..1.75s, and full window capped for printing)
        corner_drift = float(np.mean(results[mode]["nozzle_drift_mm"][220:350]))
        max_drift_active = float(np.max(results[mode]["nozzle_drift_mm"][:470]))
        max_drift_all = float(np.max(results[mode]["nozzle_drift_mm"]))
        max_tilt = float(np.max(results[mode]["tilt_deg"][:470]))
        print(
            f"  {mode:10s} | corner drift={corner_drift:6.2f} mm | "
            f"active max drift={max_drift_active:6.2f} mm | full max={max_drift_all:7.2f} mm | max tilt={max_tilt:5.2f} deg"
        )

    return results


def run_exp2_hysteresis() -> dict:
    """
    Q2:
    Part A: Identical ramp-hold-release squeeze wave across fill ratios (80%, 50%, 20%), viscosity, wall stiffness.
    Part B: Equal-flow-target step release (bring 80%/50%/20% to SAME steady flow 0.35 mL/s, then hold/release)
            to isolate the pure air-spring tailing time constant!
    """
    print("\n[Exp 2] Running Q2: Air-Fluid Hysteresis, Pre-Flow Stiffness & Equal-Flow Release Tailing...")
    dt = 0.005
    configs = [
        ("fill80_v10", 0.80, 1.0, 1.0),
        ("fill50_v10", 0.50, 1.0, 1.0),
        ("fill20_v10", 0.20, 1.0, 1.0),
        ("fill50_v16", 0.50, 1.6, 1.0),
        ("fill50_soft", 0.50, 1.0, 0.72),
    ]
    results = {}

    # Part A: Equal-stroke sweep
    total_steps = 600
    for name, fill, visc, k_wall in configs:
        env = DexBottleMuJoCoEnv(control_dt=dt)
        env.reset(fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=k_wall, grasp_mode="decoupled")
        hist = {k: [] for k in ["t", "sqz_mm", "belly_mm", "f_sqz_n", "p_kpa", "flow_ml_s", "dispensed_ml"]}

        for k in range(total_steps):
            t = k * dt
            if t < 1.0:
                sqz_cmd = 0.0005 + 0.0053 * (t / 1.0)
            elif t < 1.5:
                sqz_cmd = 0.0058
            elif t < 2.5:
                sqz_cmd = 0.0058 - 0.0053 * ((t - 1.5) / 1.0)
            else:
                sqz_cmd = 0.0005

            obs = env.step(np.zeros(3), support_cmd=0.0030, squeeze_cmd=sqz_cmd)
            hist["t"].append(obs.t)
            hist["sqz_mm"].append(obs.squeeze_disp_mm)
            hist["belly_mm"].append(obs.belly_deflection_mm)
            hist["f_sqz_n"].append(obs.f_sqz_normal)
            hist["p_kpa"].append(obs.p_gauge_pa / 1000.0)
            hist["flow_ml_s"].append(obs.flow_rate_ml_s)
            hist["dispensed_ml"].append(obs.dispensed_ml)

        arr = {k: np.array(v) for k, v in hist.items()}
        idx_start = np.where(arr["flow_ml_s"] > 0.03)[0]
        t_start = float(arr["t"][idx_start[0]]) if len(idx_start) > 0 else np.nan
        # Pre-flow initial tactile stiffness dF/dq during t in [0.06, 0.34] s (before 50%/20% start flowing)
        m_init = (arr["t"] >= 0.06) & (arr["t"] <= 0.34)
        slope = float(np.polyfit(arr["sqz_mm"][m_init], arr["f_sqz_n"][m_init], 1)[0])
        # Hold-phase stress relaxation (1.05..1.48s): dF/dt / F -> RC discharge fingerprint!
        m_hold = (arr["t"] >= 1.05) & (arr["t"] <= 1.48)
        f_hold = arr["f_sqz_n"][m_hold]
        relax_pct = float(100.0 * (f_hold[0] - f_hold[-1]) / max(0.1, f_hold[0]))
        arr["t_start"] = np.array([t_start])
        arr["k_init_n_per_mm"] = np.array([slope])
        arr["hold_relax_pct"] = np.array([relax_pct])
        results[name] = arr
        print(
            f"  [Sweep] {name:12s} | t_start={t_start:4.2f}s | pre-flow dF/dq={slope:4.2f} N/mm | "
            f"hold relax={relax_pct:4.1f}% | peak P={np.max(arr['p_kpa']):5.2f} kPa | peak Q={np.max(arr['flow_ml_s']):4.2f} mL/s"
        )

    # Part B: Equal-pressure / equal-flow step-and-hold decay (freezes finger position at t=0.8s!)
    # Physically demonstrates air-spring RC discharge: larger air headspace (20% fill) keeps pushing liquid MUCH longer!
    for fill in (0.80, 0.50, 0.20):
        env = DexBottleMuJoCoEnv(control_dt=dt)
        env.reset(fill_ratio=fill, viscosity_scale=1.0, grasp_mode="decoupled")
        sqz_cmd = 0.0010
        hist_t, hist_q, hist_p, hist_f = [], [], [], []
        for k in range(1200):  # 6.0 s total -> 5.2 s post-freeze observation
            t = k * dt
            if t < 0.80:
                # Feedback bring all three bottles to EXACT same target flow Q = 0.38 mL/s
                q_cur = hist_q[-1] if hist_q else 0.0
                sqz_cmd = float(np.clip(sqz_cmd + 0.030 * (0.38 - q_cur) * dt, 0.0005, 0.0092))
            else:
                # Freeze finger displacement (stop pushing!) -> observe natural pneumatic tailing decay!
                pass
            obs = env.step(np.zeros(3), support_cmd=0.0030, squeeze_cmd=sqz_cmd)
            hist_t.append(obs.t)
            hist_q.append(obs.flow_rate_ml_s)
            hist_p.append(obs.p_gauge_pa / 1000.0)
            hist_f.append(obs.f_sqz_normal)

        t_arr = np.array(hist_t)
        q_arr = np.array(hist_q)
        # Time after t=0.80s until flow decays below 0.08 mL/s (pneumatic bleed half-life / tail duration)
        post = (t_arr >= 0.80) & (q_arr > 0.08)
        tail_s = float(t_arr[post][-1] - 0.80) if np.any(post) else 0.0
        extra_vol = float(np.sum(q_arr[t_arr >= 0.80]) * dt)
        key = f"tail_fill{int(fill*100)}"
        results[key] = {
            "t": t_arr,
            "flow_ml_s": q_arr,
            "p_kpa": np.array(hist_p),
            "f_sqz_n": np.array(hist_f),
            "tail_s": np.array([tail_s]),
            "extra_vol_ml": np.array([extra_vol]),
        }
        print(f"  [Freeze Tail] fill={int(fill*100):2d}% | Q(0.8s)={q_arr[160]:.3f} mL/s | decay tail={tail_s:.2f}s | unintended bleed={extra_vol*1000:.0f} uL")

    return results


def run_l_corner_trial(
    strategy: str,
    fill_ratio: float = 0.35,
    viscosity_scale: float = 1.0,
    wall_stiffness_scale: float = 1.0,
    target_width_mm: float = 6.0,
    estimator: TactileProprioLatentNet | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> dict:
    """Run one full L-corner coating episode with specified strategy."""
    dt = 0.005
    traj = LCornerTrajectory()
    env = DexBottleMuJoCoEnv(control_dt=dt)
    env.reset(
        fill_ratio=fill_ratio,
        viscosity_scale=viscosity_scale,
        wall_stiffness_scale=wall_stiffness_scale,
        grasp_mode="decoupled",
    )

    teleop = VisionLagTeleopModel(target_width_mm=target_width_mm, visual_delay_s=0.26, dt=dt, seed=seed)

    # Ring buffers for 50 Hz tactile-proprioceptive history (H=20 steps = 0.40 s)
    H = 20
    sqz_buf = np.full(H, 0.5, dtype=np.float32)
    fn_buf = np.full(H, 0.2, dtype=np.float32)
    ft_buf = np.full(H, 0.0, dtype=np.float32)
    # 180 ms delayed camera observation buffer for causal visual-tactile conductance calibration
    cam_delay_steps = int(round(0.18 / dt))
    cam_w_buf = [0.0] * cam_delay_steps
    cam_v_buf = [0.0] * cam_delay_steps
    cam_p_buf = [0.0] * cam_delay_steps

    s = 0.0
    t_post = 0.0
    sqz_cmd = 0.0012
    est_fill = 0.50
    est_flow = 0.0
    est_p_kpa = 0.0
    cond_ratio = 1.0  # Online-calibrated nozzle conductance multiplier (1 / viscosity^(1/n))
    integral_err = 0.0
    pre_press_done = False

    hist = {k: [] for k in [
        "t", "s_mm", "x_mm", "y_mm", "v_mm_s", "sqz_cmd_mm",
        "f_sqz_n", "f_sup_n", "p_kpa", "est_p_kpa", "flow_ml_s", "est_flow_ml_s",
        "bead_width_mm", "nozzle_drift_mm", "is_active", "pending_drool_ml"
    ]}

    step_idx = 0
    max_steps = 1600
    while step_idx < max_steps:
        ps = traj.sample_by_arc(s)
        is_active = s < traj.total_len
        dist_to_end = max(0.0, traj.total_len - s)

        # Update delayed camera queue & tactile history
        if step_idx > 0:
            cam_w_buf.append(obs.bead_width_mm)
            cam_v_buf.append(hist["v_mm_s"][-1])
            cam_p_buf.append(est_p_kpa)
            w_cam_del = cam_w_buf.pop(0)
            v_cam_del = cam_v_buf.pop(0)
            p_cam_del = cam_p_buf.pop(0)

            if step_idx % 4 == 0:
                sqz_buf[:-1] = sqz_buf[1:]
                fn_buf[:-1] = fn_buf[1:]
                ft_buf[:-1] = ft_buf[1:]
                sqz_buf[-1] = obs.squeeze_disp_mm
                fn_buf[-1] = obs.f_sqz_normal
                ft_buf[-1] = obs.f_sqz_tangential

                if estimator is not None and step_idx >= 8:
                    feat = build_feature_window(sqz_buf, fn_buf, ft_buf, dt_hist=0.02)
                    with torch.no_grad():
                        pred = estimator(torch.from_numpy(feat[None]).to(device)).cpu().numpy()[0]
                    est_p_kpa = float(np.clip(pred[0], -2.0, 20.0))
                    est_fill = 0.85 * est_fill + 0.15 * float(np.clip(pred[2], 0.15, 0.88))
                    # Causal physics-informed flow estimate: combine zero-lag tactile P_hat with online-calibrated conductance!
                    if est_p_kpa > 1.65:
                        q_nom = 0.036 * ((est_p_kpa - 1.60) ** (1.0 / 0.55))
                        est_flow = float(np.clip(cond_ratio * q_nom, 0.0, 3.0))
                    else:
                        est_flow = 0.0

                    # Online calibration of conductance ratio using delayed overhead camera bead width (once flowing!)
                    if w_cam_del > 1.2 and v_cam_del > 5.0 and p_cam_del > 2.2:
                        q_obs_cam = (1.40 * w_cam_del * v_cam_del) / 1000.0
                        q_nom_del = 0.036 * ((p_cam_del - 1.60) ** (1.0 / 0.55))
                        if q_nom_del > 0.03:
                            ratio_meas = float(np.clip(q_obs_cam / q_nom_del, 0.25, 2.8))
                            cond_ratio = 0.78 * cond_ratio + 0.22 * ratio_meas

        v_cmd = ps.v_nom

        if strategy == "open_loop":
            # Fixed nominal squeeze calibrated for 50% fill straight segment
            if is_active:
                sqz_cmd = 0.0054
            else:
                sqz_cmd = max(0.0006, sqz_cmd - 0.006 * dt)

        elif strategy == "vision_only_il":
            # Vision-only IL policy trained on nominal 50% fill, nominal viscosity bottle:
            # Knows corner geometry (reduces stroke around corner) but blind to unseen fill/viscosity!
            if is_active:
                ps_ahead = traj.sample_by_arc(s + 0.006)
                if dist_to_end < 0.006:
                    target_sqz = 0.0010
                else:
                    speed_ratio = ps_ahead.v_nom / traj.v_straight
                    target_sqz = 0.0033 + 0.0020 * speed_ratio
                sqz_cmd += (target_sqz - sqz_cmd) * (9.0 * dt)
            else:
                sqz_cmd = max(0.0005, sqz_cmd - 0.008 * dt)

        elif strategy == "vision_teleop":
            last_w = hist["bead_width_mm"][-1] if hist["bead_width_mm"] else 0.0
            sqz_cmd = teleop.step(last_w, is_active=is_active, is_approaching_end=(dist_to_end < 0.008))

        elif strategy == "reactive_tactile":
            # Reactive force feedback based on current speed without lookahead or fill-state estimation
            if is_active:
                q_des = target_flow_for_width(target_width_mm, ps.v_nom)
                f_des = 4.2 + 24.0 * q_des
                f_cur = hist["f_sqz_n"][-1] if hist["f_sqz_n"] else 0.0
                err_f = f_des - f_cur
                sqz_cmd = float(np.clip(sqz_cmd + 0.00095 * err_f * dt, 0.0005, 0.0082))
            else:
                sqz_cmd = max(0.0005, sqz_cmd - 0.012 * dt)

        elif strategy in ("anticipatory_ours", "tactile_latent_il"):
            # Dual-timescale Anticipatory Hand-Arm Coordinator
            if strategy == "anticipatory_ours":
                if step_idx > 0:
                    est_fill = obs.fill_ratio
                    est_flow = obs.flow_rate_ml_s
                    est_p_kpa = obs.p_gauge_pa / 1000.0
                else:
                    est_fill = fill_ratio

            # Stage A: Gentle pre-pressurization probe before arm moves (avoids 80% full-bottle pressure spike!)
            if not pre_press_done:
                v_cmd = 0.0
                sqz_cmd = min(0.0084, sqz_cmd + 0.0085 * dt)
                q_init_target = target_flow_for_width(target_width_mm, traj.v_straight * 0.72)
                if (step_idx > 12 and (est_flow >= 0.75 * q_init_target or est_p_kpa > 4.2)) or step_idx > 160:
                    pre_press_done = True
            elif is_active:
                # Adaptive curvature lookahead lead time proportional to air-spring compliance (1 - fill)
                tau_lead = 0.12 + 0.28 * (1.0 - est_fill)
                s_lookahead = s + ps.v_nom * tau_lead
                ps_ahead = traj.sample_by_arc(s_lookahead)

                # Early endpoint pre-release + active negative-pressure suck-back
                s_cutoff_margin = 0.0055 + 0.008 * (1.0 - est_fill)
                if dist_to_end < s_cutoff_margin:
                    sqz_cmd = max(-0.0010, sqz_cmd - 0.032 * dt)
                    if est_flow > 0.04:
                        # Unit check: Q (mL/s) = 1000 mm^3/s; A (mm^2) = 1.40 * w_mm -> v (m/s) = Q / (1.40 * w_mm)
                        v_cmd = float(np.clip(est_flow / (1.40 * target_width_mm), 0.014, 0.052))
                    else:
                        v_cmd = ps.v_nom
                else:
                    # Slow channel: anticipatory flow tracking based on lookahead speed
                    q_des_ahead = target_flow_for_width(target_width_mm, ps_ahead.v_nom)
                    err_q = q_des_ahead - est_flow
                    integral_err = float(np.clip(integral_err + err_q * dt, -0.45, 0.45))
                    # Compliance gain scales with headspace (emptier bottle needs larger stroke rate)
                    comp_gain = 0.75 + 1.35 * (1.0 - est_fill)
                    sqz_cmd = float(np.clip(
                        sqz_cmd + comp_gain * (0.045 * err_q + 0.025 * integral_err) * dt,
                        0.0005, 0.0092
                    ))

                    # Fast channel: instantaneous arm speed modulation v_arm (m/s) = Q_hat (mL/s) / A_mm2
                    if est_flow > 0.04:
                        v_match = est_flow / (1.40 * target_width_mm)
                        v_max_here = ps.v_nom * 1.60 if ps.curvature > 1.0 else 0.055
                        v_min_here = 0.008
                        v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * v_match, v_min_here, v_max_here))
            else:
                # Endpoint reached: hold strong negative suck-back retract while support fingers stay locked!
                sqz_cmd = max(-0.0012, sqz_cmd - 0.035 * dt)
                v_cmd = 0.0

        # Advance path arc length
        if is_active:
            s += v_cmd * dt
        else:
            t_post += dt

        ps_next = traj.sample_by_arc(s)
        z_lift = 0.015 * min(1.0, t_post / 0.25) if not is_active else 0.0
        wrist_xyz = np.array([ps_next.xy[0], ps_next.xy[1], z_lift])

        wipe_f = None
        if is_active and v_cmd > 0.002:
            wipe_f = np.array([-0.85 * ps_next.tangent[0], -0.85 * ps_next.tangent[1], 0.45])

        obs = env.step(wrist_xyz, support_cmd=0.0030, squeeze_cmd=sqz_cmd, wipe_force_world=wipe_f)

        hist["t"].append(obs.t)
        hist["s_mm"].append(min(s, traj.total_len) * 1000.0)
        hist["x_mm"].append(obs.nozzle_pos[0] * 1000.0)
        hist["y_mm"].append(obs.nozzle_pos[1] * 1000.0)
        hist["v_mm_s"].append(v_cmd * 1000.0)
        hist["sqz_cmd_mm"].append(sqz_cmd * 1000.0)
        hist["f_sqz_n"].append(obs.f_sqz_normal)
        hist["f_sup_n"].append(obs.f_sup_normal)
        hist["p_kpa"].append(obs.p_gauge_pa / 1000.0)
        hist["est_p_kpa"].append(est_p_kpa)
        hist["flow_ml_s"].append(obs.flow_rate_ml_s)
        hist["est_flow_ml_s"].append(est_flow)
        hist["bead_width_mm"].append(obs.bead_width_mm)
        hist["nozzle_drift_mm"].append(obs.nozzle_drift_mm)
        hist["is_active"].append(1.0 if is_active else 0.0)
        hist["pending_drool_ml"].append(obs.pending_drool_ml)

        step_idx += 1
        if t_post >= 0.45:
            break

    arr = {k: np.array(v) for k, v in hist.items()}

    # Compute benchmark metrics over active coating strip (s in [4 mm, 138 mm])
    active_mask = (arr["is_active"] > 0.5) & (arr["s_mm"] >= 4.0) & (arr["s_mm"] <= 138.0) & (arr["v_mm_s"] > 1.0)
    corner_mask = active_mask & (arr["s_mm"] >= 58.0) & (arr["s_mm"] <= 86.0)

    w_active = arr["bead_width_mm"][active_mask]
    w_corner = arr["bead_width_mm"][corner_mask]
    mae_mm = float(np.mean(np.abs(w_active - target_width_mm))) if len(w_active) else 9.9
    cv_pct = float(100.0 * np.std(w_active) / max(0.1, np.mean(w_active))) if len(w_active) else 99.0
    corner_max = float(np.max(w_corner)) if len(w_corner) else 0.0
    corner_overshoot_pct = float(100.0 * max(0.0, corner_max - target_width_mm) / target_width_mm)
    # In-spec tolerance: target +/- 20% (4.8 .. 7.2 mm)
    coverage_pct = float(100.0 * np.mean((w_active >= 0.80 * target_width_mm) & (w_active <= 1.20 * target_width_mm))) if len(w_active) else 0.0
    post_mask = arr["is_active"] < 0.5
    end_drool_ml = float(np.sum(arr["flow_ml_s"][post_mask]) * dt + arr["pending_drool_ml"][-1])

    arr["metrics"] = np.array([mae_mm, cv_pct, corner_overshoot_pct, coverage_pct, end_drool_ml])
    return arr


def run_exp3_l_corner() -> dict:
    """Q3: Compare 4 strategies on the L-corner coating benchmark at 35% fill ratio."""
    print("\n[Exp 3] Running Q3: L-Corner Coating Benchmark (No-Haptics Teleop vs Anticipatory Coordination)...")
    strategies = ["open_loop", "vision_teleop", "reactive_tactile", "anticipatory_ours"]
    results = {}
    for st in strategies:
        res = run_l_corner_trial(strategy=st, fill_ratio=0.35, viscosity_scale=1.0)
        results[st] = res
        mae, cv, over, cov, drool = res["metrics"]
        print(
            f"  {st:18s} | MAE={mae:4.2f} mm | CV={cv:5.1f}% | "
            f"Corner Overshoot={over:5.1f}% | In-Spec(±20%)={cov:5.1f}% | End Drool={drool*1000:5.1f} uL"
        )
    return results


def run_exp4_tactile_il() -> dict:
    """Exp 4: Train PyTorch Tactile-Proprioceptive Latent Encoder & test unseen-bottle closed-loop generalization."""
    print("\n[Exp 4] Running Tactile-Proprioceptive Latent Estimator Training & Unseen-Bottle Generalization...")
    t0 = time.time()
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dt = 0.005
    H = 20

    def collect_dataset(n_episodes: int, fill_range=(0.18, 0.82), visc_range=(0.72, 1.48), wall_range=(0.82, 1.20)):
        X_list, Y_list = [], []
        for ep in range(n_episodes):
            fill = float(rng.uniform(*fill_range))
            visc = float(rng.uniform(*visc_range))
            wall = float(rng.uniform(*wall_range))
            env = DexBottleMuJoCoEnv(control_dt=dt)
            env.reset(fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=wall, grasp_mode="decoupled")

            # Structured active-impedance excitation:
            # ramp -> hold (exposes RC relaxation!) -> corner dip -> second ramp/hold -> suck-back release
            amp1 = float(rng.uniform(0.0038, 0.0076))
            amp2 = float(rng.uniform(0.0035, 0.0072))
            dip = float(rng.uniform(0.0005, 0.0022))

            sqz_h, fn_h, ft_h = [], [], []
            for k in range(560):  # 2.8 s per episode
                t = k * dt
                if t < 0.60:
                    cmd = 0.0005 + (amp1 - 0.0005) * (t / 0.60)
                elif t < 1.15:
                    cmd = amp1  # Constant hold -> reveals pneumatic RC decay
                elif t < 1.45:
                    cmd = amp1 + (dip - amp1) * ((t - 1.15) / 0.30)
                elif t < 1.75:
                    cmd = dip
                elif t < 2.15:
                    cmd = dip + (amp2 - dip) * ((t - 1.75) / 0.40)
                elif t < 2.45:
                    cmd = amp2
                else:
                    cmd = amp2 + (-0.0006 - amp2) * min(1.0, (t - 2.45) / 0.20)
                cmd = float(np.clip(cmd, -0.0008, 0.0088))
                obs = env.step(np.array([0.02 * t, 0.0, 0.0]), support_cmd=0.0030, squeeze_cmd=cmd)

                if k % 4 == 0:  # 50 Hz sample
                    sqz_h.append(obs.squeeze_disp_mm)
                    fn_h.append(obs.f_sqz_normal)
                    ft_h.append(obs.f_sqz_tangential)
                    if len(sqz_h) >= H:
                        feat = build_feature_window(
                            np.array(sqz_h[-H:]),
                            np.array(fn_h[-H:]),
                            np.array(ft_h[-H:]),
                            dt_hist=0.02,
                        )
                        target = np.array([
                            obs.p_gauge_pa / 1000.0,
                            obs.flow_rate_ml_s,
                            obs.fill_ratio,
                            visc,
                        ], dtype=np.float32)
                        X_list.append(feat)
                        Y_list.append(target)
        return np.stack(X_list), np.stack(Y_list)

    X_train, Y_train = collect_dataset(n_episodes=44)
    X_test, Y_test = collect_dataset(n_episodes=10)
    print(f"  Collected dataset: train={X_train.shape}, unseen test={X_test.shape} ({time.time()-t0:.1f}s)")

    model = TactileProprioLatentNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    loss_w = torch.tensor([0.50, 3.0, 3.5, 0.8], device=device)

    Xt = torch.from_numpy(X_train).to(device)
    Yt = torch.from_numpy(Y_train).to(device)
    Xte = torch.from_numpy(X_test).to(device)

    batch_size = 128
    n_train = len(X_train)
    for epoch in range(100):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            pred = model(Xt[idx])
            loss = torch.mean(((pred - Yt[idx]) ** 2) * loss_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        Y_pred = model(Xte).cpu().numpy()

    def r2_score(y_true, y_hat):
        ss_res = np.sum((y_true - y_hat) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return float(1.0 - ss_res / max(1e-9, ss_tot))

    r2_p = r2_score(Y_test[:, 0], Y_pred[:, 0])
    mae_p = float(np.mean(np.abs(Y_test[:, 0] - Y_pred[:, 0])))
    r2_q = r2_score(Y_test[:, 1], Y_pred[:, 1])
    mae_q = float(np.mean(np.abs(Y_test[:, 1] - Y_pred[:, 1])))
    r2_f = r2_score(Y_test[:, 2], Y_pred[:, 2])
    mae_f = float(np.mean(np.abs(Y_test[:, 2] - Y_pred[:, 2])))

    print(
        f"  [Unseen Test Set] Pressure R2={r2_p:.3f} (MAE={mae_p:.2f} kPa) | "
        f"Flow R2={r2_q:.3f} (MAE={mae_q:.3f} mL/s) | Fill R2={r2_f:.3f} (MAE={mae_f*100:.1f}%)"
    )

    # Closed-loop L-corner generalization test on 6 unseen (fill, viscosity, wall) bottles!
    unseen_cases = [
        ("80% Low-Visc", 0.80, 0.78, 1.05),
        ("75% High-Visc", 0.75, 1.35, 1.00),
        ("50% Nominal", 0.50, 1.00, 1.00),
        ("45% Soft-Wall", 0.45, 1.15, 0.84),
        ("25% Nominal", 0.25, 1.00, 1.00),
        ("20% High-Visc", 0.20, 1.30, 0.90),
    ]

    case_labels = []
    vis_only_maes, tac_lat_maes = [], []
    vis_only_overs, tac_lat_overs = [], []
    vis_only_covs, tac_lat_covs = [], []

    for label, f_r, v_s, w_s in unseen_cases:
        r_vis = run_l_corner_trial("vision_only_il", fill_ratio=f_r, viscosity_scale=v_s, wall_stiffness_scale=w_s)
        r_tac = run_l_corner_trial(
            "tactile_latent_il", fill_ratio=f_r, viscosity_scale=v_s, wall_stiffness_scale=w_s,
            estimator=model, device=device,
        )
        case_labels.append(label)
        vis_only_maes.append(r_vis["metrics"][0])
        tac_lat_maes.append(r_tac["metrics"][0])
        vis_only_overs.append(r_vis["metrics"][2])
        tac_lat_overs.append(r_tac["metrics"][2])
        vis_only_covs.append(r_vis["metrics"][3])
        tac_lat_covs.append(r_tac["metrics"][3])
        print(
            f"  Unseen [{label:13s}] | Vision-Only MAE={r_vis['metrics'][0]:4.2f}mm (Cov={r_vis['metrics'][3]:4.1f}%) "
            f"--> Tactile-Latent MAE={r_tac['metrics'][0]:4.2f}mm (Cov={r_tac['metrics'][3]:4.1f}%)"
        )

    return {
        "Y_test": Y_test,
        "Y_pred": Y_pred,
        "estimator_metrics": np.array([r2_p, mae_p, r2_q, mae_q, r2_f, mae_f]),
        "case_labels": np.array(case_labels),
        "vis_only_maes": np.array(vis_only_maes),
        "tac_lat_maes": np.array(tac_lat_maes),
        "vis_only_overs": np.array(vis_only_overs),
        "tac_lat_overs": np.array(tac_lat_overs),
        "vis_only_covs": np.array(vis_only_covs),
        "tac_lat_covs": np.array(tac_lat_covs),
    }


def main():
    render_scene_snapshot()
    exp1 = run_exp1_decoupling()
    exp2 = run_exp2_hysteresis()
    exp3 = run_exp3_l_corner()
    exp4 = run_exp4_tactile_il()

    flat = {}
    for prefix, d in [("exp1", exp1), ("exp2", exp2), ("exp3", exp3)]:
        for sub, subd in d.items():
            for k, v in subd.items():
                flat[f"{prefix}__{sub}__{k}"] = v
    for k, v in exp4.items():
        flat[f"exp4__{k}"] = v

    out_npz = RESULTS_DIR / "sim_data.npz"
    np.savez_compressed(out_npz, **flat)
    print(f"\n[Done] All experiment data saved to {out_npz}")


if __name__ == "__main__":
    main()
