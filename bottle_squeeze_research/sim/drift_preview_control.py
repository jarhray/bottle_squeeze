"""
Experiment G3 (Sub-problem 2b): Within-Task / Cross-Workpiece Drift & Adaptive Preview Control.

Scenario:
  One 500 mL bottle sequentially coats 5 L-corner workpieces starting at fill ratios:
    80% -> 65% -> 50% -> 35% -> 20%
  (matching controllers.LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070,
   v_straight=0.042, v_corner=0.015), target bead width = 6.5 mm, w = Q / (1.40 * v)).
  Also evaluates viscosity perturbations (mu = 0.8x and 1.3x) across the same 5-workpiece sequence.

Plant dynamics:
  LumpedFluidBottle (500 mL, A=2.2e-3 m^2, P_yield=1400 Pa, gamma=1.15, flow_coeff=0.045, n=0.55)
  with 30 ms first-order actuation lag on indentation x_act -> x_cmd.

Compares 4 controllers fairly (identical actuation lag, camera delay 260 ms, tactile force noise 0.3 N,
and identical endpoint suck-back retraction):
  1. Reactive PI (no curvature preview)
  2. Fixed-Preview (inverse + RC lead time frozen at alpha=0.50, mu=1.00)
  3. Online Adaptive Preview (Ours): initial P3-FR3 probe + continuous flow-integral alpha_hat +
     RLS viscosity mu_hat update from tactile pressure & 260 ms delayed camera width
  4. Oracle Preview (upper bound with exact true alpha(t), mu, k_w)

Outputs:
  - results/fig_g3_drift_preview.png
  - results/generalized_exp_data.npz (keys prefixed with g3__)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SIM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SIM_DIR.parent
RES_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SIM_DIR))

from controllers import LCornerTrajectory  # noqa: E402
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle  # noqa: E402
import identifiability_probe as g2  # noqa: E402

AREA_M2 = 2.2e-3
KW_BASE = 480.0
TARGET_WIDTH_MM = 6.5
ACT_LAG_TAU_S = 0.030
CAM_DELAY_S = 0.260
DT = 0.01


def _inverse_indent_and_lead(
    q_des: float,
    q_dot_des: float,
    alpha_0: float,
    v_disp_ml: float,
    mu_hat: float,
    p_params: BottleFluidParams,
) -> Tuple[float, float, float]:
    """
    Exact lumped inverse dynamics:
      1) Nozzle inertia lead: Q_ss = Q_des + tau_nozzle * dQ_des/dt
      2) Herschel-Bulkley:    Q_ss -> P_des
      3) Polytropic gas + mass balance:
           V_air_ref0 = V_total * (1 - alpha_0)
           V_head_des = V_air_ref0 * (P_atm / (P_atm + P_des))^(1/gamma)
           dV_wall_des = (V_air_ref0 + v_disp_ml) - V_head_des
           x_ff = dV_wall_des / (2 * A)
    Returns (x_ff_m, p_gauge_des_pa, tau_act_nozzle_s).
    """
    q_ss = max(0.02, float(q_des + p_params.nozzle_inertia_tau_s * q_dot_des))
    dp_kpa = mu_hat * ((q_ss / p_params.flow_coeff) ** p_params.flow_index_n)
    p_gauge_des = p_params.yield_pressure_pa + 1000.0 * dp_kpa
    p_in_des = p_params.p_atm_pa + p_gauge_des

    v_air_ref0 = max(10.0, p_params.total_volume_ml * (1.0 - float(np.clip(alpha_0, 0.08, 0.90))))
    v_head_des = v_air_ref0 * ((p_params.p_atm_pa / p_in_des) ** (1.0 / p_params.polytropic_gamma))
    dv_ml = max(0.0, (v_air_ref0 + max(0.0, v_disp_ml)) - v_head_des)
    x_ff_m = (dv_ml * 1e-6) / (2.0 * AREA_M2)

    # Preview lead time = actuator lag + nozzle inertia (small phase lead; bulk air capacitance
    # is already inverted analytically via v_air_ref0 & v_disp_ml!)
    tau_lead = ACT_LAG_TAU_S + p_params.nozzle_inertia_tau_s
    return float(x_ff_m), float(p_gauge_des), float(tau_lead)


def _build_arc_schedule(traj: LCornerTrajectory, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute s(t), v_nom(t), q_des(t), dq_des/dt along L-corner trajectory."""
    s = 0.0
    s_list, v_list, q_list = [], [], []
    while s <= traj.total_len:
        ps = traj.sample_by_arc(s)
        s_list.append(ps.s)
        v_list.append(ps.v_nom)
        q_list.append(1.40 * TARGET_WIDTH_MM * ps.v_nom)
        s += ps.v_nom * dt
    q_arr = np.array(q_list)
    dq_arr = np.gradient(q_arr, dt)
    return np.array(s_list), np.array(v_list), q_arr, dq_arr


def simulate_workpiece(
    ctrl_name: str,
    alpha_start: float,
    kw_scale_true: float,
    mu_true: float,
    init_est: Tuple[float, float, float],
    rng: np.random.Generator,
) -> dict:
    """Run one L-corner workpiece with 0.25 s pre-pressurization, active coating, and 0.80 s tail check."""
    traj = LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070, v_straight=0.042, v_corner=0.015)
    s_arr, v_arr, q_des_arr, dq_des_arr = _build_arc_schedule(traj, DT)
    n_act = len(s_arr)
    n_pre = 25   # 0.25 s stand-still pre-pressurization at nozzle start
    n_post = 80  # 0.80 s post-lift tail-drool window

    params = BottleFluidParams(
        total_volume_ml=500.0,
        initial_fill_ratio=alpha_start,
        empty_mass_kg=0.052,
        fluid_density_kg_per_l=1.05,
        yield_pressure_pa=1400.0,
        suckback_pressure_pa=250.0,
        viscosity_scale=mu_true,
        flow_coeff=0.045,
        flow_index_n=0.55,
        nozzle_inertia_tau_s=0.055,
        panel_effective_area_m2=AREA_M2,
        wall_stiffness_scale=kw_scale_true,
    )
    bottle = LumpedFluidBottle(params)
    kw_true = KW_BASE * kw_scale_true

    # Estimated parameters for each controller
    if ctrl_name == "oracle":
        a0_hat, kw_scale_hat, mu_hat = alpha_start, kw_scale_true, mu_true
    elif ctrl_name == "fixed_preview":
        a0_hat, kw_scale_hat, mu_hat = 0.50, 1.00, 1.00
    elif ctrl_name == "reactive":
        a0_hat, kw_scale_hat, mu_hat = 0.50, 1.00, 1.00
    elif ctrl_name == "adaptive":
        a0_hat, kw_scale_hat, mu_hat = init_est
    else:
        raise ValueError(ctrl_name)

    v_disp_hat = 0.0
    kw_hat = KW_BASE * kw_scale_hat
    cam_delay_steps = int(round(CAM_DELAY_S / DT))

    x_act = 0.0
    x_cmd = 0.0
    i_err = 0.0
    p_hist = []
    w_hist = []
    v_hist = []

    log_w = []
    log_w_err = []
    log_s = []
    log_q = []
    log_p = []
    log_is_act = []
    drool_ml = 0.0

    # Shared fair feedback gain across all preview controllers
    kp_p = 1.6e-7   # m per Pa pressure trim
    ki_w = 0.00018  # integral on delayed width error -> m

    total_steps = n_pre + n_act + n_post
    for k in range(total_steps):
        if k < n_pre:
            phase = "pre"
            idx_a = 0
            v_cur = 0.0
            q_target_now = q_des_arr[0]
        elif k < n_pre + n_act:
            phase = "active"
            idx_a = k - n_pre
            v_cur = float(v_arr[idx_a])
            q_target_now = float(q_des_arr[idx_a])
        else:
            phase = "post"
            idx_a = n_act - 1
            v_cur = 0.0
            q_target_now = 0.0

        # Noisy tactile force measurement
        f_true = kw_true * max(0.0, x_act) + bottle.p_gauge_pa * AREA_M2
        f_meas = f_true + float(rng.normal(0.0, 0.30))
        p_est_pa = (f_meas - kw_hat * max(0.0, x_act)) / AREA_M2

        # Delayed camera bead width & past pressure for online RLS mu_hat update
        if len(w_hist) > cam_delay_steps:
            w_cam_del = w_hist[-cam_delay_steps]
            v_del = v_hist[-cam_delay_steps]
            p_del = p_hist[-cam_delay_steps]
        else:
            w_cam_del = 0.0
            v_del = 0.0
            p_del = 0.0

        # Online adaptation (adaptive & oracle only)
        if ctrl_name == "adaptive" and phase in ("pre", "active"):
            # 1) Integrate estimated flow to track within-workpiece dispensed volume v_disp_hat
            if p_est_pa > params.yield_pressure_pa:
                eff_dp = (p_est_pa - params.yield_pressure_pa) / 1000.0
                q_est = params.flow_coeff * ((eff_dp / max(0.4, mu_hat)) ** (1.0 / params.flow_index_n))
            else:
                q_est = 0.0
            v_disp_hat += q_est * DT

            # 2) Online RLS-like update for viscosity mu_hat using delayed camera width + delayed tactile P
            if phase == "active" and w_cam_del > 1.0 and v_del > 0.010 and p_del > params.yield_pressure_pa + 300.0:
                q_cam = 1.40 * w_cam_del * v_del
                eff_dp_del = (p_del - params.yield_pressure_pa) / 1000.0
                mu_obs = eff_dp_del / ((max(0.03, q_cam) / params.flow_coeff) ** params.flow_index_n)
                mu_obs = float(np.clip(mu_obs, 0.55, 1.85))
                mu_hat = 0.92 * mu_hat + 0.08 * mu_obs
        elif ctrl_name == "oracle":
            v_disp_hat = bottle.dispensed_total_ml

        # Compute indentation command
        if phase == "post":
            # Identical active negative-pressure suck-back retraction for all controllers
            x_cmd = -0.0022
        elif ctrl_name == "reactive":
            if phase == "pre":
                x_cmd = 0.0022
            else:
                # No preview: target instantaneous pressure for q_target_now + delayed width PI
                _, p_des_now, _ = _inverse_indent_and_lead(q_target_now, 0.0, 0.50, 0.0, 1.00, params)
                err_w = (TARGET_WIDTH_MM - w_cam_del) if w_cam_del > 0.2 else 0.0
                i_err = float(np.clip(i_err + err_w * DT, -3.5, 3.5))
                x_cmd = float(np.clip(x_cmd + 2.5e-7 * (p_des_now - p_est_pa) + 0.00025 * err_w * DT + 0.0001 * i_err * DT, 0.0, 0.011))
        else:
            # Preview feedforward + lead lookahead + pressure & delayed-width trim
            tau_lead = ACT_LAG_TAU_S + params.nozzle_inertia_tau_s
            lead_steps = int(round(tau_lead / DT))
            if phase == "pre":
                q_look = float(q_des_arr[0])
                dq_look = 0.0
            else:
                idx_look = idx_a + lead_steps
                if idx_look < n_act:
                    q_look = float(q_des_arr[idx_look])
                    dq_look = float(dq_des_arr[idx_look])
                else:
                    frac_end = max(0.0, 1.0 - (idx_look - n_act + 1) / max(1, lead_steps))
                    q_look = float(q_des_arr[-1]) * max(0.30, frac_end)
                    dq_look = 0.0

            x_ff, p_des_look, _ = _inverse_indent_and_lead(q_look, dq_look, a0_hat, v_disp_hat, mu_hat, params)

            # Delayed width outer integral trim (shared fair gain across fixed/adaptive/oracle)
            if phase == "active" and w_cam_del > 0.2:
                err_w = TARGET_WIDTH_MM - w_cam_del
                i_err = float(np.clip(i_err + err_w * DT, -4.0, 4.0))

            # Tactile pressure inner trim against p_des_look (identical gain across fixed/adaptive/oracle)
            p_trim = kp_p * (p_des_look - p_est_pa)
            x_cmd = float(np.clip(x_ff + p_trim + ki_w * i_err, 0.0, 0.011))

        # 30 ms actuation lag
        x_act += (DT / ACT_LAG_TAU_S) * (x_cmd - x_act)
        x_phys = max(0.0, x_act)
        res = bottle.step(np.array([x_phys, x_phys, 0.0, 0.0]), DT)

        q_cur = res["flow_rate_ml_s"]
        w_cur = float(np.clip(q_cur / (1.40 * max(v_cur, 0.012)), 0.0, 22.0)) if (phase == "active" and q_cur > 0.015) else 0.0

        p_hist.append(p_est_pa)
        w_hist.append(w_cur)
        v_hist.append(v_cur)

        if phase == "active":
            log_w.append(w_cur)
            log_w_err.append(w_cur - TARGET_WIDTH_MM)
            log_s.append(float(s_arr[idx_a]) * 1000.0)
            log_q.append(q_cur)
            log_p.append(res["p_gauge_pa"] / 1000.0)
            log_is_act.append(1)
        elif phase == "post":
            drool_ml += q_cur * DT

    w_arr = np.array(log_w)
    s_mm = np.array(log_s)
    mae = float(np.mean(np.abs(w_arr - TARGET_WIDTH_MM)))
    in_tol = float(np.mean(np.abs(w_arr - TARGET_WIDTH_MM) <= 0.20 * TARGET_WIDTH_MM) * 100.0)
    # Corner zone: s in [65, 110] mm
    m_corner = (s_mm >= 65.0) & (s_mm <= 110.0)
    corner_overshoot_pct = float(max(0.0, (w_arr[m_corner].max() - TARGET_WIDTH_MM) / TARGET_WIDTH_MM * 100.0))

    return {
        "mae_mm": mae,
        "corner_overshoot_pct": corner_overshoot_pct,
        "pass_rate_pct": in_tol,
        "drool_ul": drool_ml * 1000.0,
        "s_mm": s_mm,
        "w_mm": w_arr,
        "alpha_end": bottle.fill_ratio,
        "a_hat_end": float(np.clip(a0_hat - v_disp_hat / params.total_volume_ml, 0.05, 0.90)),
        "mu_hat_end": mu_hat,
    }


def run_g3() -> dict:
    fills = [0.80, 0.65, 0.50, 0.35, 0.20]
    visc_variants = [1.0, 0.8, 1.3]
    ctrls = ["reactive", "fixed_preview", "adaptive", "oracle"]
    kw_true = 1.35  # unseen bottle wall stiffness (1.35x nominal)

    rng = np.random.default_rng(77)
    all_runs = {}

    for mu_true in visc_variants:
        print(f"\n[G3] Running 5-workpiece drift sequence (mu={mu_true:.1f}x, kw={kw_true:.2f}x)...")
        all_runs[mu_true] = {}
        for ctrl in ctrls:
            # For adaptive: run G2 P2-FR3 probe at the start of Workpiece 1 (alpha=0.80)
            # to identify initial alpha_hat & kw_hat without blasting fluid; mu_hat starts at 1.0
            # (same prior as fixed_preview) and is adapted online via RLS from delayed camera width!
            if ctrl == "adaptive":
                pack, sw = g2._generate_noisy_obs("P2_fr3", (0.80, kw_true, mu_true), rng)
                hat = g2.estimate_theta_mle("P2_fr3", pack, float(sw[0]))
                est_state = (float(hat[0]), float(hat[1]), 1.00)
                print(f"  [Adaptive Init P2-FR3 @80%] true=(0.80, {kw_true:.2f}, {mu_true:.2f}) -> init=({est_state[0]:.3f}, {est_state[1]:.2f}, {est_state[2]:.2f})")
            else:
                est_state = (0.50, 1.00, 1.00)

            seq = []
            for f0 in fills:
                wp = simulate_workpiece(ctrl, f0, kw_true, mu_true, est_state, rng)
                seq.append(wp)
                if ctrl == "adaptive":
                    # Carry adapted estimates (alpha_hat updated across workpieces, or re-weighed)
                    # Add realistic between-workpiece FR3 weighing refresh (sigma_W=0.05 N -> sigma_alpha~0.01)
                    w_m = g2.static_weight_n(f0) + float(rng.normal(0.0, g2.SIGMA_W_FR3_N))
                    a_next = float(np.clip((w_m / 9.81 - 0.052) / (0.500 * 1.05), 0.15, 0.85))
                    # Actually, for next workpiece we set alpha_hat at start of next workpiece via weighing,
                    # while keeping learned mu_hat and kw_hat!
                    est_state = (a_next, est_state[1], wp["mu_hat_end"])

            all_runs[mu_true][ctrl] = seq
            maes = [r["mae_mm"] for r in seq]
            overs = [r["corner_overshoot_pct"] for r in seq]
            passes = [r["pass_rate_pct"] for r in seq]
            print(
                f"  {ctrl:14s} | MAE(80->20%)=[{', '.join(f'{m:.2f}' for m in maes)}] mm (mean {np.mean(maes):.2f}) | "
                f"corner_ov mean={np.mean(overs):.1f}% | pass mean={np.mean(passes):.1f}%"
            )

    return {"fills": fills, "visc_variants": visc_variants, "ctrls": ctrls, "runs": all_runs, "kw_true": kw_true}


def plot_g3(data: dict, out_png: Path):
    fills_pct = [int(f * 100) for f in data["fills"]]
    runs_10 = data["runs"][1.0]
    runs_08 = data["runs"][0.8]
    runs_13 = data["runs"][1.3]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.8), dpi=180, facecolor="white")
    fig.suptitle(
        "同一只 500 mL 软瓶连续涂 5 个工件（余量 80%→20%）的控制效果对比（目标线宽 6.5 mm）",
        fontsize=12.8, fontweight="bold", color="#183B3B", y=0.965,
    )

    styles = {
        "reactive": ("纯反应式触觉 PI (无前瞻)", "#94A3B8", "^:"),
        "fixed_preview": ("固定半瓶参数前瞻 (50%标定锁死)", "#DC2626", "o--"),
        "adaptive": ("初探+在线更新参数前瞻", "#0F766E", "s-"),
        "oracle": ("已知真实参数前瞻 (参考上界)", "#2563EB", "d-."),
    }

    # (a) MAE across 5 workpieces (mu=1.0x)
    ax = axes[0, 0]
    for ck, (lbl, col, mk) in styles.items():
        vals = [r["mae_mm"] for r in runs_10[ck]]
        ax.plot(fills_pct, vals, mk, color=col, lw=2.3, ms=6, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel("工件起始余量 α (%) [第1件 → 第5件]", fontsize=10, fontweight="bold")
    ax.set_ylabel("全段线宽 MAE (mm ↓)", fontsize=10, fontweight="bold")
    ax.set_title("(a) 单瓶连续 5 工件线宽误差变化 (μ=1.0×, k_w=1.35×)", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper left")

    # (b) Corner overshoot across 5 workpieces (mu=1.0x)
    ax = axes[0, 1]
    for ck, (lbl, col, mk) in styles.items():
        vals = [r["corner_overshoot_pct"] for r in runs_10[ck]]
        ax.plot(fills_pct, vals, mk, color=col, lw=2.3, ms=6, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel("工件起始余量 α (%) [第1件 → 第5件]", fontsize=10, fontweight="bold")
    ax.set_ylabel("90° 圆角最大堆料过冲 (% ↓)", fontsize=10, fontweight="bold")
    ax.set_title("(b) 连续漂移下圆角过冲对比", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper left")

    # (c) Bead width profile at 80% (idx=0) and 20% (idx=4)
    ax = axes[1, 0]
    for idx, tag, ls_mod in [(0, "80%满瓶", "-"), (4, "20%残瓶", "--")]:
        r_fix = runs_10["fixed_preview"][idx]
        r_adp = runs_10["adaptive"][idx]
        ax.plot(r_fix["s_mm"], r_fix["w_mm"], ls=ls_mod, color="#DC2626" if idx == 0 else "#F97316",
                lw=1.9, label=f"固定前瞻 @ {tag} (MAE={r_fix['mae_mm']:.2f})")
        ax.plot(r_adp["s_mm"], r_adp["w_mm"], ls=ls_mod, color="#0F766E" if idx == 0 else "#0284C7",
                lw=2.2, label=f"自适应前瞻 @ {tag} (MAE={r_adp['mae_mm']:.2f})")
    ax.axhline(TARGET_WIDTH_MM, color="#1E293B", ls=":", lw=1.3, label="目标线宽 6.5 mm")
    ax.axhspan(TARGET_WIDTH_MM * 0.8, TARGET_WIDTH_MM * 1.2, color="#DCFCE7", alpha=0.35)
    ax.axvspan(70, 101.4, color="#FEF3C7", alpha=0.45)
    ax.text(85.7, 1.0, "90°圆角", ha="center", fontsize=8.5, color="#92400E", fontweight="bold")
    ax.set_xlabel("L 型路径弧长 s (mm)", fontsize=10, fontweight="bold")
    ax.set_ylabel("实际涂布线宽 (mm)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 14.0)
    ax.set_title("(c) 80% 满瓶与 20% 残瓶沿程线宽轨迹对比", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, loc="upper right", ncol=1)

    # (d) Viscosity generalization (mean MAE over 5 workpieces for mu=0.8x, 1.0x, 1.3x)
    ax = axes[1, 1]
    x = np.arange(3)
    w = 0.25
    visc_keys = [0.8, 1.0, 1.3]
    for offset, ck, lbl, col in [
        (-w, "fixed_preview", "固定半瓶参数前瞻", "#DC2626"),
        (0.0, "adaptive", "初探+在线更新前瞻", "#0F766E"),
        (+w, "oracle", "真实参数参考上界", "#2563EB"),
    ]:
        means = [np.mean([r["mae_mm"] for r in data["runs"][vk][ck]]) for vk in visc_keys]
        bars = ax.bar(x + offset, means, w, label=lbl, color=col, alpha=0.90)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.03, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(["低粘 μ=0.8×", "标准 μ=1.0×", "高粘 μ=1.3×"], fontsize=10)
    ax.set_ylabel("5 工件平均线宽 MAE (mm ↓)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max([np.mean([r["mae_mm"] for r in data["runs"][vk]["fixed_preview"]]) for vk in visc_keys]) * 1.25)
    ax.set_title("(d) 跨未知流体粘度 (0.8×~1.3×) 5 工件均值对比", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[G3] Saved figure -> {out_png}")


def save_g3_npz(data: dict, npz_path: Path):
    payload = {}
    if npz_path.exists():
        old = np.load(npz_path, allow_pickle=True)
        for k in old.files:
            if not k.startswith("g3__"):
                payload[k] = old[k]

    payload["g3__fills"] = np.array(data["fills"])
    for mu_val, cdict in data["runs"].items():
        mtag = f"mu{int(round(mu_val * 10))}"
        for ck, seq in cdict.items():
            payload[f"g3__{mtag}__{ck}__mae"] = np.array([r["mae_mm"] for r in seq])
            payload[f"g3__{mtag}__{ck}__overshoot"] = np.array([r["corner_overshoot_pct"] for r in seq])
            payload[f"g3__{mtag}__{ck}__pass"] = np.array([r["pass_rate_pct"] for r in seq])
            payload[f"g3__{mtag}__{ck}__drool"] = np.array([r["drool_ul"] for r in seq])

    np.savez_compressed(npz_path, **payload)
    print(f"[G3] Saved data -> {npz_path}")


def main():
    data = run_g3()
    plot_g3(data, RES_DIR / "fig_g3_drift_preview.png")
    save_g3_npz(data, RES_DIR / "generalized_exp_data.npz")


if __name__ == "__main__":
    main()
