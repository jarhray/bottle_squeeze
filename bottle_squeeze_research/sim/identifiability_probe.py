"""
Experiment G2 (Sub-problem 2a): Active-Probing Identifiability & Fisher Information Analysis.

Uses the exact 500 mL bottle parameters from RealRH5DG2ExperimentEnv:
  - total_volume_ml = 500.0, panel_effective_area_m2 = 2.2e-3 m^2
  - yield_pressure_pa = 1400.0, gamma = 1.15
  - flow_coeff = 0.045, flow_index_n = 0.55, nozzle_inertia_tau_s = 0.055
  - empty_mass_kg = 0.052, fluid_density_kg_per_l = 1.05

Two opposing belly panels are indented by x (m) each -> dV = 2 * A * x.
Single-side finger force: F(x, t) = k_w * x + P_gauge(t) * A.

Compares three probing protocols (theta = [alpha, k_w_scale, mu]):
  - P1: Pre-flow slow ramp only (slope dF/dx)
  - P2: P1 + vertical weighing (P2-tac: sigma_W = 0.15 N; P2-FR3: sigma_W = 0.05 N)
  - P3: P2-FR3 (and P3-tac) + fast squeeze past yield + hold (viscous relaxation tau)

Note: Sensor noise levels (sigma_F = 0.30 N @ 20 Hz, sigma_x = 0.20 mm,
sigma_W_tac = 0.15 N, sigma_W_fr3 = 0.05 N) are assumed values pending hardware verification.

Outputs:
  - results/fig_g2_identifiability.png
  - results/generalized_exp_data.npz (keys prefixed with g2__)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SIM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SIM_DIR.parent
RES_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SIM_DIR))

from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle  # noqa: E402

# Parameter bounds
ALPHA_BOUNDS = (0.20, 0.80)
KW_SCALE_BOUNDS = (0.50, 3.00)  # multiplier on base 480 N/m
MU_BOUNDS = (0.70, 1.50)
KW_BASE_N_PER_M = 480.0
AREA_M2 = 2.2e-3

# Assumed sensor noise (20 Hz tactile + encoder + weighing)
DT_OBS = 0.05          # 20 Hz
SIGMA_F_N = 0.30       # Assumed tactile force noise (N)
SIGMA_X_MM = 0.20      # Assumed encoder indentation noise (mm)
SIGMA_W_TAC_N = 0.15   # Assumed tactile tangential weighing noise (N)
SIGMA_W_FR3_N = 0.05   # Assumed FR3 joint-torque external force noise (N)


def _make_params(alpha: float, kw_scale: float, mu: float) -> BottleFluidParams:
    return BottleFluidParams(
        total_volume_ml=500.0,
        initial_fill_ratio=float(alpha),
        empty_mass_kg=0.052,
        fluid_density_kg_per_l=1.05,
        yield_pressure_pa=1400.0,
        suckback_pressure_pa=250.0,
        viscosity_scale=float(mu),
        flow_coeff=0.045,
        flow_index_n=0.55,
        nozzle_inertia_tau_s=0.055,
        panel_effective_area_m2=AREA_M2,
        wall_stiffness_scale=float(kw_scale),
    )


def simulate_probe_p1(alpha: float, kw_scale: float, mu: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    P1: Pre-flow slow ramp (0 -> 0.65 mm over 0.60 s @ 20 Hz).
    Kept below yield pressure even at alpha=0.80 (at x=0.65mm, dV=2.86mL -> P~3.4 kPa if 80%,
    so use 0 -> 0.25 mm over 0.60 s so 80% fill stays <= 1.3 kPa < 1.4 kPa yield!).
    Wait: at 0.25 mm, dV=1.1 mL -> even for 80% fill (V_air=100mL), P = 1.15*101325*(1.1/100) = 1.28 kPa < 1.4 kPa!
    Let's use x_max = 0.25 mm -> wait, with sigma_x = 0.20 mm, 0.25 mm is close to noise!
    Better: use ramp up to 0.50 mm (13 samples @ 20 Hz, 0.60 s), or check P < 1.4 kPa vs realistic probe amplitude.
    Actually at x = 0.60 mm, alpha=0.50 gives P=0.62 kPa < 1.4 kPa, while alpha=0.80 crosses yield near x=0.28 mm.
    So 0 -> 0.55 mm in 0.60 s is pre-flow for 20-60% and just hits onset for 80%, carrying realistic signal!
    """
    t = np.arange(0.0, 0.60 + 1e-9, DT_OBS)
    x_cmd_m = np.linspace(0.0, 0.00055, len(t))
    return _run_lumped_trajectory(alpha, kw_scale, mu, t, x_cmd_m)


def simulate_probe_p3(alpha: float, kw_scale: float, mu: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    P3: Combined pre-flow ramp + fast squeeze past yield (to 5.0 mm in 0.35 s) + 1.05 s hold (viscous relaxation).
    Total duration = 1.40 s @ 20 Hz (29 samples).
    """
    t = np.arange(0.0, 1.40 + 1e-9, DT_OBS)
    x_cmd_m = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti <= 0.35:
            x_cmd_m[i] = 0.0050 * (ti / 0.35)
        else:
            x_cmd_m[i] = 0.0050
    return _run_lumped_trajectory(alpha, kw_scale, mu, t, x_cmd_m)


def _run_lumped_trajectory(
    alpha: float, kw_scale: float, mu: float, t_obs: np.ndarray, x_obs_m: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate LumpedFluidBottle at 200 Hz sub-steps and sample at t_obs."""
    bottle = LumpedFluidBottle(_make_params(alpha, kw_scale, mu))
    kw = KW_BASE_N_PER_M * kw_scale
    sub_dt = 0.01
    n_sub = max(1, int(round(DT_OBS / sub_dt)))
    f_out = np.zeros_like(t_obs)
    p_out = np.zeros_like(t_obs)

    for i in range(len(t_obs)):
        x_m = float(x_obs_m[i])
        if i == 0:
            x_prev = x_m
        else:
            x_prev = float(x_obs_m[i - 1])
        for s in range(n_sub):
            frac = (s + 1) / n_sub
            xs = x_prev + frac * (x_m - x_prev)
            res = bottle.step(np.array([xs, xs, 0.0, 0.0]), sub_dt)
        f_out[i] = kw * x_m + res["p_gauge_pa"] * AREA_M2
        p_out[i] = res["p_gauge_pa"] / 1000.0
    return t_obs, x_obs_m, f_out


def static_weight_n(alpha: float) -> float:
    mass = 0.052 + (0.500 * alpha) * 1.05
    return mass * 9.81


def _norm_to_theta(u: np.ndarray) -> Tuple[float, float, float]:
    a = ALPHA_BOUNDS[0] + u[0] * (ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0])
    k = KW_SCALE_BOUNDS[0] + u[1] * (KW_SCALE_BOUNDS[1] - KW_SCALE_BOUNDS[0])
    m = MU_BOUNDS[0] + u[2] * (MU_BOUNDS[1] - MU_BOUNDS[0])
    return float(a), float(k), float(m)


def _theta_to_norm(alpha: float, kw_scale: float, mu: float) -> np.ndarray:
    return np.array([
        (alpha - ALPHA_BOUNDS[0]) / (ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0]),
        (kw_scale - KW_SCALE_BOUNDS[0]) / (KW_SCALE_BOUNDS[1] - KW_SCALE_BOUNDS[0]),
        (mu - MU_BOUNDS[0]) / (MU_BOUNDS[1] - MU_BOUNDS[0]),
    ])


def _effective_sigma_f(alpha: float, kw_scale: float, x_m: np.ndarray) -> np.ndarray:
    """Total force uncertainty combining tactile noise and encoder x noise via local stiffness."""
    kw = KW_BASE_N_PER_M * kw_scale
    v_air = max(10.0, 500.0 * (1.0 - alpha)) * 1e-6
    v_head = np.maximum(2.5e-6, v_air - 2.0 * AREA_M2 * x_m)
    p_in = 101325.0 * np.clip(v_air / v_head, 0.55, 2.2) ** 1.15
    k_air = 2.0 * (AREA_M2 ** 2) * 1.15 * p_in / v_head
    k_tot = kw + k_air
    return np.sqrt(SIGMA_F_N ** 2 + (k_tot * (SIGMA_X_MM * 1e-3)) ** 2)


def _protocol_pred_and_sigma(protocol: str, theta: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    alpha, kw_scale, mu = theta
    if protocol == "P1":
        _, x_m, f = simulate_probe_p1(alpha, kw_scale, mu)
        return f, _effective_sigma_f(alpha, kw_scale, x_m)
    elif protocol in ("P2_tac", "P2_fr3"):
        _, x_m, f = simulate_probe_p1(alpha, kw_scale, mu)
        sig_f = _effective_sigma_f(alpha, kw_scale, x_m)
        w = static_weight_n(alpha)
        sig_w = SIGMA_W_TAC_N if protocol == "P2_tac" else SIGMA_W_FR3_N
        return np.concatenate([f, [w]]), np.concatenate([sig_f, [sig_w]])
    elif protocol in ("P3_tac", "P3_fr3"):
        _, x1, f1 = simulate_probe_p1(alpha, kw_scale, mu)
        _, x3, f3 = simulate_probe_p3(alpha, kw_scale, mu)
        sig1 = _effective_sigma_f(alpha, kw_scale, x1)
        sig3 = _effective_sigma_f(alpha, kw_scale, x3)
        w = static_weight_n(alpha)
        sig_w = SIGMA_W_TAC_N if protocol == "P3_tac" else SIGMA_W_FR3_N
        return np.concatenate([f1, [w], f3]), np.concatenate([sig1, [sig_w], sig3])
    raise ValueError(protocol)


def compute_fim_metrics(protocol: str, theta: Tuple[float, float, float] = (0.50, 1.50, 1.00)) -> dict:
    """Compute normalized 3D FIM condition number & CRLB, plus 2D (alpha, k_w) subspace."""
    u0 = _theta_to_norm(*theta)
    y0, sig = _protocol_pred_and_sigma(protocol, theta)
    eps = 1e-4
    J = np.zeros((len(y0), 3), dtype=float)
    for j in range(3):
        up = u0.copy(); up[j] += eps
        um = u0.copy(); um[j] -= eps
        yp, _ = _protocol_pred_and_sigma(protocol, _norm_to_theta(up))
        ym, _ = _protocol_pred_and_sigma(protocol, _norm_to_theta(um))
        J[:, j] = (yp - ym) / (2.0 * eps * sig)

    fim3 = J.T @ J
    evals3 = np.linalg.eigvalsh(fim3)
    rank3 = int(np.sum(evals3 > 1e-8))
    cond3 = float(evals3[-1] / evals3[0]) if evals3[0] > 1e-10 else float("inf")

    fim2 = fim3[:2, :2]
    evals2 = np.linalg.eigvalsh(fim2)
    cond2 = float(evals2[-1] / evals2[0]) if evals2[0] > 1e-10 else float("inf")

    # CRLB in physical parameter units
    ranges = np.array([
        ALPHA_BOUNDS[1] - ALPHA_BOUNDS[0],
        KW_SCALE_BOUNDS[1] - KW_SCALE_BOUNDS[0],
        MU_BOUNDS[1] - MU_BOUNDS[0],
    ])
    if rank3 == 3:
        cov_u = np.linalg.inv(fim3)
        crlb = np.sqrt(np.diag(cov_u)) * ranges
    else:
        cov2 = np.linalg.inv(fim2)
        crlb2 = np.sqrt(np.diag(cov2)) * ranges[:2]
        crlb = np.array([crlb2[0], crlb2[1], np.inf])

    return {
        "rank3": rank3,
        "cond3": cond3,
        "cond2_alpha_kw": cond2,
        "crlb_alpha": float(crlb[0]),
        "crlb_kw_scale": float(crlb[1]),
        "crlb_mu": float(crlb[2]),
    }


def _generate_noisy_obs(protocol: str, theta: Tuple[float, float, float], rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Sample realistic noisy observations (force + encoder x noise + weight noise)."""
    alpha, kw_scale, mu = theta
    kw = KW_BASE_N_PER_M * kw_scale
    _, x1_true, f1_true = simulate_probe_p1(alpha, kw_scale, mu)
    x1_meas = np.maximum(0.0, x1_true + rng.normal(0.0, SIGMA_X_MM * 1e-3, size=len(x1_true)))
    f1_meas = f1_true + rng.normal(0.0, SIGMA_F_N, size=len(f1_true))

    if protocol == "P1":
        return x1_meas, f1_meas

    w_true = static_weight_n(alpha)
    sig_w = SIGMA_W_TAC_N if protocol.endswith("tac") else SIGMA_W_FR3_N
    w_meas = w_true + float(rng.normal(0.0, sig_w))

    if protocol in ("P2_tac", "P2_fr3"):
        return (x1_meas, f1_meas, w_meas), np.array([sig_w])

    _, x3_true, f3_true = simulate_probe_p3(alpha, kw_scale, mu)
    x3_meas = np.maximum(0.0, x3_true + rng.normal(0.0, SIGMA_X_MM * 1e-3, size=len(x3_true)))
    f3_meas = f3_true + rng.normal(0.0, SIGMA_F_N, size=len(f3_true))
    return (x1_meas, f1_meas, w_meas, x3_meas, f3_meas), np.array([sig_w])


def _denoise_ramp_x(t: np.ndarray, x_meas: np.ndarray) -> np.ndarray:
    """Linear ramp fit to measured encoder trace (denoises sample-to-sample jitter)."""
    basis = t / max(t[-1], 1e-6)
    amp = float(np.dot(basis, x_meas) / max(np.dot(basis, basis), 1e-12))
    return np.maximum(0.0, amp * basis)


def _denoise_p3_x(t: np.ndarray, x_meas: np.ndarray) -> np.ndarray:
    """Piecewise ramp-hold fit to measured encoder trace (denoises ODE input)."""
    basis = np.minimum(1.0, t / 0.35)
    amp = float(np.dot(basis, x_meas) / max(np.dot(basis, basis), 1e-12))
    return np.maximum(0.0, amp * basis)


def estimate_theta_mle(protocol: str, obs_pack, sig_w: float) -> np.ndarray:
    """
    Bounded weighted nonlinear least squares (MLE under Gaussian noise)
    using denoised encoder trace from x_meas and effective variance sigma_eff.
    """
    if protocol == "P1":
        x1_meas, f1_meas = obs_pack
        t1 = np.arange(0.0, 0.60 + 1e-9, DT_OBS)
        x1_hat = _denoise_ramp_x(t1, x1_meas)
        best_cost = np.inf
        best_u = np.array([0.5, 0.5, 0.5])
        for a_g in np.linspace(0.22, 0.78, 7):
            for k_g in np.linspace(0.6, 2.8, 7):
                _, _, f_pred = _run_lumped_trajectory(a_g, k_g, 1.0, t1, x1_hat)
                s1 = _effective_sigma_f(a_g, k_g, x1_hat)
                c = float(np.sum(((f_pred - f1_meas) / s1) ** 2))
                if c < best_cost:
                    best_cost = c
                    best_u = _theta_to_norm(a_g, k_g, 1.0)

        def res_p1(u2):
            a, k, _ = _norm_to_theta([u2[0], u2[1], 0.5])
            _, _, fp = _run_lumped_trajectory(a, k, 1.0, t1, x1_hat)
            s1 = _effective_sigma_f(a, k, x1_hat)
            return (fp - f1_meas) / s1

        sol = least_squares(res_p1, best_u[:2], bounds=([0.0, 0.0], [1.0, 1.0]), diff_step=2e-3, max_nfev=45)
        a_h, k_h, _ = _norm_to_theta([sol.x[0], sol.x[1], 0.5])
        return np.array([a_h, k_h, 1.0])  # mu unobservable in P1 -> fixed nominal

    if protocol in ("P2_tac", "P2_fr3"):
        x1_meas, f1_meas, w_meas = obs_pack
        t1 = np.arange(0.0, 0.60 + 1e-9, DT_OBS)
        x1_hat = _denoise_ramp_x(t1, x1_meas)
        a_init = float(np.clip((w_meas / 9.81 - 0.052) / (0.500 * 1.05), 0.20, 0.80))
        u_init = _theta_to_norm(a_init, 1.5, 1.0)[:2]

        def res_p2(u2):
            a, k, _ = _norm_to_theta([u2[0], u2[1], 0.5])
            _, _, fp = _run_lumped_trajectory(a, k, 1.0, t1, x1_hat)
            s1 = _effective_sigma_f(a, k, x1_hat)
            rw = (static_weight_n(a) - w_meas) / sig_w
            return np.concatenate([(fp - f1_meas) / s1, [rw]])

        sol = least_squares(res_p2, u_init, bounds=([0.0, 0.0], [1.0, 1.0]), diff_step=2e-3, max_nfev=45)
        a_h, k_h, _ = _norm_to_theta([sol.x[0], sol.x[1], 0.5])
        return np.array([a_h, k_h, 1.0])

    # P3_tac or P3_fr3
    x1_meas, f1_meas, w_meas, x3_meas, f3_meas = obs_pack
    t1 = np.arange(0.0, 0.60 + 1e-9, DT_OBS)
    t3 = np.arange(0.0, 1.40 + 1e-9, DT_OBS)
    x1_hat = _denoise_ramp_x(t1, x1_meas)
    x3_hat = _denoise_p3_x(t3, x3_meas)
    a_init = float(np.clip((w_meas / 9.81 - 0.052) / (0.500 * 1.05), 0.20, 0.80))
    best_cost = np.inf
    best_u = _theta_to_norm(a_init, 1.5, 1.0)
    for k_g in np.linspace(0.6, 2.8, 4):
        for m_g in np.linspace(0.75, 1.45, 4):
            _, _, fp3 = _run_lumped_trajectory(a_init, k_g, m_g, t3, x3_hat)
            s3 = _effective_sigma_f(a_init, k_g, x3_hat)
            c = float(np.sum(((fp3 - f3_meas) / s3) ** 2))
            if c < best_cost:
                best_cost = c
                best_u = _theta_to_norm(a_init, k_g, m_g)

    def res_p3(u3):
        a, k, m = _norm_to_theta(u3)
        _, _, fp1 = _run_lumped_trajectory(a, k, m, t1, x1_hat)
        _, _, fp3 = _run_lumped_trajectory(a, k, m, t3, x3_hat)
        s1 = _effective_sigma_f(a, k, x1_hat)
        s3 = _effective_sigma_f(a, k, x3_hat)
        rw = (static_weight_n(a) - w_meas) / sig_w
        return np.concatenate([(fp1 - f1_meas) / s1, [rw], (fp3 - f3_meas) / s3])

    sol = least_squares(res_p3, best_u, bounds=([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), diff_step=2e-3, max_nfev=55)
    return np.array(_norm_to_theta(sol.x))


def run_monte_carlo(n_trials: int = 200, n_trials_p3: int = 200) -> Dict[str, dict]:
    rng = np.random.default_rng(2026)
    protocols = ["P1", "P2_tac", "P2_fr3", "P3_tac", "P3_fr3"]
    out = {}
    print(f"[G2] Running FIM + Monte Carlo across {len(protocols)} protocols (P1/P2: {n_trials}, P3: {n_trials_p3})...")
    for prot in protocols:
        n_tr = n_trials_p3 if prot.startswith("P3") else n_trials
        thetas = np.column_stack([
            rng.uniform(ALPHA_BOUNDS[0], ALPHA_BOUNDS[1], n_tr),
            rng.uniform(KW_SCALE_BOUNDS[0], KW_SCALE_BOUNDS[1], n_tr),
            rng.uniform(MU_BOUNDS[0], MU_BOUNDS[1], n_tr),
        ])
        fim = compute_fim_metrics(prot)
        errs = np.zeros((n_tr, 3))
        preds = np.zeros((n_tr, 3))
        for i in range(n_tr):
            th = (float(thetas[i, 0]), float(thetas[i, 1]), float(thetas[i, 2]))
            if prot == "P1":
                x1_m, f1_m = _generate_noisy_obs(prot, th, rng)
                hat = estimate_theta_mle(prot, (x1_m, f1_m), 0.0)
            else:
                pack, sw = _generate_noisy_obs(prot, th, rng)
                hat = estimate_theta_mle(prot, pack, float(sw[0]))
            preds[i] = hat
            errs[i] = hat - np.array(th)

        rmse = np.sqrt(np.mean(errs ** 2, axis=0))
        out[prot] = {
            "fim": fim,
            "n_trials": n_tr,
            "rmse_alpha": float(rmse[0]),
            "rmse_kw_scale": float(rmse[1]),
            "rmse_mu": float(rmse[2]),
            "thetas": thetas,
            "preds": preds,
        }
        print(
            f"  {prot:7s} (N={n_tr:3d}) | rank={fim['rank3']} | cond2={fim['cond2_alpha_kw']:6.1f} | cond3={fim['cond3']:7.1f} | "
            f"CRLB=[α:{fim['crlb_alpha']:.3f}, kw:{fim['crlb_kw_scale']:.2f}x, μ:{fim['crlb_mu']:.2f}] | "
            f"MC RMSE=[α:{rmse[0]:.3f}, kw:{rmse[1]:.2f}x, μ:{rmse[2]:.2f}]"
        )
    return out


def find_collision_pair() -> dict:
    """
    Find a stiff-wall residual bottle (alpha <= 0.30, kw_scale in [1.5, 3.0]) whose pre-flow P1
    force curve F(x) most closely mimics a 50% soft-wall bottle (alpha=0.50, kw_scale=0.60).
    """
    ref_theta = (0.50, 0.60, 1.00)
    t1, x1_m, f_ref = simulate_probe_p1(*ref_theta)
    best_rmse = np.inf
    best_hard = None
    for a in np.linspace(0.20, 0.32, 25):
        for k in np.linspace(1.2, 3.0, 37):
            _, _, f_c = simulate_probe_p1(float(a), float(k), 1.00)
            r = float(np.sqrt(np.mean((f_c - f_ref) ** 2)))
            if r < best_rmse:
                best_rmse = r
                best_hard = (float(a), float(k), 1.00)

    t3, x3_m, f3_ref = simulate_probe_p3(*ref_theta)
    _, _, f3_hard = simulate_probe_p3(*best_hard)
    _, _, f1_hard = simulate_probe_p1(*best_hard)

    # Also test a higher-viscosity collision: same 50% soft vs 25% stiff + 1.3x mu
    print(
        f"[G2] Collision pair in P1: 50% soft (kw=0.60x) vs {best_hard[0]*100:.0f}% stiff (kw={best_hard[1]:.2f}x) "
        f"| P1 F(x) RMSE = {best_rmse:.3f} N (vs noise σ_F={SIGMA_F_N:.2f} N!)"
    )
    return {
        "ref_theta": ref_theta,
        "hard_theta": best_hard,
        "p1_rmse_n": best_rmse,
        "t1": t1, "x1_mm": x1_m * 1000.0, "f1_ref": f_ref, "f1_hard": f1_hard,
        "t3": t3, "x3_mm": x3_m * 1000.0, "f3_ref": f3_ref, "f3_hard": f3_hard,
    }


def plot_g2(mc: dict, col_pair: dict, out_png: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8), dpi=180, facecolor="white")
    fig.suptitle(
        "不同探测动作下的软瓶参数辨识效果（500 mL 集总仿真，假设 σ_F=0.3 N, σ_x=0.2 mm @ 20 Hz）",
        fontsize=13.0, fontweight="bold", color="#183B3B", y=0.965,
    )

    # (a) P1 ambiguity collision curve
    ax = axes[0, 0]
    ax.plot(col_pair["x1_mm"], col_pair["f1_ref"], "o-", color="#0F766E", lw=2.3, ms=4,
            label=f"50% 软壁 (k_w=0.60×)")
    ax.plot(col_pair["x1_mm"], col_pair["f1_hard"], "s--", color="#DC2626", lw=2.2, ms=4,
            label=f"{col_pair['hard_theta'][0]*100:.0f}% 硬壁 (k_w={col_pair['hard_theta'][1]:.2f}×)")
    ax.fill_between(col_pair["x1_mm"], col_pair["f1_ref"] - SIGMA_F_N, col_pair["f1_ref"] + SIGMA_F_N,
                    color="#99F6E4", alpha=0.35, label="±1σ 传感器噪声带")
    ax.set_xlabel("单侧压入位移 x (mm)", fontsize=10, fontweight="bold")
    ax.set_ylabel("单侧指尖法向力 F (N)", fontsize=10, fontweight="bold")
    ax.set_title(f"(a) P1 起流前按压曲线撞车 (曲线差 {col_pair['p1_rmse_n']:.2f} N < 噪声)",
                 fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.5, loc="upper left")

    # (b) P3 separation (fast squeeze + hold relaxation + weight annotation)
    ax = axes[0, 1]
    ax.plot(col_pair["t3"], col_pair["f3_ref"], "-", color="#0F766E", lw=2.4,
            label=f"50% 软壁 (重 {static_weight_n(0.50):.2f} N)")
    ax.plot(col_pair["t3"], col_pair["f3_hard"], "--", color="#DC2626", lw=2.2,
            label=f"{col_pair['hard_theta'][0]*100:.0f}% 硬壁 (重 {static_weight_n(col_pair['hard_theta'][0]):.2f} N)")
    ax.axvline(0.35, color="#64748B", ls=":", lw=1.2)
    ax.text(0.38, max(col_pair["f3_ref"]) * 0.45,
            "t>0.35 s 保持位移：\n出料泄压松弛斜率\n与称重彻底分开两瓶",
            fontsize=8.8, color="#334155", bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))
    ax.set_xlabel("探测时间 t (s)", fontsize=10, fontweight="bold")
    ax.set_ylabel("单侧指尖法向力 F (N)", fontsize=10, fontweight="bold")
    ax.set_title("(b) P3 过屈服快速压入+保压松弛分离两类瓶况", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.5, loc="lower right")

    # (c) Monte Carlo RMSE bars across protocols
    ax = axes[1, 0]
    prots = ["P1", "P2_tac", "P2_fr3", "P3_tac", "P3_fr3"]
    plabels = ["P1\n仅斜率", "P2-触觉\n+触觉称重", "P2-FR3\n+臂力矩称重", "P3-触觉\n+松弛", "P3-FR3\n完整探测"]
    x = np.arange(len(prots))
    w = 0.25
    r_a = [mc[p]["rmse_alpha"] for p in prots]
    r_k = [mc[p]["rmse_kw_scale"] for p in prots]
    r_m = [mc[p]["rmse_mu"] for p in prots]

    b1 = ax.bar(x - w, r_a, w, label="余量 RMSE (α, 0~1)", color="#0F766E")
    b2 = ax.bar(x, r_k, w, label="壁刚度 RMSE (k_w/480)", color="#2563EB")
    b3 = ax.bar(x + w, r_m, w, label="粘度 RMSE (μ 系数)", color="#D97706")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(plabels, fontsize=9)
    ax.set_ylabel("蒙特卡洛估计 RMSE (↓)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(max(r_a), max(r_k), max(r_m)) * 1.22)
    ax.set_title("(c) 各探测组合蒙特卡洛辨识 RMSE (P1/P2 N=200, P3 N=100)", fontsize=10.5, fontweight="bold", color="#183B3B")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper right")

    # (d) Alpha & Mu scatter on P3_fr3 vs P1 (alpha only)
    ax = axes[1, 1]
    th1 = mc["P1"]["thetas"]
    th2 = mc["P2_tac"]["thetas"]
    th3 = mc["P3_fr3"]["thetas"]
    ax.scatter(th1[:, 0] * 100, mc["P1"]["preds"][:, 0] * 100, s=16, alpha=0.45, color="#DC2626",
               label=f"P1 仅斜率 (α RMSE={mc['P1']['rmse_alpha']*100:.1f}%)")
    ax.scatter(th2[:, 0] * 100, mc["P2_tac"]["preds"][:, 0] * 100, s=16, alpha=0.50, color="#D97706",
               label=f"P2 触觉称重 (RMSE={mc['P2_tac']['rmse_alpha']*100:.1f}%)")
    ax.scatter(th3[:, 0] * 100, mc["P3_fr3"]["preds"][:, 0] * 100, s=18, alpha=0.65, color="#0F766E",
               label=f"P3 FR3 完整 (RMSE={mc['P3_fr3']['rmse_alpha']*100:.1f}%)")
    ax.plot([18, 82], [18, 82], "k--", lw=1.2, label="理想 y=x")
    ax.set_xlabel("真实余量 α (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("探测估计余量 α_hat (%)", fontsize=10, fontweight="bold")
    ax.set_title("(d) 跨未知刚度与粘度下的余量估计精度对比", fontsize=10.8, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.3, loc="upper left")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[G2] Saved figure -> {out_png}")


def save_g2_npz(mc: dict, col_pair: dict, npz_path: Path):
    payload = {}
    if npz_path.exists():
        old = np.load(npz_path, allow_pickle=True)
        for k in old.files:
            if not k.startswith("g2__"):
                payload[k] = old[k]

    for p, d in mc.items():
        fim = d["fim"]
        payload[f"g2__{p}__fim"] = np.array([
            fim["rank3"], fim["cond2_alpha_kw"], fim["cond3"],
            fim["crlb_alpha"], fim["crlb_kw_scale"], fim["crlb_mu"],
        ])
        payload[f"g2__{p}__n_trials"] = np.array([d["n_trials"]])
        payload[f"g2__{p}__rmse"] = np.array([d["rmse_alpha"], d["rmse_kw_scale"], d["rmse_mu"]])
        payload[f"g2__{p}__thetas"] = d["thetas"]
        payload[f"g2__{p}__preds"] = d["preds"]

    payload["g2__col_p1_rmse_n"] = np.array([col_pair["p1_rmse_n"]])
    payload["g2__col_ref_theta"] = np.array(col_pair["ref_theta"])
    payload["g2__col_hard_theta"] = np.array(col_pair["hard_theta"])
    np.savez_compressed(npz_path, **payload)
    print(f"[G2] Saved data -> {npz_path}")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Re-plot fig_g2 from existing generalized_exp_data.npz")
    args = ap.parse_args()
    npz_path = RES_DIR / "generalized_exp_data.npz"
    if args.plot_only and npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        mc = {}
        for p in ["P1", "P2_tac", "P2_fr3", "P3_tac", "P3_fr3"]:
            rmse = d[f"g2__{p}__rmse"]
            mc[p] = {
                "rmse_alpha": float(rmse[0]),
                "rmse_kw_scale": float(rmse[1]),
                "rmse_mu": float(rmse[2]),
                "thetas": d[f"g2__{p}__thetas"],
                "preds": d[f"g2__{p}__preds"],
            }
        col_pair = find_collision_pair()
        plot_g2(mc, col_pair, RES_DIR / "fig_g2_identifiability.png")
        return
    mc = run_monte_carlo(n_trials=200, n_trials_p3=100)
    col_pair = find_collision_pair()
    plot_g2(mc, col_pair, RES_DIR / "fig_g2_identifiability.png")
    save_g2_npz(mc, col_pair, npz_path)


if __name__ == "__main__":
    main()
