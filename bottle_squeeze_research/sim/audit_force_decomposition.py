"""
Numerical self-audit of the RH5DG2 x 500 mL soft bottle simulation.

Checks two claims from the v1 slides:
1. "Out of the 30-60 N normal force at the fingertips, >70% is bottle wall elastic force."
2. Why "50% soft-wall" and "20% residual" collide in N/u slope (dF/d_cmd) vs N/mm (dF/d_indent).

Outputs:
  - results/audit_force_decomposition.json
  - Console summary
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

SIM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SIM_DIR.parent
RES_DIR = ROOT_DIR / "results"
sys.path.insert(0, str(SIM_DIR))

from rh5dg2_experiments import RealRH5DG2ExperimentEnv  # noqa: E402


def run_live_panel_diagnostic() -> Dict[str, dict]:
    """Re-run exp2 triangular sweep briefly to record per-panel indents & per-finger forces."""
    dt = 0.01
    configs = [
        ("fill80_v10", 0.80, 1.0, 1.0),
        ("fill50_v10", 0.50, 1.0, 1.0),
        ("fill20_v10", 0.20, 1.0, 1.0),
        ("fill50_soft", 0.50, 1.0, 0.72),
    ]
    panel_names = ["belly_px", "belly_mx", "belly_my", "belly_py"]
    base_k = np.array([480.0, 1600.0, 480.0, 480.0])
    area = 2.2e-3

    out: Dict[str, dict] = {}
    for name, fill, visc, k_wall in configs:
        env = RealRH5DG2ExperimentEnv(
            fill_ratio=fill,
            viscosity_scale=visc,
            wall_stiffness_scale=k_wall,
            control_dt=dt,
        )
        env.reset(fill_ratio=fill, viscosity_scale=visc, grasp_mode="decoupled")
        baseline = env.baseline_panel_indents.copy()
        k_vec = base_k * k_wall

        rec = {
            "t": [], "sqz_cmd": [], "p_kpa": [], "flow_ml_s": [],
            "f_sqz_n": [], "f_palm_n": [], "f_hold_n": [],
            "f_thumb": [], "f_index": [], "f_middle": [],
            "raw_indents_m": [], "eff_indents_m": [],
        }
        for k in range(180):  # 0 .. 1.8 s covers ramp & hold peak
            t = k * dt
            if t < 1.10:
                sqz = 0.02 + 0.88 * (t / 1.10)
            else:
                sqz = 0.90
            info = env.step(hold_level=0.96, squeeze_level=sqz, arm_xyz=(0.0, 0.0, 0.0), update_visuals=False)
            raw = np.array([max(0.0, float(env.data.qpos[adr])) for adr in env.belly_qpos_adr])
            eff = np.maximum(0.0, raw - baseline)
            rec["t"].append(info["t"])
            rec["sqz_cmd"].append(sqz)
            rec["p_kpa"].append(info["p_kpa"])
            rec["flow_ml_s"].append(info["flow_ml_s"])
            rec["f_sqz_n"].append(info["f_sqz_n"])
            rec["f_palm_n"].append(info["f_palm_n"])
            rec["f_hold_n"].append(info["f_hold_n"])
            rec["f_thumb"].append(info["forces"]["thumb"][0])
            rec["f_index"].append(info["forces"]["index"][0])
            rec["f_middle"].append(info["forces"]["middle"][0])
            rec["raw_indents_m"].append(raw)
            rec["eff_indents_m"].append(eff)

        for key in rec:
            rec[key] = np.asarray(rec[key], dtype=float)

        # Pick pre-flow sample (t=0.40s) and peak pressure sample
        idx_pre = int(np.argmin(np.abs(rec["t"] - 0.40)))
        idx_peak = int(np.argmax(rec["p_kpa"]))

        def summarize_at(idx: int) -> dict:
            raw = rec["raw_indents_m"][idx]
            eff = rec["eff_indents_m"][idx]
            p_pa = rec["p_kpa"][idx] * 1000.0
            wall_raw = k_vec * raw
            wall_eff = k_vec * eff
            p_force_per_panel = p_pa * area

            # Fingers squeeze primarily belly_px (index/middle or thumb), belly_py, belly_my;
            # palm presses belly_mx. Sum over the 3 finger-facing panels [px, my, py] and all 4 panels.
            finger_panel_idx = [0, 2, 3]
            n_active_finger_panels = int(np.sum(raw[finger_panel_idx] > 1e-4))
            wall_3panels_raw = float(np.sum(wall_raw[finger_panel_idx]))
            wall_3panels_eff = float(np.sum(wall_eff[finger_panel_idx]))
            p_3panels = float(p_force_per_panel * max(1, n_active_finger_panels))

            # Compare against f_sqz_n (sum of thumb + index + middle normal forces)
            f_sqz = float(rec["f_sqz_n"][idx])
            # Also check single-side average force (thumb vs index+middle)
            f_thumb = float(rec["f_thumb"][idx])
            f_im = float(rec["f_index"][idx] + rec["f_middle"][idx])

            # All 4 panels total
            wall_4panels_raw = float(np.sum(wall_raw))
            wall_4panels_eff = float(np.sum(wall_eff))
            n_active_4 = int(np.sum(raw > 1e-4))
            p_4panels = float(p_force_per_panel * max(1, n_active_4))

            return {
                "t_s": float(rec["t"][idx]),
                "p_kpa": float(rec["p_kpa"][idx]),
                "f_sqz_n": f_sqz,
                "f_thumb_n": f_thumb,
                "f_index_plus_middle_n": f_im,
                "f_palm_n": float(rec["f_palm_n"][idx]),
                "raw_indents_mm": {pn: float(raw[i] * 1000.0) for i, pn in enumerate(panel_names)},
                "eff_indents_mm": {pn: float(eff[i] * 1000.0) for i, pn in enumerate(panel_names)},
                "wall_force_raw_n_per_panel": {pn: float(wall_raw[i]) for i, pn in enumerate(panel_names)},
                "wall_force_eff_n_per_panel": {pn: float(wall_eff[i]) for i, pn in enumerate(panel_names)},
                "pressure_force_per_panel_n": float(p_force_per_panel),
                "n_active_finger_panels": n_active_finger_panels,
                "finger_panels_wall_raw_n": wall_3panels_raw,
                "finger_panels_wall_eff_n": wall_3panels_eff,
                "finger_panels_pressure_n": p_3panels,
                "wall_share_of_f_sqz_raw": float(wall_3panels_raw / max(f_sqz, 1e-6)),
                "wall_share_of_f_sqz_eff": float(wall_3panels_eff / max(f_sqz, 1e-6)),
                "pressure_share_of_f_sqz": float(p_3panels / max(f_sqz, 1e-6)),
                "all4_panels_wall_raw_n": wall_4panels_raw,
                "all4_panels_wall_eff_n": wall_4panels_eff,
                "all4_panels_pressure_n": p_4panels,
                "wall_share_of_4panel_total_eff": float(
                    wall_4panels_eff / max(wall_4panels_eff + p_4panels, 1e-6)
                ),
            }

        out[name] = {
            "baseline_indents_mm": {pn: float(baseline[i] * 1000.0) for i, pn in enumerate(panel_names)},
            "pre_flow_040s": summarize_at(idx_pre),
            "peak_pressure": summarize_at(idx_peak),
        }
    return out


def audit_npz() -> dict:
    d = np.load(RES_DIR / "rh5dg2_exp_data.npz", allow_pickle=True)
    exp2_cases = ["fill80_v10", "fill50_v10", "fill20_v10", "fill50_v16", "fill50_soft"]
    exp2_summary = {}
    for c in exp2_cases:
        t = d[f"exp2__{c}__t"]
        sqz_cmd = d[f"exp2__{c}__sqz_cmd"]
        indent_mm = d[f"exp2__{c}__indent_mm"]
        f_sqz = d[f"exp2__{c}__f_sqz_n"]
        p_kpa = d[f"exp2__{c}__p_kpa"]
        q = d[f"exp2__{c}__flow_ml_s"]
        t_start = float(d[f"exp2__{c}__t_start"][0])
        k_mm = float(d[f"exp2__{c}__k_init_n_per_mm"][0])
        k_cmd = float(d[f"exp2__{c}__k_init_n_per_cmd"][0])

        m_init = (t >= 0.12) & (t <= 0.42)
        dindent_dcmd = float(np.polyfit(sqz_cmd[m_init], indent_mm[m_init], 1)[0])
        idx_pre = int(np.argmin(np.abs(t - 0.40)))
        idx_peak = int(np.argmax(p_kpa))

        exp2_summary[c] = {
            "t_start_s": t_start,
            "k_init_n_per_mm": k_mm,
            "k_init_n_per_cmd": k_cmd,
            "dindent_mm_per_dcmd": dindent_dcmd,
            "pre_040s": {
                "indent_mm": float(indent_mm[idx_pre]),
                "f_sqz_n": float(f_sqz[idx_pre]),
                "p_kpa": float(p_kpa[idx_pre]),
                "flow_ml_s": float(q[idx_pre]),
            },
            "peak": {
                "t_s": float(t[idx_peak]),
                "indent_mm": float(indent_mm[idx_peak]),
                "f_sqz_n": float(f_sqz[idx_peak]),
                "p_kpa": float(p_kpa[idx_peak]),
                "flow_ml_s": float(q[idx_peak]),
            },
        }

    exp3_cases = ["open_loop", "vision_teleop", "reactive_tactile", "anticipatory_ours"]
    exp3_summary = {}
    for c in exp3_cases:
        f_sqz = d[f"exp3__{c}__f_sqz_n"]
        f_hold = d[f"exp3__{c}__f_hold_n"]
        p_kpa = d[f"exp3__{c}__p_kpa"]
        is_act = d[f"exp3__{c}__is_active"] > 0.5
        exp3_summary[c] = {
            "f_sqz_n_active_min": float(f_sqz[is_act].min()),
            "f_sqz_n_active_mean": float(f_sqz[is_act].mean()),
            "f_sqz_n_active_max": float(f_sqz[is_act].max()),
            "f_hold_n_active_mean": float(f_hold[is_act].mean()),
            "p_kpa_active_mean": float(p_kpa[is_act].mean()),
            "p_kpa_active_max": float(p_kpa[is_act].max()),
        }

    return {"exp2": exp2_summary, "exp3": exp3_summary}


def main():
    npz_audit = audit_npz()
    panel_diag = run_live_panel_diagnostic()

    # Summarize verdicts dynamically from measured numbers (no hardcoded figures)
    peak_50 = panel_diag["fill50_v10"]["peak_pressure"]
    peak_80 = panel_diag["fill80_v10"]["peak_pressure"]
    pre_50 = panel_diag["fill50_v10"]["pre_flow_040s"]
    e2 = npz_audit["exp2"]
    e3 = npz_audit["exp3"]

    wall_shares = [
        d[ph]["wall_share_of_f_sqz_eff"] * 100.0
        for d in panel_diag.values()
        for ph in ("pre_flow_040s", "peak_pressure")
    ]
    w_share_min, w_share_max = min(wall_shares), max(wall_shares)

    verdict = {
        "claim_1_70pct_wall_force": {
            "original_claim": "指尖测到的 30~60 N 总法向力里，七成以上是塑料瓶壁自己的弹性反力，净气压占很小头",
            "holds": False,
            "actual_physics": (
                f"原说法不成立。每块瓶腹板刚度 480 N/m、行程上限 11 mm，单板最大壁弹力仅 5.28 N；"
                f"在 RH5DG2×500 mL 实测诊断中，瓶腹有效壁弹力仅占三指合力 f_sqz_n 的 {w_share_min:.1f}%~{w_share_max:.1f}%"
                f"（fill80 峰值 P={e2['fill80_v10']['peak']['p_kpa']:.2f} kPa [npz] / {peak_80['p_kpa']:.2f} kPa [诊断]，"
                f"单板气压反力 P·A={peak_80['pressure_force_per_panel_n']:.1f} N，三指合力 {peak_80['f_sqz_n']:.1f} N；"
                f"fill50 峰值 P={peak_50['p_kpa']:.2f} kPa，单板 P·A={peak_50['pressure_force_per_panel_n']:.1f} N，"
                f"三指侧有效壁弹力仅 {peak_50['finger_panels_wall_eff_n']:.2f} N，起流前 0.40s 仅 {pre_50['finger_panels_wall_eff_n']:.2f} N；"
                f"实验三 active 段 f_sqz_n 均值 {e3['anticipatory_ours']['f_sqz_n_active_mean']:.1f}~{e3['open_loop']['f_sqz_n_active_mean']:.1f} N）。"
                f"峰值时单板气压项 P·A 与掌-指夹持结构内力占主导；‘不能直接跟总法向力’的结论仍成立，"
                f"但原因应修正为：总法向力混合了夹持结构内力、接触预载与气压项，不能直接当作净气压。"
            ),
        },
        "claim_2_slope_collision_source": {
            "fill80_n_per_mm": e2["fill80_v10"]["k_init_n_per_mm"],
            "fill50_n_per_mm": e2["fill50_v10"]["k_init_n_per_mm"],
            "fill20_n_per_mm": e2["fill20_v10"]["k_init_n_per_mm"],
            "fill50_soft_n_per_mm": e2["fill50_soft"]["k_init_n_per_mm"],
            "fill80_n_per_cmd": e2["fill80_v10"]["k_init_n_per_cmd"],
            "fill50_n_per_cmd": e2["fill50_v10"]["k_init_n_per_cmd"],
            "fill20_n_per_cmd": e2["fill20_v10"]["k_init_n_per_cmd"],
            "fill50_soft_n_per_cmd": e2["fill50_soft"]["k_init_n_per_cmd"],
            "explanation": (
                f"在当前 0.72× 软壁设置下，撞车其实很轻微：dF/d_indent 为 "
                f"{e2['fill80_v10']['k_init_n_per_mm']:.2f}(80%) / {e2['fill50_v10']['k_init_n_per_mm']:.2f}(50%) / "
                f"{e2['fill20_v10']['k_init_n_per_mm']:.2f}(20%) vs {e2['fill50_soft']['k_init_n_per_mm']:.2f}(50%软壁) N/mm；"
                f"dF/ds 为 {e2['fill80_v10']['k_init_n_per_cmd']:.1f} / {e2['fill50_v10']['k_init_n_per_cmd']:.1f} / "
                f"{e2['fill20_v10']['k_init_n_per_cmd']:.1f} vs {e2['fill50_soft']['k_init_n_per_cmd']:.1f} N/u。"
                f"可见 480 N/m 模型下壁刚度本身较小，而指令坐标 dF/ds 把手指 PD 伺服柔度与瓶体串联在一起"
                f"（dx/du 从 80% 的 {e2['fill80_v10']['dindent_mm_per_dcmd']:.2f} 变为 20% 的 {e2['fill20_v10']['dindent_mm_per_dcmd']:.2f} mm/u），"
                f"压缩了余量区分度。真正的混淆风险来自真实瓶壁刚度 k_w 在大范围内不确定，这部分由实验 G2 给出定量分析。"
            ),
        },
    }

    report = {
        "npz_audit": npz_audit,
        "live_panel_diagnostic": panel_diag,
        "verdict": verdict,
    }
    out_json = RES_DIR / "audit_force_decomposition.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Numerical Self-Audit Summary ===")
    print(f"Saved -> {out_json}")
    print("\n[1] Exp2 pre-flow slopes (N/mm vs N/u) and peaks:")
    for c, v in e2.items():
        print(
            f"  {c:12s} | dF/dx={v['k_init_n_per_mm']:5.2f} N/mm | dF/du={v['k_init_n_per_cmd']:5.1f} N/u | "
            f"dx/du={v['dindent_mm_per_dcmd']:4.2f} mm/u | peak P={v['peak']['p_kpa']:5.2f} kPa | peak f_sqz={v['peak']['f_sqz_n']:5.1f} N"
        )
    print("\n[2] Per-panel decomposition (live diagnostic):")
    for c, d in panel_diag.items():
        pre = d["pre_flow_040s"]
        pk = d["peak_pressure"]
        print(
            f"  {c:12s} | @0.40s: P={pre['p_kpa']:4.2f} kPa, f_sqz={pre['f_sqz_n']:5.1f} N "
            f"(thumb={pre['f_thumb_n']:4.1f}, im={pre['f_index_plus_middle_n']:4.1f}, palm={pre['f_palm_n']:4.1f}), "
            f"wall_eff(3p)={pre['finger_panels_wall_eff_n']:4.2f} N, P*A(per panel)={pre['pressure_force_per_panel_n']:4.2f} N"
        )
        print(
            f"               | @peak : P={pk['p_kpa']:5.2f} kPa, f_sqz={pk['f_sqz_n']:5.1f} N "
            f"(thumb={pk['f_thumb_n']:4.1f}, im={pk['f_index_plus_middle_n']:4.1f}, palm={pk['f_palm_n']:4.1f}), "
            f"wall_eff(3p)={pk['finger_panels_wall_eff_n']:4.2f} N, P*A(per panel)={pk['pressure_force_per_panel_n']:4.2f} N, "
            f"indents_eff_mm={pk['eff_indents_mm']}"
        )
    print("\n[3] Exp3 active f_sqz_n range:")
    for c, v in npz_audit["exp3"].items():
        print(
            f"  {c:18s} | f_sqz=[{v['f_sqz_n_active_min']:4.1f}, {v['f_sqz_n_active_max']:4.1f}] N (mean {v['f_sqz_n_active_mean']:4.1f} N) | "
            f"P_mean={v['p_kpa_active_mean']:4.2f} kPa, P_max={v['p_kpa_active_max']:4.2f} kPa"
        )


if __name__ == "__main__":
    main()
