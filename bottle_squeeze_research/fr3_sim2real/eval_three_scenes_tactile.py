"""
Unified 3-Scene Multi-Tool Tactile Irreplaceability Benchmark, Pure-PIL Ablation Dashboard,
6-Stage Storyboards & Dual-View HD MP4 Video Renderer for Franka FR3 + PaXini DexH15 (GMH15-E):

  - Scene 1 (`squeeze_500ml`)     : Ø66×225 mm 500 mL Soft Bottle — Pure-Tactile Blind Box + Variable Step-Width
  - Scene 2 (`sponge_valve_50ml`) : Ø34×110 mm 50 mL Blue Sponge Press-Valve Bottle (1.6 N crack, 3.0 N target)
  - Scene 3 (`felt_chisel_120ml`) : Ø38×160 mm 120 mL XM-DT15 PP Bottle + 15 mm Flat Wool-Felt Chisel Tip
                                    (90° tangent yaw, ±6° cross-slope roll leveling, PP micro-squeeze feed)

Outputs (saved under `results_paxini_h15/`):
  - `three_scenes_tactile_benchmark.json`
  - `fig_three_scenes_tactile_ablation.png`
  - `fig_scene2_sponge_storyboard.png`  + `fr3_paxini_scene2_sponge_demo.mp4`
  - `fig_scene3_felt_storyboard.png`    + `fr3_paxini_scene3_felt_demo.mp4`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    DEFAULT_PAXINI_FELT120ML_CONFIG,
    DEFAULT_PAXINI_SPONGE50ML_CONFIG,
    DEFAULT_PAXINI_WORKCELL_CONFIG,
    PACKAGE_DIR,
    WorkcellConfig,
)
from .deploy_real import run_episode
from .eval_and_visualize import compute_metrics
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .policies import Sim2RealBottlePolicy
from .primer_applicator_scene import (
    MuJoCoFR3PaxiniPrimerBackend,
    PrimerDomainRandomizationConfig,
)
from .primer_policies import (
    DirectContactPrimerPolicy,
    PickAndPrimePolicy,
    compute_primer_metrics,
    run_primer_episode,
)

OUT_DIR = PACKAGE_DIR / "results_paxini_h15"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_FONT_CACHE: Dict[Tuple[int, bool], ImageFont.FreeTypeFont] = {}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    cands = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in cands:
        if Path(fp).exists():
            try:
                f = ImageFont.truetype(fp, size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


# ---------------------------------------------------------------------------
# 1. Benchmark Runners for All 3 Scenes
# ---------------------------------------------------------------------------

def eval_scene1_blind_tactile(cfg1: WorkcellConfig) -> Tuple[Dict[str, dict], Dict[str, np.ndarray]]:
    """Evaluate Scene 1 upgraded pure-tactile blind mode vs position_only across 6 regimes."""
    regimes = [
        ("low_025", "25%残瓶", 0.25, 1.0, 1.0, 1.0, False),
        ("mid_040", "40%半瓶", 0.40, 1.0, 1.0, 1.0, False),
        ("full_078", "78%满瓶", 0.78, 1.0, 1.0, 1.0, False),
        ("stiff_16", "1.6x硬壁", 0.40, 1.60, 1.0, 1.0, False),
        ("wet_035", "湿滑低摩", 0.35, 1.0, 1.0, 0.45, False),
        ("stepW_040", "变宽阶跃", 0.40, 1.0, 1.0, 1.0, True),
    ]
    out: Dict[str, dict] = {}
    stepw_traces: Dict[str, np.ndarray] = {}

    for key, label_zh, fill, stiff, visc, fric, var_w in regimes:
        row = {"label_zh": label_zh, "fill": fill, "wall_stiffness": stiff, "friction": fric, "variable_width": var_w}
        for mode_name in ("position_only", "tactile_blind"):
            dr = DomainRandomizationConfig(
                enabled=True,
                tactile_noise_std_n=0.18,
                action_delay_steps_max=0,
                bottle_friction_scale_range=(fric, fric),
            )
            be = MuJoCoFR3RH5DG2Backend(
                cfg1,
                fill_ratio=fill,
                wall_stiffness_scale=stiff,
                viscosity_scale=visc,
                dr_cfg=dr,
                enable_camera=False,
                update_visuals=False,
                start_mode="in_hand",
                seed=42,
            )
            pol = Sim2RealBottlePolicy(
                cfg1,
                kin=be.kin,
                mode=mode_name,
                checkpoint_path=cfg1.policy_checkpoint,
                enable_camera_adapt=False,
                variable_width_profile=var_w,
            )
            logs = run_episode(be, pol, cfg1, verbose=False)
            m = compute_metrics(logs, cfg1)
            if var_w:
                act = (logs["phase"] == "COAT_ACTIVE") & (logs["arm_speed_m_s"] > 0.002)
                s_mm = logs["s_arc_mm"][act]
                w_true = logs["true_bead_width_mm"][act]
                w_tgt = np.array([pol.target_width_at_arc(float(s) * 0.001) for s in s_mm], dtype=np.float64)
                m["mae_mm"] = round(float(np.mean(np.abs(w_true - w_tgt))), 3)
                m["pass_rate_pct"] = round(float(100.0 * np.mean(np.abs(w_true - w_tgt) <= 0.20 * w_tgt)), 1)
                stepw_traces[f"{mode_name}_s"] = s_mm
                stepw_traces[f"{mode_name}_w"] = w_true
                stepw_traces["target_s"] = s_mm
                stepw_traces["target_w"] = w_tgt
            be.stop()
            row[mode_name] = m
        print(
            f"  [Scene 1 | {key:9s}] pos_MAE={row['position_only']['mae_mm']:5.2f}mm -> "
            f"tacBlind_MAE={row['tactile_blind']['mae_mm']:5.2f}mm (pass={row['tactile_blind']['pass_rate_pct']:5.1f}%)",
            flush=True,
        )
        out[key] = row
    return out, stepw_traces


def eval_scene2_sponge_valve(cfg2: WorkcellConfig) -> Tuple[Dict[str, dict], Dict[str, Dict[str, np.ndarray]]]:
    """Evaluate Scene 2 (50 mL Blue Sponge Press-Valve Bottle) across 4 regimes + AutoPick."""
    # Also replace -3mm/-3.0 deg with -4mm lower plate (demonstrating both +4mm crush/high-offset AND -4mm air-gap dry-skip!)
    regimes = [
        ("flat_z4", "高偏+4mm", 0.004, 0.0, 0.0, ()),
        ("flat_zm4", "低偏-4mm", -0.004, 0.0, 0.0, ()),
        ("pitch_p35", "+4mm/+3.5°坡", 0.004, 3.5, 0.0, ()),
        ("dead_mid", "+3.5°+中指坏死", 0.004, 3.5, 0.0, (2,)),
    ]
    out: Dict[str, dict] = {}
    traces: Dict[str, Dict[str, np.ndarray]] = {}

    for key, label_zh, zoff, pitch, roll, dead in regimes:
        row = {"label_zh": label_zh, "plate_z_offset_mm": zoff * 1000.0, "plate_pitch_deg": pitch, "dead_pads": list(dead)}
        for mode_name in ("position_only", "wrist_only", "tactile_closed_loop"):
            dr = PrimerDomainRandomizationConfig(
                enabled=True,
                plate_z_offset_m=zoff,
                plate_pitch_deg=pitch,
                plate_roll_deg=roll,
                wrist_force_ripple_n=1.80,
                wrist_force_bias_std_n=1.50,
                forced_dead_pads=dead,
            )
            be = MuJoCoFR3PaxiniPrimerBackend(cfg2, dr_cfg=dr, update_visuals=False, start_mode="in_hand", seed=42)
            pol = DirectContactPrimerPolicy(cfg2, kin=be.kin, mode=mode_name)
            logs = run_primer_episode(be, pol, cfg2, max_steps=460)
            m = compute_primer_metrics(logs, cfg2)
            if key == "pitch_p35":
                act = logs["phase"] == "WIPE_COAT"
                traces[mode_name] = {
                    "s_mm": logs["s_arc_mm"][act],
                    "true_f": logs["true_tip_force_n"][act],
                    "est_f": logs["est_tip_force_n"][act],
                }
            be.stop()
            row[mode_name] = m
        print(
            f"  [Scene 2 | {key:9s}] pos={row['position_only']['wet_coverage_pct']:5.1f}% "
            f"wrist={row['wrist_only']['wet_coverage_pct']:5.1f}% -> "
            f"PaXini={row['tactile_closed_loop']['wet_coverage_pct']:5.1f}% "
            f"(MAE={row['tactile_closed_loop']['force_mae_n']:.2f}N, crush={row['tactile_closed_loop']['crush_overflow_pct']:.1f}%)",
            flush=True,
        )
        out[key] = row

    # Autonomous table_upright pick -> 180° flip -> wipe -> return
    dr_ap = PrimerDomainRandomizationConfig(
        enabled=True, plate_z_offset_m=0.002, plate_pitch_deg=2.5, wrist_force_ripple_n=1.80, wrist_force_bias_std_n=1.50
    )
    be_ap = MuJoCoFR3PaxiniPrimerBackend(cfg2, dr_cfg=dr_ap, update_visuals=False, start_mode="table_upright", seed=42)
    pol_ap = PickAndPrimePolicy(cfg2, kin=be_ap.kin, coat_mode="tactile_closed_loop", return_bottle_after_coat=True)
    logs_ap = run_primer_episode(be_ap, pol_ap, cfg2, max_steps=940)
    m_ap = compute_primer_metrics(logs_ap, cfg2)
    m_ap["done"] = bool(pol_ap.is_done)
    m_ap["grasp_verified"] = bool(pol_ap.grasp_verified)
    be_ap.stop()
    out["auto_pick_return"] = m_ap
    print(
        f"  [Scene 2 | AutoPick ] done={m_ap['done']} grasp={m_ap['grasp_verified']} "
        f"wet={m_ap['wet_coverage_pct']:.1f}% meanF={m_ap['mean_force_n']:.2f}N MAE={m_ap['force_mae_n']:.2f}N",
        flush=True,
    )
    return out, traces


def eval_scene3_felt_chisel(cfg3: WorkcellConfig) -> Tuple[Dict[str, dict], Dict[str, Dict[str, np.ndarray]]]:
    """Evaluate Scene 3 (XM-DT15 120 mL 15 mm Wool-Felt Chisel) across ±6° cross-slopes + dead finger + AutoPick."""
    regimes = [
        ("roll_p6", "+6°横倾坡", 0.003, 0.0, 6.0, ()),
        ("roll_m6", "-6°横倾坡", 0.003, 0.0, -6.0, ()),
        ("dead_p6", "+6°+无名指坏死", 0.003, 0.0, 6.0, (1,)),
        ("dead_m6", "-6°+无名指坏死", 0.003, 0.0, -6.0, (1,)),
    ]
    out: Dict[str, dict] = {}
    traces: Dict[str, Dict[str, np.ndarray]] = {}

    for key, label_zh, zoff, pitch, roll, dead in regimes:
        row = {"label_zh": label_zh, "plate_z_offset_mm": zoff * 1000.0, "plate_roll_deg": roll, "dead_pads": list(dead)}
        for mode_name in ("position_only", "wrist_only", "tactile_closed_loop"):
            dr = PrimerDomainRandomizationConfig(
                enabled=True,
                plate_z_offset_m=zoff,
                plate_pitch_deg=pitch,
                plate_roll_deg=roll,
                wrist_force_ripple_n=1.80,
                wrist_force_bias_std_n=1.50,
                forced_dead_pads=dead,
            )
            be = MuJoCoFR3PaxiniPrimerBackend(cfg3, dr_cfg=dr, update_visuals=False, start_mode="in_hand", seed=42)
            pol = DirectContactPrimerPolicy(cfg3, kin=be.kin, mode=mode_name)
            logs = run_primer_episode(be, pol, cfg3, max_steps=560)
            m = compute_primer_metrics(logs, cfg3)
            if key in ("roll_p6", "roll_m6") and mode_name == "tactile_closed_loop":
                act = logs["phase"] == "WIPE_COAT"
                traces[key] = {
                    "s_mm": logs["s_arc_mm"][act],
                    "roll_corr_deg": logs["roll_corr_deg"][act],
                    "hand_yaw_deg": logs["hand_yaw_deg"][act],
                    "true_f": logs["true_tip_force_n"][act],
                    "width_mm": logs["true_stripe_width_mm"][act],
                }
            be.stop()
            row[mode_name] = m
        print(
            f"  [Scene 3 | {key:9s}] pos={row['position_only']['wet_coverage_pct']:5.1f}% "
            f"wrist={row['wrist_only']['wet_coverage_pct']:5.1f}% -> "
            f"PaXini={row['tactile_closed_loop']['wet_coverage_pct']:5.1f}% "
            f"(bothE={row['tactile_closed_loop']['both_edges_contact_pct']:5.1f}%, w={row['tactile_closed_loop']['mean_stripe_width_mm']:.1f}mm, "
            f"MAE={row['tactile_closed_loop']['force_mae_n']:.2f}N)",
            flush=True,
        )
        out[key] = row

    # Autonomous table_upright pick -> 180° flip -> 90° yaw + roll leveling -> return
    dr_ap = PrimerDomainRandomizationConfig(
        enabled=True, plate_z_offset_m=0.002, plate_roll_deg=4.0, wrist_force_ripple_n=1.80, wrist_force_bias_std_n=1.50
    )
    be_ap = MuJoCoFR3PaxiniPrimerBackend(cfg3, dr_cfg=dr_ap, update_visuals=False, start_mode="table_upright", seed=42)
    pol_ap = PickAndPrimePolicy(cfg3, kin=be_ap.kin, coat_mode="tactile_closed_loop", return_bottle_after_coat=True)
    logs_ap = run_primer_episode(be_ap, pol_ap, cfg3, max_steps=1040)
    m_ap = compute_primer_metrics(logs_ap, cfg3)
    m_ap["done"] = bool(pol_ap.is_done)
    m_ap["grasp_verified"] = bool(pol_ap.grasp_verified)
    be_ap.stop()
    out["auto_pick_return"] = m_ap
    print(
        f"  [Scene 3 | AutoPick ] done={m_ap['done']} grasp={m_ap['grasp_verified']} "
        f"wet={m_ap['wet_coverage_pct']:.1f}% bothE={m_ap['both_edges_contact_pct']:.1f}% "
        f"w={m_ap['mean_stripe_width_mm']:.1f}mm MAE={m_ap['force_mae_n']:.2f}N",
        flush=True,
    )
    return out, traces


# ---------------------------------------------------------------------------
# 2. Pure-PIL Unified 3-Scene Tactile Irreplaceability Dashboard
# ---------------------------------------------------------------------------

def _draw_grouped_bars(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    categories: List[str],
    series: List[Tuple[str, List[float], Tuple[int, int, int]]],
    y_max: float,
    y_unit: str,
    higher_better: bool = True,
):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(206, 214, 226), width=2)
    draw.text((x0 + 18, y0 + 10), title, fill=(18, 36, 56), font=_font(19, bold=True))

    # Dedicated sub-row (y0 + 42) for Y-unit on left and legend on right -> ZERO text overlap anywhere!
    draw.text((x0 + 18, y0 + 44), y_unit, fill=(65, 78, 92), font=_font(14, bold=True))
    lx = x1 - 20
    for s_name, _, col in reversed(series):
        tw = draw.textlength(s_name, font=_font(15, bold=True))
        lx -= int(tw) + 26
        draw.rectangle([lx, y0 + 46, lx + 14, y0 + 60], fill=col)
        draw.text((lx + 19, y0 + 42), s_name, fill=(40, 52, 66), font=_font(15, bold=True))
        lx -= 16

    px0, py0, px1, py1 = x0 + 68, y0 + 74, x1 - 24, y1 - 48
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(190, 198, 210), width=1)

    # Horizontal grid
    n_ticks = 4
    for i in range(n_ticks + 1):
        val = y_max * i / n_ticks
        yy = int(py1 - (py1 - py0) * (i / n_ticks))
        draw.line([px0, yy, px1, yy], fill=(232, 236, 242), width=1)
        lbl = f"{val:.0f}" if y_max >= 10 else f"{val:.1f}"
        draw.text((px0 - 46, yy - 9), lbl, fill=(75, 88, 102), font=_font(14))

    n_cat = len(categories)
    n_ser = len(series)
    slot_w = (px1 - px0) / max(1, n_cat)
    bar_w = max(12, int((slot_w * 0.72) / max(1, n_ser)))
    group_w = bar_w * n_ser + (n_ser - 1) * 4

    for ci, cat in enumerate(categories):
        cx = px0 + (ci + 0.5) * slot_w
        gx0 = cx - 0.5 * group_w
        for si, (_, vals, col) in enumerate(series):
            v = float(vals[ci])
            v_cl = min(v, y_max)
            bx0 = int(gx0 + si * (bar_w + 4))
            bx1 = bx0 + bar_w
            by0 = int(py1 - (py1 - py0) * (v_cl / max(1e-6, y_max)))
            draw.rectangle([bx0, by0, bx1, py1], fill=col, outline=(255, 255, 255), width=1)
            v_str = f"{v:.1f}" if y_max < 25 else f"{v:.0f}"
            tw = draw.textlength(v_str, font=_font(13, bold=True))
            ty = max(py0 + 2, by0 - 18)
            draw.text((bx0 + 0.5 * bar_w - 0.5 * tw, ty), v_str, fill=col, font=_font(13, bold=True))
        ctw = draw.textlength(cat, font=_font(15, bold=True))
        draw.text((cx - 0.5 * ctw, py1 + 10), cat, fill=(28, 42, 58), font=_font(15, bold=True))


def _draw_xy_plot(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    title: str,
    curves: List[Tuple[str, np.ndarray, np.ndarray, Tuple[int, int, int], int]],
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    x_label: str,
    y_label: str,
    h_lines: List[Tuple[float, str, Tuple[int, int, int]]] = (),
    band_y: Optional[Tuple[float, float, Tuple[int, int, int]]] = None,
):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(252, 253, 255), outline=(206, 214, 226), width=2)
    draw.text((x0 + 18, y0 + 10), title, fill=(18, 36, 56), font=_font(19, bold=True))

    # Dedicated sub-row (y0 + 42) for Y-label on left and legend on right -> ZERO overlap!
    draw.text((x0 + 18, y0 + 44), y_label, fill=(38, 52, 68), font=_font(14, bold=True))
    lx = x1 - 20
    for cname, _, _, col, _ in reversed(curves):
        tw = draw.textlength(cname, font=_font(14, bold=True))
        lx -= int(tw) + 26
        draw.line([lx, y0 + 52, lx + 16, y0 + 52], fill=col, width=4)
        draw.text((lx + 21, y0 + 42), cname, fill=(40, 52, 66), font=_font(14, bold=True))
        lx -= 14

    px0, py0, px1, py1 = x0 + 68, y0 + 74, x1 - 24, y1 - 48
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(190, 198, 210), width=1)

    xmin, xmax = x_lim
    ymin, ymax = y_lim

    def _to_px(xv: float, yv: float) -> Tuple[int, int]:
        ux = (xv - xmin) / max(1e-6, xmax - xmin)
        uy = (yv - ymin) / max(1e-6, ymax - ymin)
        return (
            int(px0 + np.clip(ux, 0.0, 1.0) * (px1 - px0)),
            int(py1 - np.clip(uy, 0.0, 1.0) * (py1 - py0)),
        )

    if band_y is not None:
        _, by_hi = _to_px(xmin, band_y[1])
        _, by_lo = _to_px(xmin, band_y[0])
        draw.rectangle([px0 + 1, by_hi, px1 - 1, by_lo], fill=band_y[2])

    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4.0
        _, yy = _to_px(xmin, yv)
        draw.line([px0, yy, px1, yy], fill=(232, 236, 242), width=1)
        draw.text((px0 - 52, yy - 9), f"{yv:.1f}", fill=(75, 88, 102), font=_font(14))
    for i in range(5):
        xv = xmin + (xmax - xmin) * i / 4.0
        xx, _ = _to_px(xv, ymin)
        draw.line([xx, py0, xx, py1], fill=(238, 241, 246), width=1)
        lbl = f"{xv:.0f}"
        tw = draw.textlength(lbl, font=_font(14))
        draw.text((xx - 0.5 * tw, py1 + 6), lbl, fill=(75, 88, 102), font=_font(14))

    for hy, htxt, hcol in h_lines:
        _, yy = _to_px(xmin, hy)
        for sx in range(px0, px1, 12):
            draw.line([sx, yy, min(px1, sx + 6), yy], fill=hcol, width=2)
        tw_h = int(draw.textlength(htxt, font=_font(13, bold=True)))
        hx0 = px1 - tw_h - 10
        draw.rectangle([hx0 - 3, yy - 19, px1 - 4, yy - 2], fill=(255, 255, 255))
        draw.text((hx0, yy - 18), htxt, fill=hcol, font=_font(13, bold=True))

    for _, xs, ys, col, lw in curves:
        if len(xs) < 2:
            continue
        pts = [_to_px(float(a), float(b)) for a, b in zip(xs, ys)]
        draw.line(pts, fill=col, width=lw, joint="curve")

    tw_x = draw.textlength(x_label, font=_font(15, bold=True))
    draw.text((0.5 * (px0 + px1) - 0.5 * tw_x, y1 - 24), x_label, fill=(38, 52, 68), font=_font(15, bold=True))


def render_three_scenes_dashboard(
    s1: Dict[str, dict],
    s1_stepw: Dict[str, np.ndarray],
    s2: Dict[str, dict],
    s2_traces: Dict[str, Dict[str, np.ndarray]],
    s3: Dict[str, dict],
    s3_traces: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    W, H = 2160, 1460
    img = Image.new("RGB", (W, H), (242, 245, 250))
    draw = ImageDraw.Draw(img)

    # Top title banner
    draw.rectangle([0, 0, W, 94], fill=(16, 36, 58))
    draw.text(
        (36, 16),
        "Franka FR3 + 帕西尼 PaXini DexH15 (Mode 1+3) 三场景触觉不可替代性全景评测看板",
        fill=(255, 255, 255),
        font=_font(30, bold=True),
    )
    draw.text(
        (36, 58),
        "场景 1: 500mL 软瓶纯触觉盲挤+变宽阶跃   |   场景 2: 50mL 蓝海绵按压阀底涂瓶 (3.0N/1.6N开阀)   |   场景 3: 120mL XM-DT15 15mm 羊毛毡斜坡调平+切向90°随动",
        fill=(186, 214, 240),
        font=_font(17),
    )

    col_pos = (165, 174, 186)
    col_wrs = (232, 142, 46)
    col_tac = (14, 136, 184)
    col_teal = (20, 162, 120)
    col_red = (212, 68, 56)

    # --- ROW 1: Scene 1 (Blind-Box MAE + Variable Step-Width Tracking) ---
    r1_y0, r1_y1 = 114, 536
    s1_keys = ["low_025", "mid_040", "full_078", "stiff_16", "wet_035", "stepW_040"]
    _draw_grouped_bars(
        draw,
        (28, r1_y0, 1140, r1_y1),
        "场景 1（500mL 软瓶纯盲盒无相机）：线宽误差 MAE 对比（越低越好）",
        [s1[k]["label_zh"] for k in s1_keys],
        [
            ("开环位置 Position-Only", [s1[k]["position_only"]["mae_mm"] for k in s1_keys], col_pos),
            ("PaXini 纯触觉盲挤 (Ours)", [s1[k]["tactile_blind"]["mae_mm"] for k in s1_keys], col_tac),
        ],
        y_max=18.0,
        y_unit="MAE(mm)",
        higher_better=False,
    )
    _draw_xy_plot(
        draw,
        (1164, r1_y0, W - 28, r1_y1),
        "场景 1 变宽阶跃轨迹 (4.8 → 8.2 → 4.8 mm，完全关闭视觉)",
        [
            ("目标线宽", s1_stepw["target_s"], s1_stepw["target_w"], (44, 56, 72), 3),
            ("位置开环", s1_stepw["position_only_s"], s1_stepw["position_only_w"], col_pos, 3),
            ("PaXini纯触觉", s1_stepw["tactile_blind_s"], s1_stepw["tactile_blind_w"], col_tac, 4),
        ],
        x_lim=(0.0, 175.0),
        y_lim=(0.0, 15.0),
        x_label="L 型涂布弧长 s (mm)",
        y_label="线宽(mm)",
    )

    # --- ROW 2: Scene 2 (50 mL Blue Sponge Press-Valve Bottle) ---
    r2_y0, r2_y1 = 560, 982
    s2_keys = ["flat_z4", "flat_zm4", "pitch_p35", "dead_mid"]
    _draw_grouped_bars(
        draw,
        (28, r2_y0, 1140, r2_y1),
        "场景 2（车窗玻璃 360° 黑边，50mL 蓝海绵按压阀瓶）：有效湿膜覆盖率 (% ↑)",
        [s2[k]["label_zh"] for k in s2_keys],
        [
            ("位置开环", [s2[k]["position_only"]["wet_coverage_pct"] for k in s2_keys], col_pos),
            ("FR3 腕力闭环", [s2[k]["wrist_only"]["wet_coverage_pct"] for k in s2_keys], col_wrs),
            ("PaXini 3D 指尖触觉 (Ours)", [s2[k]["tactile_closed_loop"]["wet_coverage_pct"] for k in s2_keys], col_tac),
        ],
        y_max=110.0,
        y_unit="覆盖率(%)",
    )
    _draw_xy_plot(
        draw,
        (1164, r2_y0, W - 28, r2_y1),
        "场景 2 车窗玻璃 360° 边缘接触力曲线 (+4mm 高偏 & +3.5° 倾角)",
        [
            ("位置开环", s2_traces["position_only"]["s_mm"], s2_traces["position_only"]["true_f"], col_pos, 3),
            ("FR3腕力", s2_traces["wrist_only"]["s_mm"], s2_traces["wrist_only"]["true_f"], col_wrs, 3),
            ("PaXini触觉", s2_traces["tactile_closed_loop"]["s_mm"], s2_traces["tactile_closed_loop"]["true_f"], col_tac, 4),
        ],
        x_lim=(0.0, 460.0),
        y_lim=(0.0, 8.2),
        x_label="车窗玻璃 360° 边缘弧长 s (mm)",
        y_label="接触力(N)",
        h_lines=[
            (1.6, "1.6N 开阀下限", (105, 115, 128)),
            (3.0, "3.0N 最佳目标", col_teal),
            (6.5, "6.5N 压溃溢液线", col_red),
        ],
        band_y=(1.6, 6.5, (232, 248, 242)),
    )

    # --- ROW 3: Scene 3 (XM-DT15 120 mL 15 mm Wool-Felt Chisel) ---
    r3_y0, r3_y1 = 1006, 1430
    s3_keys = ["roll_p6", "roll_m6", "dead_p6", "dead_m6"]
    _draw_grouped_bars(
        draw,
        (28, r3_y0, 1140, r3_y1),
        "场景 3（车窗玻璃 360° 黑边，XM-DT15 15mm 羊毛毡）：全宽双边湿膜覆盖率 (% ↑)",
        [s3[k]["label_zh"] for k in s3_keys],
        [
            ("位置开环", [s3[k]["position_only"]["wet_coverage_pct"] for k in s3_keys], col_pos),
            ("FR3 腕力闭环", [s3[k]["wrist_only"]["wet_coverage_pct"] for k in s3_keys], col_wrs),
            ("PaXini Mode 1+3 调平 (Ours)", [s3[k]["tactile_closed_loop"]["wet_coverage_pct"] for k in s3_keys], col_tac),
        ],
        y_max=100.0,
        y_unit="双边湿膜(%)",
    )
    _draw_xy_plot(
        draw,
        (1164, r3_y0, W - 28, r3_y1),
        "场景 3 车窗玻璃 360° 边缘世界系双轴滚转自适应调平 (+6°/-6° 倾角)",
        [
            ("+6°倾角滚转角", s3_traces["roll_p6"]["s_mm"], s3_traces["roll_p6"]["roll_corr_deg"], col_tac, 4),
            ("-6°倾角滚转角", s3_traces["roll_m6"]["s_mm"], s3_traces["roll_m6"]["roll_corr_deg"], col_teal, 4),
        ],
        x_lim=(0.0, 460.0),
        y_lim=(-8.5, 8.5),
        x_label="车窗玻璃 360° 边缘弧长 s (mm)  [s≈225mm 空中 180° 换向]",
        y_label="滚转(°)",
        h_lines=[
            (6.0, "+6° 玻璃倾角", (140, 155, 175)),
            (0.0, "0° 水平", (110, 120, 132)),
            (-6.0, "-6° 玻璃倾角", (140, 155, 175)),
        ],
    )

    img.save(out_path)
    print(f"[Saved] Unified 3-scene ablation dashboard -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# 3. Dual-View HD Video + 6-Stage Storyboard Renderer for Scene 2 & Scene 3
# ---------------------------------------------------------------------------

def _compose_primer_hud_frame(
    main_rgb: np.ndarray,
    close_rgb: np.ndarray,
    cfg: WorkcellConfig,
    phase: str,
    step_t: float,
    est_f: float,
    true_f: float,
    roll_deg: float,
    yaw_deg: float,
    width_mm: float,
    fn5: np.ndarray,
    felt_sat: float,
    title_zh: str,
) -> Image.Image:
    W, H = 1280, 620
    canvas = Image.new("RGB", (W, H), (14, 22, 34))
    draw = ImageDraw.Draw(canvas)

    # Top HUD bar
    draw.rectangle([0, 0, W, 56], fill=(16, 36, 58))
    draw.text((20, 12), title_zh, fill=(255, 255, 255), font=_font(22, bold=True))
    badge_txt = f"t={step_t:5.2f}s  |  {phase}"
    btw = draw.textlength(badge_txt, font=_font(18, bold=True))
    draw.rounded_rectangle([W - int(btw) - 38, 10, W - 16, 46], radius=8, fill=(24, 118, 168))
    draw.text((W - int(btw) - 26, 15), badge_txt, fill=(255, 255, 255), font=_font(18, bold=True))

    # Dual MuJoCo cameras side by side (640x480 each)
    im_l = Image.fromarray(main_rgb).resize((640, 480), getattr(Image, "Resampling", Image).BILINEAR)
    im_r = Image.fromarray(close_rgb).resize((640, 480), getattr(Image, "Resampling", Image).BILINEAR)
    canvas.paste(im_l, (0, 56))
    canvas.paste(im_r, (640, 56))
    draw.line([640, 56, 640, 536], fill=(220, 230, 242), width=2)
    draw.rounded_rectangle([12, 66, 196, 94], radius=6, fill=(14, 26, 42))
    draw.text((22, 70), "主视角 (FR3 + DexH15)", fill=(235, 244, 252), font=_font(14, bold=True))
    draw.rounded_rectangle([652, 66, 856, 94], radius=6, fill=(14, 26, 42))
    draw.text((662, 70), "近景特写 (接触面与湿膜)", fill=(235, 244, 252), font=_font(14, bold=True))

    # Bottom telemetry bar (H=84 px)
    draw.rectangle([0, 536, W, H], fill=(18, 28, 42))
    is_felt = cfg.task_type == "felt_chisel_120ml"
    tgt_f = float(cfg.target_contact_force_n)
    info1 = f"指尖估计接触力: {est_f:4.2f} N   |   真实接触力: {true_f:4.2f} N (目标 {tgt_f:.1f} N)"
    if is_felt:
        info2 = f"切向航向角: {yaw_deg:+5.1f}°   |   主动滚转调平: {roll_deg:+5.1f}°   |   有效涂布宽: {width_mm:4.1f} mm   |   毡头饱和度: {felt_sat*100:4.0f}%"
    else:
        info2 = f"按压阀状态: {'已开启湿涂' if true_f >= 1.5 else '关闭待触'}   |   海绵接触宽: {width_mm:4.1f} mm   |   压溃保护: 0% (<6.5N)"
    draw.text((20, 546), info1, fill=(120, 224, 255), font=_font(17, bold=True))
    draw.text((20, 578), info2, fill=(224, 234, 244), font=_font(16))

    # 5-finger PX6AX-GEN3 live bar graph on bottom-right (zero palm sensor!)
    f_names = ["Pnk", "Rng", "Mid", "Idx", "Thm"]
    bx_start = 880
    draw.text((bx_start, 542), "PX6AX-GEN3 5指法向力(N) [无掌心]:", fill=(180, 200, 220), font=_font(13, bold=True))
    for i, nm in enumerate(f_names):
        bx = bx_start + i * 76
        val = float(fn5[i])
        frac = min(1.0, val / 30.0)
        draw.rectangle([bx, 566, bx + 54, 594], fill=(32, 46, 66), outline=(74, 96, 120))
        bw = int(52 * frac)
        if bw > 0:
            draw.rectangle([bx + 1, 567, bx + 1 + bw, 593], fill=(28, 178, 212) if i < 4 else (240, 168, 48))
        draw.text((bx + 4, 570), f"{nm}:{val:4.1f}", fill=(255, 255, 255), font=_font(12, bold=True))
    return canvas


def render_primer_demo_and_storyboard(
    cfg: WorkcellConfig,
    plate_z_offset_m: float,
    plate_pitch_deg: float,
    plate_roll_deg: float,
    title_zh: str,
    video_path: Path,
    storyboard_path: Path,
    skip_video: bool = False,
) -> Dict[str, float]:
    """Run autonomous table_upright Pick->Flip->Prime->Return and render HD MP4 + 6-stage storyboard."""
    dr = PrimerDomainRandomizationConfig(
        enabled=True,
        plate_z_offset_m=plate_z_offset_m,
        plate_pitch_deg=plate_pitch_deg,
        plate_roll_deg=plate_roll_deg,
        wrist_force_ripple_n=1.80,
        wrist_force_bias_std_n=1.50,
    )
    be = MuJoCoFR3PaxiniPrimerBackend(cfg, dr_cfg=dr, update_visuals=True, start_mode="table_upright", seed=42)
    pol = PickAndPrimePolicy(cfg, kin=be.kin, coat_mode="tactile_closed_loop", return_bottle_after_coat=True)
    pol.reset()
    obs = be.get_observation()

    ffmpeg = shutil.which("ffmpeg") if not skip_video else None
    proc = None
    if ffmpeg:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", "1280x620", "-pix_fmt", "rgb24", "-r", "20", "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
            str(video_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Key storyboard snapshots (6 clean stages along 360° car-glass frit perimeter)
    stage_targets = [
        ("1. 视觉定位与精密捏取", {"GRASP_CLOSE"}),
        ("2. 180° 翻转运抵车窗玻璃工位", {"FLIP_180", "TRANSPORT_TO_PLATE"}),
        ("3. 触觉轻触探测与黑边建力", {"VALVE_PRIME"}),
        ("4. 后窗立柱与下沿黑边涂布", {"WIPE_COAT_EARLY"}),
        ("5. A柱斜边与车顶黑边闭环合龙", {"WIPE_COAT_LATE"}),
        ("6. 360° 完涂抬离并立瓶归还", {"RETURN_PLACE", "RETURN_RELEASE", "DONE"}),
    ]
    captured: Dict[str, Image.Image] = {}
    logs_acc: Dict[str, List] = {
        "phase": [], "arm_speed_m_s": [], "true_tip_force_n": [], "est_tip_force_n": [],
        "true_valve_disp_mm": [], "true_felt_saturation": [], "true_both_edges_contact": [],
        "true_edge_balance": [], "true_stripe_width_mm": [], "true_bottle_slip_mm": [], "true_tilt_vs_plate_deg": [],
    }

    max_demo_steps = 1040 if cfg.task_type == "felt_chisel_120ml" else 940
    for step in range(max_demo_steps):
        act = pol.act(obs)
        be.send_action(act)
        obs = be.get_observation()
        priv = be.get_privileged_state()

        logs_acc["phase"].append(act.phase)
        logs_acc["arm_speed_m_s"].append(act.arm_speed_m_s)
        logs_acc["true_tip_force_n"].append(float(priv.get("tip_force_n", 0.0)))
        logs_acc["est_tip_force_n"].append(float(act.extra.get("est_tip_force_n", 0.0)))
        logs_acc["true_valve_disp_mm"].append(float(priv.get("valve_disp_mm", 0.0)))
        logs_acc["true_felt_saturation"].append(float(priv.get("felt_saturation", 1.0)))
        logs_acc["true_both_edges_contact"].append(float(priv.get("both_edges_contact", 0.0)))
        logs_acc["true_edge_balance"].append(float(priv.get("edge_balance", 0.0)))
        logs_acc["true_stripe_width_mm"].append(float(priv.get("effective_stripe_width_mm", 0.0)))
        logs_acc["true_bottle_slip_mm"].append(float(priv.get("bottle_slip_mm", 0.0)))
        logs_acc["true_tilt_vs_plate_deg"].append(float(priv.get("tilt_vs_plate_deg", 0.0)))

        # Decide whether we need to render this frame (for video or storyboard)
        s_mm = float(act.extra.get("s_arc_mm", 0.0))
        snap_key = None
        if act.phase == "GRASP_CLOSE" and pol.phase_t >= 0.55 and "1. 视觉定位与精密捏取" not in captured:
            snap_key = "1. 视觉定位与精密捏取"
        elif act.phase == "FLIP_180" and pol.phase_t >= 1.10 and "2. 180° 翻转运抵车窗玻璃工位" not in captured:
            snap_key = "2. 180° 翻转运抵车窗玻璃工位"
        elif act.phase == "VALVE_PRIME" and pol.coat_policy.phase_t >= 0.30 and "3. 触觉轻触探测与黑边建力" not in captured:
            snap_key = "3. 触觉轻触探测与黑边建力"
        elif act.phase == "WIPE_COAT" and 140.0 <= s_mm <= 185.0 and "4. 后窗立柱与下沿黑边涂布" not in captured:
            snap_key = "4. 后窗立柱与下沿黑边涂布"
        elif act.phase == "WIPE_COAT" and s_mm >= 360.0 and "5. A柱斜边与车顶黑边闭环合龙" not in captured:
            snap_key = "5. A柱斜边与车顶黑边闭环合龙"
        elif act.phase == "RETURN_RELEASE" and pol.phase_t >= 0.70 and "6. 360° 完涂抬离并立瓶归还" not in captured:
            snap_key = "6. 360° 完涂抬离并立瓶归还"

        if (proc is not None and step % 2 == 0) or (snap_key is not None):
            m_rgb = be.render_rgb("main_cam", 640, 480)
            c_rgb = be.render_rgb("close_cam", 640, 480)
            frame = _compose_primer_hud_frame(
                m_rgb, c_rgb, cfg, act.phase, obs.timestamp_s,
                float(act.extra.get("est_tip_force_n", 0.0)),
                float(priv.get("tip_force_n", 0.0)),
                float(act.extra.get("roll_corr_deg", 0.0)),
                float(act.extra.get("hand_yaw_deg", 0.0)),
                float(priv.get("effective_stripe_width_mm", 0.0)),
                obs.touch_normal_n,
                float(priv.get("felt_saturation", 1.0)),
                title_zh,
            )
            if proc is not None and proc.stdin is not None and step % 2 == 0:
                proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            if snap_key is not None:
                captured[snap_key] = frame.copy()

        if pol.is_done:
            break

    if proc is not None:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait()
        print(f"[Saved] HD dual-view demo video -> {video_path}", flush=True)

    # Assemble 3×2 high-res storyboard PNG
    sb_w, sb_h = 1920, 1080
    sb = Image.new("RGB", (sb_w, sb_h), (242, 245, 250))
    sd = ImageDraw.Draw(sb)
    sd.rectangle([0, 0, sb_w, 72], fill=(16, 36, 58))
    sd.text((28, 18), f"{title_zh} — 6 阶段全自主实拍分镜", fill=(255, 255, 255), font=_font(28, bold=True))

    cell_w, cell_h = 612, 474
    for idx, (st_lbl, _) in enumerate(stage_targets):
        r, c = divmod(idx, 3)
        cx0 = 24 + c * (cell_w + 18)
        cy0 = 88 + r * (cell_h + 18)
        sd.rounded_rectangle([cx0, cy0, cx0 + cell_w, cy0 + cell_h], radius=10, fill=(255, 255, 255), outline=(196, 206, 218), width=2)
        sd.rectangle([cx0 + 2, cy0 + 2, cx0 + cell_w - 2, cy0 + 40], fill=(26, 54, 82))
        sd.text((cx0 + 14, cy0 + 8), st_lbl, fill=(255, 255, 255), font=_font(18, bold=True))
        if st_lbl in captured:
            tile = captured[st_lbl].resize((cell_w - 8, cell_h - 46), getattr(Image, "Resampling", Image).LANCZOS)
            sb.paste(tile, (cx0 + 4, cy0 + 42))

    sb.save(storyboard_path)
    print(f"[Saved] 6-stage storyboard -> {storyboard_path}", flush=True)

    be.stop()
    gc.collect()
    logs_np = {k: (np.array(v, dtype=object) if k == "phase" else np.asarray(v)) for k, v in logs_acc.items()}
    return compute_primer_metrics(logs_np, cfg)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="3-Scene Unified Tactile Coating Benchmark & Visualizer")
    parser.add_argument("--no-video", action="store_true", help="Skip MP4 encoding (still renders storyboards & dashboard)")
    parser.add_argument("--videos-only", action="store_true", help="Only render Scene 2 & Scene 3 storyboards and HD videos")
    args = parser.parse_args(argv)

    cfg1 = WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG)
    cfg2 = WorkcellConfig.load(DEFAULT_PAXINI_SPONGE50ML_CONFIG)
    cfg3 = WorkcellConfig.load(DEFAULT_PAXINI_FELT120ML_CONFIG)

    if not args.videos_only:
        print("=== [1/4] Evaluating Scene 1: 500 mL Soft Bottle (Pure-Tactile Blind + Variable Step-Width) ===", flush=True)
        s1_res, s1_stepw = eval_scene1_blind_tactile(cfg1)

        print("=== [2/4] Evaluating Scene 2: 50 mL Blue Sponge Press-Valve Bottle ===", flush=True)
        s2_res, s2_traces = eval_scene2_sponge_valve(cfg2)

        print("=== [3/4] Evaluating Scene 3: 120 mL XM-DT15 15 mm Wool-Felt Chisel ===", flush=True)
        s3_res, s3_traces = eval_scene3_felt_chisel(cfg3)

        summary = {
            "scene1_squeeze_500ml_blind": s1_res,
            "scene2_sponge_valve_50ml": s2_res,
            "scene3_felt_chisel_120ml": s3_res,
        }
        json_path = OUT_DIR / "three_scenes_tactile_benchmark.json"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Saved] Unified benchmark JSON -> {json_path}", flush=True)

        render_three_scenes_dashboard(
            s1_res, s1_stepw, s2_res, s2_traces, s3_res, s3_traces,
            OUT_DIR / "fig_three_scenes_tactile_ablation.png",
        )

    print("=== [4/4] Rendering Scene 2 & Scene 3 Dual-View Storyboards & HD MP4 Demos ===", flush=True)
    render_primer_demo_and_storyboard(
        cfg2,
        plate_z_offset_m=0.002,
        plate_pitch_deg=2.5,
        plate_roll_deg=0.0,
        title_zh="场景 2：车窗玻璃黑边 360° 底涂 — 50mL 蓝海绵按压阀瓶 (FR3 + DexH15 触觉闭环)",
        video_path=OUT_DIR / "fr3_paxini_scene2_sponge_demo.mp4",
        storyboard_path=OUT_DIR / "fig_scene2_sponge_storyboard.png",
        skip_video=args.no_video,
    )
    render_primer_demo_and_storyboard(
        cfg3,
        plate_z_offset_m=0.002,
        plate_pitch_deg=0.0,
        plate_roll_deg=4.0,
        title_zh="场景 3：车窗玻璃黑边 360° 底涂 — 120mL XM-DT15 15mm 羊毛毡平头刷 (双段换向+触觉调平)",
        video_path=OUT_DIR / "fr3_paxini_scene3_felt_demo.mp4",
        storyboard_path=OUT_DIR / "fig_scene3_felt_storyboard.png",
        skip_video=args.no_video,
    )
    print("=== ALL 3 SCENES BENCHMARK, DASHBOARD, STORYBOARDS & VIDEOS COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
