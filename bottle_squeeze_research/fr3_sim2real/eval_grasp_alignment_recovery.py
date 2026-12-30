"""
Adversarial Grasp-Misalignment & Tactile-Blindspot Torture Benchmark for Franka FR3 + PaXini DexH15.

Compares:
  - Baseline : Third-person RGB-D + Tactile/Wrench funnel only (`enable_palm_ibvs=False`, `enable_contact_audit_regrasp=False`)
  - Ours     : Eye-in-Hand Palm-Camera IBVS + Learned `GraspRefinementNet` (15 encoders + 327-taxel CoP
               + FR3 wrist wrench + optional palm IBVS, explicitly tolerant to 0-2 missing fingertips!)

All 10 scenarios run with `tactile_directional_pad_mask=True` (real PX6AX-GEN3 directional pad physics!):
  M01 : +28 mm lateral camera bias (bottle pushed toward thumb side)
  M02 : -26 mm lateral camera bias (bottle pushed toward 4-finger side)
  M03 : +20 mm vertical Z bias (hand approaches 20 mm too HIGH -> slips onto conical neck!)
  M04 : -18 mm vertical Z bias (hand approaches 18 mm too LOW -> pinky/ring miss collar!)
  M05 : -24 mm shallow depth bias (bottle sits 24 mm deeper than third-person camera reports)
  M06 : Combined (+24 mm lateral + +16 mm vertical Z) multi-axis extrinsic drift
  M07 : Combined (-22 mm lateral + -14 mm vertical Z + 25% random dead fingertip pad)
  M08 : Thin Ø58 mm bottle + +22 mm lateral bias
  M09 : Wide Ø72 mm bottle + +18 mm vertical Z bias
  M10 : Nominal pose + 2 permanently dead fingertips (Pinky + Middle = 0 N) -> verifies ZERO false regrasps & 0 deadlocks!

Outputs:
  - `results_paxini_h15/grasp_alignment_recovery_benchmark.json`
  - `results_paxini_h15/fig_paxini_grasp_alignment_recovery.png` (pure PIL publication figure)
  - `results_paxini_h15/fr3_paxini_h15_grasp_recovery_demo.mp4` (HD multi-view video with live Palm-IBVS & CoP HUD)
  - `results_paxini_h15/fig_paxini_grasp_recovery_storyboard.png` (6-panel visual storyboard)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_PAXINI_WORKCELL_CONFIG, PACKAGE_DIR, WorkcellConfig
from .deploy_real import run_episode
from .eval_and_visualize import compute_metrics
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .palm_camera_servoing import render_palm_ibvs_overlay
from .policies import PickAndCoatBottlePolicy

OUT_DIR = PACKAGE_DIR / "results_paxini_h15"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_misalignment_scenarios() -> List[Dict]:
    """
    Construct 10 real-world grasp misalignment & tactile-blindspot torture scenarios.
    Note: At nominal upright pick yaw (~-45 deg), `lat_vec_hf` maps roughly to (+0.78, +0.62, 0) in base XY
    and `approach_vec_hf` maps roughly to (-0.62, +0.78, 0) in base XY! We express biases directly in
    exact hand-frame (d_lat_m, d_dep_m, d_z_m) and project cleanly into base (dx, dy, dz)!
    """
    cfg = WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG)
    from .fr3_kinematics_mj import axis_angle_rotmat, desired_hand_flange_rotmat

    R_pick = desired_hand_flange_rotmat(cfg.hand_approach_yaw_rad) @ axis_angle_rotmat(
        np.array([0.0, 0.0, 1.0]), math.pi
    )
    app_vec_hf = np.array([0.095, 0.0, 0.075], dtype=np.float64)
    app_u_hf = app_vec_hf / float(np.linalg.norm(app_vec_hf))
    lat_u_hf = np.array([-0.075, 0.0, 0.095], dtype=np.float64) / float(np.linalg.norm(app_vec_hf))
    u_app_base = R_pick @ app_u_hf
    u_lat_base = R_pick @ lat_u_hf

    def _bias_xyz(lat_err_m: float, dep_err_m: float, z_err_m: float) -> Tuple[float, float, float]:
        # Bias added to `detected_xy` & `detected_base_z`:
        #   If detected_xy is shifted by `+lat_err * u_lat_base`, hand arrives offset laterally by `lat_err`!
        #   If detected_xy is shifted by `-dep_err * u_app_base`, hand stops shallow by `dep_err`!
        #   If detected_base_z is shifted by `+z_err`, hand arrives `z_err` too high!
        v = lat_err_m * u_lat_base - dep_err_m * u_app_base
        return (float(v[0]), float(v[1]), float(z_err_m))

    return [
        {
            "id": "M01",
            "label": "+28mm Lat",
            "desc": "+28mm lateral bias (thumb side)",
            "bias_m": _bias_xyz(+0.028, 0.0, 0.0),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8101,
        },
        {
            "id": "M02",
            "label": "-26mm Lat",
            "desc": "-26mm lateral bias (4-finger side)",
            "bias_m": _bias_xyz(-0.026, 0.0, 0.0),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8102,
        },
        {
            "id": "M03",
            "label": "+20mm High Z",
            "desc": "+20mm Z bias (neck slip risk)",
            "bias_m": _bias_xyz(0.0, 0.0, +0.020),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8103,
        },
        {
            "id": "M04",
            "label": "-18mm Low Z",
            "desc": "Bottle +18mm tray (hand 18mm low)",
            "bias_m": _bias_xyz(0.0, 0.0, -0.018),
            "table_z_shift_m": 0.018,
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8104,
        },
        {
            "id": "M05",
            "label": "-24mm Shallow",
            "desc": "24mm shallow depth bias",
            "bias_m": _bias_xyz(0.0, +0.024, 0.0),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8105,
        },
        {
            "id": "M06",
            "label": "+24Lat/+16Z",
            "desc": "+24mm lat + +16mm Z combined",
            "bias_m": _bias_xyz(+0.024, 0.0, +0.016),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (),
            "seed": 8106,
        },
        {
            "id": "M07",
            "label": "-22Lat/-14Z+Dead",
            "desc": "-22mm lat +14mm tray + dead ring",
            "bias_m": _bias_xyz(-0.022, 0.0, -0.014),
            "table_z_shift_m": 0.014,
            "r_scale": 1.0,
            "fill": 0.45,
            "dead_pads": (1,),
            "seed": 8107,
        },
        {
            "id": "M08",
            "label": "Ø58 +22mm Lat",
            "desc": "Thin Ø58mm bottle + 22mm lat",
            "bias_m": _bias_xyz(+0.022, 0.0, 0.0),
            "r_scale": 0.879,
            "fill": 0.55,
            "dead_pads": (),
            "seed": 8108,
        },
        {
            "id": "M09",
            "label": "Ø72 +18mm Z",
            "desc": "Wide Ø72mm bottle + 18mm Z",
            "bias_m": _bias_xyz(0.0, 0.0, +0.018),
            "r_scale": 1.091,
            "fill": 0.60,
            "dead_pads": (),
            "seed": 8109,
        },
        {
            "id": "M10",
            "label": "2 Dead Tips",
            "desc": "Nominal + 2 dead pads (no deadlock)",
            "bias_m": (0.0, 0.0, 0.0),
            "r_scale": 1.0,
            "fill": 0.50,
            "dead_pads": (0, 2),  # Pinky + Middle dead!
            "seed": 8110,
        },
    ]


def eval_single_scenario(sc: Dict, enable_ours: bool) -> Dict:
    cfg = copy.deepcopy(WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG))
    cfg.enable_palm_ibvs = bool(enable_ours)
    cfg.enable_contact_audit_regrasp = bool(enable_ours)

    dr = DomainRandomizationConfig(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.15, 1.15),
        cam_extrinsic_pos_std_m=0.0,
        cam_extrinsic_rot_std_rad=0.0,
        tactile_directional_pad_mask=True,
        tactile_noise_std_n=0.18,
        tactile_bias_std_n=0.15,
        wrist_force_noise_std_n=0.12,
        bottle_radius_scale=float(sc["r_scale"]),
        table_z_mismatch_m=float(sc.get("table_z_shift_m", 0.0)),
        forced_pickup_det_bias_m=tuple(float(v) for v in sc["bias_m"]),
        action_delay_steps_max=0,
    )
    bxy = (0.480, -0.255)
    env = MuJoCoFR3RH5DG2Backend(
        cfg=cfg,
        fill_ratio=float(sc["fill"]),
        dr_cfg=dr,
        enable_camera=True,
        update_visuals=False,
        start_mode="table_upright",
        bottle_pickup_xy=bxy,
        seed=int(sc["seed"]),
    )
    env.reset(fill_ratio=float(sc["fill"]), start_mode="table_upright", bottle_pickup_xy=bxy, bottle_yaw_rad=0.25)
    for dp in sc["dead_pads"]:
        env.episode_dead_pads[int(dp)] = True

    pol = PickAndCoatBottlePolicy(
        cfg=cfg,
        kin=env.kin,
        coat_mode="sim2real_neural",
        checkpoint_path=cfg.policy_checkpoint,
        return_bottle_after_coat=False,
    )
    logs = run_episode(env, pol, cfg, max_steps=680, verbose=False)
    met = compute_metrics(logs, cfg)
    # Check whether the bottle actually lifted, stayed well-aligned (nozzle clearance in [2.5, 22.0] mm),
    # and coated accurately without dropping, scraping, flying 30 mm high, or deadlocking!
    phases = logs["phase"]
    reached_coat = bool(np.any(phases == "COAT_ACTIVE"))
    max_tilt_coat = float(met.get("max_rel_tilt_deg", 90.0)) if reached_coat else 90.0
    min_clr = float(met["min_nozzle_clear_mm"]) if reached_coat else 0.0
    true_mid_z_mm = (float(cfg.pickup_table_z_m) + float(sc.get("table_z_shift_m", 0.0)) + 0.1130) * 1000.0
    grasp_z_err_mm = abs(float(pol.grasp_z_locked * 1000.0) - true_mid_z_mm)
    lifted_clean = bool(
        pol.is_done
        and pol.grasp_verified
        and reached_coat
        and met["mae_mm"] < 2.0
        and 2.5 <= min_clr <= 22.0
        and max_tilt_coat < 12.0
    )
    env.stop()
    return {
        "success": lifted_clean,
        "done": bool(pol.is_done),
        "grasp_verified": bool(pol.grasp_verified),
        "reached_coat": reached_coat,
        "mae_mm": round(float(met["mae_mm"]) if reached_coat else 9.99, 3),
        "pass_rate_pct": round(float(met["pass_rate_pct"]) if reached_coat else 0.0, 1),
        "min_clear_mm": round(min_clr, 2),
        "grasp_z_err_mm": round(grasp_z_err_mm, 1),
        "max_tilt_deg": round(max_tilt_coat, 2),
        "lat_trim_mm": round(float(pol.lateral_trim_m * 1000.0), 1),
        "z_trim_mm": round(float(pol.vertical_trim_m * 1000.0), 1),
        "adjust_count": int(pol.grasp_adjust_count),
        "audit_actions": [d.action for d in pol.grasp_audit_history],
    }


def render_comparison_figure(rows: List[Dict], out_png: Path) -> None:
    """Pure PIL publication-grade comparison dashboard (Baseline vs Palm-IBVS + GraspRefinementNet)."""
    W, H = 1480, 820
    img = Image.new("RGB", (W, H), (248, 250, 253))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(26, bold=True)
    f_sub = _load_font(16, bold=False)
    f_h2 = _load_font(18, bold=True)
    f_lbl = _load_font(14, bold=True)
    f_sm = _load_font(13, bold=False)

    # Header bar
    draw.rectangle([0, 0, W, 86], fill=(16, 29, 52))
    draw.text((28, 16), "PaXini DexH15 (GMH15-E) Grasp Pose Misalignment & Tactile-Blindspot Recovery Benchmark", fill=(255, 255, 255), font=f_title)
    draw.text((28, 52), "Baseline (3rd-Person RGB-D Only)  vs.  Ours (Eye-in-Hand Palm IBVS + Learned GraspRefinementNet, Directional Pad Masking ON)", fill=(182, 208, 240), font=f_sub)

    n = len(rows)
    base_succ = sum(1 for r in rows if r["baseline"]["success"])
    ours_succ = sum(1 for r in rows if r["ours"]["success"])
    base_mae = float(np.mean([r["baseline"]["mae_mm"] for r in rows if r["baseline"]["reached_coat"]])) if any(r["baseline"]["reached_coat"] for r in rows) else 9.99
    ours_mae = float(np.mean([r["ours"]["mae_mm"] for r in rows if r["ours"]["reached_coat"]])) if any(r["ours"]["reached_coat"] for r in rows) else 9.99
    max_adj = max(r["ours"]["adjust_count"] for r in rows)

    # KPI Cards
    kpis = [
        ("Baseline Success", f"{base_succ} / {n} ({100*base_succ/n:.0f}%)", (205, 62, 58)),
        ("Ours Success (IBVS + Net)", f"{ours_succ} / {n} ({100*ours_succ/n:.0f}%)", (22, 148, 86)),
        ("Ours Avg Coating MAE", f"{ours_mae:.2f} mm", (32, 102, 204)),
        ("Max Adjustments (Deadlock=0)", f"{max_adj} / 2  (M10 2-Dead-Tips: {'PASS' if rows[-1]['ours']['success'] else 'FAIL'})", (114, 68, 184)),
    ]
    cx = 28
    cw = 344
    for title, val, col in kpis:
        draw.rounded_rectangle([cx, 104, cx + cw, 178], radius=10, fill=(255, 255, 255), outline=(218, 226, 236), width=2)
        draw.rectangle([cx, 104, cx + 8, 178], fill=col)
        draw.text((cx + 20, 114), title, fill=(90, 104, 124), font=f_sm)
        draw.text((cx + 20, 138), val, fill=col, font=f_h2)
        cx += cw + 16

    # Left panel: Grouped Coating MAE Bar Chart (capped at 4.0 mm for visual clarity, FAIL marked explicitly!)
    px0, py0, px1, py1 = 28, 202, 920, 790
    draw.rounded_rectangle([px0, py0, px1, py1], radius=10, fill=(255, 255, 255), outline=(218, 226, 236), width=2)
    draw.text((px0 + 18, py0 + 14), "Post-Pickup Coating MAE (mm, lower better; FAIL = drop / nozzle-Z out of [2.5, 22] mm)", fill=(24, 36, 56), font=f_h2)

    # Legend cleanly on its own row below title (zero overlap!)
    draw.rectangle([px0 + 20, py0 + 42, px0 + 36, py0 + 56], fill=(214, 88, 78))
    draw.text((px0 + 42, py0 + 41), "Baseline (3rd-Person RGB-D Only)", fill=(50, 62, 80), font=f_sm)
    draw.rectangle([px0 + 280, py0 + 42, px0 + 296, py0 + 56], fill=(28, 152, 94))
    draw.text((px0 + 302, py0 + 41), "Ours (Palm IBVS + GraspRefinementNet)", fill=(50, 62, 80), font=f_sm)
    draw.rectangle([px0 + 585, py0 + 42, px0 + 601, py0 + 56], fill=(165, 38, 42))
    draw.text((px0 + 607, py0 + 41), "FAIL (dropped / high-Z / >2.0 mm)", fill=(150, 42, 42), font=f_sm)

    gx0, gy0, gx1, gy1 = px0 + 72, py0 + 82, px1 - 22, py1 - 74
    y_max = 4.0
    for tick in (0.0, 1.0, 2.0, 3.0, 4.0):
        yy = int(round(gy1 - (tick / y_max) * (gy1 - gy0)))
        is_lim = abs(tick - 2.0) < 1e-3
        col_g = (224, 150, 40) if is_lim else (232, 238, 244)
        draw.line([(gx0, yy), (gx1, yy)], fill=col_g, width=(2 if is_lim else 1))
        lbl = "2.0 Pass" if is_lim else f"{tick:.1f}"
        draw.text((px0 + 10, yy - 8), lbl, fill=(180, 105, 18) if is_lim else (95, 108, 126), font=f_sm)

    short_tags = {
        "M01": "+28 Lat",
        "M02": "-26 Lat",
        "M03": "+20 Z",
        "M04": "-18 Z",
        "M05": "-24 Dep",
        "M06": "+24L+16Z",
        "M07": "-22L-14Z",
        "M08": "Ø58+22L",
        "M09": "Ø72+18Z",
        "M10": "2 Dead",
    }
    slot_w = (gx1 - gx0) / float(n)
    bar_w = int(slot_w * 0.34)
    for idx, r in enumerate(rows):
        x_mid = gx0 + (idx + 0.5) * slot_w
        for j, (key, col_ok, col_fail) in enumerate((("baseline", (214, 88, 78), (165, 38, 42)), ("ours", (28, 152, 94), (190, 64, 52)))):
            d = r[key]
            val = min(y_max, float(d["mae_mm"])) if d["success"] else y_max
            bx0 = int(round(x_mid - bar_w - 2)) if j == 0 else int(round(x_mid + 2))
            bx1 = bx0 + bar_w
            by0 = int(round(gy1 - (val / y_max) * (gy1 - gy0)))
            draw.rectangle([bx0, by0, bx1, gy1], fill=(col_ok if d["success"] else col_fail))
            tag = f"{d['mae_mm']:.2f}" if d["success"] else "FAIL"
            t_col = (24, 36, 56) if d["success"] else (175, 28, 32)
            draw.text((bx0 + 1, max(gy0 - 16, by0 - 17)), tag, fill=t_col, font=f_sm)
        st_lbl = short_tags.get(r["id"], r["label"][:8])
        draw.text((int(x_mid - 16), gy1 + 10), r["id"], fill=(24, 36, 56), font=f_lbl)
        draw.text((int(x_mid - 28), gy1 + 28), st_lbl, fill=(80, 94, 114), font=f_sm)

    # Right panel: Per-Scenario Summary Table (showing Palm IBVS trim + GraspRefinementNet adjustments!)
    tx0, ty0, tx1, ty1 = 938, 202, W - 28, 790
    draw.rounded_rectangle([tx0, ty0, tx1, ty1], radius=10, fill=(255, 255, 255), outline=(218, 226, 236), width=2)
    draw.text((tx0 + 16, ty0 + 14), "Closed-Loop Recovery Telemetry (Ours)", fill=(24, 36, 56), font=f_h2)
    headers = [("ID", 16), ("Scenario", 60), ("Base", 224), ("Ours", 282), ("IBVS Trim", 342), ("Adj", 458)]
    draw.rectangle([tx0 + 10, ty0 + 48, tx1 - 10, ty0 + 76], fill=(235, 241, 249))
    for h_txt, dx in headers:
        draw.text((tx0 + dx, ty0 + 54), h_txt, fill=(24, 36, 56), font=f_lbl)

    ry = ty0 + 84
    row_h = 48
    for idx, r in enumerate(rows):
        if idx % 2 == 1:
            draw.rectangle([tx0 + 10, ry - 4, tx1 - 10, ry + row_h - 6], fill=(248, 251, 255))
        b_ok = r["baseline"]["success"]
        o_ok = r["ours"]["success"]
        draw.text((tx0 + 16, ry + 6), r["id"], fill=(24, 36, 56), font=f_lbl)
        draw.text((tx0 + 60, ry + 6), r["label"], fill=(48, 62, 82), font=f_sm)
        draw.text((tx0 + 224, ry + 6), "PASS" if b_ok else "FAIL", fill=(22, 148, 86) if b_ok else (195, 44, 44), font=f_lbl)
        draw.text((tx0 + 282, ry + 6), "PASS" if o_ok else "FAIL", fill=(22, 148, 86) if o_ok else (195, 44, 44), font=f_lbl)
        trim_s = f"L{r['ours']['lat_trim_mm']:+.0f} Z{r['ours']['z_trim_mm']:+.0f}mm"
        draw.text((tx0 + 342, ry + 6), trim_s, fill=(32, 92, 180), font=f_sm)
        draw.text((tx0 + 464, ry + 6), str(r["ours"]["adjust_count"]), fill=(88, 60, 160), font=f_lbl)
        ry += row_h

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def _draw_cop_and_audit_panel(
    w: int,
    h: int,
    obs,
    act,
    pol: PickAndCoatBottlePolicy,
) -> Image.Image:
    """Render live 327-taxel 5-fingertip CoP pads + GraspRefinementNet telemetry panel."""
    im = Image.new("RGB", (w, h), (16, 22, 34))
    draw = ImageDraw.Draw(im)
    f_h = _load_font(15, bold=True)
    f_s = _load_font(12, bold=False)

    draw.text((10, 6), "PX6AX-GEN3 327-Taxel CoP & Learned Audit", fill=(226, 238, 255), font=f_h)
    names = ("Pinky", "Ring", "Middle", "Index", "Thumb")
    pad_w = 50
    pad_h = 62
    gap = 10
    x0 = 14
    y0 = 34
    fn = np.asarray(obs.touch_normal_n, dtype=np.float64)
    cop = obs.touch_cop_uv if obs.touch_cop_uv is not None else np.zeros((5, 2))
    for i, nm in enumerate(names):
        px = x0 + i * (pad_w + gap)
        active = fn[i] >= 0.35
        fill_c = (28, 68, 52) if active else (34, 42, 56)
        out_c = (60, 220, 140) if active else (90, 102, 122)
        draw.rounded_rectangle([px, y0, px + pad_w, y0 + pad_h], radius=8, fill=fill_c, outline=out_c, width=2)
        # Crosshair
        cx = px + pad_w // 2
        cy = y0 + pad_h // 2
        draw.line([(px + 4, cy), (px + pad_w - 4, cy)], fill=(64, 82, 104), width=1)
        draw.line([(cx, y0 + 4), (cx, y0 + pad_h - 4)], fill=(64, 82, 104), width=1)
        if active:
            ux = int(round(cx + float(np.clip(cop[i, 0], -1.0, 1.0)) * (pad_w * 0.36)))
            vy = int(round(cy - float(np.clip(cop[i, 1], -1.0, 1.0)) * (pad_h * 0.36)))
            rad = int(np.clip(4 + 0.16 * fn[i], 4, 11))
            draw.ellipse([ux - rad, vy - rad, ux + rad, vy + rad], fill=(255, 168, 40), outline=(255, 240, 200), width=1)
        draw.text((px + 4, y0 + pad_h + 4), f"{nm}", fill=(205, 220, 240), font=f_s)
        draw.text((px + 4, y0 + pad_h + 19), f"{fn[i]:4.1f}N", fill=(110, 240, 170) if active else (130, 140, 155), font=f_s)

    # Telemetry box at bottom
    ty = y0 + pad_h + 42
    draw.rectangle([10, ty, w - 10, h - 8], fill=(24, 34, 52), outline=(60, 80, 112), width=1)
    aud = pol.last_grasp_audit
    aud_txt = f"Audit: {aud.action} (p={aud.ok_prob:.2f}, adj={pol.grasp_adjust_count}/2)" if aud is not None else "Audit: pending (waiting GRASP_CLOSE)"
    draw.text((16, ty + 6), f"Phase: {act.phase}", fill=(120, 225, 255), font=f_h)
    draw.text((16, ty + 27), f"Palm IBVS Trim: Lat={pol.lateral_trim_m*1000:+.1f}mm  Z={pol.vertical_trim_m*1000:+.1f}mm", fill=(255, 215, 120), font=f_s)
    draw.text((16, ty + 45), aud_txt, fill=(130, 245, 160), font=f_s)
    return im


def record_recovery_showcase(sc: Dict, out_mp4: Path, out_storyboard: Path) -> None:
    """Record HD multi-view video + 6-panel storyboard of severe misalignment recovery (M06: +24mm Lat + +16mm Z)."""
    import imageio.v2 as imageio

    cfg = copy.deepcopy(WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG))
    cfg.enable_palm_ibvs = True
    cfg.enable_contact_audit_regrasp = True

    dr = DomainRandomizationConfig(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.15, 1.15),
        cam_extrinsic_pos_std_m=0.0,
        cam_extrinsic_rot_std_rad=0.0,
        tactile_directional_pad_mask=True,
        tactile_noise_std_n=0.16,
        forced_pickup_det_bias_m=tuple(float(v) for v in sc["bias_m"]),
        action_delay_steps_max=0,
    )
    bxy = (0.480, -0.255)
    env = MuJoCoFR3RH5DG2Backend(
        cfg=cfg,
        fill_ratio=float(sc["fill"]),
        dr_cfg=dr,
        enable_camera=True,
        update_visuals=True,
        start_mode="table_upright",
        bottle_pickup_xy=bxy,
        seed=int(sc["seed"]),
    )
    env.reset(fill_ratio=float(sc["fill"]), start_mode="table_upright", bottle_pickup_xy=bxy, bottle_yaw_rad=0.25)
    pol = PickAndCoatBottlePolicy(
        cfg=cfg,
        kin=env.kin,
        coat_mode="sim2real_neural",
        checkpoint_path=cfg.policy_checkpoint,
        return_bottle_after_coat=False,
    )
    pol.reset(init_fill_prior=0.50)

    frames: List[np.ndarray] = []
    key_frames: Dict[str, np.ndarray] = {}
    obs = env.get_observation()
    f_hdr = _load_font(18, bold=True)
    last_palm_img: Optional[np.ndarray] = None

    for step in range(620):
        act = pol.act(obs)
        env.send_action(act)
        obs = env.get_observation()

        # Render every 2nd step (10 fps playback -> crisp smooth ~25s HD video)
        need_key = (
            ("01_scan" not in key_frames and act.phase == "MOVE_PREGRASP")
            or ("02_ibvs_start" not in key_frames and act.phase == "APPROACH_BOTTLE" and pol.last_palm_ibvs is not None and pol.last_palm_ibvs.valid)
            or ("03_ibvs_centered" not in key_frames and act.phase == "APPROACH_BOTTLE" and pol.approach_s < 0.42)
            or ("04_grasp_audit" not in key_frames and act.phase in ("GRASP_CLOSE", "IN_CAGE_NUDGE") and pol.phase_t >= 0.70)
            or ("05_lift_flip" not in key_frames and act.phase == "FLIP_180" and pol.phase_t >= 1.2)
            or ("06_coat" not in key_frames and act.phase == "COAT_ACTIVE" and pol.coat_policy.s_arc > 0.14)
        )
        if step % 2 == 0 or need_key:
            main_rgb = env.render_rgb(camera="cam_workcell", width=800, height=560)
            if obs.palm_rgb is not None and pol.last_palm_ibvs is not None:
                last_palm_img = render_palm_ibvs_overlay(obs.palm_rgb, pol.last_palm_ibvs, phase=act.phase)
            elif obs.palm_rgb is not None:
                last_palm_img = obs.palm_rgb.copy()
            elif last_palm_img is None:
                last_palm_img = np.full((240, 320, 3), 24, dtype=np.uint8)

            canvas = Image.new("RGB", (1152, 608), (12, 18, 30))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([0, 0, 1152, 40], fill=(16, 29, 52))
            draw.text(
                (16, 9),
                f"FR3 + PaXini DexH15 Closed-Loop Recovery | {sc['id']}: {sc['desc']} | t={obs.timestamp_s:5.1f}s | {act.phase}",
                fill=(245, 250, 255),
                font=f_hdr,
            )
            canvas.paste(Image.fromarray(main_rgb), (0, 44))
            canvas.paste(Image.fromarray(last_palm_img).resize((340, 255)), (806, 44))
            cop_panel = _draw_cop_and_audit_panel(340, 301, obs, act, pol)
            canvas.paste(cop_panel, (806, 303))
            frame_np = np.asarray(canvas, dtype=np.uint8)
            frames.append(frame_np)

            if "01_scan" not in key_frames and act.phase == "MOVE_PREGRASP":
                key_frames["01_scan"] = frame_np
            if "02_ibvs_start" not in key_frames and act.phase == "APPROACH_BOTTLE" and pol.last_palm_ibvs is not None and pol.last_palm_ibvs.valid:
                key_frames["02_ibvs_start"] = frame_np
            if "03_ibvs_centered" not in key_frames and act.phase == "APPROACH_BOTTLE" and pol.approach_s < 0.42:
                key_frames["03_ibvs_centered"] = frame_np
            if "04_grasp_audit" not in key_frames and act.phase in ("GRASP_CLOSE", "IN_CAGE_NUDGE") and pol.phase_t >= 0.70:
                key_frames["04_grasp_audit"] = frame_np
            if "05_lift_flip" not in key_frames and act.phase == "FLIP_180" and pol.phase_t >= 1.2:
                key_frames["05_lift_flip"] = frame_np
            if "06_coat" not in key_frames and act.phase == "COAT_ACTIVE" and pol.coat_policy.s_arc > 0.14:
                key_frames["06_coat"] = frame_np

        if pol.is_done:
            break

    env.stop()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out_mp4), fps=12, codec="libx264", quality=8) as writer:
        for fr in frames:
            writer.append_data(fr)

    # Assemble 2x3 Storyboard PNG
    keys = ["01_scan", "02_ibvs_start", "03_ibvs_centered", "04_grasp_audit", "05_lift_flip", "06_coat"]
    titles = [
        "1. Misaligned Pre-Grasp (+24mm Lat, +16mm Z Bias)",
        "2. Palm-Cam IBVS Detects Error in Free Air",
        "3. Palm-Cam IBVS Centered Before Contact",
        "4. GRASP_CLOSE + Learned Audit (327-Taxel CoP)",
        "5. Stable Lift & 180-deg Forearm Flip",
        "6. Closed-Loop Soft-Bottle L-Corner Coating",
    ]
    tw, th = 570, 300
    sb = Image.new("RGB", (tw * 3 + 24, th * 2 + 100), (14, 20, 32))
    sdraw = ImageDraw.Draw(sb)
    sdraw.text((20, 14), f"PaXini DexH15 Severe Grasp Misalignment Recovery Storyboard ({sc['id']}: {sc['desc']})", fill=(255, 255, 255), font=_load_font(22, bold=True))
    f_t = _load_font(15, bold=True)
    for idx, (k, ttl) in enumerate(zip(keys, titles)):
        r = idx // 3
        c = idx % 3
        px = 8 + c * (tw + 4)
        py = 56 + r * (th + 24)
        sdraw.text((px + 4, py), ttl, fill=(175, 215, 255), font=f_t)
        fr = key_frames.get(k, frames[-1] if frames else np.zeros((608, 1152, 3), dtype=np.uint8))
        resample_l = getattr(Image, "Resampling", Image).LANCZOS
        sb.paste(Image.fromarray(fr).resize((tw, th), resample_l), (px, py + 20))
    sb.save(out_storyboard)


def main():
    parser = argparse.ArgumentParser(description="Run PaXini DexH15 Grasp Misalignment & Tactile-Blindspot Benchmark")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    scenarios = build_misalignment_scenarios()
    rows: List[Dict] = []
    for sc in scenarios:
        print(f"[Benchmark] Running {sc['id']} ({sc['desc']})...", flush=True)
        res_base = eval_single_scenario(sc, enable_ours=False)
        res_ours = eval_single_scenario(sc, enable_ours=True)
        rows.append(
            {
                "id": sc["id"],
                "label": sc["label"],
                "desc": sc["desc"],
                "baseline": res_base,
                "ours": res_ours,
            }
        )
        print(
            f"  -> Baseline: {'PASS' if res_base['success'] else 'FAIL'} (MAE={res_base['mae_mm']:.2f}mm, clr={res_base['min_clear_mm']:.1f}mm, zErr={res_base['grasp_z_err_mm']:.1f}mm) | "
            f"Ours: {'PASS' if res_ours['success'] else 'FAIL'} (MAE={res_ours['mae_mm']:.2f}mm, clr={res_ours['min_clear_mm']:.1f}mm, zErr={res_ours['grasp_z_err_mm']:.1f}mm, trim=L{res_ours['lat_trim_mm']:+.1f}/Z{res_ours['z_trim_mm']:+.1f}mm, adj={res_ours['adjust_count']})",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_scenarios": len(rows),
        "baseline_success": sum(1 for r in rows if r["baseline"]["success"]),
        "ours_success": sum(1 for r in rows if r["ours"]["success"]),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "scenarios": rows,
    }
    json_p = OUT_DIR / "grasp_alignment_recovery_benchmark.json"
    json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    png_p = OUT_DIR / "fig_paxini_grasp_alignment_recovery.png"
    render_comparison_figure(rows, png_p)
    print(f"[Benchmark] Saved JSON -> {json_p} & PNG -> {png_p}", flush=True)

    if not args.no_video:
        sc_demo = [s for s in scenarios if s["id"] == "M06"][0]
        mp4_p = OUT_DIR / "fr3_paxini_h15_grasp_recovery_demo.mp4"
        sb_p = OUT_DIR / "fig_paxini_grasp_recovery_storyboard.png"
        print(f"[Benchmark] Recording HD showcase video & storyboard for {sc_demo['id']}...", flush=True)
        record_recovery_showcase(sc_demo, mp4_p, sb_p)
        print(f"[Benchmark] Saved video -> {mp4_p} & storyboard -> {sb_p}", flush=True)


if __name__ == "__main__":
    main()
