"""
Closed-Loop Sim-to-Real Evaluation, Benchmark Suite & HD Multi-View Video Renderer
for Franka FR3 (7-DoF) + Inspiring RH5DG2 (13-DoF) + 500 mL Soft Bottle.

Evaluates:
  1. Strategy Comparison on Unseen Noisy 8-Pad Tactile Conditions (35% residual fill, DR noise ON):
       - open_loop
       - reactive_tactile
       - physics_adaptive
       - sim2real_neural (tactile + FR3 weighing + delayed camera)
       - sim2real_neural (tactile + FR3 weighing ONLY, NO camera!)
  2. Cross-Condition Generalization Matrix (6 unseen bottle regimes under realistic DR sensor noise!):
       - 80% full (stiff air spring), 50% half, 20% empty (soft 400 mL air spring)
       - 50% soft wall (0.72x), 50% stiff wall (1.65x), 50% high viscosity (1.40x)
  3. Renders HD dual-view MP4 demonstration (`results/fr3_rh5dg2_sim2real_demo.mp4`) with live HUD
     (FR3 joint telemetry, 8-zone tactile bar graph, estimated vs true ΔP & bead width, phase label)
     AND crisp 6-stage storyboard + benchmark dashboard PNGs!
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_WORKCELL_CONFIG, PACKAGE_DIR, WorkcellConfig
from .deploy_real import run_episode
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .policies import PickAndCoatBottlePolicy, Sim2RealBottlePolicy
from .third_person_perception import render_detection_overlay

RESULTS_DIR = PACKAGE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def compute_metrics(logs: Dict[str, np.ndarray], cfg: WorkcellConfig) -> dict:
    phases = logs["phase"]
    act = (phases == "COAT_ACTIVE") & (logs["arm_speed_m_s"] > 0.002)
    w = logs["true_bead_width_mm"][act]
    s = logs["s_arc_mm"][act]
    target_w = float(cfg.target_bead_width_mm)

    mae = float(np.mean(np.abs(w - target_w))) if len(w) else 99.0
    cv_pct = float(100.0 * np.std(w) / max(0.1, np.mean(w))) if len(w) else 999.0
    pass_rate = float(100.0 * np.mean(np.abs(w - target_w) <= 0.20 * target_w)) if len(w) else 0.0
    corner = (s >= 62.0) & (s <= 108.0)
    corner_over = float(100.0 * max(0.0, np.max(w[corner]) - target_w) / target_w) if np.any(corner) else 0.0

    post = phases == "SUCKBACK_LIFT"
    dt = 1.0 / float(cfg.policy_hz)
    drool_ul = float(
        (np.sum(logs["true_flow_ml_s"][post]) * dt + (logs["true_pending_drool_ml"][-1] if len(logs["true_pending_drool_ml"]) else 0.0)) * 1000.0
    )
    p_min_post = float(np.min(logs["true_p_kpa"][post])) if np.any(post) else 0.0
    p_rmse = float(np.sqrt(np.mean((logs["est_p_kpa"][act] - logs["true_p_kpa"][act]) ** 2))) if np.any(act) else 0.0
    q_rmse = float(np.sqrt(np.mean((logs["est_flow_ml_s"][act] - logs["true_flow_ml_s"][act]) ** 2))) if np.any(act) else 0.0

    # Restrict tilt & nozzle clearance metrics to inverted coating phases after baseline lock
    coat_phases = np.isin(phases, ["DESCEND_ALIGN", "PRE_PRESSURIZE", "COAT_ACTIVE", "SUCKBACK_LIFT"])
    if np.any(coat_phases):
        max_tilt = float(np.max(logs["true_rel_tilt_deg"][coat_phases]))
        min_z_mm = float((np.min(logs["true_nozzle_pos_m"][coat_phases, 2]) - cfg.plate_top_z_m) * 1000.0)
    else:
        max_tilt = float(np.max(logs["true_rel_tilt_deg"])) if len(logs["true_rel_tilt_deg"]) else 0.0
        min_z_mm = float((np.min(logs["true_nozzle_pos_m"][:, 2]) - cfg.plate_top_z_m) * 1000.0) if len(logs["true_nozzle_pos_m"]) else 0.0

    # Weighing error: read right after WEIGH_HOVER transitions to DESCEND_ALIGN/PRE_PRESSURIZE
    true_fill0 = float(logs["true_fill_ratio"][0])
    post_weigh_idx = np.where(np.isin(phases, ["DESCEND_ALIGN", "PRE_PRESSURIZE"]))[0]
    w_idx = int(post_weigh_idx[0]) if len(post_weigh_idx) else min(14, len(logs["est_fill_ratio"]) - 1)
    est_fill_after_weigh = float(logs["est_fill_ratio"][w_idx])
    weigh_err_pct = abs(est_fill_after_weigh - true_fill0) * 100.0

    return {
        "mae_mm": round(mae, 3),
        "cv_pct": round(cv_pct, 2),
        "corner_overshoot_pct": round(corner_over, 2),
        "pass_rate_pct": round(pass_rate, 2),
        "end_drool_ul": round(drool_ul, 2),
        "p_min_suck_kpa": round(p_min_post, 3),
        "est_p_rmse_kpa": round(p_rmse, 3),
        "est_q_rmse_ml_s": round(q_rmse, 3),
        "weigh_err_pct": round(weigh_err_pct, 2),
        "max_rel_tilt_deg": round(max_tilt, 2),
        "min_nozzle_clear_mm": round(min_z_mm, 2),
    }


def _draw_line_chart(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    title: str,
    x_data_list: List[np.ndarray],
    y_data_list: List[np.ndarray],
    labels: List[str],
    colors: List[Tuple[int, int, int]],
    y_lim: Tuple[float, float],
    x_label: str,
    y_label: str,
    ref_line_y: float | None = None,
    band_y: Tuple[float, float] | None = None,
):
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
    draw.text((x0 + 14, y0 + 8), title, fill=(20, 42, 62), font=_load_font(17))

    px0, py0, px1, py1 = x0 + 62, y0 + 48, x1 - 20, y1 - 44
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)

    x_min = min(float(np.min(x)) for x in x_data_list if len(x))
    x_max = max(float(np.max(x)) for x in x_data_list if len(x))
    if x_max <= x_min + 1e-6:
        x_max = x_min + 1.0
    y_min, y_max = y_lim

    def _map(xv: float, yv: float) -> Tuple[int, int]:
        fx = (xv - x_min) / (x_max - x_min)
        fy = (yv - y_min) / (y_max - y_min)
        return (
            int(px0 + np.clip(fx, 0.0, 1.0) * (px1 - px0)),
            int(py1 - np.clip(fy, 0.0, 1.0) * (py1 - py0)),
        )

    # Tolerance band
    if band_y is not None:
        _, by_top = _map(x_min, band_y[1])
        _, by_bot = _map(x_min, band_y[0])
        draw.rectangle([px0 + 1, by_top, px1 - 1, by_bot], fill=(226, 248, 236))

    # Grid lines & ticks
    f_tick = _load_font(12)
    for k in range(5):
        yv = y_min + k * (y_max - y_min) / 4.0
        _, gy = _map(x_min, yv)
        draw.line([(px0, gy), (px1, gy)], fill=(232, 237, 243), width=1)
        draw.text((x0 + 10, gy - 7), f"{yv:4.1f}", fill=(75, 88, 102), font=f_tick)
    for k in range(5):
        xv = x_min + k * (x_max - x_min) / 4.0
        gx, _ = _map(xv, y_min)
        draw.line([(gx, py0), (gx, py1)], fill=(232, 237, 243), width=1)
        draw.text((gx - 14, py1 + 5), f"{xv:.0f}", fill=(75, 88, 102), font=f_tick)

    if ref_line_y is not None:
        _, ry = _map(x_min, ref_line_y)
        for sx in range(px0, px1, 10):
            draw.line([(sx, ry), (min(px1, sx + 5), ry)], fill=(45, 55, 72), width=2)

    # Curves
    for xd, yd, col in zip(x_data_list, y_data_list, colors):
        if len(xd) < 2:
            continue
        pts = [_map(float(a), float(b)) for a, b in zip(xd, yd)]
        draw.line(pts, fill=col, width=3)

    # Legend
    lx, ly = px0 + 10, py0 + 8
    f_leg = _load_font(13)
    for lbl, col in zip(labels, colors):
        draw.rectangle([lx, ly + 3, lx + 16, ly + 11], fill=col)
        draw.text((lx + 22, ly - 1), lbl, fill=(30, 40, 52), font=f_leg)
        ly += 19

    draw.text((int(0.5 * (px0 + px1)) - 45, y1 - 24), x_label, fill=(40, 55, 70), font=_load_font(13))
    draw.text((x0 + 14, y0 + 30), y_label, fill=(70, 82, 95), font=_load_font(12))


def render_evaluation_dashboard(
    strategy_logs: Dict[str, Dict[str, np.ndarray]],
    strategy_metrics: Dict[str, dict],
    gen_results: List[Tuple[str, dict]],
    cfg: WorkcellConfig,
    out_png: Path,
):
    """Render clean 2x2 quantitative Sim-to-Real benchmark dashboard with pure PIL (zero matplotlib ABI risk)."""
    W, H = 1480, 960
    canvas = Image.new("RGB", (W, H), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)

    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    draw.rectangle([0, 0, W, 64], fill=(18, 45, 66))
    banner_txt = (
        "Franka FR3 (7-DoF) + PaXini DexH15 (GMH15-E, 7电机/15关节) 软瓶涂布 Sim-to-Real 闭环评测总表（5指尖触觉+磁编 + FR3称重 + 20 Hz）"
        if is_paxini
        else "Franka FR3 (7-DoF) + RH5DG2 (13-DoF) 软瓶涂布 Sim-to-Real 闭环评测总表（8触觉垫 + FR3称重 + 20 Hz 零特权状态）"
    )
    draw.text(
        (24, 15),
        banner_txt,
        fill=(255, 255, 255),
        font=_load_font(20 if is_paxini else 22),
    )

    # Panel (a): Bead width along L-corner arc (35% fill, noisy 8-pad DR!)
    st_keys = ["open_loop", "reactive_tactile", "physics_adaptive", "sim2real_neural"]
    st_names = ["开环固定挤压", "纯反应式触觉PI", "物理自适应前瞻", "Sim2Real 神经触觉前瞻 (Ours)"]
    st_cols = [(200, 62, 62), (217, 130, 24), (37, 99, 235), (15, 138, 128)]
    xs, ys, lbls = [], [], []
    for k, nm in zip(st_keys, st_names):
        lg = strategy_logs[k]
        m = (lg["phase"] == "COAT_ACTIVE") & (lg["arm_speed_m_s"] > 0.002)
        xs.append(lg["s_arc_mm"][m])
        ys.append(lg["true_bead_width_mm"][m])
        lbls.append(f"{nm} (MAE={strategy_metrics[k]['mae_mm']:.2f}mm)")
    _draw_line_chart(
        canvas,
        (20, 82, 730, 505),
        "(a) L 型圆角沿程线宽对比（35% 余量, 5指尖 PX6AX-GEN3 含真实噪声）"
        if is_paxini
        else "(a) L 型圆角沿程线宽对比（35% 余量, 8触觉垫含真实噪声）",
        xs, ys, lbls, st_cols,
        y_lim=(0.0, 16.0),
        x_label="路径弧长 s (mm)",
        y_label="线宽 (mm)",
        ref_line_y=cfg.target_bead_width_mm,
        band_y=(cfg.target_bead_width_mm * 0.8, cfg.target_bead_width_mm * 1.2),
    )

    # Panel (b): Zero-lag TactileProprioFlowNet Pressure Tracking (Est vs True)
    lg_nn = strategy_logs["sim2real_neural"]
    t_arr = lg_nn["t"]
    _draw_line_chart(
        canvas,
        (750, 82, 1460, 505),
        f"(b) {'5指尖触觉+磁编' if is_paxini else '8触觉垫'}盲态内压估计精度 (RMSE={strategy_metrics['sim2real_neural']['est_p_rmse_kpa']:.2f} kPa, 含终点回吸)",
        [t_arr, t_arr],
        [lg_nn["true_p_kpa"], lg_nn["est_p_kpa"]],
        ["真实瓶内表压 ΔP (仅仿真真值)", "Sim2Real 神经估计 ΔP_hat (仅外部触觉+关节角)"],
        [(30, 64, 175), (15, 138, 128)],
        y_lim=(-1.0, 8.0),
        x_label="时间 t (s)",
        y_label="表压 (kPa)",
        ref_line_y=0.0,
    )

    # Panel (c): Bar chart — Generalization across 6 unseen bottle regimes (MAE & Pass Rate)
    bx0, by0, bx1, by1 = 20, 525, 860, 940
    draw.rectangle([bx0, by0, bx1, by1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
    draw.text((bx0 + 14, by0 + 10), "(c) 跨 6 组未见瓶况（余量/壁刚度/黏度 + 真实噪声）Sim2Real 泛化表现", fill=(20, 42, 62), font=_load_font(17))
    px0, py0, px1, py1 = bx0 + 55, by0 + 56, bx1 - 24, by1 - 68
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)
    n_g = len(gen_results)
    slot = (px1 - px0) / max(1, n_g)
    y_max_bar = max(2.5, max(m["mae_mm"] for _, m in gen_results) * 1.28)
    for k in range(5):
        yv = k * y_max_bar / 4.0
        gy = int(py1 - (yv / y_max_bar) * (py1 - py0))
        draw.line([(px0, gy), (px1, gy)], fill=(232, 237, 243), width=1)
        draw.text((bx0 + 8, gy - 7), f"{yv:.1f}", fill=(75, 88, 102), font=_load_font(12))
    for i, (tag, met) in enumerate(gen_results):
        cx = int(px0 + (i + 0.5) * slot)
        bw = int(slot * 0.48)
        bh = int((met["mae_mm"] / y_max_bar) * (py1 - py0))
        col = (15, 138, 128) if met["mae_mm"] <= 1.1 else (37, 99, 235)
        draw.rectangle([cx - bw // 2, py1 - bh, cx + bw // 2, py1], fill=col)
        draw.text((cx - 24, py1 - bh - 34), f"{met['mae_mm']:.2f}mm", fill=(20, 40, 60), font=_load_font(13))
        draw.text((cx - 24, py1 - bh - 18), f"{met['pass_rate_pct']:.0f}%", fill=(15, 118, 110), font=_load_font(12))
        draw.text((cx - 46, py1 + 8), tag, fill=(35, 45, 58), font=_load_font(12))
    draw.text((bx0 + 12, by0 + 32), "MAE (mm ↓)", fill=(70, 82, 95), font=_load_font(12))

    # Panel (d): Compact Engineering Summary Table
    tx0, ty0, tx1, ty1 = 880, 525, 1460, 940
    draw.rectangle([tx0, ty0, tx1, ty1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
    draw.text((tx0 + 14, ty0 + 10), "(d) 关键 Sim-to-Real 指标汇总（含纯触觉无相机消融）", fill=(20, 42, 62), font=_load_font(17))

    headers = ["策略", "MAE(mm)", "合格率%", "圆角过冲%", "尾滴(uL)", "最大倾角°"]
    col_xs = [tx0 + 16, tx0 + 205, tx0 + 282, tx0 + 355, tx0 + 440, tx0 + 510]
    y_row = ty0 + 50
    draw.rectangle([tx0 + 10, y_row - 4, tx1 - 10, y_row + 24], fill=(232, 240, 246))
    for cx, h in zip(col_xs, headers):
        draw.text((cx, y_row), h, fill=(20, 42, 62), font=_load_font(13))
    y_row += 34

    row_items = [
        ("开环固定挤压", strategy_metrics["open_loop"]),
        ("纯反应式触觉 PI", strategy_metrics["reactive_tactile"]),
        ("物理自适应前瞻", strategy_metrics["physics_adaptive"]),
        ("Ours (纯触觉无相机)", strategy_metrics["sim2real_tactile_only"]),
        ("Ours (触觉+称重+相机)", strategy_metrics["sim2real_neural"]),
    ]
    for idx, (rname, m) in enumerate(row_items):
        bg = (232, 248, 245) if idx >= 3 else ((248, 250, 252) if idx % 2 else (255, 255, 255))
        draw.rectangle([tx0 + 10, y_row - 4, tx1 - 10, y_row + 24], fill=bg)
        vals = [
            rname,
            f"{m['mae_mm']:.2f}",
            f"{m['pass_rate_pct']:.1f}",
            f"{m['corner_overshoot_pct']:.1f}",
            f"{m['end_drool_ul']:.1f}",
            f"{m['max_rel_tilt_deg']:.1f}",
        ]
        for j, (cx, val) in enumerate(zip(col_xs, vals)):
            fg = (12, 110, 102) if (idx >= 3 and j in (0, 1, 2)) else (30, 40, 52)
            draw.text((cx, y_row), val, fill=fg, font=_load_font(13))
        y_row += 34

    # Hardware-readiness footnote
    y_note = y_row + 18
    notes = (
        [
            "• 机械臂: 真实 fr3.urdf 7-DoF + 17.5mm PPA-CF 转接法兰 (franky.Affine)",
            "• 灵巧手: 真实 PaXini DexH15 (GMH15-E) 7电机/15关节, 100% 满足 [0,10000] 限位",
            "• 观测量: 仅用 5指尖 PX6AX-GEN3 触觉(无掌心)+15路关节角+FR3称重 (零特权)",
            "• 上真机: deploy_real.py --config workcell_config_paxini_h15.json --mode dry-run",
        ]
        if is_paxini
        else [
            "• 机械臂: 真实 fr3.urdf 7-DoF (franky.Affine + CartesianImpedance / Joint)",
            "• 灵巧手: 真实 RH5DG2 13-DoF + 5连动，100% 满足 registers.hpp 硬件限位",
            "• 观测量: 仅用 5指尖+3掌垫触觉、13路关节角、FR3 腕力称重 (零特权信息)",
            "• 上真机: deploy_real.py --mode live --fr3-ip <IP> --auto-approach",
        ]
    )
    for line in notes:
        draw.text((tx0 + 16, y_note), line, fill=(55, 70, 85), font=_load_font(13))
        y_note += 24

    canvas.save(out_png)
    print(f"[Saved] Evaluation dashboard -> {out_png}")


def render_hd_demo_video_and_storyboard(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    fill_ratio: float = 0.40,
    out_mp4: Path = RESULTS_DIR / "fr3_rh5dg2_sim2real_demo.mp4",
    out_story: Path = RESULTS_DIR / "fig_fr3_sim2real_storyboard.png",
):
    """Render HD dual-view (full FR3 workcell + hand/bottle close-up) MP4 video + 6-stage storyboard."""
    print(f"\n[Render] Rendering HD dual-view FR3+RH5DG2 Sim-to-Real demo (fill={int(fill_ratio*100)}%)...")
    env = MuJoCoFR3RH5DG2Backend(
        cfg=cfg,
        fill_ratio=fill_ratio,
        viscosity_scale=1.0,
        wall_stiffness_scale=1.0,
        dr_cfg=DomainRandomizationConfig(enabled=True),
        enable_camera=True,
        update_visuals=True,
        seed=2026,
    )
    pol = Sim2RealBottlePolicy(cfg=cfg, kin=env.kin, mode="sim2real_neural", checkpoint_path=ckpt_path, device="cpu")
    pol.reset()
    obs = env.get_observation()

    renderer = mujoco.Renderer(env.model, height=480, width=640)

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x600", "-pix_fmt", "rgb24", "-r", "20", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    n_frames = 0
    story_frames: Dict[str, Tuple[str, np.ndarray]] = {}
    phase_cn = {
        "WEIGH_HOVER": "阶段1: FR3悬停称重与触觉零偏标定",
        "DESCEND_ALIGN": "阶段2: FR3精准下降对准起涂点",
        "PRE_PRESSURIZE": "阶段3: 起流前触觉预加压",
        "COAT_ACTIVE": "阶段4: L型圆角前瞻协同涂布",
        "SUCKBACK_LIFT": "阶段5: 主动负压回吸断滴并抬臂",
        "DONE": "阶段6: 涂布完成（持稳零尾滴）",
    }

    f_title = _load_font(20)
    f_hud = _load_font(15)
    f_small = _load_font(13)

    try:
        for step in range(240):
            act = pol.act(obs)
            env.send_action(act)
            obs = env.get_observation()
            priv = env.get_privileged_state()

            renderer.update_scene(env.data, camera="cam_workcell")
            img_w = renderer.render().copy()
            renderer.update_scene(env.data, camera="cam_hand_closeup")
            img_c = renderer.render().copy()

            # Compose 1280x600 HD frame (top 480px dual view + bottom 120px real-time telemetry HUD)
            frame_im = Image.new("RGB", (1280, 600), (16, 24, 36))
            frame_im.paste(Image.fromarray(img_w), (0, 0))
            frame_im.paste(Image.fromarray(img_c), (640, 0))
            draw = ImageDraw.Draw(frame_im)
            draw.line([(640, 0), (640, 480)], fill=(230, 236, 242), width=3)

            # Camera badges
            hand_tag = "PaXini DexH15 (7电机/15自由度)" if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15" else "RH5DG2 (13-DoF)"
            draw.rectangle([12, 10, 265, 38], fill=(15, 28, 44))
            draw.text((22, 14), "全景: Franka FR3 (7-DoF) 工作台", fill=(235, 245, 255), font=f_small)
            draw.rectangle([652, 10, 960, 38], fill=(15, 28, 44))
            draw.text((662, 14), f"特写: {hand_tag} 持-挤解耦", fill=(235, 245, 255), font=f_small)

            # Bottom HUD
            p_label = phase_cn.get(act.phase, act.phase)
            draw.text((20, 492), f"t = {obs.timestamp_s:4.2f} s  |  {p_label}", fill=(56, 217, 192), font=f_title)
            draw.text(
                (20, 526),
                f"FR3 称重初值 α0={pol.est_fill_init*100:4.1f}%  |  神经估压 ΔP_hat={act.est_p_kpa:+4.2f} kPa (真值 {priv['p_kpa']:+4.2f})  |  "
                f"估流 Q_hat={act.est_flow_ml_s:.2f} mL/s (真值 {priv['flow_ml_s']:.2f})",
                fill=(232, 238, 246),
                font=f_hud,
            )
            draw.text(
                (20, 554),
                f"实际线宽 w={priv['bead_width_mm']:4.1f} mm (目标 {cfg.target_bead_width_mm:.1f})  |  "
                f"挤压指令 s={act.squeeze_level:+.2f}  |  持握锁紧 h={act.hold_level:.2f}  |  瓶倾角={priv['rel_tilt_deg']:.1f}°  |  "
                f"弧长={act.extra.get('s_arc_mm', 0.0):5.1f} mm",
                fill=(195, 210, 226),
                font=f_hud,
            )

            # Right-side live tactile bar chart (5-tip PX6AX-GEN3 for DexH15; 8-zone for RH5DG2)
            bx0 = 960
            is_px_vid = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
            if is_px_vid:
                draw.text((bx0, 492), "5指尖 PX6AX-GEN3 触觉 (N) [无掌心]", fill=(180, 215, 235), font=f_small)
                t_vals = obs.touch_normal_n
                t_lbls = ["小", "无", "中", "食", "拇"]
                bar_step = 56
            else:
                draw.text((bx0, 492), "8区真实触觉力 (N): 5指尖 + 3掌垫", fill=(180, 215, 235), font=f_small)
                t_vals = np.concatenate([obs.touch_normal_n, obs.palm_normal_n])
                t_lbls = ["小", "无", "中", "食", "拇", "P1", "P2", "P3"]
                bar_step = 38
            for i, (val, tl) in enumerate(zip(t_vals, t_lbls)):
                x_bar = bx0 + i * bar_step
                h_bar = int(np.clip(val / (30.0 if is_px_vid else 22.0), 0.0, 1.0) * 56)
                col = (45, 212, 191) if i in (0, 1) else ((251, 146, 60) if i in (2, 3, 4) else (96, 165, 250))
                bw_t = 32 if is_px_vid else 24
                draw.rectangle([x_bar, 574 - h_bar, x_bar + bw_t, 574], fill=col)
                draw.rectangle([x_bar, 518, x_bar + bw_t, 574], outline=(80, 96, 116), width=1)
                draw.text((x_bar + 6, 578), tl, fill=(210, 220, 232), font=f_small)

            arr = np.asarray(frame_im)
            proc.stdin.write(arr.tobytes())
            n_frames += 1

            # Capture 6 key storyboard milestones
            s_mm = float(act.extra.get("s_arc_mm", 0.0))
            if act.phase == "WEIGH_HOVER" and "1_weigh" not in story_frames and step >= 8:
                story_frames["1_weigh"] = ("1. FR3悬停称重", arr.copy())
            elif act.phase == "PRE_PRESSURIZE" and "2_pre" not in story_frames and act.squeeze_level >= 0.35:
                story_frames["2_pre"] = ("2. 起流前触觉预压", arr.copy())
            elif act.phase == "COAT_ACTIVE" and "3_leg1" not in story_frames and s_mm >= 35.0:
                story_frames["3_leg1"] = ("3. 直线段稳态挤出", arr.copy())
            elif act.phase == "COAT_ACTIVE" and "4_corner" not in story_frames and s_mm >= 84.0:
                story_frames["4_corner"] = ("4. 90°圆角前瞻泄压", arr.copy())
            elif act.phase == "COAT_ACTIVE" and "5_leg2" not in story_frames and s_mm >= 140.0:
                story_frames["5_leg2"] = ("5. 弯后直线均匀涂布", arr.copy())
            elif act.phase == "SUCKBACK_LIFT" and "6_suck" not in story_frames and act.squeeze_level <= -0.14:
                story_frames["6_suck"] = ("6. 主动回吸断滴抬臂", arr.copy())

            if pol.is_done:
                raw_last = arr.tobytes()
                for _ in range(15):
                    proc.stdin.write(raw_last)
                    n_frames += 1
                break
    finally:
        renderer.close()
        env.stop()
        proc.stdin.close()
        proc.wait()
    print(f"[Saved] HD Sim-to-Real demo video ({n_frames} frames @ 20 fps) -> {out_mp4}")

    # Compose 3x2 Storyboard PNG
    if len(story_frames) >= 4:
        keys = sorted(story_frames.keys())[:6]
        cw, ch = 600, 300
        sb = Image.new("RGB", (cw * 2 + 24, ch * 3 + 96), (255, 255, 255))
        d = ImageDraw.Draw(sb)
        sb_title = (
            "Franka FR3 (7-DoF) + PaXini DexH15 (GMH15-E) 软瓶涂布 Sim-to-Real 全流程 6 阶段实拍"
            if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
            else "Franka FR3 (7-DoF) + RH5DG2 (13-DoF) 软瓶涂布 Sim-to-Real 全流程 6 阶段实拍"
        )
        d.text(
            (18, 14),
            sb_title,
            fill=(18, 42, 64),
            font=_load_font(22),
        )
        for idx, k in enumerate(keys):
            title, fr = story_frames[k]
            row, col = divmod(idx, 2)
            x0 = 8 + col * (cw + 8)
            y0 = 54 + row * (ch + 12)
            im_small = Image.fromarray(fr).resize((cw, ch - 26), getattr(Image, "Resampling", Image).LANCZOS)
            d.rectangle([x0, y0, x0 + cw, y0 + 26], fill=(235, 242, 248))
            d.text((x0 + 10, y0 + 4), title, fill=(15, 95, 95), font=_load_font(15))
            sb.paste(im_small, (x0, y0 + 26))
        sb.save(out_story)
        print(f"[Saved] 6-stage storyboard -> {out_story}")


def render_pick_and_coat_demo_video_and_storyboard(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    fill_ratio: float = 0.50,
    bottle_xy: Tuple[float, float] = (0.485, -0.255),
    bottle_yaw: float = 0.45,
    out_mp4: Path = RESULTS_DIR / "fr3_rh5dg2_pick_and_coat_demo.mp4",
    out_story: Path = RESULTS_DIR / "fig_fr3_pick_and_coat_storyboard.png",
):
    """
    Render HD dual-view MP4 + 8-stage storyboard of the FULL AUTONOMOUS pipeline:
      Third-Person RGB-D Scan -> Wide-Aperture Tactile-Guarded Pickup -> Lift -> 180-deg Flip
      -> FR3 Weigh -> L-Corner Coating -> Active Suck-Back -> Upright Return & Release!
    """
    print(f"\n[Render] Rendering FULL AUTONOMOUS pick-flip-weigh-coat-return HD demo (fill={int(fill_ratio*100)}%)...")
    dr_demo = DomainRandomizationConfig(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.15, 1.15),
        cam_extrinsic_pos_std_m=0.004,
        cam_extrinsic_rot_std_rad=0.012,
        action_delay_steps_max=0,
    )
    env = MuJoCoFR3RH5DG2Backend(
        cfg=cfg,
        fill_ratio=fill_ratio,
        viscosity_scale=1.0,
        wall_stiffness_scale=1.0,
        dr_cfg=dr_demo,
        enable_camera=True,
        update_visuals=True,
        start_mode="table_upright",
        bottle_pickup_xy=bottle_xy,
        seed=2027,
    )
    env.reset(
        fill_ratio=fill_ratio,
        viscosity_scale=1.0,
        wall_stiffness_scale=1.0,
        start_mode="table_upright",
        bottle_pickup_xy=bottle_xy,
        bottle_yaw_rad=bottle_yaw,
    )
    pol = PickAndCoatBottlePolicy(
        cfg=cfg,
        kin=env.kin,
        coat_mode="sim2real_neural",
        checkpoint_path=ckpt_path,
        device="cpu",
        enable_weighing=True,
        enable_camera_adapt=True,
        return_bottle_after_coat=True,
    )
    pol.reset()
    obs = env.get_observation()

    renderer = mujoco.Renderer(env.model, height=480, width=640)

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x600", "-pix_fmt", "rgb24", "-r", "20", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    n_frames = 0
    story_frames: Dict[str, Tuple[str, np.ndarray]] = {}
    phase_cn = {
        "SCAN_DETECT": "1. 第三视角 RGB-D 扫描检测立置软瓶（粗标定相机）",
        "MOVE_PREGRASP": "2. 高空避障移至张手预抓取位（150 mm 开口）",
        "APPROACH_BOTTLE": "3. 触觉守护斜向逼近（吸收 ±10 mm 粗标定误差）",
        "GRASP_CLOSE": "4. 软瓶自对中包络锁紧（小指/无名指锁瓶肩）",
        "LIFT_UPRIGHT": "5. 垂直抬离桌面至安全翻转高度",
        "FLIP_180": "6. FR3 腕部 180° 平滑翻转（立置→倒置涂覆）",
        "TRANSPORT_TO_PLATE": "7. 移载倒置软瓶至 L 型涂覆台上方",
        "WEIGH_HOVER": "8. FR3 悬停称重识别余量与触觉零偏标定",
        "DESCEND_ALIGN": "9. 精准下降对准 L 型起涂点",
        "PRE_PRESSURIZE": "10. 起流前触觉预加压",
        "COAT_ACTIVE": "11. L 型圆角前瞻闭环协同涂布",
        "SUCKBACK_LIFT": "12. 主动负压回吸断滴抬臂",
        "RETURN_LIFT": "13. 涂布完成重新稳持并抬高回程",
        "RETURN_FLIP": "14. 腕部 180° 翻转回正立姿",
        "RETURN_PLACE": "15. 平稳落回桌面取放区",
        "RETURN_RELEASE": "16. 张手释放并安全斜向撤离",
        "DONE": "全流程自主抓-翻-称-涂-放完成！",
    }

    f_title = _load_font(20)
    f_hud = _load_font(15)
    f_small = _load_font(13)

    det_snap = obs.bottle_detection
    try:
        for step in range(740):
            act = pol.act(obs)
            env.send_action(act)
            obs = env.get_observation()
            priv = env.get_privileged_state()
            if obs.bottle_detection is not None and obs.bottle_detection.valid:
                det_snap = obs.bottle_detection

            renderer.disable_depth_rendering()
            renderer.update_scene(env.data, camera="cam_workcell")
            img_w = renderer.render().copy()

            in_coat = act.phase in ("WEIGH_HOVER", "DESCEND_ALIGN", "PRE_PRESSURIZE", "COAT_ACTIVE", "SUCKBACK_LIFT")
            has_overlay = False
            if in_coat:
                renderer.update_scene(env.data, camera="cam_hand_closeup")
                img_r = renderer.render().copy()
                ht = "PaXini DexH15" if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15" else "RH5DG2"
                r_badge = f"特写视角: {ht} 持-挤解耦闭环涂布"
            else:
                renderer.update_scene(env.data, camera="cam_third_person")
                img_r = renderer.render().copy()
                if act.phase in ("SCAN_DETECT", "MOVE_PREGRASP", "APPROACH_BOTTLE") and det_snap is not None:
                    img_r = render_detection_overlay(img_r, det_snap, env.tp_calib, cfg, title="D455 RGB-D")
                    r_badge = ""
                    has_overlay = True
                else:
                    r_badge = "第三视角 RGB-D 相机实时画面 (D455)"

            frame_im = Image.new("RGB", (1280, 600), (16, 24, 36))
            frame_im.paste(Image.fromarray(img_w), (0, 0))
            frame_im.paste(Image.fromarray(img_r), (640, 0))
            draw = ImageDraw.Draw(frame_im)
            draw.line([(640, 0), (640, 480)], fill=(230, 236, 242), width=3)

            ht_short = "PaXini DexH15" if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15" else "RH5DG2"
            draw.rectangle([12, 10, 330, 38], fill=(15, 28, 44))
            draw.text((22, 14), f"全景: FR3 (7-DoF) + {ht_short} 工作站", fill=(235, 245, 255), font=f_small)
            if not has_overlay:
                draw.rectangle([652, 10, 965, 38], fill=(15, 28, 44))
                draw.text((662, 14), r_badge, fill=(235, 245, 255), font=f_small)

            p_label = phase_cn.get(act.phase, act.phase)
            draw.text((20, 492), f"t = {obs.timestamp_s:5.2f} s  |  {p_label}", fill=(56, 217, 192), font=f_title)
            if in_coat:
                line1 = (
                    f"FR3称重 α0={pol.est_fill_init*100:4.1f}%  |  估压 ΔP_hat={act.est_p_kpa:+4.2f} kPa (真值 {priv['p_kpa']:+4.2f})  |  "
                    f"估流 Q_hat={act.est_flow_ml_s:.2f} mL/s (真值 {priv['flow_ml_s']:.2f})"
                )
                line2 = (
                    f"线宽 w={priv['bead_width_mm']:4.1f} mm (目标 {cfg.target_bead_width_mm:.1f})  |  "
                    f"挤压 s={act.squeeze_level:+.2f}  |  持握 h={act.hold_level:.2f}  |  "
                    f"弧长={act.extra.get('s_arc_mm', 0.0):5.1f} mm"
                )
            else:
                det_err_mm = float(np.linalg.norm(pol.detected_xy - np.asarray(bottle_xy)) * 1000.0)
                line1 = (
                    f"第三视角检测瓶心 XY=({pol.detected_xy[0]*1000:5.1f}, {pol.detected_xy[1]*1000:6.1f}) mm "
                    f"(粗标定误差 {det_err_mm:4.1f} mm)  |  姿态={'立置' if pol.detected_upright else '倒置'}"
                )
                if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15":
                    line2 = (
                        f"触觉抓握确认={'已锁紧' if pol.grasp_verified else '进行中'}  |  "
                        f"持握 h={act.hold_level:.2f}  |  挤压 s={act.squeeze_level:+.2f}  |  "
                        f"5指尖 PX6AX 总力={obs.touch_normal_n.sum():4.1f} N (无掌心)"
                    )
                else:
                    line2 = (
                        f"触觉抓握确认={'已锁紧' if pol.grasp_verified else '进行中'}  |  "
                        f"持握 h={act.hold_level:.2f}  |  挤压 s={act.squeeze_level:+.2f}  |  "
                        f"指尖总力={obs.touch_normal_n.sum():4.1f} N  掌垫力={obs.palm_normal_n.sum():4.1f} N"
                    )
            draw.text((20, 526), line1, fill=(232, 238, 246), font=f_hud)
            draw.text((20, 554), line2, fill=(195, 210, 226), font=f_hud)

            bx0 = 960
            is_px_vid2 = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
            if is_px_vid2:
                draw.text((bx0, 492), "5指尖 PX6AX-GEN3 触觉 (N) [无掌心]", fill=(180, 215, 235), font=f_small)
                t_vals = obs.touch_normal_n
                t_lbls = ["小", "无", "中", "食", "拇"]
                bar_step = 56
            else:
                draw.text((bx0, 492), "8区真实触觉力 (N): 5指尖 + 3掌垫", fill=(180, 215, 235), font=f_small)
                t_vals = np.concatenate([obs.touch_normal_n, obs.palm_normal_n])
                t_lbls = ["小", "无", "中", "食", "拇", "P1", "P2", "P3"]
                bar_step = 38
            for i, (val, tl) in enumerate(zip(t_vals, t_lbls)):
                x_bar = bx0 + i * bar_step
                h_bar = int(np.clip(val / (30.0 if is_px_vid2 else 22.0), 0.0, 1.0) * 56)
                col = (45, 212, 191) if i in (0, 1) else ((251, 146, 60) if i in (2, 3, 4) else (96, 165, 250))
                bw_t = 32 if is_px_vid2 else 24
                draw.rectangle([x_bar, 574 - h_bar, x_bar + bw_t, 574], fill=col)
                draw.rectangle([x_bar, 518, x_bar + bw_t, 574], outline=(80, 96, 116), width=1)
                draw.text((x_bar + 6, 578), tl, fill=(210, 220, 232), font=f_small)

            arr = np.asarray(frame_im)
            proc.stdin.write(arr.tobytes())
            n_frames += 1

            s_mm = float(act.extra.get("s_arc_mm", 0.0))
            if act.phase == "SCAN_DETECT" and "1_scan" not in story_frames and step >= 2:
                story_frames["1_scan"] = ("1. 第三视角 RGB-D 识别定位", arr.copy())
            elif act.phase == "APPROACH_BOTTLE" and "2_approach" not in story_frames and pol.approach_s <= 0.55:
                story_frames["2_approach"] = ("2. 150 mm 张手触觉守护逼近", arr.copy())
            elif act.phase == "GRASP_CLOSE" and "3_grasp" not in story_frames and pol.phase_t >= 0.70:
                story_frames["3_grasp"] = ("3. 软瓶自对中抓牢锁瓶肩", arr.copy())
            elif act.phase == "LIFT_UPRIGHT" and "4_lift" not in story_frames and pol.phase_t >= 0.65:
                story_frames["4_lift"] = ("4. 垂直安全抬离桌面", arr.copy())
            elif act.phase == "FLIP_180" and "5_flip" not in story_frames and pol.phase_t >= 1.05:
                story_frames["5_flip"] = ("5. 180° 腕部顺滑翻转倒置", arr.copy())
            elif act.phase == "COAT_ACTIVE" and "6_coat" not in story_frames and s_mm >= 85.0:
                story_frames["6_coat"] = ("6. FR3称重 + L型圆角涂布", arr.copy())
            elif act.phase == "SUCKBACK_LIFT" and "7_suck" not in story_frames and act.squeeze_level <= -0.14:
                story_frames["7_suck"] = ("7. 主动负压回吸断滴抬臂", arr.copy())
            elif act.phase in ("RETURN_RELEASE", "DONE") and "8_return" not in story_frames and (act.phase == "DONE" or pol.phase_t >= 0.75):
                story_frames["8_return"] = ("8. 翻转立回桌面平稳释放", arr.copy())

            if pol.is_done:
                raw_last = arr.tobytes()
                for _ in range(18):
                    proc.stdin.write(raw_last)
                    n_frames += 1
                break
    finally:
        renderer.close()
        env.stop()
        proc.stdin.close()
        proc.wait()
    print(f"[Saved] Full autonomous Pick-Flip-Weigh-Coat-Return HD video ({n_frames} frames @ 20 fps) -> {out_mp4}")

    if len(story_frames) >= 6:
        keys = sorted(story_frames.keys())[:8]
        cw, ch = 600, 300
        rows_n = (len(keys) + 1) // 2
        sb = Image.new("RGB", (cw * 2 + 24, ch * rows_n + 96), (255, 255, 255))
        d = ImageDraw.Draw(sb)
        sb8_title = (
            "Franka FR3 + PaXini DexH15 + 第三视角 RGB-D 全自主抓瓶-翻转-称重-涂覆-放回 8 阶段实拍"
            if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
            else "Franka FR3 + RH5DG2 + 第三视角 RGB-D 全自主抓瓶-翻转-称重-涂覆-放回 8 阶段实拍"
        )
        d.text(
            (18, 14),
            sb8_title,
            fill=(18, 42, 64),
            font=_load_font(22),
        )
        for idx, k in enumerate(keys):
            title, fr = story_frames[k]
            row, col = divmod(idx, 2)
            x0 = 8 + col * (cw + 8)
            y0 = 54 + row * (ch + 12)
            im_small = Image.fromarray(fr).resize((cw, ch - 26), getattr(Image, "Resampling", Image).LANCZOS)
            d.rectangle([x0, y0, x0 + cw, y0 + 26], fill=(235, 242, 248))
            d.text((x0 + 10, y0 + 4), title, fill=(15, 95, 95), font=_load_font(15))
            sb.paste(im_small, (x0, y0 + 26))
        sb.save(out_story)
        print(f"[Saved] 8-stage autonomous pick-and-coat storyboard -> {out_story}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate & Visualize FR3+(RH5DG2|PaXini DexH15) Sim-to-Real Policy")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    cfg = WorkcellConfig.load(args.config)
    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    ckpt = args.checkpoint if args.checkpoint is not None else Path(cfg.policy_checkpoint)
    out_dir = args.out_dir if args.out_dir is not None else (PACKAGE_DIR / ("results_paxini_h15" if is_paxini else "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint = ckpt
    hand_desc = "PaXini DexH15 (7-motor/15-joint GMH15-E)" if is_paxini else "13-DoF RH5DG2"
    print("=" * 84)
    print(f"[Sim2Real Eval] Full 7-DoF FR3 + {hand_desc} Soft Bottle Closed-Loop Evaluation")
    print("=" * 84)

    # 1. Strategy benchmark under realistic DR tactile/weighing noise (unseen 35% fill, mu=1.0, kw=1.15)
    # Lock bottle yield/conductance to nominal on controlled ablation so all 5 strategies face the EXACT same bottle!
    print("\n[Part 1] Strategy Comparison (35% residual fill, kw=1.15x, realistic 8-pad DR noise ON):")
    dr_eval = DomainRandomizationConfig(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.15, 1.15),
        tactile_noise_std_n=0.22,
        tactile_bias_std_n=0.15,
        tactile_gain_range=(0.92, 1.08),
        wrist_force_noise_std_n=0.06,
        hand_angle_noise_std_rad=0.006,
        action_delay_steps_max=0,
    )
    strategy_logs: Dict[str, Dict[str, np.ndarray]] = {}
    strategy_metrics: Dict[str, dict] = {}
    configs_p1 = [
        ("open_loop", "open_loop", True),
        ("reactive_tactile", "reactive_tactile", True),
        ("physics_adaptive", "physics_adaptive", True),
        ("sim2real_tactile_only", "sim2real_neural", False),
        ("sim2real_neural", "sim2real_neural", True),
    ]
    for tag, mode, use_cam in configs_p1:
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=0.35,
            viscosity_scale=1.0,
            wall_stiffness_scale=1.15,
            dr_cfg=dr_eval,
            enable_camera=use_cam,
            update_visuals=False,
            seed=101,
        )
        pol = Sim2RealBottlePolicy(
            cfg=cfg, kin=env.kin, mode=mode, checkpoint_path=args.checkpoint,
            device="cpu", enable_weighing=True, enable_camera_adapt=use_cam,
        )
        lg = run_episode(env, pol, cfg, verbose=False)
        env.stop()
        met = compute_metrics(lg, cfg)
        strategy_logs[tag] = lg
        strategy_metrics[tag] = met
        gc.collect()
        print(
            f"  {tag:22s} | MAE={met['mae_mm']:5.2f}mm | pass={met['pass_rate_pct']:5.1f}% | "
            f"corner_ov={met['corner_overshoot_pct']:5.1f}% | drool={met['end_drool_ul']:5.1f}uL | "
            f"P_RMSE={met['est_p_rmse_kpa']:.2f}kPa | tilt={met['max_rel_tilt_deg']:.1f}°"
        )

    # 2. Cross-regime generalization under unseen fill / wall stiffness / viscosity + DR sensor noise!
    print("\n[Part 2] Unseen Bottle Generalization Matrix (Sim2Real Neural Policy, DR noise ON):")
    regimes = [
        ("80%满瓶", 0.80, 1.00, 1.00),
        ("50%半瓶", 0.50, 1.00, 1.00),
        ("20%残瓶", 0.20, 1.00, 1.00),
        ("软壁0.72x", 0.50, 1.00, 0.72),
        ("硬壁1.65x", 0.50, 1.00, 1.65),
        ("高粘1.40x", 0.45, 1.40, 1.15),
    ]
    gen_results: List[Tuple[str, dict]] = []
    for idx, (label, fill, visc, kw) in enumerate(regimes):
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=fill,
            viscosity_scale=visc,
            wall_stiffness_scale=kw,
            dr_cfg=dr_eval,
            enable_camera=True,
            update_visuals=False,
            seed=300 + idx,
        )
        pol = Sim2RealBottlePolicy(
            cfg=cfg, kin=env.kin, mode="sim2real_neural", checkpoint_path=args.checkpoint,
            device="cpu", enable_weighing=True, enable_camera_adapt=True,
        )
        lg = run_episode(env, pol, cfg, verbose=False)
        env.stop()
        met = compute_metrics(lg, cfg)
        gen_results.append((label, met))
        gc.collect()
        print(
            f"  {label:10s} (f={int(fill*100):2d}%,μ={visc:.2f},kw={kw:.2f}) | "
            f"MAE={met['mae_mm']:4.2f}mm | pass={met['pass_rate_pct']:5.1f}% | "
            f"drool={met['end_drool_ul']:5.1f}uL | weigh_err={met['weigh_err_pct']:.1f}% | "
            f"P_RMSE={met['est_p_rmse_kpa']:.2f}kPa | min_z={met['min_nozzle_clear_mm']:.1f}mm"
        )

    # 3. Full Autonomous Tabletop Pickup -> 180-deg Flip -> Weigh -> Coat Benchmark under Coarse Camera DR!
    print("\n[Part 3] Autonomous Tabletop Pickup -> Flip -> Weigh -> Coat (Coarse Third-Person Camera DR ON):")
    pickup_cases = [
        ("中心50%精标", (0.490, -0.245), 0.30, 0.50, False),
        ("左侧20%粗标", (0.425, -0.305), 1.15, 0.20, True),
        ("右侧80%粗标", (0.555, -0.225), -0.90, 0.80, True),
        ("近端50%粗标", (0.455, -0.205), 2.10, 0.50, True),
        ("远端65%粗标", (0.545, -0.325), 0.78, 0.65, True),
        ("随机35%粗标", (0.470, -0.275), -1.65, 0.35, True),
    ]
    pickup_results: Dict[str, dict] = {}
    for idx, (label, bxy, byaw, fill, coarse_cam) in enumerate(pickup_cases):
        dr_p = DomainRandomizationConfig(
            enabled=coarse_cam,
            yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            action_delay_steps_max=0,
        )
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=fill,
            viscosity_scale=1.0,
            wall_stiffness_scale=1.0,
            dr_cfg=dr_p,
            enable_camera=True,
            update_visuals=False,
            start_mode="table_upright",
            bottle_pickup_xy=bxy,
            seed=600 + idx,
        )
        env.reset(
            fill_ratio=fill,
            viscosity_scale=1.0,
            wall_stiffness_scale=1.0,
            start_mode="table_upright",
            bottle_pickup_xy=bxy,
            bottle_yaw_rad=byaw,
        )
        pol = PickAndCoatBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=args.checkpoint,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=True,
            return_bottle_after_coat=False,
        )
        lg = run_episode(env, pol, cfg, max_steps=440, verbose=False)
        met = compute_metrics(lg, cfg)
        det_err_mm = float(np.linalg.norm(pol.detected_xy - np.asarray(bxy)) * 1000.0)
        met["det_err_mm"] = round(det_err_mm, 2)
        met["grasp_verified"] = bool(pol.grasp_verified)
        met["pickup_success"] = bool(pol.grasp_verified and met["mae_mm"] < 2.2 and met["min_nozzle_clear_mm"] > 0.5)
        pickup_results[label] = met
        env.stop()
        gc.collect()
        print(
            f"  {label:10s} xy=({bxy[0]:.3f},{bxy[1]:.3f}) f={int(fill*100):2d}% | det_err={det_err_mm:4.1f}mm | "
            f"grasp={str(pol.grasp_verified):5s} | MAE={met['mae_mm']:4.2f}mm | pass={met['pass_rate_pct']:5.1f}% | "
            f"weigh_err={met['weigh_err_pct']:.1f}% | drool={met['end_drool_ul']:4.1f}uL"
        )

    # Save JSON benchmark summary
    report = {
        "strategy_comparison": strategy_metrics,
        "generalization_matrix": {k: v for k, v in gen_results},
        "autonomous_pickup_benchmark": pickup_results,
    }
    out_json = out_dir / "eval_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[Saved] Benchmark summary JSON -> {out_json}")

    render_evaluation_dashboard(
        strategy_logs, strategy_metrics, gen_results, cfg, out_dir / "fig_fr3_sim2real_benchmark.png"
    )

    if not args.skip_video:
        tag_vid = "paxini_h15" if is_paxini else "rh5dg2"
        render_hd_demo_video_and_storyboard(
            cfg,
            args.checkpoint,
            fill_ratio=0.40,
            out_mp4=out_dir / f"fr3_{tag_vid}_sim2real_demo.mp4",
            out_story=out_dir / "fig_fr3_sim2real_storyboard.png",
        )
        render_pick_and_coat_demo_video_and_storyboard(
            cfg,
            args.checkpoint,
            fill_ratio=0.50,
            out_mp4=out_dir / f"fr3_{tag_vid}_pick_and_coat_demo.mp4",
            out_story=out_dir / "fig_fr3_pick_and_coat_storyboard.png",
        )


if __name__ == "__main__":
    main()
