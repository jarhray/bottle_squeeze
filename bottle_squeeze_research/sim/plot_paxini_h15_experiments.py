"""
Generate crisp publication-grade Chinese analytical figures for the THREE core experiments
conducted on the REAL PaXini DexH15 (GMH15-E 7-motor underactuated tendon URDF) × Ø66×225 mm soft bottle.

Pure PIL implementation (zero matplotlib/NumPy-2 ABI fragility!).
Reads:  results_paxini_h15/paxini_h15_exp_data.npz
Writes: results_paxini_h15/fig_paxini_h15_exp1_decoupling.png
        results_paxini_h15/fig_paxini_h15_exp2_hysteresis.png
        results_paxini_h15/fig_paxini_h15_exp3_l_corner.png
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results_paxini_h15"
DATA_PATH = RESULTS_DIR / "paxini_h15_exp_data.npz"

C_TEAL = (15, 139, 141)
C_ORANGE = (230, 97, 1)
C_BLUE = (43, 108, 176)
C_RED = (197, 48, 48)
C_PURPLE = (107, 70, 193)
C_GRAY = (74, 85, 104)
C_GOLD = (214, 158, 46)
C_BG = (246, 248, 251)
C_NAVY = (18, 45, 66)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def smooth(x: np.ndarray, win: int = 7) -> np.ndarray:
    if win <= 1 or len(x) < win:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(win) / win, mode="valid")[: len(x)]


def _draw_panel(
    canvas: Image.Image,
    box: Tuple[int, int, int, int],
    title: str,
    series: List[Tuple[np.ndarray, np.ndarray, str, Tuple[int, int, int], bool]],
    x_lim: Tuple[float, float],
    y_lim: Tuple[float, float],
    x_label: str,
    y_label: str,
    shades_x: Sequence[Tuple[float, float, Tuple[int, int, int]]] = (),
    band_y: Optional[Tuple[float, float, Tuple[int, int, int]]] = None,
    ref_y: Optional[float] = None,
    ref_x: Optional[float] = None,
    legend_pos: str = "upper_left",
):
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(210, 218, 228), width=2)
    draw.text((x0 + 14, y0 + 10), title, fill=C_NAVY, font=_font(16))

    px0, py0, px1, py1 = x0 + 68, y0 + 44, x1 - 22, y1 - 46
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)

    def _m(xv: float, yv: float) -> Tuple[int, int]:
        fx = (xv - x_lim[0]) / max(1e-9, x_lim[1] - x_lim[0])
        fy = (yv - y_lim[0]) / max(1e-9, y_lim[1] - y_lim[0])
        return (
            int(px0 + np.clip(fx, 0.0, 1.0) * (px1 - px0)),
            int(py1 - np.clip(fy, 0.0, 1.0) * (py1 - py0)),
        )

    for xa, xb, col in shades_x:
        gx0, _ = _m(xa, y_lim[0])
        gx1, _ = _m(xb, y_lim[0])
        draw.rectangle([gx0, py0 + 1, gx1, py1 - 1], fill=col)

    if band_y is not None:
        _, by_t = _m(x_lim[0], band_y[1])
        _, by_b = _m(x_lim[0], band_y[0])
        draw.rectangle([px0 + 1, by_t, px1 - 1, by_b], fill=band_y[2])

    f_t = _font(12)
    for k in range(5):
        yv = y_lim[0] + k * (y_lim[1] - y_lim[0]) / 4.0
        _, gy = _m(x_lim[0], yv)
        draw.line([(px0, gy), (px1, gy)], fill=(232, 237, 243), width=1)
        draw.text((x0 + 8, gy - 7), f"{yv:5.1f}", fill=C_GRAY, font=f_t)
    for k in range(5):
        xv = x_lim[0] + k * (x_lim[1] - x_lim[0]) / 4.0
        gx, _ = _m(xv, y_lim[0])
        draw.line([(gx, py0), (gx, py1)], fill=(232, 237, 243), width=1)
        fmt = f"{xv:.1f}" if (x_lim[1] - x_lim[0]) <= 10.0 else f"{xv:.0f}"
        draw.text((gx - 14, py1 + 5), fmt, fill=C_GRAY, font=f_t)

    if ref_y is not None:
        _, ry = _m(x_lim[0], ref_y)
        for sx in range(px0, px1, 10):
            draw.line([(sx, ry), (min(px1, sx + 5), ry)], fill=(70, 80, 95), width=2)
    if ref_x is not None:
        rx, _ = _m(ref_x, y_lim[0])
        for sy in range(py0, py1, 10):
            draw.line([(rx, sy), (rx, min(py1, sy + 5))], fill=C_RED, width=2)

    for xd, yd, _, col, dashed in series:
        if len(xd) < 2:
            continue
        pts = [_m(float(a), float(b)) for a, b in zip(xd, yd)]
        if not dashed:
            draw.line(pts, fill=col, width=3)
        else:
            for i in range(0, len(pts) - 1, 2):
                draw.line([pts[i], pts[i + 1]], fill=col, width=3)

    # Legend
    f_l = _font(13)
    lx = (px0 + 10) if "left" in legend_pos else (px1 - 295)
    ly = (py0 + 8) if "upper" in legend_pos else (py1 - 12 - 20 * len(series))
    for _, _, lbl, col, _ in series:
        draw.rectangle([lx, ly + 4, lx + 16, ly + 12], fill=col)
        draw.text((lx + 22, ly), lbl, fill=(30, 40, 52), font=f_l)
        ly += 20

    draw.text((int(0.5 * (px0 + px1)) - 55, y1 - 24), x_label, fill=C_NAVY, font=_font(13))
    draw.text((x0 + 12, y0 + 27), y_label, fill=C_GRAY, font=_font(11))


def plot_exp1(d):
    W, H = 1480, 920
    canvas = Image.new("RGB", (W, H), C_BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, 62], fill=C_NAVY)
    draw.text(
        (22, 16),
        "真实 PaXini DexH15 (GMH15-E 欠驱动肌腱手) × Ø66×225 mm 软瓶实验一：空间刚度异质性与分指持—挤解耦",
        fill=(255, 255, 255), font=_font(21),
    )

    t = d["exp1__decoupled__t"]
    shades = [(1.15, 1.85, (238, 242, 247)), (2.45, 3.20, (255, 243, 243))]
    modes = [
        ("belly_only", "仅捏瓶腹（小指/无名指张开）", C_RED, True),
        ("synergy", "五指单协同同步捏合", C_GOLD, True),
        ("decoupled", "DexH15 分指持—挤解耦 (Ours)", C_TEAL, False),
    ]

    p_ymax = max(10.5, float(np.max(d["exp1__decoupled__p_kpa"])) * 1.15)
    _draw_panel(
        canvas, (20, 78, 730, 488),
        "(a) 过弯卸力与终点负压回吸表压曲线（外加 1.45 N 擦拭阻力）",
        [
            (t, d["exp1__decoupled__p_kpa"], "解耦手瓶内表压 ΔP (kPa)", C_BLUE, False),
            (t, d["exp1__decoupled__sqz_cmd"] * 5.0, "挤压指令 s (×5 标度)", C_ORANGE, True),
        ],
        (0.0, 3.2), (-3.5, p_ymax), "时间 t (s)", "ΔP (kPa) / 5s", shades_x=shades, ref_y=0.0, legend_pos="lower_left",
    )

    f_ymax = max(55.0, float(np.max(d["exp1__decoupled__f_hold_n"])) * 1.15)
    _draw_panel(
        canvas, (750, 78, 1460, 488),
        "(b) 持握区（小指+无名指锁瓶肩 vs 仅瓶腹）法向支撑力",
        [
            (t, smooth(d[f"exp1__{m}__f_sqz_n"] if m == "belly_only" else d[f"exp1__{m}__f_hold_n"], 7), lbl, col, dash)
            for m, lbl, col, dash in modes
        ],
        (0.0, 3.2), (0.0, f_ymax), "时间 t (s)", "法向支撑力 (N)", shades_x=shades, legend_pos="upper_right",
    )

    _draw_panel(
        canvas, (20, 502, 730, 904),
        "(c) 500 mL 实测软瓶三维瓶嘴位姿漂移（截断显示 65 mm）",
        [
            (t, np.minimum(d[f"exp1__{m}__nozzle_drift_mm"], 65.0), f"{lbl} (max={float(d[f'exp1__{m}__nozzle_drift_mm'].max()):.1f}mm)", col, dash)
            for m, lbl, col, dash in modes
        ],
        (0.0, 3.2), (0.0, 68.0), "时间 t (s)", "瓶嘴三维漂移 (mm)", shades_x=shades, legend_pos="upper_left",
    )

    _draw_panel(
        canvas, (750, 502, 1460, 904),
        "(d) 1.45 N 擦拭倾覆力矩下的相对瓶身倾转角",
        [
            (t, np.minimum(d[f"exp1__{m}__rel_tilt_deg"], 42.0), f"{lbl} (max={float(d[f'exp1__{m}__rel_tilt_deg'].max()):.1f}°)", col, dash)
            for m, lbl, col, dash in modes
        ],
        (0.0, 3.2), (0.0, 44.0), "时间 t (s)", "相对倾转角 (deg)", shades_x=shades, legend_pos="upper_left",
    )

    out = RESULTS_DIR / "fig_paxini_h15_exp1_decoupling.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def plot_exp2(d):
    W, H = 1480, 920
    canvas = Image.new("RGB", (W, H), C_BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, 62], fill=C_NAVY)
    draw.text(
        (22, 16),
        "真实 PaXini DexH15 (PX6AX-GEN3 五指尖触觉) × 500 mL 软瓶实验二：气—液—固迟滞、起流前触觉指纹与冻结拖尾",
        fill=(255, 255, 255), font=_font(20),
    )

    series = [
        ("fill80_v10", "80% 满瓶 (100 mL 气腔)", C_BLUE, False),
        ("fill50_v10", "50% 半瓶 (250 mL 气腔)", C_TEAL, False),
        ("fill20_v10", "20% 残瓶 (400 mL 气腔)", C_ORANGE, False),
        ("fill50_v16", "50% 高粘 (1.6×)", C_PURPLE, True),
    ]

    _draw_panel(
        canvas, (20, 78, 730, 488),
        "(a) PX6AX-GEN3 指尖触觉力—挤压指令迟滞环",
        [(d[f"exp2__{k}__sqz_cmd"], smooth(d[f"exp2__{k}__f_sqz_n"], 9), lbl, col, dash) for k, lbl, col, dash in series],
        (-0.45, 0.85), (0.0, max(35.0, float(np.max(d["exp2__fill80_v10__f_sqz_n"])) * 1.15)),
        "DexH15 挤压子空间指令 s", "指尖总法向力 F_sqz (N)", shades_x=[(0.11, 0.34, (238, 242, 247))], legend_pos="upper_left",
    )

    t = d["exp2__fill50_v10__t"]
    q_max_all = max(float(np.max(d[f"exp2__{k}__flow_ml_s"])) for k, _, _, _ in series)
    _draw_panel(
        canvas, (750, 78, 1460, 488),
        "(b) 相同 DexH15 三角波挤压动作下的喷嘴出料剧烈分化",
        [(t, smooth(d[f"exp2__{k}__flow_ml_s"], 5), f"{lbl} (t0={float(d[f'exp2__{k}__t_start'][0]):.2f}s)", col, dash) for k, lbl, col, dash in series],
        (0.0, 3.2), (0.0, max(1.6, q_max_all * 1.15)),
        "时间 t (s)", "流量 Q (mL/s)", shades_x=[(1.10, 1.65, (238, 242, 247))], legend_pos="upper_right",
    )

    # Panel (c): Bar summary of pre-flow dF/d_indent (N/mm) & t_start
    x0, y0, x1, y1 = 20, 502, 730, 904
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(210, 218, 228), width=2)
    draw.text((x0 + 14, y0 + 10), "(c) 起流前 PX6AX-GEN3 触觉刚度 dF/dδ (N/mm) 与起流死区 t_start", fill=C_NAVY, font=_font(16))
    bar_keys = ["fill80_v10", "fill50_v10", "fill20_v10", "fill50_soft"]
    bar_lbls = ["80% 满瓶", "50% 半瓶", "20% 残瓶", "50% 软壁(0.72x)"]
    k_vals = [float(d[f"exp2__{k}__k_init_n_per_mm"][0]) for k in bar_keys]
    t_vals = [float(d[f"exp2__{k}__t_start"][0]) for k in bar_keys]
    k_max = max(max(k_vals) * 1.25, 2.5)
    t_max = max(max(t_vals) * 1.25, 0.50)
    px0, py0, px1, py1 = x0 + 60, y0 + 54, x1 - 40, y1 - 54
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)
    slot_w = (px1 - px0) / len(bar_keys)
    for i, (bl, kv, tv) in enumerate(zip(bar_lbls, k_vals, t_vals)):
        cx = int(px0 + (i + 0.5) * slot_w)
        bw = 38
        hk = int((kv / k_max) * (py1 - py0 - 16))
        ht = int((tv / t_max) * (py1 - py0 - 16))
        draw.rectangle([cx - bw - 4, py1 - hk, cx - 4, py1 - 1], fill=C_TEAL)
        draw.rectangle([cx + 4, py1 - ht, cx + bw + 4, py1 - 1], fill=C_ORANGE)
        draw.text((cx - bw - 4, py1 - hk - 18), f"{kv:.2f}", fill=C_TEAL, font=_font(13))
        draw.text((cx + 6, py1 - ht - 18), f"{tv:.2f}s", fill=C_ORANGE, font=_font(13))
        draw.text((cx - 38, py1 + 8), bl, fill=C_NAVY, font=_font(13))
    draw.rectangle([px0 + 10, py0 + 8, px0 + 24, py0 + 18], fill=C_TEAL)
    draw.text((px0 + 30, py0 + 4), "起流前触觉刚度 dF/dδ (N/mm)", fill=C_TEAL, font=_font(13))
    draw.rectangle([px0 + 260, py0 + 8, px0 + 274, py0 + 18], fill=C_ORANGE)
    draw.text((px0 + 280, py0 + 4), "起流死区 t_start (s)", fill=C_ORANGE, font=_font(13))

    # Panel (d): Equal-flow freeze-hold 7-motor RC discharge tailing
    _draw_panel(
        canvas, (750, 502, 1460, 904),
        "(d) 等初流 (0.40 mL/s) 冻结全部 7 路电机对比：气腔 RC 拖尾溢料",
        [
            (
                d[f"exp2__tail_fill{f}__t"],
                smooth(d[f"exp2__tail_fill{f}__flow_ml_s"], 7),
                f"{f}% 余量：冻结后溢料 {float(d[f'exp2__tail_fill{f}__extra_vol_ml'][0])*1000:.0f} μL",
                col,
                False,
            )
            for f, col in [(80, C_BLUE), (50, C_TEAL), (20, C_ORANGE)]
        ],
        (0.4, 6.8), (0.0, 0.52), "时间 t (s)", "流量 Q (mL/s)", ref_x=1.60, legend_pos="upper_right",
    )

    out = RESULTS_DIR / "fig_paxini_h15_exp2_hysteresis.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def _draw_2d_plate(canvas: Image.Image, box: Tuple[int, int, int, int], d, st_key: str, title: str):
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(210, 218, 228), width=2)
    draw.text((x0 + 12, y0 + 8), title, fill=C_NAVY, font=_font(14))

    px0, py0, px1, py1 = x0 + 36, y0 + 36, x1 - 18, y1 - 26
    side = min(px1 - px0, py1 - py0)
    cx0 = px0 + (px1 - px0 - side) // 2
    cy0 = py0 + (py1 - py0 - side) // 2
    draw.rectangle([cx0, cy0, cx0 + side, cy0 + side], fill=(244, 247, 250), outline=(185, 195, 208), width=1)

    def _mp(xm: float, ym: float) -> Tuple[int, int]:
        fx = (xm + 12.0) / 118.0
        fy = (ym + 14.0) / 118.0
        return (int(cx0 + np.clip(fx, 0, 1) * side), int(cy0 + side - np.clip(fy, 0, 1) * side))

    # Ideal L guide
    th = np.linspace(-0.5 * np.pi, 0.0, 24)
    gx = np.concatenate([[0, 70], 70 + 20 * np.cos(th), [90, 90]])
    gy = np.concatenate([[0, 0], 20 + 20 * np.sin(th), [20, 90]])
    gpts = [_mp(float(a), float(b)) for a, b in zip(gx, gy)]
    draw.line(gpts, fill=(203, 213, 224), width=10)

    act = (d[f"exp3__{st_key}__is_active"] > 0.5) & (d[f"exp3__{st_key}__v_mm_s"] > 1.0)
    xa = d[f"exp3__{st_key}__x_mm"][act]
    ya = d[f"exp3__{st_key}__y_mm"][act]
    wa = d[f"exp3__{st_key}__bead_width_mm"][act]
    drool = float(d[f"exp3__{st_key}__metrics"][4])
    for i in range(len(xa) - 1):
        wm = 0.5 * (wa[i] + wa[i + 1])
        if wm < 0.8:
            continue
        col = C_BLUE if wm < 5.2 else (C_RED if wm > 7.8 else C_TEAL)
        lw = int(np.clip(wm * 1.4, 2, 22))
        draw.line([_mp(float(xa[i]), float(ya[i])), _mp(float(xa[i + 1]), float(ya[i + 1]))], fill=col, width=lw)

    ex, ey = _mp(float(np.clip(xa[-1], 0, 94)), float(np.clip(ya[-1], 0, 94)))
    rb = int(np.clip(np.sqrt(max(1.0, drool) / 6.0), 3, 14))
    draw.ellipse([ex - rb, ey - rb, ex + rb, ey + rb], fill=(91, 44, 22), outline=(255, 255, 255))
    draw.text((cx0 + 10, cy0 + 10), f"终点尾滴 {drool:.0f} μL", fill=(91, 44, 22), font=_font(13))


def plot_exp3(d):
    W, H = 1480, 920
    canvas = Image.new("RGB", (W, H), C_BG)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, 62], fill=C_NAVY)
    draw.text(
        (22, 16),
        "真实 PaXini DexH15 × Ø66×225 mm 软瓶实验三：L 型圆角涂布四种策略对比（35% 余量，目标 6.5 mm）",
        fill=(255, 255, 255), font=_font(21),
    )

    strats = [
        ("open_loop", "开环固定挤压", C_GRAY, True),
        ("vision_teleop", "视觉滞后遥操作 (260ms)", C_RED, True),
        ("reactive_tactile", "纯反应式指尖触觉闭环", C_GOLD, True),
        ("anticipatory_ours", "前瞻双通道 + 主动回吸 (Ours)", C_TEAL, False),
    ]

    ser = []
    for st, lbl, col, dash in strats:
        act = (d[f"exp3__{st}__is_active"] > 0.5) & (d[f"exp3__{st}__v_mm_s"] > 1.0)
        mae = float(d[f"exp3__{st}__metrics"][0])
        ser.append((d[f"exp3__{st}__s_mm"][act], d[f"exp3__{st}__bead_width_mm"][act], f"{lbl} (MAE={mae:.2f}mm)", col, dash))

    _draw_panel(
        canvas, (20, 78, 970, 495),
        "(a) 沿 L 型路径线宽分布对比（70 mm 直段 + R20 mm 圆角 + 70 mm 直段）",
        ser, (0.0, 172.0), (0.0, 21.0), "沿路径弧长 s (mm)", "线宽 w (mm)",
        shades_x=[(70.0, 101.4, (238, 242, 247))],
        band_y=(5.2, 7.8, (226, 250, 242)),
        ref_y=6.5, legend_pos="upper_right",
    )

    # Top-right metrics table/bars
    x0, y0, x1, y1 = 988, 78, 1460, 495
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(210, 218, 228), width=2)
    draw.text((x0 + 14, y0 + 10), "(b) 综合工艺指标总表", fill=C_NAVY, font=_font(16))
    headers = ["策略", "MAE(mm)", "过冲%", "合格%", "尾滴μL"]
    xs_col = [x0 + 14, x0 + 160, x0 + 245, x0 + 322, x0 + 392]
    draw.rectangle([x0 + 10, y0 + 46, x1 - 10, y0 + 78], fill=(235, 241, 248))
    for xc, hd in zip(xs_col, headers):
        draw.text((xc, y0 + 53), hd, fill=C_NAVY, font=_font(13))
    short_names = {"open_loop": "开环固定", "vision_teleop": "视觉滞后遥操", "reactive_tactile": "反应式触觉", "anticipatory_ours": "前瞻+回吸(Ours)"}
    for idx, (st, _, col, _) in enumerate(strats):
        ry = y0 + 92 + idx * 54
        m = d[f"exp3__{st}__metrics"]
        if st == "anticipatory_ours":
            draw.rectangle([x0 + 10, ry - 8, x1 - 10, ry + 34], fill=(230, 249, 246))
        vals = [short_names[st], f"{m[0]:.2f}", f"{m[2]:.1f}%", f"{m[3]:.1f}%", f"{m[4]:.1f}"]
        for j, (xc, v) in enumerate(zip(xs_col, vals)):
            draw.text((xc, ry + 4), v, fill=(col if j == 0 or st == "anticipatory_ours" else (30, 40, 52)), font=_font(14))

    # Bottom row: 3 2D plates
    _draw_2d_plate(canvas, (20, 510, 488, 904), d, "open_loop", "(c) 2D 成品：开环固定挤压")
    _draw_2d_plate(canvas, (506, 510, 974, 904), d, "vision_teleop", "(d) 2D 成品：无力反馈视觉遥操作 (260ms)")
    _draw_2d_plate(canvas, (992, 510, 1460, 904), d, "anticipatory_ours", "(e) 2D 成品：前瞻双通道 + 主动回吸 (Ours)")

    out = RESULTS_DIR / "fig_paxini_h15_exp3_l_corner.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def main():
    d = np.load(DATA_PATH)
    plot_exp1(d)
    plot_exp2(d)
    plot_exp3(d)


if __name__ == "__main__":
    main()
