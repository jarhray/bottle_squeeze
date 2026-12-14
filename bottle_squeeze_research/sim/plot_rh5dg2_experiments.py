"""
Generate publication-quality Chinese analytical figures for the THREE core experiments
conducted on the REAL RH5DG2 (13-DoF URDF) × Ø66 mm × 225 mm (500 mL) Soft Bottle.

Reads:  results/rh5dg2_exp_data.npz
Writes: results/fig_rh5dg2_exp1_decoupling.png
        results/fig_rh5dg2_exp2_hysteresis.png
        results/fig_rh5dg2_exp3_l_corner.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATA_PATH = RESULTS_DIR / "rh5dg2_exp_data.npz"

_cjk_families = []
for _fpath in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]:
    if Path(_fpath).exists():
        font_manager.fontManager.addfont(_fpath)
        _fam = font_manager.FontProperties(fname=_fpath).get_name()
        if _fam not in _cjk_families:
            _cjk_families.append(_fam)

plt.rcParams.update({
    "font.sans-serif": _cjk_families + ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 200,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.2,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})

C_TEAL = "#0F8B8D"
C_ORANGE = "#E66101"
C_BLUE = "#2B6CB0"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GRAY = "#4A5568"
C_GOLD = "#D69E2E"


def smooth(x: np.ndarray, win: int = 7) -> np.ndarray:
    if win <= 1 or len(x) < win:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(win) / win, mode="valid")[: len(x)]


def plot_exp1(d):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), sharex=True)
    fig.suptitle(
        "真实 RH5DG2 × Ø66×225 mm (500 mL) 探路实验一：三种持握与挤压方式下的防滑与回吸对比",
        fontsize=13.2, fontweight="bold", y=0.98,
    )

    modes = [
        ("belly_only", "仅捏瓶腹（小指/无名指张开，模拟无瓶托夹爪）", C_RED, "-."),
        ("synergy", "五指单协同同步开合", C_GOLD, "--"),
        ("decoupled", "分指持—挤独立控制（小指/无名指锁瓶肩）", C_TEAL, "-"),
    ]
    t = d["exp1__decoupled__t"]

    def shade(ax):
        ax.axvspan(1.15, 1.85, color="#EDF2F7", alpha=0.85, zorder=0)
        ax.axvspan(2.45, 3.20, color="#FFF5F5", alpha=0.75, zorder=0)

    # (a) Squeeze command & internal pressure
    ax = axes[0, 0]
    shade(ax)
    ax.plot(t, d["exp1__decoupled__sqz_cmd"], color=C_ORANGE, lw=2.2, label="挤压子空间指令 s (拇/食/中指)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(t, d["exp1__decoupled__p_kpa"], color=C_BLUE, lw=1.9, ls="--", label="瓶内表压 ΔP (kPa)")
    ax2.axhline(0.0, color=C_GRAY, lw=0.8, ls=":")
    ax.set_ylim(-0.68, 0.98)
    ax.set_ylabel("挤压指令 s (归一化)", color=C_ORANGE)
    ax2.set_ylabel("瓶内表压 ΔP (kPa)", color=C_BLUE)
    ax.set_title("(a) 过弯卸力与终点负压回吸时序（外加 1.45 N 擦拭阻力）")
    ax.text(1.50, 0.84, "过弯卸力区", ha="center", fontsize=8.8, color=C_GRAY, fontweight="bold")
    ax.text(2.82, 0.80, "终点负压回吸\n(ΔP < 0)", ha="center", fontsize=8.3, color=C_RED, fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="lower left", frameon=True, framealpha=0.92)

    # (b) Holding subspace normal force
    ax = axes[0, 1]
    shade(ax)
    for m, lbl, col, ls in modes:
        fn = d[f"exp1__{m}__f_sqz_n"] if m == "belly_only" else d[f"exp1__{m}__f_hold_n"]
        ax.plot(t, smooth(fn, 7), color=col, ls=ls, lw=2.3, label=lbl)
    ax.set_ylabel("有效持握区法向支撑力 (N)")
    ax.set_title("(b) 持握区（小指+无名指锁瓶肩 vs 仅瓶腹）法向力变化")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (c) 3D nozzle drift
    ax = axes[1, 0]
    shade(ax)
    for m, lbl, col, ls in modes:
        drift = np.minimum(d[f"exp1__{m}__nozzle_drift_mm"], 65.0)
        ax.plot(t, drift, color=col, ls=ls, lw=2.3, label=lbl)
    dec_max = float(np.max(d["exp1__decoupled__nozzle_drift_mm"]))
    ax.set_ylim(-2.0, 70.0)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("瓶嘴三维位姿漂移 (mm，截断显示 65 mm)")
    ax.set_title("(c) 500 mL 实测软瓶瓶嘴漂移（仅瓶腹/同步手失稳掉落）")
    ax.annotate("仅瓶腹捏持：过弯卸力失稳滑落\n(峰值 > 100 mm)", xy=(1.80, 49.0), xytext=(0.12, 34.0),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4), fontsize=8.3, color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RED, lw=0.6, alpha=0.90))
    ax.annotate("全指单协同：回吸松手掉落\n(峰值 ~90 mm)", xy=(2.70, 56.0), xytext=(1.55, 56.0),
                arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=1.4), fontsize=8.3, color="#975A16", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_GOLD, lw=0.6, alpha=0.90))
    ax.annotate(f"解耦手全程 ≤ {dec_max:.2f} mm", xy=(2.80, dec_max), xytext=(1.58, 14.5),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.6, color=C_TEAL, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_TEAL, lw=0.6, alpha=0.90))
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.2)

    # (d) Relative bottle tilt angle
    ax = axes[1, 1]
    shade(ax)
    for m, lbl, col, ls in modes:
        tilt = np.minimum(d[f"exp1__{m}__rel_tilt_deg"], 42.0)
        ax.plot(t, tilt, color=col, ls=ls, lw=2.3, label=lbl)
    dec_tilt = float(np.max(d["exp1__decoupled__rel_tilt_deg"]))
    ax.set_ylim(-1.0, 44.0)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("相对初始抓握的瓶身倾转角 (deg)")
    ax.set_title("(d) 1.45 N 擦拭力矩（11 cm 瓶嘴力臂）下的抗倾覆稳定性")
    ax.annotate(f"解耦手最大相对倾转仅 {dec_tilt:.2f}°", xy=(2.1, dec_tilt + 0.5), xytext=(0.8, 15.0),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.8, color=C_TEAL, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig_rh5dg2_exp1_decoupling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_exp2(d):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    fig.suptitle(
        "真实 RH5DG2 × Ø66×225 mm (500 mL) 探路实验二：不同余量挤压响应、起流前斜率与停手溢料",
        fontsize=13.2, fontweight="bold", y=0.98,
    )

    series = [
        ("fill80_v10", "80% 满瓶（100 mL 气腔，常规粘度）", C_BLUE, "-"),
        ("fill50_v10", "50% 半瓶（250 mL 气腔，常规粘度）", C_TEAL, "-"),
        ("fill20_v10", "20% 残瓶（400 mL 气腔，常规粘度）", C_ORANGE, "-"),
        ("fill50_v16", "50% 半瓶（高粘度 1.6×）", C_PURPLE, "--"),
    ]

    # (a) Tactile Force vs Squeeze Command Hysteresis Loop
    ax = axes[0, 0]
    for key, lbl, col, ls in series:
        s_cmd = d[f"exp2__{key}__sqz_cmd"]
        f_sqz = smooth(d[f"exp2__{key}__f_sqz_n"], 9)
        ax.plot(s_cmd, f_sqz, color=col, ls=ls, lw=2.3, label=lbl)
    ax.axvspan(0.11, 0.36, color="#EDF2F7", alpha=0.85, zorder=0)
    ax.annotate("起流前预压探针区\ndF/ds 直接区分余量", xy=(0.24, 24.0), xytext=(0.50, 10.0),
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.3),
                ha="center", fontsize=8.4, color=C_GRAY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E0", alpha=0.92))
    ax.set_xlabel("RH5DG2 挤压子空间指令 s（拇/食/中指合拢进度）")
    ax.set_ylabel("挤压指总法向触觉力 F_sqz (N)")
    ax.set_title("(a) 真实 RH5DG2 等三角波行程“触觉力—指令”迟滞环")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.1)

    # (b) Flow rate under identical squeeze wave
    ax = axes[0, 1]
    t = d["exp2__fill50_v10__t"]
    for key, lbl, col, ls in series:
        q = smooth(d[f"exp2__{key}__flow_ml_s"], 5)
        ax.plot(t, q, color=col, ls=ls, lw=2.3, label=lbl)
    ax.axvspan(1.10, 1.65, color="#EDF2F7", alpha=0.80, zorder=0)
    ax.text(1.37, 2.15, "手指保压静止", ha="center", fontsize=8.6, color=C_GRAY, fontweight="bold")
    q80 = float(np.max(d["exp2__fill80_v10__flow_ml_s"]))
    t80 = float(d["exp2__fill80_v10__t_start"][0])
    t20 = float(d["exp2__fill20_v10__t_start"][0])
    ax.annotate(f"80% 起流快 ({t80:.2f}s)\n峰值剧烈爆浆 ({q80:.2f} mL/s)", xy=(1.10, q80 * 0.92), xytext=(0.05, 1.65),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3), fontsize=8.3, color=C_BLUE, fontweight="bold")
    ax.annotate(f"20% 起流死区达 {t20:.2f}s", xy=(t20, 0.05), xytext=(0.05, 0.90),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3), fontsize=8.3, color=C_ORANGE, fontweight="bold")
    ax.set_ylim(-0.06, 2.38)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("喷嘴瞬时流量 Q (mL/s)")
    ax.set_title("(b) 相同 RH5DG2 挤压动作下的 500 mL 软瓶出料剧烈分化")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.0)

    # (c) Pre-flow tactile stiffness vs start delay
    ax = axes[1, 0]
    bar_keys = ["fill80_v10", "fill50_v10", "fill20_v10", "fill50_soft"]
    bar_labels = ["80% 满瓶", "50% 半瓶", "20% 残瓶", "50% 软壁瓶"]
    k_vals = [float(d[f"exp2__{k}__k_init_n_per_cmd"][0]) for k in bar_keys]
    t_starts = [float(d[f"exp2__{k}__t_start"][0]) for k in bar_keys]
    x = np.arange(len(bar_keys))
    w = 0.36
    b1 = ax.bar(x - w / 2, k_vals, width=w, color=C_TEAL, alpha=0.88, label="起流前触觉刚度 dF/ds (N/u)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w / 2, t_starts, width=w, color=C_ORANGE, alpha=0.88, label="起流死区延迟 t_start (s)")
    for rect, v in zip(b1, k_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, color=C_TEAL, fontweight="bold")
    for rect, v in zip(b2, t_starts):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.4, color=C_ORANGE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylim(0, 88)
    ax2.set_ylim(0, 0.72)
    ax.set_ylabel("起流前触觉-本体斜率 dF/ds (N/u)", color=C_TEAL)
    ax2.set_ylabel("起流死区延迟 t_start (s)", color=C_ORANGE)
    ax.set_title("(c) 起流前 0.42s 力-指令斜率与起流延迟对比（注：软壁瓶斜率会向低余量靠近）")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.1)

    # (d) Equal-flow freeze-hold pneumatic RC discharge tailing
    ax = axes[1, 1]
    for fill, col, lbl in [(80, C_BLUE, "80% 满瓶 (100 mL 气腔)"), (50, C_TEAL, "50% 半瓶 (250 mL 气腔)"), (20, C_ORANGE, "20% 残瓶 (400 mL 气腔)")]:
        t_f = d[f"exp2__tail_fill{fill}__t"]
        q_f = smooth(d[f"exp2__tail_fill{fill}__flow_ml_s"], 7)
        bleed = float(d[f"exp2__tail_fill{fill}__extra_vol_ml"][0]) * 1000.0
        ax.plot(t_f, q_f, color=col, lw=2.4, label=f"{lbl}：停指残余溢料 {bleed:.0f} μL")
    ax.axvline(1.60, color=C_RED, ls="--", lw=1.4)
    ax.text(1.78, 0.14, "t = 1.60s 冻结全部 13 关节\n越空的残瓶气容 RC 越大，\n被动溢料拖尾越严重!", fontsize=8.4, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FEB2B2", alpha=0.92))
    ax.set_xlim(0.4, 6.8)
    ax.set_ylim(0.0, 0.49)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("喷嘴流量 Q (mL/s)")
    ax.set_title("(d) 等初流 (0.40 mL/s) 冻结 13 关节对比：500 mL 气腔 RC 拖尾")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.1)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig_rh5dg2_exp2_hysteresis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def _plot_2d_bead(ax, d, st_key: str, title: str, target_w: float = 6.5):
    s = d[f"exp3__{st_key}__s_mm"]
    x = d[f"exp3__{st_key}__x_mm"]
    y = d[f"exp3__{st_key}__y_mm"]
    w = d[f"exp3__{st_key}__bead_width_mm"]
    act = (d[f"exp3__{st_key}__is_active"] > 0.5) & (d[f"exp3__{st_key}__v_mm_s"] > 1.0)
    drool = float(d[f"exp3__{st_key}__metrics"][4])

    # Ideal L-corner guide (70 mm + R20 mm + 70 mm)
    th = np.linspace(-0.5 * np.pi, 0.0, 30)
    gx = np.concatenate([[0, 70], 70 + 20 * np.cos(th), [90, 90]])
    gy = np.concatenate([[0, 0], 20 + 20 * np.sin(th), [20, 90]])
    ax.plot(gx, gy, color="#CBD5E0", lw=9.0, solid_capstyle="round", zorder=1, label="目标宽带 (6.5 mm)")
    ax.plot(gx, gy, color="#718096", lw=0.8, ls="--", zorder=2)

    xa, ya, wa = x[act], y[act], w[act]
    pts = np.stack([xa, ya], axis=1).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    w_mid = 0.5 * (wa[:-1] + wa[1:])
    # Color code width quality: teal=within ±20%, orange/red=overshoot, blue-gray=under-extrusion
    colors = []
    lws = []
    for wm in w_mid:
        if wm < 0.8:
            colors.append((0.7, 0.7, 0.7, 0.0))
            lws.append(0.5)
        elif wm < target_w * 0.80:
            colors.append(C_BLUE)
            lws.append(max(1.2, wm * 1.15))
        elif wm > target_w * 1.20:
            colors.append(C_RED)
            lws.append(min(18.0, wm * 1.15))
        else:
            colors.append(C_TEAL)
            lws.append(wm * 1.15)
    lc = LineCollection(segs, colors=colors, linewidths=lws, capstyle="round", zorder=3)
    ax.add_collection(lc)

    # Endpoint drool blob proportional to end_drool_ul (placed at end of deposited active path)
    r_blob = np.clip(np.sqrt(drool / 8.0), 1.5, 11.0)
    end_x, end_y = float(np.clip(xa[-1], 0, 95)), float(np.clip(ya[-1], 0, 94))
    ax.scatter([end_x], [end_y], s=(r_blob ** 2) * 14, color="#5B2C16", alpha=0.80, edgecolors="white", lw=0.8, zorder=5)
    ax.text(end_x - 8.0, min(92.0, end_y), f"终点尾滴 {drool:.0f} μL", fontsize=8.1, color="#5B2C16",
            ha="right", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#D69E2E", lw=0.6, alpha=0.90))
    ax.set_xlim(-10, 108)
    ax.set_ylim(-14, 108)
    ax.set_aspect("equal")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(title, fontsize=10.2)


def plot_exp3(d):
    fig = plt.figure(figsize=(13.4, 8.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], width_ratios=[1.15, 1.15, 1.0])
    fig.suptitle(
        "真实 RH5DG2 × Ø66×225 mm (500 mL) 探路实验三：L 型拐弯涂布四种控制规则对比（35% 余量，目标 6.5 mm）",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    strats = [
        ("open_loop", "开环固定挤压", C_GRAY, ":"),
        ("vision_teleop", "无力觉视觉延迟遥操作模型 (260ms)", C_RED, "--"),
        ("reactive_tactile", "直接跟踪总触觉力（无前瞻）", C_GOLD, "-."),
        ("anticipatory_ours", "手写曲率前瞻 + 臂速匹配 + 回吸", C_TEAL, "-"),
    ]

    # Top-left: width vs arc length
    ax_w = fig.add_subplot(gs[0, :2])
    ax_w.axvspan(70.0, 101.4, color="#EDF2F7", alpha=0.9, zorder=0)
    ax_w.axhspan(6.5 * 0.8, 6.5 * 1.2, color="#E6FFFA", alpha=0.75, zorder=0, label="合格线宽带 6.5 ± 20%")
    ax_w.axhline(6.5, color=C_TEAL, lw=1.1, ls=":")
    for st, lbl, col, ls in strats:
        s = d[f"exp3__{st}__s_mm"]
        w = d[f"exp3__{st}__bead_width_mm"]
        act = (d[f"exp3__{st}__is_active"] > 0.5) & (d[f"exp3__{st}__v_mm_s"] > 1.0)
        ax_w.plot(s[act], w[act], color=col, ls=ls, lw=2.3, label=lbl)
    ax_w.text(85.7, 0.8, "90° 圆角减速段\n(R = 20 mm)", ha="center", va="bottom", fontsize=8.5, color=C_GRAY, fontweight="bold")
    tele_over = float(d["exp3__vision_teleop__metrics"][2])
    ours_mae = float(d["exp3__anticipatory_ours__metrics"][0])
    ours_over = float(d["exp3__anticipatory_ours__metrics"][2])
    ax_w.annotate(f"无力反馈遥操作：\n起头滞后 + 圆角过冲 {tele_over:.0f}%", xy=(74.0, 12.8), xytext=(12.0, 15.2),
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4), fontsize=8.5, color=C_RED, fontweight="bold")
    ax_w.annotate(f"手写前瞻+调臂速基准：\nMAE {ours_mae:.2f} mm，过冲 {ours_over:.1f}%", xy=(88.0, 6.6), xytext=(110.0, 12.5),
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.5, color=C_TEAL, fontweight="bold")
    ax_w.set_xlim(0, 172)
    ax_w.set_ylim(0, 21.0)
    ax_w.set_xlabel("沿 L 型路径弧长 s (mm)")
    ax_w.set_ylabel("瞬时涂布线宽 w(s) (mm)")
    ax_w.set_title("(a) 沿路径线宽均匀性对比（70 mm 直段 + R20 mm 圆角 + 70 mm 直段）")
    ax_w.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=7.9)

    # Top-right: metrics summary bars
    ax_b = fig.add_subplot(gs[0, 2])
    labels_short = ["开环固定", "视觉遥操作", "直接跟总力", "手写前瞻基准"]
    maes = [float(d[f"exp3__{st}__metrics"][0]) for st, _, _, _ in strats]
    passes = [float(d[f"exp3__{st}__metrics"][3]) for st, _, _, _ in strats]
    x = np.arange(len(strats))
    w = 0.36
    b1 = ax_b.bar(x - w / 2, maes, width=w, color=C_RED, alpha=0.82, label="线宽 MAE (mm ↓)")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    b2 = ax_b2.bar(x + w / 2, passes, width=w, color=C_TEAL, alpha=0.86, label="±20% 合格率 (% ↑)")
    for r, v in zip(b1, maes):
        ax_b.text(r.get_x() + r.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", fontsize=8.0, color=C_RED, fontweight="bold")
    for r, v in zip(b2, passes):
        ax_b2.text(r.get_x() + r.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.0, color=C_TEAL, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels_short, rotation=12, fontsize=8.8)
    ax_b.set_ylim(0, max(maes) * 1.32)
    ax_b2.set_ylim(0, 118)
    ax_b.set_ylabel("线宽 MAE (mm)", color=C_RED)
    ax_b2.set_ylabel("合格覆盖率 (%)", color=C_TEAL)
    ax_b.set_title("(b) 综合工艺指标对比")
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, framealpha=0.92, fontsize=7.8)

    # Bottom row: 2D plate comparisons
    ax_c = fig.add_subplot(gs[1, 0])
    _plot_2d_bead(ax_c, d, "open_loop", "(c) 2D 成品：开环恒定挤压（圆角严重堆料）", target_w=6.5)

    ax_d = fig.add_subplot(gs[1, 1])
    _plot_2d_bead(ax_d, d, "vision_teleop", "(d) 2D 成品：无力反馈遥操作（起头缺料+圆角过冲）", target_w=6.5)

    ax_e = fig.add_subplot(gs[1, 2])
    _plot_2d_bead(ax_e, d, "anticipatory_ours", "(e) 2D 成品：手写前瞻 + 调臂速 + 回吸基准", target_w=6.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig_rh5dg2_exp3_l_corner.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d = np.load(DATA_PATH)
    plot_exp1(d)
    plot_exp2(d)
    plot_exp3(d)


if __name__ == "__main__":
    main()
