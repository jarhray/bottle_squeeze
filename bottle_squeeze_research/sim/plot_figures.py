"""
Generate publication-quality Chinese/bilingual analytical figures from sim_data.npz.
Run with Python environment containing matplotlib (e.g. step_mesh or demograsp).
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
DATA_PATH = RESULTS_DIR / "sim_data.npz"

# Register Noto Sans CJK fonts explicitly so Chinese text renders sharply with zero missing glyphs
_cjk_families = []
for _fpath in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]:
    if Path(_fpath).exists():
        font_manager.fontManager.addfont(_fpath)
        _prop = font_manager.FontProperties(fname=_fpath)
        _fam = _prop.get_name()
        if _fam not in _cjk_families:
            _cjk_families.append(_fam)

# Clean scientific styling with CJK font support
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
    "axes.titlesize": 11.5,
    "legend.fontsize": 9.2,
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


def smooth_signal(x: np.ndarray, win: int = 11) -> np.ndarray:
    """Zero-phase moving average (~20 Hz tactile sensor bandwidth) to remove 1 kHz contact chatter."""
    if win <= 1 or len(x) < win:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(win) / win
    return np.convolve(xp, kernel, mode="valid")[: len(x)]


def plot_fig1_decoupling(d):
    """Q1: Hold-Squeeze Mechanical Decoupling under corner unload + wiping disturbance + endpoint suck-back."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharex=True)
    fig.suptitle(
        "科学问题一仿真验证：软瓶空间刚度异质性与多指“持—挤”正交解耦（MuJoCo 6-DoF 自由体）",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    modes = [
        ("gripper", "平行夹爪（夹持与挤压共轴耦合）", C_RED, "-."),
        ("synergy", "多指同步捏合（单协同耦合）", C_GOLD, "--"),
        ("decoupled", "持—挤解耦灵巧手（Ours）", C_TEAL, "-"),
    ]

    t = d["exp1__decoupled__t"]

    # Highlight phases on all axes
    def shade_phases(ax):
        ax.axvspan(1.05, 1.70, color="#EDF2F7", alpha=0.85, zorder=0)
        ax.axvspan(2.35, 3.00, color="#FFF5F5", alpha=0.75, zorder=0)

    # Panel A: Squeeze command & internal gauge pressure (decoupled reference)
    ax = axes[0, 0]
    shade_phases(ax)
    ax.plot(t, d["exp1__decoupled__sqz_cmd_mm"], color=C_ORANGE, lw=2.2, label="挤压指目标行程 (mm)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(t, d["exp1__decoupled__p_kpa"], color=C_BLUE, lw=1.8, ls="--", label="瓶内表压 ΔP (kPa)")
    ax2.axhline(0.0, color=C_GRAY, lw=0.8, ls=":")
    ax.set_ylabel("挤压行程 (mm)", color=C_ORANGE)
    ax2.set_ylabel("瓶内表压 (kPa)", color=C_BLUE)
    ax.set_title("(a) 过弯卸力与终点回吸时序（外加 1.45 N 擦拭反力）")
    ax.text(1.37, 4.9, "过弯卸力区", ha="center", fontsize=8.8, color=C_GRAY, fontweight="bold")
    ax.text(2.67, 4.9, "终点负压回吸", ha="center", fontsize=8.8, color=C_RED, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Effective holding normal force (Support zone for hands, squeeze jaw for gripper)
    ax = axes[0, 1]
    shade_phases(ax)
    for m, lbl, col, ls in modes:
        fn = d[f"exp1__{m}__f_sqz_n"] if m == "gripper" else d[f"exp1__{m}__f_sup_n"]
        ax.plot(t, smooth_signal(fn, 13), color=col, ls=ls, lw=2.3, label=lbl)
    ax.set_ylabel("有效持握区法向支撑力 (N)")
    ax.set_title("(b) 卸力与回吸期间的法向持握力变化（20 Hz 触觉滤波）")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Nozzle tip pose drift (mm) - clip visual axis to 25 mm so drop failure is dramatic yet readable
    ax = axes[1, 0]
    shade_phases(ax)
    for m, lbl, col, ls in modes:
        drift = np.minimum(d[f"exp1__{m}__nozzle_drift_mm"], 26.0)
        ax.plot(t, drift, color=col, ls=ls, lw=2.3, label=lbl)
    ax.axhline(2.0, color=C_GRAY, lw=1.0, ls=":", label="典型涂布定位容差 (2.0 mm)")
    ax.set_ylim(-0.5, 28.5)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("瓶嘴位姿漂移 (mm，截断显示 26 mm)")
    ax.set_title("(c) 瓶嘴相对腕部位姿漂移（平行夹爪过弯掉瓶、同步手回吸滑脱）")
    dec_max_drift = float(np.max(d["exp1__decoupled__nozzle_drift_mm"]))
    dec_max_tilt = float(np.max(d["exp1__decoupled__tilt_deg"]))
    ax.annotate("平行夹爪卸力失稳掉落!", xy=(1.15, 25.5), xytext=(1.35, 21.0),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4), fontsize=8.8, color=C_RED, fontweight="bold")
    ax.annotate("同步手回吸滑脱", xy=(2.70, 15.0), xytext=(1.68, 14.5),
                arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=1.4), fontsize=8.8, color="#975A16", fontweight="bold")
    ax.annotate(f"解耦手全程 ≤ {dec_max_drift:.2f} mm", xy=(2.65, dec_max_drift), xytext=(1.60, 6.2),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.8, color=C_TEAL, fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel D: Bottle tilt angle (deg)
    ax = axes[1, 1]
    shade_phases(ax)
    for m, lbl, col, ls in modes:
        tilt = np.minimum(d[f"exp1__{m}__tilt_deg"], 20.0)
        ax.plot(t, tilt, color=col, ls=ls, lw=2.3, label=lbl)
    ax.set_ylim(-0.5, 21.0)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("瓶身偏摆倾角 (deg，截断显示 20°)")
    ax.set_title("(d) 1.45 N 擦拭反力矩下的瓶身倾转稳定性")
    ax.annotate(f"解耦手最大倾角仅 {dec_max_tilt:.2f}°", xy=(2.0, dec_max_tilt + 0.05), xytext=(1.2, 6.5),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=9.0, color=C_TEAL, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig1_stiffness_decoupling.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_hysteresis(d):
    """Q2: Air-fluid hysteresis loops, pre-flow tactile stiffness fingerprint, and equal-flow bleed tail."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    fig.suptitle(
        "科学问题二仿真验证：气—液—固耦合迟滞机理与触觉主动阻抗指纹（无内置气压计）",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    series = [
        ("fill80_v10", "80% 满瓶（低气容，常规粘度）", C_BLUE, "-"),
        ("fill50_v10", "50% 半瓶（中气容，常规粘度）", C_TEAL, "-"),
        ("fill20_v10", "20% 残瓶（高气容，常规粘度）", C_ORANGE, "-"),
        ("fill50_v16", "50% 半瓶（高粘度 1.6×）", C_PURPLE, "--"),
    ]

    # Panel A: Tactile Force vs Squeeze Displacement Hysteresis Loop (F vs q)
    ax = axes[0, 0]
    for key, lbl, col, ls in series:
        q = smooth_signal(d[f"exp2__{key}__sqz_mm"], 15)
        f = smooth_signal(d[f"exp2__{key}__f_sqz_n"], 19)
        ax.plot(q, f, color=col, ls=ls, lw=2.3, label=lbl)
    ax.axvspan(0.85, 2.05, color="#EDF2F7", alpha=0.85, zorder=0)
    ax.annotate("起流前预压探针区\ndF/dq 直接区分余量", xy=(1.65, 4.2), xytext=(2.65, 1.8),
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1.3),
                ha="center", fontsize=8.4, color=C_GRAY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E0", alpha=0.92))
    ax.set_xlabel("挤压指合拢位移 q (mm)")
    ax.set_ylabel("挤压区法向触觉力 F_n (N)")
    ax.set_title("(a) 等行程加压—保压—泄压“力-位移”触觉迟滞环")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)

    # Panel B: Flow rate response under identical squeeze wave (exposing start delay & huge peak divergence)
    ax = axes[0, 1]
    t = d["exp2__fill50_v10__t"]
    for key, lbl, col, ls in series:
        qflow = smooth_signal(d[f"exp2__{key}__flow_ml_s"], 11)
        ax.plot(t, qflow, color=col, ls=ls, lw=2.3, label=lbl)
    ax.axvspan(1.0, 1.5, color="#EDF2F7", alpha=0.80, zorder=0)
    ax.text(1.25, 1.48, "手指保压静止", ha="center", fontsize=8.6, color=C_GRAY, fontweight="bold")
    ax.annotate("80% 起流快 (0.21s)\n极易爆浆 (1.43 mL/s)", xy=(1.05, 1.32), xytext=(0.05, 1.15),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3), fontsize=8.3, color=C_BLUE, fontweight="bold")
    ax.annotate("20% 起流迟滞达 0.53s", xy=(0.53, 0.04), xytext=(0.05, 0.62),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3), fontsize=8.3, color=C_ORANGE, fontweight="bold")
    ax.set_ylim(-0.04, 1.62)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("喷嘴瞬时流量 Q (mL/s)")
    ax.set_title("(b) 相同挤压动作下的出料响应分化（同动作异结果）")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.2)

    # Panel C: Pre-flow tactile stiffness dF/dq vs Start-of-flow delay bar/scatter summary
    ax = axes[1, 0]
    bar_keys = ["fill80_v10", "fill50_v10", "fill20_v10", "fill50_soft"]
    bar_labels = ["80% 满瓶", "50% 半瓶", "20% 残瓶", "50% 软壁瓶"]
    k_vals = [float(d[f"exp2__{k}__k_init_n_per_mm"][0]) for k in bar_keys]
    t_starts = [float(d[f"exp2__{k}__t_start"][0]) for k in bar_keys]
    x = np.arange(len(bar_keys))
    w = 0.36
    b1 = ax.bar(x - w/2, k_vals, width=w, color=C_TEAL, alpha=0.88, label="起流前触觉刚度 dF/dq (N/mm)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w/2, t_starts, width=w, color=C_ORANGE, alpha=0.88, label="起流延迟时间 t_start (s)")
    for rect, v in zip(b1, k_vals):
        ax.text(rect.get_x() + rect.get_width()/2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=C_TEAL, fontweight="bold")
    for rect, v in zip(b2, t_starts):
        ax2.text(rect.get_x() + rect.get_width()/2, v + 0.015, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.5, color=C_ORANGE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels)
    ax.set_ylim(0, 4.5)
    ax2.set_ylim(0, 0.70)
    ax.set_ylabel("初始触觉刚度斜率 (N/mm)", color=C_TEAL)
    ax2.set_ylabel("起流死区延迟 (s)", color=C_ORANGE)
    ax.set_title("(c) 起流前 0.34s 主动阻抗指纹与出料死区的强负相关")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel D: Equal-flow freeze-hold pneumatic RC discharge tailing
    ax = axes[1, 1]
    for fill, col, lbl in [(80, C_BLUE, "80% 满瓶"), (50, C_TEAL, "50% 半瓶"), (20, C_ORANGE, "20% 残瓶")]:
        t_f = d[f"exp2__tail_fill{fill}__t"]
        q_f = smooth_signal(d[f"exp2__tail_fill{fill}__flow_ml_s"], 15)
        bleed = float(d[f"exp2__tail_fill{fill}__extra_vol_ml"][0]) * 1000.0
        ax.plot(t_f, q_f, color=col, lw=2.4, label=f"{lbl}（停指后残余溢料 {bleed:.0f} μL）")
    ax.axvline(0.80, color=C_RED, ls="--", lw=1.4)
    ax.text(0.92, 0.14, "t = 0.80s 手指完全静止\n仅靠顶部空气弹簧继续排液!", fontsize=8.5, color=C_RED, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FEB2B2", alpha=0.90))
    ax.set_xlim(0.2, 5.5)
    ax.set_ylim(0.0, 0.46)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("喷嘴流量 Q (mL/s)")
    ax.set_title("(d) 等初流(0.37 mL/s) 停指泄压对比：空气弹簧 RC 拖尾效应")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.4)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig2_hysteresis_fingerprint.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_l_corner(d):
    """Q3: L-corner coating benchmark: No-haptics vision-lag teleop vs Anticipatory dual-timescale coordination."""
    fig = plt.figure(figsize=(13.2, 7.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], width_ratios=[1.15, 1.15, 1.0])
    fig.suptitle(
        "科学问题三仿真验证：L 型圆角涂布对比（无力反馈视觉滞后遥操作 vs 前瞻调压—臂速双通道协同，35% 余量）",
        fontsize=13.0, fontweight="bold", y=0.98,
    )

    strats = [
        ("open_loop", "开环恒定挤压", C_GRAY, ":"),
        ("vision_teleop", "无力反馈视觉滞后遥操作 (260ms)", C_RED, "--"),
        ("reactive_tactile", "纯反应式触觉闭环（无前瞻）", C_GOLD, "-."),
        ("anticipatory_ours", "前瞻调压+臂速协同+回吸 (Ours)", C_TEAL, "-"),
    ]

    # Top-left: Bead width along arc length s
    ax_w = fig.add_subplot(gs[0, :2])
    ax_w.axvspan(60.0, 83.6, color="#EDF2F7", alpha=0.9, zorder=0)
    ax_w.axhspan(4.8, 7.2, color="#E6FFFA", alpha=0.75, zorder=0, label="合格线宽带 6.0 ± 20%")
    ax_w.axhline(6.0, color=C_TEAL, lw=1.1, ls=":")
    for st, lbl, col, ls in strats:
        s = d[f"exp3__{st}__s_mm"]
        w = d[f"exp3__{st}__bead_width_mm"]
        act = (d[f"exp3__{st}__is_active"] > 0.5) & (d[f"exp3__{st}__v_mm_s"] > 1.0)
        ax_w.plot(s[act], w[act], color=col, ls=ls, lw=2.3, label=lbl)
    ax_w.text(71.8, 0.9, "90° 圆角减速段\n(R = 15 mm)", ha="center", va="bottom", fontsize=8.5, color=C_GRAY, fontweight="bold")
    tele_over = float(d["exp3__vision_teleop__metrics"][2])
    ours_mae = float(d["exp3__anticipatory_ours__metrics"][0])
    ours_over = float(d["exp3__anticipatory_ours__metrics"][2])
    ax_w.annotate(f"无力反馈遥操作：\n起头盲捏滞后 + 过弯堆料过冲 {tele_over:.0f}%", xy=(60.5, 11.8), xytext=(11.0, 13.8),
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4), fontsize=8.5, color=C_RED, fontweight="bold")
    ax_w.annotate(f"Ours：提前预泄压+臂速微调\nMAE 仅 {ours_mae:.2f} mm，过冲压降至 {ours_over:.1f}%", xy=(75.0, 6.2), xytext=(90.0, 11.2),
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.4), fontsize=8.5, color=C_TEAL, fontweight="bold")
    ax_w.set_xlim(0, 144)
    ax_w.set_ylim(0, 19.5)
    ax_w.set_xlabel("沿 L 型路径弧长 s (mm)")
    ax_w.set_ylabel("瞬时涂布线宽 w(s) (mm)")
    ax_w.set_title("(a) 沿路径线宽均匀性对比（目标 6.0 mm）")
    ax_w.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=8.0)

    # Top-right: Quantitative metrics bar comparison
    ax_m = fig.add_subplot(gs[0, 2])
    short_names = ["开环\n挤压", "无力反馈\n遥操作", "反应式\n触觉", "前瞻协同\n(Ours)"]
    maes = [float(d[f"exp3__{st}__metrics"][0]) for st, *_ in strats]
    covs = [float(d[f"exp3__{st}__metrics"][3]) for st, *_ in strats]
    x = np.arange(len(strats))
    w_bar = 0.36
    b1 = ax_m.bar(x - w_bar/2, maes, width=w_bar, color=C_ORANGE, alpha=0.88, label="线宽 MAE (mm ↓)")
    ax_m2 = ax_m.twinx()
    ax_m2.spines["top"].set_visible(False)
    b2 = ax_m2.bar(x + w_bar/2, covs, width=w_bar, color=C_TEAL, alpha=0.85, label="±20% 合格率 (% ↑)")
    for r, v in zip(b1, maes):
        ax_m.text(r.get_x() + r.get_width()/2, v + 0.12, f"{v:.2f}", ha="center", fontsize=8.2, color=C_ORANGE, fontweight="bold")
    for r, v in zip(b2, covs):
        ax_m2.text(r.get_x() + r.get_width()/2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.2, color=C_TEAL, fontweight="bold")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels(short_names, fontsize=8.6)
    ax_m.set_ylim(0, 5.8)
    ax_m2.set_ylim(0, 100)
    ax_m.set_ylabel("平均绝对误差 (mm)", color=C_ORANGE)
    ax_m2.set_ylabel("段内合格覆盖率 (%)", color=C_TEAL)
    ax_m.set_title("(b) 核心工艺验收指标汇总")
    l1, lb1 = ax_m.get_legend_handles_labels()
    l2, lb2 = ax_m2.get_legend_handles_labels()
    ax_m.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, framealpha=0.92, fontsize=8.0)

    # Bottom row: 2D Spatial Coating Maps (Open-Loop vs Vision-Lag Teleop vs Anticipatory Ours)
    spatial_cases = [
        ("open_loop", "(c) 2D 试片成品：开环挤压（圆角严重堆料+尾滴）"),
        ("vision_teleop", "(d) 2D 试片成品：无力反馈遥操作（起头滞后+波浪过冲）"),
        ("anticipatory_ours", "(e) 2D 试片成品：前瞻双通道协同 + 回吸 (Ours)"),
    ]
    for col_idx, (st, title) in enumerate(spatial_cases):
        ax_s = fig.add_subplot(gs[1, col_idx])
        xs = d[f"exp3__{st}__x_mm"]
        ys = d[f"exp3__{st}__y_mm"]
        ws = d[f"exp3__{st}__bead_width_mm"]
        act = (d[f"exp3__{st}__is_active"] > 0.5) & (d[f"exp3__{st}__v_mm_s"] > 1.0)
        drool_ul = float(d[f"exp3__{st}__metrics"][4]) * 1000.0
        over_pct = float(d[f"exp3__{st}__metrics"][2])

        # Draw target 6mm reference corridor in soft gray
        ax_s.plot([0, 60], [0, 0], color="#CBD5E0", lw=9.5, solid_capstyle="round", zorder=1)
        th = np.linspace(0, 0.5 * np.pi, 30)
        ax_s.plot(60 + 15 * np.sin(th), 15 * (1 - np.cos(th)), color="#CBD5E0", lw=9.5, zorder=1)
        ax_s.plot([75, 75], [15, 75], color="#CBD5E0", lw=9.5, solid_capstyle="round", zorder=1)

        # Draw deposited colored gel bead with linewidth proportional to actual simulated bead width!
        xa, ya, wa = xs[act], ys[act], ws[act]
        pts = np.array([xa, ya]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        # Color encodes deviation from target 6.0 mm: blue=nominal, red=overshoot, pale=under-extrusion
        w_mid = 0.5 * (wa[:-1] + wa[1:])
        norm = plt.Normalize(2.0, 12.0)
        lc = LineCollection(
            segs,
            cmap="coolwarm",
            norm=norm,
            linewidths=np.clip(w_mid * 1.45, 0.6, 18.0),
            capstyle="round",
            zorder=3,
        )
        lc.set_array(w_mid)
        ax_s.add_collection(lc)

        # Draw endpoint residual drool dot proportional to drool volume
        if drool_ul > 15.0:
            ax_s.scatter([75.0], [79.5], s=drool_ul * 1.5, color="#9B2C2C", alpha=0.82, zorder=4)
            ax_s.text(68.0, 79.5, f"尾滴 {drool_ul:.0f} μL", fontsize=8.2, color="#9B2C2C", ha="right", va="center", fontweight="bold")

        ax_s.set_xlim(-10, 94)
        ax_s.set_ylim(-14, 90)
        ax_s.set_aspect("equal")
        ax_s.set_xlabel("X (mm)")
        if col_idx == 0:
            ax_s.set_ylabel("Y (mm)")
        ax_s.set_title(title, fontsize=9.8)
        ax_s.text(
            0.04, 0.45, f"圆角最大过冲:\n{over_pct:.1f}%",
            transform=ax_s.transAxes, fontsize=8.6, fontweight="bold",
            color=(C_TEAL if over_pct < 25 else C_RED),
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD5E0", alpha=0.94),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig3_teleop_phase_lag.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_tactile_il(d):
    """Exp 4: PyTorch Tactile-Proprioceptive Latent Estimator accuracy & Unseen-Bottle Generalization."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7))
    fig.suptitle(
        "触觉—本体时序隐状态编码器（PyTorch 1D-CNN，无内置气压计）与未见瓶况跨工况泛化验证",
        fontsize=13.0, fontweight="bold", y=0.99,
    )

    Y_test = d["exp4__Y_test"]
    Y_pred = d["exp4__Y_pred"]
    r2_p, mae_p, r2_q, mae_q, r2_f, mae_f = d["exp4__estimator_metrics"]

    # Panel A: Unseen test set internal gauge pressure prediction vs ground truth
    ax = axes[0]
    p_true, p_hat = Y_test[:, 0], Y_pred[:, 0]
    idx = np.linspace(0, len(p_true) - 1, min(700, len(p_true)), dtype=int)
    ax.scatter(p_true[idx], p_hat[idx], s=14, alpha=0.55, color=C_BLUE, edgecolors="none")
    lim = [min(p_true.min(), p_hat.min()) - 0.5, max(p_true.max(), p_hat.max()) + 0.5]
    ax.plot(lim, lim, color=C_RED, ls="--", lw=1.6, label="理想预测 y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("真实瓶内表压 $\\Delta P$ (kPa)")
    ax.set_ylabel("触觉-本体网络预测 $\\Delta \\hat{P}$ (kPa)")
    ax.set_title("(a) 盲态瓶内气压反演（10 个未见瓶况）")
    ax.text(
        0.06, 0.78, f"$R^2$ = {r2_p:.3f}\nMAE = {mae_p:.2f} kPa\n(零内置气压计)",
        transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.35", fc="#EBF8FF", ec=C_BLUE, alpha=0.92),
    )
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Unseen test set residual fill ratio prediction vs ground truth
    ax = axes[1]
    f_true, f_hat = Y_test[:, 2] * 100.0, Y_pred[:, 2] * 100.0
    ax.scatter(f_true[idx], f_hat[idx], s=14, alpha=0.55, color=C_TEAL, edgecolors="none")
    ax.plot([15, 85], [15, 85], color=C_RED, ls="--", lw=1.6, label="理想预测 y = x")
    ax.set_xlim(15, 85)
    ax.set_ylim(15, 85)
    ax.set_xlabel("真实瓶内余量 $\\alpha$ (%)")
    ax.set_ylabel("触觉-本体网络预测 $\\hat{\\alpha}$ (%)")
    ax.set_title("(b) 同外观盲态瓶内余量估计")
    ax.text(
        0.06, 0.78, f"$R^2$ = {r2_f:.3f}\nMAE = {mae_f*100:.1f}%\n(随机硬度与粘度)",
        transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.35", fc="#E6FFFA", ec=C_TEAL, alpha=0.92),
    )
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Closed-loop L-corner MAE comparison across 6 unseen (fill, viscosity, wall) bottles
    ax = axes[2]
    labels = [
        "80%低粘", "75%高粘", "50%基准", "45%软壁", "25%残瓶", "20%高粘"
    ]
    vis_mae = d["exp4__vis_only_maes"]
    tac_mae = d["exp4__tac_lat_maes"]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w/2, vis_mae, width=w, color=C_RED, alpha=0.80, label=f"纯视觉策略 (均MAE={vis_mae.mean():.2f}mm)")
    b2 = ax.bar(x + w/2, tac_mae, width=w, color=C_TEAL, alpha=0.90, label=f"触觉隐状态策略 (均MAE={tac_mae.mean():.2f}mm)")
    for r, v in zip(b1, vis_mae):
        ax.text(r.get_x() + r.get_width()/2, v + 0.2, f"{v:.1f}", ha="center", fontsize=7.8, color=C_RED, fontweight="bold")
    for r, v in zip(b2, tac_mae):
        ax.text(r.get_x() + r.get_width()/2, v + 0.2, f"{v:.2f}", ha="center", fontsize=7.8, color=C_TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, fontsize=8.8)
    ax.set_ylim(0, max(vis_mae) * 1.18)
    ax.set_ylabel("L 型涂布线宽 MAE (mm ↓)")
    ax.set_title("(c) 6 组未见瓶况闭环泛化对比")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = RESULTS_DIR / "fig4_tactile_estimator_il.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    d = np.load(DATA_PATH, allow_pickle=True)
    plot_fig1_decoupling(d)
    plot_fig2_hysteresis(d)
    plot_fig3_l_corner(d)
    plot_fig4_tactile_il(d)
    print("All figures generated successfully.")


if __name__ == "__main__":
    main()
