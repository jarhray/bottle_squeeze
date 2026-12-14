"""
Generate two clean, plain-spoken 2x2 summary figures from archived simulation data
for the concise 6-slide advisor deck (Questions + Purpose of Current Simulations):
  1. results/fig_ppt_sim2_purpose.png (Simulation Group 2 -> Question 2)
  2. results/fig_ppt_sim3_purpose.png (Simulation Group 3 -> Question 3)
"""

from __future__ import annotations

import sys
from pathlib import Path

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

import identifiability_probe as g2  # noqa: E402


def plot_sim2_purpose(out_png: Path):
    d_rh = np.load(RES_DIR / "rh5dg2_exp_data.npz", allow_pickle=True)
    d_g = np.load(RES_DIR / "generalized_exp_data.npz", allow_pickle=True)
    col = g2.find_collision_pair()

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=180, facecolor="white")
    fig.suptitle(
        "第二组仿真（对应问题二）：气腔溢料回吸检验与外部触觉参数可辨识性分析",
        fontsize=13.0, fontweight="bold", color="#183B3B", y=0.965,
    )

    # (a) Equal triangular squeeze -> ~3x flow difference
    ax = axes[0, 0]
    for key, lbl, c, ls in [
        ("fill80_v10", "80% 满瓶 (100 mL 气腔)", "#1D4ED8", "-"),
        ("fill50_v10", "50% 半瓶 (250 mL 气腔)", "#0F766E", "-"),
        ("fill20_v10", "20% 残瓶 (400 mL 气腔)", "#D97706", "-"),
        ("fill50_v16", "50% 半瓶 (高黏 1.6×)", "#7C3AED", "--"),
    ]:
        ax.plot(d_rh[f"exp2__{key}__t"], d_rh[f"exp2__{key}__flow_ml_s"], ls=ls, color=c, lw=2.2, label=lbl)
    ax.set_xlabel("时间 (s)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("出料流量 Q (mL/s)", fontsize=9.8, fontweight="bold")
    ax.set_title("(a) 相同手指挤压行程下的出料差异（差近 3 倍）", fontsize=10.6, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    # (b) Freeze all 13 joints at equal initial flow -> residual bleed
    ax = axes[0, 1]
    for fill, lbl, c in [
        (80, "80% 满瓶：停手后多流 1.02 mL", "#1D4ED8"),
        (50, "50% 半瓶：停手后多流 1.36 mL", "#0F766E"),
        (20, "20% 残瓶：停手后多流 1.54 mL", "#DC2626"),
    ]:
        ax.plot(d_rh[f"exp2__tail_fill{fill}__t"], d_rh[f"exp2__tail_fill{fill}__flow_ml_s"], color=c, lw=2.2, label=lbl)
    ax.axvline(1.60, color="#334155", ls="--", lw=1.3)
    ax.text(1.75, 0.08, "t=1.6 s 冻住全部 13 关节：\n压缩空气仍继续推液\n→ 必须主动张指回吸",
            fontsize=8.6, color="#991B1B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF5F5", ec="#FCA5A5"))
    ax.set_xlabel("时间 (s)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("出料流量 Q (mL/s)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 等初流冻住手指后的空气腔残余溢料", fontsize=10.6, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper right")

    # (c) Pre-flow slope collision when wall stiffness is unknown
    ax = axes[1, 0]
    ax.plot(col["x1_mm"], col["f1_ref"], "o-", color="#0F766E", lw=2.3, ms=4, label="50% 软壁 (0.60× 刚度)")
    ax.plot(col["x1_mm"], col["f1_hard"], "s--", color="#DC2626", lw=2.2, ms=4,
            label=f"{col['hard_theta'][0]*100:.0f}% 硬壁 ({col['hard_theta'][1]:.1f}× 刚度)")
    ax.fill_between(col["x1_mm"], col["f1_ref"] - 0.30, col["f1_ref"] + 0.30,
                    color="#99F6E4", alpha=0.35, label="±0.3 N 触觉噪声带")
    ax.set_xlabel("单侧压入量 x (mm)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("单侧指尖法向力 F (N)", fontsize=9.8, fontweight="bold")
    ax.set_title(f"(c) 单看起流前按压：软壁与残瓶重叠 (差 {col['p1_rmse_n']:.2f} N)",
                 fontsize=10.6, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    # (d) Probing protocols identifiability RMSE
    ax = axes[1, 1]
    prots = ["P1", "P2_tac", "P2_fr3", "P3_tac", "P3_fr3"]
    plbls = ["仅慢压\n斜率", "+指尖\n称重", "+机械臂\n外力称重", "+触觉称重\n+保压1s", "+臂称重\n+保压1s"]
    x = np.arange(len(prots))
    w = 0.25
    ra = [float(d_g[f"g2__{p}__rmse"][0]) for p in prots]
    rk = [float(d_g[f"g2__{p}__rmse"][1]) for p in prots]
    rm = [float(d_g[f"g2__{p}__rmse"][2]) for p in prots]
    b1 = ax.bar(x - w, ra, w, label="余量 α 误差 (0~1)", color="#0F766E")
    b2 = ax.bar(x, rk, w, label="壁刚度误差 (倍数)", color="#2563EB")
    b3 = ax.bar(x + w, rm, w, label="黏度 μ 误差 (倍数)", color="#D97706")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.02, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.4, color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(plbls, fontsize=8.6)
    ax.set_ylabel("蒙特卡洛估计 RMSE (↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, max(rk) * 1.24)
    ax.set_title("(d) 不同探测动作组合的参数估计误差对比", fontsize=10.6, fontweight="bold", color="#183B3B")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.1, loc="upper right")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved -> {out_png}")


def plot_sim3_purpose(out_png: Path):
    d_rh = np.load(RES_DIR / "rh5dg2_exp_data.npz", allow_pickle=True)
    d_g = np.load(RES_DIR / "generalized_exp_data.npz", allow_pickle=True)
    d_s = np.load(RES_DIR / "sim_data.npz", allow_pickle=True)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=180, facecolor="white")
    fig.suptitle(
        "第三组仿真（对应问题三）：L 型拐弯排坑、连续 5 工件余量漂移与触觉估压检验",
        fontsize=13.0, fontweight="bold", color="#183B3B", y=0.965,
    )

    # (a) Single workpiece L-corner 4 rules trap check
    ax = axes[0, 0]
    for st, lbl, col, ls, lw in [
        ("open_loop", "开环恒定挤压 (MAE 5.03)", "#64748B", ":", 1.8),
        ("reactive_tactile", "直接跟原始总触觉力 (MAE 4.47)", "#D97706", "-.", 2.0),
        ("vision_teleop", "无力觉视觉延迟遥操作 (过冲 113%)", "#DC2626", "--", 2.1),
        ("anticipatory_ours", "已知曲率前瞻+调臂速基准 (MAE 0.40)", "#0F766E", "-", 2.4),
    ]:
        m_act = d_rh[f"exp3__{st}__is_active"] > 0.5
        ax.plot(d_rh[f"exp3__{st}__s_mm"][m_act], d_rh[f"exp3__{st}__bead_width_mm"][m_act],
                ls=ls, color=col, lw=lw, label=lbl)
    ax.axhline(6.5, color="#1E293B", ls=":", lw=1.1)
    ax.axvspan(70.0, 101.4, color="#FEF3C7", alpha=0.45)
    ax.text(85.7, 18.2, "90°拐弯", ha="center", fontsize=8.4, color="#92400E", fontweight="bold")
    ax.set_xlabel("L 型路径弧长 s (mm)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("涂布线宽 (mm)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 20.5)
    ax.set_title("(a) 单工件排坑：直跟总力与无力觉遥操作均失真", fontsize=10.5, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.7, loc="upper right")

    # (b) 5-workpiece continuous drift (80% -> 20%) at mu=1.0x
    ax = axes[0, 1]
    fills_pct = [int(round(x * 100)) for x in d_g["g3__fills"]]
    for ck, lbl, col, mk in [
        ("fixed_preview", "按 50% 半瓶锁死参数前瞻", "#DC2626", "o--"),
        ("adaptive", "初探称重 + 在线更新参数前瞻", "#0F766E", "s-"),
        ("oracle", "已知真实参数前瞻 (参考上界)", "#2563EB", "d-."),
    ]:
        ax.plot(fills_pct, d_g[f"g3__mu10__{ck}__mae"], mk, color=col, lw=2.3, ms=5.5, label=lbl)
    ax.invert_xaxis()
    ax.set_xlabel("连续 5 个工件起始余量 (%) [第1件 → 第5件]", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("全段线宽 MAE (mm ↓)", fontsize=9.8, fontweight="bold")
    ax.set_title("(b) 同瓶连续涂 5 件：锁死半瓶参数两头失准", fontsize=10.5, fontweight="bold", color="#183B3B")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="upper left")

    # (c) Cross-viscosity 5-workpiece mean MAE
    ax = axes[1, 0]
    x = np.arange(3)
    w = 0.24
    mtags = ["mu8", "mu10", "mu13"]
    for off, ck, lbl, col in [
        (-w, "reactive", "纯反应式触觉 PI", "#94A3B8"),
        (0.0, "fixed_preview", "固定半瓶参数前瞻", "#DC2626"),
        (+w, "adaptive", "初探+在线更新前瞻", "#0F766E"),
    ]:
        vals = [float(np.mean(d_g[f"g3__{mt}__{ck}__mae"])) for mt in mtags]
        bars = ax.bar(x + off, vals, w, label=lbl, color=col, alpha=0.90)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.04, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(["低黏 0.8×", "标准 1.0×", "高黏 1.3×"], fontsize=9.6)
    ax.set_ylabel("5 工件平均线宽 MAE (mm ↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, 3.35)
    ax.set_title("(c) 跨三种未知黏度的 5 工件平均误差", fontsize=10.5, fontweight="bold", color="#183B3B")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.1, loc="upper left")

    # (d) Short tactile history 1D-CNN unseen bottle test (exposing full-bottle position-step issue)
    ax = axes[1, 1]
    raw_lbls = [str(x) for x in d_s["exp4__case_labels"]]
    short_lbls = [s.replace(" ", "").replace("+", "\n") for s in raw_lbls]
    vis_m = d_s["exp4__vis_only_maes"]
    tac_m = d_s["exp4__tac_lat_maes"]
    xg = np.arange(len(short_lbls))
    wb = 0.34
    ax.bar(xg - wb / 2, vis_m, wb, label="无触觉纯视觉基准 (均 4.62 mm)", color="#DC2626", alpha=0.82)
    b_t = ax.bar(xg + wb / 2, tac_m, wb, label="0.4s 触觉历史估压 (均 0.90 mm)", color="#0F766E", alpha=0.92)
    for b in b_t:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
    ax.annotate("满瓶气腔硬，纯位置步进偏高\n→ 提醒真机改用 force_set 力控",
                xy=(0.18, 1.55), xytext=(1.3, 6.2),
                arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.4),
                fontsize=8.2, fontweight="bold", color="#92400E",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#FCD34D"))
    ax.set_xticks(xg)
    ax.set_xticklabels(short_lbls, fontsize=7.8)
    ax.set_ylabel("线宽 MAE (mm ↓)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(0, max(vis_m) * 1.18)
    ax.set_title("(d) 触觉短序列估压尝试 (表压 R²=0.966，简化手)", fontsize=10.5, fontweight="bold", color="#183B3B")
    ax.grid(axis="y", alpha=0.28)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.93])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved -> {out_png}")


def main():
    plot_sim2_purpose(RES_DIR / "fig_ppt_sim2_purpose.png")
    plot_sim3_purpose(RES_DIR / "fig_ppt_sim3_purpose.png")


if __name__ == "__main__":
    main()
