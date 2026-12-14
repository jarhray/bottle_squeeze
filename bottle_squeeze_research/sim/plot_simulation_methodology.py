"""
Generate 3 High-Clarity Explanatory Diagrams of the Hybrid Simulation Methodology:
  1. fig_method_architecture.png   : Closed-loop Hybrid Simulation Architecture (1 kHz MuJoCo Rigid-Soft
                                     Multibody <-> Lumped Gas-Liquid-Solid Kernel <-> 100 Hz Decoupled Control)
  2. fig_method_anatomy.png        : Real RH5DG2 (13-DoF + 5 Mimic) × Ø66mm×225mm Segmented Rigid-Soft
                                     Bottle Geometric Anatomy, Finger Axial Mapping & Collision Bitmask Matrix
  3. fig_method_physics_kernel.png : Lumped Gas-Liquid-Solid Equivalent RC Circuit Schematic + Exact
                                     500 mL Polytropic Air-Spring P(ΔV) & Herschel-Bulkley Q(ΔP) Curves

Usage:
  MUJOCO_GL=egl python bottle_squeeze_research/sim/plot_simulation_methodology.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_bottle_physics import BottleFluidParams
from rh5dg2_experiments import RealRH5DG2ExperimentEnv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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
})

C_DARK = "#1A202C"
C_TEAL = "#0F8B8D"
C_TEAL_BG = "#E6FFFA"
C_ORANGE = "#DD6B20"
C_ORANGE_BG = "#FFFAF0"
C_BLUE = "#2B6CB0"
C_BLUE_BG = "#EBF8FF"
C_PURPLE = "#6B46C1"
C_PURPLE_BG = "#FAF5FF"
C_RED = "#C53030"
C_RED_BG = "#FFF5F5"
C_GRAY = "#4A5568"
C_GRAY_BG = "#F7FAFC"
C_BORDER = "#CBD5E0"


def _box(ax, x, y, w, h, title, body, fc, ec, title_color=C_DARK, title_size=10.5, body_size=8.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3,
    )
    ax.add_patch(box)
    # Header bar
    hdr_h = min(0.055, h * 0.30)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=ec, edgecolor=ec, linewidth=0.5, alpha=0.14, zorder=4,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2 + 0.002, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color, zorder=5)
    ax.text(x + 0.016, y + h - hdr_h - 0.014, body,
            ha="left", va="top", fontsize=body_size, color="#2D3748", linespacing=1.38, zorder=5)


def _arrow(ax, p1, p2, label="", color=C_DARK, rad=0.0, lw=2.0, label_offset=(0, 0), fontsize=8.4):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=7.5,head_width=4.5",
        color=color, linewidth=lw, zorder=6,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p1[0] + p2[0]) + label_offset[0]
        my = 0.5 * (p1[1] + p2[1]) + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fontsize,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=0.8, alpha=0.95), zorder=7)


# ---------------------------------------------------------------------------
# Figure M1: Closed-Loop Hybrid FSI Simulation Architecture
# ---------------------------------------------------------------------------

def plot_fig_method_architecture():
    fig, ax = plt.subplots(figsize=(14.2, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.962, "图 M1：真实 RH5DG2 × 软瓶混合仿真系统架构与双向流固耦合（FSI）闭环原理",
            ha="center", va="center", fontsize=14.2, fontweight="bold", color=C_DARK)
    ax.text(0.5, 0.928, "采用“1 kHz MuJoCo 刚柔接触多体动力学 + 集总气-液-固物理内核 + 100 Hz 解耦控制与三维渲染”双速率协同架构",
            ha="center", va="center", fontsize=9.8, color=C_GRAY)

    # Outer frame: 1 kHz Inner Physics Loop
    inner_frame = FancyBboxPatch(
        (0.025, 0.055), 0.95, 0.535,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F8FAFC", edgecolor="#90CDF4", linewidth=1.8, linestyle="--", zorder=1,
    )
    ax.add_patch(inner_frame)
    ax.text(0.50, 0.568, "高频内环：双向流固耦合（FSI）物理步进  Δt = 1 ms (1000 Hz)，每控制步执行 n_substeps = 10 次",
            ha="center", va="center", fontsize=9.3, fontweight="bold", color=C_BLUE, zorder=2)

    # Outer frame: 100 Hz Outer Control & Sensing Loop
    outer_frame = FancyBboxPatch(
        (0.025, 0.635), 0.95, 0.255,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F0FFF4", edgecolor="#81E6D9", linewidth=1.8, linestyle="--", zorder=1,
    )
    ax.add_patch(outer_frame)
    ax.text(0.042, 0.870, "外环控制与感知层：Δt_ctrl = 10 ms (100 Hz) —— 持-挤正交解耦指令 / 触觉感知 / 遥操作与前瞻策略",
            ha="left", va="center", fontsize=9.5, fontweight="bold", color=C_TEAL, zorder=2)

    # Top Left: Strategy & Controller
    _box(
        ax, 0.045, 0.658, 0.41, 0.190,
        "1. 上层策略与双时间尺度解耦控制器",
        "• 支持 4 种对照策略：开环 / 视觉滞后遥操作 (260ms) / 反应触觉 / 前瞻协同\n"
        "• 慢通道（挤压指）：按曲率前瞻 τ_lead(α) 调节挤压指令 s ∈ [-0.6, 1.0]\n"
        "• 快通道（3-DoF 机械臂）：按估计流量实时调速 v_arm = Q / (1.40·w_des)\n"
        "• 动作分解：hold_level → 小指/无名指锁瓶肩；squeeze_level → 拇/食/中指压瓶腹",
        C_TEAL_BG, C_TEAL, title_color=C_TEAL,
    )

    # Top Right: Tactile & Kinematic Readout
    _box(
        ax, 0.545, 0.658, 0.41, 0.190,
        "2. 分布式三维触觉与状态观测器 (模拟 RH5DG2)",
        "• 遍历 MuJoCo 接触对并调用 mj_contactForce() 提取各指接触力：\n"
        "   - 持握区：小指 + 无名指 + 下掌面法向/切向力 (F_hold_n, F_hold_t)\n"
        "   - 挤压区：拇指 + 食指 + 中指法向/切向力 (F_sqz_n, F_sqz_t)\n"
        "• 监测 6-DoF 瓶嘴位姿漂移、相对倾角、有效瓶腹压入深度与液宽 w(t)",
        C_PURPLE_BG, C_PURPLE, title_color=C_PURPLE,
    )

    # Bottom Left: MuJoCo Rigid-Soft Multibody Engine
    _box(
        ax, 0.045, 0.255, 0.41, 0.280,
        "3. MuJoCo 刚柔接触多体动力学引擎 (Newton, 60 iter)",
        "• 真实 RH5DG2 (RH5DG2_R_2026_01_12.urdf + STL 碰撞/视觉网格)：\n"
        "   - 13 路硬件规格 PD 执行器 (拇指 2.2 Nm, 四指 1.4~1.8 Nm)\n"
        "   - 5 组精确机械联动 <equality> 约束 (拇指 1.0853, 四指 1.1232)\n"
        "• 实测 Ø66mm×225mm (500 mL) 6-DoF 自由体分段软瓶：\n"
        "   - 刚性锥形瓶肩/领环 (防滑锁止) + 4 向弹簧阻尼滑动瓶腹瓣片\n"
        "• 擦拭外扰：将喷嘴切向摩擦/法向反力经 11 cm 力臂映射为 6D 力矩\n"
        "   xfrc_applied = [F_wipe, (r_tip - r_com) × F_wipe]",
        C_BLUE_BG, C_BLUE, title_color=C_BLUE,
    )

    # Bottom Right: Lumped Fluid-Air-Solid Physics Kernel
    _box(
        ax, 0.545, 0.255, 0.41, 0.280,
        "4. 集总气—液—固耦合流体内核 (LumpedFluidBottle)",
        "• 容积压缩映射：ΔV_wall = Σ δ_i · A_eff  (A_eff = 22 cm²/瓣片)\n"
        "• 顶部空气弹簧（多变气体方程，γ = 1.15）：\n"
        "   P_in = P_atm · (V_air,ref / V_headspace)^γ，ΔP = P_in - P_atm\n"
        "• Herschel-Bulkley 剪切变稀非牛顿喷嘴出料 (n = 0.55)：\n"
        "   Q_ss = k_f · [(ΔP - P_yield) / μ]^(1/n) + 一阶流体惯性滞后 τ = 55 ms\n"
        "• 负压回吸与防尾滴：ΔP < -P_suck 时主动吸回弯月面残液并缓慢进气\n"
        "• 实时更新液量 V_liq(t)、余量 α(t) 与总质量 m(t) = m_0 + ρ·V_liq",
        C_ORANGE_BG, C_ORANGE, title_color=C_ORANGE,
    )

    # Bottom Center: Live Visualization & Bead Deposition
    _box(
        ax, 0.16, 0.075, 0.68, 0.125,
        "5. 实时 3D 物理可视化与试片沉积渲染层 (MuJoCo EGL Offscreen / Interactive Viewer)",
        "• 瓶内动态液柱高度 h(α) 与透明瓶腹径向收缩实时同步  • 仅当 Q > 0.015 mL/s 且 z_tip > 1.2 mm 时生成连续液柱与落点液斑\n"
        "• 按流量-臂速守恒 w = Q / (1.40·v_arm) 在 L 型试片实时沉积 260 个 3D 胶珠椭球；喷嘴与试片启用实体碰撞 (contype=4) 杜绝穿模",
        C_GRAY_BG, C_GRAY, title_color=C_DARK, body_size=8.4,
    )

    # Arrows connecting modules
    # 1 -> 3 (13-DoF + 3-DoF commands)
    _arrow(ax, (0.19, 0.658), (0.19, 0.535),
           label="13-DoF 手指目标 + 3-DoF 臂位姿\n(ctrl @ 100 Hz)", color=C_TEAL, label_offset=(-0.01, 0.018))
    # 3 -> 2 (Tactile & pose feedback)
    _arrow(ax, (0.38, 0.535), (0.64, 0.658),
           label="mj_contactForce 3D 触觉\n+ 6-DoF 瓶嘴位姿/倾角", color=C_PURPLE, rad=-0.12, label_offset=(-0.03, 0.02))
    # 2 -> 1 (Feedback observation)
    _arrow(ax, (0.545, 0.755), (0.455, 0.755),
           label="触觉/视觉\n反馈观测", color=C_PURPLE, label_offset=(0.0, 0.045))

    # Bidirectional FSI arrows between 3 and 4
    _arrow(ax, (0.455, 0.445), (0.545, 0.445),
           label="4 瓣片净压入\nδ_i (qpos)", color=C_BLUE, label_offset=(0.0, 0.048))
    _arrow(ax, (0.545, 0.345), (0.455, 0.345),
           label="气压反推力 qfrc_applied\n+ 实时瓶质量 body_mass", color=C_RED, label_offset=(0.0, -0.054))

    # 3 & 4 -> 5 (Rendering)
    _arrow(ax, (0.28, 0.255), (0.34, 0.200), color=C_GRAY, lw=1.6)
    _arrow(ax, (0.72, 0.255), (0.66, 0.200),
           label="Q(t), α(t), ΔP", color=C_ORANGE, lw=1.6, label_offset=(0.075, 0.005))

    plt.tight_layout()
    out = RESULTS_DIR / "fig_method_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure M2: Real RH5DG2 × Ø66mm×225mm Segmented Bottle Anatomy & Collision Mask
# ---------------------------------------------------------------------------

def plot_fig_method_anatomy():
    # Render a crisp real MuJoCo anatomy snapshot of RH5DG2 holding Ø66mm×225mm bottle
    env = RealRH5DG2ExperimentEnv(fill_ratio=0.45, control_dt=0.01)
    env.reset(fill_ratio=0.45, grasp_mode="decoupled")
    for _ in range(35):
        env.step(hold_level=0.96, squeeze_level=0.52, arm_xyz=(0.0, 0.0, 0.0), update_visuals=True)
    renderer = mujoco.Renderer(env.model, height=760, width=680)
    renderer.update_scene(env.data, camera="cam_anatomy")
    img_render = renderer.render().copy()
    renderer.close()

    fig = plt.figure(figsize=(14.4, 8.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.08)
    fig.suptitle(
        "图 M2：真实 RH5DG2（13-DoF URDF）× 实测 Ø66mm×225mm 分段刚柔软瓶几何解剖与碰撞掩码设计",
        fontsize=13.5, fontweight="bold", y=0.97, color=C_DARK,
    )

    # Left: Real MuJoCo 3D Render with key callouts
    ax_l = fig.add_subplot(gs[0, 0])
    ax_l.imshow(img_render)
    ax_l.axis("off")
    ax_l.set_title("(a) MuJoCo 真实 URDF + STL 装配渲染（半透明瓶身与液柱）", fontsize=11.0, fontweight="bold", pad=8)
    # Add clean annotations over the render
    ax_l.annotate("挤压子空间：拇指 + 食指 + 中指\n作用于柔性瓶腹瓣片 (z=106~196mm)",
                  xy=(390, 295), xytext=(28, 72),
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=2.0),
                  fontsize=8.8, fontweight="bold", color=C_ORANGE,
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ORANGE, alpha=0.93))
    ax_l.annotate("持握子空间：无名指 + 小指 + 下掌垫\n锁紧刚性瓶肩与锥台 (z=52~104mm)",
                  xy=(245, 455), xytext=(18, 630),
                  arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=2.0),
                  fontsize=8.8, fontweight="bold", color=C_TEAL,
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_TEAL, alpha=0.93))
    ax_l.annotate("喷嘴实体碰撞保护\n(离试片净空 ~8 mm)",
                  xy=(322, 572), xytext=(395, 675),
                  arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2.0),
                  fontsize=8.6, fontweight="bold", color=C_BLUE,
                  bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_BLUE, alpha=0.93))

    # Right: Engineering Cross-Section Diagram + Collision Bitmask Table
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(-95, 165)
    ax.set_ylim(-28, 245)
    ax.axis("off")
    ax.set_title("(b) 轴向 6 段刚柔建模尺寸（mm）、手指分工落点与碰撞掩码配置", fontsize=11.0, fontweight="bold", pad=8)

    # Substrate plate at z = -8..0
    ax.add_patch(Rectangle((-65, -10), 112, 10, fc="#CBD5E0", ec="#4A5568", lw=1.3))
    ax.text(-9, -5.5, "L 型试片 z=0 (contype=4, aff=1)", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_DARK)

    # Offset bottle origin z_w = +8 mm
    z0 = 8.0
    # 1. Tapered nozzle (z_b = 0..32)
    nozzle_poly = Polygon([(-2.4, z0), (2.4, z0), (11, z0 + 32), (-11, z0 + 32)], fc="#F7FAFC", ec=C_DARK, lw=1.4)
    ax.add_patch(nozzle_poly)
    # 2. Screw cap (32..52, r=27)
    ax.add_patch(Rectangle((-27, z0 + 32), 54, 20, fc="#EDF2F7", ec=C_DARK, lw=1.4))
    # 3. Rigid conical shoulder flare (52..65, r=27->33)
    flare_poly = Polygon([(-27, z0 + 52), (27, z0 + 52), (33, z0 + 65), (-33, z0 + 65)], fc="#B2F5EA", ec=C_TEAL, lw=1.6)
    ax.add_patch(flare_poly)
    # 4. Rigid lower collar (65..104, r=33)
    ax.add_patch(Rectangle((-33, z0 + 65), 66, 39, fc="#E6FFFA", ec=C_TEAL, lw=1.8))
    ax.text(0, z0 + 84.5, "刚性领环 + 锥形防滑肩\nΔV ≈ 0 (高刚度承托区)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_TEAL)
    # 5. Compliant belly (104..198, r=33) with 4 spring panels & inner hard stop
    ax.add_patch(Rectangle((-33, z0 + 104), 66, 94, fc="#EBF8FF", ec=C_BLUE, lw=1.4, ls="--"))
    # Inner hard stop (r=21.5, z_b=106..198)
    ax.add_patch(Rectangle((-21.5, z0 + 106), 43, 92, fc="#E2E8F0", ec="#A0AEC0", lw=1.0, ls=":"))
    ax.text(0, z0 + 151, "内部防穿模硬限位\n(r = 21.5 mm)\n+\n集总气液腔 500 mL", ha="center", va="center", fontsize=8.0, color=C_GRAY)
    # Left & Right deformable sliding panels
    ax.add_patch(Rectangle((-33, z0 + 117), 5.5, 78, fc="#FBD38D", ec=C_ORANGE, lw=1.5))
    ax.add_patch(Rectangle((27.5, z0 + 107), 5.5, 88, fc="#FBD38D", ec=C_ORANGE, lw=1.5))
    # Draw spring arrows on panels
    ax.annotate("", xy=(-23, z0 + 152), xytext=(-32, z0 + 152), arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.6))
    ax.annotate("", xy=(22, z0 + 152), xytext=(32, z0 + 152), arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.6))
    ax.text(0, z0 + 186, "4向弹簧阻尼瓣片\n(k=480 N/m, 0~11mm)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_ORANGE)
    # 6. Rigid top base (198..225, r=33)
    ax.add_patch(Rectangle((-33, z0 + 198), 66, 27, fc="#EDF2F7", ec=C_DARK, lw=1.4))
    ax.text(0, z0 + 211.5, "刚性瓶底 (倒置顶端)", ha="center", va="center", fontsize=8.2, color=C_DARK)

    # Diameter dimension line at top
    ax.annotate("", xy=(-33, z0 + 231), xytext=(33, z0 + 231), arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=1.3))
    ax.text(0, z0 + 236, "外径 Ø66 mm (R = 33 mm)，总高 225 mm（圆柱瓶身 160 mm）", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_DARK)

    # Left side: Axial millimeter scale & zones
    ax.plot([-50, -50], [z0, z0 + 225], color=C_GRAY, lw=1.2)
    z_ticks = [0, 32, 52, 65, 104, 198, 225]
    for zt in z_ticks:
        ax.plot([-53, -47], [z0 + zt, z0 + zt], color=C_GRAY, lw=1.2)
        ax.text(-56, z0 + zt, f"{zt}", ha="right", va="center", fontsize=7.8, color=C_GRAY)
    ax.text(-72, z0 + 112, "瓶体局部坐标 z_b (mm)", rotation=90, ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_GRAY)

    # Right side: Exact RH5DG2 Finger Axial Mapping (after Rx(+90°) mount)
    fingers = [
        (146, 155, "拇指 (Thumb)", "3 主动 + 1 联动 | 挤压瓶腹 (对掌)", C_ORANGE),
        (134, 134, "食指 (Index)", "3 主动 + 1 联动 | 挤压瓶腹", C_ORANGE),
        (112, 112, "中指 (Middle)", "3 主动 + 1 联动 | 挤压瓶腹", C_ORANGE),
        (88,   88, "无名指 (Ring)", "2 主动 + 1 联动 | 锁紧刚性领环", C_TEAL),
        (64,   64, "小指 (Pinky)", "2 主动 + 1 联动 | 锁定锥形瓶肩", C_TEAL),
    ]
    for zf, ztxt, fn, desc, col in fingers:
        ax.annotate("", xy=(34, z0 + zf), xytext=(55, z0 + ztxt),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.9))
        ax.text(58, z0 + ztxt + 2.8, fn, ha="left", va="center", fontsize=8.6, fontweight="bold", color=col)
        ax.text(58, z0 + ztxt - 4.8, desc, ha="left", va="center", fontsize=7.5, color=C_GRAY)

    # Coordinate alignment + Collision Bitmask summary box on lower right
    info_txt = (
        "手部安装姿态变换 Rx(+90°)：\n"
        "  X_h (掌法向) → +X_w (指向瓶心)\n"
        "  Y_h (小指→食指) → +Z_w (沿瓶轴向上)\n"
        "  Z_h (腕→指尖) → -Y_w (包绕瓶身)\n\n"
        "碰撞位掩码矩阵 (contype / conaffinity)：\n"
        "  • 视觉网格 (group=1): 0 / 0 (纯渲染)\n"
        "  • RH5DG2 碰撞体: 2 / 1 (仅碰瓶,防自爆)\n"
        "  • 瓶身/瓶腹瓣片: 1 / 2 (与手接触)\n"
        "  • 喷嘴尖端碰撞体: 1 / 4 (防穿试片)\n"
        "  • L 型试片与桌面: 4 / 1 (支撑/阻挡)"
    )
    ax.text(56, 20, info_txt, ha="left", va="center", fontsize=7.5, color=C_DARK, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.45", fc="#F7FAFC", ec="#A0AEC0", lw=1.2))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = RESULTS_DIR / "fig_method_anatomy.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure M3: Lumped Gas-Liquid-Solid Physics Kernel & Equivalent RC Model
# ---------------------------------------------------------------------------

def plot_fig_method_physics_kernel():
    fig = plt.figure(figsize=(13.8, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.0], hspace=0.34, wspace=0.25)
    fig.suptitle(
        "图 M3：集总气—液—固耦合内核物理建模：等效气液 RC 回路与 500 mL 软瓶非线性特性曲线",
        fontsize=13.4, fontweight="bold", y=0.97, color=C_DARK,
    )

    # Top spanning panel: Clean Equivalent Pneumatic-Hydraulic Circuit Diagram
    ax_s = fig.add_subplot(gs[0, :])
    ax_s.set_xlim(0, 1)
    ax_s.set_ylim(0, 1)
    ax_s.axis("off")
    ax_s.set_title("(a) 软瓶多物理场等效气液 RC 充放电与负压回吸回路原理图", fontsize=11.2, fontweight="bold", pad=4)

    # 5 clean stages from Left to Right
    stages = [
        (0.02, 0.16, 0.165, 0.68, "① 灵巧手挤压输入",
         "拇/食/中指施力 F_sqz\n克服 LDPE 壳体刚度\n  k_wall = 480 N/m\n  c_wall = 10 N·s/m\n产生径向压入 δ_i",
         C_TEAL_BG, C_TEAL),
        (0.22, 0.16, 0.175, 0.68, "② 顶部气腔弹簧 (气容 C)",
         "净排量 ΔV = Σ δ_i·A_eff\n多变压缩 (γ = 1.15)：\n  P_in = P_atm(V_ref/V_hs)^γ\n• 满瓶气腔小 → 刚度高\n• 残瓶气腔大 → 电容大\n  (死区长 + 停指拖尾久)",
         C_BLUE_BG, C_BLUE),
        (0.43, 0.16, 0.175, 0.68, "③ 屈服门槛 + 非牛顿流阻",
         "Herschel-Bulkley 流变：\n• 仅当 ΔP > P_yield (1.4 kPa)\n  越过弯月面与屈服应力\n• 剪切变稀指数 n = 0.55\n  Q_ss = k_f[(ΔP-P_y)/μ]^(1/n)\n• 惯性滞后 τ = 55 ms",
         C_ORANGE_BG, C_ORANGE),
        (0.64, 0.16, 0.165, 0.68, "④ 喷嘴出液与线宽映射",
         "实流 Q(t) 消耗液量：\n  V_liq ← V_liq - Q·Δt\n  m(t) = m_0 + ρ·V_liq\n试片胶线宽度守恒：\n  w(t) = Q(t) / (1.40·v_arm)",
         C_PURPLE_BG, C_PURPLE),
        (0.835, 0.16, 0.150, 0.68, "⑤ 弹性回弹与回吸阀",
         "挤压指主动回退：\n  δ_i → 0, V_hs > V_ref\n触发负压 ΔP < -250 Pa\n• 主动吸回喷嘴挂液\n• 消除终点尾滴\n• 空气微渗恢复常压",
         C_RED_BG, C_RED),
    ]
    for x, y, w, h, title, body, fc, ec in stages:
        _box(ax_s, x, y, w, h, title, body, fc, ec, title_color=ec, title_size=9.6, body_size=8.1)

    _arrow(ax_s, (0.185, 0.50), (0.220, 0.50), color=C_DARK, lw=1.8)
    _arrow(ax_s, (0.395, 0.50), (0.430, 0.50), color=C_DARK, lw=1.8)
    _arrow(ax_s, (0.605, 0.50), (0.640, 0.50), color=C_DARK, lw=1.8)
    _arrow(ax_s, (0.805, 0.50), (0.835, 0.50), color=C_DARK, lw=1.8)

    # Feedback arrow from ② back to ① (Tactile Pressure Reaction!)
    _arrow(ax_s, (0.305, 0.16), (0.105, 0.16),
           label="双向流固耦合：F_p = ΔP · A_eff → 写入 qfrc_applied 反推指尖触觉!",
           color=C_RED, rad=-0.20, lw=2.0, label_offset=(0.06, -0.095), fontsize=8.3)
    # Feedback arrow from ④ back to ② (Liquid depletion grows headspace!)
    _arrow(ax_s, (0.72, 0.84), (0.31, 0.84),
           label="出液导致液位下降 → 顶部气腔 V_headspace 动态增大",
           color=C_BLUE, rad=0.14, lw=1.7, label_offset=(0.0, 0.075), fontsize=8.1)

    # Bottom Left: Exact 500 mL Polytropic Air-Spring Curve P_gauge vs ΔV
    ax_p = fig.add_subplot(gs[1, 0])
    p = BottleFluidParams(total_volume_ml=500.0, polytropic_gamma=1.15, yield_pressure_pa=1400.0)
    dv = np.linspace(-3.0, 16.0, 250)  # mL
    for fill, col, lbl in [
        (0.80, C_BLUE, "80% 满瓶 (初始气腔 V_air = 100 mL)"),
        (0.50, C_TEAL, "50% 半瓶 (初始气腔 V_air = 250 mL)"),
        (0.20, C_ORANGE, "20% 残瓶 (初始气腔 V_air = 400 mL)"),
    ]:
        v_ref = 500.0 * (1.0 - fill)
        v_hs = np.maximum(5.0, v_ref - dv)
        p_in = p.p_atm_pa * ((v_ref / v_hs) ** p.polytropic_gamma)
        dp_kpa = (p_in - p.p_atm_pa) / 1000.0
        ax_p.plot(dv, dp_kpa, color=col, lw=2.4, label=lbl)

    ax_p.axhline(1.4, color=C_RED, ls="--", lw=1.3, label="屈服起流门槛 P_yield = +1.4 kPa")
    ax_p.axhline(-0.25, color=C_PURPLE, ls=":", lw=1.4, label="负压回吸门槛 -P_suck = -0.25 kPa")
    ax_p.axhspan(-3.5, -0.25, color=C_PURPLE_BG, alpha=0.65, zorder=0)
    ax_p.axvline(0.0, color=C_GRAY, lw=0.9, ls="-")
    ax_p.set_xlim(-3.0, 16.0)
    ax_p.set_ylim(-3.5, 22.5)
    ax_p.grid(True, alpha=0.25, ls="--")
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)
    ax_p.set_xlabel("瓶腹容积净压缩量 ΔV_wall (mL)  [负值对应出液后弹性回弹]")
    ax_p.set_ylabel("瓶内表压 ΔP (kPa)")
    ax_p.set_title("(b) 500 mL 软瓶多变空气弹簧特性：余量决定气容刚度 dP/dV", fontsize=10.8, fontweight="bold")
    ax_p.annotate("80% 满瓶刚度是 20% 残瓶的 ~4.5 倍!", xy=(11.5, 15.2), xytext=(6.0, 9.8),
                  arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4), fontsize=8.4, color=C_BLUE, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_BLUE, lw=0.7, alpha=0.92))
    ax_p.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Bottom Right: Herschel-Bulkley Shear-Thinning Flow Curve Q(ΔP)
    ax_q = fig.add_subplot(gs[1, 1])
    dp = np.linspace(0.0, 12.0, 300)  # kPa
    for visc, col, ls, lbl in [
        (0.75, C_BLUE, "-", "低粘黄原胶 (μ = 0.75×, ~1.0% 浓度)"),
        (1.00, C_TEAL, "-", "基准黄原胶 (μ = 1.00×, ~1.5% 浓度)"),
        (1.60, C_PURPLE, "--", "高粘黄原胶 (μ = 1.60×, ~2.0% 浓度)"),
    ]:
        eff = np.maximum(0.0, dp - 1.4)
        q_hb = 0.045 * ((eff / visc) ** (1.0 / 0.55))
        q_hb = np.minimum(q_hb, 4.0)
        ax_q.plot(dp, q_hb, color=col, ls=ls, lw=2.4, label=lbl)

    # Contrast with linear Newtonian dashed reference
    eff = np.maximum(0.0, dp - 1.4)
    q_newt = 0.145 * eff
    ax_q.plot(dp, q_newt, color=C_GRAY, ls=":", lw=1.5, label="线性牛顿流体对照 (n = 1.0)")

    ax_q.axvspan(0.0, 1.4, color="#EDF2F7", alpha=0.85, zorder=0)
    ax_q.text(0.7, 1.9, "屈服死区\nQ = 0", ha="center", va="center", fontsize=8.3, color=C_GRAY, fontweight="bold")
    ax_q.set_xlim(0.0, 12.0)
    ax_q.set_ylim(-0.08, 3.6)
    ax_q.grid(True, alpha=0.25, ls="--")
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    ax_q.set_xlabel("瓶内表压 ΔP (kPa)")
    ax_q.set_ylabel("稳态喷嘴流量 Q_ss (mL/s)")
    ax_q.set_title("(c) Herschel-Bulkley 剪切变稀流变特性 (n = 0.55, P_yield = 1.4 kPa)", fontsize=10.8, fontweight="bold")
    ax_q.annotate("剪切变稀超线性放大：\nΔP 轻微过冲即引发爆浆!", xy=(7.8, 1.38), xytext=(2.2, 1.55),
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4), fontsize=8.4, color=C_ORANGE, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_ORANGE, lw=0.7, alpha=0.92))
    ax_q.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = RESULTS_DIR / "fig_method_physics_kernel.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    plot_fig_method_architecture()
    plot_fig_method_anatomy()
    plot_fig_method_physics_kernel()


if __name__ == "__main__":
    main()
