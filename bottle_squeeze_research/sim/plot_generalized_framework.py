"""
Generate two plain-spoken overview figures for the proposal & advisor slides:
  1. results/fig_g0_framework.png: Single-bottle main question -> 2 sub-problems -> closed-loop flow -> 3-week grounded start
  2. results/fig_g0_tool_family.png: Future generalization table (keeping soft bottle as current sole focus)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = Path(__file__).resolve().parents[1]
RES_DIR = ROOT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def draw_tool_family(out_png: Path):
    fig, ax = plt.subplots(figsize=(13.0, 6.2), dpi=180, facecolor="white")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.5, 5.82, "后续泛化考虑：把软瓶做通后，几类常见单手挤压/按压工具的共性结构对比",
            ha="center", va="center", fontsize=13.2, fontweight="bold", color="#183B3B")
    ax.text(6.5, 5.45, "现阶段只聚焦第 1 行软瓶；但在建模时按“刚性持握区 + 按压出料区”留好通用接口，不把规则写死在单一瓶型上",
            ha="center", va="center", fontsize=9.6, color="#475569")

    cols = [
        ("工具对象", 0.35, 2.05),
        ("刚性持握区", 2.45, 2.15),
        ("按压 / 驱动区", 4.65, 2.15),
        ("内部弹性与气腔", 6.85, 2.00),
        ("断料 / 回位方式", 8.90, 1.85),
        ("使用中状态变化", 10.80, 1.85),
    ]

    for title, x0, w in cols:
        ax.add_patch(FancyBboxPatch((x0, 4.72), w, 0.50, boxstyle="round,pad=0.03",
                                    fc="#183B3B", ec="#183B3B"))
        ax.text(x0 + w / 2, 4.97, title, ha="center", va="center", fontsize=10.2,
                fontweight="bold", color="white")

    rows = [
        (
            "500 mL 软瓶 ★当前聚焦\n(现阶段唯一实验对象)",
            "锥形瓶肩 + 瓶底硬环\n(30°斜肩防重力下滑)",
            "中段软瓶腹\n双侧对捏 (u∈[0, u_max])",
            "顶部气腔空气弹簧\n+ 塑料瓶壁回弹",
            "主动张指让瓶壁回弹\n产生微负压回吸断滴",
            "余量持续减少\n气腔放大 4 倍、刚度下降",
            True,
        ),
        (
            "现场毡头涂布瓶\n(待核实三角窗工位)",
            "瓶肩 + 瓶身硬区\n(需扛擦拭反力矩)",
            "瓶腹按压供液\n+ 涂头压向玻璃接触力",
            "气腔 + 毡头海绵储液\n润湿缓冲环节",
            "松压 + 抬离接触面\n(防毡头积液过厚)",
            "余量减少 + 毡头含液\n饱和度变化",
            False,
        ),
        (
            "软管 (30×150 mm)\n(后续扩展候选)",
            "管尾折边 + 盖端肩环\n(防松手滑落)",
            "扁平塑性管身\n双侧捏压挤出",
            "近似塑性变形无回弹\n几乎无气腔空气弹簧",
            "无负压回吸\n需靠提臂抬离断料",
            "管身压瘪不可逆\n重心与有效按压区移动",
            False,
        ),
        (
            "10 mL 注射器\n(后续扩展候选)",
            "针筒外壁 + 尾端翼缘\n(翼缘提供向上反力)",
            "尾端推杆活塞\n单指轴向推入 (-z)",
            "针筒刚性，推杆摩擦\n+ 针头流体流阻",
            "可微退推杆卸压\n或抬针断胶",
            "推杆行程变短\n手指间距随余量收缩",
            False,
        ),
        (
            "扳机喷壶\n(后续扩展候选)",
            "握柄 + 颈部虎口托\n(四指+手掌抓稳)",
            "前侧机械扳机\n单指拉动 (-x)",
            "内置复位弹簧 + 泵阀\n单次行程定量喷出",
            "内置弹簧自动回位\n松指即复位吸液",
            "总重逐渐减轻\n单次按压排量基本不变",
            False,
        ),
    ]

    y_tops = [3.86, 3.00, 2.14, 1.28, 0.42]
    row_h = 0.78
    for r_idx, (c0, c1, c2, c3, c4, c5, is_star) in enumerate(rows):
        y0 = y_tops[r_idx]
        fc = "#ECFDF5" if is_star else ("#F8FAFC" if r_idx % 2 == 1 else "#FFFFFF")
        ec = "#0F766E" if is_star else "#CBD5E1"
        lw = 1.8 if is_star else 1.0
        vals = [c0, c1, c2, c3, c4, c5]
        for c_idx, ((_, x0, w), val) in enumerate(zip(cols, vals)):
            cell_fc = "#CCFBF1" if (is_star and c_idx == 0) else fc
            ax.add_patch(FancyBboxPatch((x0, y0), w, row_h, boxstyle="round,pad=0.02",
                                        fc=cell_fc, ec=ec, lw=lw))
            col_txt = "#0F766E" if (is_star and c_idx == 0) else ("#183B3B" if c_idx == 0 else "#334155")
            bld = "bold" if (c_idx == 0 or is_star) else "normal"
            ax.text(x0 + w / 2, y0 + row_h / 2, val, ha="center", va="center",
                    fontsize=8.6, fontweight=bld, color=col_txt, linespacing=1.28)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved tool family figure -> {out_png}")


def _box(ax, x, y, w, h, title, body, fc, ec, title_col="#183B3B", lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center", fontsize=10.4,
            fontweight="bold", color=title_col)
    ax.plot([x + 0.14, x + w - 0.14], [y + h - 0.45, y + h - 0.45], color=ec, lw=0.8, alpha=0.5)
    ax.text(x + w / 2, y + (h - 0.48) / 2, body, ha="center", va="center", fontsize=8.7,
            color="#1E293B", linespacing=1.32)


def _arrow(ax, x1, y1, x2, y2, col="#0F766E"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                          color=col, lw=1.8, mutation_scale=1.0)
    ax.add_patch(arr)


def draw_framework(out_png: Path):
    fig, ax = plt.subplots(figsize=(13.0, 6.8), dpi=180, facecolor="white")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.40, 5.38), 12.20, 1.12, boxstyle="round,pad=0.06",
                                fc="#123C3B", ec="#0F766E", lw=2.0))
    ax.text(6.50, 6.18, "核心研究问题（现阶段先聚焦把单只 500 mL 软瓶做扎实）", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#7FD1C8")
    ax.text(6.50, 5.72,
            "不加固定瓶托、不在瓶盖装气压计，且瓶内余量随挤出不断变化时，灵巧手只靠外部触觉与关节角，怎么一边拿稳不滑、一边把流量控准？",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")

    _box(
        ax, 0.40, 3.25, 5.85, 1.80,
        "子问题 1（受力分工）：怎么既拿稳抗擦拭，又能松手回吸？",
        "• 难点：压瓶腹的手指在过弯减速与终点回吸时必须卸力张开，五指一起松就会掉瓶\n"
        "• 做法：区分刚性持握区与按压出料区，用静力平衡+摩擦锥算各指角色与抗扰裕度 s*\n"
        "• 好处：比固定死“拇食中全压瓶腹”更稳，且后面向其他单手工具扩展时不用推倒重写",
        fc="#EFF6FF", ec="#2563EB", title_col="#1D4ED8",
    )

    _box(
        ax, 6.75, 3.25, 5.85, 1.80,
        "子问题 2（状态估计与控制）：怎么猜瓶况，并跟上余量变化？",
        "• 难点 2a：单看起流前按压斜率分不清软壁和低余量，需加称重与短暂保压泄放消歧\n"
        "• 难点 2b：瓶子越挤越空，气腔变大，固定一套半瓶参数会在满瓶与残瓶两头失真\n"
        "• 做法：抓起先做 1.5 s 探测初始化，涂布中按排液积分与延迟相机线宽在线更新参数",
        fc="#ECFDF5", ec="#0F766E", title_col="#0F766E",
    )

    _arrow(ax, 4.2, 5.36, 3.3, 5.08, "#2563EB")
    _arrow(ax, 8.8, 5.36, 9.7, 5.08, "#0F766E")

    ax.add_patch(FancyBboxPatch((0.40, 1.55), 12.20, 1.38, boxstyle="round,pad=0.05",
                                fc="#F8FAFC", ec="#94A3B8", lw=1.2))
    ax.text(6.50, 2.74, "单只软瓶上的闭环控制流程（直接对应因时 RH5DG2 + FR3 现有接口）",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#183B3B")

    steps = [
        (0.60, "① 抓起短探测", "FR3外力称重 + 微压\n+ 短暂保压看泄放", "#FEF3C7", "#D97706"),
        (3.00, "② 估计瓶内状态", "估余量 α、壁刚度 k_w\n涂布中在线修黏度 μ", "#DCFCE7", "#15803D"),
        (5.40, "③ 分配手指职责", "硬区手指锁紧(-1掩码)\n瓶腹手指力控(force_set)", "#DBEAFE", "#2563EB"),
        (7.80, "④ 前瞻控流+回吸", "按当前气腔算压入量\n配合臂速与终点回吸", "#E0F2FE", "#0284C7"),
        (10.20, "⑤ 学习补物理短板", "物理公式打底，小网络补\n折痕迟滞或做触觉回归", "#F3E8FF", "#7C3AED"),
    ]
    sw, sh = 2.20, 0.92
    for idx, (sx, st, sb, sfc, sec) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((sx, 1.66), sw, sh, boxstyle="round,pad=0.04", fc=sfc, ec=sec, lw=1.4))
        ax.text(sx + sw / 2, 2.38, st, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1E293B")
        ax.text(sx + sw / 2, 1.96, sb, ha="center", va="center", fontsize=8.0, color="#334155", linespacing=1.22)
        if idx < len(steps) - 1:
            _arrow(ax, sx + sw + 0.02, 2.12, sx + sw + 0.18, 2.12, "#475569")

    _box(
        ax, 0.40, 0.25, 3.85, 1.05,
        "近期第 1 步（第 1 周 · 桌面单手摸底）",
        "固定单手 + 电子秤 + 软瓶采真实按压曲线\n确认 8 区触觉信号质量与螺口瓶回吸效果",
        fc="#FFFFFF", ec="#0F766E", lw=1.2,
    )
    _box(
        ax, 4.58, 0.25, 3.85, 1.05,
        "近期第 2 步（第 2 周 · 校准仿真调算法）",
        "用电子秤实测数据对准仿真刚度与流阻\n在校准后的 13-DoF 仿真里把探测和前瞻调通",
        fc="#FFFFFF", ec="#2563EB", title_col="#1D4ED8", lw=1.2,
    )
    _box(
        ax, 8.75, 0.25, 3.85, 1.05,
        "近期第 3 步（第 3 周 · 上 FR3 跑 L 型验证）",
        "机械臂走平面 L 型轨迹做四组真机对照\n看实测残差大小再定学习比重与后续扩展",
        fc="#FFFFFF", ec="#C05621", title_col="#C05621", lw=1.2,
    )

    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[Plot] Saved framework figure -> {out_png}")


def main():
    draw_tool_family(RES_DIR / "fig_g0_tool_family.png")
    draw_framework(RES_DIR / "fig_g0_framework.png")


if __name__ == "__main__":
    main()
