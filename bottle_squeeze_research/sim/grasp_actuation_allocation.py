"""
Experiment G1 (Sub-problem 1 + G): Cross-Tool Internal-Force Allocation.

Formulates "Grasp-as-Actuation" across a 4-tool family:
  1. 500 mL Soft Squeeze Bottle (Phi 66 x 225 mm, compliant belly + 30 deg rigid shoulder)
  2. Collapsible Soft Tube (30 x 150 mm, rigid crimp tail + rigid collar + compliant body)
  3. 10 mL Syringe (Phi 16 x 80 mm barrel + rigid flange + axial plunger port)
  4. Trigger Sprayer (rigid handle + single-finger trigger port)

Compares three allocation policies using exact 3D static equilibrium + 4-pyramid
linearized friction cones (mu = 0.5) via LP (scipy.optimize.linprog):
  (a) Synchronized Synergy: all finger forces scale proportionally with u in [u_min, u_max]
  (b) Fixed Bottle-Heuristic: hard-coded soft-bottle split (ring/pinky rigid, thumb/index/middle port)
  (c) Optimized Allocation: exhaustive search over valid finger-role assignments (<= 2^5 = 32)
      maximizing the worst-case disturbance robustness margin s*.

Note: Tool contact locations are schematic geometric approximations; full RH5DG2 kinematic
reachability is left for MuJoCo / hardware verification.

Outputs:
  - results/fig_g1_allocation_family.png
  - results/generalized_exp_data.npz (keys prefixed with g1__)
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from scipy.optimize import linprog

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = Path(__file__).resolve().parents[1]
RES_DIR = ROOT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

MU = 0.50
F_MAX_FINGER = 10.0   # Assumed max single-finger normal force (N), pending hardware check
F_MAX_PALM = 25.0     # Assumed palm pad normal force capacity (N)
WIPE_TAN_N = 1.50     # Lateral wiping disturbance (+/-x, +/-y) at nozzle (N)
WIPE_AX_N = 0.70      # Axial reaction disturbance at nozzle (N)
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


@dataclass
class ContactCandidate:
    pos: np.ndarray       # 3D position (m) relative to tool reference frame
    normal: np.ndarray    # Inward unit normal (direction finger pushes onto tool)
    role: str             # "rigid" or "port"
    label: str
    f_max: float = F_MAX_FINGER


@dataclass
class ToolSpec:
    name: str
    cn_name: str
    mass_kg: float
    gravity_dir: np.ndarray       # Unit vector of gravity in tool frame
    nozzle_pos: np.ndarray        # 3D position (m) where wiping/reaction acts
    wipe_axial_dir: np.ndarray    # Unit direction of axial contact reaction (pushing back into tool)
    u_min: float                  # Minimum actuation normal force per active port mode (N)
    u_max: float                  # Maximum actuation normal force (N)
    palm_contacts: List[ContactCandidate]
    finger_options: Dict[str, List[ContactCandidate]]
    port_require_opposing: bool   # True for bilateral squeeze (bottle/tube), False for plunger/trigger
    description: str


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / (n if n > 1e-12 else 1.0)


def _tangent_basis(n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = _unit(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    t1 = _unit(np.cross(n, ref))
    t2 = _unit(np.cross(n, t1))
    return t1, t2


def _contact_rays(c: ContactCandidate, mu: float = MU) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return 4 linearized friction-cone ray wrenches (6x4) and normal-force coefficients (4,)
    for a contact candidate.
    """
    n = _unit(c.normal)
    t1, t2 = _tangent_basis(n)
    rays_f = [n + mu * t1, n - mu * t1, n + mu * t2, n - mu * t2]
    W = np.zeros((6, 4), dtype=float)
    for k, rf in enumerate(rays_f):
        W[:3, k] = rf
        W[3:, k] = np.cross(c.pos, rf)
    return W, np.ones(4, dtype=float)


def _disturbance_vertices(tool: ToolSpec) -> List[np.ndarray]:
    """Build 4 extreme wrench vertices (+/-x, +/-y lateral 1.5 N + 0.7 N axial at nozzle)."""
    ax = _unit(tool.wipe_axial_dir)
    t1, t2 = _tangent_basis(ax)
    verts = []
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        f_d = WIPE_TAN_N * (sx * t1 + sy * t2) + WIPE_AX_N * ax
        tau_d = np.cross(tool.nozzle_pos, f_d)
        verts.append(np.concatenate([f_d, tau_d]))
    return verts


def _gravity_wrench(tool: ToolSpec) -> np.ndarray:
    f_g = tool.mass_kg * 9.81 * _unit(tool.gravity_dir)
    return np.concatenate([f_g, np.zeros(3)])


def _solve_margin_lp(
    rigid_contacts: List[ContactCandidate],
    port_contacts: List[ContactCandidate],
    u_val: float,
    tool: ToolSpec,
    synergy_scale: float | None = None,
) -> float:
    """
    Solve max s >= 0 over worst-case disturbance vertex w_d such that:
      sum(W_h * c_h) + sum(W_p * c_p) + w_g + s * w_d = 0
    where:
      - rigid contacts: 0 <= sum_k c_{h,k} <= f_max (unless synergy_scale is set!)
      - port contacts:  sum_k c_{p,k} = u_p (distributed equally among active port contacts,
                        or u_val per port finger capped by f_max).
    If synergy_scale is not None:
      ALL contacts (including rigid + palm) have their normal force fixed to
      synergy_scale * f_max (representing coupled proportional opening/closing!).
    """
    w_g = _gravity_wrench(tool)
    d_verts = _disturbance_vertices(tool)

    # Number of rays per contact
    all_contacts = rigid_contacts + port_contacts
    n_c = len(all_contacts)
    if n_c == 0:
        return 0.0

    W_blocks = []
    for c in all_contacts:
        W_c, _ = _contact_rays(c)
        W_blocks.append(W_c)
    W_all = np.hstack(W_blocks)  # 6 x (4*n_c)

    # Variables: [c_0(4), ..., c_{n_c-1}(4), s]
    n_vars = 4 * n_c + 1
    c_obj = np.zeros(n_vars)
    c_obj[-1] = -1.0  # maximize s

    s_worst = np.inf
    for w_d in d_verts:
        A_eq_rows = []
        b_eq_rows = []

        # 6D wrench equilibrium: W_all @ c + s * w_d = -w_g
        eq_wrench = np.zeros((6, n_vars))
        eq_wrench[:, : 4 * n_c] = W_all
        eq_wrench[:, -1] = w_d
        A_eq_rows.append(eq_wrench)
        b_eq_rows.append(-w_g)

        A_ub_rows = []
        b_ub_rows = []

        # Contact normal force constraints
        # For bilateral opposing port tools, split port contacts into side A (n · ref >= 0)
        # and side B (n · ref < 0) so each side applies total force u_val (no unbalanced net force).
        port_indices = [i for i, c in enumerate(all_contacts) if c.role == "port"]
        if tool.port_require_opposing and len(port_indices) >= 2:
            ref_n = _unit(all_contacts[port_indices[0]].normal)
            side_a = [i for i in port_indices if float(np.dot(all_contacts[i].normal, ref_n)) >= 0.0]
            side_b = [i for i in port_indices if float(np.dot(all_contacts[i].normal, ref_n)) < 0.0]
        else:
            side_a = port_indices
            side_b = []

        for idx, c in enumerate(all_contacts):
            row = np.zeros(n_vars)
            row[4 * idx : 4 * idx + 4] = 1.0
            if c.role == "port":
                k_side = len(side_a) if idx in side_a else max(1, len(side_b))
                target_f = min(c.f_max, u_val / max(1, k_side))
                A_eq_rows.append(row[None, :])
                b_eq_rows.append(np.array([target_f]))
            else:
                cap = (synergy_scale * c.f_max) if (synergy_scale is not None) else c.f_max
                A_ub_rows.append(row[None, :])
                b_ub_rows.append(np.array([cap]))

        A_eq = np.vstack(A_eq_rows)
        b_eq = np.concatenate(b_eq_rows)
        A_ub = np.vstack(A_ub_rows) if A_ub_rows else None
        b_ub = np.concatenate(b_ub_rows) if b_ub_rows else None

        bounds = [(0.0, None)] * n_vars
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            s_v = 0.0
        else:
            s_v = max(0.0, float(res.x[-1]))
        s_worst = min(s_worst, s_v)
        if s_worst <= 1e-6:
            return 0.0

    return float(s_worst)


def _has_valid_actuation(tool: ToolSpec, chosen_contacts: Dict[str, ContactCandidate]) -> bool:
    port_list = [(fn, c) for fn, c in chosen_contacts.items() if c.role == "port"]
    if not port_list:
        return False
    if not tool.port_require_opposing:
        return len(port_list) == 1  # single trigger/plunger actuator
    # Bilateral squeeze: need at least two port contacts with opposing normal component
    # (dot(n_i, n_j) < -0.35) OR port contact opposing palm normal
    normals = [c.normal for _, c in port_list]
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            if float(np.dot(normals[i], normals[j])) < -0.35:
                return True
    for n_p in normals:
        for pc in tool.palm_contacts:
            if float(np.dot(n_p, pc.normal)) < -0.35 and pc.role == "port":
                return True
    return False


def evaluate_assignment(
    tool: ToolSpec,
    chosen_fingers: Dict[str, ContactCandidate],
    synergy: bool = False,
) -> Tuple[float, float, float]:
    """Return (s_star, s_umin, s_umax)."""
    rigid = list(tool.palm_contacts)
    port = []
    for fn in FINGERS:
        c = chosen_fingers[fn]
        if c.role == "rigid":
            rigid.append(c)
        else:
            port.append(c)

    if synergy:
        # At u_min = 0, synchronous synergy opens all fingers proportionally (scale -> 0.05 residual or 0)
        sc_min = tool.u_min / max(tool.u_max, 1e-6)
        s_min = _solve_margin_lp(rigid, port, tool.u_min, tool, synergy_scale=sc_min)
        s_max = _solve_margin_lp(rigid, port, tool.u_max, tool, synergy_scale=1.0)
    else:
        s_min = _solve_margin_lp(rigid, port, tool.u_min, tool, synergy_scale=None)
        s_max = _solve_margin_lp(rigid, port, tool.u_max, tool, synergy_scale=None)
    return min(s_min, s_max), s_min, s_max


# ---------------------------------------------------------------------------
# Tool Family Definitions (Schematic Geometric Approximations)
# ---------------------------------------------------------------------------

def build_tool_family() -> List[ToolSpec]:
    # 1. 500 mL Soft Squeeze Bottle (Phi 66 x 225 mm, held nozzle-down; nozzle at z=-0.130m,
    #    shoulder cone z in [-0.095, -0.025]m, belly port z in [-0.025, +0.095]m, base rigid z in [+0.095, +0.115]m).
    #    Palm rests against the rigid back (-x); Ring/Pinky wrap around +x/+y and +x/-y on the 30-deg tapered
    #    shoulder cone; Thumb & Index/Middle oppose across the compliant belly (+/- y or +/- x).
    r_b = 0.033
    ang30 = np.deg2rad(30.0)
    ca, sa = np.cos(ang30), np.sin(ang30)
    n_sh_px_py = _unit([-0.75 * ca, -0.66 * ca, sa])
    n_sh_px_my = _unit([-0.75 * ca, +0.66 * ca, sa])
    n_sh_mx = _unit([ca, 0.0, sa])

    bottle = ToolSpec(
        name="soft_bottle",
        cn_name="500 mL 软瓶\n(Ø66×225 mm)",
        mass_kg=0.47,  # 80% fill worst-case gravity load (4.61 N)
        gravity_dir=np.array([0.0, 0.0, -1.0]),
        nozzle_pos=np.array([0.0, 0.0, -0.130]),
        wipe_axial_dir=np.array([0.0, 0.0, 1.0]),
        u_min=0.0,
        u_max=7.0,
        palm_contacts=[
            ContactCandidate(np.array([-r_b, 0.0, -0.050]), n_sh_mx, "rigid", "掌垫下(肩背)", F_MAX_PALM),
            ContactCandidate(np.array([-r_b, 0.0, 0.102]), np.array([1.0, 0.0, 0.0]), "rigid", "掌上缘(底环)", F_MAX_PALM * 0.6),
        ],
        finger_options={
            "thumb": [
                ContactCandidate(np.array([0.0, -r_b, -0.042]), _unit([0.0, ca, sa]), "rigid", "拇指→肩锥"),
                ContactCandidate(np.array([0.0, -r_b, 0.025]), np.array([0.0, 1.0, 0.0]), "port", "拇指→瓶腹(-y)"),
            ],
            "index": [
                ContactCandidate(np.array([r_b, 0.0, 0.105]), np.array([-1.0, 0.0, 0.0]), "rigid", "食指→底环"),
                ContactCandidate(np.array([0.0, r_b, 0.035]), np.array([0.0, -1.0, 0.0]), "port", "食指→瓶腹(+y)"),
            ],
            "middle": [
                ContactCandidate(np.array([r_b * 0.85, r_b * 0.52, 0.100]), np.array([-0.85, -0.52, 0.0]), "rigid", "中指→底环"),
                ContactCandidate(np.array([0.0, r_b, 0.010]), np.array([0.0, -1.0, 0.0]), "port", "中指→瓶腹(+y)"),
            ],
            "ring": [
                ContactCandidate(np.array([r_b * 0.75, r_b * 0.66, -0.040]), n_sh_px_py, "rigid", "无名指→肩锥"),
                ContactCandidate(np.array([0.0, r_b, -0.008]), np.array([0.0, -1.0, 0.0]), "port", "无名指→下腹"),
            ],
            "pinky": [
                ContactCandidate(np.array([r_b * 0.75, -r_b * 0.66, -0.055]), n_sh_px_my, "rigid", "小指→肩锥"),
                ContactCandidate(np.array([0.0, -r_b, -0.015]), np.array([0.0, 1.0, 0.0]), "port", "小指→下腹"),
            ],
        },
        port_require_opposing=True,
        description="瓶底与锥肩刚性，中段瓶腹为驱动口；肩锥法向倾斜 30° 抗重力滑移。",
    )

    # 2. Collapsible Soft Tube (30 x 150 mm, flattened thickness 18 mm, mass 0.18 kg)
    # CoM at z=0: rigid cap/shoulder at z=-0.060, body port z in [-0.045, +0.050], crimp tail at z=+0.070,
    # nozzle at z=-0.085.
    tube = ToolSpec(
        name="soft_tube",
        cn_name="软管\n(30×150 mm)",
        mass_kg=0.18,
        gravity_dir=np.array([0.0, 0.0, -1.0]),
        nozzle_pos=np.array([0.0, 0.0, -0.085]),
        wipe_axial_dir=np.array([0.0, 0.0, 1.0]),
        u_min=0.0,
        u_max=6.0,
        palm_contacts=[
            ContactCandidate(np.array([-0.012, 0.0, -0.055]), np.array([1.0, 0.0, 0.0]), "rigid", "掌垫(管肩)"),
            ContactCandidate(np.array([-0.006, 0.0, 0.068]), np.array([1.0, 0.0, 0.0]), "rigid", "掌上缘(尾封)"),
        ],
        finger_options={
            "thumb": [
                ContactCandidate(np.array([0.012, 0.0, -0.055]), np.array([-1.0, 0.0, 0.0]), "rigid", "拇指→管肩"),
                ContactCandidate(np.array([0.009, 0.0, 0.015]), np.array([-1.0, 0.0, 0.0]), "port", "拇指→管身(+x)"),
            ],
            "index": [
                ContactCandidate(np.array([0.006, 0.0, 0.068]), np.array([-1.0, 0.0, 0.0]), "rigid", "食指→尾封"),
                ContactCandidate(np.array([-0.009, 0.0, 0.025]), np.array([1.0, 0.0, 0.0]), "port", "食指→管身(-x)"),
            ],
            "middle": [
                ContactCandidate(np.array([0.006, 0.010, 0.065]), np.array([-1.0, 0.0, 0.0]), "rigid", "中指→尾封"),
                ContactCandidate(np.array([-0.009, 0.008, 0.005]), np.array([1.0, 0.0, 0.0]), "port", "中指→管身(-x)"),
            ],
            "ring": [
                ContactCandidate(np.array([0.012, 0.010, -0.052]), _unit([-0.9, 0.0, 0.43]), "rigid", "无名指→管肩"),
                ContactCandidate(np.array([-0.009, -0.008, -0.015]), np.array([1.0, 0.0, 0.0]), "port", "无名指→下管身"),
            ],
            "pinky": [
                ContactCandidate(np.array([0.012, -0.010, -0.058]), _unit([-0.9, 0.0, 0.43]), "rigid", "小指→管肩"),
                ContactCandidate(np.array([0.009, -0.008, -0.020]), np.array([-1.0, 0.0, 0.0]), "port", "小指→下管身"),
            ],
        },
        port_require_opposing=True,
        description="管尾封边与盖端刚性，管身为无弹性回弹驱动口（无负压回吸）。",
    )

    # 3. 10 mL Syringe (Phi 16 x 80 mm barrel, finger flange at z=+0.035 m, plunger top z=+0.075 m, tip z=-0.065 m)
    # Note: Pushing plunger downward (-z) with u_max = 8 N requires upward normal reaction under flange (+z)!
    r_s = 0.008
    syringe = ToolSpec(
        name="syringe",
        cn_name="10 mL 注射器\n(Ø16×80 mm)",
        mass_kg=0.035,
        gravity_dir=np.array([0.0, 0.0, -1.0]),
        nozzle_pos=np.array([0.0, 0.0, -0.065]),
        wipe_axial_dir=np.array([0.0, 0.0, 1.0]),
        u_min=0.0,
        u_max=8.0,
        palm_contacts=[
            ContactCandidate(np.array([-r_s, 0.0, -0.010]), np.array([1.0, 0.0, 0.0]), "rigid", "掌/鱼际(针筒)", 15.0),
        ],
        finger_options={
            "thumb": [
                ContactCandidate(np.array([r_s, 0.0, -0.005]), np.array([-1.0, 0.0, 0.0]), "rigid", "拇指→针筒"),
                ContactCandidate(np.array([0.0, 0.0, 0.075]), np.array([0.0, 0.0, -1.0]), "port", "拇指→推活塞(-z)"),
            ],
            "index": [
                ContactCandidate(np.array([0.0, 0.014, 0.035]), np.array([0.0, 0.0, 1.0]), "rigid", "食指→勾翼缘(+z)"),
                ContactCandidate(np.array([0.0, 0.008, 0.075]), np.array([0.0, 0.0, -1.0]), "port", "食指→推活塞(-z)"),
            ],
            "middle": [
                ContactCandidate(np.array([0.0, -0.014, 0.035]), np.array([0.0, 0.0, 1.0]), "rigid", "中指→勾翼缘(+z)"),
                ContactCandidate(np.array([r_s, 0.0, 0.015]), np.array([-1.0, 0.0, 0.0]), "rigid", "中指→针筒侧"),
            ],
            "ring": [
                ContactCandidate(np.array([r_s, 0.006, -0.015]), np.array([-1.0, 0.0, 0.0]), "rigid", "无名指→针筒"),
                ContactCandidate(np.array([r_s * 0.7, -r_s * 0.7, -0.010]), np.array([-0.7, 0.7, 0.0]), "rigid", "无名指→针筒"),
            ],
            "pinky": [
                ContactCandidate(np.array([r_s, -0.006, -0.032]), np.array([-1.0, 0.0, 0.0]), "rigid", "小指→针筒下"),
                ContactCandidate(np.array([r_s * 0.7, r_s * 0.7, -0.030]), np.array([-0.7, -0.7, 0.0]), "rigid", "小指→针筒下"),
            ],
        },
        port_require_opposing=False,
        description="针筒与翼缘刚性，拇指轴向推活塞(-z)为驱动口，需由翼缘向上反力平衡。",
    )

    # 4. Trigger Sprayer (handle z in [-0.08, +0.05], trigger at x=+0.035, z=+0.045 pulled in -x,
    #    nozzle at x=+0.055, z=+0.065; mass 0.45 kg)
    sprayer = ToolSpec(
        name="trigger_sprayer",
        cn_name="扳机喷壶\n(手握柄+扳机)",
        mass_kg=0.45,
        gravity_dir=np.array([0.0, 0.0, -1.0]),
        nozzle_pos=np.array([0.055, 0.0, 0.065]),
        wipe_axial_dir=np.array([-1.0, 0.0, 0.0]),  # spray / contact back-reaction along -x
        u_min=0.0,
        u_max=8.0,
        palm_contacts=[
            ContactCandidate(np.array([-0.020, 0.0, -0.010]), np.array([1.0, 0.0, 0.0]), "rigid", "掌垫(握柄背)", F_MAX_PALM),
            ContactCandidate(np.array([-0.018, 0.0, 0.055]), _unit([0.8, 0.0, -0.6]), "rigid", "虎口(颈托)", F_MAX_PALM * 0.6),
        ],
        finger_options={
            "thumb": [
                ContactCandidate(np.array([0.0, -0.022, 0.045]), np.array([0.0, 1.0, 0.0]), "rigid", "拇指→握柄侧"),
                ContactCandidate(np.array([0.0, 0.022, 0.045]), np.array([0.0, -1.0, 0.0]), "rigid", "拇指→握柄侧"),
            ],
            "index": [
                ContactCandidate(np.array([0.020, 0.0, 0.020]), np.array([-1.0, 0.0, 0.0]), "rigid", "食指→握柄"),
                ContactCandidate(np.array([0.035, 0.0, 0.045]), np.array([-1.0, 0.0, 0.0]), "port", "食指→扣扳机(-x)"),
            ],
            "middle": [
                ContactCandidate(np.array([0.020, 0.0, 0.000]), np.array([-1.0, 0.0, 0.0]), "rigid", "中指→握柄"),
                ContactCandidate(np.array([0.035, 0.0, 0.035]), np.array([-1.0, 0.0, 0.0]), "port", "中指→扣扳机(-x)"),
            ],
            "ring": [
                ContactCandidate(np.array([0.020, 0.0, -0.030]), np.array([-1.0, 0.0, 0.0]), "rigid", "无名指→握柄"),
                ContactCandidate(np.array([0.020, 0.0, -0.025]), np.array([-1.0, 0.0, 0.0]), "rigid", "无名指→握柄"),
            ],
            "pinky": [
                ContactCandidate(np.array([0.020, 0.0, -0.060]), np.array([-1.0, 0.0, 0.0]), "rigid", "小指→握柄底"),
                ContactCandidate(np.array([0.020, 0.0, -0.055]), np.array([-1.0, 0.0, 0.0]), "rigid", "小指→握柄底"),
            ],
        },
        port_require_opposing=False,
        description="握柄与颈托为刚性持握区，单指扣扳机为驱动口（带内部弹簧回位）。",
    )

    return [bottle, tube, syringe, sprayer]


def run_g1() -> dict:
    tools = build_tool_family()
    results = {}

    # Fixed manual bottle heuristic: thumb, index, middle -> option 1 (port on bottle); ring, pinky -> option 0 (rigid)
    bottle_heuristic_idx = {"thumb": 1, "index": 1, "middle": 1, "ring": 0, "pinky": 0}

    print("[G1] Evaluating 4-tool family under Sync-Synergy, Bottle-Heuristic, and Exhaustive Optimized Allocation...")
    for tool in tools:
        # 1) Exhaustive search over 2^5 = 32 role assignments
        best_s = -1.0
        best_assign = None
        best_pair = (0.0, 0.0)
        best_rigid_cnt = -1

        for bits in itertools.product([0, 1], repeat=len(FINGERS)):
            cand = {fn: tool.finger_options[fn][b] for fn, b in zip(FINGERS, bits)}
            if not _has_valid_actuation(tool, cand):
                continue
            s_star, s_min, s_max = evaluate_assignment(tool, cand, synergy=False)
            rigid_cnt = sum(1 for c in cand.values() if c.role == "rigid")
            # Tie-breaker: higher s_star, then fewer unnecessary port locks (more rigid support)
            if (s_star > best_s + 1e-4) or (abs(s_star - best_s) <= 1e-4 and rigid_cnt > best_rigid_cnt):
                best_s = s_star
                best_assign = cand
                best_pair = (s_min, s_max)
                best_rigid_cnt = rigid_cnt

        # 2) Synchronous synergy evaluated on the SAME optimal geometry (best-case synergy!)
        syn_s, syn_min, syn_max = evaluate_assignment(tool, best_assign, synergy=True)

        # 3) Fixed soft-bottle manual heuristic transferred directly to each tool
        heur_assign = {fn: tool.finger_options[fn][bottle_heuristic_idx[fn]] for fn in FINGERS}
        heur_valid = _has_valid_actuation(tool, heur_assign)
        if heur_valid:
            heur_s, heur_min, heur_max = evaluate_assignment(tool, heur_assign, synergy=False)
        else:
            heur_s, heur_min, heur_max = 0.0, 0.0, 0.0

        # Bottle sweep s(u) curve for u in [0, u_max]
        u_grid = np.linspace(tool.u_min, tool.u_max, 25)
        s_opt_curve = []
        s_syn_curve = []
        rigid_opt = list(tool.palm_contacts) + [c for c in best_assign.values() if c.role == "rigid"]
        port_opt = [c for c in best_assign.values() if c.role == "port"]
        for u in u_grid:
            s_opt_curve.append(_solve_margin_lp(rigid_opt, port_opt, float(u), tool, synergy_scale=None))
            sc = float(u) / max(tool.u_max, 1e-6)
            s_syn_curve.append(_solve_margin_lp(rigid_opt, port_opt, float(u), tool, synergy_scale=sc))

        roles_str = ", ".join(f"{fn}:{best_assign[fn].label}[{best_assign[fn].role}]" for fn in FINGERS)
        print(
            f"  {tool.name:16s} | syn s*={syn_s:.2f} (u=0:{syn_min:.2f}) | "
            f"heur s*={heur_s:.2f} (valid={heur_valid}) | "
            f"opt s*={best_s:.2f} (u=0:{best_pair[0]:.2f}, u=max:{best_pair[1]:.2f})"
        )
        print(f"      -> opt roles: {roles_str}")

        results[tool.name] = {
            "tool": tool,
            "syn_s": syn_s, "syn_min": syn_min, "syn_max": syn_max,
            "heur_s": heur_s, "heur_valid": heur_valid, "heur_min": heur_min, "heur_max": heur_max,
            "opt_s": best_s, "opt_min": best_pair[0], "opt_max": best_pair[1],
            "opt_assign": best_assign,
            "u_grid": u_grid,
            "s_opt_curve": np.array(s_opt_curve),
            "s_syn_curve": np.array(s_syn_curve),
        }

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _draw_tool_schematic(ax, res_entry: dict):
    tool: ToolSpec = res_entry["tool"]
    assign: Dict[str, ContactCandidate] = res_entry["opt_assign"]
    ax.set_xlim(-0.085, 0.085)
    ax.set_ylim(-0.155, 0.135)
    ax.set_aspect("equal")
    ax.axis("off")

    c_rigid_fill = "#DBEAFE"
    c_rigid_edge = "#2563EB"
    c_port_fill = "#FFEDD5"
    c_port_edge = "#EA580C"

    if tool.name == "soft_bottle":
        # Base rigid, belly port, shoulder tapered rigid, nozzle
        ax.add_patch(Rectangle((-0.033, 0.095), 0.066, 0.022, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.033, -0.025), 0.066, 0.120, fc=c_port_fill, ec=c_port_edge, lw=1.4))
        poly = Polygon([[-0.033, -0.025], [0.033, -0.025], [0.011, -0.095], [-0.011, -0.095]],
                       fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4)
        ax.add_patch(poly)
        ax.add_patch(Polygon([[-0.007, -0.095], [0.007, -0.095], [0.002, -0.130], [-0.002, -0.130]],
                             fc="#64748B", ec="#334155", lw=1.0))
    elif tool.name == "soft_tube":
        ax.add_patch(Rectangle((-0.016, 0.056), 0.032, 0.022, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.012, -0.045), 0.024, 0.101, fc=c_port_fill, ec=c_port_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.013, -0.066), 0.026, 0.021, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Polygon([[-0.005, -0.066], [0.005, -0.066], [0.002, -0.088], [-0.002, -0.088]],
                             fc="#64748B", ec="#334155", lw=1.0))
    elif tool.name == "syringe":
        ax.add_patch(Rectangle((-0.009, -0.042), 0.018, 0.077, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.022, 0.033), 0.044, 0.007, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.005, 0.040), 0.010, 0.035, fc=c_port_fill, ec=c_port_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.012, 0.072), 0.024, 0.006, fc=c_port_fill, ec=c_port_edge, lw=1.4))
        ax.add_patch(Polygon([[-0.003, -0.042], [0.003, -0.042], [0.001, -0.068], [-0.001, -0.068]],
                             fc="#64748B", ec="#334155", lw=1.0))
    elif tool.name == "trigger_sprayer":
        ax.add_patch(FancyBboxPatch((-0.022, -0.072), 0.042, 0.130, boxstyle="round,pad=0.004",
                                    fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Rectangle((-0.022, 0.055), 0.072, 0.022, fc=c_rigid_fill, ec=c_rigid_edge, lw=1.4))
        ax.add_patch(Polygon([[0.022, 0.055], [0.042, 0.055], [0.034, 0.012], [0.022, 0.018]],
                             fc=c_port_fill, ec=c_port_edge, lw=1.4))
        ax.add_patch(Rectangle((0.050, 0.060), 0.012, 0.012, fc="#64748B", ec="#334155", lw=1.0))

    # Draw palm contacts (teal squares)
    for pc in tool.palm_contacts:
        x2 = pc.pos[0] if abs(pc.pos[0]) >= abs(pc.pos[1]) else pc.pos[1]
        z2 = pc.pos[2]
        ax.scatter([x2], [z2], s=55, marker="s", color="#0F766E", zorder=5)
        ax.annotate("", xy=(x2 + 0.016 * pc.normal[0], z2 + 0.016 * pc.normal[2]),
                    xytext=(x2, z2), arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.5))

    # Draw assigned finger contacts
    fn_short = {"thumb": "T", "index": "I", "middle": "M", "ring": "R", "pinky": "P"}
    used_pts = []
    for fn in FINGERS:
        c = assign[fn]
        # Project 3D (x, y, z) to 2D schematic (x_vis, z): use x if |x|>=|y| else sign(y)*|y|
        xv = c.pos[0] if abs(c.pos[0]) >= 0.4 * abs(c.pos[1]) else c.pos[1]
        zv = c.pos[2]
        # Small vertical jitter if overlapping in 2D projection
        for ux, uz in used_pts:
            if abs(xv - ux) < 0.008 and abs(zv - uz) < 0.008:
                zv += 0.012
        used_pts.append((xv, zv))
        col = "#EA580C" if c.role == "port" else "#1D4ED8"
        ax.scatter([xv], [zv], s=85, color=col, edgecolors="white", linewidth=1.0, zorder=6)
        ax.text(xv, zv, fn_short[fn], color="white", fontsize=7.5, fontweight="bold",
                ha="center", va="center", zorder=7)
        nx_v = c.normal[0] if abs(c.normal[0]) >= 0.4 * abs(c.normal[1]) else c.normal[1]
        ax.annotate("", xy=(xv + 0.017 * nx_v, zv + 0.017 * c.normal[2]),
                    xytext=(xv, zv), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))

    # Disturbance arrow at nozzle
    nx0, nz0 = tool.nozzle_pos[0], tool.nozzle_pos[2]
    ax.annotate("", xy=(nx0 + 0.022, nz0), xytext=(nx0 - 0.022, nz0),
                arrowprops=dict(arrowstyle="<->", color="#B91C1C", lw=1.5))

    ax.set_title(f"{tool.cn_name}\ns*={res_entry['opt_s']:.2f}", fontsize=10.5, fontweight="bold", color="#183B3B", pad=4)


def plot_g1(results: dict, out_png: Path):
    fig = plt.figure(figsize=(13.0, 7.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0], hspace=0.32, wspace=0.26,
                          left=0.06, right=0.97, top=0.81, bottom=0.08)

    tool_keys = ["soft_bottle", "soft_tube", "syringe", "trigger_sprayer"]
    for idx, tk in enumerate(tool_keys):
        ax = fig.add_subplot(gs[0, idx])
        _draw_tool_schematic(ax, results[tk])

    # Legend strip at top (well above gs top=0.81)
    fig.suptitle(
        "同一套持握-按压受力平衡模型在软瓶与后续 3 类候选工具上的分配验算（μ=0.5，扰动 ±1.5 N 切向 + 0.7 N 轴向）",
        fontsize=12.6, fontweight="bold", color="#183B3B", y=0.965,
    )
    fig.text(
        0.5, 0.922,
        "图例：蓝区=刚性持握区（自由调节）  橙区=按压/驱动区（出力受限于 u∈[0, u_max]）  "
        "绿方=掌垫  红箭=出料口外扰  |  T/I/M/R/P=拇/食/中/无名/小指",
        ha="center", fontsize=9.2, color="#475569",
    )

    # Bottom-left (span 2 cols): s* bar comparison across 4 tools
    ax_bar = fig.add_subplot(gs[1, :2])
    x = np.arange(len(tool_keys))
    w = 0.25
    syn_vals = [results[k]["syn_s"] for k in tool_keys]
    heur_vals = [results[k]["heur_s"] for k in tool_keys]
    opt_vals = [results[k]["opt_s"] for k in tool_keys]

    b1 = ax_bar.bar(x - w, syn_vals, w, label="五指同比例开合", color="#DC2626", alpha=0.88)
    b2 = ax_bar.bar(x, heur_vals, w, label="照搬软瓶固定分指(拇食中全按压)", color="#D97706", alpha=0.88)
    b3 = ax_bar.bar(x + w, opt_vals, w, label="按受力平衡分配手指", color="#0F766E", alpha=0.92)
    ax_bar.axhline(1.0, color="#1E293B", ls="--", lw=1.2, label="不滑脱阈值 (s*=1.0)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 0.04, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E293B")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["500 mL 软瓶", "软管", "注射器", "扳机喷壶"], fontsize=10)
    ax_bar.set_ylabel("最坏工况鲁棒裕度 s* (↑)", fontsize=10.5, fontweight="bold")
    ax_bar.set_ylim(0, max(opt_vals) * 1.38)
    ax_bar.set_title("(a) 4 类工具最坏情况鲁棒裕度 s* 对比", fontsize=11, fontweight="bold", color="#183B3B")
    ax_bar.grid(axis="y", alpha=0.28)
    ax_bar.legend(loc="upper right", fontsize=8.4, ncol=2, frameon=True)

    # Bottom-right (span 2 cols): s(u) curve on soft bottle
    ax_cur = fig.add_subplot(gs[1, 2:])
    rb = results["soft_bottle"]
    u_g = rb["u_grid"]
    ax_cur.plot(u_g, rb["s_syn_curve"], "o-", color="#DC2626", lw=2.2, ms=4.5, label="同步协同 s(u)")
    ax_cur.plot(u_g, rb["s_opt_curve"], "s-", color="#0F766E", lw=2.4, ms=4.5, label="优化分指分配 s(u)")
    ax_cur.axhline(1.0, color="#1E293B", ls="--", lw=1.2)
    ax_cur.fill_between(u_g, 0, 1.0, color="#FEE2E2", alpha=0.35)
    ax_cur.text(0.25, 2.55, "u→0 (回吸/卸力):\n同步协同裕度塌陷至 0", fontsize=8.8, color="#B91C1C",
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FCA5A5"))
    ax_cur.set_xlabel("驱动口指令力 u (N)  [0=松手回吸, 7 N=最大挤出]", fontsize=10.5, fontweight="bold")
    ax_cur.set_ylabel("外扰裕度 s(u)", fontsize=10.5, fontweight="bold")
    ax_cur.set_ylim(0, max(rb["s_opt_curve"]) * 1.22)
    ax_cur.set_title("(b) 500 mL 软瓶全程裕度曲线 s(u)：回吸段对比", fontsize=11, fontweight="bold", color="#183B3B")
    ax_cur.grid(alpha=0.28)
    ax_cur.legend(loc="lower right", fontsize=9, frameon=True)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[G1] Saved figure -> {out_png}")


def save_g1_npz(results: dict, npz_path: Path):
    payload = {}
    if npz_path.exists():
        old = np.load(npz_path, allow_pickle=True)
        for k in old.files:
            if not k.startswith("g1__"):
                payload[k] = old[k]

    for tk, r in results.items():
        payload[f"g1__{tk}__syn_s"] = np.array([r["syn_s"], r["syn_min"], r["syn_max"]])
        payload[f"g1__{tk}__heur_s"] = np.array([r["heur_s"], r["heur_min"], r["heur_max"]])
        payload[f"g1__{tk}__opt_s"] = np.array([r["opt_s"], r["opt_min"], r["opt_max"]])
        payload[f"g1__{tk}__u_grid"] = r["u_grid"]
        payload[f"g1__{tk}__s_opt_curve"] = r["s_opt_curve"]
        payload[f"g1__{tk}__s_syn_curve"] = r["s_syn_curve"]
        payload[f"g1__{tk}__opt_roles"] = np.array(
            [f"{fn}:{r['opt_assign'][fn].label}:{r['opt_assign'][fn].role}" for fn in FINGERS]
        )

    np.savez_compressed(npz_path, **payload)
    print(f"[G1] Saved data -> {npz_path}")


def plot_g1_bottle_only(results: dict, out_png: Path):
    """Focused single-bottle force-allocation figure for the main Sub-problem 1 slide."""
    rb = results["soft_bottle"]
    fig = plt.figure(figsize=(11.5, 4.7), dpi=180, facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.15, 1.35], wspace=0.30,
                          left=0.05, right=0.97, top=0.78, bottom=0.14)
    fig.suptitle(
        "500 mL 软瓶受力平衡分配对比（假设 μ=0.5、单指上限 10 N，瓶嘴 ±1.5 N 切向 + 0.7 N 轴向擦拭力）",
        fontsize=11.8, fontweight="bold", color="#183B3B", y=0.955,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    _draw_tool_schematic(ax0, rb)
    ax0.set_title("500 mL 软瓶角色划分\n(蓝=持握硬区, 橙=按压软腹)", fontsize=10.0, fontweight="bold", color="#183B3B")

    ax1 = fig.add_subplot(gs[0, 1])
    labels = ["五指同比例\n同步开合", "拇/食/中全压瓶腹\n(手工初版)", "食指顶硬底环\n+拇/中对压瓶腹"]
    vals = [rb["syn_s"], rb["heur_s"], rb["opt_s"]]
    cols = ["#DC2626", "#D97706", "#0F766E"]
    bars = ax1.bar(np.arange(3), vals, 0.52, color=cols, alpha=0.90)
    ax1.axhline(1.0, color="#1E293B", ls="--", lw=1.2, label="不滑脱阈值 (s*=1.0)")
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylabel("最坏情况抗扰倍数 s* (↑)", fontsize=10.0, fontweight="bold")
    ax1.set_ylim(0, max(vals) * 1.25)
    ax1.set_title("(a) 三种分指方式最坏抗扰裕度", fontsize=10.4, fontweight="bold", color="#183B3B")
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2 = fig.add_subplot(gs[0, 2])
    u_g = rb["u_grid"]
    ax2.plot(u_g, rb["s_syn_curve"], "o-", color="#DC2626", lw=2.1, ms=4.2, label="五指同比例开合 s(u)")
    ax2.plot(u_g, rb["s_opt_curve"], "s-", color="#0F766E", lw=2.3, ms=4.2, label="分指受力平衡分配 s(u)")
    ax2.axhline(1.0, color="#1E293B", ls="--", lw=1.2)
    ax2.fill_between(u_g, 0, 1.0, color="#FEE2E2", alpha=0.35)
    ax2.text(0.25, 2.45, "u→0 (松手回吸):\n同步开合失去夹紧力", fontsize=8.6, color="#B91C1C",
             fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#FCA5A5"))
    ax2.set_xlabel("瓶腹按压指令力 u (N) [0=松手回吸, 7 N=最大挤出]", fontsize=9.6, fontweight="bold")
    ax2.set_ylabel("抗扰倍数 s(u)", fontsize=10.0, fontweight="bold")
    ax2.set_ylim(0, max(rb["s_opt_curve"]) * 1.22)
    ax2.set_title("(b) 按压与松手回吸全程抗扰曲线", fontsize=10.4, fontweight="bold", color="#183B3B")
    ax2.grid(alpha=0.28)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[G1] Saved bottle-focused figure -> {out_png}")


def main():
    results = run_g1()
    plot_g1(results, RES_DIR / "fig_g1_allocation_family.png")
    plot_g1_bottle_only(results, RES_DIR / "fig_g1_bottle_margin.png")
    save_g1_npz(results, RES_DIR / "generalized_exp_data.npz")


if __name__ == "__main__":
    main()
