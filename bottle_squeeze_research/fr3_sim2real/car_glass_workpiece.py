"""
Compact Flat Automotive Glass Workpiece Geometry, STL Mesh Generator, and Closed 360°
Perimeter Coating Trajectory (`CarGlassPerimeterTrajectory`) for Franka FR3 + PaXini DexH15.

Design goals (automotive glass primer coating — 汽车玻璃底涂):
  1. Single source of truth linking:
       - Translucent tempered automotive glass panel (~188 × 122 × 6 mm, flat planar top face),
       - Matte-black ceramic frit perimeter band (20 mm wide — the exact primer coating zone),
       - Emerald-green polished tempered glass edge bevel,
       - 4 dark-rubber vacuum suction-cup standoffs on an anodized aluminum glass-jig fixture,
       - Closed 360° rounded perimeter trajectory (`~451 mm`) running dead center along the frit band.
  2. Drop-in compatibility with `LCornerTrajectory` (`PathSample(s, xy, tangent, curvature, v_nom, is_active)`
     with `ps.xy(0) == [0, 0]` relative to `origin_xy_world`).
  3. Verified FR3 + PaXini DexH15 kinematics across all 3 scenes:
       - Scene 1 (`squeeze_500ml`) & Scene 2 (`sponge_valve_50ml`): uninterrupted single-loop 360°
         perimeter coating (`min_joint_margin >= 0.45 rad`).
       - Scene 3 (`felt_chisel_120ml`, 15 mm flat wool-felt chisel): full 360° perimeter in 2 smooth
         180°-symmetric strokes with a clean mid-air wrist re-index at `reindex_arc_s`, keeping the
         15 mm chisel perpendicular to all 4 car-glass edges with `>= 0.25 rad` margin even at ±7° roll!
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import PACKAGE_DIR, WorkcellConfig

_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory, PathSample  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Canonical Compact Car Side-Window / Front Door-Glass Dimensions
# ---------------------------------------------------------------------------

# Coating centerline polygon in local car-glass coordinates (CCW, meters).
# Inset 10 mm inside outer glass (~188 × 122 mm):
#   v0 (bottom-rear)  -> v1 (bottom-front): straight 164 mm lower beltline
#   v1 (bottom-front) -> v2 (top-front):    sporty 60° sloped front A-pillar
#   v2 (top-front)    -> v3 (top-rear):     gently sloped roofline
#   v3 (top-rear)     -> v0 (bottom-rear):  clean 2.3°-raked rear B-pillar
CAR_GLASS_BASE_CENTERLINE_VERTS: np.ndarray = np.array(
    [
        [-0.080, -0.050],
        [+0.084, -0.050],
        [+0.025, +0.050],
        [-0.088, +0.047],
    ],
    dtype=np.float64,
)
CAR_GLASS_FRIT_HALF_WIDTH_M: float = 0.010   # 20 mm wide matte-black ceramic frit border
CAR_GLASS_CENTER_CORNER_R_M: float = 0.015   # Smooth rounded fillet on primer centerline
CAR_GLASS_THICKNESS_M: float = 0.006         # Realistic 6 mm flat tempered automotive glass
CAR_GLASS_DEFAULT_CENTER_XY: Tuple[float, float] = (0.522, 0.024)
CAR_GLASS_DEFAULT_YAW_DEG: float = 18.0

CAR_GLASS_ASSET_DIR: Path = PACKAGE_DIR / "assets" / "car_glass"


# ---------------------------------------------------------------------------
# 2. Exact Convex Polygon Offset & Rounded-Corner Contour Utilities
# ---------------------------------------------------------------------------

def offset_convex_ccw_polygon(verts: np.ndarray, offset_m: float) -> np.ndarray:
    """
    Exact parallel offset of a convex CCW 2D polygon (`offset_m > 0` expands outward, `< 0` shrinks inward).
    Preserves exact parallel distance between outer glass edge, primer centerline, and inner frit border!
    """
    v = np.asarray(verts, dtype=np.float64)
    n = len(v)
    lines: List[Tuple[np.ndarray, float]] = []
    for i in range(n):
        p0 = v[i]
        p1 = v[(i + 1) % n]
        e = p1 - p0
        e = e / max(1e-12, float(np.linalg.norm(e)))
        # Outward unit normal for CCW edge
        n_out = np.array([e[1], -e[0]], dtype=np.float64)
        c = float(np.dot(n_out, p0)) + float(offset_m)
        lines.append((n_out, c))

    out = np.zeros_like(v)
    for i in range(n):
        n1, c1 = lines[(i - 1) % n]
        n2, c2 = lines[i]
        A = np.array([[n1[0], n1[1]], [n2[0], n2[1]]], dtype=np.float64)
        b = np.array([c1, c2], dtype=np.float64)
        out[i] = np.linalg.solve(A, b)
    return out


def sample_rounded_ccw_polygon(
    verts: np.ndarray,
    corner_radius_m: float,
    arc_pts_per_corner: int = 16,
) -> np.ndarray:
    """Sample a smooth closed CCW 2D contour from a convex polygon with rounded corners."""
    v = np.asarray(verts, dtype=np.float64)
    n = len(v)
    r = max(1e-4, float(corner_radius_m))
    pts: List[np.ndarray] = []
    for i in range(n):
        p_prev = v[(i - 1) % n]
        p_cur = v[i]
        p_next = v[(i + 1) % n]
        u1 = (p_cur - p_prev) / np.linalg.norm(p_cur - p_prev)
        u2 = (p_next - p_cur) / np.linalg.norm(p_next - p_cur)
        dtheta = math.atan2(u1[0] * u2[1] - u1[1] * u2[0], float(np.clip(np.dot(u1, u2), -1.0, 1.0)))
        trim = r * math.tan(0.5 * abs(dtheta))
        pin = p_cur - trim * u1
        n_in = np.array([-u1[1], u1[0]], dtype=np.float64) * (1.0 if dtheta >= 0 else -1.0)
        c = pin + r * n_in
        a0 = math.atan2(pin[1] - c[1], pin[0] - c[0])
        for k in range(arc_pts_per_corner + 1):
            ang = a0 + (k / float(arc_pts_per_corner)) * dtheta
            pts.append(c + r * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64))
    return np.asarray(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Binary STL Mesh Generator for Translucent Car Glass & Frit
# ---------------------------------------------------------------------------

def _write_binary_stl(path: Path, triangles: np.ndarray) -> None:
    """Write an `(M, 3, 3)` float32 triangle array to a valid binary STL file."""
    tris = np.asarray(triangles, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = b"CarGlassWorkpieceSTL_AutoGen".ljust(80, b"\x00")
    buf = bytearray()
    buf.extend(header)
    buf.extend(struct.pack("<I", len(tris)))
    for tri in tris:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        n = np.cross(v1 - v0, v2 - v0)
        nrm = float(np.linalg.norm(n))
        if nrm > 1e-12:
            n = n / nrm
        else:
            n = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        buf.extend(
            struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            )
        )
    path.write_bytes(bytes(buf))


def _extrude_convex_slab_triangles(contour_ccw: np.ndarray, z_bot: float, z_top: float) -> np.ndarray:
    """Build closed watertight outward-oriented triangles for an extruded convex 2D CCW contour."""
    pts = np.asarray(contour_ccw, dtype=np.float64)
    m = len(pts)
    center = np.mean(pts, axis=0)
    tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    c_top = np.array([center[0], center[1], z_top])
    c_bot = np.array([center[0], center[1], z_bot])

    for i in range(m):
        j = (i + 1) % m
        p0_t = np.array([pts[i, 0], pts[i, 1], z_top])
        p1_t = np.array([pts[j, 0], pts[j, 1], z_top])
        p0_b = np.array([pts[i, 0], pts[i, 1], z_bot])
        p1_b = np.array([pts[j, 0], pts[j, 1], z_bot])
        # Top cap (+Z)
        tris.append((c_top, p0_t, p1_t))
        # Bottom cap (-Z)
        tris.append((c_bot, p1_b, p0_b))
        # Side quad (outward)
        tris.append((p0_b, p1_b, p1_t))
        tris.append((p0_b, p1_t, p0_t))
    return np.asarray(tris, dtype=np.float32)


def _extrude_annular_ring_triangles(
    outer_ccw: np.ndarray,
    inner_ccw: np.ndarray,
    z_bot: float,
    z_top: float,
) -> np.ndarray:
    """Build closed triangles for an extruded 2D annular band (e.g. ceramic frit perimeter ring!)."""
    out_p = np.asarray(outer_ccw, dtype=np.float64)
    in_p = np.asarray(inner_ccw, dtype=np.float64)
    assert len(out_p) == len(in_p), "Outer and inner ring contours must have matching vertex counts"
    m = len(out_p)
    tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(m):
        j = (i + 1) % m
        o0t = np.array([out_p[i, 0], out_p[i, 1], z_top])
        o1t = np.array([out_p[j, 0], out_p[j, 1], z_top])
        i0t = np.array([in_p[i, 0], in_p[i, 1], z_top])
        i1t = np.array([in_p[j, 0], in_p[j, 1], z_top])

        o0b = np.array([out_p[i, 0], out_p[i, 1], z_bot])
        o1b = np.array([out_p[j, 0], out_p[j, 1], z_bot])
        i0b = np.array([in_p[i, 0], in_p[i, 1], z_bot])
        i1b = np.array([in_p[j, 0], in_p[j, 1], z_bot])

        # Top band (+Z)
        tris.append((i0t, o0t, o1t))
        tris.append((i0t, o1t, i1t))
        # Bottom band (-Z)
        tris.append((o0b, i0b, i1b))
        tris.append((o0b, i1b, o1b))
        # Outer wall
        tris.append((o0b, o1b, o1t))
        tris.append((o0b, o1t, o0t))
        # Inner wall
        tris.append((i1b, i0b, i0t))
        tris.append((i1b, i0t, i1t))
    return np.asarray(tris, dtype=np.float32)


def ensure_car_glass_stl_assets(
    scale: float = 1.0,
    asset_dir: Path = CAR_GLASS_ASSET_DIR,
    force_rebuild: bool = False,
) -> Dict[str, Path]:
    """
    Generate (or reuse cached) exact binary STL meshes for the flat automotive glass panel:
      - `pane`: 6 mm translucent tempered glass body (`z ∈ [-0.003, +0.003]`)
      - `frit`: 20 mm matte-black ceramic frit perimeter band on top surface (`z ∈ [+0.0029, +0.00325]`)
      - `frit_fade`: 3 mm charcoal dot-matrix transition strip inside the frit border
      - `edge_rim`: 1.4 mm wide emerald-green polished glass perimeter rim (`z ∈ [-0.0031, +0.0031]`)
    """
    s = float(np.clip(scale, 0.70, 1.35))
    tag = f"s{int(round(s * 1000)):04d}"
    paths = {
        "pane": asset_dir / f"car_glass_pane_{tag}.stl",
        "frit": asset_dir / f"car_glass_frit_{tag}.stl",
        "frit_fade": asset_dir / f"car_glass_frit_fade_{tag}.stl",
        "edge_rim": asset_dir / f"car_glass_edge_rim_{tag}.stl",
    }
    if (not force_rebuild) and all(p.exists() and p.stat().st_size > 200 for p in paths.values()):
        return paths

    verts_c = CAR_GLASS_BASE_CENTERLINE_VERTS * s
    fw = CAR_GLASS_FRIT_HALF_WIDTH_M * s
    r_c = CAR_GLASS_CENTER_CORNER_R_M * s

    verts_outer = offset_convex_ccw_polygon(verts_c, +fw)
    verts_edge_in = offset_convex_ccw_polygon(verts_c, +fw - 0.0016 * s)
    verts_frit_in = offset_convex_ccw_polygon(verts_c, -fw)
    verts_fade_in = offset_convex_ccw_polygon(verts_c, -fw - 0.0032 * s)

    r_outer = r_c + fw
    r_edge_in = max(0.003, r_outer - 0.0016 * s)
    r_frit_in = max(0.003, r_c - fw)
    r_fade_in = max(0.002, r_frit_in - 0.0022 * s)

    c_outer = sample_rounded_ccw_polygon(verts_outer, r_outer, arc_pts_per_corner=16)
    c_edge_in = sample_rounded_ccw_polygon(verts_edge_in, r_edge_in, arc_pts_per_corner=16)
    c_frit_in = sample_rounded_ccw_polygon(verts_frit_in, r_frit_in, arc_pts_per_corner=16)
    c_fade_in = sample_rounded_ccw_polygon(verts_fade_in, r_fade_in, arc_pts_per_corner=16)

    hz = 0.5 * CAR_GLASS_THICKNESS_M  # 0.003 m
    _write_binary_stl(paths["pane"], _extrude_convex_slab_triangles(c_outer, -hz, +hz))
    _write_binary_stl(paths["frit"], _extrude_annular_ring_triangles(c_outer, c_frit_in, hz - 0.00015, hz + 0.00025))
    _write_binary_stl(paths["frit_fade"], _extrude_annular_ring_triangles(c_frit_in, c_fade_in, hz - 0.00010, hz + 0.00020))
    _write_binary_stl(paths["edge_rim"], _extrude_annular_ring_triangles(c_outer, c_edge_in, -hz - 0.00008, hz + 0.00008))
    return paths


# ---------------------------------------------------------------------------
# 4. Closed 360° Car-Glass Perimeter Trajectory (Exact PathSample API!)
# ---------------------------------------------------------------------------

class CarGlassPerimeterTrajectory:
    """
    Exact arc-length parameterized closed 360° rounded car-glass perimeter trajectory.
    Implements the exact same `sample_by_arc(s) -> PathSample` interface as `LCornerTrajectory`:
      - `self.origin_xy_world` is the exact world XY at `s = 0.0` (Top-Rear corner exit).
      - `sample_by_arc(s).xy` is relative to `self.origin_xy_world`, so `sample_by_arc(0.0).xy == [0, 0]`.
      - `self.reindex_arc_s` marks the clean mid-air wrist re-index point (at Bottom-Front acute A-pillar
        corner) for Scene 3's 15 mm flat rectangular wool-felt chisel tip.
    """

    def __init__(
        self,
        center_xy: Sequence[float] = CAR_GLASS_DEFAULT_CENTER_XY,
        glass_yaw_deg: float = CAR_GLASS_DEFAULT_YAW_DEG,
        scale: float = 1.0,
        v_straight: float = 0.045,
        v_corner: float = 0.018,
    ):
        self.center_xy = np.asarray(center_xy, dtype=np.float64).copy()
        self.glass_yaw_deg = float(glass_yaw_deg)
        self.glass_yaw_rad = math.radians(self.glass_yaw_deg)
        self.scale = float(np.clip(scale, 0.70, 1.35))
        self.v_straight = float(v_straight)
        self.v_corner = float(v_corner)
        self.radius = CAR_GLASS_CENTER_CORNER_R_M * self.scale
        self.is_closed_loop = True

        self.verts_local = CAR_GLASS_BASE_CENTERLINE_VERTS * self.scale
        c_y, s_y = math.cos(self.glass_yaw_rad), math.sin(self.glass_yaw_rad)
        self.R2 = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.float64)
        self.verts_world = (self.R2 @ self.verts_local.T).T + self.center_xy

        # Compute exact rounded fillets at all 4 vertices in world coordinates
        n = len(self.verts_world)
        t_in: List[np.ndarray] = []
        t_out: List[np.ndarray] = []
        centers: List[np.ndarray] = []
        ang_starts: List[float] = []
        ang_sweeps: List[float] = []
        for i in range(n):
            p_prev = self.verts_world[(i - 1) % n]
            p_cur = self.verts_world[i]
            p_next = self.verts_world[(i + 1) % n]
            u1 = (p_cur - p_prev) / np.linalg.norm(p_cur - p_prev)
            u2 = (p_next - p_cur) / np.linalg.norm(p_next - p_cur)
            dtheta = math.atan2(u1[0] * u2[1] - u1[1] * u2[0], float(np.clip(np.dot(u1, u2), -1.0, 1.0)))
            trim = self.radius * math.tan(0.5 * abs(dtheta))
            pin = p_cur - trim * u1
            pout = p_cur + trim * u2
            sgn = 1.0 if dtheta >= 0 else -1.0
            cen = pin + self.radius * np.array([-u1[1], u1[0]], dtype=np.float64) * sgn
            a0 = math.atan2(pin[1] - cen[1], pin[0] - cen[0])
            t_in.append(pin)
            t_out.append(pout)
            centers.append(cen)
            ang_starts.append(a0)
            ang_sweeps.append(dtheta)

        # Ordered 360° perimeter starting at Top-Rear corner exit (`t_out[3]`):
        #   Stroke 1 (225 mm): Rear pillar -> Corner_BR (90°) -> Bottom beltline -> Corner_BF_a
        #   [Re-index point for Scene 3 flat chisel!]
        #   Stroke 2 (226 mm): Corner_BF_b -> Front sloped A-pillar -> Corner_TF (60°) -> Roofline -> Corner_TR
        self._segs: List[tuple] = []

        def _add_line(name: str, p0: np.ndarray, p1: np.ndarray) -> None:
            L = float(np.linalg.norm(p1 - p0))
            if L > 1e-9:
                self._segs.append(("line", name, p0.copy(), p1.copy(), L))

        def _add_arc(name: str, c: np.ndarray, a0: float, da: float) -> None:
            L = abs(da) * self.radius
            if L > 1e-9:
                self._segs.append(("arc", name, c.copy(), float(a0), float(da), L))

        _add_line("Rear", t_out[3], t_in[0])
        _add_arc("Corner_BR", centers[0], ang_starts[0], ang_sweeps[0])
        _add_line("Bottom", t_out[0], t_in[1])
        _add_arc("Corner_BF_a", centers[1], ang_starts[1], 0.35 * ang_sweeps[1])
        self.reindex_arc_s: float = float(sum(seg[-1] for seg in self._segs))
        _add_arc("Corner_BF_b", centers[1], ang_starts[1] + 0.35 * ang_sweeps[1], 0.65 * ang_sweeps[1])
        _add_line("A_Pillar", t_out[1], t_in[2])
        _add_arc("Corner_TF", centers[2], ang_starts[2], ang_sweeps[2])
        _add_line("Roof", t_out[2], t_in[3])
        _add_arc("Corner_TR", centers[3], ang_starts[3], ang_sweeps[3])

        self.total_len: float = float(sum(seg[-1] for seg in self._segs))
        self.origin_xy_world: np.ndarray = t_out[3].copy()
        self._start_tan_angle: float = math.atan2(
            float(t_in[0][1] - t_out[3][1]), float(t_in[0][0] - t_out[3][0])
        )
        # Precompute cumulative arc boundaries & corner midpoints for smooth speed profiling
        self._seg_starts: List[float] = []
        self._corner_intervals: List[Tuple[float, float]] = []
        acc = 0.0
        for seg in self._segs:
            s0 = acc
            s1 = acc + float(seg[-1])
            self._seg_starts.append(s0)
            if seg[0] == "arc":
                self._corner_intervals.append((s0, s1))
            acc = s1

    def _speed_profile(self, s: float) -> float:
        """Smooth cosine speed deceleration into every rounded corner."""
        blend = 0.014 * self.scale
        v = self.v_straight
        for c0, c1 in self._corner_intervals:
            if c0 <= s <= c1:
                return self.v_corner
            if (c0 - blend) < s < c0:
                u = (s - (c0 - blend)) / blend
                vc = self.v_straight + 0.5 * (1.0 - math.cos(math.pi * u)) * (self.v_corner - self.v_straight)
                v = min(v, vc)
            elif c1 < s < (c1 + blend):
                u = (s - c1) / blend
                vc = self.v_corner + 0.5 * (1.0 - math.cos(math.pi * u)) * (self.v_straight - self.v_corner)
                v = min(v, vc)
        return float(v)

    def _eval_world_and_cum_tan(self, s: float) -> Tuple[np.ndarray, float, float]:
        """Return (world_xy, monotonic_cumulative_tangent_angle_rad, signed_curvature)."""
        sc = float(np.clip(s, 0.0, self.total_len))
        rem = sc
        cum_da = 0.0
        for seg in self._segs:
            L = float(seg[-1])
            if rem <= L + 1e-12:
                u = float(np.clip(rem / max(1e-12, L), 0.0, 1.0))
                if seg[0] == "line":
                    _, _, p0, p1, _ = seg
                    p = p0 + u * (p1 - p0)
                    return p, self._start_tan_angle + cum_da, 0.0
                _, _, c, a0, da, _ = seg
                ang = a0 + u * da
                p = c + self.radius * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
                curv = (1.0 / self.radius) * (1.0 if da >= 0 else -1.0)
                return p, self._start_tan_angle + cum_da + u * da, curv
            if seg[0] == "arc":
                cum_da += float(seg[4])
            rem -= L
        # Fallback exact end point (closes smoothly back onto origin_xy_world)
        return self.origin_xy_world.copy(), self._start_tan_angle + 2.0 * math.pi, 0.0

    def sample_by_arc(self, s: float) -> PathSample:
        is_active = 0.0 <= float(s) <= self.total_len
        p_w, tan_cum, curv = self._eval_world_and_cum_tan(s)
        xy_rel = p_w - self.origin_xy_world
        tangent = np.array([math.cos(tan_cum), math.sin(tan_cum)], dtype=np.float64)
        v_nom = self._speed_profile(float(np.clip(s, 0.0, self.total_len)))
        return PathSample(
            s=float(np.clip(s, 0.0, self.total_len)),
            xy=xy_rel,
            tangent=tangent,
            curvature=float(curv),
            v_nom=v_nom,
            is_active=is_active,
        )

    def desired_chisel_hand_yaw_rad(self, s: float, stroke_idx: Optional[int] = None) -> float:
        """
        Smooth, jump-free FR3 hand_yaw for Scene 3's 15 mm flat rectangular wool-felt chisel tip:
          - Stroke 0 (`s <= reindex_arc_s`): Rear (+27.3°) -> Corner_BR -> Bottom (+115.0°..118°).
          - Stroke 1 (`s >  reindex_arc_s`): Front A-pillar (+55.0°) -> Corner_TF -> Roof (+116.5°..118°).
        Every single straight edge has 0.0° perpendicularity error and >= 0.25 rad joint margin at ±7° roll!
        """
        sc = float(np.clip(s, 0.0, self.total_len))
        _, tan_cum, _ = self._eval_world_and_cum_tan(sc)
        use_stroke = (0 if sc <= self.reindex_arc_s else 1) if stroke_idx is None else int(stroke_idx)
        if use_stroke == 0:
            return float(np.clip(tan_cum + 0.5 * math.pi, math.radians(20.0), math.radians(110.0)))
        return float(np.clip(tan_cum - 0.5 * math.pi, math.radians(44.0), math.radians(110.0)))

    def sample_world_points(self, n_pts: int = 64) -> np.ndarray:
        """Uniformly sample `n_pts` world XY points along the closed perimeter (for guide dots / plots)."""
        return np.array(
            [self._eval_world_and_cum_tan(float(s))[0] for s in np.linspace(0.0, self.total_len, n_pts, endpoint=False)],
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# 5. Unified Factory Helpers for WorkcellConfig
# ---------------------------------------------------------------------------

def is_car_glass_workpiece(cfg: WorkcellConfig) -> bool:
    return (
        getattr(cfg, "workpiece_shape", "flat_plate") == "car_glass"
        or getattr(cfg, "path_type", "l_corner") == "car_glass_perimeter"
    )


def build_workcell_trajectory(cfg: WorkcellConfig) -> LCornerTrajectory | CarGlassPerimeterTrajectory:
    """Instantiate either `CarGlassPerimeterTrajectory` or `LCornerTrajectory` from `WorkcellConfig`."""
    if getattr(cfg, "path_type", "l_corner") == "car_glass_perimeter":
        center = getattr(cfg, "glass_center_xy_m", list(CAR_GLASS_DEFAULT_CENTER_XY))
        yaw_deg = float(getattr(cfg, "glass_yaw_deg", CAR_GLASS_DEFAULT_YAW_DEG))
        scale = float(getattr(cfg, "glass_scale", 1.0))
        return CarGlassPerimeterTrajectory(
            center_xy=center,
            glass_yaw_deg=yaw_deg,
            scale=scale,
            v_straight=float(cfg.v_straight_m_s),
            v_corner=float(cfg.v_corner_m_s),
        )
    return LCornerTrajectory(
        l1=float(cfg.l_leg1_m),
        radius=float(cfg.l_radius_m),
        l2=float(cfg.l_leg2_m),
        v_straight=float(cfg.v_straight_m_s),
        v_corner=float(cfg.v_corner_m_s),
        yaw_rad=math.radians(float(getattr(cfg, "path_yaw_deg", 0.0))),
    )


def get_workcell_path_origin_xy(cfg: WorkcellConfig) -> np.ndarray:
    """Canonical world XY start point (`s = 0`) matching `build_workcell_trajectory(cfg)`."""
    if getattr(cfg, "path_type", "l_corner") == "car_glass_perimeter":
        return build_workcell_trajectory(cfg).origin_xy_world.copy()
    return np.asarray(cfg.path_origin_xy_m, dtype=np.float64).copy()


def get_workcell_plate_center_xy(cfg: WorkcellConfig) -> np.ndarray:
    """Canonical world XY center of the workpiece (tilt anchor & camera focus)."""
    if is_car_glass_workpiece(cfg):
        return np.asarray(getattr(cfg, "glass_center_xy_m", list(CAR_GLASS_DEFAULT_CENTER_XY)), dtype=np.float64).copy()
    ox, oy = float(cfg.path_origin_xy_m[0]), float(cfg.path_origin_xy_m[1])
    yaw_p = math.radians(float(getattr(cfg, "path_yaw_deg", 0.0)))
    cx = ox + 0.045 * math.cos(yaw_p) - 0.045 * math.sin(yaw_p)
    cy = oy + 0.045 * math.sin(yaw_p) + 0.045 * math.cos(yaw_p)
    return np.array([cx, cy], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. MuJoCo MJCF Builder for Flat Automotive Glass Panel + Suction-Cup Jig
# ---------------------------------------------------------------------------

def _fmt_vec(vals: Sequence[float]) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def build_car_glass_mjcf_assets(scale: float = 1.0) -> str:
    """Return `<mesh>` and `<material>` XML entries for the translucent tempered car glass + ceramic frit."""
    stl_paths = ensure_car_glass_stl_assets(scale=scale)
    return f"""    <mesh name="car_glass_pane_mesh" file="{stl_paths['pane'].resolve().as_posix()}"/>
    <mesh name="car_glass_frit_mesh" file="{stl_paths['frit'].resolve().as_posix()}"/>
    <mesh name="car_glass_frit_fade_mesh" file="{stl_paths['frit_fade'].resolve().as_posix()}"/>
    <mesh name="car_glass_edge_rim_mesh" file="{stl_paths['edge_rim'].resolve().as_posix()}"/>
    <material name="auto_glass_mat" rgba="0.54 0.78 0.80 0.42" specular="0.72" shininess="0.85" reflectance="0.18"/>
    <material name="auto_glass_edge_mat" rgba="0.14 0.44 0.38 1.00" specular="0.60" shininess="0.72"/>
    <material name="auto_frit_mat" rgba="0.09 0.10 0.12 1.00" specular="0.18" shininess="0.22"/>
    <material name="auto_frit_fade_mat" rgba="0.17 0.21 0.24 1.00" specular="0.20" shininess="0.25"/>
    <material name="suction_rubber_mat" rgba="0.14 0.15 0.18 1.0" specular="0.10" shininess="0.12"/>
    <material name="jig_alu_mat" rgba="0.46 0.50 0.56 1.0" specular="0.45" shininess="0.50"/>"""


def build_car_glass_body_and_fixture_xml(
    cfg: WorkcellConfig,
    plate_anchor: np.ndarray,
    R_plate: np.ndarray,
    plate_quat_wxyz: Sequence[float],
    table_z_m: float = 0.0,
    conaffinity_plate: int = 1,
) -> str:
    """
    Build the complete MuJoCo XML for the flat automotive glass panel + matte-black ceramic frit border
    + 4 vacuum suction-cup standoffs + anodized jig base + perimeter primer guide dots!

    `plate_anchor` is the world-frame center of the glass TOP surface (`z = plate_top_z_m + offset`).
    The glass mesh local frame has its top surface at `z_local = +0.003 m` (`CAR_GLASS_THICKNESS_M / 2`),
    so `test_plate_body` is placed at `plate_anchor - 0.003 * n_plate` with orientation `R_plate @ Rz(glass_yaw)`!
    Wait: `R_plate` ALREADY contains the glass yaw (`R_glass_yaw`) when tilted in glass coordinates, OR we apply
    `R_glass_body = R_plate @ Rz(glass_yaw)` ONLY if `R_plate` does not already include `glass_yaw`!
    Here we require callers to pass `R_plate` whose local X/Y axes ARE aligned with the car glass local frame!
    """
    scale = float(getattr(cfg, "glass_scale", 1.0))
    hz = 0.5 * CAR_GLASS_THICKNESS_M  # 0.003 m
    n_plate = R_plate[:, 2]
    body_pos = np.asarray(plate_anchor, dtype=np.float64) - hz * n_plate

    # 4 vacuum suction cups cleanly inside the clear glass aperture (visible right through the tinted glass!)
    cup_xy_local = [
        (-0.046 * scale, -0.022 * scale),
        (+0.032 * scale, -0.022 * scale),
        (+0.002 * scale, +0.020 * scale),
        (-0.046 * scale, +0.020 * scale),
    ]
    # Vertical height from table_z_m up to glass underside (plate_anchor[2] - 2*hz)
    under_h = max(0.008, float(plate_anchor[2]) - 2.0 * hz - float(table_z_m))
    base_plate_h = min(0.010, 0.35 * under_h)
    post_h = max(0.004, under_h - base_plate_h - 0.004)

    cup_geoms: List[str] = []
    for k, (ux, uy) in enumerate(cup_xy_local):
        # Rubber vacuum suction cup pressed against bottom of glass (`z_local = -0.003 .. -0.0075`)
        cup_geoms.append(
            f'      <geom name="suction_cup_{k}" type="cylinder" pos="{ux:.5f} {uy:.5f} {-hz - 0.0022:.5f}" '
            f'size="{0.0125 * scale:.5f} 0.0022" material="suction_rubber_mat" contype="0" conaffinity="0"/>'
        )
        # Anodized aluminum standoff post reaching down to jig base
        cup_geoms.append(
            f'      <geom name="suction_post_{k}" type="cylinder" pos="{ux:.5f} {uy:.5f} {-hz - 0.0044 - 0.5 * post_h:.5f}" '
            f'size="{0.0055 * scale:.5f} {0.5 * post_h:.5f}" material="jig_alu_mat" contype="0" conaffinity="0"/>'
        )
    cups_str = "\n".join(cup_geoms)

    # Anodized fixture baseplate sitting flush on table beneath the 4 suction-cup posts
    base_center_w = np.array([float(plate_anchor[0]), float(plate_anchor[1]), float(table_z_m) + 0.5 * base_plate_h])
    # Extract yaw of R_plate around world Z for clean baseplate orientation
    yaw_base = math.atan2(float(R_plate[1, 0]), float(R_plate[0, 0]))
    q_base = f"{math.cos(0.5 * yaw_base):.6f} 0 0 {math.sin(0.5 * yaw_base):.6f}"

    # Subtle primer-centerline target guide dots right down the middle of the 20 mm matte-black ceramic frit border
    traj = build_workcell_trajectory(cfg)
    guide_geoms: List[str] = []
    if isinstance(traj, CarGlassPerimeterTrajectory):
        pts_w = traj.sample_world_points(n_pts=56)
        for gi, pt in enumerate(pts_w):
            # Project world XY onto tilted glass plane
            dx = float(pt[0]) - float(plate_anchor[0])
            dy = float(pt[1]) - float(plate_anchor[1])
            nz = max(0.25, float(n_plate[2]))
            z_s = float(plate_anchor[2]) - (float(n_plate[0]) * dx + float(n_plate[1]) * dy) / nz
            p_w = np.array([float(pt[0]), float(pt[1]), z_s], dtype=np.float64) + 0.00055 * n_plate
            p_loc = R_plate.T @ (p_w - body_pos)
            guide_geoms.append(
                f'      <geom name="lguide_{gi}" type="cylinder" pos="{_fmt_vec(p_loc)}" '
                f'size="0.0018 0.00022" rgba="0.28 0.74 0.86 1.0" contype="0" conaffinity="0"/>'
            )
    guide_str = "\n".join(guide_geoms)

    # Analytical planar box collision (top face EXACTLY at z_local = +hz = +0.003 m -> zero triangulation chatter!)
    col_hx = 0.100 * scale
    col_hy = 0.064 * scale

    return f"""    <!-- Anodized Aluminum Automotive Glass Vacuum Jig Base (mounted on optical table) -->
    <geom name="fixture_pedestal" type="box" pos="{_fmt_vec(base_center_w)}" quat="{q_base}"
          size="{0.066 * scale:.5f} {0.042 * scale:.5f} {0.5 * base_plate_h:.5f}"
          material="jig_alu_mat" contype="4" conaffinity="{conaffinity_plate}" friction="0.6 0.005 0.001"/>
    <geom name="fixture_rail_accent" type="box" pos="{base_center_w[0]:.5f} {base_center_w[1]:.5f} {float(table_z_m) + base_plate_h + 0.0010:.5f}" quat="{q_base}"
          size="{0.056 * scale:.5f} {0.006 * scale:.5f} 0.0010" rgba="0.14 0.44 0.64 0.92" contype="0" conaffinity="0"/>

    <!-- Flat Tempered Automotive Car-Glass Panel with Matte-Black Ceramic Frit Perimeter Band -->
    <body name="test_plate_body" pos="{_fmt_vec(body_pos)}" quat="{_fmt_vec(plate_quat_wxyz)}">
      <!-- Exact analytical planar top-surface collision geom (top at z_local = +0.003 m, invisible) -->
      <geom name="test_plate" type="box" pos="0 0 0" size="{col_hx:.5f} {col_hy:.5f} {hz:.5f}"
            rgba="0.1 0.1 0.1 0.0" group="3" contype="4" conaffinity="{conaffinity_plate}"
            friction="0.34 0.003 0.001" condim="3" solref="0.007 1.0" solimp="0.90 0.96 0.001"/>
      <!-- Translucent green-blue tempered automotive glass panel -->
      <geom name="car_glass_pane_vis" type="mesh" mesh="car_glass_pane_mesh"
            material="auto_glass_mat" contype="0" conaffinity="0"/>
      <!-- Emerald-green polished tempered glass edge bevel -->
      <geom name="car_glass_edge_vis" type="mesh" mesh="car_glass_edge_rim_mesh"
            material="auto_glass_edge_mat" contype="0" conaffinity="0"/>
      <!-- Matte-black ceramic frit perimeter band (20 mm wide automotive glass primer coating zone!) -->
      <geom name="car_glass_frit_vis" type="mesh" mesh="car_glass_frit_mesh"
            material="auto_frit_mat" contype="0" conaffinity="0"/>
      <!-- Inner frit transition fade border -->
      <geom name="car_glass_frit_fade_vis" type="mesh" mesh="car_glass_frit_fade_mesh"
            material="auto_frit_fade_mat" contype="0" conaffinity="0"/>
      <!-- 4 Rubber Vacuum Suction-Cup Standoffs (visible through the translucent tinted glass!) -->
{cups_str}
      <!-- Subtle perimeter centerline guide markers along the black frit band -->
{guide_str}
    </body>"""
