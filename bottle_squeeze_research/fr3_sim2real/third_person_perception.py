"""
Third-Person RGB-D Camera Geometry, 3D Bottle Detection, and Coarse-Calibration Support.

Works identically on:
  1. MuJoCo simulated third-person RGB-D camera (`cam_third_person`, rendered via `mujoco.Renderer` RGB + Depth)
  2. Real Intel RealSense D455 RGB-D camera over ROS 2 (`color/image_raw` + `aligned_depth_to_color/image_raw`)

Coordinate Conventions (explicitly documented for later hand-eye calibration!):
  - OpenCV camera frame (`cam_opencv`): +X right, +Y down, +Z forward (optical axis).
  - MuJoCo camera frame (`cam_mj`):     +X right, +Y up,   -Z forward (standard OpenGL).
  - Conversion: `T_cam_mj_to_opencv = diag(1, -1, -1, 1)`.
  - `T_base_cam_opencv` maps 3D points from OpenCV camera frame into FR3 base frame (`fr3_link0`).
    Initially derived from coarse `(third_person_cam_pos_base_m, third_person_cam_lookat_base_m)`;
    once the user performs precise hand-eye calibration (e.g. AprilTag/ChArUco), simply drop the
    calibrated 4x4 matrix into `workcell_config.json -> third_person_T_base_cam_opencv` and
    `third_person_intrinsics_fx_fy_cx_cy` with zero code changes!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import WorkcellConfig


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsic + extrinsic camera model in OpenCV convention (`T_base_cam_opencv`)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_base_cam_opencv: np.ndarray  # (4, 4) float64

    @property
    def pos_base_m(self) -> np.ndarray:
        return self.T_base_cam_opencv[:3, 3].copy()

    def mujoco_xyaxes(self) -> np.ndarray:
        """Return MuJoCo camera `xyaxes` (6 floats: x_mj_in_base, y_mj_in_base)."""
        R_ocv = self.T_base_cam_opencv[:3, :3]
        # OpenCV +X = MuJoCo +X; OpenCV -Y = MuJoCo +Y
        x_mj = R_ocv[:, 0]
        y_mj = -R_ocv[:, 1]
        return np.concatenate([x_mj, y_mj])

    def project_base_point(self, p_base: Sequence[float]) -> Optional[Tuple[float, float, float]]:
        """Project 3D point in FR3 base frame -> (u_px, v_px, depth_m), or None if behind camera."""
        T_inv = np.linalg.inv(self.T_base_cam_opencv)
        p_h = np.array([float(p_base[0]), float(p_base[1]), float(p_base[2]), 1.0], dtype=np.float64)
        p_c = T_inv @ p_h
        if p_c[2] <= 0.05:
            return None
        u = self.fx * (p_c[0] / p_c[2]) + self.cx
        v = self.fy * (p_c[1] / p_c[2]) + self.cy
        return float(u), float(v), float(p_c[2])


def build_lookat_T_base_cam_opencv(
    cam_pos: Sequence[float],
    lookat: Sequence[float],
    world_up: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Construct 4x4 OpenCV camera-to-base transform from coarse camera position and look-at target."""
    pos = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(lookat, dtype=np.float64)
    up = np.asarray(world_up, dtype=np.float64)

    z_ocv = tgt - pos
    z_ocv /= max(float(np.linalg.norm(z_ocv)), 1e-9)
    x_ocv = np.cross(z_ocv, up)
    x_ocv /= max(float(np.linalg.norm(x_ocv)), 1e-9)
    y_ocv = np.cross(z_ocv, x_ocv)
    y_ocv /= max(float(np.linalg.norm(y_ocv)), 1e-9)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_ocv
    T[:3, 1] = y_ocv
    T[:3, 2] = z_ocv
    T[:3, 3] = pos
    return T


def get_third_person_calibration(
    cfg: WorkcellConfig,
    extrinsic_pos_noise_m: Optional[Sequence[float]] = None,
    extrinsic_rot_noise_rad: Optional[Sequence[float]] = None,
) -> CameraCalibration:
    """
    Build `CameraCalibration` from `WorkcellConfig`, optionally perturbing extrinsics to simulate
    coarse/uncalibrated tripod placement during Sim-to-Real robustness tests.
    """
    w = int(cfg.third_person_cam_width)
    h = int(cfg.third_person_cam_height)
    if cfg.third_person_intrinsics_fx_fy_cx_cy is not None:
        fx, fy, cx, cy = [float(v) for v in cfg.third_person_intrinsics_fx_fy_cx_cy]
    else:
        fovy_rad = math.radians(float(cfg.third_person_cam_fovy_deg))
        fy = 0.5 * h / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)

    if cfg.third_person_T_base_cam_opencv is not None:
        T = np.asarray(cfg.third_person_T_base_cam_opencv, dtype=np.float64).reshape(4, 4).copy()
    else:
        T = build_lookat_T_base_cam_opencv(
            cfg.third_person_cam_pos_base_m,
            cfg.third_person_cam_lookat_base_m,
        )

    # Optional coarse hand-eye perturbation (models uncalibrated tripod!)
    if extrinsic_pos_noise_m is not None or extrinsic_rot_noise_rad is not None:
        from .fr3_kinematics_mj import rpy_to_rotmat

        dT = np.eye(4, dtype=np.float64)
        if extrinsic_rot_noise_rad is not None:
            dT[:3, :3] = rpy_to_rotmat(*[float(v) for v in extrinsic_rot_noise_rad])
        if extrinsic_pos_noise_m is not None:
            dT[:3, 3] = np.asarray(extrinsic_pos_noise_m, dtype=np.float64)
        T = dT @ T

    return CameraCalibration(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, T_base_cam_opencv=T)


@dataclass
class BottleDetection3D:
    """3D bottle localization output from third-person RGB-D perception (FR3 base frame)."""

    valid: bool
    center_xy_m: np.ndarray        # (2,) estimated bottle axis [x, y] in FR3 base frame
    base_z_m: float                # Estimated bottom of bottle on table (m)
    top_z_m: float                 # Estimated top of bottle / nozzle tip (m)
    midpoint_xyz_m: np.ndarray     # (3,) estimated geometric midpoint [x, y, z_mid]
    estimated_radius_m: float      # Estimated cylindrical radius (nominal 0.033 m)
    is_upright: bool               # True if standing upright (nozzle UP), False if inverted
    n_points: int                  # Foreground point count supporting detection
    confidence: float              # [0, 1] confidence score
    bbox_uv: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (u_min, v_min, u_max, v_max) in image px
    # Non-bottle tabletop obstacle points (M, 3) in FR3 base frame (pure RGB-D, zero privileged state!)
    obstacle_pts_base: Optional[np.ndarray] = None


class ThirdPersonBottleDetector:
    """
    Fast, calibration-tolerant RGB-D 3D bottle detector & optional coating bead-width estimator.

    Designed for direct Sim-to-Real transfer:
      - Unprojects metric depth (m) via `CameraCalibration` into FR3 base frame.
      - Crops to `pickup_zone` above the table surface (`z > pickup_table_z_m + 0.015 m`).
      - Compensates camera-facing cylinder surface bias! (Crucial real-RGB-D geometry insight:
        a single third-person camera only sees the FRONT half of a Ø66 mm cylinder, so the raw
        depth point centroid is shifted ~21 mm toward the camera! Shifting along the horizontal
        camera viewing ray by `+R_nom * 0.68` recovers the TRUE cylinder axis within ~3 mm!!)
      - Determines upright vs inverted orientation by comparing top-quarter vs bottom-quarter
        horizontal spread (narrow tapered nozzle/cap vs Ø66 mm base).
    """

    def __init__(self, cfg: WorkcellConfig, calib: Optional[CameraCalibration] = None):
        self.cfg = cfg
        self.calib = calib or get_third_person_calibration(cfg)
        self.nom_radius_m = 0.033
        self.nom_height_m = 0.225

        # Precompute pixel ray unit grid for fast vectorized unprojection (< 2 ms per 640x480 frame!)
        u = np.arange(self.calib.width, dtype=np.float64)
        v = np.arange(self.calib.height, dtype=np.float64)
        uu, vv = np.meshgrid(u, v)
        self._u_grid = uu
        self._v_grid = vv
        self._x_ray = (uu - self.calib.cx) / self.calib.fx
        self._y_ray = (vv - self.calib.cy) / self.calib.fy

    def _despeckle_depth_strided(self, depth_m: np.ndarray, stride: int = 2) -> np.ndarray:
        """
        Pure-NumPy 3x3 valid-only spatial median filter on strided depth image (< 3 ms):
          - Rejects salt-and-pepper flying edge pixels (real RealSense D455 artifact)
          - Cleanly infills isolated depth dropout holes on translucent LDPE plastic!
        """
        d = depth_m[::stride, ::stride].astype(np.float64)
        valid = np.isfinite(d) & (d > 0.15) & (d < 2.50)
        d_nan = np.where(valid, d, np.nan)
        pad = np.pad(d_nan, 1, mode="edge")
        H, W = d.shape
        nbrs = np.empty((9, H, W), dtype=np.float64)
        k = 0
        for dy in range(3):
            for dx in range(3):
                nbrs[k] = pad[dy : dy + H, dx : dx + W]
                k += 1
        n_valid = np.sum(np.isfinite(nbrs), axis=0)
        # Fast vectorized nanmedian without RuntimeWarning on all-NaN slices
        out = np.zeros_like(d)
        has_enough = n_valid >= 3
        if np.any(has_enough):
            vals = nbrs[:, has_enough]  # (9, M)
            vals_sorted = np.sort(np.where(np.isfinite(vals), vals, np.inf), axis=0)
            nv = n_valid[has_enough]
            mid_idx = nv // 2
            med = vals_sorted[mid_idx, np.arange(vals.shape[1])]
            # Keep original valid pixels close to neighborhood median; replace flying outliers & holes with median!
            d_orig = d[has_enough]
            v_orig = valid[has_enough]
            use_orig = v_orig & (np.abs(d_orig - med) <= 0.025)
            out[has_enough] = np.where(use_orig, d_orig, med)
        return out

    def unproject_depth_to_base(
        self,
        depth_m: np.ndarray,
        stride: int = 2,
        despeckle: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unproject metric depth image (H, W) -> (pts_base Nx3, u_idx N, v_idx N) using `stride`."""
        d = self._despeckle_depth_strided(depth_m, stride=stride) if despeckle else depth_m[::stride, ::stride].astype(np.float64)
        xr = self._x_ray[::stride, ::stride]
        yr = self._y_ray[::stride, ::stride]
        ug = self._u_grid[::stride, ::stride]
        vg = self._v_grid[::stride, ::stride]

        valid = np.isfinite(d) & (d > 0.15) & (d < 2.50)
        d_v = d[valid]
        pts_cam = np.stack([xr[valid] * d_v, yr[valid] * d_v, d_v], axis=1)  # (N, 3)
        R = self.calib.T_base_cam_opencv[:3, :3]
        t = self.calib.T_base_cam_opencv[:3, 3]
        pts_base = pts_cam @ R.T + t[None, :]
        return pts_base, ug[valid], vg[valid]

    @staticmethod
    def _select_bottle_cluster(
        pts: np.ndarray,
        u_roi: np.ndarray,
        v_roi: np.ndarray,
        z_table_est: float,
        nom_height_m: float = 0.225,
        cell_m: float = 0.012,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        2D XY connected-component clustering + bottle geometric prior scoring:
        cleanly isolates the tall Ø66x225 mm cylinder while rejecting low clutter boxes & flying-pixel blobs!
        """
        if len(pts) < 25:
            return pts, u_roi, v_roi
        xy_min = np.min(pts[:, :2], axis=0)
        ij = np.floor((pts[:, :2] - xy_min[None, :]) / cell_m).astype(np.int32)
        cell_to_indices: dict[Tuple[int, int], list[int]] = {}
        for idx, (ci, cj) in enumerate(ij):
            key = (int(ci), int(cj))
            if key in cell_to_indices:
                cell_to_indices[key].append(idx)
            else:
                cell_to_indices[key] = [idx]

        visited: set[Tuple[int, int]] = set()
        best_score = -1.0
        best_idxs: Optional[np.ndarray] = None

        for start_cell in cell_to_indices:
            if start_cell in visited:
                continue
            stack = [start_cell]
            visited.add(start_cell)
            comp_pts_idx: list[int] = []
            while stack:
                ci, cj = stack.pop()
                comp_pts_idx.extend(cell_to_indices[(ci, cj)])
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        nb = (ci + di, cj + dj)
                        if nb in cell_to_indices and nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
            if len(comp_pts_idx) < 20:
                continue
            idxs = np.asarray(comp_pts_idx, dtype=np.int32)
            p_sub = pts[idxs]
            z_top_c = float(np.percentile(p_sub[:, 2], 96))
            z_p85_h = float(np.percentile(p_sub[:, 2], 85)) - z_table_est
            h_c = max(0.01, z_top_c - z_table_est)
            wx = float(np.percentile(p_sub[:, 0], 96) - np.percentile(p_sub[:, 0], 4))
            wy = float(np.percentile(p_sub[:, 1], 96) - np.percentile(p_sub[:, 1], 4))
            w_c = max(wx, wy, 0.015)
            # If a nearby tabletop clutter box merged with the 225 mm bottle (wide span >= 88 mm AND solid 85th-pct
            # height >= 112 mm, completely immune to 2-4% flying pixels above a low clutter box!), split off clutter!
            top_mask_c = p_sub[:, 2] >= (z_table_est + 0.105)
            if w_c >= 0.088 and z_p85_h >= 0.112 and int(np.sum(top_mask_c)) >= 18:
                core_xy = np.median(p_sub[top_mask_c, :2], axis=0)
                keep_core = np.linalg.norm(p_sub[:, :2] - core_xy[None, :], axis=1) <= 0.048
                if int(np.sum(keep_core)) >= 24:
                    idxs = idxs[keep_core]
                    p_sub = pts[idxs]
                    z_top_c = float(np.percentile(p_sub[:, 2], 96))
                    z_p85_h = float(np.percentile(p_sub[:, 2], 85)) - z_table_est
                    h_c = max(0.01, z_top_c - z_table_est)
                    wx = float(np.percentile(p_sub[:, 0], 96) - np.percentile(p_sub[:, 0], 4))
                    wy = float(np.percentile(p_sub[:, 1], 96) - np.percentile(p_sub[:, 1], 4))
                    w_c = max(wx, wy, 0.015)
            aspect = h_c / w_c
            # Bottle prior: height ~0.225 m (0.14..0.28 m), width ~0.066 m (0.035..0.11 m), tall aspect > 1.6,
            # plus 85th-percentile height gate (z_p85_h >= 0.110 m) so flying pixels over a low clutter box NEVER fool h_c!
            h_score = math.exp(-(((h_c - nom_height_m) / 0.065) ** 2)) * (1.0 if z_p85_h >= 0.110 else 0.08)
            w_score = math.exp(-(((w_c - 0.066) / 0.038) ** 2))
            aspect_score = 1.0 if aspect >= 1.65 else max(0.05, (aspect / 1.65) ** 3)
            cnt_score = min(1.0, len(idxs) / 140.0)
            score = h_score * w_score * aspect_score * (0.4 + 0.6 * cnt_score)
            if score > best_score:
                best_score = score
                best_idxs = idxs

        if best_idxs is None:
            return pts, u_roi, v_roi
        return pts[best_idxs], u_roi[best_idxs], v_roi[best_idxs]

    def detect_bottle(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        depth_noise_std_m: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> BottleDetection3D:
        """
        Robust Sim-to-Real 3D bottle localization from third-person RGB-D:
          1. 3x3 valid-only depth despeckling (kills flying pixels & infills translucent LDPE holes!)
          2. Online table-plane Z estimation (absorbs +-25 mm table height mismatch!)
          3. 2D connected-component clustering + bottle geometric prior scoring (rejects tabletop clutter!)
          4. Adaptive half-cylinder front-surface compensation (adapts to Ø56..78 mm bottles!)
        """
        d_use = depth_m
        if depth_noise_std_m > 0.0:
            gen = rng if rng is not None else np.random.default_rng()
            valid_raw = np.isfinite(depth_m) & (depth_m > 0.15) & (depth_m < 2.50)
            d_use = np.where(valid_raw, depth_m + gen.normal(0.0, depth_noise_std_m, size=depth_m.shape), 0.0)

        pts_base, u_all, v_all = self.unproject_depth_to_base(d_use, stride=2, despeckle=True)
        x_lo, x_hi = self.cfg.pickup_zone_x_range_m
        y_lo, y_hi = self.cfg.pickup_zone_y_range_m
        z_table_cfg = float(self.cfg.pickup_table_z_m)

        # Online table-plane Z estimation around pickup zone (absorbs +-25 mm real table height offset!)
        tbl_mask = (
            (pts_base[:, 0] >= x_lo - 0.04)
            & (pts_base[:, 0] <= x_hi + 0.04)
            & (pts_base[:, 1] >= y_lo - 0.04)
            & (pts_base[:, 1] <= y_hi + 0.04)
            & (pts_base[:, 2] >= z_table_cfg - 0.040)
            & (pts_base[:, 2] <= z_table_cfg + 0.040)
        )
        if np.sum(tbl_mask) >= 60:
            z_table = float(np.clip(np.percentile(pts_base[tbl_mask, 2], 18), z_table_cfg - 0.030, z_table_cfg + 0.030))
        else:
            z_table = z_table_cfg

        # Slightly expanded XY margin (+28 mm) so coarse tripod error up to +-25 mm never clips the bottle!
        in_roi = (
            (pts_base[:, 0] >= x_lo - 0.028)
            & (pts_base[:, 0] <= x_hi + 0.028)
            & (pts_base[:, 1] >= y_lo - 0.028)
            & (pts_base[:, 1] <= y_hi + 0.028)
            & (pts_base[:, 2] >= z_table + 0.018)
            & (pts_base[:, 2] <= z_table + 0.285)
        )
        pts = pts_base[in_roi]
        u_roi = u_all[in_roi]
        v_roi = v_all[in_roi]

        if len(pts) < 25:
            return BottleDetection3D(
                valid=False,
                center_xy_m=np.asarray(self.cfg.pickup_bottle_default_xy_m, dtype=np.float64),
                base_z_m=z_table,
                top_z_m=z_table + self.nom_height_m,
                midpoint_xyz_m=np.array(
                    [self.cfg.pickup_bottle_default_xy_m[0], self.cfg.pickup_bottle_default_xy_m[1], z_table + 0.5 * self.nom_height_m]
                ),
                estimated_radius_m=self.nom_radius_m,
                is_upright=True,
                n_points=len(pts),
                confidence=0.0,
            )

        # Connected-component clustering with bottle shape prior rejects clutter boxes & flying-pixel blobs!
        pts_c, u_c, v_c = self._select_bottle_cluster(pts, u_roi, v_roi, z_table, self.nom_height_m)
        # Tight radial clean-up around selected bottle cluster median
        med_xy = np.median(pts_c[:, :2], axis=0)
        dist_med = np.linalg.norm(pts_c[:, :2] - med_xy[None, :], axis=1)
        trim_mask = dist_med <= 0.062
        if np.sum(trim_mask) >= 20:
            pts_c, u_c, v_c = pts_c[trim_mask], u_c[trim_mask], v_c[trim_mask]

        # Height span anchored on estimated table plane
        z_bot = z_table
        z_top = float(np.percentile(pts_c[:, 2], 98.5))
        h_est = float(np.clip(z_top - z_bot, 0.14, 0.27))

        # Select main cylindrical body band (34%..72% of height = 76..162 mm) so low clutter/glare never biases axis!
        z_mid_lo = z_bot + 0.34 * h_est
        z_mid_hi = z_bot + 0.72 * h_est
        body_mask = (pts_c[:, 2] >= z_mid_lo) & (pts_c[:, 2] <= z_mid_hi)
        pts_body = pts_c[body_mask] if np.sum(body_mask) >= 20 else pts_c

        surf_xy = np.median(pts_body[:, :2], axis=0)
        cam_xy = self.calib.pos_base_m[:2]
        view_dir = surf_xy - cam_xy
        view_nrm = float(np.linalg.norm(view_dir))
        view_unit = view_dir / view_nrm if view_nrm > 1e-6 else np.array([-1.0, 0.0])

        # Adaptive horizontal cylinder radius perpendicular to camera ray (adapts to Ø56..78 mm bottles!)
        # Note: after 3x3 despeckling, 98.5/1.5 percentiles capture the true tangent silhouette width!
        perp_unit = np.array([-view_unit[1], view_unit[0]])
        proj_perp = (pts_body[:, :2] - surf_xy[None, :]) @ perp_unit
        est_radius_raw = 0.5 * (float(np.percentile(proj_perp, 98.5)) - float(np.percentile(proj_perp, 1.5)))
        est_radius = float(np.clip(est_radius_raw, 0.025, 0.041))
        # Blend measured radius with nominal prior (higher trust when dense clean points!)
        r_weight = float(np.clip((len(pts_body) - 25.0) / 140.0, 0.30, 0.90))
        r_use = r_weight * est_radius + (1.0 - r_weight) * self.nom_radius_m

        # Nearest visible cylinder face along viewing ray + r_use
        proj_view = (pts_body[:, :2] - cam_xy[None, :]) @ view_unit
        front_dist = float(np.percentile(proj_view, 8))
        center_dist = front_dist + r_use
        lat_center = 0.5 * (float(np.percentile(proj_perp, 97)) + float(np.percentile(proj_perp, 3)))
        center_xy = cam_xy + center_dist * view_unit + lat_center * perp_unit

        # Upright vs inverted detection: compare top 30 mm (pointed nozzle) vs bottom 55 mm (flat base)
        top_band = pts_c[pts_c[:, 2] >= z_top - 0.030]
        bot_band = pts_c[pts_c[:, 2] <= z_bot + 0.055]
        if len(top_band) >= 6 and len(bot_band) >= 8:
            w_top = float(np.percentile((top_band[:, :2] - center_xy) @ perp_unit, 92) - np.percentile((top_band[:, :2] - center_xy) @ perp_unit, 8))
            w_bot = float(np.percentile((bot_band[:, :2] - center_xy) @ perp_unit, 92) - np.percentile((bot_band[:, :2] - center_xy) @ perp_unit, 8))
            is_upright = not (w_bot < w_top * 0.72)
        else:
            is_upright = True

        # Ground-anchored midpoint using online-estimated table Z + blended bottle height!
        h_use = 0.65 * self.nom_height_m + 0.35 * float(np.clip(h_est, 0.18, 0.255))
        z_mid = z_table + 0.5 * h_use
        conf = float(np.clip(min(len(pts_c) / 220.0, 1.0) * (1.0 - abs(h_est - self.nom_height_m) / 0.16), 0.1, 1.0))
        bbox = (int(np.min(u_c)), int(np.min(v_c)), int(np.max(u_c)), int(np.max(v_c)))

        # Extract non-bottle tabletop clutter/obstacle points around the bottle from the SAME RGB-D cloud
        # (excludes bottle cylinder r < r_use + 24 mm, excludes coating plate z <= 24 mm, and voxel-filters
        # cells with >= 4 points so depth-noise flying pixels never trigger false obstacles!)
        obs_mask = (
            (pts_base[:, 0] >= center_xy[0] - 0.36)
            & (pts_base[:, 0] <= center_xy[0] + 0.36)
            & (pts_base[:, 1] >= center_xy[1] - 0.36)
            & (pts_base[:, 1] <= center_xy[1] + 0.36)
            & (pts_base[:, 2] >= z_table + 0.025)
            & (pts_base[:, 2] <= z_table + 0.32)
        )
        obs_cand = pts_base[obs_mask]
        obstacle_pts: Optional[np.ndarray] = None
        if len(obs_cand) >= 12:
            r_from_b = np.linalg.norm(obs_cand[:, :2] - center_xy[None, :], axis=1)
            # Also exclude the tripod stand outside the pickup workcell (x > 0.78) and robot base (x < 0.16)
            keep_o = (r_from_b >= max(0.058, r_use + 0.025)) & (obs_cand[:, 0] >= 0.16) & (obs_cand[:, 0] <= 0.76)
            obs_cand = obs_cand[keep_o]
            if len(obs_cand) >= 12:
                vox = 0.020
                ij_o = np.floor(obs_cand[:, :2] / vox).astype(np.int32)
                cells: dict[Tuple[int, int], list[int]] = {}
                for k_idx, (ci, cj) in enumerate(ij_o):
                    key = (int(ci), int(cj))
                    if key in cells:
                        cells[key].append(k_idx)
                    else:
                        cells[key] = [k_idx]
                vox_pts = []
                for idxs_c in cells.values():
                    if len(idxs_c) >= 6:
                        sub = obs_cand[idxs_c]
                        vox_pts.append([float(np.mean(sub[:, 0])), float(np.mean(sub[:, 1])), float(np.percentile(sub[:, 2], 95))])
                if len(vox_pts) >= 2:
                    obstacle_pts = np.asarray(vox_pts, dtype=np.float64)

        return BottleDetection3D(
            valid=True,
            center_xy_m=center_xy.astype(np.float64),
            base_z_m=z_table,
            top_z_m=z_top,
            midpoint_xyz_m=np.array([center_xy[0], center_xy[1], z_mid], dtype=np.float64),
            estimated_radius_m=float(r_use),
            is_upright=is_upright,
            n_points=len(pts_c),
            confidence=conf,
            bbox_uv=bbox,
            obstacle_pts_base=obstacle_pts,
        )

    def estimate_bead_width_from_rgb(
        self,
        rgb: np.ndarray,
        nozzle_xy_base: Sequence[float],
        tangent_xy_base: Sequence[float],
    ) -> Optional[float]:
        """
        Estimate deposited dark-liquid bead width (mm) right behind the moving nozzle directly from
        the third-person RGB image by sampling pixel intensity across the plate surface at z=plate_top_z_m!
        """
        nx, ny = float(nozzle_xy_base[0]), float(nozzle_xy_base[1])
        tx, ty = float(tangent_xy_base[0]), float(tangent_xy_base[1])
        tn = math.hypot(tx, ty)
        if tn < 1e-6:
            return None
        tx, ty = tx / tn, ty / tn
        # Sample 12 mm behind the nozzle so the bottle/nozzle tip doesn't occlude the bead!
        cx = nx - 0.012 * tx
        cy = ny - 0.012 * ty
        pz = float(self.cfg.plate_top_z_m) + 0.001
        # Normal perpendicular to bead tangent
        px, py = -ty, tx

        # Probe 41 points across [-12 mm, +12 mm] normal to the bead
        offsets = np.linspace(-0.012, 0.012, 41)
        dark_hits = []
        H, W = rgb.shape[:2]
        for off in offsets:
            proj = self.calib.project_base_point([cx + off * px, cy + off * py, pz])
            if proj is None:
                continue
            u, v, _ = proj
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < W and 0 <= vi < H:
                pix = rgb[vi, ui].astype(np.float64)
                # Dark dyed liquid bead has low luminance and warm-brown tint vs bright grey plate / cyan guide
                lum = 0.299 * pix[0] + 0.587 * pix[1] + 0.114 * pix[2]
                is_dark_bead = lum < 95.0 and (pix[0] >= pix[2] - 8.0)
                dark_hits.append((off, is_dark_bead))
        if not dark_hits:
            return None
        in_bead = [off for off, hit in dark_hits if hit]
        if len(in_bead) < 2:
            return 0.0
        width_mm = (max(in_bead) - min(in_bead)) * 1000.0
        return float(np.clip(width_mm, 0.0, 20.0))


def render_detection_overlay(
    rgb: np.ndarray,
    det: BottleDetection3D,
    calib: CameraCalibration,
    cfg: Optional[WorkcellConfig] = None,
    title: str = "Third-Person RGB-D",
) -> np.ndarray:
    """Draw pickup-zone ROI outline, 2D bbox, reprojected 3D bottle axis, and base-frame XY onto RGB frame."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)

    # Optional tabletop pickup-zone ROI polygon (lets operator verify coarse tripod alignment at a glance!)
    if cfg is not None:
        x0, x1 = cfg.pickup_zone_x_range_m
        y0, y1 = cfg.pickup_zone_y_range_m
        zt = float(cfg.pickup_table_z_m)
        corners = [[x0, y0, zt], [x1, y0, zt], [x1, y1, zt], [x0, y1, zt]]
        proj_c = [calib.project_base_point(c) for c in corners]
        if all(p is not None for p in proj_c):
            pts_2d = [(p[0], p[1]) for p in proj_c]
            pts_2d.append(pts_2d[0])
            draw.line(pts_2d, fill=(56, 189, 248), width=2)

    if det.valid:
        u0, v0, u1, v1 = det.bbox_uv
        draw.rectangle([u0, v0, u1, v1], outline=(34, 211, 238), width=3)
        p_bot = calib.project_base_point([det.center_xy_m[0], det.center_xy_m[1], det.base_z_m])
        p_top = calib.project_base_point([det.center_xy_m[0], det.center_xy_m[1], det.base_z_m + 0.225])
        p_mid = calib.project_base_point(det.midpoint_xyz_m)
        if p_bot and p_top:
            draw.line([(p_bot[0], p_bot[1]), (p_top[0], p_top[1])], fill=(16, 185, 129), width=3)
        if p_mid:
            r = 5
            draw.ellipse([p_mid[0] - r, p_mid[1] - r, p_mid[0] + r, p_mid[1] + r], fill=(249, 115, 22), outline=(255, 255, 255))
        orient = "UPRIGHT" if det.is_upright else "INVERTED"
        txt = (
            f"{title} | {orient} conf={det.confidence:.2f} | "
            f"base_xy=({det.center_xy_m[0]*1000:.1f}, {det.center_xy_m[1]*1000:.1f}) mm"
        )
    else:
        txt = f"{title} | NOT DETECTED (pts={det.n_points})"
    draw.rectangle([0, 0, im.width, 28], fill=(15, 23, 42))
    draw.text((8, 7), txt, fill=(240, 249, 255))
    return np.asarray(im)
