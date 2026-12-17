#!/usr/bin/env python3
"""
Offline Quantitative Bead Evaluator for Real FR3 + RH5DG2 Workcell Recordings.

Given a live recording MP4 (and optional matching NPZ telemetry), automatically:
  1. Extracts an empty-paper background frame (before coating) and a clean post-retreat frame
     (after the arm leaves the coating sheet).
  2. Projects the 3D calibrated tabletop plane (`z = plate_top_z_m`) using `workcell_config.json`
     extrinsics (auto-matching live D455 intrinsics to the yellow HUD L-path when needed).
  3. Segments the real dispensed fluid bead via shadow-invariant background + chromaticity contrast.
  4. Quantifies:
       - Path placement offset (dX, dY mm) vs planned L-corner trajectory
       - Arc-length width profile (Leg 1, 90-deg Corner, Leg 2)
       - Mean width, Std, Width MAE vs target, ±20% Pass Rate, Continuity (%)
       - Corner Overshoot Ratio (w_corner / w_straight), End-zone width / drool excess
       - Closed-loop telemetry stats (squeeze saturation %, corner squeeze drop, live camW updates)
  5. Saves a publication-ready diagnostic overlay PNG (cropped bead + width profile plot).

Usage:
  ./.venv/bin/python scripts/evaluate_real_bead.py \
      --video recordings/real_bottle_run_YYYYMMDD_HHMMSS.mp4 \
      --save-overlay recordings/eval_run.png
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_SIM_DIR = REPO_ROOT / "bottle_squeeze_research" / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

from bottle_squeeze_research.fr3_sim2real.config import DEFAULT_WORKCELL_CONFIG, WorkcellConfig
from bottle_squeeze_research.fr3_sim2real.third_person_perception import get_third_person_calibration
from controllers import LCornerTrajectory


def _extract_frame(video_path: Path, time_s: float) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{max(0.0, float(time_s)):.3f}",
                "-i", str(video_path),
                "-frames:v", "1",
                str(tmp_png),
            ],
            check=True,
        )
        return np.asarray(Image.open(tmp_png).convert("RGB"), dtype=np.uint8)
    finally:
        if tmp_png.exists():
            tmp_png.unlink()


def _video_duration_s(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _match_hud_intrinsics(
    img: np.ndarray,
    T_base_cam: np.ndarray,
    traj: LCornerTrajectory,
    origin_xy: np.ndarray,
    plate_z: float,
    fallback_fovy_deg: float = 58.0,
) -> Tuple[float, float, float, float, float]:
    """Match live 16:9 D455 intrinsics at video resolution using the yellow HUD L-path drawn on the frame."""
    H, W = img.shape[:2]
    T_cb = np.linalg.inv(T_base_cam)

    def proj(p3, fx, cx, cy):
        pc = T_cb @ np.array([p3[0], p3[1], p3[2], 1.0], dtype=np.float64)
        return fx * pc[0] / pc[2] + cx, fx * pc[1] / pc[2] + cy

    # Fallback theoretical intrinsics from fovy
    fy0 = 0.5 * H / math.tan(0.5 * math.radians(fallback_fovy_deg))
    cx0, cy0 = 0.5 * (W - 1), 0.5 * (H - 1)

    # Project nominal L-path bounds to build a tight search box for the yellow HUD line
    pts_w = [
        [float(origin_xy[0] + traj.sample_by_arc(s).xy[0]),
         float(origin_xy[1] + traj.sample_by_arc(s).xy[1]),
         plate_z]
        for s in np.linspace(0.0, traj.total_len, 25)
    ]
    uv0 = np.array([proj(p, fy0, cx0, cy0) for p in pts_w])
    u_lo = max(0, int(np.min(uv0[:, 0])) - 60)
    u_hi = min(W, int(np.max(uv0[:, 0])) + 60)
    v_lo = max(36, int(np.min(uv0[:, 1])) - 60)
    v_hi = min(H, int(np.max(uv0[:, 1])) + 60)

    sub = img[v_lo:v_hi, u_lo:u_hi]
    yel = (
        (sub[:, :, 0].astype(int) - sub[:, :, 2].astype(int) > 55)
        & (sub[:, :, 1].astype(int) - sub[:, :, 2].astype(int) > 40)
        & (sub[:, :, 0] > 180)
    )
    yy, yx = np.where(yel)
    if len(yy) < 25:
        return fy0, fy0, cx0, cy0, float("nan")
    yu = yx + u_lo
    yv = yy + v_lo
    target_box = (float(yu.min()), float(yu.max()), float(yv.min()), float(yv.max()))

    best_err = 1e9
    best_k = (fy0, fy0, cx0, cy0)
    for fx in np.linspace(fy0 * 0.90, fy0 * 1.12, 45):
        for cx in np.linspace(cx0 - 20.0, cx0 + 20.0, 21):
            for cy in np.linspace(cy0 - 16.0, cy0 + 20.0, 19):
                uvs = np.array([proj(p, fx, cx, cy) for p in (pts_w[0], pts_w[12], pts_w[-1])])
                err = (
                    abs(float(uvs[:, 0].min()) - target_box[0])
                    + abs(float(uvs[:, 0].max()) - target_box[1])
                    + abs(float(uvs[:, 1].min()) - target_box[2])
                    + abs(float(uvs[:, 1].max()) - target_box[3])
                )
                if err < best_err:
                    best_err = err
                    best_k = (float(fx), float(fx), float(cx), float(cy))
    return best_k[0], best_k[1], best_k[2], best_k[3], float(best_err)


def _select_eval_times(video_path: Path, npz_path: Optional[Path]) -> Tuple[float, float]:
    """Choose clean empty-plate background timestamp and post-coating evaluation timestamp."""
    dur = _video_duration_s(video_path)
    t_bg = min(4.0, max(0.5, 0.05 * dur))
    t_eval = max(0.5, dur - 0.5)
    if npz_path is not None and npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        t = d["t"]
        ph = d["phase"]
        # Pick clean frame during SCAN_DETECT or early MOVE_PREGRASP (arm clear of center paper!)
        scan_idx = np.where(ph == "SCAN_DETECT")[0]
        if len(scan_idx) > 0:
            t_bg = float(t[scan_idx[0]])
        # Pick clean frame during RETURN_FLIP or DONE (arm well clear of center coating sheet!)
        ret_idx = np.where((ph == "RETURN_FLIP") | (ph == "RETURN_PLACE") | (ph == "DONE"))[0]
        if len(ret_idx) > 0:
            t_eval = float(min(dur - 0.3, t[ret_idx[-1]]))
    return t_bg, t_eval


def evaluate_recording(
    video_path: Path,
    npz_path: Optional[Path],
    cfg: WorkcellConfig,
    path_origin_xy_override: Optional[Tuple[float, float]] = None,
    path_yaw_deg_override: Optional[float] = None,
    bg_time_s: Optional[float] = None,
    eval_time_s: Optional[float] = None,
    save_overlay: Optional[Path] = None,
) -> Dict[str, object]:
    auto_bg, auto_eval = _select_eval_times(video_path, npz_path)
    t_bg = auto_bg if bg_time_s is None else float(bg_time_s)
    t_eval = auto_eval if eval_time_s is None else float(eval_time_s)

    img_bg = _extract_frame(video_path, t_bg)
    img_ev = _extract_frame(video_path, t_eval)
    H, W = img_ev.shape[:2]

    origin_xy = np.asarray(
        cfg.path_origin_xy_m if path_origin_xy_override is None else path_origin_xy_override,
        dtype=np.float64,
    )
    yaw_deg = float(getattr(cfg, "path_yaw_deg", 0.0) if path_yaw_deg_override is None else path_yaw_deg_override)
    traj = LCornerTrajectory(
        l1=cfg.l_leg1_m,
        radius=cfg.l_radius_m,
        l2=cfg.l_leg2_m,
        v_straight=cfg.v_straight_m_s,
        v_corner=cfg.v_corner_m_s,
        yaw_rad=math.radians(yaw_deg),
    )

    calib = get_third_person_calibration(cfg)
    T_bc = calib.T_base_cam_opencv
    R_bc, t_bc = T_bc[:3, :3], T_bc[:3, 3]
    T_cb = np.linalg.inv(T_bc)
    pz = float(cfg.plate_top_z_m)

    fx, fy, cx, cy, hud_err = _match_hud_intrinsics(
        img_bg, T_bc, traj, origin_xy, pz, fallback_fovy_deg=float(cfg.third_person_cam_fovy_deg)
    )

    def world_to_pix(p3: np.ndarray) -> Tuple[float, float]:
        pc = T_cb @ np.array([p3[0], p3[1], p3[2], 1.0], dtype=np.float64)
        return float(fx * pc[0] / pc[2] + cx), float(fy * pc[1] / pc[2] + cy)

    def pix_to_table(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rx = (u - cx) / fx
        ry = (v - cy) / fy
        rays_c = np.stack([rx, ry, np.ones_like(rx)], axis=-1)
        rays_b = rays_c @ R_bc.T
        lam = (pz - t_bc[2]) / rays_b[..., 2]
        pts = t_bc[None, :] + lam[:, None] * rays_b
        return pts[:, 0], pts[:, 1]

    # Sample planned L-path points in world XY
    s_grid = np.linspace(0.0, traj.total_len, 160)
    plan_xy = np.array([origin_xy + traj.sample_by_arc(float(s)).xy for s in s_grid])
    plan_uv = np.array([world_to_pix(np.array([p[0], p[1], pz])) for p in plan_xy])

    # Search ROI: ±70 mm around planned L-path bounding box in world XY
    x_min, x_max = float(plan_xy[:, 0].min()) - 0.075, float(plan_xy[:, 0].max()) + 0.075
    y_min, y_max = float(plan_xy[:, 1].min()) - 0.075, float(plan_xy[:, 1].max()) + 0.075
    roi_corners_uv = np.array(
        [world_to_pix(np.array([x, y, pz])) for x in (x_min, x_max) for y in (y_min, y_max)]
    )
    u0 = max(0, int(np.floor(roi_corners_uv[:, 0].min())))
    u1 = min(W, int(np.ceil(roi_corners_uv[:, 0].max())))
    v0 = max(36, int(np.floor(roi_corners_uv[:, 1].min())))
    v1 = min(H, int(np.ceil(roi_corners_uv[:, 1].max())))

    # Shadow-invariant background + chromaticity segmentation (excludes HUD yellow/cyan overlay pixels!)
    cur_f = img_ev[v0:v1, u0:u1].astype(np.float64)
    bg_f = img_bg[v0:v1, u0:u1].astype(np.float64)
    # Mask out yellow HUD line & cyan pickup ROI lines drawn on both frames
    is_hud_cur = (
        ((cur_f[:, :, 0] - cur_f[:, :, 2] > 55) & (cur_f[:, :, 1] - cur_f[:, :, 2] > 40) & (cur_f[:, :, 0] > 180))
        | ((cur_f[:, :, 2] > 215) & (cur_f[:, :, 1] > 180) & (cur_f[:, :, 0] < 95))
    )
    is_hud_bg = (
        ((bg_f[:, :, 0] - bg_f[:, :, 2] > 55) & (bg_f[:, :, 1] - bg_f[:, :, 2] > 40) & (bg_f[:, :, 0] > 180))
        | ((bg_f[:, :, 2] > 215) & (bg_f[:, :, 1] > 180) & (bg_f[:, :, 0] < 95))
    )
    valid_bg = (~is_hud_cur) & (~is_hud_bg)

    # Normalize global exposure/shadow drift using paper median in ROI
    paper_mask = valid_bg & (bg_f[:, :, 0] > 140) & (bg_f[:, :, 1] > 140) & (bg_f[:, :, 2] > 140)
    if int(np.sum(paper_mask)) > 100:
        g_exp = np.median(cur_f[paper_mask], axis=0) / np.maximum(np.median(bg_f[paper_mask], axis=0), 15.0)
        g_exp = np.clip(g_exp, 0.65, 1.50)
    else:
        g_exp = np.ones(3, dtype=np.float64)
    bg_adj = bg_f * g_exp[None, None, :]
    d_rgb = np.linalg.norm(cur_f - bg_adj, axis=2)
    chr_cur = cur_f / (np.sum(cur_f, axis=2, keepdims=True) + 25.0)
    chr_bg = bg_f / (np.sum(bg_f, axis=2, keepdims=True) + 25.0)
    d_chr = 220.0 * np.linalg.norm(chr_cur - chr_bg, axis=2)
    score = np.maximum(d_rgb, d_chr)

    # Also ignore pixels outside physical tabletop ROI [x_min..x_max, y_min..y_max] or dark arm/robot shadows
    vv, uu = np.mgrid[v0:v1, u0:u1]
    wx, wy = pix_to_table(uu.ravel().astype(np.float64), vv.ravel().astype(np.float64))
    wx = wx.reshape(uu.shape)
    wy = wy.reshape(uu.shape)
    in_world = (wx >= x_min) & (wx <= x_max) & (wy >= y_min) & (wy <= y_max)
    # Reject dark robot body/arm & green desk edge (background paper MUST be bright neutral white in BOTH bg and ev!)
    on_paper_bg = (
        (bg_f[:, :, 0] > 145) & (bg_f[:, :, 1] > 145) & (bg_f[:, :, 2] > 145)
        & (np.max(bg_f, axis=2) - np.min(bg_f, axis=2) < 42)
    )
    # Exclude green tabletop border exposed if an A4 sheet shifted slightly between t_bg and t_eval!
    is_green_desk_ev = (
        (cur_f[:, :, 1] > cur_f[:, :, 0] + 15)
        & (cur_f[:, :, 1] > cur_f[:, :, 2] + 8)
        & (cur_f[:, :, 0] < 110)
    )
    # Exclude top/bottom green-desk boundary shadows (erode ONLY away from dark green tabletop, never inside paper!)
    from scipy import ndimage

    not_desk = (~is_green_desk_ev) & ((bg_f[:, :, 0] > 90) | (bg_f[:, :, 1] > 90) | (bg_f[:, :, 2] > 90))
    on_paper_inner = on_paper_bg & ndimage.binary_erosion(not_desk, iterations=7)
    # Exclude pickup bottle zone if bottle overlaps far left ROI
    out_pickup = wy >= (float(cfg.pickup_zone_y_range_m[1]) + 0.015)

    # Adaptive threshold from background quiet pixels (also sensitive to faint thin beads via chromaticity!)
    quiet = score[valid_bg & in_world & on_paper_inner & out_pickup]
    if len(quiet) > 50:
        med_q = float(np.median(quiet))
        mad_q = 1.4826 * float(np.median(np.abs(quiet - med_q)))
        thr = max(18.0, med_q + 3.8 * max(mad_q, 2.2))
    else:
        thr = 26.0
    # Require noticeable color shift OR strong intensity drop inside inner paper (rejects faint gray paper crease)
    raw_mask = valid_bg & in_world & on_paper_inner & out_pickup & (score > thr) & ((d_chr > 7.5) | (d_rgb > max(38.0, thr * 1.35)))

    # Keep connected components (>= 12 px); pick the primary bead component closest to planned L-path
    # with strong chromaticity, rejecting stray edge/tabletop artifacts far from the planned L-path!
    lbl, n_cc = ndimage.label(raw_mask)
    bead_mask = np.zeros_like(raw_mask, dtype=bool)
    if n_cc > 0:
        comp_info = []
        for cid in range(1, n_cc + 1):
            cm = lbl == cid
            sz = int(np.sum(cm))
            if sz < 12:
                continue
            cy_i, cx_i = np.where(cm)
            c_pts = np.stack([wx[cy_i, cx_i], wy[cy_i, cx_i]], axis=1)
            sub_c = c_pts[:: max(1, len(c_pts) // 80)]
            d_plan = float(np.median(np.sqrt(np.min(np.sum((sub_c[:, None, :] - plan_xy[None, :, :]) ** 2, axis=2), axis=1))))
            mean_chr = float(np.mean(d_chr[cm]))
            if d_plan > 0.045 and mean_chr < 22.0:
                continue
            rank = sz * (1.0 + mean_chr / 12.0) / (1.0 + (d_plan / 0.028) ** 2)
            comp_info.append((rank, cid, sz, mean_chr, d_plan))
        comp_info.sort(reverse=True)
        if comp_info:
            top_cid = comp_info[0][1]
            top_chr = comp_info[0][3]
            bead_mask |= (lbl == top_cid)
            for _, cid, sz, m_chr, d_plan in comp_info[1:]:
                if m_chr >= max(8.5, 0.28 * top_chr) and d_plan <= 0.045:
                    bead_mask |= (lbl == cid)
        # Bridge ONLY 1-2 px yellow HUD line pixels strictly bracketed on BOTH opposite sides by bead pixels
        # (heals crossing lines cleanly with ZERO outward width inflation along parallel HUD segments!)
        bm = bead_mask
        def _bracketed(m: np.ndarray, k: int) -> np.ndarray:
            v_ok = np.zeros_like(m)
            h_ok = np.zeros_like(m)
            d1_ok = np.zeros_like(m)
            d2_ok = np.zeros_like(m)
            if m.shape[0] > 2 * k:
                v_ok[k:-k, :] = m[:-2 * k, :] & m[2 * k :, :]
            if m.shape[1] > 2 * k:
                h_ok[:, k:-k] = m[:, :-2 * k] & m[:, 2 * k :]
            if m.shape[0] > 2 * k and m.shape[1] > 2 * k:
                d1_ok[k:-k, k:-k] = m[:-2 * k, :-2 * k] & m[2 * k :, 2 * k :]
                d2_ok[k:-k, k:-k] = m[:-2 * k, 2 * k :] & m[2 * k :, :-2 * k]
            return v_ok | h_ok | d1_ok | d2_ok

        hud_bridge = is_hud_cur & (_bracketed(bm, 1) | _bracketed(bm, 2) | _bracketed(bm, 3) | _bracketed(bm, 4))
        bead_mask = bm | hud_bridge

    by, bx = np.where(bead_mask)
    if len(by) < 20:
        return {
            "valid": False,
            "reason": f"No dispensed bead segmented in ROI (pixels={len(by)}, thr={thr:.1f})",
            "t_bg_s": t_bg,
            "t_eval_s": t_eval,
        }

    # Estimate rigid 2D translation (dx, dy) between real bead pixels and planned L-path
    pts_xy = np.stack([wx[by, bx], wy[by, bx]], axis=1)  # (N, 2)
    # Coarse-to-fine grid search minimizing median distance from bead pixels to shifted L-path
    best_d = 1e9
    best_off = np.zeros(2, dtype=np.float64)
    # Coarse step 4 mm in [-65, +65] mm
    for ox_s in np.linspace(-0.065, 0.065, 33):
        for oy_s in np.linspace(-0.065, 0.065, 33):
            shifted = plan_xy + np.array([ox_s, oy_s])
            # Subsample pts_xy for speed
            sub_p = pts_xy[:: max(1, len(pts_xy) // 180)]
            d2 = np.min(np.sum((sub_p[:, None, :] - shifted[None, :, :]) ** 2, axis=2), axis=1)
            cost = float(np.mean(d2))
            if cost < best_d:
                best_d = cost
                best_off = np.array([ox_s, oy_s])
    # Fine step 1 mm around coarse minimum
    ox0, oy0 = best_off
    for ox_s in np.linspace(ox0 - 0.006, ox0 + 0.006, 13):
        for oy_s in np.linspace(oy0 - 0.006, oy0 + 0.006, 13):
            shifted = plan_xy + np.array([ox_s, oy_s])
            d2 = np.min(np.sum((pts_xy[:, None, :] - shifted[None, :, :]) ** 2, axis=2), axis=1)
            cost = float(np.mean(d2))
            if cost < best_d:
                best_d = cost
                best_off = np.array([ox_s, oy_s])

    # Cross-section width profiling along the fitted L-centerline every 2 mm!
    s_prof = np.arange(0.0, traj.total_len + 1e-6, 0.002)
    w_prof = np.zeros(len(s_prof), dtype=np.float64)
    k_prof = np.zeros(len(s_prof), dtype=np.float64)
    fitted_xy = []
    for k, s in enumerate(s_prof):
        ps = traj.sample_by_arc(float(s))
        c_xy = origin_xy + ps.xy + best_off
        fitted_xy.append(c_xy)
        k_prof[k] = float(ps.curvature)
        tx, ty = float(ps.tangent[0]), float(ps.tangent[1])
        px, py = -ty, tx
        # Project bead points within ±2.5 mm longitudinally of this cross-section
        rel = pts_xy - c_xy[None, :]
        along = rel[:, 0] * tx + rel[:, 1] * ty
        across = rel[:, 0] * px + rel[:, 1] * py
        in_slice = (np.abs(along) <= 0.0025) & (np.abs(across) <= 0.015)
        if int(np.sum(in_slice)) >= 3:
            ac = np.sort(across[in_slice])
            # Extract contiguous cluster nearest the centerline (gap > 3.0 mm breaks off stray specks)
            splits = np.where(np.diff(ac) > 0.0030)[0] + 1
            clusters = np.split(ac, splits)
            best_cl = min(clusters, key=lambda cl: abs(float(np.median(cl))))
            if len(best_cl) >= 2 and abs(float(np.median(best_cl))) <= 0.009:
                span_m = float(best_cl[-1] - best_cl[0]) + 0.0012
                w_prof[k] = float(np.clip(span_m * 1000.0, 0.0, 22.0))
            else:
                w_prof[k] = 0.0
        else:
            w_prof[k] = 0.0
    fitted_xy = np.asarray(fitted_xy)

    target_w = float(cfg.target_bead_width_mm)
    active = w_prof > 1.0
    active_w = w_prof[active]
    leg1_mask = (s_prof <= traj.l1 - 0.004) & active
    corner_mask = (s_prof >= traj.l1 - 0.004) & (s_prof <= traj.l1 + traj.l_arc + 0.004) & active
    leg2_mask = (s_prof >= traj.l1 + traj.l_arc + 0.004) & active
    straight_mask = leg1_mask | leg2_mask

    mean_w = float(np.mean(active_w)) if len(active_w) else 0.0
    std_w = float(np.std(active_w)) if len(active_w) else 0.0
    mae_w = float(np.mean(np.abs(active_w - target_w))) if len(active_w) else 0.0
    full_mae_w = float(np.mean(np.abs(w_prof - target_w)))
    pass20 = float(np.mean(np.abs(active_w - target_w) <= 0.20 * target_w) * 100.0) if len(active_w) else 0.0
    full_pass20 = float(np.mean(np.abs(w_prof - target_w) <= 0.20 * target_w) * 100.0)
    w_leg1 = float(np.mean(w_prof[leg1_mask])) if np.any(leg1_mask) else 0.0
    w_corner = float(np.mean(w_prof[corner_mask])) if np.any(corner_mask) else 0.0
    w_leg2 = float(np.mean(w_prof[leg2_mask])) if np.any(leg2_mask) else 0.0
    w_straight = float(np.mean(w_prof[straight_mask])) if np.any(straight_mask) else 0.0
    corner_ratio = (w_corner / w_straight) if w_straight > 0.5 else float("nan")
    continuity_pct = float(np.mean(active) * 100.0)
    # Start onset arc-length (first s where bead appears)
    onset_s_mm = float(s_prof[np.argmax(active)] * 1000.0) if np.any(active) else float("nan")

    # End-tail drool check: bead pixels extending > 4 mm past s = total_len along end tangent
    ps_end = traj.sample_by_arc(traj.total_len)
    end_xy = origin_xy + ps_end.xy + best_off
    rel_end = pts_xy - end_xy[None, :]
    past_end = (rel_end[:, 0] * ps_end.tangent[0] + rel_end[:, 1] * ps_end.tangent[1]) > 0.004
    drool_px = int(np.sum(past_end))
    # Approximate mm^2 per pixel on tabletop
    mm2_per_px = (1.42 ** 2)
    drool_area_mm2 = float(drool_px * mm2_per_px)

    # Telemetry summary if NPZ exists
    telem: Dict[str, float] = {}
    if npz_path is not None and npz_path.exists():
        d = np.load(npz_path, allow_pickle=True)
        ph = d["phase"]
        cmask = ph == "COAT_ACTIVE"
        if np.any(cmask):
            sq = d["squeeze_level"][cmask]
            sa = d["s_arc_mm"][cmask]
            telem["sqz_mean"] = float(np.mean(sq))
            telem["sqz_max"] = float(np.max(sq))
            telem["sqz_sat_pct"] = float(np.mean(sq >= 1.44) * 100.0)
            c_m = (sa >= (traj.l1 * 1000.0 - 8.0)) & (sa <= ((traj.l1 + traj.l_arc) * 1000.0 + 4.0))
            st_m = (sa >= 20.0) & (sa < (traj.l1 * 1000.0 - 8.0))
            if np.any(c_m) and np.any(st_m):
                telem["corner_sqz_delta"] = float(np.min(sq[c_m]) - np.mean(sq[st_m]))
            telem["est_fill_pct"] = float(np.median(d["est_fill_ratio"][cmask]) * 100.0)
            telem["est_visc_end"] = float(d["est_viscosity_scale"][cmask][-1])
            if "camera_bead_width_mm" in d:
                cw = d["camera_bead_width_mm"][cmask]
                cw_valid = cw[np.isfinite(cw) & (cw > 0.8)]
                telem["cam_w_hits"] = int(len(cw_valid))
                telem["cam_w_median_mm"] = float(np.median(cw_valid)) if len(cw_valid) > 0 else 0.0

    result: Dict[str, object] = {
        "valid": True,
        "video": str(video_path),
        "t_bg_s": round(t_bg, 2),
        "t_eval_s": round(t_eval, 2),
        "hud_fit_err_px": round(hud_err, 2) if math.isfinite(hud_err) else None,
        "path_offset_mm": [round(float(best_off[0] * 1000.0), 1), round(float(best_off[1] * 1000.0), 1)],
        "path_offset_norm_mm": round(float(np.linalg.norm(best_off) * 1000.0), 1),
        "target_width_mm": target_w,
        "mean_width_mm": round(mean_w, 2),
        "std_width_mm": round(std_w, 2),
        "mae_width_mm": round(mae_w, 2),
        "full_path_mae_mm": round(full_mae_w, 2),
        "pass_20pct": round(pass20, 1),
        "full_path_pass_20pct": round(full_pass20, 1),
        "continuity_pct": round(continuity_pct, 1),
        "onset_s_mm": round(onset_s_mm, 1),
        "leg1_mean_mm": round(w_leg1, 2),
        "corner_mean_mm": round(w_corner, 2),
        "leg2_mean_mm": round(w_leg2, 2),
        "corner_overshoot_ratio": round(corner_ratio, 3) if math.isfinite(corner_ratio) else None,
        "end_drool_area_mm2": round(drool_area_mm2, 1),
        "s_profile_mm": [round(float(x), 1) for x in s_prof * 1000.0],
        "w_profile_mm": [round(float(x), 2) for x in w_prof],
        "telemetry": telem,
    }

    if save_overlay is not None:
        _save_diagnostic_overlay(
            save_overlay, img_ev, (u0, v0, u1, v1), bead_mask, plan_uv,
            np.array([world_to_pix(np.array([p[0], p[1], pz])) for p in fitted_xy]),
            s_prof * 1000.0, w_prof, target_w, traj, result,
        )

    return result


def _save_diagnostic_overlay(
    out_path: Path,
    img_ev: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    bead_mask: np.ndarray,
    plan_uv: np.ndarray,
    fit_uv: np.ndarray,
    s_mm: np.ndarray,
    w_mm: np.ndarray,
    target_w: float,
    traj: LCornerTrajectory,
    res: Dict[str, object],
) -> None:
    u0, v0, u1, v1 = roi_box
    crop = img_ev[v0:v1, u0:u1].copy()
    # Highlight segmented bead contour in bright green
    from scipy import ndimage

    edge = bead_mask ^ ndimage.binary_erosion(bead_mask)
    crop[edge] = [30, 240, 90]

    # Scale crop cleanly to height 360 px
    ch, cw = crop.shape[:2]
    scale = 360.0 / max(1, ch)
    nw, nh = max(240, int(round(cw * scale))), 360
    crop_im = Image.fromarray(crop).resize((nw, nh), Image.BILINEAR)
    cd = ImageDraw.Draw(crop_im)
    p_pts = [((u - u0) * scale, (v - v0) * scale) for u, v in plan_uv]
    f_pts = [((u - u0) * scale, (v - v0) * scale) for u, v in fit_uv]
    if len(p_pts) >= 2:
        cd.line(p_pts, fill=(255, 220, 40), width=2)
    if len(f_pts) >= 2:
        cd.line(f_pts, fill=(255, 60, 180), width=2)

    # Right panel: width profile plot (480 x 360)
    pw, ph = 480, 360
    canvas = Image.new("RGB", (nw + pw, ph + 54), (16, 20, 28))
    canvas.paste(crop_im, (0, 54))
    draw = ImageDraw.Draw(canvas)

    # Header banner
    off = res["path_offset_mm"]
    hdr1 = (
        f"Real Bead Eval | Mean={res['mean_width_mm']:.2f}mm (Target {target_w:.1f}mm) | "
        f"MAE={res['mae_width_mm']:.2f}mm | Std={res['std_width_mm']:.2f}mm | +-20%={res['pass_20pct']:.1f}%"
    )
    hdr2 = (
        f"Leg1={res['leg1_mean_mm']:.2f} Corner={res['corner_mean_mm']:.2f} Leg2={res['leg2_mean_mm']:.2f} "
        f"(Ratio={res['corner_overshoot_ratio']}) | Offset=({off[0]:+.1f},{off[1]:+.1f})mm | Drool={res['end_drool_area_mm2']:.0f}mm2"
    )
    draw.text((10, 8), hdr1, fill=(245, 250, 255))
    draw.text((10, 28), hdr2, fill=(165, 220, 255))

    # Plot axes
    px0, py0, px1, py1 = nw + 48, 80, nw + pw - 20, ph + 20
    draw.rectangle([px0, py0, px1, py1], fill=(24, 29, 40), outline=(90, 105, 130))
    s_max = float(traj.total_len * 1000.0)
    w_max = 16.0

    def pt_xy(sv, wv):
        x = px0 + (sv / max(1.0, s_max)) * (px1 - px0)
        y = py1 - (min(w_max, max(0.0, wv)) / w_max) * (py1 - py0)
        return (x, y)

    # Shaded 90-deg corner zone
    c0x = pt_xy(traj.l1 * 1000.0, 0)[0]
    c1x = pt_xy((traj.l1 + traj.l_arc) * 1000.0, 0)[0]
    draw.rectangle([c0x, py0 + 1, c1x, py1 - 1], fill=(42, 36, 56))
    # Shaded ±20% target band
    y_hi = pt_xy(0, target_w * 1.20)[1]
    y_lo = pt_xy(0, target_w * 0.80)[1]
    draw.rectangle([px0 + 1, y_hi, px1 - 1, y_lo], fill=(28, 56, 44))
    y_tgt = pt_xy(0, target_w)[1]
    draw.line([(px0, y_tgt), (px1, y_tgt)], fill=(80, 230, 130), width=1)

    # Measured width polyline
    poly = [pt_xy(float(sv), float(wv)) for sv, wv in zip(s_mm, w_mm)]
    if len(poly) >= 2:
        draw.line(poly, fill=(70, 200, 255), width=3)

    # Y ticks
    for wt in (0, 4, 8, 12, 16):
        yt = pt_xy(0, wt)[1]
        draw.text((px0 - 34, yt - 6), f"{wt:2d}mm", fill=(180, 195, 215))
    draw.text((c0x + 2, py0 + 4), "Corner", fill=(210, 170, 255))
    draw.text((px0 + 6, py1 + 6), "Arc length s (0 -> 171 mm) | Yellow=Plan Pink=Fit Green=Bead", fill=(185, 200, 220))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline quantitative bead evaluation from real workcell MP4 + NPZ.")
    ap.add_argument("--video", type=str, required=True, help="Recorded live MP4 video path")
    ap.add_argument("--npz", type=str, default=None, help="Optional matching telemetry NPZ (auto-detected if omitted)")
    ap.add_argument("--config", type=str, default=str(DEFAULT_WORKCELL_CONFIG))
    ap.add_argument("--origin-xy", type=float, nargs=2, default=None, help="Override path_origin_xy_m (for older runs)")
    ap.add_argument("--path-yaw-deg", type=float, default=None, help="Override path_yaw_deg (for older runs)")
    ap.add_argument("--bg-time", type=float, default=None, help="Background empty-paper frame time (s)")
    ap.add_argument("--eval-time", type=float, default=None, help="Post-coating evaluation frame time (s)")
    ap.add_argument("--save-overlay", type=str, default=None, help="Save diagnostic overlay PNG")
    ap.add_argument("--json-out", type=str, default=None, help="Save metrics JSON")
    args = ap.parse_args()

    vid = Path(args.video)
    npz = Path(args.npz) if args.npz else vid.with_suffix(".npz")
    if not npz.exists():
        npz = None
    cfg = WorkcellConfig.load(args.config)
    res = evaluate_recording(
        video_path=vid,
        npz_path=npz,
        cfg=cfg,
        path_origin_xy_override=tuple(args.origin_xy) if args.origin_xy else None,
        path_yaw_deg_override=args.path_yaw_deg,
        bg_time_s=args.bg_time,
        eval_time_s=args.eval_time,
        save_overlay=Path(args.save_overlay) if args.save_overlay else None,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json_out:
        out_j = Path(args.json_out)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if res.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
