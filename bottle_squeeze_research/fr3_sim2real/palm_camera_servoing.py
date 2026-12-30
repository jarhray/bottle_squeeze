"""
In-Palm Eye-in-Hand Camera Visual Servoing (IBVS) for PaXini DexH15 (GMH15-E).

Works identically on:
  1. Real PaXini DexH15 built-in UVC palm camera (`DexH15Camera`, `right_index_camera_link_0`, 640x480 @ 30 fps)
  2. MuJoCo simulated palm camera (`cam_dexh15_palm` mounted identically in `rh5dg2_mount`)

Why Eye-in-Hand Palm IBVS eliminates real-robot grasp pose drift:
  - Third-person RGB-D camera calibration (tripod extrinsic error, transparent bottle depth holes) easily
    introduces +-15..35 mm lateral/vertical error during open-loop approach, causing the bottle to hit
    finger sides/phalanges instead of the directional PX6AX-GEN3 fingertip pads.
  - During the terminal 15 cm -> 2 cm approach (`standoff_s` in [0.22, 1.05]), the built-in palm camera
    looks straight down the C-cavity bisector directly at the bottle silhouette: any lateral or vertical
    offset in the palm image is measured directly in the hand frame with ZERO third-person extrinsic drift!

Design constraints:
  - Pure NumPy (+ optional PIL for overlay rendering), < 1 ms per frame on CPU (>1000 Hz)
  - 100% fill-level & liquid-color invariant: tracks the symmetric vertical cylindrical silhouette walls
    and upper shoulder transition (NOT liquid color!).
  - Strict confidence gating: gracefully returns `valid=False` when occluded or ambiguous so it never
    drags the hand toward background clutter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class PalmBottleServoObservation:
    """Real-time eye-in-hand bottle alignment measurement from the DexH15 in-palm camera."""

    valid: bool = False
    confidence: float = 0.0
    u_center_norm: float = 0.5
    v_shoulder_norm: float = 0.35
    width_norm: float = 0.0
    u_ref_norm: float = 0.5
    v_ref_norm: float = 0.35
    u_err_norm: float = 0.0
    v_err_norm: float = 0.0
    lat_err_m: float = 0.0   # >0 => bottle is on thumb (+X_cam) side => increase lateral_trim_m
    z_err_m: float = 0.0     # <0 => bottle appears lower in image => lower hand Z (decrease vertical_trim_m)
    x_left_px: float = 0.0
    x_right_px: float = 0.0
    y_shoulder_px: float = 0.0
    z_cam_est_m: float = 0.15


class PalmCameraBottleTracker:
    """
    Fast matched-filter cylindrical bottle centerline + shoulder tracker for DexH15 `cam_dexh15_palm`.
    """

    def __init__(
        self,
        fovy_deg: float = 76.0,
        cam_pos_hf: Tuple[float, float, float] = (0.012, -0.0045, 0.056),
        p_mid_in_hf: Tuple[float, float, float] = (0.048, 0.0125, 0.096),
        approach_vec_hf: Tuple[float, float, float] = (0.095, 0.0, 0.075),
        shoulder_above_mid_m: float = 0.0648,
    ):
        self.fovy_deg = float(fovy_deg)
        self.cam_pos_hf = np.asarray(cam_pos_hf, dtype=np.float64)
        self.p_mid_in_hf = np.asarray(p_mid_in_hf, dtype=np.float64)
        self.approach_vec_hf = np.asarray(approach_vec_hf, dtype=np.float64)
        self.approach_dist_m = float(np.linalg.norm(self.approach_vec_hf))
        # Exact orthonormal camera axes in hand_flange frame (matching cam_dexh15_palm):
        self.u_view = self.approach_vec_hf / max(1e-6, self.approach_dist_m)
        self.u_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)      # +Y_cam = world +Z during upright pick
        self.u_right = np.cross(self.u_view, self.u_up)               # +X_cam = thumb side (-lat_vec_hf)
        self.u_right /= max(1e-6, float(np.linalg.norm(self.u_right)))
        self.shoulder_above_mid_m = float(shoulder_above_mid_m)
        self._prev_u_norm: Optional[float] = None
        self._prev_v_norm: Optional[float] = None

    def reset(self) -> None:
        self._prev_u_norm = None
        self._prev_v_norm = None

    def project_reference(
        self,
        standoff_s: float,
        width: int,
        height: int,
        radius_m: float = 0.033,
    ) -> Tuple[float, float, float, float, float]:
        """
        Compute exact analytical pinhole projection of a perfectly centered upright bottle at `standoff_s`.
        Returns (u_ref_norm, v_shoulder_ref_norm, w_exp_px, z_cam_m, f_px).
        """
        f_px = 0.5 * float(height) / math.tan(math.radians(0.5 * self.fovy_deg))
        # Bottle center & shoulder (cylinder top shoulder flare at z_b ~ 160 mm => +48 mm above midpoint)
        p_mid = self.p_mid_in_hf + float(standoff_s) * self.approach_vec_hf
        d_mid = p_mid - self.cam_pos_hf
        z_cam = max(0.040, float(np.dot(d_mid, self.u_view)))
        x_cam = float(np.dot(d_mid, self.u_right))
        u_ref = 0.5 + (f_px * x_cam / z_cam) / float(width)

        # Shoulder sits at +shoulder_above_mid_m along world +Z (= +u_up = -Y_hf during upright pick)
        p_sh = p_mid + self.shoulder_above_mid_m * self.u_up
        d_sh = p_sh - self.cam_pos_hf
        z_sh = max(0.040, float(np.dot(d_sh, self.u_view)))
        y_sh = float(np.dot(d_sh, self.u_up))
        v_sh_ref = 0.5 - (f_px * y_sh / z_sh) / float(height)

        # Expected apparent cylinder diameter in pixels (front-horizon chord ~ 2*R*f / sqrt(z^2 - R^2))
        z_eff = max(0.045, math.sqrt(max(1e-5, z_cam * z_cam - radius_m * radius_m)))
        w_exp_px = (2.0 * float(radius_m) * f_px) / z_eff
        return float(u_ref), float(v_sh_ref), float(w_exp_px), float(z_cam), float(f_px)

    def detect(
        self,
        rgb: Optional[np.ndarray],
        standoff_s: float,
        radius_m: float = 0.033,
    ) -> PalmBottleServoObservation:
        """
        Detect upright bottle centerline & shoulder height in the palm RGB image and compute metric
        (lat_err_m, z_err_m) alignment corrections in hand frame.
        """
        if rgb is None or rgb.ndim != 3 or rgb.shape[0] < 48 or rgb.shape[1] < 64:
            return PalmBottleServoObservation(valid=False)
        if standoff_s < 0.16 or standoff_s > 1.20:
            return PalmBottleServoObservation(valid=False)

        # Normalize high-res real DexH15Camera frames (640x480 / 1280x720) to canonical ~320x240 grid
        # so edge kernels and thresholds are 100% scale-invariant between MuJoCo and real hardware!
        orig_H, orig_W = int(rgb.shape[0]), int(rgb.shape[1])
        stride = max(1, int(round(orig_W / 320.0)))
        work_rgb = rgb[::stride, ::stride] if stride > 1 else rgb
        H, W = int(work_rgb.shape[0]), int(work_rgb.shape[1])
        u_ref, v_ref, w_exp_px, z_cam, f_px = self.project_reference(standoff_s, W, H, radius_m=radius_m)

        # Fast grayscale luminance [0..255] (keep razor-sharp translucent bottle shoulder edges;
        # deterministic 0.5 mm output quantization below rejects 1-LSB camera/EGL noise cleanly!)
        img_f = work_rgb.astype(np.float32)
        lum = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]

        # Horizontal Sobel-like derivative for vertical bottle wall edges (fill-color invariant!)
        gx = np.zeros_like(lum)
        gx[:, 1:-1] = 0.5 * (lum[:, 2:] - lum[:, :-2])
        abs_gx = np.abs(gx)
        gy = np.zeros_like(lum)
        gy[1:-1, :] = 0.5 * (lum[2:, :] - lum[:-2, :])
        abs_gy = np.abs(gy)

        # Vertical search band covering the cylindrical bottle body even under +-25 mm Z offset
        y0 = max(2, int(round(0.36 * H)))
        y1 = min(H - 4, int(round(0.86 * H)))
        band_gx = abs_gx[y0:y1, :]

        # Suppress extreme outlier pixels (sharp specular glint) and compute robust per-column wall score
        band_clip = np.minimum(band_gx, 32.0)
        # Require vertical continuity: fraction of rows in band with a clear vertical edge (> 3.0)
        col_edge_strength = np.mean(band_clip, axis=0)
        col_edge_cont = np.mean((band_gx >= 3.0).astype(np.float32), axis=0)
        col_score = col_edge_strength * (0.35 + 0.65 * col_edge_cont)

        # Smooth slightly (3-px kernel) so sub-pixel wall edges align cleanly
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        col_smooth = np.convolve(col_score, kernel, mode="same")

        # Foreground-vs-background contrast map using outer top-corner sky/wall RGB reference
        top_strip = img_f[: max(4, int(0.06 * H)), :, :]
        bg_l = top_strip[:, : max(4, int(0.20 * W)), :].reshape(-1, 3)
        bg_r = top_strip[:, int(0.80 * W) :, :].reshape(-1, 3)
        bg_rgb = np.median(np.concatenate([bg_l, bg_r], axis=0), axis=0)
        fg_dist = np.linalg.norm(img_f - bg_rgb[None, None, :], axis=2)
        fg_band_col = np.mean(fg_dist[y0:y1, :], axis=0)
        # Binary column foreground coverage rejects empty-sky gaps between the bottle and distant poles/clutter!
        fg_col_solid = (fg_band_col >= 11.0).astype(np.float32)
        csum_fg = np.concatenate([[0.0], np.cumsum(fg_band_col)])
        csum_solid = np.concatenate([[0.0], np.cumsum(fg_col_solid)])

        # Search candidate (center x_c, width w) strictly around expected cylinder diameter!
        w_min = max(14, int(round(0.76 * w_exp_px)))
        w_max = min(int(round(0.78 * W)), int(round(1.24 * w_exp_px)))
        if w_max <= w_min + 2:
            return PalmBottleServoObservation(valid=False)

        prior_u = self._prev_u_norm if self._prev_u_norm is not None else u_ref
        prior_x = prior_u * W
        sigma_x = max(0.16 * W, 0.75 * w_exp_px)

        best_score = -1.0
        best_xl = 0
        best_xr = 0
        w_step = max(1, (w_max - w_min) // 16)
        x_margin = max(4, int(0.05 * W))

        for w_cand in range(w_min, w_max + 1, w_step):
            half_w = w_cand // 2
            x_lo = x_margin + half_w
            x_hi = W - x_margin - half_w
            if x_hi <= x_lo:
                continue
            xs = np.arange(x_lo, x_hi, dtype=np.int32)
            ls = col_smooth[xs - half_w]
            rs = col_smooth[xs + (w_cand - half_w)]
            # Geometric mean of left & right wall edges strongly rewards true symmetric cylinder pairs
            pair_edge = np.sqrt(np.maximum(0.0, ls) * np.maximum(0.0, rs))
            # Interior solidity: real bottle body is continuously solid across its width (no empty-sky gap!)
            inner_fg = (csum_fg[xs + (w_cand - half_w)] - csum_fg[xs - half_w]) / float(max(1, w_cand))
            inner_solid = (csum_solid[xs + (w_cand - half_w)] - csum_solid[xs - half_w]) / float(max(1, w_cand))
            fg_factor = np.clip(inner_fg / 14.0, 0.20, 1.30) * (0.20 + 0.80 * (inner_solid ** 2))
            # Strong width prior around analytical expected cylinder diameter
            w_prior = math.exp(-0.5 * ((float(w_cand) - w_exp_px) / max(6.0, 0.22 * w_exp_px)) ** 2)
            # Spatial continuity prior (prevents sudden jump to distant clutter)
            x_prior = np.exp(-0.5 * ((xs.astype(np.float32) - float(prior_x)) / float(sigma_x)) ** 2)
            scores = pair_edge * fg_factor * (0.50 + 0.50 * w_prior) * (0.45 + 0.55 * x_prior)
            bi = int(np.argmax(scores))
            sc = float(scores[bi])
            if sc > best_score:
                best_score = sc
                xc = int(xs[bi])
                best_xl = xc - half_w
                best_xr = xc + (w_cand - half_w)

        if best_score < 2.2 or (best_xr - best_xl) < 12:
            return PalmBottleServoObservation(valid=False, confidence=0.0)

        # Sub-pixel refinement of left & right walls within +-3 px window
        def _refine_wall(x0_i: int) -> float:
            a = max(1, x0_i - 3)
            b = min(W - 2, x0_i + 4)
            seg = col_score[a:b]
            s_sum = float(np.sum(seg))
            if s_sum <= 1e-6:
                return float(x0_i)
            return float(np.dot(np.arange(a, b, dtype=np.float64), seg) / s_sum)

        xl_ref = _refine_wall(best_xl)
        xr_ref = _refine_wall(best_xr)
        xc_ref = 0.5 * (xl_ref + xr_ref)
        w_det = max(1.0, xr_ref - xl_ref)
        u_det = float(xc_ref / float(W))

        # Vertical shoulder localization: scan top-down strictly inside the detected bottle walls [xl, xr]
        # to locate the full-width cylinder shoulder ring (where BOTH left & right cylinder walls start!).
        yl_idx = max(1, int(round(xl_ref)))
        yr_idx = min(W - 2, int(round(xr_ref)))
        pad_w = max(2, int(round(0.06 * w_det)))
        l_win = abs_gx[:, max(0, yl_idx - pad_w) : min(W, yl_idx + pad_w + 1)]
        r_win = abs_gx[:, max(0, yr_idx - pad_w) : min(W, yr_idx + pad_w + 1)]
        row_wall_both = np.minimum(np.max(l_win, axis=1), np.max(r_win, axis=1))
        # Smooth vertically (3-row kernel) so 1-LSB camera noise never causes hard-threshold shoulder jumps!
        row_wall_smooth = np.convolve(row_wall_both, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        # Also detect horizontal shoulder/cap step edge inside bottle width
        mid_a = max(0, int(round(xl_ref + 0.12 * w_det)))
        mid_b = min(W, int(round(xr_ref - 0.12 * w_det)))
        row_fg = np.mean(fg_dist[:, mid_a:mid_b], axis=1) if mid_b > mid_a else np.zeros(H, dtype=np.float32)

        y_sh_det: Optional[float] = None
        y_scan_lo = max(2, int(round(0.03 * H)))
        y_scan_hi = min(H - 6, int(round(0.76 * H)))
        wall_th = max(3.0, 0.30 * float(np.percentile(row_wall_smooth[y0:y1], 75)))
        # First sustained 4-row span where full-width cylinder walls appear on BOTH sides!
        for r in range(y_scan_lo, y_scan_hi - 4):
            if np.all(row_wall_smooth[r : r + 4] >= wall_th) and float(np.mean(row_fg[r : r + 4])) >= 7.0:
                y_sh_det = float(r)
                break

        if y_sh_det is None:
            v_det = v_ref
            v_valid = False
        else:
            v_det = float(y_sh_det / float(H))
            v_valid = True

        # Confidence score combining edge quality, width consistency, and vertical wall confirmation
        w_ratio_err = abs(w_det - w_exp_px) / max(1.0, w_exp_px)
        conf = float(
            np.clip(
                (best_score / 9.0) * (1.0 - 0.9 * max(0.0, w_ratio_err - 0.12)) * (1.0 if v_valid else 0.7),
                0.0,
                1.0,
            )
        )
        if conf < 0.28:
            return PalmBottleServoObservation(valid=False, confidence=conf)

        # Temporal smoothing of tracker prior
        self._prev_u_norm = u_det if self._prev_u_norm is None else (0.55 * self._prev_u_norm + 0.45 * u_det)
        if v_valid:
            self._prev_v_norm = v_det if self._prev_v_norm is None else (0.55 * self._prev_v_norm + 0.45 * v_det)

        # Perspective-exact depth refinement from apparent bottle diameter `w_det` vs `w_exp_px`:
        # Prevents +-25 mm depth bias from inducing false vertical Z drift in `v_ref`!
        z_cam_eff = float(np.clip(z_cam * (w_exp_px / max(1.0, w_det)), max(0.055, z_cam - 0.028), z_cam + 0.028))
        p_sh_nom = self.p_mid_in_hf + float(standoff_s) * self.approach_vec_hf + self.shoulder_above_mid_m * self.u_up
        y_sh_nom = float(np.dot(p_sh_nom - self.cam_pos_hf, self.u_up))
        v_ref_eff = float(0.5 - (f_px * y_sh_nom / z_cam_eff) / float(H))

        u_err = float(u_det - u_ref)
        v_err = float(v_det - v_ref_eff) if v_valid else 0.0
        # Exact metric pinhole conversion at measured distance z_cam_eff (quantized to 0.5 mm to reject sub-pixel jitter):
        #   lat_err_m > 0 -> bottle is on thumb (+X_cam) side -> increase lateral_trim_m!
        #   z_err_m < 0   -> bottle appears lower in image (v_err > 0) -> lower hand Z!
        lat_err_raw = float(np.clip(u_err * float(W) * z_cam_eff / f_px, -0.055, 0.055))
        z_err_raw = float(np.clip(-v_err * float(H) * z_cam_eff / f_px, -0.040, 0.040)) if v_valid else 0.0
        lat_err_m = round(lat_err_raw * 2000.0) / 2000.0
        z_err_m = round(z_err_raw * 2000.0) / 2000.0

        return PalmBottleServoObservation(
            valid=True,
            confidence=conf,
            u_center_norm=u_det,
            v_shoulder_norm=v_det,
            width_norm=float(w_det / float(W)),
            u_ref_norm=u_ref,
            v_ref_norm=v_ref,
            u_err_norm=u_err,
            v_err_norm=v_err,
            lat_err_m=lat_err_m,
            z_err_m=z_err_m,
            x_left_px=xl_ref * float(orig_W) / float(W),
            x_right_px=xr_ref * float(orig_W) / float(W),
            y_shoulder_px=float(y_sh_det if y_sh_det is not None else v_ref * H) * float(orig_H) / float(H),
            z_cam_est_m=z_cam,
        )


def render_palm_ibvs_overlay(
    rgb: np.ndarray,
    obs: PalmBottleServoObservation,
    phase: str = "",
) -> np.ndarray:
    """Annotate DexH15 palm camera frame with IBVS target crosshair, bottle walls, and metric error."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(im)
    H, W = rgb.shape[:2]
    ux_ref = int(round(obs.u_ref_norm * W))
    vy_ref = int(round(obs.v_ref_norm * H))
    # Green analytical target crosshair
    draw.line([(ux_ref, 0), (ux_ref, H)], fill=(40, 230, 90), width=1)
    draw.line([(0, vy_ref), (W, vy_ref)], fill=(40, 230, 90), width=1)
    if obs.valid:
        xl = int(round(obs.x_left_px))
        xr = int(round(obs.x_right_px))
        xc = int(round(obs.u_center_norm * W))
        ysh = int(round(obs.y_shoulder_px))
        # Orange/cyan detected cylindrical walls + shoulder bar + centerline
        draw.rectangle([xl, ysh, xr, int(0.86 * H)], outline=(255, 165, 30), width=2)
        draw.line([(xc, max(0, ysh - 12)), (xc, int(0.88 * H))], fill=(0, 225, 255), width=2)
        draw.line([(ux_ref, vy_ref), (xc, ysh)], fill=(255, 80, 80), width=2)
        txt = f"IBVS dLat={obs.lat_err_m*1000:+.1f}mm dZ={obs.z_err_m*1000:+.1f}mm c={obs.confidence:.2f}"
    else:
        txt = f"IBVS standby ({phase})"
    draw.rectangle([0, 0, W, 18], fill=(12, 20, 32))
    draw.text((4, 3), txt, fill=(240, 248, 255))
    return np.asarray(im, dtype=np.uint8)
