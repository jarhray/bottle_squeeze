"""
Path Planning, Baseline Controllers, Vision-Lag Teleoperation Model,
and Physics-Informed Tactile-Proprioceptive Latent Estimator (PyTorch).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn


@dataclass
class PathSample:
    s: float              # Arc length along path (m)
    xy: np.ndarray        # Planar [x, y] position (m)
    tangent: np.ndarray   # Unit tangent vector [tx, ty]
    curvature: float      # Path curvature kappa (1/m)
    v_nom: float          # Nominal path speed (m/s)
    is_active: bool       # True during dispensing segment, False during end lift/drool check


class LCornerTrajectory:
    """
    Standard L-shaped rounded-corner coating benchmark:
      Segment 1: Straight 60 mm along +X (y = 0)
      Corner:    90-deg circular arc, radius R = 15 mm (arc length 23.56 mm)
      Segment 2: Straight 60 mm along +Y (x = 75 mm)
    Total active path length ~ 143.56 mm.
    Includes curvature-limited nominal speed profile (straight 36 mm/s, corner 13 mm/s).
    """

    def __init__(
        self,
        l1: float = 0.060,
        radius: float = 0.015,
        l2: float = 0.060,
        v_straight: float = 0.036,
        v_corner: float = 0.013,
        yaw_rad: float = 0.0,
    ):
        self.l1 = l1
        self.r = radius
        self.l2 = l2
        self.l_arc = 0.5 * np.pi * radius
        self.total_len = l1 + self.l_arc + l2
        self.v_straight = v_straight
        self.v_corner = v_corner
        self.yaw_rad = float(yaw_rad)
        c_y = float(np.cos(self.yaw_rad))
        s_y = float(np.sin(self.yaw_rad))
        self._rot2 = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.float64)

    def sample_by_arc(self, s: float) -> PathSample:
        s_clamped = float(np.clip(s, 0.0, self.total_len))
        is_active = s <= self.total_len

        if s_clamped <= self.l1:
            xy = np.array([s_clamped, 0.0])
            tangent = np.array([1.0, 0.0])
            kappa = 0.0
        elif s_clamped <= self.l1 + self.l_arc:
            theta = (s_clamped - self.l1) / self.r  # 0 .. pi/2
            xy = np.array([
                self.l1 + self.r * np.sin(theta),
                self.r * (1.0 - np.cos(theta)),
            ])
            tangent = np.array([np.cos(theta), np.sin(theta)])
            kappa = 1.0 / self.r
        else:
            ds = s_clamped - (self.l1 + self.l_arc)
            xy = np.array([self.l1 + self.r, self.r + ds])
            tangent = np.array([0.0, 1.0])
            kappa = 0.0

        if abs(self.yaw_rad) > 1e-12:
            xy = self._rot2 @ xy
            tangent = self._rot2 @ tangent

        # Smooth deceleration envelope centered around the 90-deg corner
        # Distance to corner interval [l1, l1 + l_arc]
        if s_clamped < self.l1:
            d_corner = self.l1 - s_clamped
        elif s_clamped > self.l1 + self.l_arc:
            d_corner = s_clamped - (self.l1 + self.l_arc)
        else:
            d_corner = 0.0

        blend = 1.0 - np.exp(-((d_corner / 0.012) ** 2))
        v_nom = self.v_corner + (self.v_straight - self.v_corner) * blend

        # Gentle start/end speed ramp within 4 mm of endpoints
        if s_clamped < 0.004:
            v_nom *= 0.65 + 0.35 * (s_clamped / 0.004)
        if not is_active:
            v_nom = 0.0

        return PathSample(
            s=s_clamped,
            xy=xy,
            tangent=tangent,
            curvature=kappa,
            v_nom=float(v_nom),
            is_active=is_active,
        )


class TactileProprioLatentNet(nn.Module):
    """
    Lightweight 1D-CNN + MLP Physics-Informed Tactile-Proprioceptive History Encoder.

    Inputs (unprivileged, available on real RH5DG2):
      Sequence of last H=20 steps (0.40 s @ 50 Hz) with 5 channels:
        [sqz_disp_mm, d_sqz_dt, f_sqz_normal, d_f_dt, f_sqz_tangential]
    Outputs (privileged physical latent state):
      [p_gauge_kpa, flow_rate_ml_s, fill_ratio, viscosity_scale]
    """

    def __init__(self, in_channels: int = 5, seq_len: int = 20, out_dim: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 48, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Linear(48 * 4 + in_channels, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        feat = self.conv(x).flatten(1)
        last = x[:, :, -1]
        return self.head(torch.cat([feat, last], dim=1))


def build_feature_window(
    sqz_hist: np.ndarray,
    f_n_hist: np.ndarray,
    f_t_hist: np.ndarray,
    dt_hist: float = 0.02,
) -> np.ndarray:
    """Build normalized (5, H) tactile-proprioceptive history tensor for the encoder."""
    dsqz = np.gradient(sqz_hist, dt_hist)
    df = np.gradient(f_n_hist, dt_hist)
    # Physical normalization scales
    feats = np.stack([
        sqz_hist / 6.0,
        dsqz / 15.0,
        f_n_hist / 15.0,
        df / 30.0,
        f_t_hist / 5.0,
    ], axis=0)
    return feats.astype(np.float32)


class VisionLagTeleopModel:
    """
    Models a human operator teleoperating the squeeze hand WITHOUT haptic feedback.

    Key cognitive-motor mechanics:
    - Operator cannot feel bottle wall tension or internal pressure.
    - Observes actual extruded bead width on camera with ~260 ms visuomotor delay.
    - Applies reactive integral/proportional hand closure adjustments -> inherently creates
      initial burst overshoot (keeps squeezing while waiting to see flow) and corner buildup
      (releases only after seeing pooling at corner).
    """

    def __init__(
        self,
        target_width_mm: float = 6.0,
        visual_delay_s: float = 0.26,
        dt: float = 0.005,
        seed: int = 42,
    ):
        self.target_w = target_width_mm
        self.delay_steps = max(1, int(round(visual_delay_s / dt)))
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.width_buf: list[float] = [0.0] * self.delay_steps
        self.sqz_cmd = 0.0018
        self.sqz_filtered = 0.0018
        self.seen_flow = False

    def step(self, true_bead_width_mm: float, is_active: bool, is_approaching_end: bool) -> float:
        self.width_buf.append(float(true_bead_width_mm))
        delayed_w = self.width_buf.pop(0)

        if not is_active:
            # Operator sees endpoint passed after visual delay and slowly releases
            target = 0.0005
            self.sqz_cmd += (target - self.sqz_cmd) * (3.5 * self.dt)
        else:
            if delayed_w > 0.8:
                self.seen_flow = True

            if not self.seen_flow:
                # Blind over-squeezing until liquid visually appears on screen
                self.sqz_cmd += 0.0046 * self.dt
            else:
                err = self.target_w - delayed_w
                # Human visually reactive rate control + slight motor jitter
                noise = float(self.rng.normal(0.0, 0.00018))
                self.sqz_cmd += (0.00048 * err * self.dt) + noise * self.dt
                if is_approaching_end:
                    self.sqz_cmd -= 0.0022 * self.dt

        self.sqz_cmd = float(np.clip(self.sqz_cmd, 0.0002, 0.0082))
        # Neuromuscular low-pass filter (~6 Hz human hand bandwidth)
        alpha = self.dt / (self.dt + 0.035)
        self.sqz_filtered += alpha * (self.sqz_cmd - self.sqz_filtered)
        return self.sqz_filtered


def target_flow_for_width(target_width_mm: float, speed_m_s: float) -> float:
    """Invert bead spreading relation: Q (mL/s) needed for target_width_mm at speed_m_s."""
    # From env: area_mm2 = 1.40 * width_mm; Q_mm3_s = area_mm2 * v_mm_s
    q_mm3_s = 1.40 * target_width_mm * (speed_m_s * 1000.0)
    return float(q_mm3_s / 1000.0)
