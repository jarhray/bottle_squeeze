"""
Full 7-DoF Franka FR3 + PaXini DexH15 (GMH15-E) Direct-Contact Primer Applicator MuJoCo Simulation
for Scene 2 (50 mL Blue Sponge Press-Valve Bottle, Ø34×110 mm) and Scene 3 (熙牧 XM-DT15 120 mL
PP Bottle with 15 mm Flat Wool-Felt Chisel Tip, Ø38×160 mm).

Key Sim-to-Real & Physics Guarantees:
  1. Uses the EXACT same FR3 URDF + 17.5 mm PPA-CF adapter + official PaXini DexH15_right_urdf
     with calibrated GMH15-E tendons, 4th-order PIP->DIP linkages, and official URDF `*_tactile_link_0`
     3-axis tactile frames (Mode 1 resultant 3D force + Mode 3 CoP (u, v) in [-1, 1]).
  2. Real MuJoCo contact physics for both direct-contact applicators:
     - Scene 2 (`sponge_valve_50ml`): real 1-DoF spring-preloaded prismatic press-valve (`F_open ≈ 1.6 N`,
       target `3.0 N`, crush/overflow `> 6.5 N`) on a Ø34×110 mm white bottle with blue domed sponge tip.
     - Scene 3 (`felt_chisel_120ml`): real 3-patch (`left / center / right`) 15 mm × 6 mm flat rectangular
       wool-felt chisel tip + 2 deformable PP belly micro-squeeze panels on a Ø38×160 mm translucent PP bottle.
  3. Supports real tilted/height-offset workpiece plates (`plate_z_offset_m`, `plate_pitch_deg`,
     `plate_roll_deg`, `plate_bump_mm`), realistic FR3 wrist F/T motion ripple (±1.8 N) & tare bias (±1.5 N),
     directional palmar pad masking, and dead fingertip pads — demonstrating why PaXini 3-axis fingertip
     tactile sensing (0.1 N resolution, immune to wrist ripple) is physically irreplaceable!
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .car_glass_workpiece import (
    CarGlassPerimeterTrajectory,
    build_car_glass_body_and_fixture_xml,
    build_car_glass_mjcf_assets,
    build_workcell_trajectory,
    get_workcell_path_origin_xy,
    is_car_glass_workpiece,
)
from .config import FR3_JOINT_NAMES, WorkcellConfig
from .fr3_kinematics_mj import (
    FR3Kinematics,
    axis_angle_rotmat,
    desired_hand_flange_rotmat,
    make_tf,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    rpy_to_rotmat,
)
from .fr3_rh5dg2_scene import _build_fr3_arm_mjcf, _fmt_vec
from .robot_interface import (
    PaxiniH15MotorMapper,
    RobotAction,
    RobotBackend,
    RobotObservation,
)
from .third_person_perception import (
    BottleDetection3D,
    CameraCalibration,
    ThirdPersonBottleDetector,
    get_third_person_calibration,
)

_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from paxini_h15_bottle_sim import (  # noqa: E402
    _export_paxini_h15_mjcf_parts,
    paxini_pip_to_dip,
    paxini_tendon_and_equality_xml,
)


@dataclass
class PrimerDomainRandomizationConfig:
    """Perturbation & real-hardware noise parameters for Scene 2 & Scene 3."""

    enabled: bool = False
    # Unknown workpiece plate pose perturbations (unobserved by policy!)
    plate_z_offset_m: float = 0.0          # e.g. ±0.005 m (±5 mm height shift)
    plate_pitch_deg: float = 0.0           # e.g. ±4.0 deg slope along +X
    plate_roll_deg: float = 0.0            # e.g. ±6.0 deg cross-slope tilt around +X (critical for 15 mm chisel!)
    plate_bump_mm: float = 0.0             # Optional smooth height undulation (amplitude mm)
    # Realistic FR3 wrist F/T sensor noise/ripple/bias (explains why wrist-only fails on 2-3 N delicate primer!)
    wrist_force_noise_std_n: float = 0.12
    wrist_force_ripple_n: float = 1.80
    wrist_force_bias_std_n: float = 1.50
    wrist_torque_noise_std_nm: float = 0.35
    # Realistic PaXini PX6AX-GEN3 fingertip tactile noise (0.1 N quantization + slight gain/bias)
    tactile_noise_std_n: float = 0.08
    tactile_bias_std_n: float = 0.08
    tactile_gain_range: Tuple[float, float] = (0.94, 1.06)
    tactile_directional_pad_mask: bool = True
    forced_dead_pads: Tuple[int, ...] = ()
    # Bottle & hand physical variance
    hand_angle_noise_std_rad: float = 0.005
    bottle_friction_scale: float = 1.0
    # Third-person RGB-D pickup noise
    cam_extrinsic_pos_std_m: float = 0.003
    cam_extrinsic_rot_std_rad: float = 0.006
    cam_depth_noise_std_m: float = 0.002


def _plate_plane_pose(
    cfg: WorkcellConfig,
    plate_z_offset_m: float = 0.0,
    plate_pitch_deg: float = 0.0,
    plate_roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (plate_center_top_xyz, R_plate) in FR3 base frame.
    For `car_glass`, tilt is anchored at `glass_center_xy_m` and `R_plate`'s local X/Y axes align
    with the car-glass local frame (`R_yaw @ R_local`) so visual STL meshes sit flush on the tilted plane.
    For legacy `flat_plate`, tilt is anchored at the midpoint of the L-corner bounding area.
    """
    if is_car_glass_workpiece(cfg):
        g_xy = getattr(cfg, "glass_center_xy_m", [0.502, 0.024])
        cx, cy = float(g_xy[0]), float(g_xy[1])
        cz = float(cfg.plate_top_z_m) + float(plate_z_offset_m)
        yaw_g = math.radians(float(getattr(cfg, "glass_yaw_deg", 25.0)))
        R_yaw = rpy_to_rotmat(0.0, 0.0, yaw_g)
        R_local = rpy_to_rotmat(math.radians(plate_roll_deg), math.radians(plate_pitch_deg), 0.0)
        R_plate = R_yaw @ R_local
        return np.array([cx, cy, cz], dtype=np.float64), R_plate

    ox, oy = float(cfg.path_origin_xy_m[0]), float(cfg.path_origin_xy_m[1])
    yaw_p = math.radians(float(getattr(cfg, "path_yaw_deg", 0.0)))
    # Anchor tilt at midpoint of L-corner bounding area
    cx = ox + 0.045 * math.cos(yaw_p) - 0.045 * math.sin(yaw_p)
    cy = oy + 0.045 * math.sin(yaw_p) + 0.045 * math.cos(yaw_p)
    cz = float(cfg.plate_top_z_m) + float(plate_z_offset_m)
    R_yaw = rpy_to_rotmat(0.0, 0.0, yaw_p)
    R_local = rpy_to_rotmat(math.radians(plate_roll_deg), math.radians(plate_pitch_deg), 0.0)
    R_plate = R_yaw @ R_local @ R_yaw.T
    return np.array([cx, cy, cz], dtype=np.float64), R_plate


def plate_surface_z_and_normal(
    xy: Sequence[float],
    plate_anchor_xyz: np.ndarray,
    R_plate: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Exact height z(x, y) and outward normal n_plate of the tilted workpiece plane."""
    n = R_plate[:, 2]
    dx = float(xy[0]) - float(plate_anchor_xyz[0])
    dy = float(xy[1]) - float(plate_anchor_xyz[1])
    nz = max(0.25, float(n[2]))
    z = float(plate_anchor_xyz[2]) - (float(n[0]) * dx + float(n[1]) * dy) / nz
    return z, n.copy()


def _build_sponge_50ml_xml(cfg: WorkcellConfig) -> str:
    """
    Scene 2: 50 mL Blue Sponge Press-Valve Applicator Bottle (Ø34 mm × 110 mm, ~75 g).
    Bottle local frame:
      z_b = 0.000 m : apex of domed blue sponge head (when valve closed)
      z_b = 0.110 m : flat bottom base of white cylindrical bottle
    """
    r_body = 0.5 * float(cfg.tool_diameter_m)  # 0.0170 m
    h_tot = float(cfg.tool_length_m)           # 0.1100 m
    m_head = 0.006
    m_body = max(0.025, float(cfg.tool_mass_kg) - m_head)
    # 1-DoF prismatic spring press-valve:
    #   stiffness = 1000 N/m, springref = -0.0014 m -> preload = 1.40 N!
    #   Cracks open at ~1.60 N, optimal 1.6 mm travel at 3.0 N, bottoms out at 4.5 mm (~5.9..6.5 N)!
    return f"""    <body name="bottle_root" pos="0.54 -0.05 0.12">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 0.068" mass="{m_body:.4f}" diaginertia="6.5e-5 6.5e-5 1.8e-5"/>
      <site name="tool_tip_site" pos="0 0 0.000" size="0.002" rgba="0.1 0.8 1.0 0.0"/>

      <!-- Main white opaque 50 mL cylindrical body (z_b = 0.040 .. 0.110 m, Ø34 mm) -->
      <geom name="bottle_body_vis" type="cylinder" pos="0 0 0.0750" size="{r_body:.5f} 0.0350"
            rgba="0.95 0.96 0.98 1.0" contype="1" conaffinity="6"
            friction="1.28 0.008 0.002" condim="4" solref="0.005 1.0" solimp="0.92 0.97 0.001"/>
      <!-- Stepped bottle shoulder & ribbed cap (matching User Photo 1) -->
      <geom name="bottle_shoulder" type="cylinder" pos="0 0 0.0365" size="{r_body * 0.86:.5f} 0.0045"
            rgba="0.92 0.94 0.96 1.0" contype="1" conaffinity="6" friction="1.20 0.008 0.002" condim="4"/>
      <geom name="bottle_cap_collar" type="cylinder" pos="0 0 0.0290" size="{r_body * 0.78:.5f} 0.0040"
            rgba="0.16 0.56 0.84 1.0" contype="1" conaffinity="6" friction="1.15 0.008 0.002" condim="4"/>
      <geom name="bottle_cap_upper" type="cylinder" pos="0 0 0.0170" size="{r_body * 0.70:.5f} 0.0095"
            rgba="0.94 0.95 0.97 1.0" contype="1" conaffinity="6" friction="1.05 0.008 0.002" condim="4"/>
      <!-- Flat bottom rim for stable upright table standing -->
      <geom name="bottle_bottom_rim" type="cylinder" pos="0 0 {h_tot - 0.003:.5f}" size="{r_body:.5f} 0.0030"
            rgba="0.90 0.92 0.95 1.0" contype="1" conaffinity="6" friction="0.80 0.008 0.002" condim="4"/>

      <!-- Real 1-DoF Spring-Preloaded Blue Sponge Press-Valve Head -->
      <body name="sponge_valve_head" pos="0 0 0.0075">
        <inertial pos="0 0 -0.002" mass="{m_head:.4f}" diaginertia="3.0e-6 3.0e-6 3.0e-6"/>
        <joint name="j_sponge_valve" type="slide" axis="0 0 1" range="0.0 0.0046"
               stiffness="1000.0" damping="18.0" springref="-0.0014"
               solreflimit="0.003 1.0" solimplimit="0.96 0.99 0.0002"/>
        <!-- Domed blue sponge pad (contact apex at z_b = 0.000 m when valve closed; wet primer on smooth glass) -->
        <geom name="col_sponge_tip" type="ellipsoid" pos="0 0 -0.0015" size="0.0095 0.0095 0.0060"
              rgba="0.20 0.62 0.94 1.0" contype="1" conaffinity="4"
              friction="0.16 0.003 0.001" condim="3" solref="0.009 1.0" solimp="0.88 0.95 0.001"/>
        <geom name="sponge_collar_vis" type="cylinder" pos="0 0 0.0010" size="0.0098 0.0022"
              rgba="0.16 0.54 0.86 1.0" contype="0" conaffinity="0"/>
      </body>
    </body>"""


def _build_felt_chisel_120ml_xml(cfg: WorkcellConfig) -> str:
    """
    Scene 3: 熙牧 XM-DT15 120 mL Translucent PP Bottle with 15 mm Flat Rectangular Wool-Felt Chisel Tip
    (Exact User Photo 2 dimensions: Ø38 mm × 160 mm, 15 mm wide wool-felt brush tip).
    Bottle local frame:
      z_b = 0.000 m : flat 15 mm × 6 mm wool-felt contact face
      z_b = 0.160 m : flat bottom base of translucent PP bottle
      +X_b          : 15 mm chisel width axis (aligned with +X_hf -> perpendicular to path tangent +Z_hf!)
      +Y_b          : 6 mm chisel thickness axis
    """
    r_body = 0.5 * float(cfg.tool_diameter_m)  # 0.0190 m
    h_tot = float(cfg.tool_length_m)           # 0.1600 m
    m_panel = 0.008
    m_felt_patch = 0.008
    m_body = max(0.045, float(cfg.tool_mass_kg) - 2.0 * m_panel - 3.0 * m_felt_patch)
    # 3 real compliant spring-backed wool-felt patches across the 15 mm width (-5, 0, +5 mm along X_b):
    # Critically damped (`m=8 g, k=1600 N/m, c=4.8 N*s/m -> zeta=0.67, c/m=600 << 1/dt=1000`):
    # ZERO MuJoCo contact hammering while realistic dense wool-felt (~0.42 mm compression @ 2.0 N)
    # physically lifts one edge off a +-6 deg cross-slope (1.57 mm delta) unless actively roll-leveled!
    felt_patches_xml = []
    for pname, x_off in (("left", -0.0050), ("center", 0.0), ("right", 0.0050)):
        felt_patches_xml.append(
            f'      <body name="felt_patch_{pname}" pos="{x_off:+.5f} 0.0 0.0055">\n'
            f'        <inertial pos="0 0 0" mass="{m_felt_patch:.4f}" diaginertia="1e-6 1e-6 1e-6"/>\n'
            f'        <joint name="j_felt_{pname}" type="slide" axis="0 0 1" range="0.0 0.0038"\n'
            f'               stiffness="1600.0" damping="4.8" solreflimit="0.006 1.0"/>\n'
            f'        <geom name="col_felt_{pname}" type="box" pos="0 0 0" size="0.0024 0.0030 0.0055"\n'
            f'              rgba="0.94 0.92 0.85 1.0" contype="1" conaffinity="4"\n'
            f'              friction="0.28 0.003 0.001" condim="3" solref="0.012 1.0" solimp="0.90 0.96 0.001"/>\n'
            f'      </body>'
        )
    felt_str = "\n".join(felt_patches_xml)
    return f"""    <body name="bottle_root" pos="0.51 -0.055 0.14">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 0.095" mass="{m_body:.4f}" diaginertia="1.9e-4 1.9e-4 3.5e-5"/>
      <site name="tool_tip_site" pos="0 0 0.000" size="0.002" rgba="1.0 0.8 0.1 0.0"/>

      <!-- Translucent frosted PP body visual + liquid interior (matching User Photo 2: Ø38 mm, z=0.048..0.160 m) -->
      <geom name="pp_body_vis" type="cylinder" pos="0 0 0.1040" size="{r_body:.5f} 0.0560"
            rgba="0.86 0.89 0.92 0.72" contype="0" conaffinity="0"/>
      <geom name="pp_liquid_vis" type="cylinder" pos="0 0 0.0940" size="{r_body * 0.85:.5f} 0.0400"
            rgba="0.18 0.56 0.82 0.58" contype="0" conaffinity="0"/>
      <!-- Rigid upper & lower PP cylindrical grip zones (z=0.048..0.072 & z=0.128..0.160) + core cylinder -->
      <geom name="pp_core_col" type="cylinder" pos="0 0 0.1040" size="{r_body - 0.0012:.5f} 0.0560"
            rgba="0.86 0.89 0.92 0.0" contype="1" conaffinity="6"
            friction="1.26 0.008 0.002" condim="4" solref="0.005 1.0" solimp="0.92 0.97 0.001"/>
      <geom name="pp_bottom_rim" type="cylinder" pos="0 0 {h_tot - 0.004:.5f}" size="{r_body:.5f} 0.0040"
            rgba="0.84 0.87 0.90 0.95" contype="1" conaffinity="6" friction="0.82 0.008 0.002" condim="4"/>

      <!-- Two compliant PP belly micro-squeeze panels (z_b = 0.068..0.126 m) for felt saturation replenishment -->
      <body name="pp_belly_pos_z" pos="0 0.0170 0.096">
        <inertial pos="0 0 0" mass="{m_panel:.4f}" diaginertia="2e-6 2e-6 2e-6"/>
        <joint name="j_pp_belly_0" type="slide" axis="0 -1 0" range="-0.0002 0.0065"
               stiffness="1200.0" damping="4.5" solreflimit="0.006 1.0"/>
        <geom name="g_pp_belly_0" type="box" size="0.0110 0.0026 0.0280" group="3"
              rgba="0.80 0.86 0.92 0.0" contype="1" conaffinity="2" friction="1.28 0.008 0.002" condim="4"/>
      </body>
      <body name="pp_belly_neg_z" pos="0 -0.0170 0.096">
        <inertial pos="0 0 0" mass="{m_panel:.4f}" diaginertia="2e-6 2e-6 2e-6"/>
        <joint name="j_pp_belly_1" type="slide" axis="0 1 0" range="-0.0002 0.0065"
               stiffness="1200.0" damping="4.5" solreflimit="0.006 1.0"/>
        <geom name="g_pp_belly_1" type="box" size="0.0110 0.0026 0.0280" group="3"
              rgba="0.80 0.86 0.92 0.0" contype="1" conaffinity="2" friction="1.28 0.008 0.002" condim="4"/>
      </body>

      <!-- White ribbed screw cap & rectangular felt holder (matching XM-DT15 photo) -->
      <geom name="xm_cap_shoulder" type="cylinder" pos="0 0 0.0440" size="{r_body * 0.88:.5f} 0.0050"
            rgba="0.88 0.90 0.93 0.95" contype="1" conaffinity="6" friction="1.22 0.008 0.002" condim="4"/>
      <geom name="xm_screw_cap" type="cylinder" pos="0 0 0.0320" size="0.0148 0.0100"
            rgba="0.96 0.97 0.98 1.0" contype="1" conaffinity="6" friction="1.18 0.008 0.002" condim="4"/>
      <geom name="xm_felt_holder" type="box" pos="0 0 0.0165" size="0.0085 0.0042 0.0060"
            rgba="0.95 0.96 0.97 1.0" contype="1" conaffinity="6" friction="0.90 0.005 0.001" condim="3"/>

      <!-- 15 mm wide × 6 mm thick Flat Rectangular Wool-Felt Chisel Tip (3 real spring-backed compliant felt patches!) -->
{felt_str}
    </body>"""


def build_fr3_paxini_primer_xml(
    cfg: WorkcellConfig,
    plate_z_offset_m: float = 0.0,
    plate_pitch_deg: float = 0.0,
    plate_roll_deg: float = 0.0,
    num_stripe_dots: int = 240,
) -> str:
    """Assemble full FR3 + PaXini DexH15 + Scene 2 (Sponge 50mL) or Scene 3 (XM-DT15 Felt 120mL) MJCF."""
    hand_assets, hand_inner = _export_paxini_h15_mjcf_parts(
        Path(cfg.paxini_h15_urdf),
        Path(cfg.paxini_h15_mesh_dir),
        adapter_stl=Path(cfg.paxini_fr3_adapter_stl),
    )
    tendon_xml, equality_xml, hand_act_xml = paxini_tendon_and_equality_xml(cfg.side)
    fr3_assets, fr3_body_xml, fr3_acts = _build_fr3_arm_mjcf(cfg, hand_inner)

    plate_anchor, R_plate = _plate_plane_pose(cfg, plate_z_offset_m, plate_pitch_deg, plate_roll_deg)
    plate_quat = rotmat_to_quat_wxyz(R_plate)
    use_car_glass = is_car_glass_workpiece(cfg)
    origin_xy = get_workcell_path_origin_xy(cfg)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    if use_car_glass:
        workpiece_assets_xml = build_car_glass_mjcf_assets(scale=float(getattr(cfg, "glass_scale", 1.0)))
        workpiece_body_xml = build_car_glass_body_and_fixture_xml(
            cfg=cfg,
            plate_anchor=plate_anchor,
            R_plate=R_plate,
            plate_quat_wxyz=plate_quat,
            table_z_m=0.0,
            conaffinity_plate=1,
        )
    else:
        workpiece_assets_xml = ""
        # Plate slab thickness = 20 mm (half-height 10 mm), so body origin is 10 mm below plate_anchor along -n_plate
        plate_body_pos = plate_anchor - 0.010 * R_plate[:, 2]
        yaw_p = math.radians(float(getattr(cfg, "path_yaw_deg", 0.0)))
        L1, R_arc, L2 = float(cfg.l_leg1_m), float(cfg.l_radius_m), float(cfg.l_leg2_m)
        cp, sp = math.cos(yaw_p), math.sin(yaw_p)
        R2 = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)

        def _to_plate_local(wx: float, wy: float, z_above: float = 0.0004) -> np.ndarray:
            z_surf, n_p = plate_surface_z_and_normal((wx, wy), plate_anchor, R_plate)
            p_w = np.array([wx, wy, z_surf], dtype=np.float64) + z_above * n_p
            return R_plate.T @ (p_w - plate_body_pos)

        guide_geoms: List[str] = []
        guide_pts: List[Tuple[float, float]] = []
        for f in np.linspace(0.0, 1.0, 10):
            guide_pts.append((float(f) * L1, 0.0))
        for k in range(1, 9):
            th = (k / 9.0) * (0.5 * math.pi)
            guide_pts.append((L1 + R_arc * math.sin(th), R_arc * (1.0 - math.cos(th))))
        for f in np.linspace(0.0, 1.0, 10):
            guide_pts.append((L1 + R_arc, R_arc + float(f) * L2))
        for idx_g, (lx, ly) in enumerate(guide_pts):
            v = R2 @ np.array([lx, ly], dtype=np.float64)
            p_loc = _to_plate_local(ox + float(v[0]), oy + float(v[1]), z_above=0.0003)
            guide_geoms.append(
                f'      <geom name="lguide_{idx_g}" type="cylinder" pos="{_fmt_vec(p_loc)}" '
                f'size="0.0022 0.00025" rgba="0.18 0.52 0.62 0.55" contype="0" conaffinity="0"/>'
            )
        guide_str = "\n".join(guide_geoms)
        workpiece_body_xml = f"""    <!-- Elevated anodized workpiece fixture pedestal (keeps FR3 wrist clear for short 50 mL & 120 mL bottles!) -->
    <geom name="fixture_pedestal" type="cylinder" pos="{plate_anchor[0]:.4f} {plate_anchor[1]:.4f} {max(0.005, 0.5 * (plate_anchor[2] - 0.012)):.4f}"
          size="0.068 {max(0.005, 0.5 * (plate_anchor[2] - 0.012)):.4f}" rgba="0.34 0.37 0.42 1.0"
          contype="4" conaffinity="1" friction="0.6 0.005 0.001"/>

    <!-- Tilted/offset workpiece coating plate (real physical contact plane, compact 230x230 mm fixture!) -->
    <body name="test_plate_body" pos="{_fmt_vec(plate_body_pos)}" quat="{_fmt_vec(plate_quat)}">
      <geom name="test_plate" type="box" pos="0 0 0" size="0.115 0.115 0.010"
            material="plate_mat" contype="4" conaffinity="1"
            friction="0.34 0.003 0.001" condim="3" solref="0.007 1.0" solimp="0.90 0.96 0.001"/>
{guide_str}
    </body>"""

    # Dynamic painted wet-film stripe segments (worldbody, updated in place during wiping!)
    is_felt = cfg.task_type == "felt_chisel_120ml"
    stripe_type = "box" if is_felt else "cylinder"
    stripe_size = "0.0075 0.0025 0.0004" if is_felt else "0.0090 0.0004"
    stripe_geoms = "\n".join(
        f'    <geom name="stripe_{i}" type="{stripe_type}" pos="{ox:.4f} {oy:.4f} {float(cfg.plate_top_z_m):.4f}" '
        f'size="{stripe_size}" rgba="0.15 0.68 0.92 0.0" contype="0" conaffinity="0"/>'
        for i in range(num_stripe_dots)
    )

    # Third-person camera matching WorkcellConfig
    tp_calib = get_third_person_calibration(cfg)
    cam_pos = tp_calib.pos_base_m
    R_cam_mj = tp_calib.T_base_cam_opencv[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    cam_quat = rotmat_to_quat_wxyz(R_cam_mj)

    bottle_xml = _build_felt_chisel_120ml_xml(cfg) if is_felt else _build_sponge_50ml_xml(cfg)

    px_mid = 0.5 * (cfg.pickup_zone_x_range_m[0] + cfg.pickup_zone_x_range_m[1])
    py_mid = 0.5 * (cfg.pickup_zone_y_range_m[0] + cfg.pickup_zone_y_range_m[1])
    px_h = 0.5 * (cfg.pickup_zone_x_range_m[1] - cfg.pickup_zone_x_range_m[0])
    py_h = 0.5 * (cfg.pickup_zone_y_range_m[1] - cfg.pickup_zone_y_range_m[0])
    tz = float(cfg.pickup_table_z_m)

    return f"""<mujoco model="fr3_paxini_primer_{cfg.task_type}">
  <compiler angle="radian" autolimits="true" balanceinertia="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" iterations="80" ls_iterations="14"/>
  <size nstack="3000000" njmax="2500" nconmax="800"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.56 0.56 0.58" ambient="0.26 0.27 0.30" specular="0.22 0.22 0.22"/>
    <rgba haze="0.92 0.94 0.97 1"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.88 0.91 0.95" rgb2="0.74 0.80 0.87" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.83 0.87" rgb2="0.72 0.76 0.80" width="512" height="512"/>
    <material name="table_mat" texture="grid" texrepeat="12 12" reflectance="0.0" specular="0.04"/>
    <material name="plate_mat" rgba="0.22 0.25 0.30 1.0" roughness="0.32" specular="0.25"/>
{workpiece_assets_xml}
{fr3_assets}
{hand_assets}
  </asset>

  <worldbody>
    <light pos="0.6 -0.8 1.9" dir="-0.15 0.25 -1" diffuse="0.68 0.68 0.66"/>
    <light pos="0.9 0.9 1.5" dir="-0.3 -0.3 -1" diffuse="0.38 0.40 0.44"/>

    <camera name="main_cam" pos="1.06 -0.56 0.52" xyaxes="0.58 0.81 0.00 -0.34 0.24 0.91" fovy="40"/>
    <camera name="close_cam" pos="{'0.76 -0.26 0.28' if use_car_glass else ('0.78 0.30 0.26' if is_felt else '0.84 -0.30 0.24')}" xyaxes="{'0.72 0.69 0.00 -0.34 0.36 0.87' if use_car_glass else ('-0.70 0.71 0.00 -0.36 -0.35 0.86' if is_felt else '0.72 0.69 0.00 -0.26 0.27 0.93')}" fovy="38"/>
    <camera name="top_cam" pos="{plate_anchor[0]:.4f} {plate_anchor[1]:.4f} {plate_anchor[2] + 0.44:.4f}" xyaxes="1 0 0 0 1 0" fovy="36"/>
    <camera name="third_person_rgbd" pos="{_fmt_vec(cam_pos)}" quat="{_fmt_vec(cam_quat)}" fovy="{float(cfg.third_person_cam_fovy_deg):.3f}"/>

    <!-- Optical bench tabletop (always at z = 0.0 m) + elevated pickup dock pedestal (z_top = pickup_table_z_m) -->
    <geom name="table_top" type="box" pos="0.45 0.0 -0.0150" size="0.75 0.70 0.015"
          material="table_mat" contype="4" conaffinity="1" friction="0.80 0.008 0.002"/>
    <geom name="pickup_dock_pedestal" type="cylinder" pos="{float(cfg.pickup_bottle_default_xy_m[0]):.4f} {float(cfg.pickup_bottle_default_xy_m[1]):.4f} {max(0.002, 0.5 * tz):.4f}"
          size="0.048 {max(0.002, 0.5 * tz):.4f}" rgba="0.28 0.36 0.44 1.0"
          contype="4" conaffinity="1" friction="0.80 0.008 0.002"/>
    <geom name="pickup_zone_pad" type="box" pos="{px_mid:.4f} {py_mid:.4f} 0.0004"
          size="{px_h:.4f} {py_h:.4f} 0.0004" rgba="0.16 0.56 0.68 0.22" contype="0" conaffinity="0"/>

{workpiece_body_xml}

    <!-- Dynamic painted wet-film primer stripe -->
{stripe_geoms}

    <!-- Full 7-DoF Franka FR3 + PaXini DexH15 -->
{fr3_body_xml}

    <!-- Scene 2 (50 mL Sponge Press-Valve) or Scene 3 (XM-DT15 120 mL Felt Chisel) -->
{bottle_xml}
  </worldbody>

{tendon_xml}

{equality_xml}

  <sensor>
    <force name="fr3_ee_force" site="fr3_flange_site"/>
    <torque name="fr3_ee_torque" site="fr3_flange_site"/>
  </sensor>

  <actuator>
{fr3_acts}

{hand_act_xml}
  </actuator>
</mujoco>
"""


def _pinch_in_hand_q7(cfg: WorkcellConfig) -> np.ndarray:
    """Calibrated 4-fingertip precision cylindrical/pen pinch 7-motor command for Scene 2 / Scene 3."""
    if cfg.task_type == "felt_chisel_120ml":
        return np.array([0.82, 0.90, 0.91, 0.91, 1.60, 1.06, 1.46], dtype=np.float64)
    return np.array([0.14, 0.90, 0.91, 0.91, 1.62, 1.06, 1.46], dtype=np.float64)


class MuJoCoFR3PaxiniPrimerBackend(RobotBackend):
    """
    Full 7-DoF Franka FR3 + PaXini DexH15 (GMH15-E) MuJoCo simulation backend for:
      - Scene 2 (`sponge_valve_50ml`): Ø34×110 mm 50 mL blue-sponge spring press-valve bottle
      - Scene 3 (`felt_chisel_120ml`): Ø38×160 mm 120 mL XM-DT15 PP bottle with 15 mm flat wool-felt chisel tip

    Implements the EXACT same `RobotBackend` API (`get_observation`, `send_action`, `stop`) as
    `MuJoCoFR3RH5DG2Backend` and `RealFR3PaxiniH15Backend`!
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        dr_cfg: Optional[PrimerDomainRandomizationConfig] = None,
        update_visuals: bool = True,
        start_mode: str = "in_hand",
        bottle_pickup_xy: Optional[Sequence[float]] = None,
        seed: int = 42,
    ):
        if start_mode not in ("in_hand", "table_upright"):
            raise ValueError(f"Unsupported start_mode: {start_mode}")
        if cfg.task_type not in ("sponge_valve_50ml", "felt_chisel_120ml"):
            raise ValueError(f"MuJoCoFR3PaxiniPrimerBackend requires primer task_type, got {cfg.task_type}")

        self.cfg = cfg
        self.dr = dr_cfg or PrimerDomainRandomizationConfig(enabled=False)
        self.is_felt = cfg.task_type == "felt_chisel_120ml"
        self.update_visuals = update_visuals
        self.start_mode = start_mode
        self.default_bottle_pickup_xy = (
            np.asarray(bottle_pickup_xy, dtype=np.float64)
            if bottle_pickup_xy is not None
            else np.asarray(cfg.pickup_bottle_default_xy_m, dtype=np.float64)
        )
        self.rng = np.random.default_rng(seed)
        self.kin = FR3Kinematics(cfg.fr3_urdf)
        self.hand_mapper = PaxiniH15MotorMapper(cfg.side)
        self.n_hand_joints = 15
        self.n_hand_act = 7
        self.control_dt = 1.0 / float(cfg.policy_hz)
        self.num_stripes = 460 if is_car_glass_workpiece(cfg) else 240

        self._tp_renderer: Optional[mujoco.Renderer] = None
        self._palm_renderer: Optional[mujoco.Renderer] = None
        self._rgb_renderer: Optional[mujoco.Renderer] = None
        self._rgb_renderer_wh: Tuple[int, int] = (0, 0)
        self.enable_palm_camera: bool = bool(getattr(cfg, "enable_palm_ibvs", False) and start_mode == "table_upright")
        self.last_palm_rgb: Optional[np.ndarray] = None
        self.tp_calib: CameraCalibration = get_third_person_calibration(cfg)
        self.tp_detector = ThirdPersonBottleDetector(cfg, self.tp_calib)
        self.last_bottle_detection: Optional[BottleDetection3D] = None
        self.last_tp_rgb: Optional[np.ndarray] = None
        self.last_tp_depth_m: Optional[np.ndarray] = None

        self.plate_z_offset_m = float(self.dr.plate_z_offset_m)
        self.plate_pitch_deg = float(self.dr.plate_pitch_deg)
        self.plate_roll_deg = float(self.dr.plate_roll_deg)
        self.plate_anchor_xyz, self.R_plate = _plate_plane_pose(
            cfg, self.plate_z_offset_m, self.plate_pitch_deg, self.plate_roll_deg
        )

        xml = build_fr3_paxini_primer_xml(
            cfg,
            plate_z_offset_m=self.plate_z_offset_m,
            plate_pitch_deg=self.plate_pitch_deg,
            plate_roll_deg=self.plate_roll_deg,
            num_stripe_dots=self.num_stripes,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.base_geom_friction = self.model.geom_friction.copy()
        self.n_substeps = max(1, int(round(self.control_dt / float(self.model.opt.timestep))))

        # Joint & actuator indices
        self.arm_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in FR3_JOINT_NAMES]
        self.arm_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.arm_jids]
        self.arm_dof_adr = [int(self.model.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_fr3_j{i}") for i in range(1, 8)
        ]
        self.hand_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in self.hand_mapper.joint_names
        ]
        self.hand_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.hand_jids]
        self.hand_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an) for an in self.hand_mapper.actuator_names
        ]

        self.flange_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link8")
        self.flange_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fr3_flange_site")
        self.bottle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        self.tip_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
        self.plate_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "test_plate")
        self.stripe_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"stripe_{i}") for i in range(self.num_stripes)
        ]

        f_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "fr3_ee_force")
        t_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "fr3_ee_torque")
        self.ee_force_adr = int(self.model.sensor_adr[f_id])
        self.ee_torque_adr = int(self.model.sensor_adr[t_id])

        self.tip_geom_ids = {
            "pinky": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_pinky_tip"),
            "ring": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_ring_tip"),
            "middle": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_middle_tip"),
            "index": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_index_tip"),
            "thumb": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_thumb_tip"),
        }
        self.palm_col_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_palm")
        # Realistic PaXini DexH15 material contrast: smooth ABS/Al palm & proximal shells (mu=0.08)
        # vs grippy rubberized silicone PX6AX-GEN3 fingertip domes (mu=1.35) -> preserves calibrated Mode 1+3 transfer!
        tip_gid_set = set(self.tip_geom_ids.values())
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[gid]) or ""
            if bname.startswith(f"{cfg.side}_") and gid not in tip_gid_set:
                self.model.geom_friction[gid, 0] = 0.08
            elif gid in tip_gid_set:
                self.model.geom_friction[gid, 0] = 1.35
        self.base_geom_friction = self.model.geom_friction.copy()

        # Official URDF `*_tactile_link_0` frames (100% identical to Scene 1 & real PaXini Mode 1+3!)
        side_p = cfg.side
        urdf_tac_specs = (
            (f"{side_p}_pinky_link_2",  (0.0089013, -0.0022139, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_ring_link_2",   (0.0089010, -0.0022121, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_middle_link_2", (0.0089000, -0.0022820, 0.0), (-0.20944, -1.5707, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_index_link_2",  (0.0089007, -0.0022127, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
            (f"{side_p}_thumb_link_2",  (0.0193560, -0.0056462, 0.0), (1.4314,   -1.5708, -3.1415), 0.0, 0.00795, 0.01321, 0.02014),
        )
        self._paxini_tac_frames: List[Tuple[int, np.ndarray, np.ndarray, float, float, float, float]] = []
        for bname, xyz, rpy, cx, cy, hx, hy in urdf_tac_specs:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            self._paxini_tac_frames.append(
                (
                    int(bid),
                    np.asarray(xyz, dtype=np.float64),
                    rpy_to_rotmat(float(rpy[0]), float(rpy[1]), float(rpy[2])),
                    float(cx),
                    float(cy),
                    float(hx),
                    float(hy),
                )
            )

        if self.is_felt:
            self.valve_jid = -1
            self.valve_qpos_adr = -1
            self.sponge_gid = -1
            self.felt_gids = (
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_felt_left"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_felt_center"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_felt_right"),
            )
            self.pp_belly_qpos_adr = [
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_pp_belly_{k}")])
                for k in range(2)
            ]
            self.bottle_body_set = {
                self.bottle_bid,
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pp_belly_pos_z"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pp_belly_neg_z"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "felt_patch_left"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "felt_patch_center"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "felt_patch_right"),
            }
        else:
            self.valve_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_sponge_valve")
            self.valve_qpos_adr = int(self.model.jnt_qposadr[self.valve_jid])
            self.sponge_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_sponge_tip")
            self.felt_gids = (-1, -1, -1)
            self.pp_belly_qpos_adr = []
            self.bottle_body_set = {
                self.bottle_bid,
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sponge_valve_head"),
            }

        self.T_flange_hf = make_tf(
            cfg.flange_from_hand_flange_xyz_m,
            quat_wxyz_to_rotmat(cfg.flange_from_hand_flange_wxyz),
        )
        self.T_hf_flange = np.linalg.inv(self.T_flange_hf)

        # Runtime state
        self.sim_time_s = 0.0
        self.stripe_idx = 0
        self.last_stripe_xy = np.array([-10.0, -10.0])
        self.felt_saturation = 0.65  # Scene 3 wool-felt saturation state in [0, 1]
        self.pp_belly_baseline_mm = 0.0
        self.last_tip_pos_m = np.zeros(3, dtype=np.float64)
        self.settled_bottle_in_hf = np.zeros(3, dtype=np.float64)
        self.settled_bottle_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.empty_hand_wrench_tare = np.zeros(6, dtype=np.float64)
        self.episode_tactile_gain = np.ones(5, dtype=np.float64)
        self.episode_tactile_bias = np.zeros(5, dtype=np.float64)
        self.episode_dead_pads = np.zeros(5, dtype=bool)
        self.episode_wrist_bias = np.zeros(3, dtype=np.float64)
        self.episode_wrist_ripple_phase = 0.0
        self.last_arm_ctrl = np.zeros(7, dtype=np.float64)
        self.last_hand_ctrl = np.zeros(7, dtype=np.float64)
        self.last_contact_metrics: Dict[str, float] = {}
        self._avg_tactile_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

        self._calibrate_empty_hand_tare()
        self.reset(start_mode=start_mode, bottle_pickup_xy=bottle_pickup_xy)

    def _read_ee_wrench_base_raw(self) -> np.ndarray:
        f_site = self.data.sensordata[self.ee_force_adr : self.ee_force_adr + 3]
        t_site = self.data.sensordata[self.ee_torque_adr : self.ee_torque_adr + 3]
        R_site = self.data.site_xmat[self.flange_sid].reshape(3, 3)
        return np.concatenate([R_site @ f_site, R_site @ t_site])

    def _calibrate_empty_hand_tare(self):
        mujoco.mj_resetData(self.model, self.data)
        q0 = np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64)
        for i, adr in enumerate(self.arm_qpos_adr):
            self.data.qpos[adr] = q0[i]
            self.data.ctrl[self.arm_act_ids[i]] = q0[i]
        b_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        b_adr = int(self.model.jnt_qposadr[b_jid])
        self.data.qpos[b_adr : b_adr + 3] = [2.5, 2.5, 0.5]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(150):
            mujoco.mj_step(self.model, self.data)
        self.empty_hand_wrench_tare = self._read_ee_wrench_base_raw()

    def _read_tactile_full(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Read exact 5-fingertip PX6AX-GEN3 forces + Mode 3 CoP (u, v) in official URDF `*_tactile_link_0`
        frames (100% aligned with Scene 1 & real PaXini Mode 1+3!), plus palm contact audit force!
        """
        order = ("pinky", "ring", "middle", "index", "thumb")
        g2idx = {self.tip_geom_ids[name]: i for i, name in enumerate(order)}
        fn = np.zeros(5, dtype=np.float64)
        ft = np.zeros(5, dtype=np.float64)
        shear_xy = np.zeros((5, 2), dtype=np.float64)
        cop_num = np.zeros((5, 2), dtype=np.float64)
        cop_den = np.zeros(5, dtype=np.float64)
        f_tip_world = np.zeros((5, 3), dtype=np.float64)
        palm_fn = 0.0
        f6 = np.zeros(6, dtype=np.float64)
        use_dir_mask = bool(self.dr.tactile_directional_pad_mask)

        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            if (b1 not in self.bottle_body_set) and (b2 not in self.bottle_body_set):
                continue

            if g1 == self.palm_col_gid or g2 == self.palm_col_gid:
                mujoco.mj_contactForce(self.model, self.data, ci, f6)
                palm_fn += max(0.0, float(f6[0]))
                continue

            t_idx = g2idx.get(g1, -1)
            sign = 1.0
            if t_idx < 0:
                t_idx = g2idx.get(g2, -1)
                sign = -1.0
            if t_idx < 0:
                continue

            mujoco.mj_contactForce(self.model, self.data, ci, f6)
            # f6 is force exerted by geom1 on geom2 in contact frame; we want force EXERTED BY BOTTLE ON FINGERTIP!
            R_c = con.frame.reshape(3, 3).T
            f_on_g2_world = R_c @ f6[:3]
            f_on_tip_world = -f_on_g2_world if sign > 0 else f_on_g2_world

            bid_t, p_off_t, R_off_t, cx_t, cy_t, hx_t, hy_t = self._paxini_tac_frames[t_idx]
            R_b = self.data.xmat[bid_t].reshape(3, 3)
            p_b = self.data.xpos[bid_t]
            R_tac = R_b @ R_off_t
            p_tac_origin = p_b + R_b @ p_off_t
            # Force exerted BY fingertip ON bottle in `*_tactile_link_0` frame (so normal into bottle is +Z_tac,
            # matching real PX6AX-GEN3 press convention!)
            f_on_bottle_world = -f_on_tip_world
            f_tac = R_tac.T @ f_on_bottle_world
            p_tac = R_tac.T @ (con.pos - p_tac_origin)

            u_loc = float(np.clip((p_tac[0] - cx_t) / max(1e-4, hx_t), -1.0, 1.0))
            v_loc = float(np.clip((p_tac[1] - cy_t) / max(1e-4, hy_t), -1.0, 1.0))

            # Directional palmar dome sensitivity mask
            dir_gain = 1.0
            if use_dir_mask:
                z_back_th = -0.0040 if t_idx == 4 else -0.0020
                if p_tac[2] < z_back_th:
                    dir_gain = 0.05
                elif f_tac[2] < -0.5:
                    dir_gain = 0.08
                else:
                    rad_edge = math.hypot(u_loc, v_loc)
                    if rad_edge > 1.08:
                        dir_gain = max(0.20, 1.0 - (rad_edge - 1.08) * 1.5)

            f_n = max(0.0, float(f_tac[2])) * dir_gain
            # Preserve exact 3D vector scaled by dir_gain so Newton-Euler sum works accurately!
            f_s_x = float(f_tac[0]) * dir_gain
            f_s_y = float(f_tac[1]) * dir_gain
            fn[t_idx] += f_n
            shear_xy[t_idx, 0] += f_s_x
            shear_xy[t_idx, 1] += f_s_y
            f_tip_world[t_idx] += f_on_bottle_world * dir_gain
            w_cop = max(f_n, 0.25 * math.hypot(f_s_x, f_s_y))
            if w_cop > 1e-4:
                cop_num[t_idx, 0] += w_cop * u_loc
                cop_num[t_idx, 1] += w_cop * v_loc
                cop_den[t_idx] += w_cop

        ft = np.linalg.norm(shear_xy, axis=1)
        cop_uv = np.zeros((5, 2), dtype=np.float64)
        cov = np.zeros(5, dtype=np.float64)
        for i in range(5):
            if cop_den[i] > 1e-3:
                cop_uv[i] = np.clip(cop_num[i] / cop_den[i], -1.0, 1.0)
                cov[i] = float(np.clip(0.08 + 0.045 * fn[i], 0.0, 0.92))
        return fn, ft, shear_xy, cop_uv, cov, np.array([palm_fn], dtype=np.float64)

    def _read_true_tip_plate_contact(self) -> Dict[str, float]:
        """Extract exact ground-truth tip-to-plate contact forces & torques from MuJoCo contacts."""
        f6 = np.zeros(6, dtype=np.float64)
        n_plate = self.R_plate[:, 2]
        f_total_world = np.zeros(3, dtype=np.float64)
        f_left = f_center = f_right = 0.0

        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 != self.plate_gid and g2 != self.plate_gid:
                continue
            other = g2 if g1 == self.plate_gid else g1
            if int(self.model.geom_bodyid[other]) not in self.bottle_body_set:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, f6)
            R_c = con.frame.reshape(3, 3).T
            f_on_g2 = R_c @ f6[:3]
            # Force exerted BY plate ON bottle tip (upward along +n_plate)
            f_on_bottle = f_on_g2 if g1 == self.plate_gid else -f_on_g2
            f_total_world += f_on_bottle
            fn_patch = max(0.0, float(np.dot(f_on_bottle, n_plate)))
            if self.is_felt:
                if other == self.felt_gids[0]:
                    f_left += fn_patch
                elif other == self.felt_gids[1]:
                    f_center += fn_patch
                elif other == self.felt_gids[2]:
                    f_right += fn_patch

        f_normal_n = max(0.0, float(np.dot(f_total_world, n_plate)))
        f_tang_vec = f_total_world - f_normal_n * n_plate
        f_tang_n = float(np.linalg.norm(f_tang_vec))

        if self.is_felt:
            valve_disp_mm = 0.0
            pp_comp_mm = float(sum(max(0.0, self.data.qpos[adr]) for adr in self.pp_belly_qpos_adr) * 1000.0)
            # Effective stripe width (mm) from 3 real 5 mm patches
            w_eff = 0.0
            for fp in (f_left, f_center, f_right):
                if fp >= 0.18:
                    w_eff += 5.0 * min(1.0, fp / 0.35)
            # Cross-slope edge balance: 1.0 when both left & right edges contact evenly, 0.0 when one edge lifts!
            edge_sum = f_left + f_right
            edge_bal = (2.0 * min(f_left, f_right) / edge_sum) if edge_sum > 0.25 else 0.0
            both_edges_on = 1.0 if (f_left >= 0.22 and f_right >= 0.22) else 0.0
        else:
            valve_disp_mm = max(0.0, float(self.data.qpos[self.valve_qpos_adr]) * 1000.0)
            pp_comp_mm = 0.0
            edge_bal = 1.0 if f_normal_n >= float(self.cfg.valve_open_force_n) else 0.0
            both_edges_on = 1.0 if f_normal_n >= float(self.cfg.valve_open_force_n) else 0.0
            if f_normal_n < 1.45 or valve_disp_mm < 0.08:
                w_eff = 0.0
            else:
                w_eff = float(np.clip(14.0 + 1.8 * (f_normal_n - 1.5), 14.0, 24.0))

        return {
            "tip_force_n": f_normal_n,
            "tip_tang_force_n": f_tang_n,
            "tip_force_world_x": float(f_total_world[0]),
            "tip_force_world_y": float(f_total_world[1]),
            "tip_force_world_z": float(f_total_world[2]),
            "valve_disp_mm": valve_disp_mm,
            "pp_compress_mm": pp_comp_mm,
            "felt_left_n": f_left,
            "felt_center_n": f_center,
            "felt_right_n": f_right,
            "edge_balance": edge_bal,
            "both_edges_contact": both_edges_on,
            "effective_stripe_width_mm": w_eff,
        }

    def refresh_third_person_detection(self) -> Optional[BottleDetection3D]:
        """Render third-person RGB-D camera and localize the upright Ø34 or Ø38 mm primer bottle."""
        w, h = int(self.cfg.third_person_cam_width), int(self.cfg.third_person_cam_height)
        if self._tp_renderer is None:
            self._tp_renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._tp_renderer.disable_depth_rendering()
        self._tp_renderer.update_scene(self.data, camera="third_person_rgbd")
        rgb = self._tp_renderer.render().copy()
        self._tp_renderer.enable_depth_rendering()
        self._tp_renderer.update_scene(self.data, camera="third_person_rgbd")
        depth = self._tp_renderer.render().copy().astype(np.float32)
        self._tp_renderer.disable_depth_rendering()
        if self.dr.enabled and self.dr.cam_depth_noise_std_m > 0.0:
            depth = np.clip(depth + self.rng.normal(0.0, self.dr.cam_depth_noise_std_m, size=depth.shape).astype(np.float32), 0.1, 5.0)
        self.last_tp_rgb = rgb
        self.last_tp_depth_m = depth
        det = self._detect_small_primer_bottle_rgbd(rgb, depth)
        self.last_bottle_detection = det
        return det

    def _detect_small_primer_bottle_rgbd(self, rgb: np.ndarray, depth_m: np.ndarray) -> BottleDetection3D:
        """
        Real zero-privileged 3D RGB-D localization specialized for Ø34×110 mm / Ø38×160 mm primer bottles
        standing inside `pickup_zone_[xy]_range_m` on `pickup_table_z_m`.
        """
        h, w = depth_m.shape[:2]
        stride = 2
        uu, vv = np.meshgrid(np.arange(0, w, stride), np.arange(0, h, stride))
        z_d = depth_m[::stride, ::stride]
        valid = np.isfinite(z_d) & (z_d > 0.25) & (z_d < 2.2)
        if not np.any(valid):
            return BottleDetection3D(False, np.zeros(2), 0.0, 0.0, np.zeros(3), 0.0, True, 0, 0.0, reason="no_depth")
        u_v = uu[valid].astype(np.float64)
        v_v = vv[valid].astype(np.float64)
        z_v = z_d[valid].astype(np.float64)
        x_c = (u_v - self.tp_calib.cx) * z_v / self.tp_calib.fx
        y_c = (v_v - self.tp_calib.cy) * z_v / self.tp_calib.fy
        pts_c = np.stack([x_c, y_c, z_v], axis=1)
        R_bc = self.tp_calib.T_base_cam_opencv[:3, :3]
        t_bc = self.tp_calib.T_base_cam_opencv[:3, 3]
        pts_b = (R_bc @ pts_c.T).T + t_bc

        x0, x1 = self.cfg.pickup_zone_x_range_m
        y0, y1 = self.cfg.pickup_zone_y_range_m
        tz = float(self.cfg.pickup_table_z_m)
        h_exp = float(self.cfg.tool_length_m)
        r_exp = 0.5 * float(self.cfg.tool_diameter_m)
        in_roi = (
            (pts_b[:, 0] >= x0) & (pts_b[:, 0] <= x1)
            & (pts_b[:, 1] >= y0) & (pts_b[:, 1] <= y1)
            & (pts_b[:, 2] >= tz + 0.014) & (pts_b[:, 2] <= tz + h_exp + 0.035)
        )
        obj_pts = pts_b[in_roi]
        if len(obj_pts) < 18:
            return BottleDetection3D(
                False, np.zeros(2), tz, tz + h_exp, np.array([0.0, 0.0, tz + 0.5 * h_exp]),
                r_exp, True, int(len(obj_pts)), 0.0, reason="few_points",
            )

        # Camera sees the front half-cylinder facing the camera -> shift front-surface XY median inward along ray
        z_max = float(np.percentile(obj_pts[:, 2], 96))
        mid_band = obj_pts[(obj_pts[:, 2] >= tz + 0.22 * h_exp) & (obj_pts[:, 2] <= tz + 0.85 * h_exp)]
        if len(mid_band) < 10:
            mid_band = obj_pts
        surf_xy = np.median(mid_band[:, :2], axis=0)
        ray_xy = surf_xy - self.tp_calib.pos_base_m[:2]
        ray_norm = float(np.linalg.norm(ray_xy))
        ray_u = ray_xy / max(1e-6, ray_norm)
        center_xy = surf_xy + (0.64 * r_exp) * ray_u
        top_z = float(max(tz + 0.5 * h_exp, z_max))
        mid_xyz = np.array([float(center_xy[0]), float(center_xy[1]), tz + 0.5 * min(top_z - tz, h_exp)], dtype=np.float64)

        return BottleDetection3D(
            valid=True,
            center_xy_m=center_xy.astype(np.float64),
            base_z_m=tz,
            top_z_m=top_z,
            midpoint_xyz_m=mid_xyz,
            estimated_radius_m=float(r_exp),
            is_upright=True,
            n_points=int(len(obj_pts)),
            confidence=float(min(1.0, len(obj_pts) / 180.0)),
        )

    def _refresh_palm_camera(self) -> Optional[np.ndarray]:
        if not self.enable_palm_camera:
            return None
        if self._palm_renderer is None:
            self._palm_renderer = mujoco.Renderer(self.model, height=120, width=160)
        self._palm_renderer.update_scene(self.data, camera="cam_dexh15_palm")
        self.last_palm_rgb = self._palm_renderer.render().copy()
        return self.last_palm_rgb

    def reset(
        self,
        start_mode: Optional[str] = None,
        bottle_pickup_xy: Optional[Sequence[float]] = None,
        bottle_yaw_rad: Optional[float] = None,
        randomize: Optional[bool] = None,
    ) -> RobotObservation:
        if start_mode is not None:
            self.start_mode = start_mode
        use_dr = self.dr.enabled if randomize is None else bool(randomize)

        if use_dr:
            self.episode_tactile_gain = self.rng.uniform(*self.dr.tactile_gain_range, size=5)
            self.episode_tactile_bias = self.rng.normal(0.0, self.dr.tactile_bias_std_n, size=5)
            self.episode_dead_pads = np.zeros(5, dtype=bool)
            for idx_dp in self.dr.forced_dead_pads:
                if 0 <= int(idx_dp) < 5:
                    self.episode_dead_pads[int(idx_dp)] = True
            self.episode_wrist_bias = (
                self.rng.normal(0.0, self.dr.wrist_force_bias_std_n, size=3)
                if self.dr.wrist_force_bias_std_n > 0.0
                else np.zeros(3, dtype=np.float64)
            )
            self.episode_wrist_ripple_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.model.geom_friction[:] = self.base_geom_friction
            if abs(self.dr.bottle_friction_scale - 1.0) > 1e-4:
                for gid in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[gid]) in self.bottle_body_set:
                        self.model.geom_friction[gid, 0] = self.base_geom_friction[gid, 0] * float(self.dr.bottle_friction_scale)
            pos_n = self.rng.normal(0.0, self.dr.cam_extrinsic_pos_std_m, size=3)
            rot_n = self.rng.normal(0.0, self.dr.cam_extrinsic_rot_std_rad, size=3)
            self.tp_calib = get_third_person_calibration(self.cfg, extrinsic_pos_noise_m=pos_n, extrinsic_rot_noise_rad=rot_n)
        else:
            self.episode_tactile_gain = np.ones(5, dtype=np.float64)
            self.episode_tactile_bias = np.zeros(5, dtype=np.float64)
            self.episode_dead_pads = np.zeros(5, dtype=bool)
            for idx_dp in self.dr.forced_dead_pads:
                if 0 <= int(idx_dp) < 5:
                    self.episode_dead_pads[int(idx_dp)] = True
            self.episode_wrist_bias = np.zeros(3, dtype=np.float64)
            self.episode_wrist_ripple_phase = 0.0
            self.model.geom_friction[:] = self.base_geom_friction
            if abs(self.dr.bottle_friction_scale - 1.0) > 1e-4:
                for gid in range(self.model.ngeom):
                    if int(self.model.geom_bodyid[gid]) in self.bottle_body_set:
                        self.model.geom_friction[gid, 0] = self.base_geom_friction[gid, 0] * float(self.dr.bottle_friction_scale)
            self.tp_calib = get_third_person_calibration(self.cfg)
        self.tp_detector = ThirdPersonBottleDetector(self.cfg, self.tp_calib)

        mujoco.mj_resetData(self.model, self.data)
        self.sim_time_s = 0.0
        self.stripe_idx = 0
        self.last_stripe_xy = np.array([-10.0, -10.0])
        self.felt_saturation = 0.65
        self.pp_belly_baseline_mm = 0.0
        for gid in self.stripe_gids:
            self.model.geom_rgba[gid, 3] = 0.0
        self.last_bottle_detection = None

        b_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        b_adr = int(self.model.jnt_qposadr[b_jid])

        if self.start_mode == "table_upright":
            q_arm0 = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64).copy()
            for i, adr in enumerate(self.arm_qpos_adr):
                self.data.qpos[adr] = q_arm0[i]
                self.data.ctrl[self.arm_act_ids[i]] = q_arm0[i]
            self.last_arm_ctrl = q_arm0.copy()

            q_open = np.array([0.04, 0.04, 0.04, 0.04, 1.18, 0.04, 0.04], dtype=np.float64)
            q_init_15 = np.array([0.04, 0.04, paxini_pip_to_dip(0.04)] * 4 + [1.18, 0.04, 0.04], dtype=np.float64)
            for i, adr in enumerate(self.hand_qpos_adr):
                self.data.qpos[adr] = q_init_15[i]
            for i, aid in enumerate(self.hand_act_ids):
                self.data.ctrl[aid] = q_open[i]
            self.last_hand_ctrl = q_open.copy()

            bxy = (
                np.asarray(bottle_pickup_xy, dtype=np.float64)
                if bottle_pickup_xy is not None
                else self.default_bottle_pickup_xy.copy()
            )
            # Align chisel width cleanly on pickup yaw for Scene 3 so after 180-deg flip chisel +X_b == +Z_hf!
            if bottle_yaw_rad is not None:
                byaw = float(bottle_yaw_rad)
            elif self.is_felt:
                # At pickup yaw = hand_approach_yaw_rad, R_inv[:, 2] (+Z_hf) points at world angle hand_approach_yaw_rad
                byaw = float(self.cfg.hand_approach_yaw_rad)
            else:
                byaw = 0.0
            R_up = rpy_to_rotmat(0.0, 0.0, byaw) @ rpy_to_rotmat(math.pi, 0.0, 0.0)
            self.data.qpos[b_adr : b_adr + 3] = [
                float(bxy[0]),
                float(bxy[1]),
                float(self.cfg.pickup_table_z_m) + float(self.cfg.tool_length_m) + 0.0005,
            ]
            self.data.qpos[b_adr + 3 : b_adr + 7] = rotmat_to_quat_wxyz(R_up)
            mujoco.mj_forward(self.model, self.data)
            for _ in range(120):
                mujoco.mj_step(self.model, self.data)
            self.refresh_third_person_detection()
        else:
            # Start cleanly pinched in-hand above path origin (`+42 mm` hover above nominal workpiece!)
            traj_init = build_workcell_trajectory(self.cfg)
            origin_xy = get_workcell_path_origin_xy(self.cfg)
            if self.is_felt:
                if isinstance(traj_init, CarGlassPerimeterTrajectory):
                    init_yaw = traj_init.desired_chisel_hand_yaw_rad(0.0, stroke_idx=0)
                else:
                    init_yaw = math.radians(float(self.cfg.path_yaw_deg)) + 0.5 * math.pi
            elif isinstance(traj_init, CarGlassPerimeterTrajectory):
                init_yaw = math.radians(92.0)
            else:
                init_yaw = float(self.cfg.hand_approach_yaw_rad)
            R_hf = desired_hand_flange_rotmat(init_yaw)
            p_tip_grasp_hf = np.asarray(self.cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64)
            p_tip_coat_hf = p_tip_grasp_hf + np.asarray(getattr(self.cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64)
            # +42 mm nominal hover guarantees 100% free-air HOVER_TARE even under ±8 mm offset + ±6° tilt!
            z_start = float(self.cfg.plate_top_z_m) + 0.042
            p_tip_w = np.array([float(origin_xy[0]), float(origin_xy[1]), z_start], dtype=np.float64)
            T_hf = make_tf(p_tip_w - R_hf @ p_tip_coat_hf, R_hf)
            T_flange0 = T_hf @ self.T_hf_flange
            # Spawn bottle at exact grasp frame inside hand (settles right onto p_tip_coat_hf -> dead center on frit!)
            p_bot_spawn_w = T_hf[:3, 3] + R_hf @ p_tip_grasp_hf
            ik0 = self.kin.solve_ik(T_flange0, self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
            if not ik0.success:
                raise RuntimeError(f"Primer initial in_hand IK failed: {ik0}")
            q_arm0 = ik0.q_rad
            for i, adr in enumerate(self.arm_qpos_adr):
                self.data.qpos[adr] = q_arm0[i]
                self.data.ctrl[self.arm_act_ids[i]] = q_arm0[i]
            self.last_arm_ctrl = q_arm0.copy()

            # Initialize hand slightly open then settle precision pinch onto cylinder
            q_pinch = _pinch_in_hand_q7(self.cfg)
            q_init_15 = np.array([0.05, 0.05, paxini_pip_to_dip(0.05)] * 4 + [1.20, 0.15, 0.15], dtype=np.float64)
            for i, adr in enumerate(self.hand_qpos_adr):
                self.data.qpos[adr] = q_init_15[i]

            # Bottle orientation in world:
            #   +Z_b = +Y_hf (vertical up)
            #   For Scene 3: +X_b (15 mm wool-felt chisel width) = +Z_hf (perpendicular to Leg 1 tangent -X_hf!)
            #   For Scene 2: axisymmetric blue sponge (+X_b = +X_hf)
            if self.is_felt:
                R_bot = np.column_stack([R_hf[:, 2], -R_hf[:, 0], R_hf[:, 1]])
            else:
                R_bot = np.column_stack([R_hf[:, 0], R_hf[:, 2], R_hf[:, 1]])
                if np.linalg.det(R_bot) < 0.0:
                    R_bot[:, 1] *= -1.0
            self.data.qpos[b_adr : b_adr + 3] = p_bot_spawn_w
            self.data.qpos[b_adr + 3 : b_adr + 7] = rotmat_to_quat_wxyz(R_bot)
            mujoco.mj_forward(self.model, self.data)

            # Ramp fingers smoothly into pinch while temporarily holding bottle at exact pose, then release free-joint!
            q_open_settle = np.array([0.10, 0.25, 0.25, 0.25, 1.32, 0.25, 0.25], dtype=np.float64)
            b_dadr = int(self.model.jnt_dofadr[b_jid])
            for k in range(440):
                u = min(1.0, k / 160.0)
                qc = q_open_settle + u * (q_pinch - q_open_settle)
                for i, aid in enumerate(self.hand_act_ids):
                    self.data.ctrl[aid] = qc[i]
                if k < 160:
                    self.data.qpos[b_adr : b_adr + 3] = p_bot_spawn_w
                    self.data.qpos[b_adr + 3 : b_adr + 7] = rotmat_to_quat_wxyz(R_bot)
                    self.data.qvel[b_dadr : b_dadr + 6] = 0.0
                mujoco.mj_step(self.model, self.data)
            self.last_hand_ctrl = q_pinch.copy()

        self.last_tip_pos_m = self.data.site_xpos[self.tip_sid].copy()
        self.settled_bottle_quat = self.data.xmat[self.bottle_bid].copy()
        T_hf_now = make_tf(self.data.xpos[self.flange_bid], self.data.xmat[self.flange_bid].reshape(3, 3)) @ self.T_flange_hf
        self.settled_bottle_in_hf = T_hf_now[:3, :3].T @ (self.data.site_xpos[self.tip_sid] - T_hf_now[:3, 3])
        self.last_contact_metrics = self._read_true_tip_plate_contact()
        self._avg_tactile_cache = self._read_tactile_full()
        if self.is_felt:
            self.pp_belly_baseline_mm = float(self.last_contact_metrics.get("pp_compress_mm", 0.0))
        return self.get_observation()

    def _update_painted_stripe(self, tip_pos: np.ndarray, cm: Dict[str, float]) -> None:
        if not self.update_visuals or self.stripe_idx >= self.num_stripes:
            return
        dist = float(np.linalg.norm(tip_pos[:2] - self.last_stripe_xy))
        if dist < 0.0022:
            return
        z_surf, n_p = plate_surface_z_and_normal(tip_pos[:2], self.plate_anchor_xyz, self.R_plate)
        if tip_pos[2] - z_surf > 0.006:
            return

        f_n = cm["tip_force_n"]
        gid = self.stripe_gids[self.stripe_idx]
        p_dot = np.array([tip_pos[0], tip_pos[1], z_surf], dtype=np.float64) + 0.00105 * n_p
        self.model.geom_pos[gid] = p_dot

        if self.is_felt:
            # Align visual rectangular stripe with actual bottle chisel +X_b projected onto plate plane!
            R_b = self.data.xmat[self.bottle_bid].reshape(3, 3)
            x_chisel = R_b[:, 0] - float(np.dot(R_b[:, 0], n_p)) * n_p
            xn = float(np.linalg.norm(x_chisel))
            x_axis = (x_chisel / xn) if xn > 1e-4 else self.R_plate[:, 0]
            y_axis = np.cross(n_p, x_axis)
            y_axis /= max(1e-6, float(np.linalg.norm(y_axis)))
            R_dot = np.column_stack([x_axis, y_axis, n_p])
            self.model.geom_quat[gid] = rotmat_to_quat_wxyz(R_dot)
            w_m = max(0.002, cm["effective_stripe_width_mm"] * 0.001)
            self.model.geom_size[gid] = [0.5 * w_m, 0.0026, 0.00042]
            # Opaque (alpha=1.0) so hardware Z-buffer always draws wet film cleanly ON TOP of matte-black frit!
            if f_n < 0.45 or self.felt_saturation < 0.22:
                rgba = [0.58, 0.60, 0.64, 1.0]
            elif f_n > float(self.cfg.crush_force_limit_n):
                rgba = [0.94, 0.30, 0.14, 1.0]
            elif cm["both_edges_contact"] < 0.5:
                rgba = [0.94, 0.74, 0.18, 1.0]
            else:
                rgba = [0.10, 0.76, 0.92, 1.0]
            self.model.geom_rgba[gid] = rgba
        else:
            self.model.geom_quat[gid] = rotmat_to_quat_wxyz(self.R_plate)
            if f_n < 1.45 or cm["valve_disp_mm"] < 0.08:
                # Dry skip (valve stayed closed!)
                self.model.geom_size[gid] = [0.0055, 0.00038, 0.00038]
                self.model.geom_rgba[gid] = [0.58, 0.60, 0.64, 1.0]
            elif f_n > float(self.cfg.crush_force_limit_n):
                # Crushed sponge / primer puddle overflow
                self.model.geom_size[gid] = [0.0120, 0.00050, 0.00050]
                self.model.geom_rgba[gid] = [0.94, 0.30, 0.14, 1.0]
            else:
                # Optimal pressed-valve wet film!
                r_dot = float(np.clip(0.0078 + 0.00065 * (f_n - 1.6), 0.0078, 0.0102))
                self.model.geom_size[gid] = [r_dot, 0.00045, 0.00045]
                self.model.geom_rgba[gid] = [0.14, 0.74, 0.98, 1.0]

        self.stripe_idx += 1
        self.last_stripe_xy = tip_pos[:2].copy()

    def send_action(self, action: RobotAction) -> None:
        q_arm_tgt = np.asarray(action.q_arm_target, dtype=np.float64)
        q_hand_tgt = np.asarray(action.q_hand_target_rad, dtype=np.float64)
        raw_hand, _ = self.hand_mapper.rad_to_raw(q_hand_tgt, skip_mask=action.hand_skip_mask, clamp=True)
        q_hand_quant = self.hand_mapper.raw_to_rad(
            np.where(raw_hand < 0, self.hand_mapper.rad_to_raw(self.last_hand_ctrl, clamp=True)[0], raw_hand)
        )
        self.last_arm_ctrl = q_arm_tgt.copy()
        self.last_hand_ctrl = q_hand_quant.copy()

        for i, aid in enumerate(self.arm_act_ids):
            self.data.ctrl[aid] = self.last_arm_ctrl[i]
        for i, aid in enumerate(self.hand_act_ids):
            self.data.ctrl[aid] = self.last_hand_ctrl[i]

        prev_tip = self.data.site_xpos[self.tip_sid].copy()
        # Anti-aliased 8-substep tactile readout (models real 820 Hz PX6AX-GEN3 filtering over 50 ms tick;
        # completely eliminates 1-ms MuJoCo constraint-solver micro-spikes!)
        n_avg = min(8, self.n_substeps)
        avg_start = self.n_substeps - n_avg
        fn_acc = np.zeros(5, dtype=np.float64)
        sh_acc = np.zeros((5, 2), dtype=np.float64)
        cop_acc = np.zeros((5, 2), dtype=np.float64)
        cov_acc = np.zeros(5, dtype=np.float64)
        palm_acc = np.zeros(1, dtype=np.float64)
        for sub in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
            if sub >= avg_start:
                fn_s, _, sh_s, cop_s, cov_s, palm_s = self._read_tactile_full()
                fn_acc += fn_s
                sh_acc += sh_s
                cop_acc += cop_s
                cov_acc += cov_s
                palm_acc += palm_s
        inv_n = 1.0 / float(n_avg)
        fn_m = fn_acc * inv_n
        sh_m = sh_acc * inv_n
        ft_m = np.linalg.norm(sh_m, axis=1)
        self._avg_tactile_cache = (fn_m, ft_m, sh_m, cop_acc * inv_n, cov_acc * inv_n, palm_acc * inv_n)
        self.sim_time_s += self.control_dt

        tip_now = self.data.site_xpos[self.tip_sid].copy()
        cm = self._read_true_tip_plate_contact()

        # Scene 3: update felt saturation from travel consumption + net PP belly micro-squeeze above resting pinch!
        if self.is_felt:
            ds_m = float(np.linalg.norm(tip_now[:2] - prev_tip[:2]))
            if cm["tip_force_n"] >= 0.45:
                # Over 455 mm car-glass perimeter (~2.8x L-corner), rate 1.45/m consumes ~0.66 total ->
                # dries out completely (<0.15) without PP belly micro-squeeze pulses, stays rich (>0.50) with tactile feed!
                consume_rate = 1.45 if is_car_glass_workpiece(self.cfg) else 2.40
                self.felt_saturation -= consume_rate * ds_m
            # Track true relaxed PP belly baseline (after initial grasp settle, resting pp drops ~0.24 mm!)
            if self.sim_time_s >= 0.45 and cm["pp_compress_mm"] < self.pp_belly_baseline_mm:
                self.pp_belly_baseline_mm = float(cm["pp_compress_mm"])
            pp_net = max(0.0, cm["pp_compress_mm"] - self.pp_belly_baseline_mm)
            if pp_net > 0.08:
                self.felt_saturation += 4.20 * (pp_net - 0.08) * self.control_dt
            self.felt_saturation = float(np.clip(self.felt_saturation, 0.0, 1.0))
        cm["felt_saturation"] = float(self.felt_saturation)
        self.last_contact_metrics = cm
        self.last_tip_pos_m = tip_now.copy()
        self._update_painted_stripe(tip_now, cm)

    def get_observation(self) -> RobotObservation:
        q_arm = np.array([self.data.qpos[a] for a in self.arm_qpos_adr], dtype=np.float64)
        dq_arm = np.array([self.data.qvel[a] for a in self.arm_dof_adr], dtype=np.float64)
        ee_pos = self.data.xpos[self.flange_bid].copy()
        ee_quat = rotmat_to_quat_wxyz(self.data.xmat[self.flange_bid].reshape(3, 3))

        # External wrench on FR3 flange with realistic FR3 O_F_ext_hat_K motion ripple + bias!
        ee_wrench = self._read_ee_wrench_base_raw() - self.empty_hand_wrench_tare
        if self.dr.enabled:
            ee_wrench[:3] += self.episode_wrist_bias
            if self.dr.wrist_force_ripple_n > 0.0:
                ph = self.episode_wrist_ripple_phase
                t = self.sim_time_s
                rip_z = self.dr.wrist_force_ripple_n * (0.65 * math.sin(2.4 * t + ph) + 0.35 * math.cos(5.1 * t + 0.5 * ph))
                rip_x = 0.6 * self.dr.wrist_force_ripple_n * math.cos(2.0 * t + ph)
                rip_y = 0.6 * self.dr.wrist_force_ripple_n * math.sin(2.9 * t + ph)
                ee_wrench[0] += rip_x
                ee_wrench[1] += rip_y
                ee_wrench[2] += rip_z
            if self.dr.wrist_force_noise_std_n > 0.0:
                ee_wrench[:3] += self.rng.normal(0.0, self.dr.wrist_force_noise_std_n, size=3)
            if self.dr.wrist_torque_noise_std_nm > 0.0:
                ee_wrench[3:] += self.rng.normal(0.0, self.dr.wrist_torque_noise_std_nm, size=3)

        q_hand = np.array([self.data.qpos[a] for a in self.hand_qpos_adr], dtype=np.float64)
        if self.dr.enabled and self.dr.hand_angle_noise_std_rad > 0.0:
            q_hand += self.rng.normal(0.0, self.dr.hand_angle_noise_std_rad, size=15)

        if self._avg_tactile_cache is not None:
            fn, ft, shear_xy, cop_uv, cov, _ = (arr.copy() for arr in self._avg_tactile_cache)
        else:
            fn, ft, shear_xy, cop_uv, cov, _ = self._read_tactile_full()
        # Apply PaXini PX6AX-GEN3 gain/bias/noise + dead pads (Mode 1+3 0.1 N physical resolution!)
        if self.dr.enabled:
            fn = np.maximum(0.0, fn * self.episode_tactile_gain + self.episode_tactile_bias)
            shear_xy = shear_xy * self.episode_tactile_gain[:, None]
            if self.dr.tactile_noise_std_n > 0.0:
                fn = np.maximum(0.0, fn + self.rng.normal(0.0, self.dr.tactile_noise_std_n, size=5))
                shear_xy = shear_xy + self.rng.normal(0.0, 0.7 * self.dr.tactile_noise_std_n, size=(5, 2))
            ft = np.linalg.norm(shear_xy, axis=1)
        if np.any(self.episode_dead_pads):
            fn[self.episode_dead_pads] = 0.0
            ft[self.episode_dead_pads] = 0.0
            shear_xy[self.episode_dead_pads] = 0.0
            cop_uv[self.episode_dead_pads] = 0.0
            cov[self.episode_dead_pads] = 0.0

        palm_rgb = self._refresh_palm_camera() if self.enable_palm_camera else None

        return RobotObservation(
            timestamp_s=self.sim_time_s,
            q_arm=q_arm,
            dq_arm=dq_arm,
            ee_pos_m=ee_pos,
            ee_quat_wxyz=ee_quat,
            ee_wrench_ext_n_nm=ee_wrench,
            q_hand_rad=q_hand,
            touch_normal_n=fn,
            touch_tangential_n=ft,
            palm_normal_n=np.zeros(3, dtype=np.float64),  # Real PaXini DexH15 has NO palm tactile sensor!
            camera_bead_width_mm=None,
            bottle_detection=self.last_bottle_detection,
            third_person_rgb=self.last_tp_rgb,
            third_person_depth_m=self.last_tp_depth_m,
            palm_rgb=palm_rgb,
            touch_cop_uv=cop_uv,
            touch_active_taxels=cov,
            touch_shear_xy_n=shear_xy,
            arm_valid=True,
            hand_valid=True,
            touch_valid=True,
        )

    def get_privileged_state(self) -> Dict[str, object]:
        """Ground-truth simulation diagnostics for evaluation & rendering ONLY (NEVER fed to policies!)."""
        tip_pos = self.data.site_xpos[self.tip_sid].copy()
        T_hf = make_tf(self.data.xpos[self.flange_bid], self.data.xmat[self.flange_bid].reshape(3, 3)) @ self.T_flange_hf
        tip_in_hf = T_hf[:3, :3].T @ (tip_pos - T_hf[:3, 3])
        slip_mm = float(np.linalg.norm(tip_in_hf - self.settled_bottle_in_hf) * 1000.0)
        R_b = self.data.xmat[self.bottle_bid].reshape(3, 3)
        # Angle of bottle axis (+Z_b) relative to plate normal (+n_plate)
        cos_tilt = float(np.clip(np.dot(R_b[:, 2], self.R_plate[:, 2]), -1.0, 1.0))
        tilt_vs_plate_deg = math.degrees(math.acos(cos_tilt))
        _, _, _, _, _, palm_audit = self._read_tactile_full()
        z_surf, _ = plate_surface_z_and_normal(tip_pos[:2], self.plate_anchor_xyz, self.R_plate)
        out: Dict[str, object] = {
            "tip_pos_m": tip_pos,
            "tip_clear_mm": float((tip_pos[2] - z_surf) * 1000.0),
            "bottle_slip_mm": slip_mm,
            "tilt_vs_plate_deg": tilt_vs_plate_deg,
            "bottle_z_axis_world": R_b[:, 2].copy(),
            "palm_contact_n": float(palm_audit[0]),
            "plate_z_offset_mm": float(self.plate_z_offset_m * 1000.0),
            "plate_pitch_deg": float(self.plate_pitch_deg),
            "plate_roll_deg": float(self.plate_roll_deg),
        }
        out.update(self.last_contact_metrics)
        return out

    def render_rgb(self, camera_name: str = "main_cam", width: int = 640, height: int = 480) -> np.ndarray:
        if self._rgb_renderer is None or self._rgb_renderer_wh != (width, height):
            if self._rgb_renderer is not None:
                self._rgb_renderer.close()
            self._rgb_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._rgb_renderer_wh = (width, height)
        self._rgb_renderer.update_scene(self.data, camera=camera_name)
        return self._rgb_renderer.render().copy()

    def stop(self) -> None:
        for attr in ("_tp_renderer", "_palm_renderer", "_rgb_renderer"):
            r = getattr(self, attr, None)
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
                setattr(self, attr, None)
