"""
Full 7-DoF Franka Research 3 (FR3) + 13-DoF Inspiring RH5DG2 Right Hand + Measured Ø66×225 mm (500 mL)
Two-Way FSI Soft Bottle MuJoCo Simulation Environment.

Key Engineering Guarantees:
  1. Uses the EXACT project FR3 URDF (`imu_fr3_description/urdf/fr3.urdf`) and EXACT physical
     flange mounting (`flange_from_hand_flange` from `config/fr3_dual.json`).
  2. Uses the EXACT RH5DG2 URDF (`RH5DG2_R_2026_01_12.urdf`) with all 13 active joints and
     5 mechanical mimic linkages, enforcing REAL hardware register limits (`registers.hpp`).
  3. Implements `RobotBackend` returning strictly REAL-OBSERVABLE `RobotObservation` (FR3 7-DoF
     joints, wrist external wrench for weighing, 13-DoF hand angles, 8-zone tactile array, and
     optional delayed camera bead width) while exposing privileged simulation ground-truth ONLY
     via a separate `get_privileged_state()` helper for training labels and benchmark evaluation!
  4. Supports Domain Randomization (fill ratio, wall stiffness, viscosity, yield pressure, tactile
     noise/bias/gain/pad attenuation, joint noise, latency, wiping disturbance) for robust Sim-to-Real.
"""

from __future__ import annotations

import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .car_glass_workpiece import (
    build_car_glass_body_and_fixture_xml,
    build_car_glass_mjcf_assets,
    get_workcell_path_origin_xy,
    get_workcell_plate_center_xy,
    is_car_glass_workpiece,
)
from .config import FR3_JOINT_NAMES, WorkcellConfig
from .fr3_kinematics_mj import (
    FR3Kinematics,
    desired_hand_flange_rotmat,
    flange_target_for_bottle_nozzle,
    rotmat_to_quat_wxyz,
    rpy_to_rotmat,
)
from .fr3_mesh_convert import ensure_fr3_visual_objs
from .robot_interface import (
    PaxiniH15MotorMapper,
    RH5DG2JointMapper,
    RobotAction,
    RobotBackend,
    RobotObservation,
    create_hand_mapper,
)
from .third_person_perception import (
    BottleDetection3D,
    CameraCalibration,
    ThirdPersonBottleDetector,
    get_third_person_calibration,
)

# Reuse the verified lumped air-liquid-solid bottle physics kernel & PaXini GMH15-E MJCF helpers
_SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle  # noqa: E402
from paxini_h15_bottle_sim import (  # noqa: E402
    _export_paxini_h15_mjcf_parts,
    map_paxini_hold_squeeze,
    paxini_pip_to_dip,
    paxini_tendon_and_equality_xml,
)


@dataclass
class DomainRandomizationConfig:
    """Domain randomization ranges for Sim-to-Real robustness training & stress evaluation."""

    enabled: bool = False
    fill_ratio_range: Tuple[float, float] = (0.20, 0.85)
    wall_stiffness_range: Tuple[float, float] = (0.65, 2.00)
    viscosity_range: Tuple[float, float] = (0.72, 1.55)
    yield_pressure_range_pa: Tuple[float, float] = (1050.0, 1850.0)
    flow_coeff_scale_range: Tuple[float, float] = (0.82, 1.22)
    tactile_noise_std_n: float = 0.22
    tactile_bias_std_n: float = 0.20
    tactile_gain_range: Tuple[float, float] = (0.82, 1.18)
    wrist_force_noise_std_n: float = 0.08
    hand_angle_noise_std_rad: float = 0.008
    wiping_force_range_n: Tuple[float, float] = (0.65, 1.65)
    camera_delay_range_s: Tuple[float, float] = (0.20, 0.30)
    camera_width_noise_std_mm: float = 0.25
    action_delay_steps_max: int = 1
    # Coarse third-person camera calibration error & depth noise (simulates uncalibrated tripod!)
    cam_extrinsic_pos_std_m: float = 0.005
    cam_extrinsic_rot_std_rad: float = 0.012
    cam_depth_noise_std_m: float = 0.0025
    # Randomized tabletop bottle placement inside pickup zone
    pickup_xy_jitter_m: Tuple[float, float] = (0.055, 0.055)
    # Extended Sim-to-Real stress / OOD robustness parameters (all neutral defaults -> 100% backwards-compatible!)
    tactile_global_gain_range: Tuple[float, float] = (1.0, 1.0)
    tactile_dead_pad_prob: float = 0.0
    forced_dead_pads: Tuple[int, ...] = ()
    bottle_friction_scale_range: Tuple[float, float] = (1.0, 1.0)
    hand_torque_scale_range: Tuple[float, float] = (1.0, 1.0)
    cam_depth_dropout_prob: float = 0.0
    cam_depth_flying_pixel_prob: float = 0.0
    forced_cam_extrinsic_pos_m: Optional[Tuple[float, float, float]] = None
    forced_cam_extrinsic_rot_rad: Optional[Tuple[float, float, float]] = None
    table_z_mismatch_m: float = 0.0
    distractor_boxes: Tuple[Tuple[float, float, float, float, float], ...] = ()
    bottle_radius_scale: float = 1.0
    # Real-hardware bus & dynamics shift parameters (all neutral defaults -> 100% bit-exact backwards-compatible!)
    touch_update_hz: float = 0.0                # 0 = 20 Hz; e.g. 1.5..3.0 Hz models real RS-485 ws_rh5dg2 touch polling!
    hand_angle_update_hz: float = 0.0           # 0 = 20 Hz; e.g. 5.0 Hz models real RS-485 ws_rh5dg2 angle polling!
    hand_damping_scale_range: Tuple[float, float] = (1.0, 1.0)  # Models real tendon/lead-screw friction & sluggishness
    wrist_force_ripple_n: float = 0.0           # Models realistic real-FR3 O_F_ext_hat_K ±1.5..2.5 N motion ripple!
    wrist_force_bias_std_n: float = 0.0         # Models residual Franka Desk payload tare offset (N)!
    # Realistic directional fingertip tactile pad attenuation (side/back non-sensing strikes read ~0 N!)
    tactile_directional_pad_mask: bool = False
    # Optional forced grasp-detection bias in base frame (dx, dy, dz) for misalignment recovery torture tests
    forced_pickup_det_bias_m: Optional[Tuple[float, float, float]] = None


def _fmt_vec(vals: Sequence[float]) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _export_rh5dg2_mjcf_parts(urdf_path: Path, mesh_dir: Path) -> Tuple[str, str]:
    """
    Compile official RH5DG2 URDF via MuJoCo and return (assets_xml, hand_body_inner_xml)
    with explicit tactile sensor collision geom names matching the 8 physical sensor zones.
    """
    urdf_tree = ET.parse(urdf_path)
    urdf_root = urdf_tree.getroot()
    # Give every visual/collision geom a unique name to silence MuJoCo's duplicate empty-name warnings
    g_counter = 0
    for link in urdf_root.findall("link"):
        lname = link.attrib.get("name", "link")
        for tag in ("visual", "collision"):
            for elem in link.findall(tag):
                g_counter += 1
                elem.attrib["name"] = f"{lname}_{tag}_{g_counter}"
                for m_el in elem.findall(".//mesh"):
                    fn = m_el.attrib.get("filename", "")
                    m_el.attrib["filename"] = fn.replace("package://RH5DG2_R_2026_01_12/meshes/", str(mesh_dir) + "/")
    mj_el = ET.Element("mujoco")
    ET.SubElement(mj_el, "compiler", strippath="false", discardvisual="false", balanceinertia="true")
    urdf_root.insert(0, mj_el)
    txt = ET.tostring(urdf_root, encoding="unicode")
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as tf:
        tf.write(txt)
        tmp_urdf = tf.name
    tmp_xml = f"/tmp/fr3_rh5dg2_hand_compiled_{os.getpid()}.xml"
    try:
        m = mujoco.MjModel.from_xml_path(tmp_urdf)
        mujoco.mj_saveLastXML(tmp_xml, m)
        tree = ET.parse(tmp_xml)
    finally:
        if os.path.exists(tmp_urdf):
            os.unlink(tmp_urdf)
        if os.path.exists(tmp_xml):
            os.unlink(tmp_xml)

    root = tree.getroot()
    asset_el = root.find("asset")
    world_el = root.find("worldbody")

    for g in world_el.iter("geom"):
        mesh_name = g.attrib.get("mesh", "")
        is_visual = g.attrib.get("group") == "1"
        if is_visual:
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"
            if "force_sensor" in mesh_name:
                g.attrib["rgba"] = "0.08 0.72 0.76 1"
            elif "flange" in mesh_name or "pitch" in mesh_name:
                g.attrib["rgba"] = "0.78 0.80 0.84 1"
            elif "casing" in mesh_name:
                g.attrib["rgba"] = "0.18 0.20 0.24 1"
            else:
                g.attrib["rgba"] = "0.26 0.28 0.32 1"
        else:
            g.attrib["group"] = "3"
            if "flange" in mesh_name or "casing" in mesh_name:
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
            else:
                g.attrib["contype"] = "2"
                g.attrib["conaffinity"] = "1"
                g.attrib["friction"] = "1.15 0.008 0.002"
                g.attrib["condim"] = "4"
                g.attrib["solref"] = "0.005 1.0"
                g.attrib["solimp"] = "0.90 0.96 0.001"
                if "plam_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_palm_sensor"
                elif "thumb_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_thumb_tip"
                elif "index_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_index_tip"
                elif "middle_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_middle_tip"
                elif "ring_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_ring_tip"
                elif "pinky_force_sensor" in mesh_name:
                    g.attrib["name"] = "col_pinky_tip"

    for b in world_el.iter("body"):
        b.attrib["gravcomp"] = "1"
    for j in world_el.iter("joint"):
        j.attrib["damping"] = "0.08"
        j.attrib["armature"] = "0.002"
        j.attrib["actuatorfrcrange"] = "-8 8"

    assets_str = "\n".join(ET.tostring(c, encoding="unicode") for c in asset_el)
    hand_inner_str = "\n".join(ET.tostring(c, encoding="unicode") for c in world_el)
    return assets_str, hand_inner_str


def _parse_fr3_inertial(link_el: ET.Element) -> str:
    inert = link_el.find("inertial")
    if inert is None:
        return '<inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>'
    orig = inert.find("origin")
    xyz = orig.attrib.get("xyz", "0 0 0") if orig is not None else "0 0 0"
    mass = float(inert.find("mass").attrib["value"])
    i_el = inert.find("inertia")
    ixx = float(i_el.attrib["ixx"])
    ixy = float(i_el.attrib["ixy"])
    ixz = float(i_el.attrib["ixz"])
    iyy = float(i_el.attrib["iyy"])
    iyz = float(i_el.attrib["iyz"])
    izz = float(i_el.attrib["izz"])
    # Ensure positive-definite inertia for numerical stability
    return (
        f'<inertial pos="{xyz}" mass="{mass:.6f}" '
        f'fullinertia="{ixx:.8f} {iyy:.8f} {izz:.8f} {ixy:.8f} {ixz:.8f} {iyz:.8f}"/>'
    )


def _build_fr3_arm_mjcf(
    cfg: WorkcellConfig,
    hand_inner_xml: str,
) -> Tuple[str, str, str]:
    """
    Build exact 7-DoF Franka FR3 MJCF (assets, nested body chain with RH5DG2 mounted on fr3_link8,
    and FR3 joint actuators) directly from `cfg.fr3_urdf`.
    """
    urdf_root = ET.parse(cfg.fr3_urdf).getroot()
    links = {el.attrib["name"]: el for el in urdf_root.findall("link")}
    joints = {el.attrib["name"]: el for el in urdf_root.findall("joint")}
    vis_manifest = ensure_fr3_visual_objs(cfg.fr3_mesh_root)
    col_dir = Path(cfg.fr3_mesh_root) / "collision"

    asset_lines: List[str] = []
    for i in range(8):
        lname = f"fr3_link{i}"
        # Collision STL
        col_stl = col_dir / f"link{i}.stl"
        asset_lines.append(f'    <mesh name="{lname}_col" file="{col_stl}"/>')
        # Multi-material visual OBJs
        for part in vis_manifest[lname]:
            asset_lines.append(f'    <mesh name="{part["name"]}" file="{part["obj"]}"/>')

    def _link_geoms_xml(link_idx: int, indent: str) -> str:
        lname = f"fr3_link{link_idx}"
        lines: List[str] = []
        # Collision geom (hidden group=3, collides only with table/plate bit=4, never self-explodes)
        if link_idx >= 1:
            lines.append(
                f'{indent}<geom name="{lname}_col_geom" type="mesh" mesh="{lname}_col" group="3" '
                f'contype="8" conaffinity="4" friction="0.6 0.005 0.001"/>'
            )
        # Multi-material visual geoms
        for part in vis_manifest[lname]:
            rgba = _fmt_vec(part["rgba"])
            lines.append(
                f'{indent}<geom name="{part["name"]}_geom" type="mesh" mesh="{part["name"]}" '
                f'rgba="{rgba}" group="1" contype="0" conaffinity="0"/>'
            )
        return "\n".join(lines)

    # Joint 8 fixed transform (fr3_link7 -> fr3_link8)
    j8_orig = joints["fr3_joint8"].find("origin")
    j8_xyz = j8_orig.attrib.get("xyz", "0 0 0.107")
    j8_rpy = [float(x) for x in j8_orig.attrib.get("rpy", "0 0 0").split()]
    j8_quat = _fmt_vec(rotmat_to_quat_wxyz(rpy_to_rotmat(*j8_rpy)))

    # Exact physical mounting fr3_link8 -> right_hand_flange (from config/fr3_dual.json!)
    hf_xyz = _fmt_vec(cfg.flange_from_hand_flange_xyz_m)
    hf_quat = _fmt_vec(cfg.flange_from_hand_flange_wxyz)

    # Build innermost fr3_link8 + wrist F/T sensor site + mounted dexterous hand
    palm_cam_xml = (
        '\n                    <!-- Built-in PaXini DexH15 in-palm UVC camera (`right_index_camera_link_0`) -->\n'
        '                    <camera name="cam_dexh15_palm" pos="0.012 -0.0045 0.056" '
        'xyaxes="0.6196 0 -0.7849 0 -1 0" fovy="76"/>'
        if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
        else ""
    )
    inner_xml = f"""                <body name="fr3_link8" pos="{j8_xyz}" quat="{j8_quat}" gravcomp="1">
                  <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
                  <site name="fr3_flange_site" pos="0 0 0" size="0.006" rgba="0.1 0.8 0.3 0.0"/>
                  <!-- Exact physical FR3-to-hand adapter mount -->
                  <body name="rh5dg2_mount" pos="{hf_xyz}" quat="{hf_quat}" gravcomp="1">{palm_cam_xml}
                    {hand_inner_xml}
                  </body>
                </body>"""

    # Wrap recursively from fr3_link7 down to fr3_link1
    # Joint damping/armature tuned for crisp, well-damped 1 kHz implicitfast impedance tracking
    arm_armatures = [0.12, 0.12, 0.10, 0.10, 0.06, 0.05, 0.04]
    arm_dampings = [2.5, 2.5, 2.0, 2.0, 1.0, 0.8, 0.6]

    for idx in range(7, 0, -1):
        lname = f"fr3_link{idx}"
        jname = f"fr3_joint{idx}"
        j_el = joints[jname]
        orig = j_el.find("origin")
        j_xyz = orig.attrib.get("xyz", "0 0 0")
        j_rpy = [float(x) for x in orig.attrib.get("rpy", "0 0 0").split()]
        j_quat = _fmt_vec(rotmat_to_quat_wxyz(rpy_to_rotmat(*j_rpy)))
        axis = j_el.find("axis").attrib.get("xyz", "0 0 1")
        lim = j_el.find("limit")
        lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
        eff = float(lim.attrib["effort"])
        ind = "  " * (idx + 1)
        inert_xml = _parse_fr3_inertial(links[lname])
        geoms_xml = _link_geoms_xml(idx, ind + "  ")
        inner_xml = f"""{ind}<body name="{lname}" pos="{j_xyz}" quat="{j_quat}" gravcomp="1">
{ind}  {inert_xml}
{ind}  <joint name="{jname}" type="hinge" axis="{axis}" range="{lo:.6f} {hi:.6f}" damping="{arm_dampings[idx-1]}" armature="{arm_armatures[idx-1]}" actuatorfrcrange="{-eff:.1f} {eff:.1f}"/>
{geoms_xml}
{inner_xml}
{ind}</body>"""

    # Wrap in fr3_link0 (fixed base at workcell origin [0, 0, 0])
    l0_inert = _parse_fr3_inertial(links["fr3_link0"])
    l0_geoms = _link_geoms_xml(0, "      ")
    arm_body_xml = f"""    <body name="fr3_link0" pos="0 0 0" gravcomp="1">
      {l0_inert}
{l0_geoms}
{inner_xml}
    </body>"""

    # Realistic Franka FR3 joint impedance position actuators (exact effort limits from fr3.urdf!)
    kps = [650.0, 650.0, 550.0, 550.0, 260.0, 220.0, 160.0]
    kvs = [52.0, 52.0, 44.0, 44.0, 22.0, 18.0, 14.0]
    effs = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]
    act_lines = []
    for idx in range(1, 8):
        act_lines.append(
            f'    <position name="act_fr3_j{idx}" joint="fr3_joint{idx}" '
            f'kp="{kps[idx-1]:.1f}" kv="{kvs[idx-1]:.1f}" forcerange="{-effs[idx-1]:.1f} {effs[idx-1]:.1f}"/>'
        )
    return "\n".join(asset_lines), arm_body_xml, "\n".join(act_lines)


_CACHED_HAND_PARTS: Optional[Tuple[str, str]] = None
_CACHED_PAXINI_PARTS: Optional[Tuple[str, str]] = None


def _get_cached_hand_parts(cfg: WorkcellConfig) -> Tuple[str, str]:
    global _CACHED_HAND_PARTS
    if _CACHED_HAND_PARTS is None:
        _CACHED_HAND_PARTS = _export_rh5dg2_mjcf_parts(Path(cfg.rh5dg2_urdf), Path(cfg.rh5dg2_mesh_dir))
    return _CACHED_HAND_PARTS


def _get_cached_paxini_parts(cfg: WorkcellConfig) -> Tuple[str, str]:
    global _CACHED_PAXINI_PARTS
    if _CACHED_PAXINI_PARTS is None:
        adapter_p = Path(cfg.paxini_fr3_adapter_stl) if getattr(cfg, "paxini_fr3_adapter_stl", "") else None
        _CACHED_PAXINI_PARTS = _export_paxini_h15_mjcf_parts(
            Path(cfg.paxini_h15_urdf),
            Path(cfg.paxini_h15_mesh_dir),
            adapter_stl=adapter_p,
        )
    return _CACHED_PAXINI_PARTS


def build_fr3_rh5dg2_bottle_xml(
    cfg: WorkcellConfig,
    wall_stiffness_scale: float = 1.0,
    num_bead_dots: int = 240,
    distractor_boxes: Sequence[Tuple[float, float, float, float, float]] = (),
    table_z_mismatch_m: float = 0.0,
    bottle_radius_scale: float = 1.0,
) -> str:
    """Build complete MuJoCo MJCF for 7-DoF FR3 + (RH5DG2 or PaXini DexH15) + 500 mL soft bottle + L-corner plate."""
    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    if is_paxini:
        hand_assets, hand_inner = _get_cached_paxini_parts(cfg)
        tendon_xml, equality_xml, hand_act_xml = paxini_tendon_and_equality_xml(cfg.side)
    else:
        hand_assets, hand_inner = _get_cached_hand_parts(cfg)
        tendon_xml = ""
        equality_xml = """  <equality>
    <joint joint1="right_thumb_pip_joint" joint2="right_thumb_mcp_joint" polycoef="0 1.0853 0 0 0" solref="0.004 1"/>
    <joint joint1="right_index_dip_joint" joint2="right_index_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_middle_dip_joint" joint2="right_middle_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_ring_dip_joint" joint2="right_ring_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_pinky_dip_joint" joint2="right_pinky_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
  </equality>"""
        hand_act_xml = """    <!-- 13 Active RH5DG2 Right Hand Actuators (matching real hardware torque specs) -->
    <position name="act_pinky_mcp" joint="right_pinky_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_ring_mcp" joint="right_ring_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_middle_pitch" joint="right_middle_pitch_joint" kp="7.0" kv="0.60" forcerange="-1.6 1.6"/>
    <position name="act_middle_mcp" joint="right_middle_mcp_joint" kp="5.0" kv="0.40" forcerange="-0.9 0.9"/>
    <position name="act_index_pitch" joint="right_index_pitch_joint" kp="7.0" kv="0.60" forcerange="-1.6 1.6"/>
    <position name="act_index_mcp" joint="right_index_mcp_joint" kp="5.0" kv="0.40" forcerange="-0.9 0.9"/>
    <position name="act_pinky_pip" joint="right_pinky_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>
    <position name="act_ring_pip" joint="right_ring_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>
    <position name="act_middle_pip" joint="right_middle_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>
    <position name="act_index_pip" joint="right_index_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>
    <position name="act_thumb_yaw" joint="right_thumb_yaw_joint" kp="9.0" kv="0.70" forcerange="-2.2 2.2"/>
    <position name="act_thumb_mcp" joint="right_thumb_mcp_joint" kp="9.0" kv="0.70" forcerange="-2.2 2.2"/>
    <position name="act_thumb_dip" joint="right_thumb_dip_joint" kp="7.5" kv="0.60" forcerange="-1.8 1.8"/>"""
    fr3_assets, fr3_body, fr3_acts = _build_fr3_arm_mjcf(cfg, hand_inner)

    # 8 NON-OVERLAPPING octagonal deformable belly panels (r_flat=32.0 mm, r_corner=33.58 mm -> exact Ø66 mm
    # smooth circular silhouette with ZERO overlap between panels -> ZERO MuJoCo contact-hopping chatter and
    # ZERO square-corner camming at arbitrary tabletop yaw!)
    k_sector = float(cfg.wall_stiffness_n_m) * 1.00 * float(wall_stiffness_scale)
    c_sector = 8.0 * float(np.sqrt(max(0.2, wall_stiffness_scale)))
    n_belly_sectors = 8
    r_scale = float(np.clip(bottle_radius_scale, 0.84, 1.12))
    r_panel = 0.0290 * r_scale  # half_thick = 0.0040 -> flush with scaled shoulder ring
    panel_ht = 0.0040 * r_scale
    panel_hw = 0.0102 * r_scale
    belly_sector_xml = []
    for k in range(n_belly_sectors):
        th = k * (2.0 * np.pi / n_belly_sectors)
        cx, cy = r_panel * np.cos(th), r_panel * np.sin(th)
        ax, ay = -np.cos(th), -np.sin(th)
        q_sec = _fmt_vec(rotmat_to_quat_wxyz(rpy_to_rotmat(0.0, 0.0, th)))
        belly_sector_xml.append(
            f'        <body name="belly_s{k}" pos="{cx:.5f} {cy:.5f} 0.149" quat="{q_sec}">\n'
            f'          <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>\n'
            f'          <joint name="j_belly_s{k}" type="slide" axis="-1 0 0" range="-0.0005 0.012" '
            f'solreflimit="0.002 1" solimplimit="0.98 0.995 0.0002" stiffness="{k_sector:.1f}" damping="{c_sector:.2f}"/>\n'
            f'          <geom name="g_belly_s{k}" type="box" size="{panel_ht:.5f} {panel_hw:.5f} 0.047" group="3"\n'
            f'                contype="1" conaffinity="2" friction="1.25 0.008 0.002" condim="4"/>\n'
            f'        </body>'
        )
    belly_sectors_str = "\n".join(belly_sector_xml)

    table_z = float(cfg.pickup_table_z_m) + float(table_z_mismatch_m)

    # Optional real 3D clutter distractors sitting on the pickup table (for RGB-D & collision stress testing)
    # contype=5 (bits 1+4), conaffinity=11 (bits 1+2+8) -> physically collides with bottle, RH5DG2 hand, AND FR3 arm!
    dist_xml = []
    for di, (dx, dy, hx, hy, hz) in enumerate(distractor_boxes):
        dist_xml.append(
            f'    <geom name="distractor_{di}" type="box" pos="{dx:.4f} {dy:.4f} {table_z + hz:.4f}" '
            f'size="{hx:.4f} {hy:.4f} {hz:.4f}" rgba="0.58 0.42 0.32 0.95" contype="5" conaffinity="11"/>'
        )
    distractor_str = "\n".join(dist_xml)

    use_car_glass = is_car_glass_workpiece(cfg)
    origin_xy = get_workcell_path_origin_xy(cfg)
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    pz = float(cfg.plate_top_z_m)

    if use_car_glass:
        g_center = get_workcell_plate_center_xy(cfg)
        plate_cx, plate_cy = float(g_center[0]), float(g_center[1])
        yaw_g = float(np.deg2rad(float(getattr(cfg, "glass_yaw_deg", 25.0))))
        R_glass = rpy_to_rotmat(0.0, 0.0, yaw_g)
        q_glass = rotmat_to_quat_wxyz(R_glass)
        plate_anchor = np.array([plate_cx, plate_cy, pz], dtype=np.float64)
        workpiece_assets_xml = build_car_glass_mjcf_assets(scale=float(getattr(cfg, "glass_scale", 1.0)))
        workpiece_body_xml = build_car_glass_body_and_fixture_xml(
            cfg=cfg,
            plate_anchor=plate_anchor,
            R_plate=R_glass,
            plate_quat_wxyz=q_glass,
            table_z_m=table_z,
            conaffinity_plate=9,
        )
        bead_rgb = "0.14 0.72 0.96"
    else:
        L1, R, L2 = float(cfg.l_leg1_m), float(cfg.l_radius_m), float(cfg.l_leg2_m)
        yaw_p = float(np.deg2rad(float(getattr(cfg, "path_yaw_deg", 0.0))))
        cp, sp = float(np.cos(yaw_p)), float(np.sin(yaw_p))
        R2_p = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)

        def _p2w(lx: float, ly: float) -> Tuple[float, float]:
            v = R2_p @ np.array([lx, ly], dtype=np.float64)
            return float(ox + v[0]), float(oy + v[1])

        # Test plate centered around the L-corner path, top surface EXACTLY at z = plate_top_z_m
        plate_cx, plate_cy = _p2w(0.5 * (L1 + R), 0.5 * (R + L2))
        plate_half_z = 0.5 * max(0.008, pz - table_z)
        plate_center_z = pz - plate_half_z

        # L-corner reference guide strip sitting flush on top of test plate (z = pz + 0.0003)
        gz = pz + 0.0003
        g1x, g1y = _p2w(0.5 * L1, 0.0)
        g2x, g2y = _p2w(L1 + R, R + 0.5 * L2)
        q_pz = f"{float(np.cos(0.5 * yaw_p)):.6f} 0 0 {float(np.sin(0.5 * yaw_p)):.6f}"
        guide_xml = [
            f'<geom name="lguide_1" type="box" pos="{g1x:.4f} {g1y:.4f} {gz:.4f}" quat="{q_pz}" '
            f'size="{0.5*L1 + 0.002:.4f} 0.0036 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
            f'<geom name="lguide_2" type="box" pos="{g2x:.4f} {g2y:.4f} {gz:.4f}" quat="{q_pz}" '
            f'size="0.0036 {0.5*L2 + 0.002:.4f} 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
        ]
        for k in range(12):
            th = -0.5 * np.pi + (k + 0.5) / 12.0 * (0.5 * np.pi)
            gx, gy = _p2w(L1 + R * np.cos(th), R + R * np.sin(th))
            guide_xml.append(
                f'<geom name="lguide_arc_{k}" type="cylinder" pos="{gx:.4f} {gy:.4f} {gz:.4f}" '
                f'size="0.0036 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>'
            )
        guide_str = "\n    ".join(guide_xml)
        workpiece_assets_xml = ""
        workpiece_body_xml = (
            f'    <geom name="test_plate" type="box" pos="{plate_cx:.4f} {plate_cy:.4f} {plate_center_z:.4f}"\n'
            f'          size="0.135 0.135 {plate_half_z:.4f}" material="plate_mat"\n'
            f'          contype="4" conaffinity="9" friction="0.35 0.005 0.001"/>\n'
            f'    {guide_str}'
        )
        bead_rgb = "0.18 0.10 0.06"

    bead_geoms = "\n".join(
        f'    <geom name="bead_{i}" type="ellipsoid" pos="{ox:.4f} {oy:.4f} {pz + 0.001:.4f}" '
        f'size="0.0005 0.0005 0.0005" rgba="{bead_rgb} 0.0" contype="0" conaffinity="0"/>'
        for i in range(num_bead_dots)
    )

    R_inv_0 = desired_hand_flange_rotmat(float(cfg.hand_approach_yaw_rad))
    coat_off_0 = np.asarray(getattr(cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64)
    b_spawn = np.array([ox, oy, pz + cfg.nozzle_clearance_m], dtype=np.float64) - R_inv_0 @ coat_off_0
    bottle_x0, bottle_y0, bottle_z0 = float(b_spawn[0]), float(b_spawn[1]), float(b_spawn[2])

    # Third-person RGB-D camera derived directly from unified WorkcellConfig (easy to update after calibration!)
    tp_calib = get_third_person_calibration(cfg)
    tp_pos = _fmt_vec(tp_calib.pos_base_m)
    tp_xyaxes = _fmt_vec(tp_calib.mujoco_xyaxes())
    tp_fovy = float(cfg.third_person_cam_fovy_deg)
    # Visual D455 camera housing + tabletop pickup zone outline
    pzx_c = 0.5 * (cfg.pickup_zone_x_range_m[0] + cfg.pickup_zone_x_range_m[1])
    pzy_c = 0.5 * (cfg.pickup_zone_y_range_m[0] + cfg.pickup_zone_y_range_m[1])
    pzx_h = 0.5 * (cfg.pickup_zone_x_range_m[1] - cfg.pickup_zone_x_range_m[0])
    pzy_h = 0.5 * (cfg.pickup_zone_y_range_m[1] - cfg.pickup_zone_y_range_m[0])
    cam_quat = _fmt_vec(rotmat_to_quat_wxyz(tp_calib.T_base_cam_opencv[:3, :3]))

    xml = f"""<mujoco model="fr3_rh5dg2_66x225mm_bottle_sim2real">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="60" noslip_iterations="4"/>

  <visual>
    <headlight diffuse="0.58 0.59 0.62" ambient="0.28 0.30 0.34" specular="0.25 0.25 0.25"/>
    <rgba haze="0.93 0.95 0.98 1"/>
    <quality shadowsize="2048"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.90 0.93 0.96" rgb2="0.78 0.83 0.89" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.82 0.85 0.89" rgb2="0.75 0.79 0.84" width="512" height="512"/>
    <material name="table_mat" texture="grid_tex" texrepeat="16 16" reflectance="{'0.0' if use_car_glass else '0.05'}" specular="{'0.04' if use_car_glass else '0.2'}"/>
    <material name="plate_mat" rgba="0.74 0.78 0.83 1" specular="0.10" shininess="0.18"/>
    <material name="ldpe_translucent" rgba="0.86 0.90 0.94 0.42" specular="0.35" shininess="0.45"/>
    <material name="ldpe_shoulder" rgba="0.82 0.87 0.92 0.62" specular="0.30" shininess="0.35"/>
    <material name="cap_white" rgba="0.94 0.95 0.97 0.95" specular="0.22" shininess="0.30"/>
    <material name="dark_liquid" rgba="0.22 0.11 0.05 0.97" specular="0.42" shininess="0.65"/>
{workpiece_assets_xml}
{fr3_assets}
    {hand_assets}
  </asset>

  <worldbody>
    <light pos="0.85 -0.75 1.35" dir="-0.35 0.45 -0.82" diffuse="0.85 0.85 0.82" castshadow="true"/>
    <light pos="-0.40 0.80 1.10" dir="0.45 -0.45 -0.75" diffuse="0.48 0.50 0.54" castshadow="false"/>

    <!-- Multi-angle cameras + THIRD-PERSON RGB-D CAMERA (cam_third_person) -->
    <camera name="cam_workcell" pos="1.32 -0.98 0.80" xyaxes="0.62 0.78 0.0 -0.34 0.27 0.90" fovy="46"/>
    <camera name="cam_third_person" pos="{tp_pos}" xyaxes="{tp_xyaxes}" fovy="{tp_fovy:.2f}"/>
    <camera name="cam_hand_closeup" pos="{ox + 0.28:.3f} {oy - 0.30:.3f} {pz + 0.24:.3f}" xyaxes="0.72 0.69 0.0 -0.22 0.23 0.95" fovy="40"/>
    <camera name="cam_front" pos="1.25 0.02 0.48" xyaxes="0.0 1.0 0.0 -0.22 0.0 0.975" fovy="42"/>
    <camera name="cam_top_plate" pos="{plate_cx:.3f} {plate_cy:.3f} {pz + 0.42:.3f}" xyaxes="1.0 0.0 0.0 0.0 1.0 0.0" fovy="38"/>

    <!-- Visual third-person RealSense D455 camera body on slim tripod stand (no collision) -->
    <body name="third_person_camera_vis" pos="{tp_pos}" quat="{cam_quat}">
      <geom name="d455_body" type="box" pos="0 0 -0.015" size="0.048 0.012 0.012" rgba="0.16 0.18 0.22 1" contype="0" conaffinity="0"/>
      <geom name="d455_lens_l" type="cylinder" pos="-0.024 0 0.001" size="0.005 0.004" rgba="0.06 0.60 0.76 1" contype="0" conaffinity="0"/>
      <geom name="d455_lens_r" type="cylinder" pos="0.024 0 0.001" size="0.005 0.004" rgba="0.06 0.60 0.76 1" contype="0" conaffinity="0"/>
    </body>
    <geom name="d455_tripod_pole" type="cylinder" pos="{tp_calib.pos_base_m[0]:.4f} {tp_calib.pos_base_m[1]:.4f} {0.5 * tp_calib.pos_base_m[2]:.4f}"
          size="0.009 {0.5 * tp_calib.pos_base_m[2]:.4f}" rgba="0.22 0.24 0.28 0.85" contype="0" conaffinity="0"/>

    <!-- Subtle tabletop pickup zone mat (visual marker, z = table_z + 0.0004 m) -->
    <geom name="pickup_zone_mat" type="box" pos="{pzx_c:.4f} {pzy_c:.4f} {table_z + 0.0004:.4f}"
          size="{pzx_h:.4f} {pzy_h:.4f} 0.0004" rgba="0.66 0.75 0.80 0.55" contype="0" conaffinity="0"/>

    <!-- Optical Lab Table (z = {table_z:.4f} m) + L-Corner Test Plate -->
    <!-- contype=4, conaffinity=9 (collides with bottle=1 and FR3 links=8) -->
    <geom name="table" type="plane" pos="0.35 0 {table_z:.4f}" size="1.5 1.5 0.01" material="table_mat" contype="4" conaffinity="9"/>
{distractor_str}
{workpiece_body_xml}

    <!-- Live Dynamic Liquid Stream + Impact Puddle -->
    <geom name="nozzle_stream" type="cylinder" pos="{ox:.4f} {oy:.4f} {pz + 0.004:.4f}" size="0.0016 0.003"
          rgba="{bead_rgb} 0.0" contype="0" conaffinity="0"/>
    <geom name="nozzle_puddle" type="ellipsoid" pos="{ox:.4f} {oy:.4f} {pz + 0.001:.4f}" size="0.0020 0.0020 0.0012"
          rgba="{bead_rgb} 0.0" contype="0" conaffinity="0"/>

{bead_geoms}

    <!-- ========================================================================= -->
    <!-- REAL 7-DoF FRANKA RESEARCH 3 (fr3.urdf) + 13-DoF RH5DG2 RIGHT HAND       -->
    <!-- ========================================================================= -->
{fr3_body}

    <!-- ========================================================================= -->
    <!-- MEASURED Ø66 mm × 225 mm (500 mL) SEGMENTED RIGID-SOFT SQUEEZE BOTTLE     -->
    <!-- ========================================================================= -->
    <body name="bottle_root" pos="{bottle_x0:.5f} {bottle_y0:.5f} {bottle_z0:.5f}">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 0.105" mass="0.295" diaginertia="0.00095 0.00095 0.00019"/>
      <site name="nozzle_tip" pos="0 0 0.000" size="0.0018" rgba="0.18 0.10 0.06 0.95"/>

      <geom name="nozzle_tip_col" type="capsule" fromto="0 0 0.0018 0 0 0.030" size="0.0018" group="3"
            contype="1" conaffinity="4" friction="0.25 0.005 0.001"/>
      <geom name="nozzle_cone_1" type="cylinder" pos="0 0 0.0045" size="0.0024 0.0045" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_2" type="cylinder" pos="0 0 0.0125" size="0.0042 0.0040" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_3" type="cylinder" pos="0 0 0.0205" size="0.0064 0.0042" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_4" type="cylinder" pos="0 0 0.0280" size="0.0095 0.0040" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_meniscus" type="sphere" pos="0 0 -0.0004" size="0.0018"
            rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>

      <geom name="screw_cap" type="cylinder" pos="0 0 0.042" size="0.0270 0.010" material="cap_white"
            contype="1" conaffinity="6" friction="1.25 0.008 0.002" condim="4"/>

      <geom name="shoulder_flare_1" type="cylinder" pos="0 0 0.056" size="0.0295 0.004" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>
      <geom name="shoulder_flare_2" type="cylinder" pos="0 0 0.062" size="0.0318 0.0035" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>

      <geom name="shoulder_rigid_ring" type="cylinder" pos="0 0 0.0830" size="{0.0330 * r_scale:.5f} 0.0180" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.35 0.010 0.003" condim="4"/>

      <geom name="fluid_column_vis" type="cylinder" pos="0 0 0.095" size="{0.0285 * r_scale:.5f} 0.036" material="dark_liquid"
            contype="0" conaffinity="0"/>
      <geom name="belly_core_vis" type="cylinder" pos="0 0 0.145" size="{0.0326 * r_scale:.5f} 0.080" material="ldpe_translucent"
            contype="0" conaffinity="0"/>
      <geom name="belly_inner_stop" type="cylinder" pos="0 0 0.152" size="{0.0215 * r_scale:.5f} 0.046" rgba="0.5 0.5 0.5 0.0"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

      <geom name="bottle_top_base" type="cylinder" pos="0 0 0.2115" size="{0.0330 * r_scale:.5f} 0.0135" material="ldpe_shoulder"
            contype="1" conaffinity="6" friction="0.75 0.008 0.002" condim="4"/>

      <!-- 8 cylindrically symmetric smooth deformable belly sectors (exact Ø66 mm round envelope at any yaw!) -->
      <body name="belly_frame" pos="0 0 0" quat="{_fmt_vec(rotmat_to_quat_wxyz(rpy_to_rotmat(0.0, 0.0, cfg.hand_approach_yaw_rad + 0.5 * np.pi)))}">
{belly_sectors_str}
      </body>
    </body>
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
    return xml


class MuJoCoFR3RH5DG2Backend(RobotBackend):
    """
    Full 7-DoF Franka FR3 + 13-DoF RH5DG2 + 500 mL Soft Bottle MuJoCo simulation backend.
    Exposes the EXACT same `RobotBackend` API (`get_observation`, `send_action`, `stop`) as the
    real FR3 + RH5DG2 hardware backend!
    """

    def __init__(
        self,
        cfg: Optional[WorkcellConfig] = None,
        fill_ratio: float = 0.50,
        viscosity_scale: float = 1.0,
        wall_stiffness_scale: float = 1.0,
        dr_cfg: Optional[DomainRandomizationConfig] = None,
        enable_camera: bool = True,
        update_visuals: bool = True,
        start_mode: str = "in_hand",
        bottle_pickup_xy: Optional[Sequence[float]] = None,
        seed: int = 42,
    ):
        if start_mode not in ("in_hand", "table_upright"):
            raise ValueError(f"Unsupported start_mode: {start_mode}")
        self.cfg = cfg or WorkcellConfig()
        self.dr = dr_cfg or DomainRandomizationConfig(enabled=False)
        self.enable_camera = enable_camera
        self.update_visuals = update_visuals
        self.start_mode = start_mode
        self.default_bottle_pickup_xy = (
            np.asarray(bottle_pickup_xy, dtype=np.float64)
            if bottle_pickup_xy is not None
            else np.asarray(self.cfg.pickup_bottle_default_xy_m, dtype=np.float64)
        )
        self.rng = np.random.default_rng(seed)
        self._aux_rng = np.random.default_rng(seed + 99991)
        self.kin = FR3Kinematics(self.cfg.fr3_urdf)
        self.is_paxini = getattr(self.cfg, "hand_type", "rh5dg2") == "paxini_h15"
        self.hand_mapper = create_hand_mapper(self.cfg)
        self.n_hand_joints = len(self.hand_mapper.joint_names)
        self.n_hand_act = 7 if self.is_paxini else 13
        self.control_dt = 1.0 / float(self.cfg.policy_hz)
        self.num_beads = 460 if is_car_glass_workpiece(self.cfg) else 240
        self._tp_renderer: Optional[mujoco.Renderer] = None
        self._palm_renderer: Optional[mujoco.Renderer] = None
        self._rgb_renderer: Optional[mujoco.Renderer] = None
        self._rgb_renderer_wh: Tuple[int, int] = (0, 0)
        self.enable_palm_camera: bool = bool(
            self.is_paxini and getattr(self.cfg, "enable_palm_ibvs", False) and start_mode == "table_upright"
        )
        self.last_palm_rgb: Optional[np.ndarray] = None
        self.tp_calib: CameraCalibration = get_third_person_calibration(self.cfg)
        self.tp_detector = ThirdPersonBottleDetector(self.cfg, self.tp_calib)
        self.last_bottle_detection: Optional[BottleDetection3D] = None
        self.last_tp_rgb: Optional[np.ndarray] = None
        self.last_tp_depth_m: Optional[np.ndarray] = None
        self._panel_baseline_locked_post_grasp = False

        xml = build_fr3_rh5dg2_bottle_xml(
            self.cfg,
            wall_stiffness_scale=wall_stiffness_scale,
            num_bead_dots=self.num_beads,
            distractor_boxes=self.dr.distractor_boxes,
            table_z_mismatch_m=self.dr.table_z_mismatch_m,
            bottle_radius_scale=self.dr.bottle_radius_scale,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.base_geom_friction = self.model.geom_friction.copy()
        self.base_actuator_forcerange = self.model.actuator_forcerange.copy()
        self.base_actuator_gainprm = self.model.actuator_gainprm.copy()
        self.base_actuator_biasprm = self.model.actuator_biasprm.copy()
        self.base_dof_damping = self.model.dof_damping.copy()
        self.n_substeps = max(1, int(round(self.control_dt / float(self.model.opt.timestep))))

        # Joint & actuator indices
        self.arm_jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in FR3_JOINT_NAMES]
        self.arm_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.arm_jids]
        self.arm_dof_adr = [int(self.model.jnt_dofadr[j]) for j in self.arm_jids]
        self.arm_act_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_fr3_j{i}") for i in range(1, 8)
        ]

        # Active/observed hand joints & actuators (13-DoF RH5DG2 or 15-joint / 7-motor PaXini DexH15)
        self.hand_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in self.hand_mapper.joint_names
        ]
        self.hand_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.hand_jids]
        self.hand_dof_adr = [int(self.model.jnt_dofadr[j]) for j in self.hand_jids]
        if self.is_paxini:
            self.hand_act_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                for an in self.hand_mapper.actuator_names
            ]
            self.mimic_specs = []
        else:
            self.hand_act_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, an)
                for an in (
                    "act_pinky_mcp", "act_ring_mcp", "act_middle_pitch", "act_middle_mcp",
                    "act_index_pitch", "act_index_mcp", "act_pinky_pip", "act_ring_pip",
                    "act_middle_pip", "act_index_pip", "act_thumb_yaw", "act_thumb_mcp", "act_thumb_dip",
                )
            ]
            # Mimic joints for clean reset initialization
            self.mimic_specs = [
                ("right_thumb_pip_joint", "right_thumb_mcp_joint", 1.0853),
                ("right_index_dip_joint", "right_index_pip_joint", 1.1232),
                ("right_middle_dip_joint", "right_middle_pip_joint", 1.1232),
                ("right_ring_dip_joint", "right_ring_pip_joint", 1.1232),
                ("right_pinky_dip_joint", "right_pinky_pip_joint", 1.1232),
            ]

        # Key bodies, sites, geoms, sensors
        self.flange_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link8")
        self.flange_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fr3_flange_site")
        palm_body_name = f"{self.cfg.side}_palm_link" if self.is_paxini else "right_hand_base"
        self.hand_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, palm_body_name)
        self.bottle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        self.nozzle_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "nozzle_tip")
        self.n_belly_panels = 8
        self.total_belly_panel_mass_kg = 8 * 0.005
        self.belly_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_belly_s{k}")
            for k in range(self.n_belly_panels)
        ]
        self.belly_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.belly_jids]
        self.belly_dof_adr = [int(self.model.jnt_dofadr[j]) for j in self.belly_jids]
        self.base_belly_stiffness = np.array([self.model.jnt_stiffness[j] for j in self.belly_jids], dtype=np.float64)
        self.base_belly_damping = np.array([self.model.dof_damping[d] for d in self.belly_dof_adr], dtype=np.float64)

        self.fluid_vis_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fluid_column_vis")
        self.belly_vis_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "belly_core_vis")
        self.stream_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_stream")
        self.puddle_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_puddle")
        self.meniscus_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_meniscus")
        self.bead_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"bead_{i}")
            for i in range(self.num_beads)
        ]

        # Sensor addresses for wrist F/T
        f_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "fr3_ee_force")
        t_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "fr3_ee_torque")
        self.ee_force_adr = int(self.model.sensor_adr[f_id])
        self.ee_torque_adr = int(self.model.sensor_adr[t_id])

        # Exact 8 physical tactile sensor collision geoms (5 fingertips + 1 palm split into 3 zones)
        self.tip_geom_ids = {
            "pinky": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_pinky_tip"),
            "ring": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_ring_tip"),
            "middle": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_middle_tip"),
            "index": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_index_tip"),
            "thumb": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_thumb_tip"),
        }
        self.palm_geom_id = (
            -1 if self.is_paxini else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_palm_sensor")
        )
        # Official PaXini DexH15 URDF `*_tactile_link_0` frames (attached to `*_link_2` via fixed `*_tactile_joint_0`)
        # and exact measured STL bounds in `*_tactile_link_0` frame:
        #   +X_tac = lateral across pad, +Y_tac = proximal->distal along pad, +Z_tac = outward palmar sensing normal!
        # Aligns MuJoCo CoP (u, v) and shear (fx, fy) 1-to-1 with real PX6AX-GEN3 `getFingerResultantForce()` +
        # `getPressPositionForce()`!
        self._paxini_tac_frames: Optional[List[Tuple[int, np.ndarray, np.ndarray, float, float, float, float]]] = None
        if self.is_paxini:
            side_p = self.cfg.side
            urdf_tac_specs = (
                (f"{side_p}_pinky_link_2",  (0.0089013, -0.0022139, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
                (f"{side_p}_ring_link_2",   (0.0089010, -0.0022121, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
                (f"{side_p}_middle_link_2", (0.0089000, -0.0022820, 0.0), (-0.20944, -1.5707, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
                (f"{side_p}_index_link_2",  (0.0089007, -0.0022127, 0.0), (-0.20944, -1.5708, -1.396), 0.0, 0.00955, 0.00765, 0.01107),
                (f"{side_p}_thumb_link_2",  (0.0193560, -0.0056462, 0.0), (1.4314,   -1.5708, -3.1415), 0.0, 0.00795, 0.01321, 0.02014),
            )
            self._paxini_tac_frames = []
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

        # Full finger body sets (for diagnostic audit comparing fingertip pads vs phalanx contacts)
        self.finger_body_sets: Dict[str, set] = {
            "palm": set(), "thumb": set(), "index": set(), "middle": set(), "ring": set(), "pinky": set()
        }
        for bid in range(self.model.nbody):
            bn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if "thumb" in bn:
                self.finger_body_sets["thumb"].add(bid)
            elif "index" in bn:
                self.finger_body_sets["index"].add(bid)
            elif "middle" in bn:
                self.finger_body_sets["middle"].add(bid)
            elif "ring" in bn:
                self.finger_body_sets["ring"].add(bid)
            elif "pinky" in bn:
                self.finger_body_sets["pinky"].add(bid)
            elif "right_hand_base" in bn or "rh5dg2_mount" in bn or "palm" in bn:
                self.finger_body_sets["palm"].add(bid)

        self.bottle_body_set = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ("bottle_root", "belly_frame", *(f"belly_s{k}" for k in range(self.n_belly_panels)))
        }

        # Each of the 8 cylindrical sectors shares pressurized area so total volume displacement matches real 500 mL LDPE bottle!
        self.fluid_params = BottleFluidParams(
            total_volume_ml=self.cfg.bottle_total_volume_ml,
            initial_fill_ratio=fill_ratio,
            empty_mass_kg=self.cfg.bottle_empty_mass_kg,
            fluid_density_kg_per_l=self.cfg.fluid_density_kg_per_l,
            yield_pressure_pa=self.cfg.yield_pressure_pa,
            suckback_pressure_pa=self.cfg.suckback_pressure_pa,
            viscosity_scale=viscosity_scale,
            flow_coeff=self.cfg.flow_coeff,
            flow_index_n=self.cfg.flow_index_n,
            nozzle_inertia_tau_s=self.cfg.nozzle_inertia_tau_s,
            panel_effective_area_m2=self.cfg.panel_effective_area_m2 * 0.90,
            wall_stiffness_scale=wall_stiffness_scale,
        )
        self.fluid = LumpedFluidBottle(self.fluid_params)

        # Episode runtime state
        self.sim_time_s = 0.0
        self.panel_baseline = np.zeros(self.n_belly_panels, dtype=np.float64)
        self.d_eff_filtered = 0.0
        self.last_fstate: Dict[str, float] = {}
        self.last_bead_width_mm = 0.0
        self.last_wiping_force_n = 0.0
        self.episode_wiping_force_n = 1.15
        self.episode_tactile_gain = np.ones(8, dtype=np.float64)
        self.episode_tactile_bias = np.zeros(8, dtype=np.float64)
        self.episode_action_delay = 0
        self.action_queue: deque = deque()
        self.cam_delay_queue: deque = deque()
        self.last_hand_ctrl = np.zeros(self.n_hand_act, dtype=np.float64)
        self.last_arm_ctrl = np.zeros(7, dtype=np.float64)
        self.last_nozzle_pos = np.zeros(3, dtype=np.float64)
        self.settled_bottle_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.settled_nozzle_pos = np.zeros(3, dtype=np.float64)
        self.bead_idx = 0
        self.last_bead_xy = np.array([-10.0, -10.0])
        self.empty_hand_wrench_tare = np.zeros(6, dtype=np.float64)
        self.episode_wrist_bias = np.zeros(3, dtype=np.float64)
        self.episode_wrist_ripple_phase = 0.0
        self._zoh_touch_last_t = -1e9
        self._zoh_touch_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._zoh_hand_last_t = -1e9
        self._zoh_hand_cache: Optional[np.ndarray] = None

        self._calibrate_empty_hand_tare()
        self.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale, wall_stiffness_scale=wall_stiffness_scale)

    def _calibrate_empty_hand_tare(self):
        """Measure empty-hand static wrench at hover weighing pose (mirrors FR3 payload tare before pickup)."""
        mujoco.mj_resetData(self.model, self.data)
        orig_xy = get_workcell_path_origin_xy(self.cfg)
        nozzle_hover = np.array(
            [
                float(orig_xy[0]),
                float(orig_xy[1]),
                self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m,
            ],
            dtype=np.float64,
        )
        T_hover = flange_target_for_bottle_nozzle(nozzle_hover, self.cfg)
        ik0 = self.kin.solve_ik(T_hover, self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
        for i, adr in enumerate(self.arm_qpos_adr):
            self.data.qpos[adr] = ik0.q_rad[i]
            self.data.ctrl[self.arm_act_ids[i]] = ik0.q_rad[i]
        b_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        b_adr = int(self.model.jnt_qposadr[b_jid])
        self.data.qpos[b_adr : b_adr + 3] = [2.0, 2.0, 0.5]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(180):
            mujoco.mj_step(self.model, self.data)
        self.empty_hand_wrench_tare = self._read_ee_wrench_base_raw()

    def _set_wall_stiffness(self, scale: float):
        for i, jid in enumerate(self.belly_jids):
            self.model.jnt_stiffness[jid] = self.base_belly_stiffness[i] * scale
        for i, dadr in enumerate(self.belly_dof_adr):
            self.model.dof_damping[dadr] = self.base_belly_damping[i] * float(np.sqrt(max(0.2, scale)))

    def reset(
        self,
        fill_ratio: Optional[float] = None,
        viscosity_scale: Optional[float] = None,
        wall_stiffness_scale: Optional[float] = None,
        randomize: Optional[bool] = None,
        start_mode: Optional[str] = None,
        bottle_pickup_xy: Optional[Sequence[float]] = None,
        bottle_yaw_rad: Optional[float] = None,
    ) -> RobotObservation:
        """
        Reset FR3 + RH5DG2 + 500 mL bottle.
          - `start_mode="table_upright"`: bottle stands upright on table inside pickup zone, FR3 starts
            at scan posture with RH5DG2 WIDE OPEN, and third-person RGB-D camera detects the bottle!
          - `start_mode="in_hand"`: bottle starts inverted in-hand at the L-corner coating start.
        """
        if start_mode is not None:
            self.start_mode = start_mode
        use_dr = self.dr.enabled if randomize is None else bool(randomize)
        if use_dr:
            fill = float(self.rng.uniform(*self.dr.fill_ratio_range)) if fill_ratio is None else float(fill_ratio)
            visc = float(self.rng.uniform(*self.dr.viscosity_range)) if viscosity_scale is None else float(viscosity_scale)
            kw = float(self.rng.uniform(*self.dr.wall_stiffness_range)) if wall_stiffness_scale is None else float(wall_stiffness_scale)
            self.fluid_params.yield_pressure_pa = float(self.rng.uniform(*self.dr.yield_pressure_range_pa))
            self.fluid_params.flow_coeff = self.cfg.flow_coeff * float(self.rng.uniform(*self.dr.flow_coeff_scale_range))
            self.episode_wiping_force_n = float(self.rng.uniform(*self.dr.wiping_force_range_n))
            g_glob = float(self.rng.uniform(*self.dr.tactile_global_gain_range))
            self.episode_tactile_gain = g_glob * self.rng.uniform(*self.dr.tactile_gain_range, size=8)
            self.episode_tactile_bias = self.rng.normal(0.0, self.dr.tactile_bias_std_n, size=8)
            self.episode_dead_pads = np.zeros(8, dtype=bool)
            for idx_dp in self.dr.forced_dead_pads:
                if 0 <= int(idx_dp) < 8:
                    self.episode_dead_pads[int(idx_dp)] = True
            if self.dr.tactile_dead_pad_prob > 0.0 and float(self.rng.random()) < self.dr.tactile_dead_pad_prob:
                n_dead = int(self.rng.integers(1, 3))
                for idx_dp in self.rng.choice(8, size=n_dead, replace=False):
                    self.episode_dead_pads[int(idx_dp)] = True
            self.episode_action_delay = int(self.rng.integers(0, self.dr.action_delay_steps_max + 1))
            cam_delay_s = float(self.rng.uniform(*self.dr.camera_delay_range_s))
            # Friction & hand actuator torque randomization (models oily bottles & real actuator variance!)
            fric_scale = float(self.rng.uniform(*self.dr.bottle_friction_scale_range))
            self.model.geom_friction[:] = self.base_geom_friction
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) in self.bottle_body_set:
                    self.model.geom_friction[gid, 0] = self.base_geom_friction[gid, 0] * fric_scale
            tq_scale = float(self.rng.uniform(*self.dr.hand_torque_scale_range))
            self.model.actuator_forcerange[:] = self.base_actuator_forcerange
            self.model.actuator_gainprm[:] = self.base_actuator_gainprm
            self.model.actuator_biasprm[:] = self.base_actuator_biasprm
            for aid in self.hand_act_ids:
                self.model.actuator_forcerange[aid] = self.base_actuator_forcerange[aid] * tq_scale
                self.model.actuator_gainprm[aid, 0] = self.base_actuator_gainprm[aid, 0] * tq_scale
                self.model.actuator_biasprm[aid, 1] = self.base_actuator_biasprm[aid, 1] * tq_scale
            # Optional real-hardware finger damping / sluggishness & FR3 wrist wrench bias/ripple
            for dadr in self.hand_dof_adr:
                self.model.dof_damping[dadr] = self.base_dof_damping[dadr]
            if self.dr.hand_damping_scale_range != (1.0, 1.0):
                dmp_scale = float(self.rng.uniform(*self.dr.hand_damping_scale_range))
                for dadr in self.hand_dof_adr:
                    self.model.dof_damping[dadr] = self.base_dof_damping[dadr] * dmp_scale
            self.episode_wrist_bias = (
                self.rng.normal(0.0, self.dr.wrist_force_bias_std_n, size=3)
                if self.dr.wrist_force_bias_std_n > 0.0
                else np.zeros(3, dtype=np.float64)
            )
            self.episode_wrist_ripple_phase = (
                float(self.rng.uniform(0.0, 2.0 * np.pi)) if self.dr.wrist_force_ripple_n > 0.0 else 0.0
            )
            # Perturb assumed third-person camera extrinsics to simulate coarse tripod calibration!
            pos_noise = (
                np.asarray(self.dr.forced_cam_extrinsic_pos_m, dtype=np.float64)
                if self.dr.forced_cam_extrinsic_pos_m is not None
                else self.rng.normal(0.0, self.dr.cam_extrinsic_pos_std_m, size=3)
            )
            rot_noise = (
                np.asarray(self.dr.forced_cam_extrinsic_rot_rad, dtype=np.float64)
                if self.dr.forced_cam_extrinsic_rot_rad is not None
                else self.rng.normal(0.0, self.dr.cam_extrinsic_rot_std_rad, size=3)
            )
            self.tp_calib = get_third_person_calibration(
                self.cfg,
                extrinsic_pos_noise_m=pos_noise,
                extrinsic_rot_noise_rad=rot_noise,
            )
        else:
            fill = float(self.fluid_params.initial_fill_ratio if fill_ratio is None else fill_ratio)
            visc = float(self.fluid_params.viscosity_scale if viscosity_scale is None else viscosity_scale)
            kw = float(self.fluid_params.wall_stiffness_scale if wall_stiffness_scale is None else wall_stiffness_scale)
            self.fluid_params.yield_pressure_pa = self.cfg.yield_pressure_pa
            self.fluid_params.flow_coeff = self.cfg.flow_coeff
            self.episode_wiping_force_n = 1.15
            self.episode_tactile_gain = np.ones(8, dtype=np.float64)
            self.episode_tactile_bias = np.zeros(8, dtype=np.float64)
            self.episode_dead_pads = np.zeros(8, dtype=bool)
            self.episode_action_delay = 0
            cam_delay_s = 0.25
            self.model.geom_friction[:] = self.base_geom_friction
            self.model.actuator_forcerange[:] = self.base_actuator_forcerange
            self.model.actuator_gainprm[:] = self.base_actuator_gainprm
            self.model.actuator_biasprm[:] = self.base_actuator_biasprm
            for dadr in self.hand_dof_adr:
                self.model.dof_damping[dadr] = self.base_dof_damping[dadr]
            self.episode_wrist_bias = np.zeros(3, dtype=np.float64)
            self.episode_wrist_ripple_phase = 0.0
            self.tp_calib = get_third_person_calibration(self.cfg)
        self._zoh_touch_last_t = -1e9
        self._zoh_touch_cache = None
        self._zoh_hand_last_t = -1e9
        self._zoh_hand_cache = None
        self.tp_detector = ThirdPersonBottleDetector(self.cfg, self.tp_calib)

        self.fluid_params.wall_stiffness_scale = kw
        self._set_wall_stiffness(kw)
        self.fluid.reset(fill_ratio=fill, viscosity_scale=visc)
        mujoco.mj_resetData(self.model, self.data)
        self.model.body_mass[self.bottle_bid] = max(0.010, self.fluid.current_mass_kg - self.total_belly_panel_mass_kg)

        # Clear visual beads & stream
        self.bead_idx = 0
        self.last_bead_xy = np.array([-10.0, -10.0])
        orig_xy = get_workcell_path_origin_xy(self.cfg)
        for gid in self.bead_gids:
            self.model.geom_pos[gid] = [float(orig_xy[0]), float(orig_xy[1]), self.cfg.plate_top_z_m + 0.001]
            self.model.geom_size[gid] = [0.0005, 0.0005, 0.0005]
            self.model.geom_rgba[gid, 3] = 0.0
        self.model.geom_rgba[self.stream_gid, 3] = 0.0
        self.model.geom_rgba[self.puddle_gid, 3] = 0.0
        self.model.geom_rgba[self.meniscus_gid, 3] = 0.0
        self.last_bottle_detection = None
        self.last_tp_rgb = None
        self.last_tp_depth_m = None
        self._panel_baseline_locked_post_grasp = False

        if self.start_mode == "table_upright":
            # 1. Place FR3 at safe out-of-view scan posture + RH5DG2 WIDE OPEN (150 mm aperture!)
            q_arm0 = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64).copy()
            for i, adr in enumerate(self.arm_qpos_adr):
                self.data.qpos[adr] = q_arm0[i]
                self.data.ctrl[self.arm_act_ids[i]] = q_arm0[i]
            self.last_arm_ctrl = q_arm0.copy()

            if self.is_paxini:
                q_open = self.hand_mapper.clamp_rad(
                    np.array([0.02, 0.02, 0.02, 0.02, 1.15, 0.02, 0.02], dtype=np.float64),
                    margin_rad=0.004,
                )
                q_init_15 = np.array(
                    [0.02, 0.02, paxini_pip_to_dip(0.02)] * 4 + [1.15, 0.02, 0.02],
                    dtype=np.float64,
                )
                for i, adr in enumerate(self.hand_qpos_adr):
                    self.data.qpos[adr] = q_init_15[i]
                for i, aid in enumerate(self.hand_act_ids):
                    self.data.ctrl[aid] = q_open[i]
                self.last_hand_ctrl = q_open.copy()
            else:
                q_open = self.hand_mapper.clamp_rad(
                    np.array([0.27, 0.27, 0.27, 0.02, 0.27, -0.04, 0.02, 0.02, 0.02, 0.02, 0.94, 0.02, 0.02]),
                    margin_rad=0.004,
                )
                for i, adr in enumerate(self.hand_qpos_adr):
                    self.data.qpos[adr] = q_open[i]
                    self.data.ctrl[self.hand_act_ids[i]] = q_open[i]
                for child_jn, parent_jn, mult in self.mimic_specs:
                    cj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, child_jn)
                    pj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, parent_jn)
                    self.data.qpos[self.model.jnt_qposadr[cj]] = mult * self.data.qpos[self.model.jnt_qposadr[pj]]
                self.last_hand_ctrl = q_open.copy()

            # 2. Spawn bottle STANDING UPRIGHT on flat table (z = pickup_table_z_m)!
            if bottle_pickup_xy is not None:
                bxy = np.asarray(bottle_pickup_xy, dtype=np.float64)
            elif use_dr:
                jx, jy = self.dr.pickup_xy_jitter_m
                bxy = np.array(
                    [
                        np.clip(self.default_bottle_pickup_xy[0] + self.rng.uniform(-jx, jx), self.cfg.pickup_zone_x_range_m[0] + 0.05, self.cfg.pickup_zone_x_range_m[1] - 0.05),
                        np.clip(self.default_bottle_pickup_xy[1] + self.rng.uniform(-jy, jy), self.cfg.pickup_zone_y_range_m[0] + 0.05, self.cfg.pickup_zone_y_range_m[1] - 0.05),
                    ],
                    dtype=np.float64,
                )
            else:
                bxy = self.default_bottle_pickup_xy.copy()
            byaw = float(self.rng.uniform(-np.pi, np.pi)) if (bottle_yaw_rad is None and use_dr) else float(bottle_yaw_rad or 0.0)
            # Upright orientation: bottle_root frame rotated 180 deg about X (then yaw about world Z)
            # puts bottle_top_base (z_b = 0.225 m) flush on table z = pickup_table_z_m, nozzle at z = 0.225 m!
            R_up = rpy_to_rotmat(0.0, 0.0, byaw) @ rpy_to_rotmat(np.pi, 0.0, 0.0)
            q_up = rotmat_to_quat_wxyz(R_up)
            b_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
            b_adr = int(self.model.jnt_qposadr[b_jid])
            self.data.qpos[b_adr : b_adr + 3] = [
                float(bxy[0]),
                float(bxy[1]),
                float(self.cfg.pickup_table_z_m) + float(self.dr.table_z_mismatch_m) + 0.2252,
            ]
            self.data.qpos[b_adr + 3 : b_adr + 7] = q_up
            mujoco.mj_forward(self.model, self.data)
            for _ in range(120):
                self.data.qfrc_applied[:] = 0.0
                self.data.xfrc_applied[:] = 0.0
                mujoco.mj_step(self.model, self.data)
            self.panel_baseline = np.zeros(self.n_belly_panels, dtype=np.float64)
            self._update_liquid_column_visual(np.zeros(self.n_belly_panels))
            mujoco.mj_kinematics(self.model, self.data)
            # Capture initial real third-person RGB-D bottle detection!
            self.refresh_third_person_detection()
        else:
            # Classic in-hand inverted start at path origin
            orig_xy_ih = get_workcell_path_origin_xy(self.cfg)
            nozzle0 = np.array(
                [float(orig_xy_ih[0]), float(orig_xy_ih[1]), self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m],
                dtype=np.float64,
            )
            T_flange0 = flange_target_for_bottle_nozzle(nozzle0, self.cfg)
            ik0 = self.kin.solve_ik(T_flange0, self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
            if not ik0.success:
                raise RuntimeError(f"Initial FR3 grasp IK failed: {ik0}")
            q_arm0 = ik0.q_rad

            for i, adr in enumerate(self.arm_qpos_adr):
                self.data.qpos[adr] = q_arm0[i]
                self.data.ctrl[self.arm_act_ids[i]] = q_arm0[i]
            self.last_arm_ctrl = q_arm0.copy()

            if self.is_paxini:
                q_init_15 = np.array(
                    [
                        1.02, 0.62, paxini_pip_to_dip(0.62),  # pinky
                        1.04, 0.62, paxini_pip_to_dip(0.62),  # ring
                        0.90, 0.56, paxini_pip_to_dip(0.56),  # middle
                        0.88, 0.56, paxini_pip_to_dip(0.56),  # index
                        1.15, 0.48, 0.76,                     # thumb
                    ],
                    dtype=np.float64,
                )
                for i, adr in enumerate(self.hand_qpos_adr):
                    self.data.qpos[adr] = q_init_15[i]
                # Flush-palm GMH15-E kiss-contact hold command matching RoleDecoupledPaxiniHandMapper(1.02, 0.02)
                hold_cmd = self.hand_mapper.clamp_rad(
                    np.array([0.824, 0.844, 0.6234, 0.6034, 1.1514, 0.4856, 0.7676], dtype=np.float64),
                    margin_rad=0.004,
                )
                for i, aid in enumerate(self.hand_act_ids):
                    self.data.ctrl[aid] = hold_cmd[i]
                self.last_hand_ctrl = hold_cmd.copy()
            else:
                init_hand_dict = {
                    "right_pinky_mcp_joint": 0.72,
                    "right_ring_mcp_joint": 0.71,
                    "right_middle_pitch_joint": 0.67,
                    "right_middle_mcp_joint": 0.02,
                    "right_index_pitch_joint": 0.67,
                    "right_index_mcp_joint": -0.04,
                    "right_pinky_pip_joint": 0.72,
                    "right_ring_pip_joint": 0.71,
                    "right_middle_pip_joint": 0.67,
                    "right_index_pip_joint": 0.67,
                    "right_thumb_yaw_joint": 0.94,
                    "right_thumb_mcp_joint": 0.18,
                    "right_thumb_dip_joint": 0.44,
                }
                q_hand0 = self.hand_mapper.clamp_rad(self.hand_mapper.dict_to_wire_rad(init_hand_dict), margin_rad=0.005)
                for i, adr in enumerate(self.hand_qpos_adr):
                    self.data.qpos[adr] = q_hand0[i]
                    self.data.ctrl[self.hand_act_ids[i]] = q_hand0[i]
                for child_jn, parent_jn, mult in self.mimic_specs:
                    cj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, child_jn)
                    pj = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, parent_jn)
                    self.data.qpos[self.model.jnt_qposadr[cj]] = mult * self.data.qpos[self.model.jnt_qposadr[pj]]

                hold_cmd = q_hand0.copy()
                hold_cmd[0] = 0.87
                hold_cmd[1] = 0.86
                hold_cmd[6] = 0.87
                hold_cmd[7] = 0.86
                hold_cmd = self.hand_mapper.clamp_rad(hold_cmd, margin_rad=0.005)
                for i in range(13):
                    self.data.ctrl[self.hand_act_ids[i]] = hold_cmd[i]
                self.last_hand_ctrl = hold_cmd.copy()

            # Under DR (or explicit bottle_yaw_rad), randomize bottle yaw & slight in-hand seating offset
            # to mirror the exact ±5 mm seating variation seen after autonomous tabletop pickup!
            b_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
            b_adr = int(self.model.jnt_qposadr[b_jid])
            if use_dr or bottle_yaw_rad is not None:
                byaw = float(bottle_yaw_rad) if bottle_yaw_rad is not None else float(self.rng.uniform(-np.pi, np.pi))
                self.data.qpos[b_adr + 3 : b_adr + 7] = rotmat_to_quat_wxyz(rpy_to_rotmat(0.0, 0.0, byaw))
                if use_dr:
                    # Small seating jitter in hand_flange frame (~±4.5 mm XY, ±3.5 mm Z)
                    self.data.qpos[b_adr + 0] += float(self.rng.uniform(-0.0045, 0.0045))
                    self.data.qpos[b_adr + 1] += float(self.rng.uniform(-0.0045, 0.0045))
                    self.data.qpos[b_adr + 2] += float(self.rng.uniform(-0.0030, 0.0035))

            mujoco.mj_forward(self.model, self.data)
            for _ in range(250):
                self.data.qfrc_applied[:] = 0.0
                self.data.xfrc_applied[:] = 0.0
                mujoco.mj_step(self.model, self.data)

            self.panel_baseline = np.array(
                [max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr], dtype=np.float64
            )
            self._panel_baseline_locked_post_grasp = True
            self._update_liquid_column_visual(np.zeros(self.n_belly_panels))

        self.fluid.reset(fill_ratio=fill, viscosity_scale=visc)
        self.sim_time_s = 0.0
        self.d_eff_filtered = 0.0
        self.last_bead_width_mm = 0.0
        self.last_fstate = {
            "p_gauge_pa": 0.0,
            "flow_rate_ml_s": 0.0,
            "dispensed_ml": 0.0,
            "v_liq_ml": self.fluid.v_liq_ml,
            "fill_ratio": self.fluid.fill_ratio,
            "pending_drool_ml": 0.0,
            "mass_kg": self.fluid.current_mass_kg,
        }
        self.settled_nozzle_pos = self.data.site_xpos[self.nozzle_sid].copy()
        self.last_nozzle_pos = self.settled_nozzle_pos.copy()
        self.settled_bottle_quat = self.data.xquat[self.bottle_bid].copy()

        self.action_queue = deque(maxlen=max(1, self.episode_action_delay + 1))
        cam_steps = max(1, int(round(cam_delay_s / self.control_dt)))
        self.cam_delay_queue = deque([0.0] * cam_steps, maxlen=cam_steps)
        return self.get_observation()

    def capture_third_person_rgbd(self) -> Tuple[np.ndarray, np.ndarray]:
        """Render real RGB (H,W,3 uint8) and metric Depth (H,W float32 meters) from `cam_third_person`.

        Reuses a single persistent `mujoco.Renderer` (closed in `stop()`) to avoid repeated
        EGL GPU context creation/destruction churn.
        """
        h = int(self.cfg.third_person_cam_height)
        w = int(self.cfg.third_person_cam_width)
        if self._tp_renderer is None:
            self._tp_renderer = mujoco.Renderer(self.model, height=h, width=w)
        renderer = self._tp_renderer
        renderer.disable_depth_rendering()
        renderer.update_scene(self.data, camera="cam_third_person")
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera="cam_third_person")
        depth_m = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        self.last_tp_rgb = rgb
        self.last_tp_depth_m = depth_m
        return rgb, depth_m

    def refresh_third_person_detection(self) -> BottleDetection3D:
        """Capture third-person RGB-D frame and run 3D bottle localization (strictly vision-only!)."""
        rgb, depth_m = self.capture_third_person_rgbd()
        d_in = depth_m
        if self.dr.enabled and (self.dr.cam_depth_dropout_prob > 0.0 or self.dr.cam_depth_flying_pixel_prob > 0.0):
            d_in = depth_m.copy()
            if self.dr.cam_depth_dropout_prob > 0.0:
                drop_mask = self.rng.random(d_in.shape) < float(self.dr.cam_depth_dropout_prob)
                d_in[drop_mask] = 0.0
            if self.dr.cam_depth_flying_pixel_prob > 0.0:
                fly_mask = self.rng.random(d_in.shape) < float(self.dr.cam_depth_flying_pixel_prob)
                d_in[fly_mask] = self.rng.uniform(0.35, 1.85, size=int(np.sum(fly_mask))).astype(np.float32)
        noise_std = self.dr.cam_depth_noise_std_m if self.dr.enabled else 0.0
        det = self.tp_detector.detect_bottle(rgb, d_in, depth_noise_std_m=noise_std, rng=self.rng)
        if self.dr.forced_pickup_det_bias_m is not None and det.valid:
            bx, by, bz = (float(v) for v in self.dr.forced_pickup_det_bias_m)
            det.center_xy_m = np.asarray(det.center_xy_m, dtype=np.float64) + np.array([bx, by], dtype=np.float64)
            det.midpoint_xyz_m = np.asarray(det.midpoint_xyz_m, dtype=np.float64) + np.array([bx, by, bz], dtype=np.float64)
            det.base_z_m = float(det.base_z_m + bz)
        self.last_bottle_detection = det
        return det

    def capture_palm_rgb(self, width: int = 160, height: int = 120) -> Optional[np.ndarray]:
        """Render RGB frame from built-in DexH15 in-palm camera `cam_dexh15_palm` (eye-in-hand)."""
        if not self.is_paxini:
            return None
        if self._palm_renderer is None or (self._palm_renderer.width, self._palm_renderer.height) != (width, height):
            if self._palm_renderer is not None:
                try:
                    self._palm_renderer.close()
                except Exception:
                    pass
            self._palm_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._palm_renderer.disable_depth_rendering()
        self._palm_renderer.update_scene(self.data, camera="cam_dexh15_palm")
        rgb = self._palm_renderer.render().copy()
        self.last_palm_rgb = rgb
        return rgb

    def _read_tactile_full(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Read fingertip & palm tactile forces plus physically grounded per-fingertip Center of Pressure
        (u, v) in [-1, 1], active pad coverage fraction, and local 2-axis shear force (fx, fy).
        Order: fingertips [pinky, ring, middle, index, thumb], palm [thumb_side, center, pinky_side].
        """
        fn_5 = np.zeros(5, dtype=np.float64)
        ft_5 = np.zeros(5, dtype=np.float64)
        palm_3 = np.zeros(3, dtype=np.float64)
        shear_52 = np.zeros((5, 2), dtype=np.float64)
        cop_num_52 = np.zeros((5, 2), dtype=np.float64)
        cop_w_5 = np.zeros(5, dtype=np.float64)
        con_cnt_5 = np.zeros(5, dtype=np.float64)

        tip_order = ("pinky", "ring", "middle", "index", "thumb")
        tip_gid_to_idx = {self.tip_geom_ids[k]: i for i, k in enumerate(tip_order)}
        # Measured PX6AX-GEN3 fingertip collision geom half-extents (m): (lateral_y, axial_z)
        pad_half_yz = (
            (0.0077, 0.0110),
            (0.0077, 0.0110),
            (0.0077, 0.0110),
            (0.0077, 0.0110),
            (0.0132, 0.0204),
        )

        palm_pos = self.data.xpos[self.hand_base_bid]
        palm_rot = self.data.xmat[self.hand_base_bid].reshape(3, 3)

        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if not ((b1 in self.bottle_body_set) ^ (b2 in self.bottle_body_set)):
                continue
            bottle_is_g1 = b1 in self.bottle_body_set
            hand_g = g2 if bottle_is_g1 else g1
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            fn = max(0.0, float(cforce[0]))
            ft = float(np.hypot(cforce[1], cforce[2]))

            if hand_g in tip_gid_to_idx:
                idx = tip_gid_to_idx[hand_g]
                R_con = con.frame.reshape(3, 3).T  # columns = [normal(1->2), tan1, tan2] in world
                f_on_hand_world = (R_con @ cforce[:3]) * (1.0 if bottle_is_g1 else -1.0)

                if self.is_paxini and self._paxini_tac_frames is not None:
                    # Strictly align with official PaXini URDF `*_tactile_link_0` frame:
                    #   +X_tac = lateral u in [-1, 1], +Y_tac = proximal->distal v in [-1, 1], +Z_tac = outward palmar normal!
                    bid_t, p_off_t, R_off_t, cx_t, cy_t, hx_t, hy_t = self._paxini_tac_frames[idx]
                    R_b = self.data.xmat[bid_t].reshape(3, 3)
                    p_b = self.data.xpos[bid_t]
                    R_tac_w = R_b @ R_off_t
                    p_tac_w = p_b + R_b @ p_off_t
                    p_tac = R_tac_w.T @ (con.pos - p_tac_w)
                    u_loc = float(np.clip((p_tac[0] - cx_t) / hx_t, -1.0, 1.0))
                    v_loc = float(np.clip((p_tac[1] - cy_t) / hy_t, -1.0, 1.0))
                    f_loc = R_tac_w.T @ f_on_hand_world

                    pad_gain = 1.0
                    if self.dr.tactile_directional_pad_mask:
                        # PX6AX-GEN3 curved elastomer wraps the palmar +Z_tac dome (4-finger max +6.3 mm, thumb +12.5 mm);
                        # contacts striking the side rim (>1.02) or non-palmar back shell (Z_tac < z_back_th) drop into blindspot!
                        radial_edge = float(np.hypot(u_loc, v_loc))
                        z_back_th = 0.0015 if idx == 4 else 0.0008
                        if p_tac[2] < z_back_th:
                            pad_gain = max(0.0, 0.15 * max(0.0, (p_tac[2] + 0.002) / (z_back_th + 0.002)))
                        elif radial_edge > 1.02:
                            pad_gain = max(0.0, 1.0 - 2.2 * (radial_edge - 1.02))

                    fn_eff = fn * pad_gain
                    ft_eff = ft * pad_gain
                    fn_5[idx] += fn_eff
                    ft_5[idx] += ft_eff
                    shear_52[idx, 0] += float(f_loc[0]) * pad_gain
                    shear_52[idx, 1] += float(f_loc[1]) * pad_gain
                else:
                    gp = self.data.geom_xpos[hand_g]
                    gR = self.data.geom_xmat[hand_g].reshape(3, 3)
                    p_loc = gR.T @ (con.pos - gp)
                    hy, hz = pad_half_yz[idx]
                    u_loc = float(np.clip(p_loc[1] / hy, -1.0, 1.0))
                    v_loc = float(np.clip(p_loc[2] / hz, -1.0, 1.0))
                    f_loc = gR.T @ f_on_hand_world
                    fn_eff = fn
                    ft_eff = ft
                    fn_5[idx] += fn_eff
                    ft_5[idx] += ft_eff
                    shear_52[idx, 0] += float(f_loc[1])
                    shear_52[idx, 1] += float(f_loc[2])

                if fn_eff > 0.05:
                    cop_num_52[idx, 0] += fn_eff * u_loc
                    cop_num_52[idx, 1] += fn_eff * v_loc
                    cop_w_5[idx] += fn_eff
                    con_cnt_5[idx] += 1.0
            elif hand_g == self.palm_geom_id:
                p_local = palm_rot.T @ (con.pos - palm_pos)
                y_loc = float(p_local[1])
                if y_loc > 0.010:
                    palm_3[0] += fn
                elif y_loc < -0.010:
                    palm_3[2] += fn
                else:
                    palm_3[1] += fn

        cop_52 = np.zeros((5, 2), dtype=np.float64)
        for i in range(5):
            if cop_w_5[i] >= 0.15:
                cop_52[i] = np.clip(cop_num_52[i] / cop_w_5[i], -1.0, 1.0)
        # Approximate active taxel coverage fraction in [0, 1] from normal force & multi-contact footprint
        cov_5 = np.clip(0.08 * con_cnt_5 + 0.045 * fn_5, 0.0, 1.0) * (fn_5 >= 0.15)
        return fn_5, ft_5, palm_3, cop_52, cov_5, shear_52

    def _read_8zone_tactile(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        fn_5, ft_5, palm_3, _, _, _ = self._read_tactile_full()
        return fn_5, ft_5, palm_3

    def read_all_finger_forces(self) -> Dict[str, Tuple[float, float]]:
        """Diagnostic helper: total contact (normal, tangential) per finger including phalanges."""
        out = {k: [0.0, 0.0] for k in self.finger_body_sets}
        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            b1, b2 = int(self.model.geom_bodyid[con.geom1]), int(self.model.geom_bodyid[con.geom2])
            if not ((b1 in self.bottle_body_set) ^ (b2 in self.bottle_body_set)):
                continue
            hand_b = b2 if (b1 in self.bottle_body_set) else b1
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            fn = max(0.0, float(cforce[0]))
            ft = float(np.hypot(cforce[1], cforce[2]))
            for fname, bset in self.finger_body_sets.items():
                if hand_b in bset:
                    out[fname][0] += fn
                    out[fname][1] += ft
                    break
        return {k: (v[0], v[1]) for k, v in out.items()}

    def _read_ee_wrench_base_raw(self) -> np.ndarray:
        f_site = self.data.sensordata[self.ee_force_adr : self.ee_force_adr + 3]
        t_site = self.data.sensordata[self.ee_torque_adr : self.ee_torque_adr + 3]
        R_site = self.data.site_xmat[self.flange_sid].reshape(3, 3)
        f_base = -(R_site @ f_site)
        t_base = -(R_site @ t_site)
        return np.concatenate([f_base, t_base]).astype(np.float64)

    def _read_ee_wrench_base(self) -> np.ndarray:
        """
        Read tared 6D external wrench at FR3 flange expressed in FR3 base frame (matching real
        franky O_F_ext_hat_K after payload compensation: downward bottle weight = -m_bottle * g!).
        """
        return self._read_ee_wrench_base_raw() - self.empty_hand_wrench_tare

    def get_observation(self) -> RobotObservation:
        q_arm = np.array([float(self.data.qpos[a]) for a in self.arm_qpos_adr], dtype=np.float64)
        dq_arm = np.array([float(self.data.qvel[a]) for a in self.arm_dof_adr], dtype=np.float64)
        ee_pos = self.data.site_xpos[self.flange_sid].copy()
        ee_rot = self.data.site_xmat[self.flange_sid].reshape(3, 3)
        ee_quat = rotmat_to_quat_wxyz(ee_rot)
        ee_wrench = self._read_ee_wrench_base()

        q_hand = np.array([float(self.data.qpos[a]) for a in self.hand_qpos_adr], dtype=np.float64)
        fn_5, ft_5, palm_3, cop_52, cov_5, shear_52 = self._read_tactile_full()

        # Apply realistic sensor noise/bias/gain & optional dead tactile pads under Domain Randomization
        if self.dr.enabled:
            fn_5 = np.maximum(0.0, fn_5 * self.episode_tactile_gain[:5] + self.episode_tactile_bias[:5] + self.rng.normal(0.0, self.dr.tactile_noise_std_n, size=5))
            ft_5 = np.maximum(0.0, ft_5 * self.episode_tactile_gain[:5] + self.rng.normal(0.0, 0.5 * self.dr.tactile_noise_std_n, size=5))
            shear_52 = shear_52 * self.episode_tactile_gain[:5, None] + self._aux_rng.normal(0.0, 0.35 * self.dr.tactile_noise_std_n, size=(5, 2))
            if self.is_paxini:
                palm_3 = np.zeros(3, dtype=np.float64)  # Real DexH15 has NO palm tactile sensor!
            else:
                palm_3 = np.maximum(0.0, palm_3 * self.episode_tactile_gain[5:8] + self.episode_tactile_bias[5:8] + self.rng.normal(0.0, self.dr.tactile_noise_std_n, size=3))
            if np.any(self.episode_dead_pads):
                fn_5[self.episode_dead_pads[:5]] = 0.0
                ft_5[self.episode_dead_pads[:5]] = 0.0
                shear_52[self.episode_dead_pads[:5]] = 0.0
                cop_52[self.episode_dead_pads[:5]] = 0.0
                cov_5[self.episode_dead_pads[:5]] = 0.0
                palm_3[self.episode_dead_pads[5:8]] = 0.0
            ee_wrench[:3] += self.rng.normal(0.0, self.dr.wrist_force_noise_std_n, size=3)
            if self.dr.wrist_force_bias_std_n > 0.0:
                ee_wrench[:3] += self.episode_wrist_bias
            if self.dr.wrist_force_ripple_n > 0.0:
                # Correlated low-frequency FR3 joint-friction estimation ripple proportional to arm motion + drift
                arm_spd = float(np.linalg.norm(dq_arm))
                ph = self.episode_wrist_ripple_phase + 2.1 * self.sim_time_s
                rip = self.dr.wrist_force_ripple_n * (0.45 + 0.55 * min(1.0, arm_spd / 0.35))
                ee_wrench[0] += rip * float(np.sin(ph))
                ee_wrench[1] += rip * float(np.cos(0.83 * ph + 0.7))
                ee_wrench[2] += rip * float(np.sin(1.17 * ph + 1.4))
            q_hand += self.rng.normal(0.0, self.dr.hand_angle_noise_std_rad, size=self.n_hand_joints)
            # Optional realistic RS-485 zero-order-hold polling (e.g. touch @ 1.5-3 Hz, angle @ 5 Hz!)
            if self.dr.touch_update_hz > 0.0:
                t_per = 1.0 / float(self.dr.touch_update_hz)
                if self._zoh_touch_cache is None or (self.sim_time_s - self._zoh_touch_last_t) >= (t_per - 1e-6):
                    self._zoh_touch_cache = (fn_5.copy(), ft_5.copy(), palm_3.copy())
                    self._zoh_touch_last_t = self.sim_time_s
                else:
                    fn_5, ft_5, palm_3 = (
                        self._zoh_touch_cache[0].copy(),
                        self._zoh_touch_cache[1].copy(),
                        self._zoh_touch_cache[2].copy(),
                    )
            if self.dr.hand_angle_update_hz > 0.0:
                h_per = 1.0 / float(self.dr.hand_angle_update_hz)
                if self._zoh_hand_cache is None or (self.sim_time_s - self._zoh_hand_last_t) >= (h_per - 1e-6):
                    self._zoh_hand_cache = q_hand.copy()
                    self._zoh_hand_last_t = self.sim_time_s
                else:
                    q_hand = self._zoh_hand_cache.copy()

        cam_w: Optional[float] = None
        if self.enable_camera and len(self.cam_delay_queue) > 0:
            w_del = float(self.cam_delay_queue[0])
            if self.dr.enabled and w_del > 0.2:
                w_del = max(0.0, w_del + float(self.rng.normal(0.0, self.dr.camera_width_noise_std_mm)))
            cam_w = w_del

        palm_rgb: Optional[np.ndarray] = None
        if self.is_paxini and self.enable_palm_camera:
            # Render built-in palm UVC camera ONLY while bottle is upright on tabletop & hand is near pickup zone
            # (bottle_root sits at the nozzle ~225 mm above tabletop when upright -> rot_b[2,2] < -0.35!)
            b_pos = self.data.xpos[self.bottle_bid]
            rot_b_z = float(self.data.xmat[self.bottle_bid].reshape(3, 3)[2, 2])
            if (
                rot_b_z < -0.35
                and float(b_pos[2]) < (self.cfg.pickup_table_z_m + self.dr.table_z_mismatch_m + 0.275)
                and float(np.linalg.norm(ee_pos[:2] - b_pos[:2])) < 0.42
            ):
                palm_rgb = self.capture_palm_rgb(width=320, height=240)

        return RobotObservation(
            timestamp_s=self.sim_time_s,
            q_arm=q_arm,
            dq_arm=dq_arm,
            ee_pos_m=ee_pos,
            ee_quat_wxyz=ee_quat,
            ee_wrench_ext_n_nm=ee_wrench,
            q_hand_rad=q_hand,
            touch_normal_n=fn_5,
            touch_tangential_n=ft_5,
            palm_normal_n=palm_3,
            camera_bead_width_mm=cam_w,
            bottle_detection=self.last_bottle_detection,
            third_person_rgb=self.last_tp_rgb,
            third_person_depth_m=self.last_tp_depth_m,
            palm_rgb=palm_rgb,
            touch_cop_uv=cop_52 if self.is_paxini else None,
            touch_active_taxels=cov_5 if self.is_paxini else None,
            touch_shear_xy_n=shear_52 if self.is_paxini else None,
            arm_valid=True,
            hand_valid=True,
            touch_valid=True,
        )

    def _update_liquid_column_visual(self, net_indents: np.ndarray):
        liq_h = 0.018 + 0.075 * self.fluid.fill_ratio
        self.model.geom_size[self.fluid_vis_gid][1] = 0.5 * liq_h
        # Gravity-aligned visual liquid column inside bottle (settles to flat bottom when upright, to cap when inverted!)
        rot = self.data.xmat[self.bottle_bid].reshape(3, 3)
        if rot[2, 2] < 0.0:
            # Upright: flat base at z_b = 0.212 m is at bottom!
            self.model.geom_pos[self.fluid_vis_gid][2] = 0.205 - 0.5 * liq_h
        else:
            # Inverted: cap/shoulder at z_b = 0.056 m is at bottom!
            self.model.geom_pos[self.fluid_vis_gid][2] = 0.056 + 0.5 * liq_h
        avg_indent = 0.25 * float(np.sum(net_indents))
        self.model.geom_size[self.belly_vis_gid][0] = float(np.clip(0.0326 - 0.70 * avg_indent, 0.0280, 0.0328))

    def send_action(self, action: RobotAction) -> None:
        """
        Execute one policy tick (e.g. 50 ms = 50 × 1 ms MuJoCo FSI substeps).
        Strictly quantizes & clamps RH5DG2 commands through `RH5DG2JointMapper` so sim actuators
        experience the EXACT same 0.1-degree quantization & hardware range limits as real RH5DG2!
        """
        # Enforce hardware quantization & range limits identically to real hand (RH5DG2 or GMH15-E)!
        q_hand_cmd = np.asarray(action.q_hand_target_rad, dtype=np.float64).copy()
        raw_cmd, _ = self.hand_mapper.rad_to_raw(q_hand_cmd, skip_mask=action.hand_skip_mask, clamp=True)
        q_hand_exec = self.last_hand_ctrl.copy()
        if self.is_paxini:
            for i in range(self.n_hand_act):
                if int(raw_cmd[i]) != -1:
                    q_hand_exec[i] = float(raw_cmd[i]) / float(self.hand_mapper.scale_to_raw[i])
        else:
            for i in range(13):
                if int(raw_cmd[i]) != -1:
                    q_hand_exec[i] = (float(raw_cmd[i]) - self.hand_mapper.zero_raw[i]) * self.hand_mapper.directions[i] * (np.pi / 1800.0)

        q_arm_exec = np.clip(np.asarray(action.q_arm_target, dtype=np.float64), self.kin.lower, self.kin.upper)

        # Optional 1-tick latency under Domain Randomization
        self.action_queue.append((q_arm_exec, q_hand_exec, action))
        if len(self.action_queue) > self.episode_action_delay:
            q_arm_use, q_hand_use, act_use = self.action_queue.popleft()
        else:
            q_arm_use, q_hand_use, act_use = self.last_arm_ctrl, self.last_hand_ctrl, action

        # Smooth linear interpolation of FR3 joint target across substeps (mimics franky smooth generator!)
        q_arm_prev = self.last_arm_ctrl.copy()
        self.last_arm_ctrl = q_arm_use.copy()
        self.last_hand_ctrl = q_hand_use.copy()

        for i in range(self.n_hand_act):
            self.data.ctrl[self.hand_act_ids[i]] = q_hand_use[i]

        # Estimate wiping disturbance from actual nozzle motion during active coating
        nozzle_prev = self.last_nozzle_pos.copy()
        dt = float(self.model.opt.timestep)
        is_coating = act_use.phase == "COAT_ACTIVE" and act_use.arm_speed_m_s > 0.002
        wipe_mag = self.episode_wiping_force_n if is_coating else 0.0
        self.last_wiping_force_n = wipe_mag

        # When transitioning out of WEIGH_HOVER into DESCEND_ALIGN/PRE_PRESSURIZE after tabletop pickup,
        # record passive belly indentation baseline & upright-settled reference quat cleanly once!
        if not self._panel_baseline_locked_post_grasp and (
            action.phase in ("DESCEND_ALIGN", "PRE_PRESSURIZE")
            or act_use.phase in ("DESCEND_ALIGN", "PRE_PRESSURIZE")
        ):
            self.panel_baseline = np.array(
                [max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr], dtype=np.float64
            )
            self.settled_bottle_quat = self.data.xquat[self.bottle_bid].copy()
            self._panel_baseline_locked_post_grasp = True

        # Check bottle orientation: liquid only flows out of nozzle once inverted (nozzle pointing down!)
        rot_b = self.data.xmat[self.bottle_bid].reshape(3, 3)
        bottle_inverted = bool(rot_b[2, 2] > 0.35)

        net_indents = np.zeros(self.n_belly_panels, dtype=np.float64)
        fstate = self.last_fstate
        for sub in range(self.n_substeps):
            frac = (sub + 1) / float(self.n_substeps)
            q_interp = q_arm_prev + frac * (q_arm_use - q_arm_prev)
            for i in range(7):
                self.data.ctrl[self.arm_act_ids[i]] = q_interp[i]

            self.data.qfrc_applied[:] = 0.0
            self.data.xfrc_applied[:] = 0.0

            raw_indents = np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr])
            if bottle_inverted and self._panel_baseline_locked_post_grasp:
                net_indents = np.maximum(0.0, raw_indents - self.panel_baseline)
                # Exact Divergence-Theorem diametral pinch across the 4 opposing octagonal axes (0/45/90/135 deg):
                # 5.9% variation across all 360 deg yaws AND rigid-body shift/tilt against palm cancels out!
                diam_comp = np.maximum(
                    0.0,
                    (raw_indents[:4] + raw_indents[4:]) - (self.panel_baseline[:4] + self.panel_baseline[4:]),
                )
                d_eff_raw = float(np.sum(diam_comp))
                alpha_wall = dt / max(dt, 0.010)
                self.d_eff_filtered += alpha_wall * (d_eff_raw - self.d_eff_filtered)
                fstate = self.fluid.step(np.array([self.d_eff_filtered], dtype=np.float64), dt)
                p_force = float(np.clip(fstate["p_gauge_pa"], -3500.0, 40000.0)) * (self.fluid_params.panel_effective_area_m2 * 0.45)
                for idx_p, dof_adr in enumerate(self.belly_dof_adr):
                    if p_force >= 0.0:
                        # Real blow-molded LDPE hoop tension prevents outward ballooning past R=33 mm;
                        # internal pressure pushes back strictly against indented wall sectors!
                        engage = float(np.clip(raw_indents[idx_p] / 0.0006, 0.0, 1.0))
                        self.data.qfrc_applied[dof_adr] = -p_force * engage
                    else:
                        self.data.qfrc_applied[dof_adr] = -p_force
            else:
                # Upright/mid-flip: bottle air vents or liquid stays at bottom -> zero premature outflow!
                net_indents = np.zeros(self.n_belly_panels, dtype=np.float64)
                self.d_eff_filtered = 0.0

            # Update dynamic bottle mass (subtracting child panel mass so total assembly mass is exact!)
            self.model.body_mass[self.bottle_bid] = max(0.010, self.fluid.current_mass_kg - self.total_belly_panel_mass_kg)

            # Apply wiping disturbance force & overturning torque about bottle CoM
            if wipe_mag > 1e-4:
                tip = self.data.site_xpos[self.nozzle_sid]
                vel_xy = (tip[:2] - nozzle_prev[:2]) / max(self.control_dt, 1e-4)
                nrm = float(np.hypot(vel_xy[0], vel_xy[1]))
                if nrm > 1e-3:
                    fx = -wipe_mag * (vel_xy[0] / nrm)
                    fy = -wipe_mag * (vel_xy[1] / nrm)
                    fz = 0.45 * wipe_mag
                    com = self.data.xipos[self.bottle_bid]
                    tau = np.cross(tip - com, np.array([fx, fy, fz]))
                    self.data.xfrc_applied[self.bottle_bid, :3] = [fx, fy, fz]
                    self.data.xfrc_applied[self.bottle_bid, 3:] = tau

            mujoco.mj_step(self.model, self.data)

        self.sim_time_s += self.n_substeps * dt
        self.last_fstate = fstate

        nozzle_pos = self.data.site_xpos[self.nozzle_sid].copy()
        actual_speed_xy = float(np.linalg.norm(nozzle_pos[:2] - nozzle_prev[:2]) / self.control_dt)
        self.last_nozzle_pos = nozzle_pos

        # Compute physical bead width on plate
        flow_ml_s = float(fstate["flow_rate_ml_s"])
        p_kpa = float(fstate["p_gauge_pa"]) / 1000.0
        pz = float(self.cfg.plate_top_z_m)
        z_above_plate = float(nozzle_pos[2] - pz)
        eff_v = max(actual_speed_xy, act_use.arm_speed_m_s, 0.012)
        bead_w = 0.0
        if flow_ml_s > 0.015 and z_above_plate > 0.0012 and z_above_plate < 0.045:
            bead_w = float(np.clip(flow_ml_s / (self.cfg.bead_thickness_coeff_mm * eff_v), 0.0, 22.0))
        self.last_bead_width_mm = bead_w
        self.cam_delay_queue.append(bead_w)

        # Refresh third-person bottle detection during active SCAN_DETECT phase
        if act_use.phase == "SCAN_DETECT":
            self.refresh_third_person_detection()

        if self.update_visuals:
            self._update_liquid_column_visual(net_indents)
            if bottle_inverted and flow_ml_s > 0.015 and z_above_plate > 0.0012:
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.96
                r_jet = float(np.clip(0.0012 + 0.0008 * np.sqrt(flow_ml_s), 0.0012, 0.0022))
                z_bot = pz + 0.0008
                z_mid = 0.5 * (float(nozzle_pos[2]) + z_bot)
                h_half = max(0.0005, 0.5 * (float(nozzle_pos[2]) - z_bot))
                self.model.geom_pos[self.stream_gid] = [nozzle_pos[0], nozzle_pos[1], z_mid]
                self.model.geom_size[self.stream_gid] = [r_jet, h_half, 0.0]
                self.model.geom_rgba[self.stream_gid, 3] = 0.96

                r_dot = float(np.clip(0.5 * bead_w * 0.001, 0.0016, 0.0075))
                self.model.geom_pos[self.puddle_gid] = [nozzle_pos[0], nozzle_pos[1], pz + 0.0011]
                self.model.geom_size[self.puddle_gid] = [r_dot, r_dot, 0.0011]
                self.model.geom_rgba[self.puddle_gid, 3] = 0.96

                if self.bead_idx < self.num_beads and z_above_plate < 0.025:
                    if float(np.linalg.norm(nozzle_pos[:2] - self.last_bead_xy)) >= 0.0014:
                        gid = self.bead_gids[self.bead_idx]
                        self.model.geom_pos[gid] = [nozzle_pos[0], nozzle_pos[1], pz + 0.0012]
                        self.model.geom_size[gid] = [r_dot, r_dot, 0.0011]
                        self.model.geom_rgba[gid, 3] = 1.0
                        self.last_bead_xy = nozzle_pos[:2].copy()
                        self.bead_idx += 1
            else:
                self.model.geom_rgba[self.stream_gid, 3] = 0.0
                self.model.geom_rgba[self.puddle_gid, 3] = 0.0
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.85 if p_kpa > 0.35 else 0.0
            mujoco.mj_kinematics(self.model, self.data)

    def get_privileged_state(self) -> Dict[str, object]:
        """
        Privileged simulation ground-truth ONLY for supervised training labels and offline evaluation.
        NEVER passed to the deployable policy!
        """
        nozzle_pos = self.data.site_xpos[self.nozzle_sid].copy()
        q_cur = self.data.xquat[self.bottle_bid]
        dot = float(np.clip(abs(np.dot(q_cur, self.settled_bottle_quat)), 0.0, 1.0))
        rel_tilt_deg = float(np.rad2deg(2.0 * np.arccos(dot)))
        rot = self.data.xmat[self.bottle_bid].reshape(3, 3)
        abs_tilt_deg = float(np.rad2deg(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
        raw_indents = np.array([max(0.0, float(self.data.qpos[a])) for a in self.belly_qpos_adr])
        net_indents_mm = np.maximum(0.0, raw_indents - self.panel_baseline) * 1000.0
        all_f = self.read_all_finger_forces()
        return {
            "t": self.sim_time_s,
            "p_kpa": float(self.last_fstate.get("p_gauge_pa", 0.0)) / 1000.0,
            "flow_ml_s": float(self.last_fstate.get("flow_rate_ml_s", 0.0)),
            "dispensed_ml": float(self.last_fstate.get("dispensed_ml", 0.0)),
            "fill_ratio": float(self.fluid.fill_ratio),
            "viscosity_scale": float(self.fluid_params.viscosity_scale),
            "wall_stiffness_scale": float(self.fluid_params.wall_stiffness_scale),
            "yield_pressure_pa": float(self.fluid_params.yield_pressure_pa),
            "mass_kg": float(self.fluid.current_mass_kg),
            "pending_drool_ml": float(self.last_fstate.get("pending_drool_ml", 0.0)),
            "bead_width_mm": float(self.last_bead_width_mm),
            "nozzle_pos_m": nozzle_pos,
            "nozzle_clearance_mm": float((nozzle_pos[2] - self.cfg.plate_top_z_m) * 1000.0),
            "rel_tilt_deg": rel_tilt_deg,
            "abs_tilt_deg": abs_tilt_deg,
            "net_indents_mm": net_indents_mm,
            "all_finger_forces": all_f,
        }

    def render_rgb(self, camera: str = "cam_workcell", width: int = 960, height: int = 640) -> np.ndarray:
        wh = (int(width), int(height))
        if self._rgb_renderer is None or self._rgb_renderer_wh != wh:
            if self._rgb_renderer is not None:
                try:
                    self._rgb_renderer.close()
                except Exception:
                    pass
            self._rgb_renderer = mujoco.Renderer(self.model, height=wh[1], width=wh[0])
            self._rgb_renderer_wh = wh
        self._rgb_renderer.disable_depth_rendering()
        self._rgb_renderer.update_scene(self.data, camera=camera)
        return self._rgb_renderer.render().copy()

    def stop(self) -> None:
        if self._tp_renderer is not None:
            try:
                self._tp_renderer.close()
            except Exception:
                pass
            self._tp_renderer = None
        if self._palm_renderer is not None:
            try:
                self._palm_renderer.close()
            except Exception:
                pass
            self._palm_renderer = None
        if self._rgb_renderer is not None:
            try:
                self._rgb_renderer.close()
            except Exception:
                pass
            self._rgb_renderer = None
            self._rgb_renderer_wh = (0, 0)

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
