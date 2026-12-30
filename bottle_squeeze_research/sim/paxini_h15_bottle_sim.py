"""
Real PaXini GMH15 / DexH15 (Hardware Version E: 7 Active Motors, 15 Revolute DoFs,
Calibrated Underactuated 4-Finger Fixed Tendons + 4th-Order PIP->DIP Linkages +
5 Fingertip 3-Axis PX6AX-GEN3 Tactile Sensors + 17.5 mm FR3 Flange Adapter)
× User's Exact Measured Ø66 mm × 225 mm (500 mL) Soft Squeeze Bottle Simulation.

Usage:
  # Render HD MP4 video + 6-frame storyboard:
  MUJOCO_GL=egl python3 bottle_squeeze_research/sim/paxini_h15_bottle_sim.py

  # Launch live interactive 3D MuJoCo viewer:
  python3 bottle_squeeze_research/sim/paxini_h15_bottle_sim.py --view
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle
from controllers import LCornerTrajectory, target_flow_for_width

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results_paxini_h15"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_BUNDLED_PAXINI = ROOT / "fr3_sim2real/assets/robots/paxini_h15"
URDF_SRC = _BUNDLED_PAXINI / "urdf/DexH15_right_urdf.urdf"
MESH_DIR = _BUNDLED_PAXINI / "meshes"
ADAPTER_STL = MESH_DIR / "paxini_h15_fr3_flange_3dprint_ppacf.stl"

if not URDF_SRC.exists():
    URDF_SRC = ROOT.parent.parent / "paxiniHand/H15_right_urdF/DexH15_right_urdf/urdf/DexH15_right_urdf.urdf"
    MESH_DIR = ROOT.parent.parent / "paxiniHand/H15_right_urdF/DexH15_right_urdf/meshes"
    ADAPTER_STL = ROOT.parent.parent / "paxiniHand/fr3_flange_adapter/paxini_h15_fr3_flange_3dprint_ppacf.stl"

# Exact GMH15-E calibrated kinematics & dynamics (from paxiniHand/sim_params/GMH15_E_仿真运动学参数说明.md)
GMH15_TENDON_COEF_MCP = 0.466848
GMH15_TENDON_COEF_PIP = 0.247175
GMH15_PIP_TO_DIP_POLY = "0.0 0.558195 0.056916 0.356104 -0.147159"

# Exact CAD seating of DexH15 right_palm_link on top of 17.5 mm FR3 adapter (CRADLE_OFFSET_Y = 10.5 mm)
# Canonical hand_flange frame:
#   Origin = FR3 ISO 9409-1-A50 mating face (Z_hf = 0; adapter top seating face at Z_hf = +17.5 mm)
#   +X_hf  = palm normal (pointing outward from palm toward grasped bottle)
#   +Y_hf  = pinky -> index
#   +Z_hf  = wrist -> fingertips
# Rotation R_hf_dex = [[0, 1, 0], [1, 0, 0], [0, 0, -1]] -> quat_wxyz = (0, +0.707107, +0.707107, 0)
DEXH15_PALM_POS_IN_HF = "-0.0426 0.0 -0.0335"
DEXH15_PALM_QUAT_IN_HF = "0 0.707107 0.707107 0"
DEXH15_ADAPTER_QUAT_IN_HF = "0.707107 0 0 0.707107"


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont:
    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _export_paxini_h15_mjcf_parts(
    urdf_path: Path = URDF_SRC,
    mesh_dir: Path = MESH_DIR,
    adapter_stl: Optional[Path] = ADAPTER_STL,
) -> Tuple[str, str]:
    """
    Compile official PaXini DexH15_right_urdf via MuJoCo and return (assets_xml, hand_inner_xml)
    with:
      - Exact GMH15-E calibrated joint springs, springref (-0.737 rad on PIP), and dry frictionloss
      - Named 5-fingertip PX6AX-GEN3 collision geoms (`col_pinky_tip`..`col_thumb_tip`) & `col_palm`
      - Optional 17.5 mm FR3 adapter visual mesh seated flush at Z_hf = 0..17.5 mm!
    """
    urdf_tree = ET.parse(urdf_path)
    urdf_root = urdf_tree.getroot()
    g_counter = 0
    for link in urdf_root.findall("link"):
        lname = link.attrib.get("name", "link")
        for tag in ("visual", "collision"):
            for elem in link.findall(tag):
                g_counter += 1
                elem.attrib["name"] = f"{lname}_{tag}_{g_counter}"
                for m_el in elem.findall(".//mesh"):
                    fn = m_el.attrib.get("filename", "")
                    fn = fn.replace("package://DexH15_right_urdf/meshes/", str(mesh_dir) + "/")
                    fn = fn.replace("package://DexH15_left_urdf/meshes/", str(mesh_dir) + "/")
                    m_el.attrib["filename"] = fn

    mj_el = ET.Element("mujoco")
    ET.SubElement(mj_el, "compiler", strippath="false", discardvisual="false", balanceinertia="true")
    urdf_root.insert(0, mj_el)
    txt = ET.tostring(urdf_root, encoding="unicode")
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as tf:
        tf.write(txt)
        tmp_urdf = tf.name
    tmp_xml = f"/tmp/paxini_h15_compiled_{os.getpid()}.xml"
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
            if "tactile" in mesh_name:
                g.attrib["rgba"] = "0.08 0.72 0.76 1"  # PX6AX-GEN3 3-axis tactile sensors in teal
            elif "camera" in mesh_name:
                g.attrib["rgba"] = "0.10 0.12 0.16 1"
            elif "palm" in mesh_name:
                g.attrib["rgba"] = "0.22 0.25 0.30 1"
            else:
                g.attrib["rgba"] = "0.78 0.80 0.84 1"
        else:
            g.attrib["group"] = "3"
            if "camera" in mesh_name:
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
            else:
                g.attrib["contype"] = "2"
                g.attrib["conaffinity"] = "1"
                g.attrib["friction"] = "1.22 0.008 0.002"
                g.attrib["condim"] = "4"
                g.attrib["solref"] = "0.005 1.0"
                g.attrib["solimp"] = "0.90 0.96 0.001"
                if "palm" in mesh_name:
                    g.attrib["name"] = "col_palm"
                elif "thumb_tactile" in mesh_name:
                    g.attrib["name"] = "col_thumb_tip"
                elif "index_tactile" in mesh_name:
                    g.attrib["name"] = "col_index_tip"
                elif "middle_tactile" in mesh_name:
                    g.attrib["name"] = "col_middle_tip"
                elif "ring_tactile" in mesh_name:
                    g.attrib["name"] = "col_ring_tip"
                elif "pinky_tactile" in mesh_name:
                    g.attrib["name"] = "col_pinky_tip"

    for b in world_el.iter("body"):
        b.attrib["gravcomp"] = "1"

    # Exact GMH15-E calibrated joint springs & friction (Section 5.2 & 6.1 of GMH15_E doc)
    for j in world_el.iter("joint"):
        jn = j.attrib["name"]
        j.attrib["armature"] = "0.002"
        if "thumb" in jn:
            j.attrib["damping"] = "0.08"
            j.attrib["frictionloss"] = "0.020"
            j.attrib["actuatorfrcrange"] = "-8 8"
        elif jn.endswith("_joint_0"):
            # Underactuated MCP: k_MCP = 0, frictionloss = 0.063 N*m
            j.attrib["stiffness"] = "0"
            j.attrib["frictionloss"] = "0.063"
            j.attrib["damping"] = "0.015"
        elif jn.endswith("_joint_1"):
            # Underactuated PIP: k_PIP = 0.025 N*m/rad, springref = -0.737 rad (-42.2 deg), frictionloss = 0.050 N*m
            j.attrib["stiffness"] = "0.025"
            j.attrib["springref"] = "-0.737"
            j.attrib["frictionloss"] = "0.050"
            j.attrib["damping"] = "0.015"
        elif jn.endswith("_joint_2"):
            # Linked DIP driven by 4th-order equality constraint
            j.attrib["damping"] = "0.005"

    asset_lines = [ET.tostring(c, encoding="unicode") for c in asset_el]
    adapter_geom_xml = ""
    if adapter_stl is not None and Path(adapter_stl).exists():
        asset_lines.append(
            f'<mesh name="paxini_fr3_adapter" file="{Path(adapter_stl).resolve()}" scale="0.001 0.001 0.001"/>'
        )
        adapter_geom_xml = (
            f'<geom name="paxini_fr3_adapter_vis" type="mesh" mesh="paxini_fr3_adapter" '
            f'pos="0 0 0" quat="{DEXH15_ADAPTER_QUAT_IN_HF}" rgba="0.30 0.34 0.39 1" '
            f'group="1" contype="0" conaffinity="0"/>\n'
        )

    palm_inner = "\n".join(ET.tostring(c, encoding="unicode") for c in world_el)
    # Wrap inside canonical hand_flange frame: adapter at Z_hf=0..17.5mm, right_palm_link flush on Z_hf=17.5mm!
    hand_inner_str = (
        f"{adapter_geom_xml}"
        f'<body name="dexh15_palm_mount" pos="{DEXH15_PALM_POS_IN_HF}" quat="{DEXH15_PALM_QUAT_IN_HF}" gravcomp="1">\n'
        f"{palm_inner}\n"
        f"</body>"
    )
    return "\n".join(asset_lines), hand_inner_str


def paxini_tendon_and_equality_xml(side: str = "right") -> Tuple[str, str, str]:
    """Return exact (tendon_xml, equality_xml, actuator_xml) for PaXini GMH15-E 7-motor hand."""
    tendon_xml = f"""  <tendon>
    <fixed name="{side}_index_tendon">
      <joint joint="{side}_index_joint_0" coef="{GMH15_TENDON_COEF_MCP}"/>
      <joint joint="{side}_index_joint_1" coef="{GMH15_TENDON_COEF_PIP}"/>
    </fixed>
    <fixed name="{side}_middle_tendon">
      <joint joint="{side}_middle_joint_0" coef="{GMH15_TENDON_COEF_MCP}"/>
      <joint joint="{side}_middle_joint_1" coef="{GMH15_TENDON_COEF_PIP}"/>
    </fixed>
    <fixed name="{side}_ring_tendon">
      <joint joint="{side}_ring_joint_0" coef="{GMH15_TENDON_COEF_MCP}"/>
      <joint joint="{side}_ring_joint_1" coef="{GMH15_TENDON_COEF_PIP}"/>
    </fixed>
    <fixed name="{side}_pinky_tendon">
      <joint joint="{side}_pinky_joint_0" coef="{GMH15_TENDON_COEF_MCP}"/>
      <joint joint="{side}_pinky_joint_1" coef="{GMH15_TENDON_COEF_PIP}"/>
    </fixed>
  </tendon>"""

    equality_xml = f"""  <equality>
    <joint name="{side}_index_dip_mimic" joint1="{side}_index_joint_2" joint2="{side}_index_joint_1" polycoef="{GMH15_PIP_TO_DIP_POLY}" solref="0.004 1"/>
    <joint name="{side}_middle_dip_mimic" joint1="{side}_middle_joint_2" joint2="{side}_middle_joint_1" polycoef="{GMH15_PIP_TO_DIP_POLY}" solref="0.004 1"/>
    <joint name="{side}_ring_dip_mimic" joint1="{side}_ring_joint_2" joint2="{side}_ring_joint_1" polycoef="{GMH15_PIP_TO_DIP_POLY}" solref="0.004 1"/>
    <joint name="{side}_pinky_dip_mimic" joint1="{side}_pinky_joint_2" joint2="{side}_pinky_joint_1" polycoef="{GMH15_PIP_TO_DIP_POLY}" solref="0.004 1"/>
  </equality>"""

    # 7 Active GMH15-E Motors (4 bidirectional underactuated tendons + 3 fully actuated thumb joints; >20 N fingertip spec!)
    # Real GMH15-E position loop tracks within <0.3 deg -> stiff tendon kp=125, kv=5.5 (force-capped cleanly at hardware spec)
    actuator_xml = f"""    <position name="act_pinky_tendon" tendon="{side}_pinky_tendon" ctrlrange="0 1" kp="130" kv="5.5" forcerange="-34 34"/>
    <position name="act_ring_tendon" tendon="{side}_ring_tendon" ctrlrange="0 1" kp="130" kv="5.5" forcerange="-34 34"/>
    <position name="act_middle_tendon" tendon="{side}_middle_tendon" ctrlrange="0 1" kp="115" kv="5.0" forcerange="-28 28"/>
    <position name="act_index_tendon" tendon="{side}_index_tendon" ctrlrange="0 1" kp="115" kv="5.0" forcerange="-28 28"/>
    <position name="act_thumb_cmc" joint="{side}_thumb_joint_0" ctrlrange="0 1.9129" kp="14.0" kv="1.0" forcerange="-3.2 3.2"/>
    <position name="act_thumb_mcp" joint="{side}_thumb_joint_1" ctrlrange="0 1.5184" kp="13.0" kv="0.95" forcerange="-3.0 3.0"/>
    <position name="act_thumb_ip" joint="{side}_thumb_joint_2" ctrlrange="0 2.0944" kp="11.0" kv="0.85" forcerange="-2.6 2.6"/>"""

    return tendon_xml, equality_xml, actuator_xml


def paxini_pip_to_dip(q_pip: float) -> float:
    return float(
        0.558195 * q_pip
        + 0.056916 * (q_pip ** 2)
        + 0.356104 * (q_pip ** 3)
        - 0.147159 * (q_pip ** 4)
    )


def map_paxini_hold_squeeze(hold_level: float, squeeze_level: float) -> np.ndarray:
    """
    Role-decoupled 7-motor command vector in canonical actuator order:
      [L_pinky, L_ring, L_middle, L_index, thumb_cmc_rad, thumb_mcp_rad, thumb_ip_rad]
    strictly inside GMH15-E hardware limits!
      - hold_level in [-0.85, 1.60]: negative opens pinky+ring off rigid collar (belly_only / synergy release)
      - squeeze_level in [-0.75, 1.55]: negative retracts index+middle+thumb cleanly off belly for suck-back!
    """
    h = float(np.clip(hold_level, -0.85, 1.60))
    s = float(np.clip(squeeze_level, -0.75, 1.55))

    if h >= 0.0:
        L_pinky = float(np.clip(0.54 + 0.19 * h, 0.04, 0.96))
        L_ring = float(np.clip(0.56 + 0.19 * h, 0.04, 0.98))
    else:
        L_pinky = float(np.clip(0.54 + 0.62 * h, 0.02, 0.54))
        L_ring = float(np.clip(0.56 + 0.64 * h, 0.02, 0.56))

    if s >= 0.0:
        s_lin = min(s, 1.04)
        s_ext = max(0.0, s - 1.04)
        L_idx = float(np.clip(0.54 + 0.21 * s_lin + 0.22 * s_ext, 0.06, 0.96))
        L_mid = float(np.clip(0.56 + 0.21 * s_lin + 0.22 * s_ext, 0.06, 0.98))
        t0 = float(np.clip(1.32 + 0.06 * s_lin + 0.14 * s_ext, 1.10, 1.88))
        t1 = float(np.clip(0.50 + 0.38 * s_lin + 0.36 * s_ext, 0.04, 1.48))
        t2 = float(np.clip(0.68 + 0.54 * s_lin + 0.48 * s_ext, 0.05, 2.04))
    else:
        # Clean retraction off belly so elastic wall rebounds completely -> ΔP < -0.30 kPa!
        L_idx = float(np.clip(0.54 + 0.72 * s, 0.04, 0.54))
        L_mid = float(np.clip(0.56 + 0.74 * s, 0.04, 0.56))
        t0 = float(np.clip(1.32 + 0.20 * s, 1.05, 1.32))
        t1 = float(np.clip(0.50 + 0.72 * s, 0.02, 0.50))
        t2 = float(np.clip(0.68 + 0.95 * s, 0.02, 0.68))

    return np.array([L_pinky, L_ring, L_mid, L_idx, t0, t1, t2], dtype=np.float64)


def build_paxini_h15_66mm_scene_xml(
    wall_stiffness_scale: float = 1.0,
    num_bead_dots: int = 260,
    assets_and_hand: Optional[Tuple[str, str]] = None,
) -> str:
    """Build full MuJoCo MJCF for standalone 3-DoF wrist + PaXini DexH15 + Ø66×225 mm 500 mL soft bottle."""
    if assets_and_hand is None:
        assets_xml, hand_inner_xml = _export_paxini_h15_mjcf_parts()
    else:
        assets_xml, hand_inner_xml = assets_and_hand

    tendon_xml, equality_xml, hand_acts_xml = paxini_tendon_and_equality_xml("right")

    k_sec = 480.0 * float(wall_stiffness_scale)
    c_sec = 8.0 * float(np.sqrt(max(0.2, wall_stiffness_scale)))
    belly_sector_xml = []
    for k in range(8):
        th = k * (2.0 * np.pi / 8.0)
        cx, cy = 0.0290 * np.cos(th), 0.0290 * np.sin(th)
        q_w, q_z = np.cos(0.5 * th), np.sin(0.5 * th)
        belly_sector_xml.append(
            f'      <body name="belly_s{k}" pos="{cx:.5f} {cy:.5f} 0.149" quat="{q_w:.6f} 0 0 {q_z:.6f}">\n'
            f'        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>\n'
            f'        <joint name="j_belly_s{k}" type="slide" axis="-1 0 0" range="-0.0005 0.012" '
            f'solreflimit="0.002 1" solimplimit="0.98 0.995 0.0002" stiffness="{k_sec:.1f}" damping="{c_sec:.2f}"/>\n'
            f'        <geom name="g_belly_s{k}" type="box" size="0.0040 0.0102 0.047" group="3"\n'
            f'              contype="1" conaffinity="2" friction="1.25 0.008 0.002" condim="4"/>\n'
            f'      </body>'
        )
    belly_str = "\n".join(belly_sector_xml)

    bead_geoms = "\n".join(
        f'    <geom name="bead_{i}" type="ellipsoid" pos="0 0 0.0012" size="0.0005 0.0005 0.0005" '
        f'rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>'
        for i in range(num_bead_dots)
    )

    guide_xml = [
        '<geom name="lguide_1" type="box" pos="0.035 0.000 0.0003" size="0.036 0.0036 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
        '<geom name="lguide_2" type="box" pos="0.090 0.055 0.0003" size="0.0036 0.036 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
    ]
    for k in range(12):
        th = -0.5 * np.pi + (k + 0.5) / 12.0 * (0.5 * np.pi)
        gx = 0.070 + 0.020 * np.cos(th)
        gy = 0.020 + 0.020 * np.sin(th)
        guide_xml.append(
            f'<geom name="lguide_arc_{k}" type="cylinder" pos="{gx:.4f} {gy:.4f} 0.0003" '
            f'size="0.0036 0.00025" rgba="0.14 0.56 0.64 0.85" contype="0" conaffinity="0"/>'
        )
    guide_str = "\n    ".join(guide_xml)

    # Calibrated bottle pocket in canonical hand_flange: [0.052, -0.100, 0.114]
    # With bottle nozzle at [0, 0, 0.010]: hand_flange origin at [-0.052, +0.114, +0.110]
    xml = f"""<mujoco model="paxini_h15_66x225mm_bottle_sim">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="60" noslip_iterations="4"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.34 0.36 0.40" specular="0.30 0.30 0.30"/>
    <rgba haze="0.93 0.95 0.98 1"/>
    <quality shadowsize="2048"/>
    <global offwidth="1280" offheight="960"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.92 0.94 0.97" rgb2="0.82 0.86 0.91" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89" width="512" height="512"/>
    <material name="table_mat" texture="grid_tex" texrepeat="14 14" reflectance="0.06"/>
    <material name="plate_mat" rgba="0.86 0.88 0.91 1" specular="0.12" shininess="0.20"/>
    <material name="ldpe_translucent" rgba="0.91 0.93 0.95 0.38" specular="0.35" shininess="0.45"/>
    <material name="ldpe_shoulder" rgba="0.89 0.92 0.95 0.56" specular="0.30" shininess="0.35"/>
    <material name="cap_white" rgba="0.95 0.96 0.98 0.94" specular="0.22" shininess="0.30"/>
    <material name="dark_liquid" rgba="0.20 0.11 0.06 0.96" specular="0.42" shininess="0.65"/>
    {assets_xml}
  </asset>

  <worldbody>
    <light pos="0.35 -0.45 0.75" dir="-0.4 0.5 -0.8" diffuse="0.82 0.82 0.80" castshadow="true"/>
    <light pos="-0.40 0.35 0.65" dir="0.4 -0.3 -0.7" diffuse="0.45 0.48 0.52" castshadow="false"/>

    <camera name="cam_iso" pos="0.26 -0.35 0.24" xyaxes="0.84 0.54 0.0 -0.20 0.31 0.93" fovy="44"/>
    <camera name="cam_side" pos="0.03 -0.36 0.13" xyaxes="1.0 0.0 0.0 0.0 0.10 0.99" fovy="42"/>
    <camera name="cam_top_plate" pos="0.045 -0.14 0.29" xyaxes="1.0 0.0 0.0 0.0 0.84 0.54" fovy="42"/>
    <camera name="cam_closeup" pos="0.16 -0.15 0.075" xyaxes="0.72 0.69 0.0 -0.15 0.15 0.98" fovy="38"/>

    <geom name="table" type="plane" pos="0 0 -0.008" size="1.2 1.2 0.01" material="table_mat" contype="4" conaffinity="1"/>
    <geom name="test_plate" type="box" pos="0.045 0.045 -0.004" size="0.125 0.125 0.004" material="plate_mat"
          contype="4" conaffinity="1" friction="0.35 0.005 0.001"/>
    {guide_str}

    <geom name="nozzle_stream" type="cylinder" pos="0 0 0.004" size="0.0016 0.003"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>
    <geom name="nozzle_puddle" type="ellipsoid" pos="0 0 0.001" size="0.0020 0.0020 0.0012"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>

{bead_geoms}

    <!-- REAL PaXini DexH15 (GMH15-E) RIGHT HAND + 17.5 mm FR3 ADAPTER ON 3-AXIS WRIST -->
    <body name="arm_wrist" pos="-0.057 0.124 0.110" gravcomp="1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <joint name="arm_x" type="slide" axis="1 0 0" range="-0.12 0.24" damping="25.0"/>
      <joint name="arm_y" type="slide" axis="0 1 0" range="-0.12 0.24" damping="25.0"/>
      <joint name="arm_z" type="slide" axis="0 0 1" range="-0.06 0.16" damping="25.0"/>
      <geom name="arm_flange_vis" type="cylinder" pos="0 0.030 0" quat="0.707107 0.707107 0 0"
            size="0.0315 0.030" rgba="0.58 0.62 0.68 0.95" contype="0" conaffinity="0"/>
      <!-- Canonical hand_flange rotated Rx(+90 deg): X_hf->+Xw, Y_hf->+Zw, Z_hf->-Yw -->
      <body name="paxini_mount" pos="0 0 0" quat="0.707107 0.707107 0 0" gravcomp="1">
        {hand_inner_xml}
      </body>
    </body>

    <!-- USER'S EXACT Ø66 mm × 225 mm (500 mL) SEGMENTED RIGID-SOFT SQUEEZE BOTTLE -->
    <body name="bottle_root" pos="0.0 0.0 0.010">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 0.105" mass="0.275" diaginertia="0.00095 0.00095 0.00019"/>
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
      <geom name="shoulder_rigid_ring" type="cylinder" pos="0 0 0.0830" size="0.0330 0.0180" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.35 0.010 0.003" condim="4"/>

      <geom name="fluid_column_vis" type="cylinder" pos="0 0 0.095" size="0.0285 0.036" material="dark_liquid"
            contype="0" conaffinity="0"/>
      <geom name="belly_core_vis" type="cylinder" pos="0 0 0.145" size="0.0326 0.080" material="ldpe_translucent"
            contype="0" conaffinity="0"/>
      <geom name="belly_inner_stop" type="cylinder" pos="0 0 0.152" size="0.0215 0.046" rgba="0.5 0.5 0.5 0.0"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>
      <geom name="bottle_top_base" type="cylinder" pos="0 0 0.2115" size="0.0330 0.0135" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

{belly_str}
    </body>
  </worldbody>

{tendon_xml}

{equality_xml}

  <actuator>
    <position name="act_arm_x" joint="arm_x" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_y" joint="arm_y" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_z" joint="arm_z" kp="5000" kv="200" forcerange="-350 350"/>
{hand_acts_xml}
  </actuator>
</mujoco>
"""
    return xml


def run_demo_and_render(view: bool = False):
    """Run L-corner coating demo on standalone PaXini DexH15 + 500 mL soft bottle and save storyboard + MP4."""
    from paxini_h15_experiments import RealPaxiniH15ExperimentEnv

    env = RealPaxiniH15ExperimentEnv(fill_ratio=0.40, viscosity_scale=1.0, control_dt=0.01)
    env.reset(fill_ratio=0.40, viscosity_scale=1.0, grasp_mode="decoupled")
    traj = LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070, v_straight=0.042, v_corner=0.015)
    dt = 0.01
    target_w = 6.5

    if view:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(env.model, env.data) as v:
            v.cam.lookat[:] = [0.035, 0.025, 0.115]
            v.cam.distance = 0.48
            v.cam.azimuth = 128
            v.cam.elevation = -22
            s, t_post, sqz_cmd, int_e, pre_done = 0.0, 0.0, 0.12, 0.0, False
            last_q, last_p = 0.0, 0.0
            for step in range(900):
                if not v.is_running():
                    break
                ps = traj.sample_by_arc(s)
                is_active = s < traj.total_len
                v_cmd, lift_z = ps.v_nom, 0.0
                if not pre_done:
                    v_cmd = 0.0
                    sqz_cmd = min(0.95, sqz_cmd + 0.85 * dt)
                    if (step > 12 and (last_q >= 0.20 or last_p > 3.6)) or step > 110:
                        pre_done = True
                elif is_active:
                    tau_lead = 0.16 + 0.28 * (1.0 - env.fluid.fill_ratio)
                    ps_a = traj.sample_by_arc(s + ps.v_nom * tau_lead)
                    if (traj.total_len - s) < (0.009 + 0.010 * (1.0 - env.fluid.fill_ratio)):
                        sqz_cmd = max(-0.55, sqz_cmd - 3.2 * dt)
                    else:
                        err_q = target_flow_for_width(target_w, ps_a.v_nom) - last_q
                        int_e = float(np.clip(int_e + err_q * dt, -0.45, 0.45))
                        sqz_cmd = float(np.clip(sqz_cmd + (1.1 + 1.5 * (1.0 - env.fluid.fill_ratio)) * (1.35 * err_q + 0.60 * int_e) * dt, -0.10, 1.08))
                        if last_q > 0.04:
                            v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * (last_q / (1.40 * target_w)), 0.010, ps.v_nom * 1.55 if ps.curvature > 1.0 else 0.062))
                else:
                    sqz_cmd = max(-0.60, sqz_cmd - 3.6 * dt)
                    lift_z = 0.022 * min(1.0, max(0.0, (t_post - 0.20) / 0.55))
                reg_xy = env.settled_nozzle_offset_xyz[:2]
                info = env.step(0.98, sqz_cmd, (float(ps.xy[0] - reg_xy[0]), float(ps.xy[1] - reg_xy[1]), lift_z),
                                (float(ps.tangent[0]), float(ps.tangent[1])), 1.15 if is_active and v_cmd > 0.002 else 0.0, v_cmd, update_visuals=True)
                last_q, last_p = info["flow_ml_s"], info["p_kpa"]
                v.sync()
                time.sleep(dt)
                if is_active:
                    s += v_cmd * dt
                else:
                    t_post += dt
                    if t_post >= 0.80:
                        break
        return

    renderer = mujoco.Renderer(env.model, height=540, width=720)
    frames: List[np.ndarray] = []
    stage_frames: Dict[str, Tuple[np.ndarray, str]] = {}

    s, t_post, sqz_cmd, int_e, pre_done = 0.0, 0.0, 0.12, 0.0, False
    last_q, last_p = 0.0, 0.0
    for step in range(900):
        ps = traj.sample_by_arc(s)
        is_active = s < traj.total_len
        dist_end = max(0.0, traj.total_len - s)
        v_cmd, lift_z = ps.v_nom, 0.0
        if not pre_done:
            v_cmd = 0.0
            sqz_cmd = min(0.95, sqz_cmd + 0.85 * dt)
            q_init = target_flow_for_width(target_w, traj.v_straight * 0.72)
            if (step > 12 and (last_q >= 0.72 * q_init or last_p > 3.6)) or step > 110:
                pre_done = True
        elif is_active:
            tau_lead = 0.16 + 0.28 * (1.0 - env.fluid.fill_ratio)
            ps_a = traj.sample_by_arc(s + ps.v_nom * tau_lead)
            if dist_end < (0.009 + 0.010 * (1.0 - env.fluid.fill_ratio)):
                sqz_cmd = max(-0.55, sqz_cmd - 3.2 * dt)
                if last_q > 0.04:
                    v_cmd = float(np.clip(last_q / (1.40 * target_w), 0.016, 0.058))
            else:
                err_q = target_flow_for_width(target_w, ps_a.v_nom) - last_q
                int_e = float(np.clip(int_e + err_q * dt, -0.45, 0.45))
                sqz_cmd = float(np.clip(sqz_cmd + (1.1 + 1.5 * (1.0 - env.fluid.fill_ratio)) * (1.35 * err_q + 0.60 * int_e) * dt, -0.10, 1.08))
                if last_q > 0.04:
                    v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * (last_q / (1.40 * target_w)), 0.010, ps.v_nom * 1.55 if ps.curvature > 1.0 else 0.062))
        else:
            if t_post < 0.25:
                sqz_cmd = max(-0.24, sqz_cmd - 4.2 * dt)
            else:
                sqz_cmd = min(0.10, sqz_cmd + 2.2 * dt)
            lift_z = 0.024 * min(1.0, max(0.0, (t_post - 0.18) / 0.50))

        reg_xy = env.settled_nozzle_offset_xyz[:2]
        hold_now = 1.32 if (not is_active or dist_end < 0.018) else 1.08
        info = env.step(
            hold_now, sqz_cmd,
            (float(ps.xy[0] - reg_xy[0]), float(ps.xy[1] - reg_xy[1]), lift_z),
            (float(ps.tangent[0]), float(ps.tangent[1])),
            1.15 if is_active and v_cmd > 0.002 else 0.0,
            v_cmd,
            update_visuals=True,
        )
        last_q, last_p = info["flow_ml_s"], info["p_kpa"]

        if step % 3 == 0:
            renderer.update_scene(env.data, camera="cam_iso")
            im = renderer.render().copy()
            frames.append(im)
            if "1_pre" not in stage_frames and step == 18:
                stage_frames["1_pre"] = (im, f"(1) 预压建压 ΔP={last_p:+.1f} kPa")
            elif "2_leg1" not in stage_frames and s >= 0.032:
                stage_frames["2_leg1"] = (im, f"(2) 第一直段 w={info['bead_width_mm']:.1f} mm")
            elif "3_corner_in" not in stage_frames and s >= 0.072:
                stage_frames["3_corner_in"] = (im, f"(3) 圆角前瞻卸压 w={info['bead_width_mm']:.1f} mm")
            elif "4_corner_out" not in stage_frames and s >= 0.105:
                stage_frames["4_corner_out"] = (im, f"(4) 出弯恢复加压 w={info['bead_width_mm']:.1f} mm")
            elif "5_leg2" not in stage_frames and s >= 0.150:
                stage_frames["5_leg2"] = (im, f"(5) 第二直段稳态 w={info['bead_width_mm']:.1f} mm")
            elif "6_suck" not in stage_frames and (not is_active) and t_post >= 0.45:
                stage_frames["6_suck"] = (im, f"(6) 负压回吸抬瓶 ΔP={last_p:+.2f} kPa")

        if is_active:
            s += v_cmd * dt
        else:
            t_post += dt
            if t_post >= 0.80:
                break

    renderer.close()
    # Save 2x3 storyboard
    cw, ch = 460, 345
    canvas = Image.new("RGB", (cw * 3 + 24, ch * 2 + 88), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 12),
        "真实 PaXini DexH15 (GMH15-E 欠驱动肌腱手) × Ø66×225 mm 软瓶六阶段 L 型涂布实拍分镜",
        fill=(18, 40, 60),
        font=_load_cjk_font(20),
    )
    for idx, k in enumerate(sorted(stage_frames.keys())[:6]):
        im_arr, title = stage_frames[k]
        im = Image.fromarray(im_arr).resize((cw, ch - 28), getattr(Image, "Resampling", Image).LANCZOS)
        r_i, c_i = divmod(idx, 3)
        x0, y0 = 8 + c_i * (cw + 4), 52 + r_i * (ch + 8)
        canvas.paste(im, (x0, y0 + 28))
        draw.rectangle([x0, y0, x0 + cw, y0 + 28], fill=(240, 246, 250))
        draw.text((x0 + 8, y0 + 4), title, fill=(15, 130, 132), font=_load_cjk_font(15))
    out_sb = RESULTS_DIR / "fig_paxini_h15_66mm_storyboard.png"
    canvas.save(out_sb)
    print(f"[Saved] {out_sb}")

    # Encode MP4 via ffmpeg
    out_mp4 = RESULTS_DIR / "paxini_h15_66mm_demo.mp4"
    if frames:
        h_f, w_f = frames[0].shape[:2]
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w_f}x{h_f}", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out_mp4),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"[Saved] {out_mp4} ({len(frames)} frames)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    run_demo_and_render(view=args.view)
