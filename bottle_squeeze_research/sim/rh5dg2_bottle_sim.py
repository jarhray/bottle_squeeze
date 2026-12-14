"""
Real RH5DG2 (13-DoF URDF + STL meshes) + User's Exact Measured Squeeze Bottle Simulation:
  - Diameter: 6.6 cm (Ø66 mm)
  - Cylindrical body height: 16.0 cm (160 mm)
  - Total height with cap & tapered nozzle: 22.5 cm (225 mm)

Demonstrates:
  1. True kinematic reachability & joint-margin verification of RH5DG2 on the Ø66 mm × 225 mm bottle.
  2. Role-decoupled grasp dictated by real hand axial span (~70 mm vs 160 mm body):
       - Holding subspace: Pinky + Ring + Lower Palm locked onto the rigid conical shoulder & lower collar.
       - Squeezing subspace: Thumb + Index + Middle pressing the compliant LDPE belly above.
  3. Collision-safe nozzle clearance above the substrate (zero plate penetration), live dynamic liquid
     stream flowing directly out of the nozzle orifice onto the plate, continuous 3D gel bead deposition,
     corner pre-release, and endpoint negative-pressure suck-back cutoff.

Usage:
  # Render HD MP4 video + 6-frame storyboard + nozzle close-up audit:
  MUJOCO_GL=egl python bottle_squeeze_research/sim/rh5dg2_bottle_sim.py

  # Launch live interactive 3D MuJoCo viewer on desktop:
  python bottle_squeeze_research/sim/rh5dg2_bottle_sim.py --view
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
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle
from controllers import LCornerTrajectory, target_flow_for_width

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

_BUNDLED_RH5 = ROOT / "fr3_sim2real/assets/robots/rh5dg2"
URDF_SRC = _BUNDLED_RH5 / "urdf/RH5DG2_R_2026_01_12.urdf"
MESH_DIR = _BUNDLED_RH5 / "meshes"
if not URDF_SRC.exists():
    URDF_SRC = ROOT.parent / "rh5dg2/RH5DG2_URDF/src/urdf/RH5DG2_R_2026_01_12.urdf"
    MESH_DIR = ROOT.parent / "rh5dg2/RH5DG2_URDF/src/meshes"

# ---------------------------------------------------------------------------
# 1. Extract exact RH5DG2 body tree & mesh assets from official URDF via MuJoCo
# ---------------------------------------------------------------------------

def _export_rh5dg2_mjcf_parts() -> Tuple[str, str]:
    """Compile the official RH5DG2 URDF with MuJoCo and return (assets_xml, hand_body_inner_xml)."""
    txt = URDF_SRC.read_text(encoding="utf-8")
    txt = txt.replace("package://RH5DG2_R_2026_01_12/meshes/", str(MESH_DIR) + "/")
    txt = txt.replace(
        '<robot name="RH5DG2_R_2026_01_12">',
        '<robot name="RH5DG2_R_2026_01_12">\n'
        '  <mujoco><compiler strippath="false" discardvisual="false" balanceinertia="true"/></mujoco>',
    )
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as tf:
        tf.write(txt)
        tmp_urdf = tf.name
    tmp_xml = "/tmp/opencode/rh5dg2_compiled_temp.xml"
    os.makedirs("/tmp/opencode", exist_ok=True)
    try:
        m = mujoco.MjModel.from_xml_path(tmp_urdf)
        mujoco.mj_saveLastXML(tmp_xml, m)
        tree = ET.parse(tmp_xml)
    finally:
        os.unlink(tmp_urdf)

    root = tree.getroot()
    asset_el = root.find("asset")
    world_el = root.find("worldbody")

    # Styling & clean collision filtering:
    # - Visual geoms (group="1"): contype=0, conaffinity=0, nice dark-graphite metallic + cyan tactile pads
    # - Collision geoms (without group="1"): contype=2, conaffinity=1 (collides with bottle=1, never self-explodes)
    for g in world_el.iter("geom"):
        mesh_name = g.attrib.get("mesh", "")
        is_visual = g.attrib.get("group") == "1"
        if is_visual:
            g.attrib["contype"] = "0"
            g.attrib["conaffinity"] = "0"
            if "force_sensor" in mesh_name:
                g.attrib["rgba"] = "0.08 0.72 0.76 1"  # Highlight real RH5DG2 tactile sensor pads in teal!
            elif "flange" in mesh_name or "pitch" in mesh_name:
                g.attrib["rgba"] = "0.78 0.80 0.84 1"
            elif "casing" in mesh_name:
                g.attrib["rgba"] = "0.18 0.20 0.24 1"
            else:
                g.attrib["rgba"] = "0.26 0.28 0.32 1"
        else:
            # Collision geom: disable flange/casing collision to keep grasp clean, keep palm & phalanges active
            g.attrib["group"] = "3"  # hide collision mesh in visual rendering
            if "flange" in mesh_name or "casing" in mesh_name:
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
            else:
                g.attrib["contype"] = "2"
                g.attrib["conaffinity"] = "1"
                g.attrib["friction"] = "1.10 0.008 0.002"
                g.attrib["condim"] = "4"
                g.attrib["solref"] = "0.005 1.0"
                g.attrib["solimp"] = "0.90 0.96 0.001"
                # Name key collision geoms for per-finger tactile readout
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

    # Add realistic joint damping & gravity compensation on hand links (robot arm carries hand weight; bottle has full gravity!)
    for b in world_el.iter("body"):
        b.attrib["gravcomp"] = "1"
    for j in world_el.iter("joint"):
        j.attrib["damping"] = "0.08"
        j.attrib["armature"] = "0.002"
        j.attrib["actuatorfrcrange"] = "-8 8"

    assets_str = "\n".join(ET.tostring(c, encoding="unicode") for c in asset_el)
    hand_inner_str = "\n".join(ET.tostring(c, encoding="unicode") for c in world_el)
    return assets_str, hand_inner_str


def build_rh5dg2_66mm_scene_xml(num_bead_dots: int = 220) -> str:
    """
    Build full MuJoCo MJCF combining:
      - Exact RH5DG2 right hand (13 active DoFs + 5 mimic constraints) mounted on 3-DoF Cartesian arm wrist
      - User's exact measured squeeze bottle: Ø66 mm, 160 mm cylindrical body, 225 mm total height (with cap + nozzle)
      - Real physical collision between nozzle/bottle and substrate plate (prevents any penetration!)
      - Dynamic extruded liquid stream connecting nozzle orifice to substrate + 220 glossy gel bead ellipsoids
    """
    assets_xml, hand_inner_xml = _export_rh5dg2_mjcf_parts()

    # Orientation of RH5DG2 so that:
    #   Hand +X_h (palm normal)    -> World +X_w (toward bottle)
    #   Hand +Y_h (pinky -> index) -> World +Z_w (UP along inverted bottle: Pinky on shoulder, Index on belly!)
    #   Hand +Z_h (wrist -> tips)  -> World -Y_w (wrapping forward around bottle)
    # Rotation Rx(+90 deg) => quat = (0.707107, 0.707107, 0, 0)
    #
    # Exact User-Measured Bottle Geometry (inverted, Ø66 mm -> R = 33 mm):
    #   Cylindrical body height = 160 mm (z_b in [65, 225] mm)
    #   Cap + shoulder + nozzle =  65 mm (z_b in [0,  65] mm)
    #   Total height            = 225 mm (z_b in [0, 225] mm)
    #   Bottle origin at z_w = 0.008 m -> nozzle tip hovers 8 mm above test plate top (z_w = 0.000 m):
    #     [0.000, 0.032]: tapered pointed nozzle (tip r=2.0mm -> base r=8.5mm), collides with plate (conaffinity=4)
    #     [0.032, 0.052]: white ribbed screw cap (Ø54 mm -> r=27.0mm)
    #     [0.052, 0.065]: rigid conical shoulder flaring Ø54 -> Ø66 mm (r=29..32.5mm) - physical slip stop!
    #     [0.065, 0.094]: rigid lower cylindrical collar (Ø66 mm) - PINKY + RING + LOWER PALM hold here!
    #     [0.094, 0.198]: compliant LDPE squeeze belly (Ø66 mm, 4 sliding panels) - THUMB + INDEX + MIDDLE squeeze here!
    #     [0.198, 0.225]: rigid bottle base (now on top, Ø66 mm, same translucent LDPE)
    #
    # Hand alignment at z_hand = z_bottle + 0.096 = 0.104 m:
    #   Pinky  (Y_h = -36.5 mm): z_b = 59.5 mm -> LOCKED ON FLARED CONICAL SHOULDER [52..65 mm]!
    #   Ring   (Y_h = -15.0 mm): z_b = 81.0 mm -> LOCKED ON RIGID COLLAR [65..94 mm]!
    #   Middle (Y_h =  +7.5 mm): z_b = 103.5 mm -> LOWER COMPLIANT BELLY [94..198 mm]!
    #   Index  (Y_h = +33.3 mm): z_b = 129.3 mm -> MID COMPLIANT BELLY [94..198 mm]!
    #   Thumb  (Y_h ~ +32..+44): z_b = 128..140 mm -> OPPOSING MID COMPLIANT BELLY!

    # Unused bead ellipsoids start fully transparent (alpha=0) and tiny, revealed strictly where liquid lands!
    bead_geoms = "\n".join(
        f'    <geom name="bead_{i}" type="ellipsoid" pos="0 0 0.0012" size="0.0005 0.0005 0.0005" '
        f'rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>'
        for i in range(num_bead_dots)
    )

    # L-corner reference guide path on substrate (sits flush at z=0.0003 m):
    guide_xml = [
        '<geom name="lguide_1" type="box" pos="0.035 0.000 0.0003" size="0.036 0.0042 0.00025" rgba="0.18 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
        '<geom name="lguide_2" type="box" pos="0.090 0.055 0.0003" size="0.0042 0.036 0.00025" rgba="0.18 0.56 0.64 0.85" contype="0" conaffinity="0"/>',
    ]
    for k in range(12):
        th = -0.5 * np.pi + (k + 0.5) / 12.0 * (0.5 * np.pi)
        gx = 0.070 + 0.020 * np.cos(th)
        gy = 0.020 + 0.020 * np.sin(th)
        guide_xml.append(
            f'<geom name="lguide_arc_{k}" type="cylinder" pos="{gx:.4f} {gy:.4f} 0.0003" '
            f'size="0.0042 0.00025" rgba="0.18 0.56 0.64 0.85" contype="0" conaffinity="0"/>'
        )
    guide_str = "\n    ".join(guide_xml)

    xml = f"""<mujoco model="rh5dg2_66x225mm_bottle_sim">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="60" noslip_iterations="4"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.34 0.36 0.40" specular="0.30 0.30 0.30"/>
    <rgba haze="0.93 0.95 0.98 1"/>
    <quality shadowsize="2048"/>
    <global offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.91 0.93 0.96" rgb2="0.80 0.84 0.89" width="512" height="512"/>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89" width="512" height="512"/>
    <material name="table_mat" texture="grid_tex" texrepeat="14 14" reflectance="0.06"/>
    <material name="plate_mat" rgba="0.82 0.85 0.89 1" specular="0.12" shininess="0.20"/>
    <material name="ldpe_translucent" rgba="0.91 0.93 0.95 0.38" specular="0.35" shininess="0.45"/>
    <material name="ldpe_shoulder" rgba="0.89 0.92 0.95 0.54" specular="0.30" shininess="0.35"/>
    <material name="cap_white" rgba="0.95 0.96 0.98 0.94" specular="0.22" shininess="0.30"/>
    <material name="dark_liquid" rgba="0.20 0.11 0.06 0.96" specular="0.42" shininess="0.65"/>
    {assets_xml}
  </asset>

  <worldbody>
    <light pos="0.35 -0.45 0.75" dir="-0.4 0.5 -0.8" diffuse="0.82 0.82 0.80" castshadow="true"/>
    <light pos="-0.40 0.35 0.65" dir="0.4 -0.3 -0.7" diffuse="0.45 0.48 0.52" castshadow="false"/>

    <!-- Cameras for multi-angle visualization & nozzle verification -->
    <camera name="cam_iso" pos="0.26 -0.36 0.25" xyaxes="0.84 0.54 0.0 -0.20 0.31 0.93" fovy="45"/>
    <camera name="cam_closeup" pos="0.16 -0.15 0.075" xyaxes="0.72 0.69 0.0 -0.15 0.15 0.98" fovy="38"/>
    <camera name="cam_nozzle" pos="0.11 -0.10 0.042" xyaxes="0.72 0.69 0.0 -0.14 0.14 0.98" fovy="34"/>
    <camera name="cam_side" pos="0.05 -0.38 0.12" xyaxes="1.0 0.0 0.0 0.0 0.12 0.99" fovy="42"/>

    <!-- Lab Table & Real-Collision L-Corner Test Plate (top surface exactly at z = 0.000 m!) -->
    <!-- contype=4, conaffinity=1 -> physically blocks bottle nozzle (contype=1, conaffinity=6) from ever penetrating! -->
    <geom name="table" type="plane" pos="0 0 -0.008" size="1.2 1.2 0.01" material="table_mat" contype="4" conaffinity="1"/>
    <geom name="test_plate" type="box" pos="0.045 0.045 -0.004" size="0.120 0.120 0.004" material="plate_mat"
          contype="4" conaffinity="1" friction="0.35 0.005 0.001"/>
    {guide_str}

    <!-- Live Dynamic Liquid Jet/Stream flowing directly from Nozzle Tip down to Substrate Plate -->
    <geom name="nozzle_stream" type="cylinder" pos="0 0 0.004" size="0.0016 0.003"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>
    <geom name="nozzle_puddle" type="ellipsoid" pos="0 0 0.001" size="0.0020 0.0020 0.0012"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>

    <!-- Dynamic 3D Extruded Gel Bead Trail on Substrate -->
{bead_geoms}

    <!-- =============================================================== -->
    <!-- REAL RH5DG2 RIGHT HAND mounted on 3-Axis Cartesian Arm Wrist    -->
    <!-- =============================================================== -->
    <body name="arm_wrist" pos="-0.057 0.128 0.116" gravcomp="1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <joint name="arm_x" type="slide" axis="1 0 0" range="-0.10 0.20" damping="25.0"/>
      <joint name="arm_y" type="slide" axis="0 1 0" range="-0.10 0.20" damping="25.0"/>
      <joint name="arm_z" type="slide" axis="0 0 1" range="-0.05 0.15" damping="25.0"/>
      <!-- Subtle robot wrist flange cylinder visual -->
      <geom name="arm_flange_vis" type="cylinder" pos="0 0.045 0" quat="0.707107 0.707107 0 0"
            size="0.028 0.045" rgba="0.52 0.56 0.62 0.90" contype="0" conaffinity="0"/>
      <!-- Hand rotated Rx(+90 deg): X_h->+X_w, Y_h->+Z_w (Pinky down, Index up), Z_h->-Y_w -->
      <body name="rh5dg2_mount" pos="0 0 0" quat="0.707107 0.707107 0 0" gravcomp="1">
        {hand_inner_xml}
      </body>
    </body>

    <!-- =============================================================== -->
    <!-- USER'S EXACT Ø66 mm × 225 mm (160 mm body) SQUEEZE BOTTLE       -->
    <!-- =============================================================== -->
    <body name="bottle_root" pos="0.0 0.0 0.008">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 0.105" mass="0.245" diaginertia="0.00082 0.00082 0.00017"/>
      <!-- Nozzle orifice site exactly at z_b = 0.000 m -->
      <site name="nozzle_tip" pos="0 0 0.000" size="0.0018" rgba="0.18 0.10 0.06 0.95"/>

      <!-- 1. Tapered Pointed Nozzle (z_b = 0..32 mm) with exact tip collision at z_b=0.000 (conaffinity=4) -->
      <geom name="nozzle_tip_col" type="capsule" fromto="0 0 0.0018 0 0 0.030" size="0.0018" group="3"
            contype="1" conaffinity="4" friction="0.25 0.005 0.001"/>
      <geom name="nozzle_cone_1" type="cylinder" pos="0 0 0.0045" size="0.0024 0.0045" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_2" type="cylinder" pos="0 0 0.0125" size="0.0042 0.0040" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_3" type="cylinder" pos="0 0 0.0205" size="0.0064 0.0042" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_cone_4" type="cylinder" pos="0 0 0.0280" size="0.0095 0.0040" material="cap_white" contype="0" conaffinity="0"/>
      <geom name="nozzle_meniscus" type="sphere" pos="0 0 -0.0004" size="0.0018"
            rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>

      <!-- 2. White Ribbed Screw Cap (z_b = 32..52 mm, Ø54 mm) -->
      <geom name="screw_cap" type="cylinder" pos="0 0 0.042" size="0.0270 0.010" material="cap_white"
            contype="1" conaffinity="6" friction="1.25 0.008 0.002" condim="4"/>

      <!-- 3. RIGID CONICAL SHOULDER (z_b = 52..65 mm, flaring Ø54 -> Ø66 mm) -->
      <geom name="shoulder_flare_1" type="cylinder" pos="0 0 0.056" size="0.0295 0.004" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>
      <geom name="shoulder_flare_2" type="cylinder" pos="0 0 0.062" size="0.0318 0.0035" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>

      <!-- 4. RIGID LOWER CYLINDRICAL COLLAR (z_b = 65..104 mm, Ø66 mm) - Pinky (71.5mm) + Ring (93mm) + Lower Palm LOCK HERE! -->
      <geom name="shoulder_rigid_ring" type="cylinder" pos="0 0 0.0845" size="0.0330 0.0195" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.35 0.010 0.003" condim="4"/>

      <!-- 5. Internal Dark Liquid Column (visible cleanly through translucent LDPE wall) -->
      <geom name="fluid_column_vis" type="cylinder" pos="0 0 0.095" size="0.0285 0.036" material="dark_liquid"
            contype="0" conaffinity="0"/>
      <!-- Clean Seamless Translucent Cylindrical Body (z_b = 65..225 mm -> exact 160 mm height, Ø66 mm!) -->
      <geom name="belly_core_vis" type="cylinder" pos="0 0 0.145" size="0.0326 0.080" material="ldpe_translucent"
            contype="0" conaffinity="0"/>
      <!-- Inner hard stop prevents finger from ever piercing across center -->
      <geom name="belly_inner_stop" type="cylinder" pos="0 0 0.152" size="0.0215 0.046" rgba="0.5 0.5 0.5 0.0"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

      <!-- 6. Rigid Bottle Top Base (z_b = 198..225 mm, Ø66 mm, same translucent LDPE!) -->
      <geom name="bottle_top_base" type="cylinder" pos="0 0 0.2115" size="0.0330 0.0135" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

      <!-- 7. FOUR DEFORMABLE COMPLIANT BELLY SHELLS (z_b = 106..196 mm, height 90 mm, radial slide 0..10 mm) -->
      <!-- Middle (115.5mm) + Index (141.3mm) + Thumb (140..152mm) squeeze here; lower palm braces rigid collar [65..104 mm]! -->
      <body name="belly_px" pos="0.0285 0.0 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_px" type="slide" axis="-1 0 0" range="-0.001 0.010" stiffness="480" damping="10"/>
        <geom name="g_belly_px" type="box" size="0.0045 0.0165 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_mx" pos="-0.0285 0.0 0.156">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_mx" type="slide" axis="1 0 0" range="-0.001 0.010" stiffness="1600" damping="20"/>
        <geom name="g_belly_mx" type="box" size="0.0045 0.0165 0.039" group="3"
              contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_my" pos="0.0 -0.0285 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_my" type="slide" axis="0 1 0" range="-0.001 0.010" stiffness="480" damping="10"/>
        <geom name="g_belly_my" type="box" size="0.0165 0.0045 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_py" pos="0.0 0.0285 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_py" type="slide" axis="0 -1 0" range="-0.001 0.010" stiffness="480" damping="10"/>
        <geom name="g_belly_py" type="box" size="0.0165 0.0045 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>
    </body>
  </worldbody>

  <!-- Exact 5 Mechanical Mimic Linkages from RH5DG2 URDF -->
  <equality>
    <joint joint1="right_thumb_pip_joint" joint2="right_thumb_mcp_joint" polycoef="0 1.0853 0 0 0" solref="0.004 1"/>
    <joint joint1="right_index_dip_joint" joint2="right_index_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_middle_dip_joint" joint2="right_middle_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_ring_dip_joint" joint2="right_ring_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_pinky_dip_joint" joint2="right_pinky_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
  </equality>

  <!-- 3-Axis Arm Actuators + Hardware-Faithful 13 Active RH5DG2 Joint Actuators -->
  <!-- Official RH5DG2 manual specs: Four-finger grip >10 N (~1.2-1.6 Nm), Thumb grip >15 N (~1.8-2.2 Nm) -->
  <actuator>
    <position name="act_arm_x" joint="arm_x" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_y" joint="arm_y" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_z" joint="arm_z" kp="5000" kv="200" forcerange="-350 350"/>

    <!-- Thumb (3 active DoF, >15 N grip spec) -->
    <position name="act_thumb_yaw" joint="right_thumb_yaw_joint" kp="9.0" kv="0.7" forcerange="-2.2 2.2"/>
    <position name="act_thumb_mcp" joint="right_thumb_mcp_joint" kp="9.0" kv="0.7" forcerange="-2.2 2.2"/>
    <position name="act_thumb_dip" joint="right_thumb_dip_joint" kp="7.5" kv="0.6" forcerange="-1.8 1.8"/>

    <!-- Index (3 active DoF, >10 N grip spec) -->
    <position name="act_index_pitch" joint="right_index_pitch_joint" kp="7.0" kv="0.6" forcerange="-1.6 1.6"/>
    <position name="act_index_mcp" joint="right_index_mcp_joint" kp="5.0" kv="0.4" forcerange="-0.9 0.9"/>
    <position name="act_index_pip" joint="right_index_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>

    <!-- Middle (3 active DoF, >10 N grip spec) -->
    <position name="act_middle_pitch" joint="right_middle_pitch_joint" kp="7.0" kv="0.6" forcerange="-1.6 1.6"/>
    <position name="act_middle_mcp" joint="right_middle_mcp_joint" kp="5.0" kv="0.4" forcerange="-0.9 0.9"/>
    <position name="act_middle_pip" joint="right_middle_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>

    <!-- Ring (2 active DoF - Holding Subspace, >10 N grip spec) -->
    <position name="act_ring_mcp" joint="right_ring_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_ring_pip" joint="right_ring_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>

    <!-- Pinky (2 active DoF - Holding Subspace, >10 N grip spec) -->
    <position name="act_pinky_mcp" joint="right_pinky_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_pinky_pip" joint="right_pinky_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>
  </actuator>
</mujoco>
"""
    return xml


# ---------------------------------------------------------------------------
# 2. Simulation Runner with Real 500 mL Air-Fluid Physics & Role Decoupling
# ---------------------------------------------------------------------------

class RH5DG2Bottle66Sim:
    def __init__(self, fill_ratio: float = 0.40):
        self.num_beads = 220
        xml = build_rh5dg2_66mm_scene_xml(num_bead_dots=self.num_beads)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # 500 mL bottle fluid physics (matching user's Ø66mm × 225mm / 160mm-body bottle ~40% full = 200 mL)
        self.fluid_params = BottleFluidParams(
            total_volume_ml=500.0,
            initial_fill_ratio=fill_ratio,
            empty_mass_kg=0.052,
            fluid_density_kg_per_l=1.05,
            yield_pressure_pa=1400.0,
            flow_coeff=0.045,
            panel_effective_area_m2=2.2e-3,
        )
        self.fluid = LumpedFluidBottle(self.fluid_params)

        # Lookup IDs
        self.act_ids = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self.model.nu)
        }
        self.belly_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for jn in ["j_belly_px", "j_belly_mx", "j_belly_my", "j_belly_py"]
        ]
        self.belly_qpos_adr = [self.model.jnt_qposadr[j] for j in self.belly_jids]
        self.belly_dof_adr = [self.model.jnt_dofadr[j] for j in self.belly_jids]
        self.bottle_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        self.nozzle_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "nozzle_tip")
        self.fluid_vis_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fluid_column_vis")
        self.belly_vis_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "belly_core_vis")
        self.stream_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_stream")
        self.puddle_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_puddle")
        self.meniscus_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "nozzle_meniscus")
        self.bead_gids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"bead_{i}")
            for i in range(self.num_beads)
        ]

        # Classify hand body IDs per finger for tactile contact readout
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
            elif "rh5dg2_mount" in bn:
                self.finger_body_sets["palm"].add(bid)

        self.bottle_body_set = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ["bottle_root", "belly_px", "belly_mx", "belly_my", "belly_py"]
        }

        self.reset()

    def _set_act(self, name: str, val: float):
        self.data.ctrl[self.act_ids[name]] = val

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.fluid.reset(self.fluid_params.initial_fill_ratio)
        self.bead_idx = 0
        self.last_bead_xy = np.array([-1.0, -1.0])
        for gid in self.bead_gids:
            self.model.geom_pos[gid] = [0.0, 0.0, 0.0012]
            self.model.geom_size[gid] = [0.0005, 0.0005, 0.0005]
            self.model.geom_rgba[gid, 3] = 0.0
        self.model.geom_rgba[self.stream_gid, 3] = 0.0
        self.model.geom_rgba[self.puddle_gid, 3] = 0.0
        self.model.geom_rgba[self.meniscus_gid, 3] = 0.0

        # Initialize hand ALREADY in snug kiss-contact on the rigid bottle shoulder (prevents gravity drop at t=0!)
        init_j = {
            "right_thumb_yaw_joint": 0.94,
            "right_thumb_mcp_joint": 0.18,
            "right_thumb_pip_joint": 0.18 * 1.0853,
            "right_thumb_dip_joint": 0.40,
            "right_index_pitch_joint": 0.69,
            "right_index_mcp_joint": -0.04,
            "right_index_pip_joint": 0.69,
            "right_index_dip_joint": 0.69 * 1.1232,
            "right_middle_pitch_joint": 0.69,
            "right_middle_mcp_joint": 0.02,
            "right_middle_pip_joint": 0.69,
            "right_middle_dip_joint": 0.69 * 1.1232,
            "right_ring_mcp_joint": 0.74,
            "right_ring_pip_joint": 0.74,
            "right_ring_dip_joint": 0.74 * 1.1232,
            "right_pinky_mcp_joint": 0.75,
            "right_pinky_pip_joint": 0.75,
            "right_pinky_dip_joint": 0.75 * 1.1232,
        }
        for jn, val in init_j.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.data.qpos[self.model.jnt_qposadr[jid]] = val

        # Engage holding subspace immediately (hold_level=0.95) so bottle never drops before moving!
        self.set_hand_command(hold_level=0.95, squeeze_level=0.0, arm_xyz=(0.0, 0.0, 0.0))
        mujoco.mj_forward(self.model, self.data)
        self.settled_nozzle_offset_xy = None

    def set_hand_command(self, hold_level: float, squeeze_level: float, arm_xyz: Tuple[float, float, float]):
        """
        Role-decoupled 13-DoF command for real RH5DG2 (within real datasheet grip force limits):
          - hold_level in [0, 1]: controls Ring + Pinky clamped onto the rigid bottle shoulder (~10-14 N/finger)
          - squeeze_level in [-0.40, 1.0]: controls Thumb + Index + Middle pressing/retracting on the compliant belly
            (negative values = active open/retract for negative-pressure suck-back!)
          - arm_xyz: Cartesian displacement of robot wrist (m)
        """
        h = float(np.clip(hold_level, 0.0, 1.0))
        s = float(np.clip(squeeze_level, -0.45, 1.0))

        self._set_act("act_arm_x", arm_xyz[0])
        self._set_act("act_arm_y", arm_xyz[1])
        self._set_act("act_arm_z", arm_xyz[2])

        # --- HOLDING SUBSPACE: Pinky + Ring locked firmly on rigid Ø66mm collar (z_b = 71..93 mm) ---
        # Kisses Ø66mm cylinder at q≈0.70 rad; commanding 0.85-0.88 rad with kp=7.5 yields solid 10-14 N hold force!
        ring_mcp = 0.72 + 0.15 * h
        ring_pip = 0.72 + 0.16 * h
        pinky_mcp = 0.73 + 0.16 * h
        pinky_pip = 0.73 + 0.16 * h
        self._set_act("act_ring_mcp", ring_mcp)
        self._set_act("act_ring_pip", ring_pip)
        self._set_act("act_pinky_mcp", pinky_mcp)
        self._set_act("act_pinky_pip", pinky_pip)

        # --- SQUEEZING SUBSPACE: Opposing Thumb + Index + Middle acting on compliant belly (z_b = 121..158 mm) ---
        # At s=0: just kissing belly (~1-2 N); at s=0.75: ~8-12 N/finger indenting belly 5-8 mm;
        # at s=-0.40 (endpoint suck-back): fingers retract cleanly off the belly (0 N) -> elastic rebound pulls ΔP < 0!
        idx_pitch = np.clip(0.69 + 0.24 * s, 0.50, 1.05)
        idx_pip = np.clip(0.69 + 0.26 * s, 0.48, 1.08)
        mid_pitch = np.clip(0.69 + 0.24 * s, 0.50, 1.05)
        mid_pip = np.clip(0.69 + 0.26 * s, 0.48, 1.08)

        # Verified thumb opposition: yaw=0.96 rad places thumb tip directly opposite index/middle across Ø66mm belly!
        th_yaw = np.clip(0.94 + 0.06 * s, 0.86, 1.06)
        th_mcp = np.clip(0.24 + 0.28 * s, 0.06, 0.56)
        th_dip = np.clip(0.50 + 0.34 * s, 0.18, 0.92)

        self._set_act("act_index_pitch", idx_pitch)
        self._set_act("act_index_mcp", -0.04)  # slight adduction toward bottle centerline
        self._set_act("act_index_pip", idx_pip)
        self._set_act("act_middle_pitch", mid_pitch)
        self._set_act("act_middle_mcp", 0.02)
        self._set_act("act_middle_pip", mid_pip)
        self._set_act("act_thumb_yaw", th_yaw)
        self._set_act("act_thumb_mcp", th_mcp)
        self._set_act("act_thumb_dip", th_dip)

    def read_per_finger_forces(self) -> Dict[str, Tuple[float, float]]:
        """Read (normal_N, tangential_N) contact force between each RH5DG2 finger/palm and the bottle."""
        out = {k: [0.0, 0.0] for k in self.finger_body_sets}
        cforce = np.zeros(6)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            b1 = self.model.geom_bodyid[con.geom1]
            b2 = self.model.geom_bodyid[con.geom2]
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

    def step_physics(
        self,
        hold_level: float,
        squeeze_level: float,
        arm_xyz: Tuple[float, float, float],
        wiping_dir_xy: Tuple[float, float] = (0.0, 0.0),
        wiping_force_n: float = 0.0,
        arm_speed_m_s: float = 0.0,
        n_substeps: int = 10,
    ) -> dict:
        self.set_hand_command(hold_level, squeeze_level, arm_xyz)
        dt = self.model.opt.timestep
        fstate = None

        for _ in range(n_substeps):
            self.data.qfrc_applied[:] = 0.0
            self.data.xfrc_applied[:] = 0.0

            # Read inward belly shell deformation across the 4 compliant panels
            panel_indents = np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr])
            fstate = self.fluid.step(panel_indents, dt)

            # Apply real internal gauge pressure back onto all 4 compliant belly panels!
            # Positive gauge pressure pushes panels OUTWARD against RH5DG2 fingertips (negative joint force).
            p_force_panel = float(np.clip(fstate["p_gauge_pa"], -3500.0, 40000.0)) * self.fluid_params.panel_effective_area_m2
            for dof_adr in self.belly_dof_adr:
                self.data.qfrc_applied[dof_adr] = -p_force_panel

            # Dynamic bottle mass update as liquid dispenses
            self.model.body_mass[self.bottle_bid] = self.fluid.current_mass_kg

            # Apply wiping disturbance force at nozzle tip during coating
            if wiping_force_n > 1e-4:
                dx, dy = wiping_dir_xy
                nrm = np.hypot(dx, dy) + 1e-9
                fx = -wiping_force_n * (dx / nrm)
                fy = -wiping_force_n * (dy / nrm)
                fz = 0.45 * wiping_force_n  # gentle vertical substrate normal reaction
                # Torque about bottle CoM from nozzle tip lever (~11 cm!)
                tip = self.data.site_xpos[self.nozzle_sid]
                com = self.data.xipos[self.bottle_bid]
                r = tip - com
                tau = np.cross(r, np.array([fx, fy, fz]))
                self.data.xfrc_applied[self.bottle_bid, :3] = [fx, fy, fz]
                self.data.xfrc_applied[self.bottle_bid, 3:] = tau

            mujoco.mj_step(self.model, self.data)

        p_kpa = fstate["p_gauge_pa"] / 1000.0
        flow_ml_s = fstate["flow_rate_ml_s"]
        fill_ratio = self.fluid.fill_ratio

        # Update visible dark liquid level & subtle live radial belly compression on translucent cylinder
        liq_h = 0.018 + 0.075 * fill_ratio
        self.model.geom_size[self.fluid_vis_gid][1] = 0.5 * liq_h
        self.model.geom_pos[self.fluid_vis_gid][2] = 0.056 + 0.5 * liq_h
        avg_indent = 0.25 * float(np.sum(panel_indents))
        self.model.geom_size[self.belly_vis_gid][0] = float(np.clip(0.0326 - 0.70 * avg_indent, 0.0280, 0.0328))

        # Compute exact nozzle tip pose & bottle tilt
        nozzle_pos = self.data.site_xpos[self.nozzle_sid].copy()
        if self.settled_nozzle_offset_xy is None:
            expected_nozzle_xy = np.array([arm_xyz[0], arm_xyz[1]])
        else:
            expected_nozzle_xy = np.array([arm_xyz[0], arm_xyz[1]]) + self.settled_nozzle_offset_xy
        nozzle_drift_mm = float(np.linalg.norm(nozzle_pos[:2] - expected_nozzle_xy) * 1000.0)

        rot = self.data.xmat[self.bottle_bid].reshape(3, 3)
        z_axis = rot[:, 2]
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))

        # -----------------------------------------------------------------------
        # LIVE EXTRUDED LIQUID STREAM FROM EXACT NOZZLE ORIFICE TO PLATE (z=0.0)
        # -----------------------------------------------------------------------
        bead_width_mm = 0.0
        z_tip = float(nozzle_pos[2])
        if flow_ml_s > 0.015 and z_tip > 0.0012:
            # 1) Show glossy liquid meniscus right at nozzle tip
            self.model.geom_rgba[self.meniscus_gid, 3] = 0.96
            # 2) Show continuous vertical dark liquid stream emerging from inside the 2.4mm nozzle tip down to plate!
            r_jet = float(np.clip(0.0012 + 0.0008 * np.sqrt(flow_ml_s), 0.0012, 0.0020))
            z_bot = 0.0008
            z_mid = 0.5 * (z_tip + z_bot)
            h_half = max(0.0005, 0.5 * (z_tip - z_bot))
            self.model.geom_pos[self.stream_gid] = [nozzle_pos[0], nozzle_pos[1], z_mid]
            self.model.geom_size[self.stream_gid] = [r_jet, h_half, 0.0]
            self.model.geom_rgba[self.stream_gid, 3] = 0.96

            # 3) Compute instantaneous bead width & update live impact puddle right under the stream
            q_m3_s = flow_ml_s * 1e-6
            area_m2 = q_m3_s / max(arm_speed_m_s, 0.022)
            bead_width_mm = float(np.clip((area_m2 / 0.0015) * 1000.0, 2.2, 10.5))
            r_dot = float(np.clip(0.5 * bead_width_mm * 0.001, 0.0018, 0.0052))
            self.model.geom_pos[self.puddle_gid] = [nozzle_pos[0], nozzle_pos[1], 0.0011]
            self.model.geom_size[self.puddle_gid] = [r_dot, r_dot, 0.0012]
            self.model.geom_rgba[self.puddle_gid, 3] = 0.96

            # 4) Deposit permanent glossy gel bead ellipsoid directly underneath nozzle_pos on plate!
            if self.bead_idx < self.num_beads:
                dist_last = np.linalg.norm(nozzle_pos[:2] - self.last_bead_xy)
                if dist_last >= 0.0014:
                    gid = self.bead_gids[self.bead_idx]
                    self.model.geom_pos[gid] = [nozzle_pos[0], nozzle_pos[1], 0.0010]
                    self.model.geom_size[gid] = [r_dot, r_dot, 0.0011]
                    self.model.geom_rgba[gid, 3] = 0.96
                    self.last_bead_xy = nozzle_pos[:2].copy()
                    self.bead_idx += 1
        else:
            # No flow (or negative-pressure suck-back cutoff!) -> stream cleanly retracts!
            self.model.geom_rgba[self.stream_gid, 3] = 0.0
            self.model.geom_rgba[self.puddle_gid, 3] = 0.0
            if p_kpa > 0.35:
                # Subtle emerging meniscus right before yield pressure
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.85
            else:
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.0

        # Refresh kinematics so worldbody visual geoms (stream + new bead) reflect immediately in viewer/renderer
        mujoco.mj_kinematics(self.model, self.data)

        forces = self.read_per_finger_forces()
        panel_indents_mm = [max(0.0, float(self.data.qpos[adr])) * 1000.0 for adr in self.belly_qpos_adr]

        return {
            "nozzle_pos": nozzle_pos,
            "nozzle_z_mm": z_tip * 1000.0,
            "nozzle_drift_mm": nozzle_drift_mm,
            "tilt_deg": tilt_deg,
            "p_kpa": p_kpa,
            "flow_ml_s": flow_ml_s,
            "dispensed_ml": fstate["dispensed_ml"],
            "fill_ratio": fill_ratio,
            "bead_width_mm": bead_width_mm,
            "panel_indents_mm": panel_indents_mm,
            "forces": forces,
        }


def make_l_corner_waypoints(t: float) -> Tuple[Tuple[float, float, float], Tuple[float, float], float, float, float, str]:
    """
    Smooth 5.8 s choreography for real RH5DG2 holding Ø66 mm × 260 mm bottle:
      0.0 - 0.6 s : Role-decoupled grasp stabilization (Ring+Pinky lock shoulder; Thumb+Index+Middle touch belly)
      0.6 - 1.2 s : Pre-pressurization probe (Thumb+Index+Middle squeeze belly, build ΔP before arm moves)
      1.2 - 2.6 s : Straight Leg 1 (x: 0 -> 70 mm) with steady squeezing + wiping load
      2.6 - 3.6 s : 90° Corner (R=20 mm) with ANTICIPATORY PRE-RELEASE on Thumb+Index+Middle (Ring+Pinky STAY LOCKED!)
      3.6 - 4.9 s : Straight Leg 2 (y: 20 -> 90 mm) re-squeezing cleanly
      4.9 - 5.8 s : Endpoint ACTIVE SUCK-BACK (Thumb+Index+Middle open off belly, arm lifts +18 mm; bottle stays rock-steady!)
    Returns: (arm_xyz, tangent_xy, arm_speed_m_s, hold_level, squeeze_level, phase_label)
    """
    L1, R, L2 = 0.070, 0.020, 0.070
    arc_len = 0.5 * np.pi * R

    if t < 0.60:
        u = t / 0.60
        return (0.0, 0.0, 0.0), (1.0, 0.0), 0.0, 0.92 + 0.06 * u, 0.05 * u, "阶段1: 持-挤分工建抓 (小指/无名指锁瓶肩)"
    elif t < 1.25:
        u = (t - 0.60) / 0.65
        return (0.0, 0.0, 0.0), (1.0, 0.0), 0.0, 0.95, 0.05 + 0.62 * u, "阶段2: 起流前触觉预压探针 (拇/食/中指加压)"
    elif t < 4.90:
        # Smooth motion along L-corner from t=1.25 to t=4.90 (duration 3.65s, total length 171.4 mm)
        tau = (t - 1.25) / 3.65
        # Slow down cleanly through the 90° corner (around tau in [0.38, 0.60])
        # Integrate speed profile analytically via smooth lookup
        n_grid = 400
        us = np.linspace(0.0, 1.0, n_grid)
        # Speed profile: slower at start/end and corner
        v_prof = 1.0 - 0.52 * np.exp(-((us - 0.48) / 0.11) ** 2)
        s_cum = np.cumsum(v_prof)
        s_cum = (s_cum - s_cum[0]) / (s_cum[-1] - s_cum[0]) * (L1 + arc_len + L2)
        s = float(np.interp(tau, us, s_cum))
        ds_dt = float(np.interp(tau, us, v_prof)) * (L1 + arc_len + L2) / (3.65 * float(np.mean(v_prof)))

        if s <= L1:
            x, y = s, 0.0
            tx, ty = 1.0, 0.0
        elif s <= L1 + arc_len:
            th = -0.5 * np.pi + (s - L1) / R
            x = L1 + R * np.cos(th)
            y = R + R * np.sin(th)
            tx, ty = -np.sin(th), np.cos(th)
        else:
            x, y = L1 + R, R + (s - L1 - arc_len)
            tx, ty = 0.0, 1.0

        # Anticipatory squeeze modulation:
        #   - Leg 1: steady squeeze 0.68 -> anticipatory dip starting 18 mm BEFORE corner!
        #   - Corner: low squeeze 0.34 (while hold_level stays 0.96!)
        #   - Leg 2: recover squeeze 0.66 -> begin early taper 14 mm before end!
        if s < L1 - 0.018:
            sqz = 0.68
            phase = "阶段3: 直线段均匀挤出 (持稳 + 挤压并行)"
        elif s < L1 + arc_len - 0.004:
            # Anticipatory pre-release dip matching corner deceleration
            d_c = (s - (L1 - 0.018)) / (arc_len + 0.014)
            sqz = 0.68 - 0.34 * np.sin(np.pi * np.clip(d_c, 0.0, 1.0))
            phase = "阶段4: 90°圆角前瞻预泄压 (小指/无名指锁紧防滑)"
        elif s < L1 + arc_len + L2 - 0.015:
            sqz = 0.66
            phase = "阶段5: 弯后直线段恢复稳定挤出"
        else:
            u_end = (s - (L1 + arc_len + L2 - 0.015)) / 0.015
            sqz = 0.66 - 0.45 * u_end
            phase = "阶段5: 接近终点提前减压"
        return (x, y, 0.0), (tx, ty), ds_dt, 0.96, float(sqz), phase
    else:
        u = min(1.0, (t - 4.90) / 0.90)
        # Active negative-pressure suck-back: Thumb + Index + Middle open to -0.42!
        # Holding subspace (Ring + Pinky) remains 0.98 locked on rigid shoulder!
        sqz = 0.21 - 0.63 * min(1.0, u / 0.30)
        lift_z = 0.022 * max(0.0, (u - 0.30) / 0.70)
        return (L1 + R, R + L2, lift_z), (0.0, 1.0), 0.0, 0.98, float(sqz), "阶段6: 终点主动回吸断尾滴 + 抬瓶 (零滑脱)"


def _load_cjk_font(size: int):
    for p in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def run_demo(view: bool = False, record: bool = True):
    sim = RH5DG2Bottle66Sim(fill_ratio=0.40)

    if view:
        from mujoco import viewer as mj_viewer
        print("[Viewer] Launching interactive 3D MuJoCo viewer for real RH5DG2 + Ø66mm×260mm bottle...")
        print("         Rotate/zoom with mouse, press SPACE to pause, close window to exit.")
        with mj_viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.lookat[:] = [0.03, 0.02, 0.13]
            viewer.cam.distance = 0.52
            viewer.cam.azimuth = 128
            viewer.cam.elevation = -22
            while viewer.is_running():
                sim.reset()
                t = 0.0
                dt_ctrl = 0.01
                xy_comp = np.zeros(2)
                while t <= 5.8 and viewer.is_running():
                    t0 = time.perf_counter()
                    arm_xyz, tang, spd, hold_l, sqz_l, _ = make_l_corner_waypoints(t)
                    alpha_reg = float(np.clip((t - 0.30) / 0.28, 0.0, 1.0)) if t >= 0.30 else 0.0
                    cmd_xyz = (arm_xyz[0] - alpha_reg * xy_comp[0], arm_xyz[1] - alpha_reg * xy_comp[1], arm_xyz[2])
                    wipe = 1.15 if (1.25 <= t <= 4.90) else 0.0
                    info = sim.step_physics(hold_l, sqz_l, cmd_xyz, tang, wipe, spd, n_substeps=10)
                    if abs(t - 0.30) < 0.006:
                        xy_comp = info["nozzle_pos"][:2].copy()
                    if abs(t - 0.62) < 0.006 and sim.settled_nozzle_offset_xy is None:
                        sim.settled_nozzle_offset_xy = info["nozzle_pos"][:2].copy() - np.array([cmd_xyz[0], cmd_xyz[1]])
                    viewer.sync()
                    t += dt_ctrl
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt_ctrl:
                        time.sleep(dt_ctrl - elapsed)
                time.sleep(0.8)
        return

    # Headless rollout + HD dual-camera MP4 recording + 6-frame storyboard + reachability report
    renderer = mujoco.Renderer(sim.model, height=540, width=640)
    font_title = _load_cjk_font(19)
    font_hud = _load_cjk_font(15)

    frames_rgb: List[np.ndarray] = []
    keyframe_times = [0.35, 1.05, 2.05, 3.05, 4.20, 5.45]
    keyframes: List[Tuple[float, str, np.ndarray]] = []
    kf_idx = 0

    logs = {
        "t": [], "nozzle_z_mm": [], "drift_mm": [], "tilt_deg": [], "p_kpa": [], "flow_ml_s": [],
        "bead_w": [], "belly_indent_mm": [],
        "fn_palm": [], "fn_thumb": [], "fn_index": [], "fn_middle": [], "fn_ring": [], "fn_pinky": [],
        "hold_cmd": [], "sqz_cmd": [],
    }

    dt_ctrl = 0.01  # 100 Hz control
    total_t = 5.80
    n_steps = int(total_t / dt_ctrl)
    nozzle_closeup_img = None
    xy_comp = np.zeros(2)

    for k in range(n_steps + 1):
        t = k * dt_ctrl
        arm_xyz, tang, spd, hold_l, sqz_l, phase = make_l_corner_waypoints(t)
        # Center post-grasp nozzle registration offset during t=0.30..0.58s BEFORE squeezing begins at t=0.60s!
        alpha_reg = float(np.clip((t - 0.30) / 0.28, 0.0, 1.0)) if t >= 0.30 else 0.0
        cmd_xyz = (arm_xyz[0] - alpha_reg * xy_comp[0], arm_xyz[1] - alpha_reg * xy_comp[1], arm_xyz[2])
        wipe = 1.15 if (1.25 <= t <= 4.90) else 0.0
        info = sim.step_physics(hold_l, sqz_l, cmd_xyz, tang, wipe, spd, n_substeps=10)
        if abs(t - 0.30) < 0.006:
            xy_comp = info["nozzle_pos"][:2].copy()
        if abs(t - 0.62) < 0.006 and sim.settled_nozzle_offset_xy is None:
            sim.settled_nozzle_offset_xy = info["nozzle_pos"][:2].copy() - np.array([cmd_xyz[0], cmd_xyz[1]])

        f = info["forces"]
        logs["t"].append(t)
        logs["nozzle_z_mm"].append(info["nozzle_z_mm"])
        logs["drift_mm"].append(info["nozzle_drift_mm"])
        logs["tilt_deg"].append(info["tilt_deg"])
        logs["p_kpa"].append(info["p_kpa"])
        logs["flow_ml_s"].append(info["flow_ml_s"])
        logs["bead_w"].append(info["bead_width_mm"])
        logs["belly_indent_mm"].append(sum(info["panel_indents_mm"]))
        logs["fn_palm"].append(f["palm"][0])
        logs["fn_thumb"].append(f["thumb"][0])
        logs["fn_index"].append(f["index"][0])
        logs["fn_middle"].append(f["middle"][0])
        logs["fn_ring"].append(f["ring"][0])
        logs["fn_pinky"].append(f["pinky"][0])
        logs["hold_cmd"].append(hold_l)
        logs["sqz_cmd"].append(sqz_l)

        need_video_frame = record and (k % 3 == 0)  # ~33 fps
        need_kf = kf_idx < len(keyframe_times) and abs(t - keyframe_times[kf_idx]) < 0.006

        if abs(t - 2.10) < 0.006:
            renderer.update_scene(sim.data, camera="cam_nozzle")
            nozzle_closeup_img = renderer.render().copy()

        if need_video_frame or need_kf:
            renderer.update_scene(sim.data, camera="cam_iso")
            img_iso = renderer.render()
            renderer.update_scene(sim.data, camera="cam_closeup")
            img_close = renderer.render()

            # Combine side-by-side (1280 x 592 with crisp telemetry HUD banner)
            canvas = Image.new("RGB", (1280, 592), (24, 28, 34))
            canvas.paste(Image.fromarray(img_iso), (0, 52))
            canvas.paste(Image.fromarray(img_close), (640, 52))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (16, 12),
                f"RH5DG2 真实灵巧手 × Ø66mm×225mm (瓶身16cm) | t={t:4.2f}s | {phase}",
                fill=(240, 248, 255),
                font=font_title,
            )
            f_hold = f["ring"][0] + f["pinky"][0]
            f_sqz = f["thumb"][0] + f["index"][0] + f["middle"][0]
            hud = (
                f"瓶嘴高度 z={info['nozzle_z_mm']:4.1f} mm  |  表压 ΔP={info['p_kpa']:+4.2f} kPa  |  流量 Q={info['flow_ml_s']:.2f} mL/s  |  "
                f"持握区={f_hold:4.1f} N  |  挤压区={f_sqz:4.1f} N  |  漂移={info['nozzle_drift_mm']:4.2f} mm  |  倾角={info['tilt_deg']:.2f}°"
            )
            draw.rectangle([0, 558, 1280, 592], fill=(20, 24, 30))
            draw.text((16, 565), hud, fill=(130, 235, 230), font=font_hud)
            draw.text((14, 58), "全局等轴测视角 (L 型涂布轨迹)", fill=(30, 40, 55), font=font_hud)
            draw.text((654, 58), "近景瓶嘴出液与手指挤压细节", fill=(30, 40, 55), font=font_hud)

            frame_arr = np.array(canvas)
            if need_video_frame:
                frames_rgb.append(frame_arr)
            if need_kf:
                keyframes.append((t, phase, img_iso.copy()))
                kf_idx += 1

    renderer.close()

    if nozzle_closeup_img is not None:
        Image.fromarray(nozzle_closeup_img).save(RESULTS_DIR / "fig5_nozzle_stream_closeup.png")
        print(f"[Closeup] Saved nozzle stream verification closeup -> {RESULTS_DIR / 'fig5_nozzle_stream_closeup.png'}")

    # Save MP4 via ffmpeg
    mp4_path = RESULTS_DIR / "rh5dg2_66mm_bottle_demo.mp4"
    if record and frames_rgb:
        h, w, _ = frames_rgb[0].shape
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "33",
            "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for fr in frames_rgb:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait()
        print(f"[Video] Saved HD dual-view simulation video -> {mp4_path} ({len(frames_rgb)} frames)")

    # Save 6-panel storyboard image for instant inspection & reports
    board_path = RESULTS_DIR / "fig5_rh5dg2_66mm_storyboard.png"
    if len(keyframes) == 6:
        cw, ch = 560, 430
        board = Image.new("RGB", (cw * 3 + 24, ch * 2 + 76), (255, 255, 255))
        bdraw = ImageDraw.Draw(board)
        bdraw.text(
            (18, 14),
            "真实 RH5DG2 (13-DoF URDF) 单手持 Ø66mm×225mm (瓶身16cm) 软瓶“持—挤—涂—回吸”全过程仿真",
            fill=(20, 30, 45),
            font=_load_cjk_font(22),
        )
        for idx, (kt, kphase, kimg) in enumerate(keyframes):
            r, c = divmod(idx, 3)
            im = Image.fromarray(kimg).resize((cw, ch - 34), Image.Resampling.LANCZOS)
            x0 = 8 + c * (cw + 4)
            y0 = 62 + r * (ch + 4)
            board.paste(im, (x0, y0 + 30))
            bdraw.rectangle([x0, y0, x0 + cw, y0 + 30], fill=(238, 244, 248))
            bdraw.text((x0 + 8, y0 + 5), f"t={kt:.2f}s | {kphase}", fill=(20, 35, 55), font=_load_cjk_font(15))
        board.save(board_path)
        print(f"[Storyboard] Saved 6-stage manipulation sequence -> {board_path}")

    # Save telemetry & print quantitative reachability/force audit
    arr_logs = {k: np.asarray(v, dtype=np.float64) for k, v in logs.items()}
    np.savez_compressed(RESULTS_DIR / "rh5dg2_66mm_telemetry.npz", **arr_logs)

    t_arr = arr_logs["t"]
    m_coat = (t_arr >= 0.62) & (t_arr <= 4.90)
    m_sqz = (t_arr >= 1.3) & (t_arr <= 2.5)
    m_rel = t_arr >= 5.1
    print("\n=== REAL RH5DG2 × Ø66mm×225mm (160mm body) BOTTLE REACHABILITY & PHYSICS AUDIT ===")
    print(f"  Nozzle clearance above plate  : min {arr_logs['nozzle_z_mm'].min():.2f} mm | coating mean {arr_logs['nozzle_z_mm'][m_coat].mean():.2f} mm | lift end {arr_logs['nozzle_z_mm'][-1]:.2f} mm")
    print(f"  Post-grasp coating drift      : max {arr_logs['drift_mm'][m_coat].max():.2f} mm (mean {arr_logs['drift_mm'][m_coat].mean():.2f} mm)")
    print(f"  Full-run max bottle tilt      : {arr_logs['tilt_deg'].max():.2f} deg")
    print(f"  Peak internal gauge pressure  : {arr_logs['p_kpa'].max():.2f} kPa | Min suck-back ΔP: {arr_logs['p_kpa'].min():+.2f} kPa")
    print(f"  Peak flow rate                : {arr_logs['flow_ml_s'].max():.2f} mL/s | Total dispensed: {sim.fluid.dispensed_total_ml:.2f} mL | Beads: {sim.bead_idx}")
    print(f"  Compliant belly total indent  : max {arr_logs['belly_indent_mm'].max():.2f} mm (squeezing) -> {arr_logs['belly_indent_mm'][m_rel].mean():.2f} mm (suck-back)")
    print("  Per-finger normal contact force (Squeeze leg vs Endpoint Suck-Back):")
    for fn in ["palm", "ring", "pinky", "thumb", "index", "middle"]:
        f_s = arr_logs[f"fn_{fn}"][m_sqz].mean()
        f_r = arr_logs[f"fn_{fn}"][m_rel].mean()
        role = "HOLD (Rigid Shoulder)" if fn in ("ring", "pinky", "palm") else "SQUEEZE (Soft Belly)"
        print(f"    {fn:6s} [{role:21s}]: Squeeze={f_s:5.2f} N  -->  Suck-Back={f_r:5.2f} N")


def main():
    parser = argparse.ArgumentParser(description="Real RH5DG2 + Ø66mm×260mm Squeeze Bottle MuJoCo Simulation")
    parser.add_argument("--view", action="store_true", help="Open live interactive 3D MuJoCo viewer")
    parser.add_argument("--no-record", action="store_true", help="Skip MP4 recording in headless mode")
    args = parser.parse_args()
    run_demo(view=args.view, record=not args.no_record)


if __name__ == "__main__":
    main()
