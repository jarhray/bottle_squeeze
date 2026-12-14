"""
Three Core Mechanism Validation Experiments on the REAL RH5DG2 (13-DoF URDF + STL Meshes)
and User-Measured Ø66 mm × 225 mm (160 mm cylindrical body, 500 mL) Soft Squeeze Bottle.

Experiments:
  Exp 1 (Q1 - Spatial Stiffness Decoupling):
      Compare (a) Belly-Only Pinch (parallel-gripper analog, pinky/ring open),
      (b) Coupled Full-Hand Synergy (all 5 fingers scale together), and
      (c) Role-Decoupled RH5DG2 (Ours: pinky+ring+lower palm locked on rigid shoulder,
          thumb+index+middle independently modulating compliant belly & endpoint suck-back)
      under 1.45 N wiping disturbance + corner unload + endpoint negative-pressure suck-back.
      Also renders 3D MuJoCo comparison snapshots of the three grasp architectures!

  Exp 2 (Q2 - Air-Fluid-Solid Hysteresis & Pre-Flow Tactile Stiffness Fingerprint):
      Part A: Apply identical triangular squeeze-hold-release command to 80% full, 50% half,
              20% residual, 50% high-viscosity (1.6x), and 50% soft-wall (0.72x) 500 mL bottles.
              Quantify pre-flow tactile stiffness dF/ds, start-of-flow delay, hysteresis loop,
              and peak flow divergence.
      Part B: Equal-flow freeze-hold test (bring 80%/50%/20% bottles to identical Q=0.40 mL/s,
              then freeze all 13 RH5DG2 joints) to isolate pneumatic air-spring RC discharge bleed.

  Exp 3 (Q3 - L-Corner Coating Benchmark on Real RH5DG2):
      Compare 4 control/teleop strategies on the 70 mm + R20 mm + 70 mm L-corner plate (35% fill,
      target bead width 6.5 mm):
        1. Open-Loop Constant Squeeze
        2. No-Haptics Vision-Lag Teleoperation (260 ms visuomotor delay)
        3. Reactive Tactile Force Feedback (no lookahead)
        4. Anticipatory Dual-Timescale Coordination + Active Suck-Back (Ours)
      Also renders real 3D RH5DG2 post-coating plate snapshots for Vision-Lag Teleop vs Ours!

Usage:
  # Run all 3 experiments headless & save rh5dg2_exp_data.npz + 3D comparison strips:
  MUJOCO_GL=egl python bottle_squeeze_research/sim/rh5dg2_experiments.py

  # Launch interactive 3D MuJoCo viewer to watch any or all of the 3 experiments live:
  python bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 1
  python bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 2
  python bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 3
  python bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp all --speed 0.75
  python bottle_squeeze_research/sim/rh5dg2_experiments.py --view --exp 1 --case decoupled
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle
from controllers import LCornerTrajectory, target_flow_for_width
from rh5dg2_bottle_sim import _export_rh5dg2_mjcf_parts, _load_cjk_font

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Configurable Real RH5DG2 × Ø66mm×225mm (500 mL) Environment
# ---------------------------------------------------------------------------

def build_rh5dg2_exp_xml(
    wall_stiffness_scale: float = 1.0,
    num_bead_dots: int = 260,
    assets_and_hand: Tuple[str, str] | None = None,
) -> str:
    """Build MuJoCo MJCF with exact RH5DG2 URDF + configurable wall stiffness Ø66mm×225mm bottle."""
    if assets_and_hand is None:
        assets_xml, hand_inner_xml = _export_rh5dg2_mjcf_parts()
    else:
        assets_xml, hand_inner_xml = assets_and_hand

    k_belly = 480.0 * wall_stiffness_scale
    c_belly = 10.0 * np.sqrt(wall_stiffness_scale)
    k_palm_side = 1600.0 * wall_stiffness_scale
    c_palm_side = 20.0 * np.sqrt(wall_stiffness_scale)

    bead_geoms = "\n".join(
        f'    <geom name="bead_{i}" type="ellipsoid" pos="0 0 0.0012" size="0.0005 0.0005 0.0005" '
        f'rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>'
        for i in range(num_bead_dots)
    )

    # L-corner target guide strip (70 mm + R20 mm 90° arc + 70 mm)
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

    xml = f"""<mujoco model="rh5dg2_66x225mm_exp">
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
    <camera name="cam_anatomy" pos="0.24 -0.27 0.145" xyaxes="0.74 0.67 0.0 -0.06 0.07 0.99" fovy="38"/>

    <geom name="table" type="plane" pos="0 0 -0.008" size="1.2 1.2 0.01" material="table_mat" contype="4" conaffinity="1"/>
    <geom name="test_plate" type="box" pos="0.045 0.045 -0.004" size="0.125 0.125 0.004" material="plate_mat"
          contype="4" conaffinity="1" friction="0.35 0.005 0.001"/>
    {guide_str}

    <geom name="nozzle_stream" type="cylinder" pos="0 0 0.004" size="0.0016 0.003"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>
    <geom name="nozzle_puddle" type="ellipsoid" pos="0 0 0.001" size="0.0020 0.0020 0.0012"
          rgba="0.18 0.10 0.06 0.0" contype="0" conaffinity="0"/>

{bead_geoms}

    <body name="arm_wrist" pos="-0.057 0.128 0.116" gravcomp="1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <joint name="arm_x" type="slide" axis="1 0 0" range="-0.12 0.24" damping="25.0"/>
      <joint name="arm_y" type="slide" axis="0 1 0" range="-0.12 0.24" damping="25.0"/>
      <joint name="arm_z" type="slide" axis="0 0 1" range="-0.06 0.16" damping="25.0"/>
      <geom name="arm_flange_vis" type="cylinder" pos="0 0.045 0" quat="0.707107 0.707107 0 0"
            size="0.028 0.045" rgba="0.52 0.56 0.62 0.90" contype="0" conaffinity="0"/>
      <body name="rh5dg2_mount" pos="0 0 0" quat="0.707107 0.707107 0 0" gravcomp="1">
        {hand_inner_xml}
      </body>
    </body>

    <body name="bottle_root" pos="0.0 0.0 0.008">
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

      <geom name="shoulder_rigid_ring" type="cylinder" pos="0 0 0.0845" size="0.0330 0.0195" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.35 0.010 0.003" condim="4"/>

      <geom name="fluid_column_vis" type="cylinder" pos="0 0 0.095" size="0.0285 0.036" material="dark_liquid"
            contype="0" conaffinity="0"/>
      <geom name="belly_core_vis" type="cylinder" pos="0 0 0.145" size="0.0326 0.080" material="ldpe_translucent"
            contype="0" conaffinity="0"/>
      <geom name="belly_inner_stop" type="cylinder" pos="0 0 0.152" size="0.0215 0.046" rgba="0.5 0.5 0.5 0.0"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

      <geom name="bottle_top_base" type="cylinder" pos="0 0 0.2115" size="0.0330 0.0135" material="ldpe_shoulder"
            contype="1" conaffinity="2" friction="1.0 0.008 0.002"/>

      <body name="belly_px" pos="0.0285 0.0 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_px" type="slide" axis="-1 0 0" range="-0.001 0.011" stiffness="{k_belly:.1f}" damping="{c_belly:.2f}"/>
        <geom name="g_belly_px" type="box" size="0.0045 0.0165 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_mx" pos="-0.0285 0.0 0.156">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_mx" type="slide" axis="1 0 0" range="-0.001 0.011" stiffness="{k_palm_side:.1f}" damping="{c_palm_side:.2f}"/>
        <geom name="g_belly_mx" type="box" size="0.0045 0.0165 0.039" group="3"
              contype="1" conaffinity="2" friction="1.30 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_my" pos="0.0 -0.0285 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_my" type="slide" axis="0 1 0" range="-0.001 0.011" stiffness="{k_belly:.1f}" damping="{c_belly:.2f}"/>
        <geom name="g_belly_my" type="box" size="0.0165 0.0045 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>

      <body name="belly_py" pos="0.0 0.0285 0.151">
        <inertial pos="0 0 0" mass="0.005" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j_belly_py" type="slide" axis="0 -1 0" range="-0.001 0.011" stiffness="{k_belly:.1f}" damping="{c_belly:.2f}"/>
        <geom name="g_belly_py" type="box" size="0.0165 0.0045 0.044" group="3"
              contype="1" conaffinity="2" friction="1.15 0.008 0.002" condim="4"/>
      </body>
    </body>
  </worldbody>

  <equality>
    <joint joint1="right_thumb_pip_joint" joint2="right_thumb_mcp_joint" polycoef="0 1.0853 0 0 0" solref="0.004 1"/>
    <joint joint1="right_index_dip_joint" joint2="right_index_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_middle_dip_joint" joint2="right_middle_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_ring_dip_joint" joint2="right_ring_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
    <joint joint1="right_pinky_dip_joint" joint2="right_pinky_pip_joint" polycoef="0 1.1232 0 0 0" solref="0.004 1"/>
  </equality>

  <actuator>
    <position name="act_arm_x" joint="arm_x" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_y" joint="arm_y" kp="4000" kv="180" forcerange="-300 300"/>
    <position name="act_arm_z" joint="arm_z" kp="5000" kv="200" forcerange="-350 350"/>

    <position name="act_thumb_yaw" joint="right_thumb_yaw_joint" kp="9.0" kv="0.7" forcerange="-2.2 2.2"/>
    <position name="act_thumb_mcp" joint="right_thumb_mcp_joint" kp="9.0" kv="0.7" forcerange="-2.2 2.2"/>
    <position name="act_thumb_dip" joint="right_thumb_dip_joint" kp="7.5" kv="0.6" forcerange="-1.8 1.8"/>

    <position name="act_index_pitch" joint="right_index_pitch_joint" kp="7.0" kv="0.6" forcerange="-1.6 1.6"/>
    <position name="act_index_mcp" joint="right_index_mcp_joint" kp="5.0" kv="0.4" forcerange="-0.9 0.9"/>
    <position name="act_index_pip" joint="right_index_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>

    <position name="act_middle_pitch" joint="right_middle_pitch_joint" kp="7.0" kv="0.6" forcerange="-1.6 1.6"/>
    <position name="act_middle_mcp" joint="right_middle_mcp_joint" kp="5.0" kv="0.4" forcerange="-0.9 0.9"/>
    <position name="act_middle_pip" joint="right_middle_pip_joint" kp="6.5" kv="0.55" forcerange="-1.4 1.4"/>

    <position name="act_ring_mcp" joint="right_ring_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_ring_pip" joint="right_ring_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>

    <position name="act_pinky_mcp" joint="right_pinky_mcp_joint" kp="7.5" kv="0.65" forcerange="-1.8 1.8"/>
    <position name="act_pinky_pip" joint="right_pinky_pip_joint" kp="7.0" kv="0.60" forcerange="-1.5 1.5"/>
  </actuator>
</mujoco>
"""
    return xml


# Cache URDF compilation once across all experiments
_CACHED_RH5DG2_PARTS: Tuple[str, str] | None = None


def get_rh5dg2_parts() -> Tuple[str, str]:
    global _CACHED_RH5DG2_PARTS
    if _CACHED_RH5DG2_PARTS is None:
        _CACHED_RH5DG2_PARTS = _export_rh5dg2_mjcf_parts()
    return _CACHED_RH5DG2_PARTS


class RealRH5DG2ExperimentEnv:
    """
    Real RH5DG2 (13-DoF URDF) × Ø66mm×225mm (500 mL) Soft Bottle Experiment Environment.
    Supports configurable fill_ratio, viscosity_scale, wall_stiffness_scale, and grasp_mode
    ('belly_only' | 'synergy' | 'decoupled').
    """

    def __init__(
        self,
        fill_ratio: float = 0.50,
        viscosity_scale: float = 1.0,
        wall_stiffness_scale: float = 1.0,
        control_dt: float = 0.01,
    ):
        self.control_dt = control_dt
        self.wall_stiffness_scale = wall_stiffness_scale
        self.num_beads = 260
        xml = build_rh5dg2_exp_xml(
            wall_stiffness_scale=wall_stiffness_scale,
            num_bead_dots=self.num_beads,
            assets_and_hand=get_rh5dg2_parts(),
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round(control_dt / float(self.model.opt.timestep))))

        # 500 mL bottle matching Ø66mm × 225mm (160mm body) physical measurements
        self.fluid_params = BottleFluidParams(
            total_volume_ml=500.0,
            initial_fill_ratio=fill_ratio,
            empty_mass_kg=0.052,
            fluid_density_kg_per_l=1.05,
            yield_pressure_pa=1400.0,
            suckback_pressure_pa=250.0,
            viscosity_scale=viscosity_scale,
            flow_coeff=0.045,
            flow_index_n=0.55,
            nozzle_inertia_tau_s=0.055,
            panel_effective_area_m2=2.2e-3,
            wall_stiffness_scale=wall_stiffness_scale,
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
        self.baseline_panel_indents = np.zeros(4)
        self.settled_nozzle_offset_xyz = np.zeros(3)
        self.settled_z_axis = np.array([0.0, 0.0, 1.0])
        self.t = 0.0

    def _set_act(self, name: str, val: float):
        self.data.ctrl[self.act_ids[name]] = val

    def set_wall_stiffness_scale(self, scale: float):
        """Update belly panel stiffness & damping in-place (lets a single 3D viewer switch bottle stiffness cleanly)."""
        self.wall_stiffness_scale = float(scale)
        self.fluid_params.wall_stiffness_scale = float(scale)
        base_k = [480.0, 1600.0, 480.0, 480.0]
        base_c = [10.0, 20.0, 10.0, 10.0]
        for jid, dof_adr, bk, bc in zip(self.belly_jids, self.belly_dof_adr, base_k, base_c):
            self.model.jnt_stiffness[jid] = bk * scale
            self.model.dof_damping[dof_adr] = bc * np.sqrt(scale)

    def set_hand_command(
        self,
        hold_level: float,
        squeeze_level: float,
        arm_xyz: Tuple[float, float, float],
    ):
        """
        13-DoF role-decoupled command for RH5DG2:
          - hold_level in [-0.8, 1.0]: negative opens pinky+ring completely off the bottle shoulder
            (used for belly_only parallel-gripper analog and synergy open-release!)
          - squeeze_level in [-0.75, 1.15]: negative retracts thumb+index+middle cleanly off belly
            for true elastic rebound & negative-pressure suck-back!
        """
        h = float(np.clip(hold_level, -0.85, 1.05))
        s = float(np.clip(squeeze_level, -0.75, 1.15))

        self._set_act("act_arm_x", arm_xyz[0])
        self._set_act("act_arm_y", arm_xyz[1])
        self._set_act("act_arm_z", arm_xyz[2])

        # Holding subspace (Ring + Pinky on rigid shoulder/collar z_b = 65..104 mm)
        if h >= 0.0:
            ring_mcp = 0.72 + 0.16 * h
            ring_pip = 0.72 + 0.17 * h
            pinky_mcp = 0.73 + 0.17 * h
            pinky_pip = 0.73 + 0.17 * h
        else:
            # Open fingers off shoulder when hold_level < 0
            ring_mcp = np.clip(0.72 + 0.70 * h, 0.08, 0.72)
            ring_pip = np.clip(0.72 + 0.70 * h, 0.08, 0.72)
            pinky_mcp = np.clip(0.73 + 0.70 * h, 0.08, 0.73)
            pinky_pip = np.clip(0.73 + 0.70 * h, 0.08, 0.73)

        self._set_act("act_ring_mcp", float(ring_mcp))
        self._set_act("act_ring_pip", float(ring_pip))
        self._set_act("act_pinky_mcp", float(pinky_mcp))
        self._set_act("act_pinky_pip", float(pinky_pip))

        # Squeezing subspace (Thumb + Index + Middle on compliant belly z_b = 106..196 mm)
        if s >= 0.0:
            idx_pitch = np.clip(0.69 + 0.24 * s, 0.45, 1.08)
            idx_pip = np.clip(0.69 + 0.26 * s, 0.45, 1.12)
            mid_pitch = np.clip(0.69 + 0.24 * s, 0.45, 1.08)
            mid_pip = np.clip(0.69 + 0.26 * s, 0.45, 1.12)
            th_yaw = np.clip(0.94 + 0.06 * s, 0.84, 1.08)
            th_mcp = np.clip(0.22 + 0.29 * s, 0.02, 0.62)
            th_dip = np.clip(0.46 + 0.35 * s, 0.08, 0.96)
        else:
            # Clean retraction off belly (allows full wall rebound & ΔP < 0!)
            idx_pitch = np.clip(0.69 + 0.55 * s, 0.20, 0.69)
            idx_pip = np.clip(0.69 + 0.55 * s, 0.20, 0.69)
            mid_pitch = np.clip(0.69 + 0.55 * s, 0.20, 0.69)
            mid_pip = np.clip(0.69 + 0.55 * s, 0.20, 0.69)
            th_yaw = np.clip(0.94 + 0.25 * s, 0.72, 0.94)
            th_mcp = np.clip(0.22 + 0.36 * s, 0.00, 0.22)
            th_dip = np.clip(0.46 + 0.65 * s, 0.02, 0.46)

        self._set_act("act_index_pitch", float(idx_pitch))
        self._set_act("act_index_mcp", -0.04)
        self._set_act("act_index_pip", float(idx_pip))
        self._set_act("act_middle_pitch", float(mid_pitch))
        self._set_act("act_middle_mcp", 0.02)
        self._set_act("act_middle_pip", float(mid_pip))
        self._set_act("act_thumb_yaw", float(th_yaw))
        self._set_act("act_thumb_mcp", float(th_mcp))
        self._set_act("act_thumb_dip", float(th_dip))

    def reset(
        self,
        fill_ratio: float | None = None,
        viscosity_scale: float | None = None,
        grasp_mode: str = "decoupled",
    ):
        """Reset and settle initial grasp cleanly; calibrate atmospheric headspace equilibrium."""
        mujoco.mj_resetData(self.model, self.data)
        self.fluid.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale)
        self.model.body_mass[self.bottle_bid] = self.fluid.current_mass_kg
        self.bead_idx = 0
        self.last_bead_xy = np.array([-1.0, -1.0])
        self.t = 0.0

        for gid in self.bead_gids:
            self.model.geom_pos[gid] = [0.0, 0.0, 0.0012]
            self.model.geom_size[gid] = [0.0005, 0.0005, 0.0005]
            self.model.geom_rgba[gid, 3] = 0.0
        self.model.geom_rgba[self.stream_gid, 3] = 0.0
        self.model.geom_rgba[self.puddle_gid, 3] = 0.0
        self.model.geom_rgba[self.meniscus_gid, 3] = 0.0

        # Initial joint placement in snug contact
        ring_init = 0.15 if grasp_mode == "belly_only" else 0.74
        pinky_init = 0.15 if grasp_mode == "belly_only" else 0.75
        init_j = {
            "right_thumb_yaw_joint": 0.94,
            "right_thumb_mcp_joint": 0.22,
            "right_thumb_pip_joint": 0.22 * 1.0853,
            "right_thumb_dip_joint": 0.44,
            "right_index_pitch_joint": 0.69,
            "right_index_mcp_joint": -0.04,
            "right_index_pip_joint": 0.69,
            "right_index_dip_joint": 0.69 * 1.1232,
            "right_middle_pitch_joint": 0.69,
            "right_middle_mcp_joint": 0.02,
            "right_middle_pip_joint": 0.69,
            "right_middle_dip_joint": 0.69 * 1.1232,
            "right_ring_mcp_joint": ring_init,
            "right_ring_pip_joint": ring_init,
            "right_ring_dip_joint": ring_init * 1.1232,
            "right_pinky_mcp_joint": pinky_init,
            "right_pinky_pip_joint": pinky_init,
            "right_pinky_dip_joint": pinky_init * 1.1232,
        }
        for jn, val in init_j.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.data.qpos[self.model.jnt_qposadr[jid]] = val

        # Settle initial grasp for 0.35 s so bottle seats cleanly in the hand before t=0
        hold_init = -0.80 if grasp_mode == "belly_only" else 0.95
        sqz_init = 0.42 if grasp_mode == "belly_only" else 0.02
        self.baseline_panel_indents = np.zeros(4)
        self.set_hand_command(hold_init, sqz_init, (0.0, 0.0, 0.0))
        mujoco.mj_forward(self.model, self.data)

        for _ in range(35):
            self.step(
                hold_level=hold_init,
                squeeze_level=sqz_init,
                arm_xyz=(0.0, 0.0, 0.0),
                settle_mode=True,
            )

        # Record settled atmospheric baseline (zeroes passive palm-side preload so s=0 -> ΔP=0 kPa,
        # and endpoint retraction after liquid dispensing achieves genuine ΔP < 0 suck-back!)
        self.baseline_panel_indents = np.array(
            [max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr]
        )
        self.fluid.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale)
        self.t = 0.0
        self.settled_nozzle_offset_xyz = self.data.site_xpos[self.nozzle_sid].copy()
        rot0 = self.data.xmat[self.bottle_bid].reshape(3, 3)
        self.settled_z_axis = rot0[:, 2].copy()

    def read_per_finger_forces(self) -> Dict[str, Tuple[float, float]]:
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

    def step(
        self,
        hold_level: float,
        squeeze_level: float,
        arm_xyz: Tuple[float, float, float],
        wiping_dir_xy: Tuple[float, float] = (0.0, 0.0),
        wiping_force_n: float = 0.0,
        arm_speed_m_s: float = 0.0,
        settle_mode: bool = False,
        update_visuals: bool = True,
    ) -> dict:
        self.set_hand_command(hold_level, squeeze_level, arm_xyz)
        dt = float(self.model.opt.timestep)
        fstate = None

        for _ in range(self.n_substeps):
            self.data.qfrc_applied[:] = 0.0
            self.data.xfrc_applied[:] = 0.0

            raw_indents = np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr])
            if settle_mode:
                eff_indents = np.zeros(4)
                fstate = self.fluid.step(eff_indents, dt)
            else:
                # Net elastic wall deformation relative to atmospheric settled baseline
                # (allows elastic rebound below baseline if panels decompress, clamped >=0 inside fluid kernel)
                eff_indents = np.maximum(0.0, raw_indents - self.baseline_panel_indents)
                fstate = self.fluid.step(eff_indents, dt)

                p_force_panel = (
                    float(np.clip(fstate["p_gauge_pa"], -3500.0, 40000.0))
                    * self.fluid_params.panel_effective_area_m2
                )
                for dof_adr in self.belly_dof_adr:
                    self.data.qfrc_applied[dof_adr] = -p_force_panel

            self.model.body_mass[self.bottle_bid] = self.fluid.current_mass_kg

            if (not settle_mode) and wiping_force_n > 1e-4:
                dx, dy = wiping_dir_xy
                nrm = np.hypot(dx, dy) + 1e-9
                fx = -wiping_force_n * (dx / nrm)
                fy = -wiping_force_n * (dy / nrm)
                fz = 0.45 * wiping_force_n
                tip = self.data.site_xpos[self.nozzle_sid]
                com = self.data.xipos[self.bottle_bid]
                r = tip - com
                tau = np.cross(r, np.array([fx, fy, fz]))
                self.data.xfrc_applied[self.bottle_bid, :3] = [fx, fy, fz]
                self.data.xfrc_applied[self.bottle_bid, 3:] = tau

            mujoco.mj_step(self.model, self.data)

        if not settle_mode:
            self.t += self.control_dt

        p_kpa = fstate["p_gauge_pa"] / 1000.0
        flow_ml_s = fstate["flow_rate_ml_s"]
        fill_ratio = self.fluid.fill_ratio

        nozzle_pos = self.data.site_xpos[self.nozzle_sid].copy()
        expected_pos = np.array([arm_xyz[0], arm_xyz[1], arm_xyz[2]]) + self.settled_nozzle_offset_xyz
        # Full 3D nozzle drift relative to settled wrist registration (catches both XY lateral slip & Z vertical drop!)
        nozzle_drift_mm = float(np.linalg.norm(nozzle_pos - expected_pos) * 1000.0)
        nozzle_z_drop_mm = float((expected_pos[2] - nozzle_pos[2]) * 1000.0)

        rot = self.data.xmat[self.bottle_bid].reshape(3, 3)
        z_axis = rot[:, 2]
        # Relative tilt change from settled grasp orientation (deg)
        rel_tilt_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(z_axis, self.settled_z_axis), -1.0, 1.0))))
        abs_tilt_deg = float(np.rad2deg(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))

        # Instantaneous bead width on plate (consistent with controllers.target_flow_for_width: area = 1.40 * w_mm)
        bead_width_mm = 0.0
        if (not settle_mode) and flow_ml_s > 0.015:
            eff_v = max(arm_speed_m_s, 0.012)
            # Q (mL/s) = 1000 mm^3/s -> w_mm = Q / (1.40 * v_m_s)
            bead_width_mm = float(np.clip(flow_ml_s / (1.40 * eff_v), 0.0, 22.0))

        if update_visuals:
            liq_h = 0.018 + 0.075 * fill_ratio
            self.model.geom_size[self.fluid_vis_gid][1] = 0.5 * liq_h
            self.model.geom_pos[self.fluid_vis_gid][2] = 0.056 + 0.5 * liq_h
            raw_indents = np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr])
            avg_indent = 0.25 * float(np.sum(raw_indents))
            self.model.geom_size[self.belly_vis_gid][0] = float(np.clip(0.0326 - 0.70 * avg_indent, 0.0280, 0.0328))

            z_tip = float(nozzle_pos[2])
            if (not settle_mode) and flow_ml_s > 0.015 and z_tip > 0.0012:
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.96
                r_jet = float(np.clip(0.0012 + 0.0008 * np.sqrt(flow_ml_s), 0.0012, 0.0020))
                z_bot = 0.0008
                self.model.geom_pos[self.stream_gid] = [nozzle_pos[0], nozzle_pos[1], 0.5 * (z_tip + z_bot)]
                self.model.geom_size[self.stream_gid] = [r_jet, max(0.0005, 0.5 * (z_tip - z_bot)), 0.0]
                self.model.geom_rgba[self.stream_gid, 3] = 0.96

                r_dot = float(np.clip(0.5 * bead_width_mm * 0.001, 0.0016, 0.0085))
                self.model.geom_pos[self.puddle_gid] = [nozzle_pos[0], nozzle_pos[1], 0.0011]
                self.model.geom_size[self.puddle_gid] = [r_dot, r_dot, 0.0012]
                self.model.geom_rgba[self.puddle_gid, 3] = 0.96

                if self.bead_idx < self.num_beads:
                    if np.linalg.norm(nozzle_pos[:2] - self.last_bead_xy) >= 0.0014:
                        gid = self.bead_gids[self.bead_idx]
                        self.model.geom_pos[gid] = [nozzle_pos[0], nozzle_pos[1], 0.0010]
                        self.model.geom_size[gid] = [r_dot, r_dot, 0.0011]
                        self.model.geom_rgba[gid, 3] = 0.96
                        self.last_bead_xy = nozzle_pos[:2].copy()
                        self.bead_idx += 1
            else:
                self.model.geom_rgba[self.stream_gid, 3] = 0.0
                self.model.geom_rgba[self.puddle_gid, 3] = 0.0
                self.model.geom_rgba[self.meniscus_gid, 3] = 0.85 if p_kpa > 0.35 else 0.0
            mujoco.mj_kinematics(self.model, self.data)

        forces = self.read_per_finger_forces()
        f_hold_n = forces["ring"][0] + forces["pinky"][0]
        f_hold_t = forces["ring"][1] + forces["pinky"][1]
        f_sqz_n = forces["thumb"][0] + forces["index"][0] + forces["middle"][0]
        f_sqz_t = forces["thumb"][1] + forces["index"][1] + forces["middle"][1]
        f_palm_n = forces["palm"][0]
        eff_indent_mm = float(np.sum(np.maximum(0.0, np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr]) - self.baseline_panel_indents)) * 1000.0)

        return {
            "t": self.t,
            "nozzle_pos": nozzle_pos,
            "nozzle_z_mm": float(nozzle_pos[2] * 1000.0),
            "nozzle_drift_mm": nozzle_drift_mm,
            "nozzle_z_drop_mm": nozzle_z_drop_mm,
            "rel_tilt_deg": rel_tilt_deg,
            "abs_tilt_deg": abs_tilt_deg,
            "p_kpa": p_kpa,
            "flow_ml_s": flow_ml_s,
            "dispensed_ml": fstate["dispensed_ml"],
            "fill_ratio": fill_ratio,
            "bead_width_mm": bead_width_mm,
            "pending_drool_ml": fstate["pending_drool_ml"],
            "eff_indent_mm": eff_indent_mm,
            "f_hold_n": f_hold_n,
            "f_hold_t": f_hold_t,
            "f_sqz_n": f_sqz_n,
            "f_sqz_t": f_sqz_t,
            "f_palm_n": f_palm_n,
            "forces": forces,
        }


# ---------------------------------------------------------------------------
# 2. Experiment 1 (Q1): Spatial Stiffness Decoupling on Real RH5DG2 × Ø66mm Bottle
# ---------------------------------------------------------------------------

def run_rh5dg2_exp1_decoupling() -> Tuple[dict, Dict[str, np.ndarray]]:
    """
    Compare 3 grasp architectures on REAL RH5DG2 + Ø66mm×225mm (500 mL, 50% fill):
      1. belly_only: Pinky & Ring open; only Thumb+Index+Middle pinch soft belly (parallel gripper analog)
      2. synergy:    All 5 fingers scale together with a single coupled synergy command
      3. decoupled:  Pinky+Ring+Lower Palm stay locked on rigid shoulder; Thumb+Index+Middle modulate belly & suck-back
    Also renders 3D MuJoCo comparison frames at t=2.85s (endpoint suck-back) for visual proof!
    """
    print("\n[RH5DG2 Exp 1] Running Q1: Hold-Squeeze Decoupling on Real RH5DG2 × Ø66mm×225mm Bottle...")
    results = {}
    snapshots: Dict[str, np.ndarray] = {}
    dt = 0.01
    total_steps = 320  # 3.20 s

    for mode in ["belly_only", "synergy", "decoupled"]:
        env = RealRH5DG2ExperimentEnv(fill_ratio=0.50, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=0.50, grasp_mode=mode)
        renderer = mujoco.Renderer(env.model, height=480, width=560)

        hist = {k: [] for k in [
            "t", "sqz_cmd", "hold_cmd", "f_hold_n", "f_sqz_n", "f_palm_n",
            "nozzle_drift_mm", "nozzle_z_mm", "rel_tilt_deg", "p_kpa", "flow_ml_s", "wipe_n"
        ]}

        for k in range(total_steps):
            t = k * dt
            # Smooth L-like planar wrist sweep (elevated slightly +18 mm so drop failure is unobstructed)
            lift_z = 0.020 * min(1.0, t / 0.35)
            if t < 1.25:
                wx = 0.036 * max(0.0, t - 0.15)
                wy = 0.0
                dir_xy = (1.0, 0.0)
            elif t < 1.95:
                u = (t - 1.25) / 0.70
                ang = 0.5 * np.pi * u
                wx = 0.0396 + 0.016 * np.sin(ang)
                wy = 0.016 * (1.0 - np.cos(ang))
                dir_xy = (float(np.cos(ang)), float(np.sin(ang)))
            else:
                wx = 0.0556
                wy = 0.016 + 0.032 * min(0.85, t - 1.95)
                dir_xy = (0.0, 1.0)

            # Squeeze schedule:
            #   0.00-0.25s: ramp to steady squeeze (0.72)
            #   0.25-1.15s: steady straight squeeze (0.72)
            #   1.15-1.85s: corner unload down to -0.18 (reduce flow at corner)
            #   1.85-2.45s: resume squeeze (0.68)
            #   2.45-3.20s: rapid retract to -0.60 (active negative-pressure suck-back!)
            if t < 0.25:
                sqz = 0.15 + (0.72 - 0.15) * (t / 0.25)
            elif t < 1.15:
                sqz = 0.72
            elif t < 1.45:
                u = (t - 1.15) / 0.30
                sqz = 0.72 + (-0.18 - 0.72) * u
            elif t < 1.85:
                sqz = -0.18
            elif t < 2.10:
                u = (t - 1.85) / 0.25
                sqz = -0.18 + (0.68 - (-0.18)) * u
            elif t < 2.45:
                sqz = 0.68
            else:
                u = min(1.0, (t - 2.45) / 0.22)
                sqz = 0.68 + (-0.60 - 0.68) * u

            # Hold command by architecture
            if mode == "belly_only":
                # Parallel-gripper analog: pinky & ring completely open, only belly fingers hold!
                hold = -0.80
            elif mode == "synergy":
                # Single-synergy coupled hand: all 5 fingers open/close proportionally!
                # Maps sqz in [-0.60, 0.72] -> hold in [-0.55, 0.96]
                ratio = (sqz - (-0.60)) / (0.72 - (-0.60))
                hold = -0.55 + 1.51 * ratio
            else:
                # Decoupled RH5DG2 (Ours): Ring + Pinky remain locked onto rigid shoulder!
                hold = 0.96

            wipe_n = 1.45 if (0.30 <= t <= 2.85) else 0.0
            info = env.step(
                hold_level=hold,
                squeeze_level=sqz,
                arm_xyz=(wx, wy, lift_z),
                wiping_dir_xy=dir_xy,
                wiping_force_n=wipe_n,
                arm_speed_m_s=0.036,
                update_visuals=(k in (155, 295)),
            )

            hist["t"].append(info["t"])
            hist["sqz_cmd"].append(sqz)
            hist["hold_cmd"].append(hold)
            hist["f_hold_n"].append(info["f_hold_n"])
            hist["f_sqz_n"].append(info["f_sqz_n"])
            hist["f_palm_n"].append(info["f_palm_n"])
            hist["nozzle_drift_mm"].append(info["nozzle_drift_mm"])
            hist["nozzle_z_mm"].append(info["nozzle_z_mm"])
            hist["rel_tilt_deg"].append(info["rel_tilt_deg"])
            hist["p_kpa"].append(info["p_kpa"])
            hist["flow_ml_s"].append(info["flow_ml_s"])
            hist["wipe_n"].append(wipe_n)

            if k == 295:  # t = 2.95 s (during endpoint suck-back)
                renderer.update_scene(env.data, camera="cam_iso")
                snapshots[mode] = renderer.render().copy()

        renderer.close()
        arr = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}
        results[mode] = arr

        m_corner = (arr["t"] >= 1.25) & (arr["t"] <= 1.85)
        m_active = arr["t"] <= 2.45
        print(
            f"  {mode:11s} | corner mean drift={arr['nozzle_drift_mm'][m_corner].mean():6.2f} mm | "
            f"active max={arr['nozzle_drift_mm'][m_active].max():6.2f} mm | "
            f"full max={arr['nozzle_drift_mm'].max():6.2f} mm | "
            f"max rel tilt={arr['rel_tilt_deg'].max():5.2f} deg | min ΔP={arr['p_kpa'].min():+.2f} kPa"
        )

    return results, snapshots


# ---------------------------------------------------------------------------
# 3. Experiment 2 (Q2): Air-Fluid-Solid Hysteresis & Active Tactile Fingerprint
# ---------------------------------------------------------------------------

def run_rh5dg2_exp2_hysteresis() -> dict:
    """
    Q2 on REAL RH5DG2 × Ø66mm×225mm (500 mL) Bottle:
      Part A: Equal triangular squeeze wave across 80%/50%/20% fill, 50% high-visc (1.6x), 50% soft-wall (0.72x).
      Part B: Equal-flow freeze-hold test (bring 80%/50%/20% to identical Q=0.40 mL/s, then freeze all 13 joints).
    """
    print("\n[RH5DG2 Exp 2] Running Q2: Air-Fluid Hysteresis & Pre-Flow Tactile Fingerprint on Real RH5DG2...")
    dt = 0.01
    configs = [
        ("fill80_v10", 0.80, 1.0, 1.0),
        ("fill50_v10", 0.50, 1.0, 1.0),
        ("fill20_v10", 0.20, 1.0, 1.0),
        ("fill50_v16", 0.50, 1.6, 1.0),
        ("fill50_soft", 0.50, 1.0, 0.72),
    ]
    results = {}

    # Part A: Identical ramp-hold-release triangle wave (3.2 s)
    total_steps = 320
    for name, fill, visc, k_wall in configs:
        env = RealRH5DG2ExperimentEnv(
            fill_ratio=fill,
            viscosity_scale=visc,
            wall_stiffness_scale=k_wall,
            control_dt=dt,
        )
        env.reset(fill_ratio=fill, viscosity_scale=visc, grasp_mode="decoupled")
        hist = {k: [] for k in ["t", "sqz_cmd", "indent_mm", "f_sqz_n", "p_kpa", "flow_ml_s", "dispensed_ml"]}

        for k in range(total_steps):
            t = k * dt
            if t < 1.10:
                sqz = 0.02 + 0.88 * (t / 1.10)
            elif t < 1.65:
                sqz = 0.90
            elif t < 2.75:
                sqz = 0.90 - 1.15 * ((t - 1.65) / 1.10)  # retract cleanly into suck-back
            else:
                sqz = -0.25

            info = env.step(
                hold_level=0.96,
                squeeze_level=sqz,
                arm_xyz=(0.0, 0.0, 0.0),
                update_visuals=False,
            )
            hist["t"].append(info["t"])
            hist["sqz_cmd"].append(sqz)
            hist["indent_mm"].append(info["eff_indent_mm"])
            hist["f_sqz_n"].append(info["f_sqz_n"])
            hist["p_kpa"].append(info["p_kpa"])
            hist["flow_ml_s"].append(info["flow_ml_s"])
            hist["dispensed_ml"].append(info["dispensed_ml"])

        arr = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}
        idx_start = np.where(arr["flow_ml_s"] > 0.03)[0]
        t_start = float(arr["t"][idx_start[0]]) if len(idx_start) > 0 else np.nan
        # Pre-flow initial tactile stiffness dF/d_indent (N/mm) in t in [0.12, 0.42] s (early ramp)
        m_init = (arr["t"] >= 0.12) & (arr["t"] <= 0.42)
        if np.ptp(arr["indent_mm"][m_init]) > 0.15:
            slope_mm = float(np.polyfit(arr["indent_mm"][m_init], arr["f_sqz_n"][m_init], 1)[0])
        else:
            slope_mm = float(np.polyfit(arr["sqz_cmd"][m_init], arr["f_sqz_n"][m_init], 1)[0])
        # Also compute dF/d_cmd (pure proprioceptive-tactile slope directly available on real RH5DG2!)
        slope_cmd = float(np.polyfit(arr["sqz_cmd"][m_init], arr["f_sqz_n"][m_init], 1)[0])

        arr["t_start"] = np.array([t_start])
        arr["k_init_n_per_mm"] = np.array([slope_mm])
        arr["k_init_n_per_cmd"] = np.array([slope_cmd])
        results[name] = arr
        print(
            f"  [Sweep] {name:12s} | t_start={t_start:4.2f}s | pre-flow dF/d_indent={slope_mm:5.2f} N/mm | "
            f"dF/ds={slope_cmd:5.1f} N/u | peak P={arr['p_kpa'].max():5.2f} kPa | "
            f"min P={arr['p_kpa'].min():+5.2f} kPa | peak Q={arr['flow_ml_s'].max():4.2f} mL/s"
        )

    # Part B: Equal-flow freeze-hold test (6.8 s total; smoothly settle at Q=0.40 mL/s by t=1.60 s, then freeze!)
    for fill in (0.80, 0.50, 0.20):
        env = RealRH5DG2ExperimentEnv(fill_ratio=fill, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=fill, viscosity_scale=1.0, grasp_mode="decoupled")
        sqz = 0.10
        hist_t, hist_q, hist_p, hist_f = [], [], [], []
        target_q = 0.40
        for k in range(680):  # 6.8 s
            t = k * dt
            if t < 1.60:
                q_cur = hist_q[-1] if hist_q else 0.0
                err = target_q - q_cur
                # Overdamped monotonic convergence so all 3 bottles reach ~0.40 mL/s smoothly before freeze
                gain = 0.55 + 0.75 * (1.0 - fill)
                sqz = float(np.clip(sqz + gain * err * dt, 0.02, 1.12))
            else:
                # Freeze all 13 RH5DG2 joint targets completely -> pure pneumatic RC tailing!
                pass
            info = env.step(hold_level=0.96, squeeze_level=sqz, arm_xyz=(0.0, 0.0, 0.0), update_visuals=False)
            hist_t.append(info["t"])
            hist_q.append(info["flow_ml_s"])
            hist_p.append(info["p_kpa"])
            hist_f.append(info["f_sqz_n"])

        t_arr = np.array(hist_t)
        q_arr = np.array(hist_q)
        post = (t_arr >= 1.60) & (q_arr > 0.06)
        tail_s = float(t_arr[post][-1] - 1.60) if np.any(post) else 0.0
        extra_vol = float(np.sum(q_arr[t_arr >= 1.60]) * dt)
        results[f"tail_fill{int(fill*100)}"] = {
            "t": t_arr,
            "flow_ml_s": q_arr,
            "p_kpa": np.array(hist_p),
            "f_sqz_n": np.array(hist_f),
            "tail_s": np.array([tail_s]),
            "extra_vol_ml": np.array([extra_vol]),
        }
        print(
            f"  [Freeze Tail] fill={int(fill*100):2d}% | Q(1.6s)={q_arr[159]:.3f} mL/s | "
            f"tail(>0.06)={tail_s:.2f}s | unintended bleed={extra_vol*1000:.0f} uL"
        )

    return results


# ---------------------------------------------------------------------------
# 4. Experiment 3 (Q3): Real RH5DG2 L-Corner Coating Benchmark
# ---------------------------------------------------------------------------

class RH5DG2VisionLagTeleop:
    """Human operator controlling RH5DG2 squeeze subspace WITHOUT haptic feedback (260 ms visual delay)."""

    def __init__(self, target_width_mm: float = 6.5, visual_delay_s: float = 0.26, dt: float = 0.01, seed: int = 42):
        self.target_w = target_width_mm
        self.delay_steps = max(1, int(round(visual_delay_s / dt)))
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.width_buf = [0.0] * self.delay_steps
        self.sqz_cmd = 0.16
        self.sqz_filtered = 0.16
        self.seen_flow = False

    def step(self, true_bead_width_mm: float, is_active: bool, is_approaching_end: bool) -> float:
        self.width_buf.append(float(true_bead_width_mm))
        delayed_w = self.width_buf.pop(0)

        if not is_active:
            target = 0.02
            self.sqz_cmd += (target - self.sqz_cmd) * (3.2 * self.dt)
        else:
            if delayed_w > 0.8:
                self.seen_flow = True
            if not self.seen_flow:
                # Blind over-squeezing while waiting for liquid to visually appear
                self.sqz_cmd += 0.62 * self.dt
            else:
                err = self.target_w - delayed_w
                noise = float(self.rng.normal(0.0, 0.028))
                self.sqz_cmd += (0.068 * err * self.dt) + noise * self.dt
                if is_approaching_end:
                    self.sqz_cmd -= 0.30 * self.dt

        self.sqz_cmd = float(np.clip(self.sqz_cmd, -0.05, 1.05))
        alpha = self.dt / (self.dt + 0.040)
        self.sqz_filtered += alpha * (self.sqz_cmd - self.sqz_filtered)
        return self.sqz_filtered


def run_rh5dg2_exp3_l_corner() -> Tuple[dict, Dict[str, np.ndarray]]:
    """
    Q3 on REAL RH5DG2 × Ø66mm×225mm (500 mL, 35% residual fill, L-corner 70 + R20 + 70 mm):
    Compare 4 strategies & render 3D post-coating snapshots for Vision-Lag Teleop vs Ours!
    """
    print("\n[RH5DG2 Exp 3] Running Q3: L-Corner Coating Benchmark on Real RH5DG2 (35% fill, target 6.5 mm)...")
    dt = 0.01
    target_w = 6.5
    fill_ratio = 0.35
    traj = LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070, v_straight=0.042, v_corner=0.015)

    strategies = ["open_loop", "vision_teleop", "reactive_tactile", "anticipatory_ours"]
    results = {}
    snapshots: Dict[str, np.ndarray] = {}

    for st in strategies:
        env = RealRH5DG2ExperimentEnv(fill_ratio=fill_ratio, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=fill_ratio, viscosity_scale=1.0, grasp_mode="decoupled")
        teleop = RH5DG2VisionLagTeleop(target_width_mm=target_w, visual_delay_s=0.26, dt=dt, seed=42)

        s = 0.0
        t_post = 0.0
        sqz_cmd = 0.14
        integral_err = 0.0
        pre_press_done = False
        render_3d = st in ("vision_teleop", "anticipatory_ours")

        hist = {k: [] for k in [
            "t", "s_mm", "x_mm", "y_mm", "v_mm_s", "sqz_cmd",
            "f_sqz_n", "f_hold_n", "p_kpa", "flow_ml_s",
            "bead_width_mm", "nozzle_drift_mm", "is_active", "pending_drool_ml"
        ]}

        step_idx = 0
        max_steps = 950
        while step_idx < max_steps:
            ps = traj.sample_by_arc(s)
            is_active = s < traj.total_len
            dist_to_end = max(0.0, traj.total_len - s)
            v_cmd = ps.v_nom
            lift_z = 0.0

            if st == "open_loop":
                # Fixed nominal squeeze calibrated for straight segment
                if is_active:
                    sqz_cmd = 0.62
                else:
                    sqz_cmd = max(0.02, sqz_cmd - 0.80 * dt)
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "vision_teleop":
                last_w = hist["bead_width_mm"][-1] if hist["bead_width_mm"] else 0.0
                sqz_cmd = teleop.step(last_w, is_active=is_active, is_approaching_end=(dist_to_end < 0.010))
                if not is_active:
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "reactive_tactile":
                # Well-tuned reactive RH5DG2 tactile force feedback (calibrated for 500 mL force scale,
                # tracks straight lines well, but lacks curvature lookahead and active suck-back!)
                if is_active:
                    q_des = target_flow_for_width(target_w, ps.v_nom)
                    f_des = 28.0 + 38.0 * q_des
                    f_cur = hist["f_sqz_n"][-1] if hist["f_sqz_n"] else 0.0
                    sqz_cmd = float(np.clip(sqz_cmd + 0.024 * (f_des - f_cur) * dt, 0.02, 1.05))
                else:
                    sqz_cmd = max(0.02, sqz_cmd - 1.10 * dt)
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "anticipatory_ours":
                cur_flow = hist["flow_ml_s"][-1] if hist["flow_ml_s"] else 0.0
                cur_p = hist["p_kpa"][-1] if hist["p_kpa"] else 0.0
                cur_fill = env.fluid.fill_ratio

                if not pre_press_done:
                    v_cmd = 0.0
                    sqz_cmd = min(0.95, sqz_cmd + 0.85 * dt)
                    q_init = target_flow_for_width(target_w, traj.v_straight * 0.72)
                    if (step_idx > 12 and (cur_flow >= 0.72 * q_init or cur_p > 3.8)) or step_idx > 120:
                        pre_press_done = True
                elif is_active:
                    tau_lead = 0.16 + 0.30 * (1.0 - cur_fill)
                    ps_ahead = traj.sample_by_arc(s + ps.v_nom * tau_lead)
                    s_cutoff = 0.009 + 0.010 * (1.0 - cur_fill)
                    if dist_to_end < s_cutoff:
                        sqz_cmd = max(-0.55, sqz_cmd - 3.2 * dt)
                        if cur_flow > 0.04:
                            v_cmd = float(np.clip(cur_flow / (1.40 * target_w), 0.016, 0.058))
                        else:
                            v_cmd = ps.v_nom
                    else:
                        q_des_ahead = target_flow_for_width(target_w, ps_ahead.v_nom)
                        err_q = q_des_ahead - cur_flow
                        integral_err = float(np.clip(integral_err + err_q * dt, -0.45, 0.45))
                        comp_gain = 1.05 + 1.65 * (1.0 - cur_fill)
                        sqz_cmd = float(np.clip(
                            sqz_cmd + comp_gain * (1.45 * err_q + 0.65 * integral_err) * dt,
                            -0.10, 1.08,
                        ))
                        if cur_flow > 0.04:
                            v_match = cur_flow / (1.40 * target_w)
                            v_max = ps.v_nom * 1.55 if ps.curvature > 1.0 else 0.062
                            v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * v_match, 0.010, v_max))
                else:
                    # Active negative-pressure suck-back while Ring+Pinky keep bottle rock-steady!
                    sqz_cmd = max(-0.60, sqz_cmd - 3.6 * dt)
                    lift_z = 0.022 * min(1.0, max(0.0, (t_post - 0.20) / 0.55))

            wipe_n = 1.15 if (is_active and v_cmd > 0.002) else 0.0
            # Compensate initial post-grasp nozzle registration offset so nozzle starts right on L-guide (0, 0)
            reg_xy = env.settled_nozzle_offset_xyz[:2]
            cmd_x = float(ps.xy[0] - reg_xy[0])
            cmd_y = float(ps.xy[1] - reg_xy[1])
            info = env.step(
                hold_level=0.96,
                squeeze_level=sqz_cmd,
                arm_xyz=(cmd_x, cmd_y, lift_z),
                wiping_dir_xy=(float(ps.tangent[0]), float(ps.tangent[1])),
                wiping_force_n=wipe_n,
                arm_speed_m_s=v_cmd,
                update_visuals=render_3d,
            )

            hist["t"].append(info["t"])
            hist["s_mm"].append(s * 1000.0)
            hist["x_mm"].append(float(info["nozzle_pos"][0] * 1000.0))
            hist["y_mm"].append(float(info["nozzle_pos"][1] * 1000.0))
            hist["v_mm_s"].append(v_cmd * 1000.0)
            hist["sqz_cmd"].append(sqz_cmd)
            hist["f_sqz_n"].append(info["f_sqz_n"])
            hist["f_hold_n"].append(info["f_hold_n"])
            hist["p_kpa"].append(info["p_kpa"])
            hist["flow_ml_s"].append(info["flow_ml_s"])
            hist["bead_width_mm"].append(info["bead_width_mm"])
            hist["nozzle_drift_mm"].append(info["nozzle_drift_mm"])
            hist["is_active"].append(1.0 if is_active else 0.0)
            hist["pending_drool_ml"].append(info["pending_drool_ml"])

            if is_active:
                s += v_cmd * dt
            else:
                t_post += dt
                if t_post >= 0.80:
                    break
            step_idx += 1

        if render_3d:
            renderer = mujoco.Renderer(env.model, height=480, width=600)
            renderer.update_scene(env.data, camera="cam_iso")
            snapshots[st] = renderer.render().copy()
            renderer.close()

        arr = {k: np.array(v, dtype=np.float64) for k, v in hist.items()}
        active_mask = (arr["is_active"] > 0.5) & (arr["v_mm_s"] > 1.0)
        w_act = arr["bead_width_mm"][active_mask]
        s_act = arr["s_mm"][active_mask]
        mae_mm = float(np.mean(np.abs(w_act - target_w)))
        cv_pct = float(100.0 * np.std(w_act) / max(0.1, np.mean(w_act)))
        corner_mask = (s_act >= 62.0) & (s_act <= 108.0)
        corner_over = float(100.0 * max(0.0, np.max(w_act[corner_mask]) - target_w) / target_w) if np.any(corner_mask) else 0.0
        pass_rate = float(100.0 * np.mean(np.abs(w_act - target_w) <= 0.20 * target_w))
        post_mask = arr["is_active"] < 0.5
        end_drool_ul = float(
            (np.sum(arr["flow_ml_s"][post_mask]) * dt + arr["pending_drool_ml"][-1]) * 1000.0
        )
        arr["metrics"] = np.array([mae_mm, cv_pct, corner_over, pass_rate, end_drool_ul])
        results[st] = arr
        print(
            f"  {st:18s} | MAE={mae_mm:4.2f} mm | CV={cv_pct:4.1f}% | "
            f"corner over={corner_over:5.1f}% | ±20% pass={pass_rate:5.1f}% | end drool={end_drool_ul:5.1f} uL"
        )

    return results, snapshots


# ---------------------------------------------------------------------------
# 5. Save All Data & Render 3D Comparison Strips
# ---------------------------------------------------------------------------

def save_exp1_3d_strip(snapshots: Dict[str, np.ndarray]):
    """Save 3-panel real RH5DG2 3D comparison image for Experiment 1 (Q1)."""
    if len(snapshots) < 3:
        return
    cw, ch = 520, 440
    canvas = Image.new("RGB", (cw * 3 + 24, ch + 74), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 12),
        "实验一 3D 实拍对比（真实 RH5DG2 × Ø66mm×225mm 软瓶，t = 2.95 s 终点负压回吸瞬间）",
        fill=(20, 30, 45),
        font=_load_cjk_font(20),
    )
    titles = [
        ("belly_only", "(a) 仅瓶腹捏持（无瓶托夹爪等效）：卸力滑脱", (197, 48, 48)),
        ("synergy", "(b) 全指单协同同步捏合：回吸松手滑移", (180, 120, 15)),
        ("decoupled", "(c) RH5DG2 持—挤解耦（Ours）：小指无名指锁紧防滑", (15, 139, 141)),
    ]
    for idx, (mode, title, col) in enumerate(titles):
        im = Image.fromarray(snapshots[mode]).resize((cw, ch - 32), Image.Resampling.LANCZOS)
        x0 = 8 + idx * (cw + 4)
        y0 = 56
        canvas.paste(im, (x0, y0 + 32))
        draw.rectangle([x0, y0, x0 + cw, y0 + 32], fill=(242, 246, 250))
        draw.text((x0 + 8, y0 + 6), title, fill=col, font=_load_cjk_font(15))
    out = RESULTS_DIR / "fig_rh5dg2_exp1_3d_compare.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def save_exp3_3d_strip(snapshots: Dict[str, np.ndarray]):
    """Save 2-panel real RH5DG2 3D L-corner coating comparison for Experiment 3 (Q3)."""
    if not ("vision_teleop" in snapshots and "anticipatory_ours" in snapshots):
        return
    cw, ch = 580, 464
    canvas = Image.new("RGB", (cw * 2 + 20, ch + 74), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 12),
        "实验三 3D 成品对比（真实 RH5DG2 × Ø66mm×225mm 软瓶，35% 余量 L 型圆角涂布）",
        fill=(20, 30, 45),
        font=_load_cjk_font(20),
    )
    items = [
        ("vision_teleop", "(a) 无力反馈视觉滞后遥操作 (260 ms)：起头滞后 + 圆角堆料 + 终点残滴", (197, 48, 48)),
        ("anticipatory_ours", "(b) 前瞻调压 + 臂速协同 + 终点主动回吸 (Ours)：线宽均匀 + 零尾滴", (15, 139, 141)),
    ]
    for idx, (st, title, col) in enumerate(items):
        im = Image.fromarray(snapshots[st]).resize((cw, ch - 32), Image.Resampling.LANCZOS)
        x0 = 8 + idx * (cw + 4)
        y0 = 56
        canvas.paste(im, (x0, y0 + 32))
        draw.rectangle([x0, y0, x0 + cw, y0 + 32], fill=(242, 246, 250))
        draw.text((x0 + 8, y0 + 6), title, fill=col, font=_load_cjk_font(15))
    out = RESULTS_DIR / "fig_rh5dg2_exp3_3d_compare.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def flatten_dict(prefix: str, d: dict, out: dict):
    for k, v in d.items():
        key = f"{prefix}__{k}" if prefix else k
        if isinstance(v, dict):
            flatten_dict(key, v, out)
        else:
            out[key] = np.asarray(v)


# ---------------------------------------------------------------------------
# 6. Interactive 3D Real-Time Viewer for All 3 Experiments
# ---------------------------------------------------------------------------

def _wait_pause(viewer, duration_s: float):
    t_end = time.perf_counter() + duration_s
    while time.perf_counter() < t_end and viewer.is_running():
        viewer.sync()
        time.sleep(0.02)


def _play_exp1_live(env: RealRH5DG2ExperimentEnv, viewer, cases: List[str], speed: float):
    dt = env.control_dt
    labels = {
        "belly_only": "仅瓶腹捏持（无瓶托平行夹爪等效：小指/无名指张开）",
        "synergy": "RH5DG2 全指单协同同步捏合（五指同比例开合）",
        "decoupled": "RH5DG2 持—挤正交解耦（Ours：小指+无名指锁瓶肩，拇/食/中指挤压回吸）",
    }
    env.set_wall_stiffness_scale(1.0)
    for mode in cases:
        if not viewer.is_running():
            return
        print(f"\n>>> [实验一 · Q1 持-挤解耦] 当前工况: {mode} — {labels.get(mode, mode)}")
        env.reset(fill_ratio=0.50, viscosity_scale=1.0, grasp_mode=mode)
        viewer.sync()
        _wait_pause(viewer, 0.5)

        for k in range(320):
            if not viewer.is_running():
                return
            t0 = time.perf_counter()
            t = k * dt
            lift_z = 0.020 * min(1.0, t / 0.35)
            if t < 1.25:
                wx, wy, dir_xy = 0.036 * max(0.0, t - 0.15), 0.0, (1.0, 0.0)
            elif t < 1.95:
                u = (t - 1.25) / 0.70
                ang = 0.5 * np.pi * u
                wx = 0.0396 + 0.016 * np.sin(ang)
                wy = 0.016 * (1.0 - np.cos(ang))
                dir_xy = (float(np.cos(ang)), float(np.sin(ang)))
            else:
                wx, wy, dir_xy = 0.0556, 0.016 + 0.032 * min(0.85, t - 1.95), (0.0, 1.0)

            if t < 0.25:
                sqz, phase = 0.15 + (0.72 - 0.15) * (t / 0.25), "建压起流"
            elif t < 1.15:
                sqz, phase = 0.72, "直线稳态挤出"
            elif t < 1.45:
                sqz, phase = 0.72 + (-0.18 - 0.72) * ((t - 1.15) / 0.30), "进弯大幅卸力"
            elif t < 1.85:
                sqz, phase = -0.18, "过弯卸力区"
            elif t < 2.10:
                sqz, phase = -0.18 + (0.68 - (-0.18)) * ((t - 1.85) / 0.25), "出弯恢复加压"
            elif t < 2.45:
                sqz, phase = 0.68, "二段稳态挤出"
            else:
                sqz, phase = 0.68 + (-0.60 - 0.68) * min(1.0, (t - 2.45) / 0.22), "终点负压回吸"

            if mode == "belly_only":
                hold = -0.80
            elif mode == "synergy":
                ratio = (sqz - (-0.60)) / (0.72 - (-0.60))
                hold = -0.55 + 1.51 * ratio
            else:
                hold = 0.96

            wipe_n = 1.45 if (0.30 <= t <= 2.85) else 0.0
            info = env.step(hold, sqz, (wx, wy, lift_z), dir_xy, wipe_n, 0.036, update_visuals=True)
            viewer.sync()
            if k % 10 == 0:
                print(
                    f"\r  t={t:4.2f}s [{phase:6s}] | 持握={info['f_hold_n']:5.1f}N | 挤压={info['f_sqz_n']:5.1f}N | "
                    f"ΔP={info['p_kpa']:+5.2f}kPa | Q={info['flow_ml_s']:.2f}mL/s | "
                    f"漂移={info['nozzle_drift_mm']:5.1f}mm | 倾角={info['rel_tilt_deg']:4.1f}°   ",
                    end="", flush=True,
                )
            elapsed = time.perf_counter() - t0
            target_dt = dt / max(0.1, speed)
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
        print()
        _wait_pause(viewer, 1.3)


def _play_exp2_live(env: RealRH5DG2ExperimentEnv, viewer, cases: List[str], speed: float):
    dt = env.control_dt
    sweep_map = {
        "fill80_v10": ("80% 满瓶等三角波扫描 (低气容, 起流快/易爆浆)", 0.80, 1.0, 1.0),
        "fill50_v10": ("50% 半瓶等三角波扫描 (中气容)", 0.50, 1.0, 1.0),
        "fill20_v10": ("20% 残瓶等三角波扫描 (高气容, 起流死区长)", 0.20, 1.0, 1.0),
        "fill50_v16": ("50% 高粘 1.6× 等三角波扫描", 0.50, 1.6, 1.0),
        "fill50_soft": ("50% 软壁 0.72× 等三角波扫描", 0.50, 1.0, 0.72),
    }
    tail_map = {
        "tail_80": ("80% 满瓶冻结 13 关节空气弹簧拖尾", 0.80),
        "tail_50": ("50% 半瓶冻结 13 关节空气弹簧拖尾", 0.50),
        "tail_20": ("20% 残瓶冻结 13 关节空气弹簧拖尾 (400 mL 气腔持久溢料)", 0.20),
    }

    for cname in cases:
        if not viewer.is_running():
            return
        if cname in sweep_map:
            desc, fill, visc, k_wall = sweep_map[cname]
            print(f"\n>>> [实验二 · Q2 气液迟滞] 当前工况: {cname} — {desc}")
            env.set_wall_stiffness_scale(k_wall)
            env.reset(fill_ratio=fill, viscosity_scale=visc, grasp_mode="decoupled")
            viewer.sync()
            _wait_pause(viewer, 0.45)

            for k in range(320):
                if not viewer.is_running():
                    return
                t0 = time.perf_counter()
                t = k * dt
                if t < 1.10:
                    sqz, phase = 0.02 + 0.88 * (t / 1.10), "线性加压"
                elif t < 1.65:
                    sqz, phase = 0.90, "保压静止"
                elif t < 2.75:
                    sqz, phase = 0.90 - 1.15 * ((t - 1.65) / 1.10), "线性卸压回吸"
                else:
                    sqz, phase = -0.25, "回吸结束"
                info = env.step(0.96, sqz, (0.0, 0.0, 0.008), arm_speed_m_s=0.025, update_visuals=True)
                viewer.sync()
                if k % 10 == 0:
                    print(
                        f"\r  t={t:4.2f}s [{phase:6s}] | s={sqz:+5.2f} | 挤压触觉={info['f_sqz_n']:5.1f}N | "
                        f"ΔP={info['p_kpa']:+5.2f}kPa | Q={info['flow_ml_s']:.2f}mL/s | 累计出液={info['dispensed_ml']:.2f}mL   ",
                        end="", flush=True,
                    )
                elapsed = time.perf_counter() - t0
                target_dt = dt / max(0.1, speed)
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
            print()
            _wait_pause(viewer, 1.0)

        elif cname in tail_map:
            desc, fill = tail_map[cname]
            print(f"\n>>> [实验二 · Q2 冻结拖尾] 当前工况: {cname} — {desc}")
            env.set_wall_stiffness_scale(1.0)
            env.reset(fill_ratio=fill, viscosity_scale=1.0, grasp_mode="decoupled")
            viewer.sync()
            _wait_pause(viewer, 0.45)
            sqz = 0.10
            q_cur = 0.0
            bleed_ul = 0.0
            for k in range(520):  # 5.2 s live view
                if not viewer.is_running():
                    return
                t0 = time.perf_counter()
                t = k * dt
                if t < 1.60:
                    gain = 0.55 + 0.75 * (1.0 - fill)
                    sqz = float(np.clip(sqz + gain * (0.40 - q_cur) * dt, 0.02, 1.12))
                    phase = "调至等初流"
                else:
                    phase = "13关节已冻结!"
                info = env.step(0.96, sqz, (0.0, 0.0, 0.008), arm_speed_m_s=0.025, update_visuals=True)
                q_cur = info["flow_ml_s"]
                if t >= 1.60:
                    bleed_ul += q_cur * dt * 1000.0
                viewer.sync()
                if k % 10 == 0:
                    print(
                        f"\r  t={t:4.2f}s [{phase:7s}] | ΔP={info['p_kpa']:+5.2f}kPa | "
                        f"Q={q_cur:.3f}mL/s | 冻结后被动溢料={bleed_ul:6.0f}uL   ",
                        end="", flush=True,
                    )
                elapsed = time.perf_counter() - t0
                target_dt = dt / max(0.1, speed)
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
            print()
            _wait_pause(viewer, 1.0)


def _play_exp3_live(env: RealRH5DG2ExperimentEnv, viewer, cases: List[str], speed: float):
    dt = env.control_dt
    target_w = 6.5
    fill_ratio = 0.35
    traj = LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070, v_straight=0.042, v_corner=0.015)
    labels = {
        "open_loop": "开环恒定挤压（圆角必然严重堆料）",
        "vision_teleop": "无力反馈视觉滞后遥操作 (260 ms：起头盲捏滞后 + 过弯堆料振荡)",
        "reactive_tactile": "纯反应式触觉闭环（无曲率前瞻）",
        "anticipatory_ours": "前瞻调压 + 臂速匹配 + 终点主动负压回吸 (Ours)",
    }
    env.set_wall_stiffness_scale(1.0)

    for st in cases:
        if not viewer.is_running():
            return
        print(f"\n>>> [实验三 · Q3 L型圆角涂布] 当前策略: {st} — {labels.get(st, st)}")
        env.reset(fill_ratio=fill_ratio, viscosity_scale=1.0, grasp_mode="decoupled")
        teleop = RH5DG2VisionLagTeleop(target_width_mm=target_w, visual_delay_s=0.26, dt=dt, seed=42)
        viewer.sync()
        _wait_pause(viewer, 0.45)

        s = 0.0
        t_post = 0.0
        sqz_cmd = 0.14
        integral_err = 0.0
        pre_press_done = False
        last_w, last_f, last_q, last_p = 0.0, 0.0, 0.0, 0.0
        step_idx = 0

        while step_idx < 950 and viewer.is_running():
            t0 = time.perf_counter()
            ps = traj.sample_by_arc(s)
            is_active = s < traj.total_len
            dist_to_end = max(0.0, traj.total_len - s)
            v_cmd = ps.v_nom
            lift_z = 0.0

            if st == "open_loop":
                sqz_cmd = 0.62 if is_active else max(0.02, sqz_cmd - 0.80 * dt)
                if not is_active:
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))
            elif st == "vision_teleop":
                sqz_cmd = teleop.step(last_w, is_active=is_active, is_approaching_end=(dist_to_end < 0.010))
                if not is_active:
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))
            elif st == "reactive_tactile":
                if is_active:
                    q_des = target_flow_for_width(target_w, ps.v_nom)
                    f_des = 28.0 + 38.0 * q_des
                    sqz_cmd = float(np.clip(sqz_cmd + 0.024 * (f_des - last_f) * dt, 0.02, 1.05))
                else:
                    sqz_cmd = max(0.02, sqz_cmd - 1.10 * dt)
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))
            elif st == "anticipatory_ours":
                cur_fill = env.fluid.fill_ratio
                if not pre_press_done:
                    v_cmd = 0.0
                    sqz_cmd = min(0.95, sqz_cmd + 0.85 * dt)
                    q_init = target_flow_for_width(target_w, traj.v_straight * 0.72)
                    if (step_idx > 12 and (last_q >= 0.72 * q_init or last_p > 3.8)) or step_idx > 120:
                        pre_press_done = True
                elif is_active:
                    tau_lead = 0.16 + 0.30 * (1.0 - cur_fill)
                    ps_ahead = traj.sample_by_arc(s + ps.v_nom * tau_lead)
                    s_cutoff = 0.009 + 0.010 * (1.0 - cur_fill)
                    if dist_to_end < s_cutoff:
                        sqz_cmd = max(-0.55, sqz_cmd - 3.2 * dt)
                        v_cmd = float(np.clip(last_q / (1.40 * target_w), 0.016, 0.058)) if last_q > 0.04 else ps.v_nom
                    else:
                        q_des_ahead = target_flow_for_width(target_w, ps_ahead.v_nom)
                        err_q = q_des_ahead - last_q
                        integral_err = float(np.clip(integral_err + err_q * dt, -0.45, 0.45))
                        comp_gain = 1.05 + 1.65 * (1.0 - cur_fill)
                        sqz_cmd = float(np.clip(sqz_cmd + comp_gain * (1.45 * err_q + 0.65 * integral_err) * dt, -0.10, 1.08))
                        if last_q > 0.04:
                            v_match = last_q / (1.40 * target_w)
                            v_max = ps.v_nom * 1.55 if ps.curvature > 1.0 else 0.062
                            v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * v_match, 0.010, v_max))
                else:
                    sqz_cmd = max(-0.60, sqz_cmd - 3.6 * dt)
                    lift_z = 0.022 * min(1.0, max(0.0, (t_post - 0.20) / 0.55))

            wipe_n = 1.15 if (is_active and v_cmd > 0.002) else 0.0
            reg_xy = env.settled_nozzle_offset_xyz[:2]
            info = env.step(
                0.96, sqz_cmd,
                (float(ps.xy[0] - reg_xy[0]), float(ps.xy[1] - reg_xy[1]), lift_z),
                (float(ps.tangent[0]), float(ps.tangent[1])),
                wipe_n, v_cmd, update_visuals=True,
            )
            last_w, last_f, last_q, last_p = info["bead_width_mm"], info["f_sqz_n"], info["flow_ml_s"], info["p_kpa"]
            viewer.sync()

            if step_idx % 10 == 0:
                zone = "终点回吸/抬瓶" if not is_active else ("90°圆角段" if ps.curvature > 1.0 else "直线涂布段")
                print(
                    f"\r  s={s*1000:5.1f}mm [{zone:7s}] | 线宽 w={last_w:4.1f}mm (目标6.5) | "
                    f"ΔP={last_p:+5.2f}kPa | Q={last_q:.2f}mL/s | v={v_cmd*1000:4.1f}mm/s   ",
                    end="", flush=True,
                )

            if is_active:
                s += v_cmd * dt
            else:
                t_post += dt
                if t_post >= 0.80:
                    break
            step_idx += 1

            elapsed = time.perf_counter() - t0
            target_dt = dt / max(0.1, speed)
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
        print()
        _wait_pause(viewer, 1.4)


def run_interactive_viewer(exp: str, case: str | None, speed: float, loop: bool):
    from mujoco import viewer as mj_viewer

    env = RealRH5DG2ExperimentEnv(fill_ratio=0.50, viscosity_scale=1.0, control_dt=0.01)
    env.reset(fill_ratio=0.50, grasp_mode="decoupled")

    exp1_all = ["belly_only", "synergy", "decoupled"]
    exp2_all = ["fill80_v10", "fill50_v10", "fill20_v10", "tail_80", "tail_20"]
    exp3_all = ["open_loop", "vision_teleop", "reactive_tactile", "anticipatory_ours"]

    print("=" * 78)
    print(f"[Viewer] 真实 RH5DG2 × Ø66mm×225mm (500 mL) 实时 3D 实验查看器 | exp={exp} | speed={speed}x")
    print("         鼠标左键旋转、右键平移、滚轮缩放；空格键暂停/继续；关闭窗口退出。")
    print("=" * 78)

    with mj_viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.lookat[:] = [0.035, 0.025, 0.115]
        viewer.cam.distance = 0.50
        viewer.cam.azimuth = 128
        viewer.cam.elevation = -22

        while viewer.is_running():
            if exp in ("1", "all"):
                c1 = [case] if (case and case in exp1_all) else exp1_all
                _play_exp1_live(env, viewer, c1, speed)
            if exp in ("2", "all") and viewer.is_running():
                all_e2 = ["fill80_v10", "fill50_v10", "fill20_v10", "fill50_v16", "fill50_soft", "tail_80", "tail_50", "tail_20"]
                c2 = [case] if (case and case in all_e2) else exp2_all
                _play_exp2_live(env, viewer, c2, speed)
            if exp in ("3", "all") and viewer.is_running():
                c3 = [case] if (case and case in exp3_all) else exp3_all
                _play_exp3_live(env, viewer, c3, speed)
            if not loop:
                break
            _wait_pause(viewer, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Real RH5DG2 × Ø66mm×225mm Soft Bottle: 3 Experiments (Batch & Live 3D Viewer)")
    parser.add_argument("--view", action="store_true", help="Launch live interactive 3D MuJoCo viewer")
    parser.add_argument("--exp", choices=["1", "2", "3", "all"], default="all", help="Which experiment(s) to view in --view mode")
    parser.add_argument("--case", type=str, default=None, help="Optional single case name (e.g. decoupled, belly_only, fill80_v10, vision_teleop, anticipatory_ours)")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier in --view mode (e.g. 0.5 for slow-motion)")
    parser.add_argument("--no-loop", action="store_true", help="Exit after playing the selected experiment(s) once in --view mode")
    args = parser.parse_args()

    if args.view:
        run_interactive_viewer(exp=args.exp, case=args.case, speed=args.speed, loop=not args.no_loop)
        return

    t0 = time.time()
    exp1, snap1 = run_rh5dg2_exp1_decoupling()
    save_exp1_3d_strip(snap1)

    exp2 = run_rh5dg2_exp2_hysteresis()

    exp3, snap3 = run_rh5dg2_exp3_l_corner()
    save_exp3_3d_strip(snap3)

    packed = {}
    flatten_dict("exp1", exp1, packed)
    flatten_dict("exp2", exp2, packed)
    flatten_dict("exp3", exp3, packed)
    out_npz = RESULTS_DIR / "rh5dg2_exp_data.npz"
    np.savez_compressed(out_npz, **packed)
    print(f"\n[Done] All 3 real RH5DG2 experiments completed in {time.time() - t0:.1f}s -> {out_npz}")


if __name__ == "__main__":
    main()
