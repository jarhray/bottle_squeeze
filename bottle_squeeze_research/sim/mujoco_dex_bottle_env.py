"""
MuJoCo Rigid-Soft Contact + Lumped Fluid-Air Hybrid Environment
for Single-Handed Dexterous Bottle Squeezing & Coating.

Models an RH5DG2-inspired multi-fingered hand holding an inverted thin-walled
cylindrical squeeze bottle (6-DoF freejoint) with:
- Rigid high-stiffness upper base ring & lower shoulder/nozzle cone
- Radially deformable spring-damped belly panels coupled to LumpedFluidBottle
- True contact-frame 3D tactile sensing (normal + tangential forces, matching RH5DG2 TouchState)
- Optional nozzle/felt-tip surface wiping reaction force & torque
- 2D workpiece bead width deposition tracking
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco

from .fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle


def build_mjcf_xml(
    wall_stiffness_scale: float = 1.0,
    bottle_mass_kg: float = 0.095,
    grasp_mode: str = "decoupled",
) -> str:
    """Build MuJoCo XML for the hand + segmented rigid-soft bottle + workpiece scene."""
    k_wall = 200.0 * wall_stiffness_scale
    c_wall = 15.0 * np.sqrt(wall_stiffness_scale)
    # Distribute mass realistically between rigid bottle frame and 4 lightweight panels
    panel_mass = 0.003
    core_mass = max(0.025, bottle_mass_kg - 4.0 * panel_mass)
    sup_contype = "0" if grasp_mode == "gripper" else "1"
    sup_alpha = "0.0" if grasp_mode == "gripper" else "1.0"

    xml = f"""
<mujoco model="dex_bottle_squeeze">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80" solver="Newton"/>

  <visual>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.32 0.32 0.32" specular="0.25 0.25 0.25"/>
    <rgba haze="0.96 0.97 0.99 1"/>
    <global offwidth="1280" offheight="960"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" width="256" height="256"
             rgb1="0.96 0.97 0.99" rgb2="0.84 0.88 0.94"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89"/>
    <material name="grid_mat" texture="grid_tex" texrepeat="16 16" reflectance="0.06"/>
    <material name="plate_mat" rgba="0.95 0.96 0.97 1" specular="0.15" shininess="0.25"/>
    <material name="guide_mat" rgba="0.20 0.45 0.78 0.95"/>
    <material name="palm_mat" rgba="0.20 0.24 0.30 1"/>
    <material name="support_mat" rgba="0.08 0.62 0.56 {sup_alpha}"/>
    <material name="squeeze_mat" rgba="0.92 0.42 0.12 1"/>
    <material name="bottle_stiff_mat" rgba="0.82 0.86 0.91 0.98"/>
    <material name="bottle_belly_mat" rgba="0.22 0.56 0.88 0.88"/>
    <material name="nozzle_mat" rgba="0.14 0.30 0.54 1"/>
  </asset>

  <default>
    <geom condim="3" friction="1.15 0.015 0.002" solref="0.0025 1.0" solimp="0.95 0.99 0.0005"/>
  </default>

  <worldbody>
    <light pos="0.25 -0.35 0.55" dir="-0.35 0.5 -0.8" directional="true" diffuse="0.75 0.75 0.75"/>
    <light pos="-0.25 0.30 0.45" dir="0.35 -0.4 -0.8" directional="true" diffuse="0.38 0.38 0.38"/>

    <camera name="iso_cam" pos="0.21 -0.23 0.21" xyaxes="0.74 0.67 0.0 -0.32 0.35 0.88"/>
    <camera name="side_cam" pos="0.03 -0.28 0.115" xyaxes="1 0 0 0 0.14 0.99"/>

    <!-- Worktable & L-shaped workpiece test plate -->
    <geom name="floor" type="plane" pos="0 0 -0.01" size="1.2 1.2 0.01" material="grid_mat" contype="0" conaffinity="0"/>
    <geom name="workpiece_plate" type="box" pos="0.045 0.045 -0.004" size="0.105 0.105 0.004"
          material="plate_mat" contype="0" conaffinity="0"/>
    <!-- Visual L-path target strip (60 mm + R15 corner + 60 mm) -->
    <geom name="guide_seg1" type="box" pos="0.030 0.000 0.0006" size="0.030 0.0032 0.0005"
          material="guide_mat" contype="0" conaffinity="0"/>
    <geom name="guide_arc1" type="capsule" fromto="0.060 0.000 0.0006 0.0706 0.0044 0.0006" size="0.0030"
          material="guide_mat" contype="0" conaffinity="0"/>
    <geom name="guide_arc2" type="capsule" fromto="0.0706 0.0044 0.0006 0.075 0.015 0.0006" size="0.0030"
          material="guide_mat" contype="0" conaffinity="0"/>
    <geom name="guide_seg2" type="box" pos="0.075 0.045 0.0006" size="0.0032 0.030 0.0005"
          material="guide_mat" contype="0" conaffinity="0"/>

    <!-- Wrist / Arm Carriage + RH5DG2 Functional Hand -->
    <body name="hand_base" pos="0 0 0.095">
      <joint name="wrist_x" type="slide" axis="1 0 0" range="-0.2 0.3" damping="25"/>
      <joint name="wrist_y" type="slide" axis="0 1 0" range="-0.2 0.3" damping="25"/>
      <joint name="wrist_z" type="slide" axis="0 0 1" range="-0.08 0.15" damping="25"/>

      <!-- Hand chassis / palm frame mounted on -X side (wrist behind bottle) -->
      <geom name="palm_chassis" type="box" pos="-0.034 0 0.002" size="0.008 0.028 0.048"
            material="palm_mat" contype="0" conaffinity="0" mass="0.25"/>

      <!-- Passive palm contact pad backing stiff upper/lower collars on -X side -->
      <body name="palm_pad_body" pos="-0.0255 0 0">
        <joint name="palm_slide" type="slide" axis="1 0 0" range="-0.025 0.010" damping="12"/>
        <geom name="palm_upper_pad" type="box" pos="0 0 0.035" size="0.0035 0.016 0.009"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.02"/>
        <geom name="palm_lower_pad" type="box" pos="0 0 -0.035" size="0.0035 0.016 0.009"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.02"/>
      </body>

      <!-- SUPPORT FINGER 1: Upper collar (bottle base in inverted pose) opposing palm on +X -->
      <body name="sup_upper_body" pos="0.028 0 0.035">
        <joint name="sup_upper_slide" type="slide" axis="-1 0 0" range="-0.025 0.014" damping="12"/>
        <geom name="sup_upper_pad" type="box" pos="0 0 0" size="0.004 0.014 0.0085"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.018"/>
        <geom name="sup_upper_link" type="capsule" fromto="0.004 0 0 -0.025 0.026 0" size="0.0045"
              material="support_mat" contype="0" conaffinity="0" mass="0.005"/>
      </body>

      <!-- SUPPORT FINGER 2: Lower stiff shoulder collar opposing palm on +X -->
      <body name="sup_lower_body" pos="0.028 0 -0.035">
        <joint name="sup_lower_slide" type="slide" axis="-1 0 0" range="-0.025 0.014" damping="12"/>
        <geom name="sup_lower_pad" type="box" pos="0 0 0" size="0.004 0.014 0.0085"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.018"/>
        <geom name="sup_lower_link" type="capsule" fromto="0.004 0 0 -0.025 -0.026 0" size="0.0045"
              material="support_mat" contype="0" conaffinity="0" mass="0.005"/>
      </body>

      <!-- SUPPORT LATERAL STABILIZERS: Upper collar +/-Y light caging (pinky/ring lateral wrap) -->
      <body name="sup_lat_py_body" pos="0 0.028 0.035">
        <joint name="sup_lat_py_slide" type="slide" axis="0 -1 0" range="-0.025 0.012" damping="12"/>
        <geom name="sup_lat_py_pad" type="box" pos="0 0 0" size="0.010 0.0038 0.008"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.012"/>
      </body>
      <body name="sup_lat_ny_body" pos="0 -0.028 0.035">
        <joint name="sup_lat_ny_slide" type="slide" axis="0 1 0" range="-0.025 0.012" damping="12"/>
        <geom name="sup_lat_ny_pad" type="box" pos="0 0 0" size="0.010 0.0038 0.008"
              material="support_mat" contype="{sup_contype}" conaffinity="{sup_contype}" mass="0.012"/>
      </body>

      <!-- SQUEEZE FINGER 1 (Thumb pad): +Y side acting directly on compliant belly panel_py -->
      <body name="sqz_py_body" pos="0 0.028 0.0">
        <joint name="sqz_py_slide" type="slide" axis="0 -1 0" range="-0.018 0.018" damping="10"/>
        <geom name="sqz_py_pad" type="box" pos="0 0 0" size="0.011 0.0042 0.017"
              material="squeeze_mat" mass="0.02"/>
        <geom name="sqz_py_link" type="capsule" fromto="0 0.004 0 -0.030 0.016 0.008" size="0.005"
              material="squeeze_mat" contype="0" conaffinity="0" mass="0.006"/>
      </body>

      <!-- SQUEEZE FINGER 2 (Index+Middle opposing pad): -Y side acting on compliant belly panel_ny -->
      <body name="sqz_ny_body" pos="0 -0.028 0.0">
        <joint name="sqz_ny_slide" type="slide" axis="0 1 0" range="-0.018 0.018" damping="10"/>
        <geom name="sqz_ny_pad" type="box" pos="0 0 0" size="0.011 0.0042 0.017"
              material="squeeze_mat" mass="0.02"/>
        <geom name="sqz_ny_link" type="capsule" fromto="0 -0.004 0 -0.030 -0.016 0.008" size="0.005"
              material="squeeze_mat" contype="0" conaffinity="0" mass="0.006"/>
      </body>
    </body>

    <!-- SEGMENTED RIGID-SOFT INVERTED SQUEEZE BOTTLE (6-DoF Free Body) -->
    <body name="bottle_root" pos="0 0 0.095">
      <freejoint name="bottle_free"/>
      <inertial pos="0 0 -0.004" mass="{core_mass:.5f}" diaginertia="8.5e-5 8.5e-5 3.2e-5"/>

      <!-- Stiff Upper Base Ring (high radial stiffness: Delta V ~ 0) -->
      <geom name="bottle_upper_stiff" type="cylinder" pos="0 0 0.035" size="0.023 0.012"
            material="bottle_stiff_mat"/>

      <!-- Stiff Lower Shoulder Ring (high radial stiffness: Delta V ~ 0) -->
      <geom name="bottle_lower_stiff" type="cylinder" pos="0 0 -0.035" size="0.023 0.012"
            material="bottle_stiff_mat"/>

      <!-- Internal structural core visual (does not collide with belly pads) -->
      <geom name="bottle_inner_core" type="cylinder" pos="0 0 0" size="0.011 0.024"
            rgba="0.15 0.45 0.78 0.35" contype="0" conaffinity="0"/>

      <!-- Conical Taper & Nozzle Tip pointing downward -->
      <geom name="bottle_cap_collar" type="cylinder" pos="0 0 -0.054" size="0.014 0.007"
            material="nozzle_mat" contype="0" conaffinity="0"/>
      <geom name="bottle_nozzle_cone" type="capsule" fromto="0 0 -0.060 0 0 -0.084" size="0.0042"
            material="nozzle_mat" contype="0" conaffinity="0"/>
      <site name="nozzle_tip" pos="0 0 -0.088" size="0.0025" rgba="0.95 0.2 0.2 1"/>

      <!-- Deformable Belly Panel +Y (slides inward along -Y) -->
      <body name="belly_py" pos="0 0.0205 0">
        <joint name="belly_py_joint" type="slide" axis="0 -1 0" range="0 0.0105"
               stiffness="{k_wall:.2f}" damping="{c_wall:.2f}"/>
        <geom name="belly_py_geom" type="box" pos="0 0 0" size="0.013 0.0028 0.021"
              material="bottle_belly_mat" mass="{panel_mass:.5f}"/>
      </body>

      <!-- Deformable Belly Panel -Y (slides inward along +Y) -->
      <body name="belly_ny" pos="0 -0.0205 0">
        <joint name="belly_ny_joint" type="slide" axis="0 1 0" range="0 0.0105"
               stiffness="{k_wall:.2f}" damping="{c_wall:.2f}"/>
        <geom name="belly_ny_geom" type="box" pos="0 0 0" size="0.013 0.0028 0.021"
              material="bottle_belly_mat" mass="{panel_mass:.5f}"/>
      </body>

      <!-- Passive Side Belly Walls +/-X (visual & minor compliance) -->
      <body name="belly_px" pos="0.0205 0 0">
        <joint name="belly_px_joint" type="slide" axis="-1 0 0" range="0 0.008"
               stiffness="{k_wall:.2f}" damping="{c_wall:.2f}"/>
        <geom name="belly_px_geom" type="box" pos="0 0 0" size="0.0025 0.012 0.021"
              material="bottle_belly_mat" mass="{panel_mass:.5f}" contype="0" conaffinity="0"/>
      </body>
      <body name="belly_nx" pos="-0.0205 0 0">
        <joint name="belly_nx_joint" type="slide" axis="1 0 0" range="0 0.008"
               stiffness="{k_wall:.2f}" damping="{c_wall:.2f}"/>
        <geom name="belly_nx_geom" type="box" pos="0 0 0" size="0.0025 0.012 0.021"
              material="bottle_belly_mat" mass="{panel_mass:.5f}" contype="0" conaffinity="0"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- Arm / wrist trajectory tracking -->
    <position name="act_wrist_x" joint="wrist_x" kp="600" kv="60"/>
    <position name="act_wrist_y" joint="wrist_y" kp="600" kv="60"/>
    <position name="act_wrist_z" joint="wrist_z" kp="600" kv="60"/>

    <!-- Palm & Support Fingers (Stiff-zone impedance actuators) -->
    <position name="act_palm" joint="palm_slide" kp="1800" kv="30" forcerange="-35 35"/>
    <position name="act_sup_upper" joint="sup_upper_slide" kp="1800" kv="30" forcerange="-35 35"/>
    <position name="act_sup_lower" joint="sup_lower_slide" kp="1800" kv="30" forcerange="-35 35"/>
    <position name="act_sup_lat_py" joint="sup_lat_py_slide" kp="1500" kv="25" forcerange="-25 25"/>
    <position name="act_sup_lat_ny" joint="sup_lat_ny_slide" kp="1500" kv="25" forcerange="-25 25"/>

    <!-- Squeeze Fingers (Compliant-belly impedance actuators) -->
    <position name="act_sqz_py" joint="sqz_py_slide" kp="2200" kv="35" forcerange="-40 40"/>
    <position name="act_sqz_ny" joint="sqz_ny_slide" kp="2200" kv="35" forcerange="-40 40"/>
  </actuator>
</mujoco>
"""
    return xml


@dataclass
class StepObs:
    t: float
    wrist_pos: np.ndarray
    nozzle_pos: np.ndarray
    nozzle_drift_mm: float
    bottle_tilt_deg: float
    squeeze_disp_mm: float        # Average inward displacement of squeeze finger actuators (mm)
    belly_deflection_mm: float    # Average inward radial deflection of belly panels (mm)
    f_sqz_normal: float           # Total normal tactile force on squeeze zone (N)
    f_sqz_tangential: float       # Total tangential tactile force on squeeze zone (N)
    f_sup_normal: float           # Total normal tactile force on support + palm zone (N)
    f_sup_tangential: float       # Total tangential tactile force on support + palm zone (N)
    slip_ratio_sup: float         # Friction cone utilization |Ft| / (mu * Fn)
    p_gauge_pa: float             # Privileged ground-truth internal gauge pressure (Pa)
    flow_rate_ml_s: float         # Ground-truth nozzle flow rate (mL/s)
    dispensed_ml: float           # Cumulative dispensed liquid (mL)
    fill_ratio: float             # Ground-truth remaining fill ratio
    bead_width_mm: float          # Instantaneous deposited bead width on plate (mm)
    pending_drool_ml: float       # Residual hanging fluid at nozzle tip (mL)


class DexBottleMuJoCoEnv:
    """Hybrid MuJoCo + Lumped Fluid-Air environment for single-handed bottle squeezing."""

    def __init__(
        self,
        fluid_params: BottleFluidParams | None = None,
        control_dt: float = 0.005,  # 200 Hz inner control step (5 substeps of 1 ms)
    ):
        self.fluid_params = fluid_params or BottleFluidParams()
        self.fluid = LumpedFluidBottle(self.fluid_params)
        self.control_dt = control_dt
        self.grasp_mode = "decoupled"
        self._build_model()

    def _build_model(self):
        xml = build_mjcf_xml(
            wall_stiffness_scale=self.fluid_params.wall_stiffness_scale,
            bottle_mass_kg=self.fluid.current_mass_kg,
            grasp_mode=self.grasp_mode,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.sim_dt = float(self.model.opt.timestep)
        self.n_substeps = max(1, int(round(self.control_dt / self.sim_dt)))

        # Cache IDs
        self.bottle_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        self.nozzle_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "nozzle_tip")

        self.j_belly_py = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "belly_py_joint")
        self.j_belly_ny = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "belly_ny_joint")
        self.j_sqz_py = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sqz_py_joint") if False else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sqz_py_slide")
        self.j_sqz_ny = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sqz_ny_slide")

        self.qpos_belly_py = self.model.jnt_qposadr[self.j_belly_py]
        self.qpos_belly_ny = self.model.jnt_qposadr[self.j_belly_ny]
        self.dof_belly_py = self.model.jnt_dofadr[self.j_belly_py]
        self.dof_belly_ny = self.model.jnt_dofadr[self.j_belly_ny]

        self.qpos_sqz_py = self.model.jnt_qposadr[self.j_sqz_py]
        self.qpos_sqz_ny = self.model.jnt_qposadr[self.j_sqz_ny]

        # Actuator indices
        act_names = [
            "act_wrist_x", "act_wrist_y", "act_wrist_z",
            "act_palm", "act_sup_upper", "act_sup_lower",
            "act_sup_lat_py", "act_sup_lat_ny",
            "act_sqz_py", "act_sqz_ny",
        ]
        self.act = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in act_names
        }

        # Geom groups for tactile zone aggregation
        self.squeeze_pad_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in ("sqz_py_pad", "sqz_ny_pad")
        }
        self.support_pad_geoms = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in ("palm_upper_pad", "palm_lower_pad", "sup_upper_pad", "sup_lower_pad",
                      "sup_lat_py_pad", "sup_lat_ny_pad")
        }
        self.mu_friction = 1.15
        self.t = 0.0
        self.prev_nozzle_xy = np.zeros(2)
        self.nominal_nozzle_offset = np.array([0.0, 0.0, -0.088])

    def reset(
        self,
        fill_ratio: float | None = None,
        viscosity_scale: float | None = None,
        wall_stiffness_scale: float | None = None,
        grasp_mode: str = "decoupled",
    ) -> StepObs:
        """Reset bottle & hand in a stable initial pre-grasp hold."""
        if wall_stiffness_scale is not None:
            self.fluid_params.wall_stiffness_scale = float(wall_stiffness_scale)
        self.grasp_mode = grasp_mode
        self.fluid.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale)
        self._build_model()
        mujoco.mj_resetData(self.model, self.data)
        self.t = 0.0

        # Initial grasp closure settle (0.12 s) with zero extrusion pressure
        wrist_init = np.array([0.0, 0.0, 0.0])
        for _ in range(25):
            if grasp_mode == "gripper":
                # Parallel gripper holds ONLY via belly pads (~1.4 mm hold)
                obs = self.step(wrist_init, support_cmd=0.0, squeeze_cmd=0.0014, settle_mode=True)
            elif grasp_mode == "synergy":
                obs = self.step(wrist_init, support_cmd=0.0026, squeeze_cmd=0.0014, settle_mode=True)
            else:
                # Decoupled: firm stiff-collar lock, squeeze fingers just kissing belly
                obs = self.step(wrist_init, support_cmd=0.0028, squeeze_cmd=0.0005, settle_mode=True)

        # Reset clock & fluid counters after initial mechanical settle
        self.t = 0.0
        self.fluid.dispensed_total_ml = 0.0
        self.fluid.pending_drool_ml = 0.0
        self.nominal_nozzle_offset = self.data.site_xpos[self.nozzle_site_id].copy() - self._get_wrist_pos()
        self.prev_nozzle_xy = self.data.site_xpos[self.nozzle_site_id][:2].copy()
        return obs

    def _get_wrist_pos(self) -> np.ndarray:
        return np.array([
            self.data.qpos[0],
            self.data.qpos[1],
            0.095 + self.data.qpos[2],
        ])

    def _read_tactile_zones(self) -> tuple[float, float, float, float]:
        f_sqz_n = 0.0
        f_sqz_t = 0.0
        f_sup_n = 0.0
        f_sup_t = 0.0
        force6 = np.zeros(6)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            is_sqz = (g1 in self.squeeze_pad_geoms) or (g2 in self.squeeze_pad_geoms)
            is_sup = (g1 in self.support_pad_geoms) or (g2 in self.support_pad_geoms)
            if not (is_sqz or is_sup):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force6)
            fn = max(0.0, float(force6[0]))
            ft = float(np.hypot(force6[1], force6[2]))
            if is_sqz:
                f_sqz_n += fn
                f_sqz_t += ft
            elif is_sup:
                f_sup_n += fn
                f_sup_t += ft
        return f_sqz_n, f_sqz_t, f_sup_n, f_sup_t

    def step(
        self,
        wrist_target_xyz: np.ndarray,
        support_cmd: float,
        squeeze_cmd: float,
        wipe_force_world: np.ndarray | None = None,
        settle_mode: bool = False,
    ) -> StepObs:
        """
        Advance simulation by one control_dt.

        Args:
            wrist_target_xyz: Desired wrist displacement [dx, dy, dz] in meters.
            support_cmd: Support finger inward closure offset (m). <=0 opens support fingers.
            squeeze_cmd: Squeeze finger inward compression offset past nominal belly contact (m).
            wipe_force_world: Optional 3D external contact/wiping reaction force [Fx, Fy, Fz] (N)
                applied at the nozzle tip (simulates felt-tip friction on window frame).
        """
        # Contact geometry math:
        # Bottle outer stiff collar radius = 0.023 m.
        # palm_pad sits at x = -0.0255 with half-thickness 0.0035 -> inner face at -0.0220 -> needs ~0.001 slide
        # sup_upper/lower sit at x = +0.028 with half-thickness 0.004 -> inner face at +0.024 -> contacts at slide = 0.001
        # belly_py outer face at y = 0.0205 + 0.0028 = 0.0233.
        # sqz_py sits at y = 0.028 with half-thickness 0.0042 -> inner face at 0.0238 -> contacts belly at slide = 0.0005.
        self.data.ctrl[self.act["act_wrist_x"]] = float(wrist_target_xyz[0])
        self.data.ctrl[self.act["act_wrist_y"]] = float(wrist_target_xyz[1])
        self.data.ctrl[self.act["act_wrist_z"]] = float(wrist_target_xyz[2])

        if self.grasp_mode == "gripper":
            # Parallel gripper: retract all support/palm pads completely
            self.data.ctrl[self.act["act_palm"]] = -0.014
            self.data.ctrl[self.act["act_sup_upper"]] = -0.018
            self.data.ctrl[self.act["act_sup_lower"]] = -0.018
            self.data.ctrl[self.act["act_sup_lat_py"]] = -0.018
            self.data.ctrl[self.act["act_sup_lat_ny"]] = -0.018
            sqz_slide = 0.0005 + float(squeeze_cmd)
            self.data.ctrl[self.act["act_sqz_py"]] = sqz_slide
            self.data.ctrl[self.act["act_sqz_ny"]] = sqz_slide
        else:
            # Support command is signed offset past nominal collar contact
            self.data.ctrl[self.act["act_palm"]] = 0.0004 + 0.45 * support_cmd
            self.data.ctrl[self.act["act_sup_upper"]] = 0.0010 + support_cmd
            self.data.ctrl[self.act["act_sup_lower"]] = 0.0010 + support_cmd
            self.data.ctrl[self.act["act_sup_lat_py"]] = 0.0012 + 0.85 * support_cmd
            self.data.ctrl[self.act["act_sup_lat_ny"]] = 0.0012 + 0.85 * support_cmd

            sqz_slide = 0.0005 + float(squeeze_cmd)
            self.data.ctrl[self.act["act_sqz_py"]] = sqz_slide
            self.data.ctrl[self.act["act_sqz_ny"]] = sqz_slide

        fluid_out = None
        for _ in range(self.n_substeps):
            # Read current inward radial belly panel deflections (m)
            u_py = float(self.data.qpos[self.qpos_belly_py])
            u_ny = float(self.data.qpos[self.qpos_belly_ny])

            # Step lumped fluid-air physics
            if settle_mode:
                fluid_out = {
                    "p_gauge_pa": 0.0,
                    "flow_rate_ml_s": 0.0,
                    "dispensed_ml": 0.0,
                    "fill_ratio": self.fluid.fill_ratio,
                    "outward_panel_force_n": 0.0,
                    "pending_drool_ml": 0.0,
                    "mass_kg": self.fluid.current_mass_kg,
                }
            else:
                fluid_out = self.fluid.step(np.array([u_py, u_ny]), self.sim_dt)

            # Apply internal pressure outward reaction force back onto the MuJoCo belly panels!
            # Positive joint axis is INWARD, so outward pressure opposes inward motion -> negative qfrc_applied.
            self.data.qfrc_applied[:] = 0.0
            f_out = fluid_out["outward_panel_force_n"]
            self.data.qfrc_applied[self.dof_belly_py] = -f_out
            self.data.qfrc_applied[self.dof_belly_ny] = -f_out

            # Apply optional nozzle/felt-tip surface wiping reaction force + induced torque on bottle_root
            self.data.xfrc_applied[:] = 0.0
            if wipe_force_world is not None and not settle_mode:
                f_w = np.asarray(wipe_force_world, dtype=float)
                r_arm = self.data.site_xpos[self.nozzle_site_id] - self.data.xipos[self.bottle_body_id]
                tau_w = np.cross(r_arm, f_w)
                self.data.xfrc_applied[self.bottle_body_id, :3] = f_w
                self.data.xfrc_applied[self.bottle_body_id, 3:] = tau_w

            # Update bottle core mass dynamically as liquid is dispensed
            self.model.body_mass[self.bottle_body_id] = max(0.025, fluid_out["mass_kg"] - 0.012)

            mujoco.mj_step(self.model, self.data)
            self.t += self.sim_dt

        # Read tactile forces & kinematic drift
        f_sqz_n, f_sqz_t, f_sup_n, f_sup_t = self._read_tactile_zones()
        wrist_pos = self._get_wrist_pos()
        nozzle_pos = self.data.site_xpos[self.nozzle_site_id].copy()
        expected_nozzle = wrist_pos + self.nominal_nozzle_offset
        nozzle_drift_mm = float(np.linalg.norm(nozzle_pos - expected_nozzle) * 1000.0)

        # Bottle tilt angle relative to vertical -Z axis
        rot_mat = self.data.xmat[self.bottle_body_id].reshape(3, 3)
        z_axis = rot_mat[:, 2]
        bottle_tilt_deg = float(np.degrees(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))

        # Instantaneous nozzle planar speed & deposited bead width (mm)
        # Cross-section of extruded bead ~ semi-ellipse with height h=1.8 mm -> A = (pi/4)*w*h
        # Volume/length = Q / v (mL/m -> mm^3/mm = mm^2) => w = (Q_mm3_s / v_mm_s) / (0.785 * h_mm)
        nozzle_xy = nozzle_pos[:2]
        v_xy_mm_s = float(np.linalg.norm(nozzle_xy - self.prev_nozzle_xy) * 1000.0 / self.control_dt)
        self.prev_nozzle_xy = nozzle_xy.copy()

        q_mm3_s = fluid_out["flow_rate_ml_s"] * 1000.0
        if q_mm3_s > 1.0:
            v_eff = max(6.0, v_xy_mm_s)
            area_mm2 = q_mm3_s / v_eff
            # Aspect ratio spreading model: width grows ~ sqrt(area) for large puddles, linear for normal beads
            bead_width_mm = float(np.clip(area_mm2 / 1.40, 0.0, 22.0))
        else:
            bead_width_mm = 0.0

        # Friction cone utilization across active holding zones
        active_fn = f_sup_n if self.grasp_mode != "gripper" else f_sqz_n
        active_ft = f_sup_t if self.grasp_mode != "gripper" else f_sqz_t
        slip_ratio = float(active_ft / max(0.05, self.mu_friction * active_fn))

        belly_mm = 0.5 * (self.data.qpos[self.qpos_belly_py] + self.data.qpos[self.qpos_belly_ny]) * 1000.0
        sqz_mm = 0.5 * (self.data.qpos[self.qpos_sqz_py] + self.data.qpos[self.qpos_sqz_ny]) * 1000.0

        return StepObs(
            t=self.t,
            wrist_pos=wrist_pos,
            nozzle_pos=nozzle_pos,
            nozzle_drift_mm=nozzle_drift_mm,
            bottle_tilt_deg=bottle_tilt_deg,
            squeeze_disp_mm=float(sqz_mm),
            belly_deflection_mm=float(belly_mm),
            f_sqz_normal=f_sqz_n,
            f_sqz_tangential=f_sqz_t,
            f_sup_normal=f_sup_n,
            f_sup_tangential=f_sup_t,
            slip_ratio_sup=slip_ratio,
            p_gauge_pa=fluid_out["p_gauge_pa"],
            flow_rate_ml_s=fluid_out["flow_rate_ml_s"],
            dispensed_ml=fluid_out["dispensed_ml"],
            fill_ratio=fluid_out["fill_ratio"],
            bead_width_mm=bead_width_mm,
            pending_drool_ml=fluid_out["pending_drool_ml"],
        )

    def render_rgb(self, camera_name: str = "iso_cam", width: int = 960, height: int = 720) -> np.ndarray:
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        renderer.update_scene(self.data, camera=camera_name)
        img = renderer.render().copy()
        renderer.close()
        return img
