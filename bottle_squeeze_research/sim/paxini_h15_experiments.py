"""
Three Core Mechanism Validation Experiments on the REAL PaXini DexH15 (GMH15-E: 7-Motor,
15-DoF Calibrated Underactuated Tendon Hand + 5 Fingertip 3-Axis PX6AX-GEN3 Tactile Sensors
+ 17.5 mm FR3 Flange Adapter) × Ø66 mm × 225 mm (500 mL) Soft Squeeze Bottle.

Experiments (mirroring rh5dg2_experiments.py for 1-to-1 cross-hand comparison):
  Exp 1 (Q1 - Spatial Stiffness Decoupling):
      Compare (a) Belly-Only Pinch (pinky/ring open), (b) Coupled Full-Hand Synergy, and
      (c) Role-Decoupled DexH15 (Ours: pinky+ring tendon motors locked on rigid shoulder,
          index+middle tendon motors + 3-DoF thumb independently modulating compliant belly & suck-back)
      under 1.45 N wiping disturbance + corner unload + endpoint negative-pressure suck-back.

  Exp 2 (Q2 - Air-Fluid-Solid Hysteresis & Pre-Flow Tactile Stiffness Fingerprint):
      Part A: Identical triangular squeeze-hold-release wave across 80%/50%/20% fill,
              50% high-viscosity (1.6x), and 50% soft-wall (0.72x) 500 mL bottles.
      Part B: Equal-flow freeze-hold test (bring 80%/50%/20% bottles to identical Q=0.40 mL/s,
              then freeze all 7 DexH15 motors) to isolate pneumatic air-spring RC discharge bleed.

  Exp 3 (Q3 - L-Corner Coating Benchmark on Real PaXini DexH15):
      Compare 4 strategies on the 70 mm + R20 mm + 70 mm L-corner plate (35% fill, target 6.5 mm):
        1. Open-Loop Constant Squeeze
        2. No-Haptics Vision-Lag Teleoperation (260 ms visuomotor delay)
        3. Reactive Tactile Force Feedback (5 fingertip PX6AX-GEN3 sensors, no lookahead)
        4. Anticipatory Dual-Timescale Coordination + Active Suck-Back (Ours)

Usage:
  MUJOCO_GL=egl python3 bottle_squeeze_research/sim/paxini_h15_experiments.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_bottle_physics import BottleFluidParams, LumpedFluidBottle
from controllers import LCornerTrajectory, target_flow_for_width
from paxini_h15_bottle_sim import (
    RESULTS_DIR,
    _export_paxini_h15_mjcf_parts,
    _load_cjk_font,
    build_paxini_h15_66mm_scene_xml,
    map_paxini_hold_squeeze,
    paxini_pip_to_dip,
)

_CACHED_PAXINI_PARTS: Optional[Tuple[str, str]] = None


def get_paxini_h15_parts() -> Tuple[str, str]:
    global _CACHED_PAXINI_PARTS
    if _CACHED_PAXINI_PARTS is None:
        _CACHED_PAXINI_PARTS = _export_paxini_h15_mjcf_parts()
    return _CACHED_PAXINI_PARTS


class RealPaxiniH15ExperimentEnv:
    """
    Real PaXini DexH15 (GMH15-E 7-motor underactuated tendon URDF) × Ø66×225 mm (500 mL) Soft Bottle
    Standalone Mechanism Experiment Environment.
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
        xml = build_paxini_h15_66mm_scene_xml(
            wall_stiffness_scale=wall_stiffness_scale,
            num_bead_dots=self.num_beads,
            assets_and_hand=get_paxini_h15_parts(),
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round(control_dt / float(self.model.opt.timestep))))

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
            panel_effective_area_m2=2.2e-3 * 0.90,
            wall_stiffness_scale=wall_stiffness_scale,
        )
        self.fluid = LumpedFluidBottle(self.fluid_params)

        self.act_ids = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
            for i in range(self.model.nu)
        }
        self.hand_act_names = (
            "act_pinky_tendon", "act_ring_tendon", "act_middle_tendon", "act_index_tendon",
            "act_thumb_cmc", "act_thumb_mcp", "act_thumb_ip",
        )
        self.n_belly_panels = 8
        self.total_panel_mass_kg = 8 * 0.005
        self.belly_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"j_belly_s{k}")
            for k in range(self.n_belly_panels)
        ]
        self.belly_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self.belly_jids]
        self.belly_dof_adr = [int(self.model.jnt_dofadr[j]) for j in self.belly_jids]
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

        # Real 5-fingertip PX6AX-GEN3 tactile pads (NO palm tactile sensor on real DexH15!)
        self.tip_geom_ids = {
            "pinky": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_pinky_tip"),
            "ring": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_ring_tip"),
            "middle": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_middle_tip"),
            "index": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_index_tip"),
            "thumb": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "col_thumb_tip"),
        }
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
            elif "palm" in bn or "paxini_mount" in bn:
                self.finger_body_sets["palm"].add(bid)

        self.bottle_body_set = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
            for bn in ("bottle_root", *(f"belly_s{k}" for k in range(self.n_belly_panels)))
        }
        self.baseline_panel_indents = np.zeros(self.n_belly_panels)
        self.d_eff_filtered = 0.0
        self.settled_nozzle_offset_xyz = np.zeros(3)
        self.settled_z_axis = np.array([0.0, 0.0, 1.0])
        self.t = 0.0

    def _set_act(self, name: str, val: float):
        self.data.ctrl[self.act_ids[name]] = float(val)

    def set_wall_stiffness_scale(self, scale: float):
        self.wall_stiffness_scale = float(scale)
        self.fluid_params.wall_stiffness_scale = float(scale)
        for jid, dof_adr in zip(self.belly_jids, self.belly_dof_adr):
            self.model.jnt_stiffness[jid] = 480.0 * scale
            self.model.dof_damping[dof_adr] = 8.0 * float(np.sqrt(max(0.2, scale)))

    def set_hand_command(self, hold_level: float, squeeze_level: float, arm_xyz: Tuple[float, float, float]):
        self._set_act("act_arm_x", arm_xyz[0])
        self._set_act("act_arm_y", arm_xyz[1])
        self._set_act("act_arm_z", arm_xyz[2])
        u7 = map_paxini_hold_squeeze(hold_level, squeeze_level)
        for an, val in zip(self.hand_act_names, u7):
            self._set_act(an, float(val))

    def reset(
        self,
        fill_ratio: Optional[float] = None,
        viscosity_scale: Optional[float] = None,
        grasp_mode: str = "decoupled",
    ):
        mujoco.mj_resetData(self.model, self.data)
        self.fluid.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale)
        self.model.body_mass[self.bottle_bid] = max(0.010, self.fluid.current_mass_kg - self.total_panel_mass_kg)
        self.bead_idx = 0
        self.last_bead_xy = np.array([-1.0, -1.0])
        self.t = 0.0
        self.d_eff_filtered = 0.0

        for gid in self.bead_gids:
            self.model.geom_pos[gid] = [0.0, 0.0, 0.0012]
            self.model.geom_size[gid] = [0.0005, 0.0005, 0.0005]
            self.model.geom_rgba[gid, 3] = 0.0
        self.model.geom_rgba[self.stream_gid, 3] = 0.0
        self.model.geom_rgba[self.puddle_gid, 3] = 0.0
        self.model.geom_rgba[self.meniscus_gid, 3] = 0.0

        # Pre-seat DexH15 fingers cleanly at snug contact (or pinky/ring open for belly_only)
        self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_thumb_joint_0")]] = 1.32
        self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_thumb_joint_1")]] = 0.50
        self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_thumb_joint_2")]] = 0.68
        hold_pair_q = (0.04, 0.0) if grasp_mode == "belly_only" else (0.72, 0.70)
        for fname, (mcp, pip) in (
            ("pinky", hold_pair_q),
            ("ring", (hold_pair_q[0] + (0.02 if grasp_mode != "belly_only" else 0.0), hold_pair_q[1])),
            ("middle", (0.72, 0.68)),
            ("index", (0.70, 0.66)),
        ):
            dip = paxini_pip_to_dip(pip)
            self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{fname}_joint_0")]] = mcp
            self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{fname}_joint_1")]] = pip
            self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{fname}_joint_2")]] = dip

        hold_init = -0.80 if grasp_mode == "belly_only" else 1.04
        sqz_init = 0.42 if grasp_mode == "belly_only" else 0.00
        self.baseline_panel_indents = np.zeros(self.n_belly_panels)
        self.set_hand_command(hold_init, sqz_init, (0.0, 0.0, 0.0))
        mujoco.mj_forward(self.model, self.data)

        for _ in range(35):
            self.step(hold_level=hold_init, squeeze_level=sqz_init, arm_xyz=(0.0, 0.0, 0.0), settle_mode=True, update_visuals=False)

        self.baseline_panel_indents = np.array(
            [max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr], dtype=np.float64
        )
        self.d_eff_filtered = 0.0
        self.fluid.reset(fill_ratio=fill_ratio, viscosity_scale=viscosity_scale)
        self.t = 0.0
        self.settled_nozzle_offset_xyz = self.data.site_xpos[self.nozzle_sid].copy()
        rot0 = self.data.xmat[self.bottle_bid].reshape(3, 3)
        self.settled_z_axis = rot0[:, 2].copy()

    def read_5tip_tactile_forces(self) -> Dict[str, Tuple[float, float]]:
        """Read strictly the 5 real PX6AX-GEN3 fingertip 3-axis tactile sensors (normal, tangential)."""
        out = {k: [0.0, 0.0] for k in ("pinky", "ring", "middle", "index", "thumb")}
        gid_map = {gid: fn for fn, gid in self.tip_geom_ids.items()}
        cforce = np.zeros(6)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if not ((b1 in self.bottle_body_set) ^ (b2 in self.bottle_body_set)):
                continue
            hand_g = g2 if (b1 in self.bottle_body_set) else g1
            if hand_g in gid_map:
                mujoco.mj_contactForce(self.model, self.data, ci, cforce)
                out[gid_map[hand_g]][0] += max(0.0, float(cforce[0]))
                out[gid_map[hand_g]][1] += float(np.hypot(cforce[1], cforce[2]))
        return {k: (v[0], v[1]) for k, v in out.items()}

    def read_per_finger_forces(self) -> Dict[str, Tuple[float, float]]:
        """Total mechanical contact force per finger (including proximal phalanges & palm) for physics audit."""
        out = {k: [0.0, 0.0] for k in self.finger_body_sets}
        cforce = np.zeros(6)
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
                fstate = self.fluid.step(np.array([0.0]), dt)
            else:
                diam_comp = np.maximum(
                    0.0,
                    (raw_indents[:4] + raw_indents[4:]) - (self.baseline_panel_indents[:4] + self.baseline_panel_indents[4:]),
                )
                d_eff_raw = float(np.sum(diam_comp))
                self.d_eff_filtered += (dt / max(dt, 0.010)) * (d_eff_raw - self.d_eff_filtered)
                fstate = self.fluid.step(np.array([self.d_eff_filtered], dtype=np.float64), dt)
                p_force = float(np.clip(fstate["p_gauge_pa"], -3500.0, 40000.0)) * (self.fluid_params.panel_effective_area_m2 * 0.45)
                for idx_p, dof_adr in enumerate(self.belly_dof_adr):
                    engage = float(np.clip(raw_indents[idx_p] / 0.0006, 0.0, 1.0)) if p_force >= 0.0 else 1.0
                    self.data.qfrc_applied[dof_adr] = -p_force * engage

            self.model.body_mass[self.bottle_bid] = max(0.010, self.fluid.current_mass_kg - self.total_panel_mass_kg)

            if (not settle_mode) and wiping_force_n > 1e-4:
                dx, dy = wiping_dir_xy
                nrm = np.hypot(dx, dy) + 1e-9
                fx = -wiping_force_n * (dx / nrm)
                fy = -wiping_force_n * (dy / nrm)
                fz = 0.45 * wiping_force_n
                tip = self.data.site_xpos[self.nozzle_sid]
                com = self.data.xipos[self.bottle_bid]
                tau = np.cross(tip - com, np.array([fx, fy, fz]))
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
        nozzle_drift_mm = float(np.linalg.norm(nozzle_pos - expected_pos) * 1000.0)
        nozzle_z_drop_mm = float((expected_pos[2] - nozzle_pos[2]) * 1000.0)

        rot = self.data.xmat[self.bottle_bid].reshape(3, 3)
        z_axis = rot[:, 2]
        rel_tilt_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(z_axis, self.settled_z_axis), -1.0, 1.0))))
        abs_tilt_deg = float(np.rad2deg(np.arccos(np.clip(z_axis[2], -1.0, 1.0))))

        bead_width_mm = 0.0
        if (not settle_mode) and flow_ml_s > 0.015:
            eff_v = max(arm_speed_m_s, 0.012)
            bead_width_mm = float(np.clip(flow_ml_s / (1.40 * eff_v), 0.0, 22.0))

        if update_visuals:
            liq_h = 0.018 + 0.075 * fill_ratio
            self.model.geom_size[self.fluid_vis_gid][1] = 0.5 * liq_h
            self.model.geom_pos[self.fluid_vis_gid][2] = 0.056 + 0.5 * liq_h
            raw_indents = np.array([max(0.0, float(self.data.qpos[adr])) for adr in self.belly_qpos_adr])
            avg_indent = 0.125 * float(np.sum(raw_indents))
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

        tip_forces = self.read_5tip_tactile_forces()
        all_forces = self.read_per_finger_forces()
        # Use real 5-fingertip PX6AX-GEN3 forces for tactile readout, plus full-finger contact for holding audit
        f_hold_tip_n = tip_forces["ring"][0] + tip_forces["pinky"][0]
        f_sqz_tip_n = tip_forces["thumb"][0] + tip_forces["index"][0] + tip_forces["middle"][0]
        f_hold_all_n = all_forces["ring"][0] + all_forces["pinky"][0]
        f_sqz_all_n = all_forces["thumb"][0] + all_forces["index"][0] + all_forces["middle"][0]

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
            "eff_indent_mm": float(self.d_eff_filtered * 1000.0),
            "f_hold_n": f_hold_all_n,
            "f_sqz_n": f_sqz_tip_n,
            "f_sqz_all_n": f_sqz_all_n,
            "f_hold_tip_n": f_hold_tip_n,
            "f_palm_n": all_forces["palm"][0],
            "tip_forces": tip_forces,
        }


# ---------------------------------------------------------------------------
# Experiment 1 (Q1): Spatial Stiffness Decoupling on Real PaXini DexH15
# ---------------------------------------------------------------------------

def run_paxini_exp1_decoupling() -> Tuple[dict, Dict[str, np.ndarray]]:
    print("\n[PaXini DexH15 Exp 1] Running Q1: Hold-Squeeze Decoupling on Real DexH15 × Ø66×225 mm Bottle...")
    results = {}
    snapshots: Dict[str, np.ndarray] = {}
    dt = 0.01
    total_steps = 320

    for mode in ["belly_only", "synergy", "decoupled"]:
        env = RealPaxiniH15ExperimentEnv(fill_ratio=0.50, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=0.50, grasp_mode=mode)
        renderer = mujoco.Renderer(env.model, height=480, width=560)

        hist = {k: [] for k in [
            "t", "sqz_cmd", "hold_cmd", "f_hold_n", "f_sqz_n", "f_palm_n",
            "nozzle_drift_mm", "nozzle_z_mm", "rel_tilt_deg", "p_kpa", "flow_ml_s", "wipe_n"
        ]}

        for k in range(total_steps):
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
                sqz = 0.15 + (0.65 - 0.15) * (t / 0.25)
            elif t < 1.15:
                sqz = 0.65
            elif t < 1.45:
                sqz = 0.65 + (-0.22 - 0.65) * ((t - 1.15) / 0.30)
            elif t < 1.85:
                sqz = -0.22
            elif t < 2.10:
                sqz = -0.22 + (0.62 - (-0.22)) * ((t - 1.85) / 0.25)
            elif t < 2.45:
                sqz = 0.62
            else:
                sqz = 0.62 + (-0.65 - 0.62) * min(1.0, (t - 2.45) / 0.22)

            if mode == "belly_only":
                hold = -0.80
            elif mode == "synergy":
                ratio = (sqz - (-0.65)) / (0.65 - (-0.65))
                hold = -0.60 + 1.58 * ratio
            else:
                hold = 1.28

            wipe_n = 1.45 if (0.30 <= t <= 2.85) else 0.0
            info = env.step(
                hold_level=hold, squeeze_level=sqz, arm_xyz=(wx, wy, lift_z),
                wiping_dir_xy=dir_xy, wiping_force_n=wipe_n, arm_speed_m_s=0.036,
                update_visuals=(k in (155, 295)),
            )
            hist["t"].append(info["t"])
            hist["sqz_cmd"].append(sqz)
            hist["hold_cmd"].append(hold)
            hist["f_hold_n"].append(info["f_hold_n"])
            hist["f_sqz_n"].append(info["f_sqz_all_n"])
            hist["f_palm_n"].append(info["f_palm_n"])
            hist["nozzle_drift_mm"].append(info["nozzle_drift_mm"])
            hist["nozzle_z_mm"].append(info["nozzle_z_mm"])
            hist["rel_tilt_deg"].append(info["rel_tilt_deg"])
            hist["p_kpa"].append(info["p_kpa"])
            hist["flow_ml_s"].append(info["flow_ml_s"])
            hist["wipe_n"].append(wipe_n)

            if k == 295:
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
# Experiment 2 (Q2): Air-Fluid Hysteresis & Pre-Flow PX6AX-GEN3 Fingerprint
# ---------------------------------------------------------------------------

def run_paxini_exp2_hysteresis() -> dict:
    print("\n[PaXini DexH15 Exp 2] Running Q2: Air-Fluid Hysteresis & PX6AX-GEN3 Tactile Fingerprint...")
    dt = 0.01
    configs = [
        ("fill80_v10", 0.80, 1.0, 1.0),
        ("fill50_v10", 0.50, 1.0, 1.0),
        ("fill20_v10", 0.20, 1.0, 1.0),
        ("fill50_v16", 0.50, 1.6, 1.0),
        ("fill50_soft", 0.50, 1.0, 0.72),
    ]
    results = {}

    total_steps = 320
    for name, fill, visc, k_wall in configs:
        env = RealPaxiniH15ExperimentEnv(fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=k_wall, control_dt=dt)
        env.reset(fill_ratio=fill, viscosity_scale=visc, grasp_mode="decoupled")
        hist = {k: [] for k in ["t", "sqz_cmd", "indent_mm", "f_sqz_n", "p_kpa", "flow_ml_s", "dispensed_ml"]}

        for k in range(total_steps):
            t = k * dt
            if t < 1.10:
                sqz = 0.00 + 0.58 * (t / 1.10)
            elif t < 1.65:
                sqz = 0.58
            elif t < 2.75:
                sqz = 0.58 - 0.98 * ((t - 1.65) / 1.10)
            else:
                sqz = -0.40

            info = env.step(hold_level=1.04, squeeze_level=sqz, arm_xyz=(0.0, 0.0, 0.0), update_visuals=False)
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
        # Pre-flow tactile stiffness window right at early ramp (all 3 fills strictly pre-flow!)
        m_init = (arr["t"] >= 0.05) & (arr["t"] <= 0.30)
        if np.ptp(arr["indent_mm"][m_init]) > 0.15:
            slope_mm = float(np.polyfit(arr["indent_mm"][m_init], arr["f_sqz_n"][m_init], 1)[0])
        else:
            slope_mm = float(np.polyfit(arr["sqz_cmd"][m_init], arr["f_sqz_n"][m_init], 1)[0])
        slope_cmd = float(np.polyfit(arr["sqz_cmd"][m_init], arr["f_sqz_n"][m_init], 1)[0])

        arr["t_start"] = np.array([t_start])
        arr["k_init_n_per_mm"] = np.array([slope_mm])
        arr["k_init_n_per_cmd"] = np.array([slope_cmd])
        results[name] = arr
        print(
            f"  [Sweep] {name:12s} | t_start={t_start:4.2f}s | pre-flow dF/d_ind={slope_mm:5.2f} N/mm | "
            f"dF/ds={slope_cmd:5.1f} N/u | peak P={arr['p_kpa'].max():5.2f} kPa | "
            f"min P={arr['p_kpa'].min():+5.2f} kPa | peak Q={arr['flow_ml_s'].max():4.2f} mL/s"
        )

    # Part B: Equal-flow freeze-hold test (freeze all 7 DexH15 motors at t=1.60 s!)
    for fill in (0.80, 0.50, 0.20):
        env = RealPaxiniH15ExperimentEnv(fill_ratio=fill, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=fill, viscosity_scale=1.0, grasp_mode="decoupled")
        sqz = 0.08 + 0.14 * (1.0 - fill)
        hist_t, hist_q, hist_p, hist_f = [], [], [], []
        target_q = 0.38
        for k in range(680):
            t = k * dt
            if t < 1.60:
                q_cur = hist_q[-1] if hist_q else 0.0
                err = target_q - q_cur
                gain = (0.42 + 0.72 * (1.0 - fill)) * (1.0 if err >= 0.0 else 0.45)
                sqz = float(np.clip(sqz + gain * err * dt, 0.02, 0.92))
            info = env.step(hold_level=1.04, squeeze_level=sqz, arm_xyz=(0.0, 0.0, 0.0), update_visuals=False)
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
# Experiment 3 (Q3): Real PaXini DexH15 L-Corner Coating Benchmark
# ---------------------------------------------------------------------------

class PaxiniVisionLagTeleop:
    def __init__(self, target_width_mm: float = 6.5, visual_delay_s: float = 0.26, dt: float = 0.01, seed: int = 42):
        self.target_w = target_width_mm
        self.delay_steps = max(1, int(round(visual_delay_s / dt)))
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.width_buf = [0.0] * self.delay_steps
        self.sqz_cmd = 0.14
        self.sqz_filtered = 0.14
        self.seen_flow = False

    def step(self, true_bead_width_mm: float, is_active: bool, is_approaching_end: bool) -> float:
        self.width_buf.append(float(true_bead_width_mm))
        delayed_w = self.width_buf.pop(0)
        if not is_active:
            self.sqz_cmd += (0.02 - self.sqz_cmd) * (3.2 * self.dt)
        else:
            if delayed_w > 0.8:
                self.seen_flow = True
            if not self.seen_flow:
                self.sqz_cmd += 0.58 * self.dt
            else:
                err = self.target_w - delayed_w
                noise = float(self.rng.normal(0.0, 0.028))
                self.sqz_cmd += (0.062 * err * self.dt) + noise * self.dt
                if is_approaching_end:
                    self.sqz_cmd -= 0.30 * self.dt
        self.sqz_cmd = float(np.clip(self.sqz_cmd, -0.05, 1.05))
        alpha = self.dt / (self.dt + 0.040)
        self.sqz_filtered += alpha * (self.sqz_cmd - self.sqz_filtered)
        return self.sqz_filtered


def run_paxini_exp3_l_corner() -> Tuple[dict, Dict[str, np.ndarray]]:
    print("\n[PaXini DexH15 Exp 3] Running Q3: L-Corner Coating Benchmark on Real DexH15 (35% fill, target 6.5 mm)...")
    dt = 0.01
    target_w = 6.5
    fill_ratio = 0.35
    traj = LCornerTrajectory(l1=0.070, radius=0.020, l2=0.070, v_straight=0.042, v_corner=0.015)

    strategies = ["open_loop", "vision_teleop", "reactive_tactile", "anticipatory_ours"]
    results = {}
    snapshots: Dict[str, np.ndarray] = {}

    for st in strategies:
        env = RealPaxiniH15ExperimentEnv(fill_ratio=fill_ratio, viscosity_scale=1.0, control_dt=dt)
        env.reset(fill_ratio=fill_ratio, viscosity_scale=1.0, grasp_mode="decoupled")
        teleop = PaxiniVisionLagTeleop(target_width_mm=target_w, visual_delay_s=0.26, dt=dt, seed=42)

        s, t_post, sqz_cmd, integral_err, pre_press_done = 0.0, 0.0, 0.12, 0.0, False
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
                if is_active:
                    sqz_cmd = 0.36
                else:
                    sqz_cmd = max(0.02, sqz_cmd - 0.80 * dt)
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "vision_teleop":
                last_w = hist["bead_width_mm"][-1] if hist["bead_width_mm"] else 0.0
                sqz_cmd = teleop.step(last_w, is_active=is_active, is_approaching_end=(dist_to_end < 0.010))
                if not is_active:
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "reactive_tactile":
                if is_active:
                    q_des = target_flow_for_width(target_w, ps.v_nom)
                    f_des = 6.5 + 22.0 * q_des
                    f_cur = hist["f_sqz_n"][-1] if hist["f_sqz_n"] else 0.0
                    sqz_cmd = float(np.clip(sqz_cmd + 0.020 * (f_des - f_cur) * dt, 0.02, 0.85))
                else:
                    sqz_cmd = max(0.02, sqz_cmd - 1.10 * dt)
                    lift_z = 0.020 * min(1.0, max(0.0, (t_post - 0.25) / 0.50))

            elif st == "anticipatory_ours":
                cur_flow = hist["flow_ml_s"][-1] if hist["flow_ml_s"] else 0.0
                cur_p = hist["p_kpa"][-1] if hist["p_kpa"] else 0.0
                cur_fill = env.fluid.fill_ratio

                if not pre_press_done:
                    v_cmd = 0.0
                    sqz_cmd = min(0.95, sqz_cmd + 0.80 * dt)
                    q_init = target_flow_for_width(target_w, traj.v_straight * 0.72)
                    if (step_idx > 12 and (cur_flow >= 0.72 * q_init or cur_p > 3.8)) or step_idx > 120:
                        pre_press_done = True
                elif is_active:
                    tau_lead = 0.16 + 0.30 * (1.0 - cur_fill)
                    ps_ahead = traj.sample_by_arc(s + ps.v_nom * tau_lead)
                    s_cutoff = 0.009 + 0.010 * (1.0 - cur_fill)
                    if dist_to_end < s_cutoff:
                        sqz_cmd = max(-0.55, sqz_cmd - 3.4 * dt)
                        v_cmd = float(np.clip(cur_flow / (1.40 * target_w), 0.016, 0.058)) if cur_flow > 0.04 else ps.v_nom
                    else:
                        q_des_ahead = target_flow_for_width(target_w, ps_ahead.v_nom)
                        err_q = q_des_ahead - cur_flow
                        integral_err = float(np.clip(integral_err + err_q * dt, -0.45, 0.45))
                        comp_gain = 1.00 + 1.55 * (1.0 - cur_fill)
                        sqz_cmd = float(np.clip(
                            sqz_cmd + comp_gain * (1.35 * err_q + 0.60 * integral_err) * dt,
                            -0.12, 1.08,
                        ))
                        if cur_flow > 0.04:
                            v_match = cur_flow / (1.40 * target_w)
                            v_max = ps.v_nom * 1.55 if ps.curvature > 1.0 else 0.062
                            v_cmd = float(np.clip(0.15 * ps.v_nom + 0.85 * v_match, 0.010, v_max))
                else:
                    sqz_cmd = max(-0.60, sqz_cmd - 3.8 * dt)
                    lift_z = 0.022 * min(1.0, max(0.0, (t_post - 0.20) / 0.55))

            wipe_n = 1.15 if (is_active and v_cmd > 0.002) else 0.0
            reg_xy = env.settled_nozzle_offset_xyz[:2]
            cmd_x = float(ps.xy[0] - reg_xy[0])
            cmd_y = float(ps.xy[1] - reg_xy[1])
            info = env.step(
                hold_level=1.04, squeeze_level=sqz_cmd, arm_xyz=(cmd_x, cmd_y, lift_z),
                wiping_dir_xy=(float(ps.tangent[0]), float(ps.tangent[1])),
                wiping_force_n=wipe_n, arm_speed_m_s=v_cmd, update_visuals=render_3d,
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
        end_drool_ul = float((np.sum(arr["flow_ml_s"][post_mask]) * dt + arr["pending_drool_ml"][-1]) * 1000.0)
        arr["metrics"] = np.array([mae_mm, cv_pct, corner_over, pass_rate, end_drool_ul])
        results[st] = arr
        print(
            f"  {st:18s} | MAE={mae_mm:4.2f} mm | CV={cv_pct:4.1f}% | "
            f"corner over={corner_over:5.1f}% | ±20% pass={pass_rate:5.1f}% | end drool={end_drool_ul:5.1f} uL"
        )
    return results, snapshots


def save_exp1_3d_strip(snapshots: Dict[str, np.ndarray]):
    if len(snapshots) < 3:
        return
    cw, ch = 520, 440
    canvas = Image.new("RGB", (cw * 3 + 24, ch + 74), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 12),
        "实验一 3D 实拍对比（真实 PaXini DexH15 × Ø66mm×225mm 软瓶，t = 2.95 s 终点负压回吸瞬间）",
        fill=(20, 30, 45),
        font=_load_cjk_font(20),
    )
    titles = [
        ("belly_only", "(a) 仅瓶腹捏持（小指/无名指张开）：卸力滑脱", (197, 48, 48)),
        ("synergy", "(b) 全指单协同同步捏合：回吸松手滑移", (180, 120, 15)),
        ("decoupled", "(c) DexH15 持—挤解耦（Ours）：小指无名指锁紧防滑", (15, 139, 141)),
    ]
    for idx, (mode, title, col) in enumerate(titles):
        im = Image.fromarray(snapshots[mode]).resize((cw, ch - 32), getattr(Image, "Resampling", Image).LANCZOS)
        x0, y0 = 8 + idx * (cw + 4), 56
        canvas.paste(im, (x0, y0 + 32))
        draw.rectangle([x0, y0, x0 + cw, y0 + 32], fill=(242, 246, 250))
        draw.text((x0 + 8, y0 + 6), title, fill=col, font=_load_cjk_font(15))
    out = RESULTS_DIR / "fig_paxini_h15_exp1_3d_compare.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def save_exp3_3d_strip(snapshots: Dict[str, np.ndarray]):
    if not ("vision_teleop" in snapshots and "anticipatory_ours" in snapshots):
        return
    cw, ch = 580, 464
    canvas = Image.new("RGB", (cw * 2 + 20, ch + 74), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 12),
        "实验三 3D 成品对比（真实 PaXini DexH15 × Ø66mm×225mm 软瓶，35% 余量 L 型圆角涂布）",
        fill=(20, 30, 45),
        font=_load_cjk_font(20),
    )
    items = [
        ("vision_teleop", "(a) 无力反馈视觉滞后遥操作 (260 ms)：起头滞后 + 圆角堆料 + 终点残滴", (197, 48, 48)),
        ("anticipatory_ours", "(b) 前瞻调压 + 臂速协同 + 终点主动回吸 (Ours)：线宽均匀 + 零尾滴", (15, 139, 141)),
    ]
    for idx, (st, title, col) in enumerate(items):
        im = Image.fromarray(snapshots[st]).resize((cw, ch - 32), getattr(Image, "Resampling", Image).LANCZOS)
        x0, y0 = 8 + idx * (cw + 4), 56
        canvas.paste(im, (x0, y0 + 32))
        draw.rectangle([x0, y0, x0 + cw, y0 + 32], fill=(242, 246, 250))
        draw.text((x0 + 8, y0 + 6), title, fill=col, font=_load_cjk_font(15))
    out = RESULTS_DIR / "fig_paxini_h15_exp3_3d_compare.png"
    canvas.save(out)
    print(f"[Saved] {out}")


def flatten_dict(prefix: str, d: dict, out: dict):
    for k, v in d.items():
        key = f"{prefix}__{k}" if prefix else k
        if isinstance(v, dict):
            flatten_dict(key, v, out)
        else:
            out[key] = np.asarray(v)


def main():
    t0 = time.time()
    exp1, snap1 = run_paxini_exp1_decoupling()
    save_exp1_3d_strip(snap1)

    exp2 = run_paxini_exp2_hysteresis()

    exp3, snap3 = run_paxini_exp3_l_corner()
    save_exp3_3d_strip(snap3)

    packed = {}
    flatten_dict("exp1", exp1, packed)
    flatten_dict("exp2", exp2, packed)
    flatten_dict("exp3", exp3, packed)
    out_npz = RESULTS_DIR / "paxini_h15_exp_data.npz"
    np.savez_compressed(out_npz, **packed)
    print(f"\n[Done] All 3 PaXini DexH15 experiments completed in {time.time() - t0:.1f}s -> {out_npz}")


if __name__ == "__main__":
    main()
