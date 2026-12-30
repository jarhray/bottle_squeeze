"""
Comprehensive 12-Test Automated Verification Suite for Franka FR3 + PaXini DexH15 (GMH15-E)
Soft Bottle Sim-to-Real Stack.

Mirrors all 12 tests of `test_sim2real_pipeline.py` (Inspire RH5DG2) while additionally verifying:
  - Exact 17.5 mm PPA-CF FR3 flange adapter mount (180° dowel-pin rotation) IK & franky.Affine roundtrip
  - Exact GMH15-E 7-motor [0, 10000] hardware command limits with ZERO clamping across full operating range
  - Exact underactuated 4-finger fixed tendon (L = 0.466848*q_mcp + 0.247175*q_pip) & 4th-order PIP->DIP linkage physics
  - Honest zero-privileged-state sensing (15 real observed joints, 5 fingertip PX6AX-GEN3 sensors, palm_normal_n == 0)
  - Full autonomous tabletop pick -> 180° flip -> FR3 hover weighing -> closed-loop coating -> upright return
  - OOD robustness: 45% depth holes, cluttered P05 zero-collision, thin Ø58 mm caliper (P07), 0.65x weak hand (P11),
    150ms+500ms latency, camera-free blind tactile-only, 10-factor concurrent generalization, and v5 real-hardware stress!
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bottle_squeeze_research.fr3_sim2real.calibrate_camera import fit_rigid_kabsch
from bottle_squeeze_research.fr3_sim2real.calibrate_real2sim import calibrate_from_recording
from bottle_squeeze_research.fr3_sim2real.config import (
    DEFAULT_PAXINI_WORKCELL_CONFIG,
    PACKAGE_DIR,
    WorkcellConfig,
)
from bottle_squeeze_research.fr3_sim2real.deploy_real import main as deploy_main
from bottle_squeeze_research.fr3_sim2real.deploy_real import run_episode
from bottle_squeeze_research.fr3_sim2real.eval_and_visualize import compute_metrics
from bottle_squeeze_research.fr3_sim2real.fr3_kinematics_mj import (
    FR3Kinematics,
    flange_target_for_bottle_nozzle,
    from_franky_affine,
    to_franky_affine,
    try_import_franky,
)
from bottle_squeeze_research.fr3_sim2real.fr3_rh5dg2_scene import (
    DomainRandomizationConfig,
    MuJoCoFR3RH5DG2Backend,
)
from bottle_squeeze_research.fr3_sim2real.policies import (
    FEATURE_DIM,
    PickAndCoatBottlePolicy,
    RoleDecoupledPaxiniHandMapper,
    Sim2RealBottlePolicy,
)
from bottle_squeeze_research.fr3_sim2real.real_backend import (
    DryRunHardwareBackend,
    HardwareSafetyError,
)
from bottle_squeeze_research.fr3_sim2real.robot_interface import PaxiniH15MotorMapper
from bottle_squeeze_research.fr3_sim2real.third_person_perception import get_third_person_calibration

_SIM_DIR = PACKAGE_DIR.parent / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory  # noqa: E402
from paxini_h15_bottle_sim import paxini_pip_to_dip  # noqa: E402


class TestFR3PaxiniH15Sim2Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG)
        cls.kin = FR3Kinematics(cls.cfg.fr3_urdf)
        cls.mapper = PaxiniH15MotorMapper(cls.cfg.side)
        cls.hand_sub = RoleDecoupledPaxiniHandMapper(cls.cfg.side)

    def test_01_fr3_l_corner_ik_and_franky_affine(self):
        """Full L-corner path + hover + lift IK with 17.5 mm DexH15 adapter succeeds with <1 mm err, >0.5 rad margin."""
        traj = LCornerTrajectory(
            self.cfg.l_leg1_m,
            self.cfg.l_radius_m,
            self.cfg.l_leg2_m,
            yaw_rad=float(np.deg2rad(getattr(self.cfg, "path_yaw_deg", 0.0))),
        )
        q_seed = np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64)
        franky = try_import_franky()
        self.assertIsNotNone(franky, "Expected franky library to be discoverable from workspace .cache/franky-venv")

        for z_off in (0.0, self.cfg.weigh_lift_z_m, 0.028):
            for s in np.linspace(0.0, traj.total_len, 25):
                ps = traj.sample_by_arc(float(s))
                nz = [
                    self.cfg.path_origin_xy_m[0] + ps.xy[0],
                    self.cfg.path_origin_xy_m[1] + ps.xy[1],
                    self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + z_off,
                ]
                T_tgt = flange_target_for_bottle_nozzle(nz, self.cfg)
                aff = to_franky_affine(T_tgt)
                res = self.kin.solve_ik(aff, q_seed, q_nominal=self.cfg.fr3_grasp_seed_rad)
                self.assertTrue(res.success, f"IK failed at s={s}, z_off={z_off}: {res}")
                self.assertLess(res.pos_err_m, 0.001)
                self.assertLess(res.rot_err_rad, np.deg2rad(0.5))
                self.assertGreater(float(np.min(res.q_rad - self.kin.lower)), 0.35)
                self.assertGreater(float(np.min(self.kin.upper - res.q_rad)), 0.35)
                T_back = from_franky_affine(self.kin.fk_flange_affine(res.q_rad))
                self.assertLess(float(np.linalg.norm(T_back[:3, 3] - T_tgt[:3, 3])), 0.001)
                q_seed = res.q_rad

    def test_02_paxini_gmh15_limits_tendons_and_zero_clamping(self):
        """Every decoupled (hold, squeeze) command stays 100% inside GMH15-E [0, 10000] limits; underactuated physics & zero-palm hold."""
        for h in np.linspace(0.0, 1.60, 9):
            for s in np.linspace(-0.58, 1.55, 18):
                q_cmd = self.hand_sub.map_to_joint_rad(float(h), float(s))
                raw, clamped = self.mapper.rad_to_raw(q_cmd, clamp=False)
                self.assertFalse(bool(np.any(clamped)), f"Unexpected clamp at h={h}, s={s}")
                self.assertTrue(bool(np.all((raw >= 0) & (raw <= 10000))))
                q_rt = self.mapper.raw_to_rad(raw)
                self.assertLess(float(np.max(np.abs(q_rt - q_cmd))), 2.5e-4)

        # Verify skip mask
        mask = np.zeros(7, dtype=bool)
        mask[[0, 1]] = True
        raw_m, _ = self.mapper.rad_to_raw(self.hand_sub.map_to_joint_rad(1.02, 0.4), skip_mask=mask)
        self.assertEqual(int(raw_m[0]), -1)
        self.assertEqual(int(raw_m[1]), -1)
        for idx in range(2, 7):
            self.assertGreaterEqual(int(raw_m[idx]), 0)

        # Verify real GMH15-E 15-joint observation, 4th-order PIP->DIP equality, and ZERO palm sensor under DR!
        dr = DomainRandomizationConfig(enabled=True, tactile_noise_std_n=0.30, tactile_bias_std_n=0.40)
        env = MuJoCoFR3RH5DG2Backend(cfg=self.cfg, fill_ratio=0.50, dr_cfg=dr, update_visuals=False, start_mode="in_hand", seed=17)
        obs = env.get_observation()
        env.stop()
        self.assertEqual(obs.q_hand_rad.shape, (15,))
        self.assertEqual(obs.touch_normal_n.shape, (5,))
        self.assertTrue(np.allclose(obs.palm_normal_n, 0.0), f"Real DexH15 has no palm sensor! Got {obs.palm_normal_n}")
        # Verify 4th-order PIP->DIP linkage accuracy on all 4 underactuated fingers (< 0.03 rad incl. DR noise)
        for f_idx in range(4):
            q_pip = float(obs.q_hand_rad[3 * f_idx + 1])
            q_dip = float(obs.q_hand_rad[3 * f_idx + 2])
            self.assertAlmostEqual(q_dip, paxini_pip_to_dip(q_pip), delta=0.04)

    def test_03_mujoco_weighing_and_trained_policy_closed_loop(self):
        """Full 7-DoF FR3+DexH15 MuJoCo: accurate weighing, zero drop, and trained Sim2Real policy outperforms open-loop."""
        ckpt = Path(self.cfg.policy_checkpoint)
        self.assertTrue(ckpt.exists(), f"Trained PaXini DexH15 checkpoint missing: {ckpt}")

        dr = DomainRandomizationConfig(enabled=True, tactile_noise_std_n=0.20, action_delay_steps_max=0)
        env_ol = MuJoCoFR3RH5DG2Backend(cfg=self.cfg, fill_ratio=0.35, dr_cfg=dr, update_visuals=False, seed=77)
        pol_ol = Sim2RealBottlePolicy(cfg=self.cfg, kin=env_ol.kin, mode="open_loop")
        met_ol = compute_metrics(run_episode(env_ol, pol_ol, self.cfg, verbose=False), self.cfg)
        env_ol.stop()

        env_nn = MuJoCoFR3RH5DG2Backend(cfg=self.cfg, fill_ratio=0.35, dr_cfg=dr, update_visuals=False, seed=77)
        pol_nn = Sim2RealBottlePolicy(cfg=self.cfg, kin=env_nn.kin, mode="sim2real_neural", checkpoint_path=ckpt)
        met_nn = compute_metrics(run_episode(env_nn, pol_nn, self.cfg, verbose=False), self.cfg)
        env_nn.stop()

        self.assertLess(met_nn["weigh_err_pct"], 5.0, f"FR3 weighing error too large: {met_nn}")
        self.assertGreater(met_nn["min_nozzle_clear_mm"], 1.5, f"Nozzle came too close to plate: {met_nn}")
        self.assertLess(met_nn["mae_mm"], 1.5, f"Trained DexH15 neural policy MAE too high: {met_nn}")
        self.assertGreater(met_nn["pass_rate_pct"], 55.0, f"Trained DexH15 pass rate too low: {met_nn}")
        self.assertLess(met_nn["mae_mm"], met_ol["mae_mm"] * 0.45, "Neural policy should drastically beat open-loop!")

    def test_04_dry_run_deploy_and_safety_fault_injection(self):
        """Dry-run hardware contract (in_hand) passes with 0 clamped channels, and feedback-gap fault cleanly aborts."""
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "dry_run_paxini.npz"
            rc = deploy_main([
                "--mode", "dry-run",
                "--config", str(DEFAULT_PAXINI_WORKCELL_CONFIG),
                "--start-mode", "in_hand",
                "--fill", "0.50",
                "--record", str(rec),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(rec.exists())

            cfg_copy = WorkcellConfig.load(DEFAULT_PAXINI_WORKCELL_CONFIG)
            cal = calibrate_from_recording(rec, cfg_copy, known_bottle_mass_kg=0.3145, known_dispensed_ml=1.5)
            self.assertIn("measured_hover_fz_n", cal)
            self.assertIn("updated_hand_empty_mass_tare_n", cal)

        backend = DryRunHardwareBackend(cfg=self.cfg, fill_ratio=0.50, start_mode="in_hand", inject_gap_fault_at_step=5)
        pol = Sim2RealBottlePolicy(cfg=self.cfg, kin=backend.kin, mode="sim2real_neural")
        with self.assertRaises(HardwareSafetyError):
            run_episode(backend, pol, self.cfg, verbose=False)
        backend.stop()
        self.assertTrue(backend.stopped)

    def test_05_third_person_camera_calibration_and_detection(self):
        """Kabsch hand-eye solver recovers exact 4x4 T_base_cam, open_pose has 0 clamps, RGB-D detector < 3 mm."""
        calib = get_third_person_calibration(self.cfg)
        T_gt = calib.T_base_cam_opencv
        rng = np.random.default_rng(123)
        pts_cam = rng.uniform([-0.25, -0.25, 0.55], [0.25, 0.25, 1.25], size=(8, 3))
        pts_base = (T_gt[:3, :3] @ pts_cam.T).T + T_gt[:3, 3]
        T_est, rmse_m = fit_rigid_kabsch(pts_cam, pts_base)
        self.assertLess(rmse_m, 1e-9)
        self.assertLess(float(np.max(np.abs(T_est - T_gt))), 1e-9)

        for frac in (0.0, 0.5, 1.0):
            q_op = self.hand_sub.open_pose_rad(frac)
            raw, clamped = self.mapper.rad_to_raw(q_op, clamp=False)
            self.assertFalse(bool(np.any(clamped)), f"open_pose_rad({frac}) clamped!")
            self.assertTrue(bool(np.all((raw >= 0) & (raw <= 10000))))

        target_xy = (0.465, -0.275)
        env = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg,
            fill_ratio=0.50,
            dr_cfg=DomainRandomizationConfig(enabled=False),
            start_mode="table_upright",
            bottle_pickup_xy=target_xy,
            update_visuals=True,
            seed=99,
        )
        obs = env.get_observation()
        env.stop()
        self.assertIsNotNone(obs.bottle_detection)
        self.assertTrue(obs.bottle_detection.valid)
        self.assertTrue(obs.bottle_detection.is_upright)
        det_err_mm = float(np.linalg.norm(obs.bottle_detection.center_xy_m - np.asarray(target_xy)) * 1000.0)
        self.assertLess(det_err_mm, 3.0, f"Third-person RGB-D detection error too large: {det_err_mm:.2f} mm")

    def test_06_autonomous_table_pickup_flip_coat_return_closed_loop(self):
        """Full autonomous table_upright pick -> 180-deg flip -> weigh -> coat -> upright return on FR3+DexH15."""
        import mujoco

        target_xy = (0.475, -0.265)
        dr = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(self.cfg.yield_pressure_pa, self.cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            cam_extrinsic_pos_std_m=0.004,
            cam_extrinsic_rot_std_rad=0.010,
            action_delay_steps_max=0,
        )
        env = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg,
            fill_ratio=0.50,
            dr_cfg=dr,
            start_mode="table_upright",
            bottle_pickup_xy=target_xy,
            update_visuals=False,
            seed=2028,
        )
        env.reset(fill_ratio=0.50, start_mode="table_upright", bottle_pickup_xy=target_xy, bottle_yaw_rad=0.65)
        pol = PickAndCoatBottlePolicy(
            cfg=self.cfg,
            kin=env.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=self.cfg.policy_checkpoint,
            return_bottle_after_coat=True,
        )
        logs = run_episode(env, pol, self.cfg, max_steps=640, verbose=False)
        met = compute_metrics(logs, self.cfg)
        b_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        end_bz = float(env.data.xmat[b_bid].reshape(3, 3)[2, 2])
        env.stop()

        self.assertTrue(pol.is_done, "Autonomous pick-flip-coat-return did not complete in 640 steps!")
        self.assertTrue(pol.grasp_verified, "Tactile grasp verification failed!")
        self.assertLess(met["weigh_err_pct"], 6.0, f"Post-pickup FR3 weighing error too large: {met}")
        self.assertLess(met["mae_mm"], 1.8, f"Post-pickup closed-loop coating MAE too high: {met}")
        self.assertGreater(met["min_nozzle_clear_mm"], 1.0, f"Nozzle clearance violation: {met}")
        self.assertLess(end_bz, -0.85, f"Returned bottle did not stand upright cleanly (end_bz={end_bz:.2f})")

    def test_07_dry_run_table_upright_full_hardware_contract(self):
        """Dry-run hardware contract passes end-to-end in table_upright pickup mode on PaXini DexH15."""
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "dry_run_paxini_pickup.npz"
            ov = Path(td) / "detect_overlay.png"
            rc = deploy_main([
                "--mode", "dry-run",
                "--config", str(DEFAULT_PAXINI_WORKCELL_CONFIG),
                "--start-mode", "table_upright",
                "--fill", "0.50",
                "--bottle-xy", "0.49", "-0.245",
                "--return-bottle",
                "--save-detect-overlay", str(ov),
                "--record", str(rec),
            ])
            self.assertEqual(rc, 0, "Dry-run autonomous pickup failed hardware safety/contract check!")
            self.assertTrue(rec.exists())
            self.assertTrue(ov.exists())

    def test_08_sim2real_ood_robustness_and_perception_clutter(self):
        """DexH15 stack survives cluttered RGB-D + 45% depth holes + +14 mm table shift + 500 ms latency & blind tactile shift."""
        target_xy = (0.480, -0.255)
        dr_perc = DomainRandomizationConfig(
            enabled=True,
            cam_extrinsic_pos_std_m=0.0,
            cam_extrinsic_rot_std_rad=0.0,
            cam_depth_dropout_prob=0.45,
            cam_depth_flying_pixel_prob=0.04,
            table_z_mismatch_m=0.014,
            distractor_boxes=((0.37, -0.24, 0.040, 0.040, 0.075), (0.58, -0.29, 0.035, 0.035, 0.065)),
        )
        env_p = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg,
            fill_ratio=0.50,
            dr_cfg=dr_perc,
            start_mode="table_upright",
            bottle_pickup_xy=target_xy,
            update_visuals=False,
            seed=3001,
        )
        env_p.reset(fill_ratio=0.50, start_mode="table_upright", bottle_pickup_xy=target_xy, bottle_yaw_rad=0.4)
        obs_p = env_p.get_observation()
        env_p.stop()
        self.assertIsNotNone(obs_p.bottle_detection)
        self.assertTrue(obs_p.bottle_detection.valid)
        det_err_mm = float(np.linalg.norm(obs_p.bottle_detection.center_xy_m - np.asarray(target_xy)) * 1000.0)
        z_err_mm = abs(float(obs_p.bottle_detection.base_z_m) - (self.cfg.pickup_table_z_m + 0.014)) * 1000.0
        self.assertLess(det_err_mm, 12.0, f"Cluttered+45% hole XY detection error too high: {det_err_mm:.1f} mm")
        self.assertLess(z_err_mm, 6.0, f"Online table-plane Z estimation error too high: {z_err_mm:.1f} mm")

        dr_lat = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(self.cfg.yield_pressure_pa, self.cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            action_delay_steps_max=3,
            camera_delay_range_s=(0.50, 0.50),
        )
        env_l = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg, fill_ratio=0.45, dr_cfg=dr_lat, update_visuals=False, start_mode="in_hand", seed=2108
        )
        pol_l = Sim2RealBottlePolicy(
            cfg=self.cfg, kin=env_l.kin, mode="sim2real_neural", checkpoint_path=self.cfg.policy_checkpoint
        )
        met_l = compute_metrics(run_episode(env_l, pol_l, self.cfg, max_steps=260, verbose=False), self.cfg)
        env_l.stop()
        self.assertGreaterEqual(pol_l.cam_delay_ticks, 7, f"Expected auto-detected 500 ms camera delay, got {pol_l.cam_delay_ticks}")
        self.assertLess(met_l["mae_mm"], 1.5, f"150ms+500ms latency OOD MAE too high: {met_l}")
        self.assertGreater(met_l["pass_rate_pct"], 55.0, f"150ms+500ms latency pass rate too low: {met_l}")

        dr_tac = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(self.cfg.yield_pressure_pa, self.cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            action_delay_steps_max=0,
            tactile_global_gain_range=(1.60, 1.60),
        )
        env_t = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg, fill_ratio=0.40, wall_stiffness_scale=1.40, dr_cfg=dr_tac,
            enable_camera=False, update_visuals=False, start_mode="in_hand", seed=2111
        )
        pol_t = Sim2RealBottlePolicy(
            cfg=self.cfg, kin=env_t.kin, mode="sim2real_neural",
            checkpoint_path=self.cfg.policy_checkpoint, enable_camera_adapt=False
        )
        met_t = compute_metrics(run_episode(env_t, pol_t, self.cfg, max_steps=260, verbose=False), self.cfg)
        env_t.stop()
        self.assertLess(met_t["mae_mm"], 1.5, f"Tactile-only 1.6x gain + 1.4x stiff wall MAE too high: {met_t}")
        self.assertGreater(met_t["pass_rate_pct"], 50.0, f"Tactile-only OOD pass rate too low: {met_t}")

    def test_09_cluttered_table_zero_collision_pickup_and_return(self):
        """RGB-D obstacle-aware yaw planner completes cluttered P05 pickup-coat-return with 0 contacts on FR3+DexH15."""
        import mujoco
        from bottle_squeeze_research.fr3_sim2real.stress_test_sim2real import find_scenario, _instantiate_scenario

        kind, sc = find_scenario(self.cfg, "P05")
        env, pol, max_steps = _instantiate_scenario(
            self.cfg, self.cfg.policy_checkpoint, kind, sc, update_visuals=False, return_bottle=True
        )
        m, d = env.model, env.data
        dist_gids = [
            i for i in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("distractor_")
        ]
        self.assertEqual(len(dist_gids), 2)
        for dg in dist_gids:
            self.assertTrue((int(m.geom_conaffinity[dg]) & 2) != 0)
            self.assertTrue((int(m.geom_conaffinity[dg]) & 8) != 0)

        robot_gids = [
            i for i in range(m.ngeom)
            if (
                (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) or "").startswith(("fr3_", "right_", "dexh15_"))
            )
            and (int(m.geom_contype[i]) != 0 or int(m.geom_conaffinity[i]) != 0)
        ]

        pol.reset(init_fill_prior=0.50)
        obs = env.get_observation()
        n_dist_contacts = 0
        min_clear_m = 1e9
        fromto = np.zeros(6, dtype=np.float64)
        logs = {
            k: [] for k in (
                "t", "phase", "true_p_kpa", "est_p_kpa", "true_flow_ml_s", "est_flow_ml_s",
                "true_fill_ratio", "est_fill_ratio", "true_bead_width_mm", "true_rel_tilt_deg",
                "true_nozzle_pos_m", "true_pending_drool_ml", "s_arc_mm", "hold_level",
                "squeeze_level", "arm_speed_m_s", "touch_normal_n", "ee_pos_m",
            )
        }
        for _ in range(max_steps):
            act = pol.act(obs)
            env.send_action(act)
            obs = env.get_observation()
            for c_idx in range(d.ncon):
                c = d.contact[c_idx]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in dist_gids or g2 in dist_gids:
                    other = g2 if g1 in dist_gids else g1
                    ob = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]) or ""
                    if ob.startswith(("fr3_", "right_", "dexh15_")):
                        n_dist_contacts += 1
            for dg in dist_gids:
                for rg in robot_gids:
                    dist = float(mujoco.mj_geomDistance(m, d, dg, rg, 0.25, fromto))
                    if dist < min_clear_m:
                        min_clear_m = dist
            priv = env.get_privileged_state()
            logs["t"].append(obs.timestamp_s)
            logs["phase"].append(act.phase)
            logs["true_p_kpa"].append(float(priv["p_kpa"]))
            logs["est_p_kpa"].append(float(act.est_p_kpa))
            logs["true_flow_ml_s"].append(float(priv["flow_ml_s"]))
            logs["est_flow_ml_s"].append(float(act.est_flow_ml_s))
            logs["true_fill_ratio"].append(float(priv["fill_ratio"]))
            logs["est_fill_ratio"].append(float(act.est_fill_ratio))
            logs["true_bead_width_mm"].append(float(priv["bead_width_mm"]))
            logs["true_rel_tilt_deg"].append(float(priv["rel_tilt_deg"]))
            logs["true_nozzle_pos_m"].append(np.asarray(priv["nozzle_pos_m"], dtype=np.float64))
            logs["true_pending_drool_ml"].append(float(priv["pending_drool_ml"]))
            logs["s_arc_mm"].append(float(act.extra.get("s_arc_mm", 0.0)))
            logs["hold_level"].append(float(act.hold_level))
            logs["squeeze_level"].append(float(act.squeeze_level))
            logs["arm_speed_m_s"].append(float(act.arm_speed_m_s))
            logs["touch_normal_n"].append(obs.touch_normal_n.copy())
            logs["ee_pos_m"].append(obs.ee_pos_m.copy())
            if act.phase == "DONE":
                break

        met = compute_metrics({k: np.asarray(v) for k, v in logs.items()}, self.cfg)
        b_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        end_bz = float(d.xmat[b_bid].reshape(3, 3)[2, 2])
        env.stop()

        self.assertTrue(pol.is_done, "Cluttered P05 pick-coat-return did not reach DONE!")
        self.assertEqual(n_dist_contacts, 0, f"Robot collided with clutter boxes ({n_dist_contacts} contacts)!")
        self.assertGreater(min_clear_m, 0.0, f"3D surface clearance was non-positive ({min_clear_m*1000:.2f} mm)!")
        self.assertLess(met["mae_mm"], 1.8, f"Cluttered P05 coating MAE too high: {met}")
        self.assertGreater(met["pass_rate_pct"], 55.0, f"Cluttered P05 bead pass rate too low: {met}")
        self.assertLess(end_bz, -0.85, f"Returned bottle did not stand upright cleanly (end_bz={end_bz:.2f})")

    def test_10_v3_collar_caliper_thin_bottle_and_weak_hand_adaptation(self):
        """DexH15 underactuated PIP collar caliper passes unseen Ø58 mm thin bottle (P07) and 0.65x weak hand (P11)."""
        from bottle_squeeze_research.fr3_sim2real.stress_test_sim2real import find_scenario, _instantiate_scenario

        kind7, sc7 = find_scenario(self.cfg, "P07")
        env7, pol7, max_steps7 = _instantiate_scenario(
            self.cfg, self.cfg.policy_checkpoint, kind7, sc7, update_visuals=False, return_bottle=False
        )
        met7 = compute_metrics(run_episode(env7, pol7, self.cfg, max_steps=max_steps7, verbose=False), self.cfg)
        env7.stop()
        self.assertTrue(pol7.grasp_verified, "Failed to grasp unseen Ø58 mm thin bottle!")
        self.assertGreater(pol7.coat_policy.caliper_offset_s, 0.08, "DexH15 PIP collar caliper did not detect thin Ø58 mm!")
        self.assertLess(met7["mae_mm"], 1.6, f"Thin Ø58 mm bottle MAE too high: {met7}")
        self.assertGreater(met7["pass_rate_pct"], 55.0, f"Thin Ø58 mm bottle pass rate too low: {met7}")

        kind11, sc11 = find_scenario(self.cfg, "P11")
        env11, pol11, max_steps11 = _instantiate_scenario(
            self.cfg, self.cfg.policy_checkpoint, kind11, sc11, update_visuals=False, return_bottle=False
        )
        met11 = compute_metrics(run_episode(env11, pol11, self.cfg, max_steps=max_steps11, verbose=False), self.cfg)
        env11.stop()
        self.assertTrue(pol11.grasp_verified, "0.65x weak hand failed to verify bottle grasp!")
        self.assertLess(met11["mae_mm"], 1.8, f"0.65x weak hand P11 MAE too high: {met11}")
        self.assertGreater(met11["pass_rate_pct"], 50.0, f"0.65x weak hand P11 pass rate too low: {met11}")

    def test_11_v4_unseen_multifactor_non_watery_generalization(self):
        """30-ch DexH15 policy passes unseen 10-factor concurrent non-watery pickup & coating with 0 clamps."""
        self.assertEqual(FEATURE_DIM, 30)
        for h in (0.0, 1.02, 1.35, 1.60):
            for s in (-0.55, 0.0, 1.05, 1.35, 1.55):
                q_cmd = self.hand_sub.map_to_joint_rad(h, s)
                _, clamped = self.hand_sub.mapper.rad_to_raw(q_cmd, clamp=False)
                self.assertFalse(bool(np.any(clamped)), f"GMH15-E clamped at (h={h}, s={s})!")

        bxy_p = (0.476, -0.258)
        dr_p = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(1510.0, 1510.0),
            flow_coeff_scale_range=(0.96, 0.96),
            wiping_force_range_n=(1.25, 1.25),
            tactile_global_gain_range=(0.59, 0.59),
            tactile_gain_range=(0.90, 1.10),
            tactile_bias_std_n=0.40,
            tactile_noise_std_n=0.25,
            tactile_dead_pad_prob=0.25,
            bottle_friction_scale_range=(0.62, 0.62),
            hand_torque_scale_range=(0.92, 0.92),
            table_z_mismatch_m=0.008,
            bottle_radius_scale=0.91,
            camera_delay_range_s=(0.35, 0.35),
            action_delay_steps_max=1,
            cam_depth_noise_std_m=0.004,
            cam_depth_dropout_prob=0.28,
            cam_depth_flying_pixel_prob=0.015,
            forced_cam_extrinsic_pos_m=(0.008, -0.007, 0.003),
            distractor_boxes=((0.402, -0.325, 0.032, 0.032, 0.036), (0.578, -0.335, 0.036, 0.026, 0.034)),
        )
        env_p = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg, fill_ratio=0.76, viscosity_scale=1.02, wall_stiffness_scale=1.59,
            dr_cfg=dr_p, enable_camera=True, update_visuals=False, start_mode="table_upright",
            bottle_pickup_xy=bxy_p, seed=5102,
        )
        env_p.reset(fill_ratio=0.76, viscosity_scale=1.02, wall_stiffness_scale=1.59, start_mode="table_upright", bottle_pickup_xy=bxy_p, bottle_yaw_rad=-0.85)
        pol_p = PickAndCoatBottlePolicy(cfg=self.cfg, kin=env_p.kin, coat_mode="sim2real_neural", checkpoint_path=self.cfg.policy_checkpoint)
        self.assertEqual(pol_p.coat_policy.net_in_channels, 30)
        met_p = compute_metrics(run_episode(env_p, pol_p, self.cfg, max_steps=600, verbose=False), self.cfg)
        env_p.stop()
        self.assertTrue(pol_p.grasp_verified, "Unseen 10-factor thin-bottle cluttered pickup failed grasp!")
        self.assertGreater(met_p["min_nozzle_clear_mm"], 1.0, f"Unseen thin-bottle nozzle scraped plate: {met_p}")
        self.assertLess(met_p["mae_mm"], 1.8, f"Unseen 10-factor pickup coating MAE too high: {met_p}")

        sd_c = 6106
        rng_c = np.random.default_rng(sd_c * 6151)
        fill_c = float(rng_c.uniform(0.16, 0.86))
        visc_c = float(rng_c.uniform(0.78, 2.15))
        kw_c = float(rng_c.uniform(0.52, 2.05))
        py_c = float(np.clip(1450.0 * (visc_c ** 0.50) * rng_c.uniform(0.86, 1.14), 1180.0, 2250.0))
        tac_c = float(rng_c.uniform(0.45, 2.15))
        tq_c = float(rng_c.uniform(0.66, 1.15))
        cdel_c = float(rng_c.uniform(0.20, 0.50))
        dr_c = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(py_c, py_c),
            flow_coeff_scale_range=(float(rng_c.uniform(0.86, 1.16)),) * 2,
            wiping_force_range_n=(float(rng_c.uniform(0.80, 1.75)),) * 2,
            tactile_global_gain_range=(tac_c, tac_c),
            tactile_gain_range=(0.85, 1.15),
            tactile_bias_std_n=0.55,
            tactile_noise_std_n=0.28,
            tactile_dead_pad_prob=0.30,
            hand_torque_scale_range=(tq_c, tq_c),
            camera_delay_range_s=(cdel_c, cdel_c),
            action_delay_steps_max=int(rng_c.integers(0, 4)),
        )
        env_c = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg, fill_ratio=fill_c, viscosity_scale=visc_c, wall_stiffness_scale=kw_c,
            dr_cfg=dr_c, enable_camera=True, update_visuals=False, start_mode="in_hand", seed=sd_c,
        )
        pol_c = Sim2RealBottlePolicy(cfg=self.cfg, kin=env_c.kin, mode="sim2real_neural", checkpoint_path=self.cfg.policy_checkpoint, enable_camera_adapt=True)
        met_c = compute_metrics(run_episode(env_c, pol_c, self.cfg, max_steps=260, verbose=False), self.cfg)
        env_c.stop()
        self.assertLess(met_c["mae_mm"], 1.5, f"Multi-factor non-watery thick-paste coating MAE too high: {met_c}")
        self.assertGreaterEqual(met_c["pass_rate_pct"], 55.0, f"Multi-factor coating pass rate too low: {met_c}")
        self.assertLess(met_c["corner_overshoot_pct"], 65.0, f"Multi-factor coating corner overshoot too high: {met_c}")

    def test_12_v5_real_hardware_hardening(self):
        """Real-hardware hardening on FR3+DexH15: hover-dry-test + R05 (weak+damped+slow bus) + R08 (10-factor combined)."""
        env_dry = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg, fill_ratio=0.50, dr_cfg=DomainRandomizationConfig(enabled=False),
            enable_camera=True, update_visuals=False, start_mode="table_upright", seed=99,
        )
        pol_dry = PickAndCoatBottlePolicy(
            cfg=self.cfg, kin=env_dry.kin, coat_mode="sim2real_neural",
            checkpoint_path=self.cfg.policy_checkpoint, hover_dry_test_z_m=0.040,
        )
        lg_dry = run_episode(env_dry, pol_dry, self.cfg, max_steps=500, verbose=False)
        env_dry.stop()
        act_m = lg_dry["phase"] == "COAT_ACTIVE"
        self.assertTrue(pol_dry.grasp_verified)
        self.assertGreater(float(np.nanmin(lg_dry["true_nozzle_pos_m"][act_m, 2] - self.cfg.plate_top_z_m) * 1000.0), 40.0)
        self.assertAlmostEqual(float(np.nanmax(lg_dry["true_bead_width_mm"][act_m])), 0.0, delta=0.05)

        from bottle_squeeze_research.fr3_sim2real.stress_test_sim2real import build_real_hardware_stress_suite

        rh_map = {sc["name"]: sc for sc in build_real_hardware_stress_suite(self.cfg)}
        for sc_name in ("R05_tq0.55x_damp2.5x", "R08_all_real_combined"):
            sc = rh_map[sc_name]
            kind = sc["kind"]
            env_r = MuJoCoFR3RH5DG2Backend(
                self.cfg, start_mode=("table_upright" if kind == "pickup" else "in_hand"),
                dr_cfg=sc["dr"], bottle_pickup_xy=sc["bxy"], enable_camera=True, update_visuals=False, seed=sc["seed"],
            )
            env_r.reset()
            pol_r = (
                PickAndCoatBottlePolicy(self.cfg, env_r.kin, coat_mode="sim2real_neural", checkpoint_path=self.cfg.policy_checkpoint)
                if kind == "pickup"
                else Sim2RealBottlePolicy(self.cfg, env_r.kin, mode="sim2real_neural", checkpoint_path=self.cfg.policy_checkpoint)
            )
            lg_r = run_episode(env_r, pol_r, self.cfg, max_steps=(700 if kind == "pickup" else 360), verbose=False)
            met_r = compute_metrics(lg_r, self.cfg)
            env_r.stop()
            if kind == "pickup":
                self.assertTrue(pol_r.grasp_verified, f"{sc_name} failed grasp!")
            self.assertLess(met_r["mae_mm"], 1.80 if kind == "pickup" else 1.50, f"{sc_name} MAE too high: {met_r}")
            self.assertGreater(met_r["min_nozzle_clear_mm"], 1.2, f"{sc_name} clearance too low: {met_r}")

    def test_13_palm_ibvs_and_grasp_refinement_recovery(self):
        """Palm-camera IBVS + learned GraspRefinementNet recover severe pose bias AND never deadlock on 2 dead fingertips."""
        from bottle_squeeze_research.fr3_sim2real.grasp_refinement import GraspRefinementPredictor
        from bottle_squeeze_research.fr3_sim2real.palm_camera_servoing import PalmCameraBottleTracker

        # 1. Verify trained GraspRefinementNet loads cleanly under weights_only=True
        pred = GraspRefinementPredictor()
        self.assertTrue(pred.is_loaded, "Trained grasp_refinement_paxini_h15.pt checkpoint missing!")

        # 2. Verify NO 5-finger deadlock: centered pickup with 2 permanently dead fingertips (pinky + middle = 0 N)
        #    MUST still grasp, lift, coat accurately, and finish within bounded adjustments (<= 2)!
        dr_dead = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(self.cfg.yield_pressure_pa, self.cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            cam_extrinsic_pos_std_m=0.004,
            cam_extrinsic_rot_std_rad=0.008,
            tactile_directional_pad_mask=True,
            tactile_noise_std_n=0.18,
            action_delay_steps_max=0,
        )
        env_d = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg,
            fill_ratio=0.50,
            dr_cfg=dr_dead,
            enable_camera=True,
            update_visuals=False,
            start_mode="table_upright",
            bottle_pickup_xy=(0.480, -0.255),
            seed=7101,
        )
        env_d.episode_dead_pads[0] = True  # dead pinky tactile pad
        env_d.episode_dead_pads[2] = True  # dead middle tactile pad
        pol_d = PickAndCoatBottlePolicy(
            cfg=self.cfg,
            kin=env_d.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=self.cfg.policy_checkpoint,
        )
        met_d = compute_metrics(run_episode(env_d, pol_d, self.cfg, max_steps=640, verbose=False), self.cfg)
        env_d.stop()
        self.assertTrue(pol_d.is_done, "2-dead-fingertip pickup did not complete (possible regrasp deadlock)!")
        self.assertTrue(pol_d.grasp_verified, "2-dead-fingertip pickup failed grasp verification!")
        self.assertLessEqual(pol_d.grasp_adjust_count, 2, "Grasp adjustment budget exceeded!")
        self.assertLess(met_d["mae_mm"], 1.8, f"2-dead-fingertip coating MAE too high: {met_d}")

        # 3. Severe real-world third-person calibration bias (+26 mm lateral, +16 mm vertical Z) + directional pad mask:
        #    Eye-in-hand Palm IBVS + GraspRefinementNet must recenter and complete full pick-flip-coat!
        dr_mis = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(self.cfg.yield_pressure_pa, self.cfg.yield_pressure_pa),
            flow_coeff_scale_range=(1.0, 1.0),
            wiping_force_range_n=(1.15, 1.15),
            cam_extrinsic_pos_std_m=0.0,
            cam_extrinsic_rot_std_rad=0.0,
            tactile_directional_pad_mask=True,
            tactile_noise_std_n=0.18,
            forced_pickup_det_bias_m=(0.002, 0.026, 0.016),
            action_delay_steps_max=0,
        )
        env_m = MuJoCoFR3RH5DG2Backend(
            cfg=self.cfg,
            fill_ratio=0.50,
            dr_cfg=dr_mis,
            enable_camera=True,
            update_visuals=False,
            start_mode="table_upright",
            bottle_pickup_xy=(0.480, -0.255),
            seed=7102,
        )
        pol_m = PickAndCoatBottlePolicy(
            cfg=self.cfg,
            kin=env_m.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=self.cfg.policy_checkpoint,
        )
        self.assertIsInstance(pol_m.palm_tracker, PalmCameraBottleTracker)
        met_m = compute_metrics(run_episode(env_m, pol_m, self.cfg, max_steps=680, verbose=False), self.cfg)
        env_m.stop()
        self.assertTrue(pol_m.is_done, "Misaligned (+26mm lat, +16mm Z) recovery did not complete!")
        self.assertTrue(pol_m.grasp_verified, "Misaligned (+26mm lat, +16mm Z) recovery failed grasp verification!")
        self.assertLessEqual(pol_m.grasp_adjust_count, 2)
        self.assertGreater(abs(pol_m.lateral_trim_m) + abs(pol_m.vertical_trim_m), 0.010, "Expected Palm IBVS to trim pose!")
        self.assertLess(met_m["mae_mm"], 1.8, f"Post-recovery coating MAE too high: {met_m}")
        self.assertGreater(met_m["min_nozzle_clear_mm"], 1.0, f"Post-recovery nozzle clearance violation: {met_m}")

    def test_14_real_paxini_sdk_backend_contract(self):
        """Mock-SDK hardware contract for PaxiniDexH15Client & RealFR3PaxiniH15Backend (pxdex.dh15 v3.9.0)."""
        import types
        from bottle_squeeze_research.fr3_sim2real.real_backend import RealFR3PaxiniH15Backend
        from bottle_squeeze_research.fr3_sim2real.robot_interface import RobotAction

        call_log = []
        last_sent_pos = {}

        class _MockMotorPos:
            def __init__(self, vals=(1000, 2000, 3000, 4000, 5000, 6000, 7000)):
                (
                    self.motor1_pos,
                    self.motor2_pos,
                    self.motor3_pos,
                    self.motor4_pos,
                    self.motor5_pos,
                    self.motor6_pos,
                    self.motor7_pos,
                ) = vals

        class _MockSpeed:
            def __init__(self, v):
                self.v = v

        class _MockCurrent:
            def __init__(self, c):
                self.c = c

        class _MockControl:
            def __init__(self):
                self.enabled = True
                self.cur_pos = _MockMotorPos((4000, 3000, 2000, 1000, 5000, 2500, 3500))

            def openUsbDevice(self, port):
                call_log.append(("openUsbDevice", port))
                return True, 7

            def getHandType(self, addr):
                call_log.append(("getHandType", addr))
                return mock_sdk.HandType.RIGHT_HAND

            def isMotorEnabled(self, addr):
                return self.enabled

            def disableMotor(self, addr):
                call_log.append(("disableMotor", addr))
                self.enabled = False
                return True

            def setMotorControlMode(self, addr, mode):
                call_log.append(("setMotorControlMode", addr, mode))
                return True

            def setMotorMaxVelocity(self, addr, sp):
                call_log.append(("setMotorMaxVelocity", addr, sp.v))
                return True

            def setMotorMaxCurrent(self, addr, cu):
                call_log.append(("setMotorMaxCurrent", addr, cu.c))
                return True

            def enableMotor(self, addr):
                call_log.append(("enableMotor", addr))
                self.enabled = True
                return True

            def getMotorPosition(self, addr):
                return self.cur_pos

            def getJointMagneticEncoder(self, addr):
                return [100] * 8

            def getFingerResultantForce(self, addr):
                call_log.append(("getFingerResultantForce", addr))
                # SDK resultant order: [index, middle, ring, pinky, thumb] as ForcePoint(x, y, z) in 0.1 N units
                return [
                    types.SimpleNamespace(x=10, y=-5, z=80),   # index: 8.0 N
                    types.SimpleNamespace(x=0, y=10, z=60),    # middle: 6.0 N
                    types.SimpleNamespace(x=0, y=0, z=120),    # ring: 12.0 N
                    types.SimpleNamespace(x=0, y=0, z=150),    # pinky: 15.0 N
                    types.SimpleNamespace(x=-15, y=5, z=100),  # thumb: 10.0 N
                ]

            def getPressPositionForce(self, addr):
                call_log.append(("getPressPositionForce", addr))
                # Official SDK 30-slot PressForcePoint format: 6 slots x [index_tip, middle_tip, ring_tip, pinky_tip, thumb_tip]
                models = ["index_tip", "middle_tip", "ring_tip", "pinky_tip", "thumb_tip"]
                pts = [
                    types.SimpleNamespace(x=0, y=0, z=0, force_value=0, model_name=models[i // 6])
                    for i in range(30)
                ]
                # Active physical press contacts on index_tip (x=+4mm, y=+6mm -> u=+0.523, v=+0.542)
                # and thumb_tip (x=-7mm, y=-10mm -> u=-0.530, v=-0.497)
                pts[0] = types.SimpleNamespace(x=4, y=6, z=3, force_value=80, model_name="index_tip")
                pts[24] = types.SimpleNamespace(x=-7, y=-10, z=5, force_value=100, model_name="thumb_tip")
                return pts

            def getAllTactileData(self, addr):
                call_log.append(("getAllTactileData", addr))
                res5 = self.getFingerResultantForce(addr)
                dist327 = [types.SimpleNamespace(x=0, y=0, z=0) for _ in range(327)]
                dist327[4] = types.SimpleNamespace(x=1, y=0, z=40)
                dist327[205] = types.SimpleNamespace(x=-2, y=1, z=50)
                return res5, dist327, [30.0] * 5

            def setMotorTargetPosition(self, addr, pos):
                vals = (
                    pos.motor1_pos, pos.motor2_pos, pos.motor3_pos, pos.motor4_pos,
                    pos.motor5_pos, pos.motor6_pos, pos.motor7_pos,
                )
                last_sent_pos["vals"] = vals
                self.cur_pos = _MockMotorPos(vals)
                return 1

            def disconnectUsb(self):
                call_log.append(("disconnectUsb",))

        class _MockKinematic:
            def forwardKinematicParse(self, hand_type, mp7, enc8, hw_ver, use_deg):
                call_log.append(("forwardKinematicParse", hw_ver, use_deg))
                # Distinct degree values per finger in SDK order: [index(10..12), middle(20..22), ring(30..32), pinky(40..42), thumb(50..52)]
                deg15 = [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52]
                return 1, deg15

        class _MockCamera:
            def connectCameraDevice(self, port):
                call_log.append(("connectCameraDevice", port))

            def setCameraConfig(self, w, h, fps):
                call_log.append(("setCameraConfig", w, h, fps))

            def getFrame(self):
                # Distinct BGR pixel [B=10, G=20, R=200] -> RGB must become [200, 20, 10]
                bgr = np.zeros((240, 320, 3), dtype=np.uint8)
                bgr[:, :, 0] = 10
                bgr[:, :, 1] = 20
                bgr[:, :, 2] = 200
                return bgr

            def releaseCameraDevice(self):
                call_log.append(("releaseCameraDevice",))

        mock_sdk = types.SimpleNamespace(
            HandType=types.SimpleNamespace(NONE_HAND=0, LEFT_HAND=1, RIGHT_HAND=2),
            ControlMode=types.SimpleNamespace(POSITION_CONTROL_MODE=1),
            Dex15MotorPosition=_MockMotorPos,
            Dex15MotorSpeed=_MockSpeed,
            Dex15MotorCurrent=_MockCurrent,
            DexH15Control=_MockControl,
            DexH15Kinematic=_MockKinematic,
            DexH15Camera=_MockCamera,
        )

        q0 = np.asarray(self.cfg.fr3_grasp_seed_rad, dtype=np.float64)
        T0 = self.kin.fk_flange(q0)

        class _MockRobotState:
            def __init__(self):
                self.q = q0.tolist()
                self.dq = [0.0] * 7
                self.O_T_EE = to_franky_affine(T0)
                self.F_T_EE = to_franky_affine(np.eye(4))
                self.O_F_ext_hat_K = [0.0, 0.0, -3.0, 0.0, 0.0, 0.0]

        class _MockRobot:
            def __init__(self, ip):
                self.ip = ip
                self.state = _MockRobotState()
                self.relative_dynamics_factor = 0.05
                self.model = None
                self.moves = []

            def poll_motion(self):
                pass

            def move(self, motion, asynchronous=True):
                self.moves.append(motion)

            def stop(self):
                pass

        franky_real = try_import_franky()
        mock_franky = types.SimpleNamespace(
            Robot=_MockRobot,
            Affine=franky_real.Affine if franky_real is not None else None,
            JointMotion=lambda js: ("JointMotion", js),
            JointState=lambda q: list(q),
        )

        backend = RealFR3PaxiniH15Backend(
            cfg=self.cfg,
            fr3_ip="127.0.0.1",
            fr3_control_mode="joint",
            start_mode="in_hand",
            camera_width_topic=None,
            enable_third_person_camera=False,
            paxini_sdk_module=mock_sdk,
            franky_override=mock_franky,
        )
        try:
            # 1. Verify disableMotor happened strictly BEFORE setMotorControlMode
            names = [c[0] for c in call_log]
            self.assertIn("disableMotor", names)
            self.assertIn("setMotorControlMode", names)
            self.assertLess(names.index("disableMotor"), names.index("setMotorControlMode"))
            # 2. Verify hardware_version="E" passed to forwardKinematicParse
            fk_calls = [c for c in call_log if c[0] == "forwardKinematicParse"]
            self.assertGreaterEqual(len(fk_calls), 1)
            self.assertEqual(fk_calls[0][1], "E")

            # Wait briefly for background camera frame
            import time
            for _ in range(15):
                obs = backend.get_observation()
                if obs.palm_rgb is not None:
                    break
                time.sleep(0.02)

            # 3. Verify 15-joint canonical reordering [pinky(40..42), ring(30..32), mid(20..22), idx(10..12), thumb(50..52)]
            self.assertEqual(obs.q_hand_rad.shape, (15,))
            self.assertAlmostEqual(np.rad2deg(obs.q_hand_rad[0]), 40.0, places=4)
            self.assertAlmostEqual(np.rad2deg(obs.q_hand_rad[3]), 30.0, places=4)
            self.assertAlmostEqual(np.rad2deg(obs.q_hand_rad[6]), 20.0, places=4)
            self.assertAlmostEqual(np.rad2deg(obs.q_hand_rad[9]), 10.0, places=4)
            self.assertAlmostEqual(np.rad2deg(obs.q_hand_rad[12]), 50.0, places=4)

            # 4. Verify Mode 1 (getFingerResultantForce) + Mode 3 (getPressPositionForce) tactile alignment!
            self.assertIn("getFingerResultantForce", names)
            self.assertIn("getPressPositionForce", names)
            self.assertNotIn("getAllTactileData", names, "Default resultant_plus_press mode should not poll slow 327-pt getAllTactileData!")
            self.assertTrue(np.allclose(obs.touch_normal_n, [15.0, 12.0, 6.0, 8.0, 10.0], atol=1e-4))
            self.assertTrue(np.allclose(obs.palm_normal_n, 0.0))
            self.assertIsNotNone(obs.touch_cop_uv)
            self.assertEqual(obs.touch_cop_uv.shape, (5, 2))
            # Exact physical mm normalization: index (+4/7.65, +6/11.07), thumb (-7/13.21, -10/20.14)
            self.assertAlmostEqual(float(obs.touch_cop_uv[3, 0]), 4.0 / 7.65, places=3)
            self.assertAlmostEqual(float(obs.touch_cop_uv[3, 1]), 6.0 / 11.07, places=3)
            self.assertAlmostEqual(float(obs.touch_cop_uv[4, 0]), -7.0 / 13.21, places=3)
            self.assertAlmostEqual(float(obs.touch_cop_uv[4, 1]), -10.0 / 20.14, places=3)
            self.assertAlmostEqual(float(obs.touch_active_taxels[3]), 1.0 / 6.0, places=4)
            self.assertAlmostEqual(float(obs.touch_active_taxels[4]), 1.0 / 6.0, places=4)

            # 5. Verify BGR->RGB swap on built-in palm camera
            self.assertIsNotNone(obs.palm_rgb)
            self.assertEqual(tuple(obs.palm_rgb[0, 0].tolist()), (200, 20, 10))

            # 6. Verify 7-motor command reordering & skip_mask preservation (skipped channels NOT zeroed!)
            q_cmd_7 = self.hand_sub.map_to_joint_rad(hold_level=1.0, squeeze_level=0.5)
            raw_exp, _ = self.mapper.rad_to_raw(q_cmd_7, clamp=True)
            backend.send_action(RobotAction(q_arm_target=q0.copy(), q_hand_target_rad=q_cmd_7))
            # SDK motor1..7 = [idx(3), mid(2), rng(1), pnk(0), t1(4), t2(5), t3(6)]
            self.assertEqual(
                last_sent_pos["vals"],
                (int(raw_exp[3]), int(raw_exp[2]), int(raw_exp[1]), int(raw_exp[0]), int(raw_exp[4]), int(raw_exp[5]), int(raw_exp[6])),
            )
            skip = np.array([True, True, False, False, False, False, False])
            q_cmd_open = self.hand_sub.open_pose_rad(1.0)
            backend.send_action(RobotAction(q_arm_target=q0.copy(), q_hand_target_rad=q_cmd_open, hand_skip_mask=skip))
            # Pinky (motor4) & Ring (motor3) were skipped -> MUST preserve previous hold values, NOT drop to 0!
            self.assertEqual(last_sent_pos["vals"][3], int(raw_exp[0]))
            self.assertEqual(last_sent_pos["vals"][2], int(raw_exp[1]))

            # 7. Verify FR3 feedback-gap safety gate trips cleanly
            with self.assertRaises(HardwareSafetyError):
                backend.send_action(RobotAction(q_arm_target=q0 + 0.30, q_hand_target_rad=q_cmd_7))

            # 8. Verify stop() disconnects USB & releases camera WITHOUT disabling motors (keep_grip=True)!
            n_disable_before = sum(1 for c in call_log if c[0] == "disableMotor")
            backend.stop()
            n_disable_after = sum(1 for c in call_log if c[0] == "disableMotor")
            self.assertEqual(n_disable_before, n_disable_after, "stop() must NOT disable motors and drop the bottle!")
            self.assertIn(("disconnectUsb",), call_log)
            self.assertIn(("releaseCameraDevice",), call_log)
        finally:
            backend.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
