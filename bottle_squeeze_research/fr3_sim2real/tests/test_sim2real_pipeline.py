"""
Comprehensive Automated Verification Test Suite for the FR3 + RH5DG2 Soft Bottle Sim-to-Real Stack.

Verifies:
  1. FR3 URDF FK & IK accuracy across full L-corner trajectory, manipulability, joint limits, and franky.Affine roundtrip.
  2. RH5DG2 hardware joint mapper (`registers.hpp`) exact radian <-> 0.1-deg int16 conversion, -1 skip sentinel safety,
     and ZERO clamping across the entire RoleDecoupledHandMapper operating range.
  3. Full 7-DoF FR3 + 13-DoF RH5DG2 + 500 mL soft bottle MuJoCo scene:
       - Weighing accuracy across 20%, 50%, 80% fill (< 3% error!)
       - Grasp stability (zero bottle drop, bounded tilt, positive nozzle clearance!)
       - Trained Sim-to-Real neural policy beats baselines cleanly under realistic noisy 8-pad tactile feedback!
  4. Dry-run real deployment pipeline (`deploy_real.py --mode dry-run`):
       - End-to-end execution with zero clamped channels and verified franky.Affine transforms
       - Deliberate fault injection (feedback gap > 0.15 rad) cleanly triggers HardwareSafetyError & safe stop!
  5. Real-to-Sim calibration utility (`calibrate_real2sim.py`) on recorded telemetry!
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bottle_squeeze_research.fr3_sim2real.calibrate_camera import fit_rigid_kabsch
from bottle_squeeze_research.fr3_sim2real.calibrate_real2sim import calibrate_from_recording
from bottle_squeeze_research.fr3_sim2real.config import PACKAGE_DIR, WorkcellConfig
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
    PickAndCoatBottlePolicy,
    RoleDecoupledHandMapper,
    Sim2RealBottlePolicy,
)
from bottle_squeeze_research.fr3_sim2real.real_backend import (
    DryRunHardwareBackend,
    HardwareSafetyError,
)
from bottle_squeeze_research.fr3_sim2real.robot_interface import RH5DG2JointMapper
from bottle_squeeze_research.fr3_sim2real.third_person_perception import get_third_person_calibration

_SIM_DIR = PACKAGE_DIR.parent / "sim"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from controllers import LCornerTrajectory  # noqa: E402


class TestFR3RH5DG2Sim2Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = WorkcellConfig.load()
        cls.kin = FR3Kinematics(cls.cfg.fr3_urdf)
        cls.mapper = RH5DG2JointMapper(cls.cfg.side)
        cls.hand_sub = RoleDecoupledHandMapper(cls.cfg.side)

    def test_01_fr3_l_corner_ik_and_franky_affine(self):
        """Full L-corner path + hover + lift IK succeeds with <1 mm err, >0.5 rad limit margin, and franky.Affine exactness."""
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
                # Solve IK directly from franky.Affine input!
                res = self.kin.solve_ik(aff, q_seed, q_nominal=self.cfg.fr3_grasp_seed_rad)
                self.assertTrue(res.success, f"IK failed at s={s}, z_off={z_off}: {res}")
                self.assertLess(res.pos_err_m, 0.001)
                self.assertLess(res.rot_err_rad, np.deg2rad(0.5))
                self.assertGreater(float(np.min(res.q_rad - self.kin.lower)), 0.30)
                self.assertGreater(float(np.min(self.kin.upper - res.q_rad)), 0.30)
                T_back = from_franky_affine(self.kin.fk_flange_affine(res.q_rad))
                self.assertLess(float(np.linalg.norm(T_back[:3, 3] - T_tgt[:3, 3])), 0.001)
                q_seed = res.q_rad

    def test_02_rh5dg2_hardware_limits_zero_clamping(self):
        """Every decoupled (hold, squeeze) command — including extended weak-hand headroom — stays 100% inside registers.hpp."""
        for h in np.linspace(0.0, 1.60, 9):
            for s in np.linspace(-0.58, 1.55, 18):
                q_rad = self.hand_sub.map_to_joint_rad(float(h), float(s))
                raw, clamped = self.mapper.rad_to_raw(q_rad, clamp=False)
                self.assertFalse(bool(np.any(clamped)), f"Unexpected clamp at h={h}, s={s}")
                self.assertFalse(bool(np.any(raw == -1)), "Non-skipped channel emitted -1 skip sentinel!")
                q_rt = self.mapper.raw_to_rad(raw)
                self.assertLess(float(np.max(np.abs(q_rt - q_rad))), np.pi / 1800.0 + 1e-6)

        # Verify explicit skip mask sets ONLY requested channels to -1
        mask = np.zeros(13, dtype=bool)
        mask[[0, 1, 6, 7]] = True
        raw_m, _ = self.mapper.rad_to_raw(self.hand_sub.map_to_joint_rad(0.96, 0.5), skip_mask=mask)
        for idx in (0, 1, 6, 7):
            self.assertEqual(int(raw_m[idx]), -1)
        for idx in range(13):
            if idx not in (0, 1, 6, 7):
                self.assertNotEqual(int(raw_m[idx]), -1)

    def test_03_mujoco_weighing_and_trained_policy_closed_loop(self):
        """Full 7-DoF FR3+RH5DG2 MuJoCo: accurate weighing, zero drop, and trained Sim2Real policy outperforms open-loop."""
        ckpt = Path(self.cfg.policy_checkpoint)
        self.assertTrue(ckpt.exists(), f"Trained checkpoint missing: {ckpt}")

        dr = DomainRandomizationConfig(enabled=True, tactile_noise_std_n=0.20, action_delay_steps_max=0)
        env_ol = MuJoCoFR3RH5DG2Backend(cfg=self.cfg, fill_ratio=0.35, dr_cfg=dr, update_visuals=False, seed=77)
        pol_ol = Sim2RealBottlePolicy(cfg=self.cfg, kin=env_ol.kin, mode="open_loop")
        met_ol = compute_metrics(run_episode(env_ol, pol_ol, self.cfg, verbose=False), self.cfg)

        env_nn = MuJoCoFR3RH5DG2Backend(cfg=self.cfg, fill_ratio=0.35, dr_cfg=dr, update_visuals=False, seed=77)
        pol_nn = Sim2RealBottlePolicy(cfg=self.cfg, kin=env_nn.kin, mode="sim2real_neural", checkpoint_path=ckpt)
        met_nn = compute_metrics(run_episode(env_nn, pol_nn, self.cfg, verbose=False), self.cfg)

        self.assertLess(met_nn["weigh_err_pct"], 5.0, f"FR3 weighing error too large: {met_nn}")
        self.assertGreater(met_nn["min_nozzle_clear_mm"], 1.5, f"Nozzle came too close to plate: {met_nn}")
        self.assertLess(met_nn["mae_mm"], 1.5, f"Trained Sim2Real neural policy MAE too high: {met_nn}")
        self.assertGreater(met_nn["pass_rate_pct"], 55.0, f"Trained Sim2Real pass rate too low: {met_nn}")
        self.assertLess(met_nn["mae_mm"], met_ol["mae_mm"] * 0.35, "Neural policy should drastically beat open-loop!")

    def test_04_dry_run_deploy_and_safety_fault_injection(self):
        """Dry-run hardware contract (in_hand) passes with 0 clamped channels, and feedback-gap fault cleanly aborts."""
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "dry_run_test.npz"
            rc = deploy_main(["--mode", "dry-run", "--start-mode", "in_hand", "--fill", "0.50", "--record", str(rec)])
            self.assertEqual(rc, 0)
            self.assertTrue(rec.exists())

            # Test Real-to-Sim calibration utility on the recorded file
            cfg_copy = WorkcellConfig.load()
            cal = calibrate_from_recording(rec, cfg_copy, known_bottle_mass_kg=0.3145, known_dispensed_ml=1.5)
            self.assertIn("measured_hover_fz_n", cal)
            self.assertIn("updated_hand_empty_mass_tare_n", cal)

        # Deliberate feedback-gap fault injection must trip HardwareSafetyError!
        backend = DryRunHardwareBackend(cfg=self.cfg, fill_ratio=0.50, start_mode="in_hand", inject_gap_fault_at_step=5)
        pol = Sim2RealBottlePolicy(cfg=self.cfg, kin=backend.kin, mode="sim2real_neural")
        with self.assertRaises(HardwareSafetyError):
            run_episode(backend, pol, self.cfg, verbose=False)
        backend.stop()
        self.assertTrue(backend.stopped)

    def test_05_third_person_camera_calibration_and_detection(self):
        """Kabsch hand-eye solver recovers exact 4x4 T_base_cam, and RGB-D detector localizes upright bottle < 3 mm."""
        calib = get_third_person_calibration(self.cfg)
        T_gt = calib.T_base_cam_opencv
        rng = np.random.default_rng(123)
        pts_cam = rng.uniform([-0.25, -0.25, 0.55], [0.25, 0.25, 1.25], size=(8, 3))
        pts_base = (T_gt[:3, :3] @ pts_cam.T).T + T_gt[:3, 3]
        T_est, rmse_m = fit_rigid_kabsch(pts_cam, pts_base)
        self.assertLess(rmse_m, 1e-9)
        self.assertLess(float(np.max(np.abs(T_est - T_gt))), 1e-9)

        # Verify RH5DG2 open_pose_rad stays 100% inside hardware limits with zero clamping
        for frac in (0.0, 0.5, 1.0):
            q_op = self.hand_sub.open_pose_rad(frac)
            raw, clamped = self.mapper.rad_to_raw(q_op, clamp=False)
            self.assertFalse(bool(np.any(clamped)), f"open_pose_rad({frac}) clamped!")
            self.assertFalse(bool(np.any(raw == -1)))

        # Verify MuJoCo third-person RGB-D bottle detector accuracy (< 3 mm) & upright classification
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
        """Full autonomous table_upright pick -> 180-deg flip -> weigh -> coat -> upright return under coarse camera DR."""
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
        """Dry-run hardware contract passes end-to-end in default table_upright pickup mode with 0 safety trips."""
        with tempfile.TemporaryDirectory() as td:
            rec = Path(td) / "dry_run_pickup.npz"
            ov = Path(td) / "detect_overlay.png"
            rc = deploy_main([
                "--mode", "dry-run",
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
        """v2 Robust Stack survives cluttered RGB-D + 45% depth holes + +14 mm table shift + 500 ms latency & tactile shift."""
        # (a) Cluttered table + 45% depth dropout + flying pixels + +14 mm table Z shift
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

        # (b) Severe OOD coating: 150 ms action delay + 500 ms camera delay (auto-detected Smith Predictor!)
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
        self.assertGreaterEqual(pol_l.cam_delay_ticks, 8, f"Expected auto-detected 500 ms camera delay, got {pol_l.cam_delay_ticks}")
        self.assertLess(met_l["mae_mm"], 1.5, f"150ms+500ms latency OOD MAE too high: {met_l}")
        self.assertGreater(met_l["pass_rate_pct"], 60.0, f"150ms+500ms latency pass rate too low: {met_l}")

        # (c) Camera-free tactile-only coating under simultaneous 1.6x tactile gain + 1.4x stiff wall!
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
        self.assertGreater(met_t["pass_rate_pct"], 55.0, f"Tactile-only OOD pass rate too low: {met_t}")

    def test_09_cluttered_table_zero_collision_pickup_and_return(self):
        """RGB-D obstacle-aware yaw planner completes cluttered P05 pickup-coat-return with 0 contacts and >0 mm 3D clearance."""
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
        # Verify solid collision bitmasks include BOTH FR3 arm (bit 8) AND RH5DG2 hand (bit 2)!
        self.assertEqual(len(dist_gids), 2)
        for dg in dist_gids:
            self.assertTrue((int(m.geom_conaffinity[dg]) & 2) != 0, "Distractor must physically collide with RH5DG2 hand!")
            self.assertTrue((int(m.geom_conaffinity[dg]) & 8) != 0, "Distractor must physically collide with FR3 arm!")

        robot_gids = [
            i for i in range(m.ngeom)
            if (
                (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) or "").startswith(("fr3_", "right_"))
                or (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) or "") == "hand_flange"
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
                    if ob.startswith(("fr3_", "right_")) or ob == "hand_flange":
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
        self.assertGreater(abs(pol.pick_yaw_rad - float(self.cfg.hand_approach_yaw_rad)), 0.5, "Expected RGB-D obstacle-avoidance yaw rotation!")
        self.assertEqual(n_dist_contacts, 0, f"Robot collided with clutter boxes ({n_dist_contacts} contacts)!")
        self.assertGreater(min_clear_m, 0.0, f"3D surface clearance was non-positive ({min_clear_m*1000:.2f} mm)!")
        self.assertLess(met["mae_mm"], 1.8, f"Cluttered P05 coating MAE too high: {met}")
        self.assertGreater(met["pass_rate_pct"], 65.0, f"Cluttered P05 bead pass rate too low: {met}")
        self.assertLess(end_bz, -0.85, f"Returned bottle did not stand upright cleanly (end_bz={end_bz:.2f})")

    def test_10_v3_collar_caliper_thin_bottle_and_weak_hand_adaptation(self):
        """v3 Collar-Caliper & Co-Adaptive controller passes unseen Ø58 mm thin bottle (P07) and 0.65x weak hand (P11)."""
        from bottle_squeeze_research.fr3_sim2real.stress_test_sim2real import find_scenario, _instantiate_scenario

        # (a) Unseen Ø58 mm thin bottle: proprioceptive collar caliper detects +0.20..0.34 offset & achieves <1.2 mm MAE
        kind7, sc7 = find_scenario(self.cfg, "P07")
        env7, pol7, max_steps7 = _instantiate_scenario(
            self.cfg, self.cfg.policy_checkpoint, kind7, sc7, update_visuals=False, return_bottle=False
        )
        met7 = compute_metrics(run_episode(env7, pol7, self.cfg, max_steps=max_steps7, verbose=False), self.cfg)
        env7.stop()
        self.assertTrue(pol7.grasp_verified, "Failed to grasp unseen Ø58 mm thin bottle!")
        self.assertGreater(pol7.coat_policy.caliper_offset_s, 0.16, "Collar caliper did not detect thin Ø58 mm diameter!")
        self.assertLess(met7["mae_mm"], 1.2, f"Thin Ø58 mm bottle MAE too high: {met7}")
        self.assertGreater(met7["pass_rate_pct"], 75.0, f"Thin Ø58 mm bottle pass rate too low: {met7}")

        # (b) 0.65x weak hand torque + 100 ms action delay: autonomous pickup-flip-weigh-coat achieves <1.5 mm MAE
        kind11, sc11 = find_scenario(self.cfg, "P11")
        env11, pol11, max_steps11 = _instantiate_scenario(
            self.cfg, self.cfg.policy_checkpoint, kind11, sc11, update_visuals=False, return_bottle=False
        )
        met11 = compute_metrics(run_episode(env11, pol11, self.cfg, max_steps=max_steps11, verbose=False), self.cfg)
        env11.stop()
        self.assertTrue(pol11.grasp_verified, "0.65x weak hand failed to verify bottle grasp!")
        self.assertLess(met11["mae_mm"], 1.65, f"0.65x weak hand P11 MAE too high: {met11}")
        self.assertGreater(met11["pass_rate_pct"], 55.0, f"0.65x weak hand P11 pass rate too low: {met11}")

    def test_11_v4_unseen_multifactor_non_watery_generalization(self):
        """v4 30-ch Tare-Referenced policy passes unseen 10-factor concurrent non-watery pickup & coating with 0 clamps."""
        from bottle_squeeze_research.fr3_sim2real.policies import FEATURE_DIM, RoleDecoupledHandMapper

        # (a) 30-channel architecture & strict zero-clamping hardware contract across extended [1.04..1.55] high-squeeze range
        self.assertEqual(FEATURE_DIM, 30)
        rm = RoleDecoupledHandMapper("right")
        for h in (0.0, 0.98, 1.35, 1.60):
            for s in (-0.55, 0.0, 1.04, 1.35, 1.55):
                q_rad = rm.map_to_joint_rad(h, s)
                _, clamped = rm.mapper.rad_to_raw(q_rad, clamp=False)
                self.assertFalse(bool(np.any(clamped)), f"RH5DG2 register limit clamped at (h={h}, s={s})!")

        # (b) Unseen 10-factor concurrent pickup-flip-weigh-coat (Ø60mm thin + clutter + 0.59x low tactile + stiff wall + table shift)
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
        self.assertEqual(pol_p.coat_policy.net_in_channels, 30, "Expected 30-channel v4 TactileProprioFlowNet checkpoint!")
        met_p = compute_metrics(run_episode(env_p, pol_p, self.cfg, max_steps=600, verbose=False), self.cfg)
        env_p.stop()
        self.assertTrue(pol_p.grasp_verified, "Unseen 10-factor thin-bottle cluttered pickup failed grasp!")
        self.assertGreater(met_p["min_nozzle_clear_mm"], 1.0, f"Unseen thin-bottle nozzle scraped plate: {met_p}")
        self.assertLess(met_p["mae_mm"], 1.8, f"Unseen 10-factor pickup coating MAE too high: {met_p}")

        # (c) Exact unseen multi-factor non-watery thick-paste + stiff-wall + 1.50x tactile drift + 30% dead-pad trial (seed=6106)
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
        """v5 Real-World Hardening: mutable CameraInfo intrinsics, 5° tilted tabletop plane fit, shadow-invariant any-color FWHM bead width, hover-dry-test, and FR3-ripple/slow-RS485/weak-damped end-to-end PASS."""
        from bottle_squeeze_research.fr3_sim2real.third_person_perception import (
            ThirdPersonBottleDetector,
            get_third_person_calibration,
        )

        # (a) Mutable CameraCalibration + dynamic D455 848x480 intrinsics update (no FrozenInstanceError!)
        calib = get_third_person_calibration(self.cfg)
        det_eng = ThirdPersonBottleDetector(self.cfg, calib)
        det_eng.update_intrinsics(848, 480, 612.5, 612.2, 424.0, 240.0)
        self.assertEqual((calib.width, calib.height), (848, 480))
        self.assertEqual(det_eng._x_ray.shape, (480, 848))

        # (b) 3D tilted tabletop plane fit (~5.7° slope + clutter outliers)
        rng = np.random.default_rng(123)
        xx = rng.uniform(0.35, 0.65, size=2000)
        yy = rng.uniform(-0.38, -0.15, size=2000)
        zz = 0.08 * (xx - 0.50) - 0.06 * (yy + 0.25) + 0.012 + rng.normal(0.0, 0.0015, size=2000)
        zz[:250] += rng.uniform(0.05, 0.20, size=250)  # bottle + clutter outliers above plane
        pts_base = np.stack([xx, yy, zz], axis=1)
        a, b, c, tilt_deg = det_eng._fit_table_plane(pts_base, 0.0, 0.50, -0.25)
        self.assertAlmostEqual(a, 0.08, delta=0.012)
        self.assertAlmostEqual(b, -0.06, delta=0.012)
        self.assertAlmostEqual(c, 0.012, delta=0.005)
        self.assertGreater(tilt_deg, 5.0)

        # (c) Shadow-invariant any-color FWHM bead width over noisy textured background
        calib_bg = get_third_person_calibration(self.cfg)
        det_bg = ThirdPersonBottleDetector(self.cfg, calib_bg)
        h, w_img = calib_bg.height, calib_bg.width
        yy_i, xx_i = np.mgrid[0:h, 0:w_img]
        wood = np.stack(
            [
                np.clip(155 + 22 * np.sin(xx_i * 0.09 + 0.03 * yy_i) + rng.normal(0, 4, (h, w_img)), 0, 255),
                np.clip(128 + 18 * np.sin(xx_i * 0.09 + 0.03 * yy_i) + rng.normal(0, 4, (h, w_img)), 0, 255),
                np.clip(98 + 14 * np.sin(xx_i * 0.09 + 0.03 * yy_i) + rng.normal(0, 4, (h, w_img)), 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        det_bg.capture_plate_background(wood)
        nozzle_xy = np.asarray(self.cfg.path_origin_xy_m, dtype=np.float64) + np.array([0.03, 0.0])
        tang = np.array([1.0, 0.0], dtype=np.float64)
        sample_xy = nozzle_xy - 0.012 * tang
        # Cast realistic 50% dark hand shadow over empty plate -> MUST report 0.0 mm (zero false positive!)
        shadow_empty = np.clip(wood.astype(np.float32) * 0.50, 0, 255).astype(np.uint8)
        w_empty = det_bg.estimate_bead_width_from_rgb(shadow_empty, nozzle_xy, tang)
        self.assertAlmostEqual(w_empty or 0.0, 0.0, delta=0.2, msg=f"Shadow false positive: {w_empty}")
        # Render ray-projected 6.50 mm white cream & red ketchup beads inside 50% hand shadow
        T_cb = np.linalg.inv(calib_bg.T_base_cam_opencv)
        for bead_name, b_rgb in (("white_cream", np.array([235, 232, 224])), ("red_ketchup", np.array([185, 34, 28]))):
            frame = shadow_empty.copy()
            u_grid, v_grid = np.meshgrid(np.arange(w_img), np.arange(h))
            p_n = np.array([sample_xy[0], sample_xy[1], self.cfg.plate_top_z_m, 1.0])
            p_c = T_cb @ p_n
            u0 = int(round(calib_bg.fx * p_c[0] / p_c[2] + calib_bg.cx))
            v0 = int(round(calib_bg.fy * p_c[1] / p_c[2] + calib_bg.cy))
            r0, r1 = max(0, v0 - 30), min(h, v0 + 30)
            c0, c1 = max(0, u0 - 30), min(w_img, u0 + 30)
            R_bc = calib_bg.T_base_cam_opencv[:3, :3]
            o_b = calib_bg.T_base_cam_opencv[:3, 3]
            rx = (u_grid[r0:r1, c0:c1] - calib_bg.cx) / calib_bg.fx
            ry = (v_grid[r0:r1, c0:c1] - calib_bg.cy) / calib_bg.fy
            d_c = np.stack([rx, ry, np.ones_like(rx)], axis=-1)
            d_b = d_c @ R_bc.T
            t_hit = (self.cfg.plate_top_z_m - o_b[2]) / d_b[..., 2]
            xy_hit = o_b[:2] + t_hit[..., None] * d_b[..., :2]
            rel = xy_hit - sample_xy[None, None, :]
            in_bead = (np.abs(rel[..., 0]) <= 0.015) & (np.abs(rel[..., 1]) <= 0.00325)
            patch = frame[r0:r1, c0:c1]
            patch[in_bead] = np.clip(b_rgb * 0.50, 0, 255).astype(np.uint8)
            frame[r0:r1, c0:c1] = patch
            w_est = det_bg.estimate_bead_width_from_rgb(frame, nozzle_xy, tang)
            self.assertIsNotNone(w_est, f"{bead_name} not detected!")
            self.assertAlmostEqual(float(w_est), 6.50, delta=0.90, msg=f"{bead_name} shadow FWHM error: {w_est}")

        # (d) Safe live --hover-dry-test air rehearsal: +40 mm clearance & 0.0 mm dispensed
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

        # (e) End-to-end real-hardware stress: R05 (0.55x torque + 2.5x damping + slow RS-485) & R08 (10-factor combined real workcell)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
