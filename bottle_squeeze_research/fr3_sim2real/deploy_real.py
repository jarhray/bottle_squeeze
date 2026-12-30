"""
Unified One-Command Sim / Dry-Run / Real-Robot Deployment Runner for FR3 + RH5DG2 Bottle Coating.

Runs the EXACT SAME `Sim2RealBottlePolicy` across all 3 execution modes:
  1. `--mode sim`     : Full 7-DoF FR3 + 13-DoF RH5DG2 MuJoCo simulation (optional `--view` 3D viewer)
  2. `--mode dry-run` : Full real-hardware contract validator (`franky.Affine`, `registers.hpp` int16
                        encoding, FR3 feedback-gap safety gate, telemetry recording) without hardware
  3. `--mode live`    : Direct real Franka FR3 (`--fr3-ip`) + real RH5DG2 (`ROS 2 /inspire/right`)

Examples:
  # 1. Watch trained Sim-to-Real policy in live 3D MuJoCo viewer:
  python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real --mode sim --view --fill 0.35

  # 2. Validate exact hardware contract & safety checks offline (no robot needed):
  python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real --mode dry-run --fill 0.50 --record /tmp/dry_run.npz

  # 3. Deploy directly on REAL Franka FR3 + REAL RH5DG2 right hand:
  python3 -m bottle_squeeze_research.fr3_sim2real.deploy_real --mode live \
      --fr3-ip 172.16.0.2 --fr3-control-mode cartesian_impedance \
      --auto-approach --record recordings/real_bottle_run1.npz
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .car_glass_workpiece import is_car_glass_workpiece
from .config import DEFAULT_WORKCELL_CONFIG, WorkcellConfig
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .policies import PickAndCoatBottlePolicy, Sim2RealBottlePolicy
from .primer_applicator_scene import (
    MuJoCoFR3PaxiniPrimerBackend,
    PrimerDomainRandomizationConfig,
)
from .primer_policies import (
    DirectContactPrimerPolicy,
    PickAndPrimePolicy,
    compute_primer_metrics,
    run_primer_episode,
)
from .real_backend import (
    DryRunHardwareBackend,
    HardwareSafetyError,
    RealFR3PaxiniH15Backend,
    RealFR3RH5DG2Backend,
)
from .robot_interface import RH5DG2JointMapper, create_hand_mapper
from .third_person_perception import render_detection_overlay


STEP_CONFIRM_PHASES = frozenset(
    {
        "MOVE_PREGRASP",
        "APPROACH_BOTTLE",
        "LIFT_UPRIGHT",
        "FLIP_180",
        "TRANSPORT_TO_PLATE",
        "DESCEND_ALIGN",
        "COAT_ACTIVE",
        "RETURN_PLACE",
    }
)


def run_episode(
    backend,
    policy: Sim2RealBottlePolicy | PickAndCoatBottlePolicy,
    cfg: WorkcellConfig,
    max_steps: int = 440,
    init_fill_prior: float = 0.50,
    realtime: bool = False,
    viewer=None,
    verbose: bool = True,
    step_confirm: bool = False,
) -> Dict[str, np.ndarray]:
    """Execute one complete episode (either full autonomous pick-flip-weigh-coat-return or in-hand coat)."""
    dt = 1.0 / float(cfg.policy_hz)
    mapper = create_hand_mapper(cfg)
    policy.reset(init_fill_prior=init_fill_prior)
    obs = backend.get_observation()
    confirmed_phases: set[str] = set()
    prev_phase: str = ""

    logs: Dict[str, List] = {
        "t": [],
        "phase": [],
        "q_arm": [],
        "q_arm_target": [],
        "ee_pos_m": [],
        "ee_wrench_ext": [],
        "q_hand_rad": [],
        "q_hand_target_rad": [],
        "q_hand_target_raw": [],
        "touch_normal_n": [],
        "touch_tangential_n": [],
        "palm_normal_n": [],
        "hold_level": [],
        "squeeze_level": [],
        "arm_speed_m_s": [],
        "est_p_kpa": [],
        "est_flow_ml_s": [],
        "est_fill_ratio": [],
        "est_viscosity_scale": [],
        "camera_bead_width_mm": [],
        "s_arc_mm": [],
        "det_x_mm": [],
        "det_y_mm": [],
        "grasp_verified": [],
        # Optional simulation ground-truth (NaN on real hardware)
        "true_p_kpa": [],
        "true_flow_ml_s": [],
        "true_fill_ratio": [],
        "true_bead_width_mm": [],
        "true_rel_tilt_deg": [],
        "true_nozzle_pos_m": [],
        "true_pending_drool_ml": [],
    }

    stop_flag = {"requested": False}

    def _handle_sigint(signum, frame):
        stop_flag["requested"] = True

    old_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        for step in range(max_steps):
            if stop_flag["requested"]:
                if verbose:
                    print("\n[Runner] Interrupt received -> initiating safe stop!", flush=True)
                break
            if viewer is not None and not viewer.is_running():
                break

            t0 = time.perf_counter()
            act = policy.act(obs)
            if hasattr(backend, "set_hud_status"):
                cam_w_str = f" camW={obs.camera_bead_width_mm:.1f}mm" if obs.camera_bead_width_mm is not None else ""
                backend.set_hud_status(
                    act.phase,
                    f"sqz={act.squeeze_level:+.2f} s={act.extra.get('s_arc_mm', 0.0):.0f}mm "
                    f"eP={act.est_p_kpa:.1f}kPa eQ={act.est_flow_ml_s:.2f}{cam_w_str}",
                )
            if (
                step_confirm
                and act.phase != prev_phase
                and act.phase in STEP_CONFIRM_PHASES
                and act.phase not in confirmed_phases
            ):
                if verbose:
                    print()
                info_parts = [f"Next phase: {act.phase}"]
                if isinstance(policy, PickAndCoatBottlePolicy) and act.phase in ("MOVE_PREGRASP", "APPROACH_BOTTLE"):
                    info_parts.append(
                        f"det_XY=({policy.detected_xy[0]*1000:.1f}, {policy.detected_xy[1]*1000:.1f})mm "
                        f"table_Z={policy.detected_base_z*1000:.1f}mm yaw={math.degrees(policy.pick_yaw_rad):+.1f}deg"
                    )
                if act.phase in ("DESCEND_ALIGN", "COAT_ACTIVE"):
                    cp = policy.coat_policy if isinstance(policy, PickAndCoatBottlePolicy) else policy
                    info_parts.append(
                        f"weighed_fill={cp.est_fill_init*100:.0f}% ripple={cp.wrench_fz_ripple_n:.2f}N "
                        f"slow_bus={cp.slow_bus_detected} z_off={cp.z_clear_offset_m*1000:+.1f}mm"
                    )
                    if cp.hover_dry_test_z_m > 0.005:
                        info_parts.append(f"HOVER_DRY_TEST=+{cp.hover_dry_test_z_m*1000:.0f}mm(NO_SQUEEZE)")
                print(f"[Step-Confirm] {' | '.join(info_parts)}", flush=True)
                if hasattr(backend, "set_hud_status"):
                    backend.set_hud_status(f"WAIT_CONFIRM -> {act.phase}", " | ".join(info_parts[1:]))
                try:
                    ans = input("  Press [Enter] to continue, or type 'q' + [Enter] for safe stop (hand keeps grip): ").strip().lower()
                except EOFError:
                    ans = "q"
                if ans in ("q", "quit", "stop", "n", "no"):
                    print("[Step-Confirm] Operator requested safe stop.", flush=True)
                    break
                confirmed_phases.add(act.phase)
                if hasattr(backend, "set_hud_status"):
                    backend.set_hud_status(act.phase, "confirmed")
                t0 = time.perf_counter()
            prev_phase = act.phase

            raw_cmd, _ = mapper.rad_to_raw(act.q_hand_target_rad, skip_mask=act.hand_skip_mask, clamp=True)
            backend.send_action(act)
            obs = backend.get_observation()

            if viewer is not None:
                viewer.sync()

            # Read ground truth if running in sim or dry-run
            sim_ref = backend if isinstance(backend, MuJoCoFR3RH5DG2Backend) else getattr(backend, "sim", None)
            if sim_ref is not None:
                priv = sim_ref.get_privileged_state()
                t_p = float(priv["p_kpa"])
                t_q = float(priv["flow_ml_s"])
                t_f = float(priv["fill_ratio"])
                t_w = float(priv["bead_width_mm"])
                t_tilt = float(priv["rel_tilt_deg"])
                t_nz = np.asarray(priv["nozzle_pos_m"], dtype=np.float64)
                t_dr = float(priv["pending_drool_ml"])
            else:
                t_p = t_q = t_f = t_w = t_tilt = t_dr = float("nan")
                t_nz = np.full(3, np.nan, dtype=np.float64)

            logs["t"].append(obs.timestamp_s)
            logs["phase"].append(act.phase)
            logs["q_arm"].append(obs.q_arm.copy())
            logs["q_arm_target"].append(act.q_arm_target.copy())
            logs["ee_pos_m"].append(obs.ee_pos_m.copy())
            logs["ee_wrench_ext"].append(obs.ee_wrench_ext_n_nm.copy())
            logs["q_hand_rad"].append(obs.q_hand_rad.copy())
            logs["q_hand_target_rad"].append(act.q_hand_target_rad.copy())
            logs["q_hand_target_raw"].append(raw_cmd.copy())
            logs["touch_normal_n"].append(obs.touch_normal_n.copy())
            logs["touch_tangential_n"].append(obs.touch_tangential_n.copy())
            logs["palm_normal_n"].append(obs.palm_normal_n.copy())
            logs["hold_level"].append(act.hold_level)
            logs["squeeze_level"].append(act.squeeze_level)
            logs["arm_speed_m_s"].append(act.arm_speed_m_s)
            logs["est_p_kpa"].append(act.est_p_kpa)
            logs["est_flow_ml_s"].append(act.est_flow_ml_s)
            logs["est_fill_ratio"].append(act.est_fill_ratio)
            logs["est_viscosity_scale"].append(act.est_viscosity_scale)
            logs["camera_bead_width_mm"].append(
                float(obs.camera_bead_width_mm) if obs.camera_bead_width_mm is not None else float("nan")
            )
            logs["s_arc_mm"].append(float(act.extra.get("s_arc_mm", 0.0)))
            logs["det_x_mm"].append(float(act.extra.get("det_x_mm", float("nan"))))
            logs["det_y_mm"].append(float(act.extra.get("det_y_mm", float("nan"))))
            logs["grasp_verified"].append(float(act.extra.get("grasp_verified", float("nan"))))
            logs["true_p_kpa"].append(t_p)
            logs["true_flow_ml_s"].append(t_q)
            logs["true_fill_ratio"].append(t_f)
            logs["true_bead_width_mm"].append(t_w)
            logs["true_rel_tilt_deg"].append(t_tilt)
            logs["true_nozzle_pos_m"].append(t_nz)
            logs["true_pending_drool_ml"].append(t_dr)

            if verbose and (step % 5 == 0 or policy.is_done):
                gt_str = f" | true_w={t_w:4.1f}mm P={t_p:+4.2f}kPa" if not math.isnan(t_w) else ""
                print(
                    f"\r  t={obs.timestamp_s:5.2f}s [{act.phase:14s}] s={act.extra.get('s_arc_mm', 0.0):5.1f}mm | "
                    f"sqz={act.squeeze_level:+.2f} | est_fill={act.est_fill_ratio*100:4.1f}% "
                    f"est_P={act.est_p_kpa:+4.2f}kPa est_Q={act.est_flow_ml_s:.2f}mL/s{gt_str}   ",
                    end="",
                    flush=True,
                )

            if policy.is_done:
                break

            if realtime:
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if verbose:
            print()

    out: Dict[str, np.ndarray] = {}
    for k, v in logs.items():
        if k == "phase":
            out[k] = np.array(v, dtype=object)
        else:
            out[k] = np.asarray(v)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Unified FR3 + RH5DG2 Soft Bottle Sim-to-Real Runner")
    parser.add_argument("--mode", choices=("sim", "dry-run", "live"), default="sim")
    parser.add_argument(
        "--start-mode",
        choices=("table_upright", "in_hand"),
        default="table_upright",
        help="table_upright: autonomous third-person RGB-D pickup + 180-deg flip + weigh + coat (default); in_hand: bottle pre-held",
    )
    parser.add_argument("--return-bottle", action="store_true", help="After coating & suck-back, flip bottle upright and place back on table")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG)
    parser.add_argument(
        "--policy",
        choices=("sim2real_neural", "tactile_blind", "physics_adaptive", "reactive_tactile", "open_loop", "position_only", "wrist_only"),
        default="sim2real_neural",
    )
    parser.add_argument("--variable-width", action="store_true", help="Scene 1 variable target bead-width step profile (4.8->8.2->4.8 mm)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt policy checkpoint")
    parser.add_argument("--no-camera", action="store_true", help="Disable delayed overhead camera adaptation (tactile + weighing only)")
    parser.add_argument("--no-third-person-camera", action="store_true", help="Disable RealSense third-person RGB-D subscription (use with --start-mode in_hand)")
    parser.add_argument("--no-weighing", action="store_true", help="Skip hover weighing phase and use --init-fill prior")
    parser.add_argument("--hover-dry-test", action="store_true", help="Safe first-run air rehearsal: hover +40 mm above coating plate with ZERO bottle squeezing")
    parser.add_argument("--step-confirm", action="store_true", help="Interactive safety gate: pause for Enter before each major physical motion phase")
    parser.add_argument("--init-fill", type=float, default=0.50, help="Prior fill ratio if --no-weighing is set")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max control ticks @ 20 Hz")
    parser.add_argument("--save-detect-overlay", type=Path, default=None, help="Save third-person RGB-D bottle detection verification PNG")

    # Simulation / Dry-run specific options
    parser.add_argument("--fill", type=float, default=0.45, help="Simulated bottle initial fill ratio (0.20..0.85)")
    parser.add_argument("--viscosity", type=float, default=1.0, help="Simulated fluid viscosity multiplier (0.7..1.6)")
    parser.add_argument("--wall-stiffness", type=float, default=1.0, help="Simulated wall stiffness multiplier (0.6..2.0)")
    parser.add_argument("--bottle-xy", type=float, nargs=2, default=None, metavar=("X", "Y"), help="Simulated tabletop bottle XY (m)")
    parser.add_argument("--bottle-yaw", type=float, default=None, help="Simulated tabletop bottle yaw (rad)")
    parser.add_argument("--plate-z-offset", type=float, default=0.0, help="Scene 2/3 simulated workpiece plate Z height offset (m)")
    parser.add_argument("--plate-pitch", type=float, default=0.0, help="Scene 2/3 simulated workpiece plate pitch (deg)")
    parser.add_argument("--plate-roll", type=float, default=0.0, help="Scene 2/3 simulated workpiece plate cross-slope roll (deg)")
    parser.add_argument(
        "--workpiece",
        choices=("auto", "flat_plate", "car_glass"),
        default="auto",
        help="Override workpiece shape & path: 'car_glass' (flat automotive glass + 360° frit perimeter) or 'flat_plate' (L-corner)",
    )
    parser.add_argument("--dr", action="store_true", help="Enable sensor noise/bias/latency + coarse camera extrinsic noise in sim mode")
    parser.add_argument("--view", action="store_true", help="Launch live interactive 3D MuJoCo viewer (--mode sim)")

    # Live real-hardware options
    parser.add_argument("--fr3-ip", type=str, default=None, help="Real Franka FR3 FCI IP address (required for --mode live)")
    parser.add_argument(
        "--fr3-control-mode",
        choices=("cartesian_impedance", "cartesian", "joint"),
        default="cartesian_impedance",
        help="franky arm control mode on real FR3 (default: cartesian_impedance)",
    )
    parser.add_argument("--dynamics", type=float, default=None, help="Override franky relative_dynamics_factor (default 0.06)")
    parser.add_argument("--auto-approach", action="store_true", help="Allow slow supervised move to start/scan pose on live FR3")
    parser.add_argument("--tare-empty", action="store_true", help="Sample empty-hand FR3 wrench tare before pickup/insert")
    parser.add_argument("--camera-width-topic", type=str, default="/bottle_vision/bead_width_mm")
    parser.add_argument("--paxini-port", type=str, default=None, help="Override PaXini DexH15 USB/Modbus port (e.g. /dev/ttyACM0)")
    parser.add_argument("--paxini-camera-port", type=str, default=None, help="Override PaXini DexH15 built-in palm camera node (e.g. /dev/video0; '' disables)")
    parser.add_argument(
        "--paxini-tactile-mode",
        choices=("resultant_plus_press", "all_distributed", "resultant_only"),
        default=None,
        help="PaXini DexH15 tactile readout mode (default: resultant_plus_press = Mode 1 + Mode 3 @ ~820 Hz)",
    )
    parser.add_argument("--paxini-init-home", action="store_true", help="Run DexH15 power-on initMotorPosition() homing on connect")
    parser.add_argument("--paxini-calibrate-tactile", action="store_true", help="Run DexH15 empty-hand calibrateSensor() zeroing on connect")
    parser.add_argument("--no-palm-ibvs", action="store_true", help="Disable DexH15 built-in palm-camera IBVS visual servoing")
    parser.add_argument("--no-grasp-refine", action="store_true", help="Disable learned visuo-tactile grasp audit & bounded micro-adjustment")
    parser.add_argument("--record", type=Path, default=None, help="Save full episode telemetry (.npz) for replay / real-to-sim calibration")
    parser.add_argument("--record-video", type=Path, default=None, help="Record HUD-annotated third-person RealSense camera video (.mp4) during live run")

    args = parser.parse_args(argv)
    cfg = WorkcellConfig.load(args.config)
    if args.dynamics is not None:
        cfg.fr3_relative_dynamics = float(args.dynamics)
    if args.paxini_port is not None:
        cfg.paxini_port = str(args.paxini_port)
    if args.paxini_camera_port is not None:
        cfg.paxini_camera_port = str(args.paxini_camera_port)
    if args.paxini_tactile_mode is not None:
        cfg.paxini_tactile_mode = str(args.paxini_tactile_mode)
    if args.no_palm_ibvs:
        cfg.enable_palm_ibvs = False
    if args.no_grasp_refine:
        cfg.enable_contact_audit_regrasp = False
    if args.workpiece == "car_glass":
        cfg.workpiece_shape = "car_glass"
        cfg.path_type = "car_glass_perimeter"
        if (
            getattr(cfg, "task_type", "squeeze_500ml") == "squeeze_500ml"
            and getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
            and all(abs(float(v)) < 1e-6 for v in getattr(cfg, "coating_nozzle_offset_hf_m", [0.0, 0.0, 0.0]))
        ):
            # Compensate settled 500 mL DexH15 nozzle Z_hf offset so 360° bead lands dead center on the 20 mm frit band!
            cfg.coating_nozzle_offset_hf_m = [-0.0024, 0.0, -0.0443]
    elif args.workpiece == "flat_plate":
        cfg.workpiece_shape = "flat_plate"
        cfg.path_type = "l_corner"

    is_primer = getattr(cfg, "task_type", "squeeze_500ml") in ("sponge_valve_50ml", "felt_chisel_120ml")
    is_glass = is_car_glass_workpiece(cfg)

    if args.max_steps is not None:
        max_steps = int(args.max_steps)
    elif args.start_mode == "table_upright":
        extra_glass = 260 if is_glass else 0
        max_steps = ((680 if is_primer else 640) if args.return_bottle else (520 if is_primer else 480)) + extra_glass
    else:
        max_steps = (480 if is_primer else 520) if is_glass else (220 if is_primer else 260)
    if args.mode == "live" and args.max_steps is None and cfg.fr3_relative_dynamics < 0.22:
        # Scale live step budget automatically for slow cautious `--dynamics` (e.g. 0.05 -> ~4.4x longer moves)
        dyn_scale = min(6.0, 0.22 / max(0.03, float(cfg.fr3_relative_dynamics)))
        max_steps = int(round(max_steps * dyn_scale))

    backend = None
    try:
        if args.mode == "sim":
            if is_primer:
                backend = MuJoCoFR3PaxiniPrimerBackend(
                    cfg=cfg,
                    dr_cfg=PrimerDomainRandomizationConfig(
                        enabled=args.dr,
                        plate_z_offset_m=args.plate_z_offset,
                        plate_pitch_deg=args.plate_pitch,
                        plate_roll_deg=args.plate_roll,
                    ),
                    update_visuals=True,
                    start_mode=args.start_mode,
                    bottle_pickup_xy=args.bottle_xy,
                )
                if args.bottle_yaw is not None or args.bottle_xy is not None:
                    backend.reset(
                        start_mode=args.start_mode,
                        bottle_pickup_xy=args.bottle_xy,
                        bottle_yaw_rad=args.bottle_yaw,
                    )
            else:
                backend = MuJoCoFR3RH5DG2Backend(
                    cfg=cfg,
                    fill_ratio=args.fill,
                    viscosity_scale=args.viscosity,
                    wall_stiffness_scale=args.wall_stiffness,
                    dr_cfg=DomainRandomizationConfig(enabled=args.dr),
                    enable_camera=not args.no_camera,
                    update_visuals=True,
                    start_mode=args.start_mode,
                    bottle_pickup_xy=args.bottle_xy,
                )
                if args.bottle_yaw is not None or args.bottle_xy is not None:
                    backend.reset(
                        fill_ratio=args.fill,
                        viscosity_scale=args.viscosity,
                        wall_stiffness_scale=args.wall_stiffness,
                        start_mode=args.start_mode,
                        bottle_pickup_xy=args.bottle_xy,
                        bottle_yaw_rad=args.bottle_yaw,
                    )
            if args.save_detect_overlay is not None and args.start_mode == "table_upright":
                from PIL import Image

                obs0 = backend.get_observation()
                if obs0.third_person_rgb is not None and obs0.bottle_detection is not None:
                    args.save_detect_overlay.parent.mkdir(parents=True, exist_ok=True)
                    ov = render_detection_overlay(obs0.third_person_rgb, obs0.bottle_detection, backend.tp_calib, cfg)
                    Image.fromarray(ov).save(args.save_detect_overlay)
                    print(f"[ThirdPersonCam] Saved detection verification overlay -> {args.save_detect_overlay}", flush=True)
            kin = backend.kin
        elif args.mode == "dry-run":
            backend = DryRunHardwareBackend(
                cfg=cfg,
                fill_ratio=args.fill,
                viscosity_scale=args.viscosity,
                wall_stiffness_scale=args.wall_stiffness,
                start_mode=args.start_mode,
                bottle_pickup_xy=tuple(args.bottle_xy) if args.bottle_xy is not None else None,
                bottle_yaw_rad=args.bottle_yaw,
                enable_dr=True,
                save_detect_overlay=args.save_detect_overlay,
                plate_z_offset_m=args.plate_z_offset,
                plate_pitch_deg=args.plate_pitch,
                plate_roll_deg=args.plate_roll,
            )
            kin = backend.kin
        else:
            if not args.fr3_ip:
                parser.error("--mode live requires --fr3-ip <FR3_FCI_IP>")
            enable_tp_cam = (not args.no_third_person_camera) and (
                args.start_mode == "table_upright" or (not args.no_camera and not is_primer)
            )
            if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15":
                backend = RealFR3PaxiniH15Backend(
                    cfg=cfg,
                    fr3_ip=args.fr3_ip,
                    fr3_control_mode=args.fr3_control_mode,
                    start_mode=args.start_mode,
                    camera_width_topic=None if (args.no_camera or is_primer) else args.camera_width_topic,
                    enable_third_person_camera=enable_tp_cam,
                    save_detect_overlay=args.save_detect_overlay,
                    record_video=args.record_video,
                    auto_approach=args.auto_approach,
                    init_motor_home=args.paxini_init_home,
                    calibrate_tactile_on_connect=args.paxini_calibrate_tactile,
                )
            else:
                backend = RealFR3RH5DG2Backend(
                    cfg=cfg,
                    fr3_ip=args.fr3_ip,
                    fr3_control_mode=args.fr3_control_mode,
                    start_mode=args.start_mode,
                    camera_width_topic=None if args.no_camera else args.camera_width_topic,
                    enable_third_person_camera=enable_tp_cam,
                    save_detect_overlay=args.save_detect_overlay,
                    record_video=args.record_video,
                    auto_approach=args.auto_approach,
                )
            backend.wait_until_ready(timeout_s=8.0)
            if args.step_confirm and (args.tare_empty or args.auto_approach):
                backend.set_hud_status("WAIT_CONFIRM -> STARTUP", "high-altitude tare + scan pose")
                print(
                    "[Step-Confirm] Next phase: STARTUP (high bottle-safe gravity tare z>=0.31m + move to scan pose)",
                    flush=True,
                )
                try:
                    ans = input("  Press [Enter] to begin startup motion, or type 'q' + [Enter] to abort: ").strip().lower()
                except EOFError:
                    ans = "q"
                if ans in ("q", "quit", "stop", "n", "no"):
                    print("[Step-Confirm] Operator aborted before startup motion.", flush=True)
                    return 0
            if args.tare_empty:
                tare_n = backend.tare_empty_hand(duration_s=0.6)
                if args.start_mode == "in_hand":
                    print(f"[Live] Empty-hand FR3 vertical force tare = {tare_n:+.3f} N. Insert bottle and press Enter...", flush=True)
                    input()
                else:
                    print(f"[Live] Empty-hand FR3 vertical force tare = {tare_n:+.3f} N (ready for autonomous pickup!)", flush=True)
            backend.move_to_start_pose_safely()
            kin = backend.kin

        hover_z = 0.040 if args.hover_dry_test else 0.0
        eff_enable_cam = (not args.no_camera) and (args.policy not in ("tactile_blind", "position_only"))
        if is_primer:
            primer_mode = (
                args.policy
                if args.policy in ("position_only", "wrist_only")
                else ("position_only" if args.policy == "open_loop" else "tactile_closed_loop")
            )
            if args.start_mode == "table_upright":
                policy = PickAndPrimePolicy(
                    cfg=cfg,
                    kin=kin,
                    coat_mode=primer_mode,
                    return_bottle_after_coat=args.return_bottle,
                    hover_dry_test_z_m=hover_z,
                )
            else:
                policy = DirectContactPrimerPolicy(
                    cfg=cfg,
                    kin=kin,
                    mode=primer_mode,
                    hover_dry_test_z_m=hover_z,
                )
        elif args.start_mode == "table_upright":
            policy = PickAndCoatBottlePolicy(
                cfg=cfg,
                kin=kin,
                coat_mode=args.policy,
                checkpoint_path=args.checkpoint,
                device="cpu",
                enable_weighing=not args.no_weighing,
                enable_camera_adapt=eff_enable_cam,
                return_bottle_after_coat=args.return_bottle,
                hover_dry_test_z_m=hover_z,
                variable_width_profile=args.variable_width,
            )
        else:
            policy = Sim2RealBottlePolicy(
                cfg=cfg,
                kin=kin,
                mode=args.policy,
                checkpoint_path=args.checkpoint,
                device="cpu",
                enable_weighing=not args.no_weighing,
                enable_camera_adapt=eff_enable_cam,
                hover_dry_test_z_m=hover_z,
                variable_width_profile=args.variable_width,
            )

        if args.hover_dry_test:
            print(
                "[Hover-Dry-Test] SAFE AIR REHEARSAL ENABLED: tip hovers +40 mm above plate, ZERO contact/squeezing!",
                flush=True,
            )
        print(
            f"[Deploy] task={cfg.task_type} | mode={args.mode} | start_mode={args.start_mode} | policy={policy.mode} | "
            f"rate={cfg.policy_hz:.0f} Hz | return_bottle={args.return_bottle} | hover_dry_test={args.hover_dry_test}",
            flush=True,
        )

        if args.mode == "sim" and args.view:
            from mujoco import viewer as mj_viewer

            with mj_viewer.launch_passive(backend.model, backend.data) as viewer:
                viewer.cam.lookat[:] = [0.54, -0.06 if is_primer else -0.10, 0.16]
                viewer.cam.distance = 1.05 if is_primer else 1.15
                viewer.cam.azimuth = 132
                viewer.cam.elevation = -24
                if is_primer:
                    logs = run_primer_episode(
                        backend,
                        policy,
                        cfg,
                        max_steps=max_steps,
                        viewer=viewer,
                        realtime=True,
                        verbose=True,
                    )
                else:
                    logs = run_episode(
                        backend,
                        policy,
                        cfg,
                        max_steps=max_steps,
                        init_fill_prior=args.init_fill,
                        realtime=True,
                        viewer=viewer,
                        verbose=True,
                        step_confirm=args.step_confirm,
                    )
                # Hold final view briefly so user can inspect finished bead/stripe
                t_end = time.perf_counter() + 2.5
                while viewer.is_running() and time.perf_counter() < t_end:
                    viewer.sync()
                    time.sleep(0.02)
        else:
            if is_primer:
                logs = run_primer_episode(
                    backend,
                    policy,
                    cfg,
                    max_steps=max_steps,
                    realtime=(args.mode == "live"),
                    verbose=True,
                )
            else:
                logs = run_episode(
                    backend,
                    policy,
                    cfg,
                    max_steps=max_steps,
                    init_fill_prior=args.init_fill,
                    realtime=(args.mode == "live"),
                    verbose=True,
                    step_confirm=args.step_confirm,
                )

        # Print episode summary
        if isinstance(policy, (PickAndCoatBottlePolicy, PickAndPrimePolicy)):
            print(
                f"[Pickup] Detected Bottle XY=({policy.detected_xy[0]*1000:.1f}, {policy.detected_xy[1]*1000:.1f}) mm | "
                f"Upright={policy.detected_upright} | Tactile Grasp Verified={policy.grasp_verified}"
            )
        if is_primer:
            pm = compute_primer_metrics(logs, cfg)
            print(
                f"[Primer Summary] Task={cfg.task_type} | Wet={pm['wet_coverage_pct']:.1f}% | "
                f"Dry={pm['dry_skip_pct']:.1f}% | Crush={pm['crush_overflow_pct']:.1f}% | "
                f"MeanF={pm['mean_force_n']:.2f}N (Target {cfg.target_contact_force_n:.1f}N, MAE={pm['force_mae_n']:.2f}N) | "
                f"BothEdges={pm['both_edges_contact_pct']:.1f}% | Width={pm['mean_stripe_width_mm']:.1f}mm | "
                f"Sat={pm['mean_felt_saturation']:.2f}"
            )
        else:
            phases = logs["phase"]
            act_mask = (phases == "COAT_ACTIVE") & (logs["arm_speed_m_s"] > 0.002)
            if np.any(act_mask) and not np.all(np.isnan(logs["true_bead_width_mm"][act_mask])):
                w = logs["true_bead_width_mm"][act_mask]
                mae = float(np.mean(np.abs(w - cfg.target_bead_width_mm)))
                pass_r = float(100.0 * np.mean(np.abs(w - cfg.target_bead_width_mm) <= 0.20 * cfg.target_bead_width_mm))
                post_mask = phases == "SUCKBACK_LIFT"
                drool_ul = float(
                    np.sum(logs["true_flow_ml_s"][post_mask]) * (1.0 / cfg.policy_hz) * 1000.0
                    + (logs["true_pending_drool_ml"][-1] if len(logs["true_pending_drool_ml"]) else 0.0) * 1000.0
                )
                coat_tilt_deg = float(np.nanmax(logs["true_rel_tilt_deg"][act_mask]))
                if args.hover_dry_test:
                    min_clr_mm = float(np.nanmin(logs["true_nozzle_pos_m"][act_mask, 2] - cfg.plate_top_z_m) * 1000.0)
                    print(
                        f"[Hover-Dry-Test Summary] Air rehearsal complete! Min Nozzle Clearance={min_clr_mm:.1f} mm | "
                        f"Max Dispensed Width={float(np.nanmax(w)):.2f} mm | End Drool={drool_ul:.1f} uL | "
                        f"Coat Max Rel Tilt={coat_tilt_deg:.1f} deg | Weighing Init Fill={policy.est_fill_init*100:.1f}%"
                    )
                else:
                    print(
                        f"[Summary] MAE={mae:.2f} mm | ±20% Pass={pass_r:.1f}% | "
                        f"End Drool={drool_ul:.1f} uL | Coat Max Rel Tilt={coat_tilt_deg:.1f} deg | "
                        f"Weighing Init Fill={policy.est_fill_init*100:.1f}%"
                    )
        if isinstance(backend, DryRunHardwareBackend):
            hand_lbl = "PaXini GMH15-E" if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15" else "RH5DG2"
            print(
                f"[Dry-Run Contract Check] ticks={backend.step_count} | franky.Affine verified={backend.affines_verified} | "
                f"{hand_lbl} clamped_channels={backend.clamped_count} (expect 0!)"
            )

        if args.record is not None:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            save_dict = {k: (v.astype(str) if k == "phase" else v) for k, v in logs.items()}
            np.savez_compressed(args.record, **save_dict)
            print(f"[Recorded] Saved telemetry -> {args.record}")
        return 0
    except HardwareSafetyError as exc:
        if backend is not None and hasattr(backend, "set_hud_status"):
            backend.set_hud_status("SAFETY_STOP", str(exc)[:80])
            time.sleep(0.20)
        print(f"[SAFETY STOP] {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        if backend is not None:
            backend.stop()


if __name__ == "__main__":
    sys.exit(main())
