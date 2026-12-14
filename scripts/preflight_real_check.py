#!/usr/bin/env python3
"""
Zero-Motion Hardware & Environment Preflight Checker for FR3 + RH5DG2 + RealSense D455.

Safely verifies BEFORE issuing a single robot command:
  1. Python 3.10 environment, NumPy/SciPy/MuJoCo/PyTorch/Pillow/franky imports & `franky.Affine` roundtrip
  2. Bundled FR3 + RH5DG2 URDF/STL/OBJ assets, trained v2 Sim-to-Real checkpoint, and `FR3Kinematics` IK
  3. (Optional `--check-ros`) Live ROS 2 Humble `/inspire/right/state` & `/inspire/right/touch` topics
  4. (Optional `--check-camera`) Live RealSense D455 RGB-D stream + 1-shot `ThirdPersonBottleDetector` check
  5. (Optional `--fr3-ip <ip>`) Read-only `franky.Robot(ip)` connection showing joint angles & wrist wrench

Usage:
  # Offline environment & model check (no hardware required):
  python3 scripts/preflight_real_check.py --offline

  # Full read-only real-hardware check (ZERO robot motion!):
  python3 scripts/preflight_real_check.py --fr3-ip 172.16.0.2 --check-ros --check-camera --save-overlay /tmp/preflight_detect.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ok(msg: str) -> None:
    print(f"  [PASS] {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}", flush=True)


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}", flush=True)


def check_offline() -> bool:
    ok = True
    print("\n=== [1/4] Python & Core Packages ===")
    print(f"  Python: {sys.executable} ({sys.version.split()[0]})")
    for pkg in ("numpy", "scipy", "mujoco", "torch", "PIL"):
        try:
            mod = __import__(pkg)
            _ok(f"{pkg} {getattr(mod, '__version__', 'ok')}")
        except Exception as exc:
            _fail(f"{pkg} import failed: {exc}")
            ok = False

    # Check franky + Affine roundtrip
    from bottle_squeeze_research.fr3_sim2real.fr3_kinematics_mj import (
        FR3Kinematics,
        from_franky_affine,
        to_franky_affine,
        try_import_franky,
    )

    franky = try_import_franky()
    if franky is not None:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [0.45, -0.10, 0.30]
        err = float(np.max(np.abs(from_franky_affine(to_franky_affine(T)) - T)))
        if err < 1e-6:
            _ok(f"franky installed & franky.Affine roundtrip exact (err={err:.1e})")
        else:
            _fail(f"franky.Affine roundtrip error too large: {err}")
            ok = False
    else:
        _warn("franky not found in current Python env (required for --mode live; install via `pip install franky-control`).")

    # Check ROS 2 Python visibility (informational in --offline)
    try:
        import rclpy  # noqa: F401
        import rh5dg2_interfaces.msg  # noqa: F401

        _ok("ROS 2 Humble `rclpy` + `rh5dg2_interfaces` importable")
    except Exception as exc:
        _warn(f"ROS 2 `rclpy`/`rh5dg2_interfaces` not currently sourced ({exc}); source /opt/ros/humble & ws_rh5dg2 before live runs.")

    print("\n=== [2/4] Bundled Assets, Workcell Config, Checkpoint & IK ===")
    from bottle_squeeze_research.fr3_sim2real.config import WorkcellConfig
    from bottle_squeeze_research.fr3_sim2real.fr3_mesh_convert import ensure_fr3_visual_objs
    from bottle_squeeze_research.fr3_sim2real.policies import Sim2RealBottlePolicy

    cfg = WorkcellConfig.load()
    for field_name in ("fr3_urdf", "fr3_mesh_root", "rh5dg2_urdf", "rh5dg2_mesh_dir", "policy_checkpoint"):
        p = Path(getattr(cfg, field_name))
        if p.exists():
            _ok(f"{field_name} -> {p}")
        else:
            _fail(f"{field_name} missing: {p}")
            ok = False

    manifest = ensure_fr3_visual_objs(cfg.fr3_mesh_root)
    n_objs = sum(len(v) for v in manifest.values())
    if len(manifest) == 8 and n_objs >= 8:
        _ok(f"FR3 visual OBJ manifest verified ({len(manifest)} links, {n_objs} submeshes)")
    else:
        _fail(f"FR3 visual manifest incomplete: {len(manifest)} links")
        ok = False

    kin = FR3Kinematics(cfg.fr3_urdf)
    T_home = kin.fk_flange(cfg.fr3_grasp_seed_rad)
    ik = kin.solve_ik(T_home, seed_q=cfg.fr3_home_rad, q_nominal=cfg.fr3_grasp_seed_rad)
    if ik.success and ik.pos_err_m < 1e-3:
        _ok(f"FR3 URDF FK/IK verified (pos_err={ik.pos_err_m*1000:.3f} mm)")
    else:
        _fail(f"FR3 URDF IK check failed: {ik}")
        ok = False

    pol = Sim2RealBottlePolicy(cfg=cfg, kin=kin, mode="sim2real_neural", checkpoint_path=cfg.policy_checkpoint, device="cpu")
    if pol.net is not None:
        _ok(
            f"Loaded trained neural estimator ({Path(cfg.policy_checkpoint).name} | "
            f"schema={pol.net_schema}, C={pol.net_in_channels}, T={pol.net_seq_len})"
        )
    else:
        _fail("Trained neural estimator failed to load from checkpoint!")
        ok = False

    return ok


def check_fr3(fr3_ip: str) -> bool:
    print(f"\n=== [3/4] Read-Only Franka FR3 Check ({fr3_ip}) ===")
    from bottle_squeeze_research.fr3_sim2real.fr3_kinematics_mj import from_franky_affine, try_import_franky

    franky = try_import_franky()
    if franky is None:
        _fail("franky is not installed — cannot connect to FR3.")
        return False
    try:
        robot = franky.Robot(fr3_ip)
        st = robot.state
        q = np.asarray(st.q, dtype=np.float64)
        T_ee = from_franky_affine(st.O_T_EE)
        wrench = np.asarray(st.O_F_ext_hat_K, dtype=np.float64).reshape(6)
        _ok(f"Connected to FR3 @ {fr3_ip} (read-only, ZERO motion issued)")
        print(f"         q (rad)    = {np.round(q, 3).tolist()}")
        print(f"         EE xyz (m) = {np.round(T_ee[:3, 3], 4).tolist()}")
        print(f"         Wrench (N) = {np.round(wrench[:3], 2).tolist()} (Fz={wrench[2]:+.2f} N)")
        return True
    except Exception as exc:
        _fail(f"Cannot connect to FR3 @ {fr3_ip}: {exc}")
        return False


def check_ros_hand_and_camera(check_hand: bool, check_camera: bool, timeout_s: float, save_overlay: Path | None) -> bool:
    print("\n=== [4/4] Read-Only ROS 2 Humble (RH5DG2 + RealSense D455) Check ===")
    try:
        import rclpy
        from rclpy.qos import QoSPresetProfiles
        from rh5dg2_interfaces.msg import HandState, TouchState
        from sensor_msgs.msg import CameraInfo, Image as RosImage
    except Exception as exc:
        _fail(f"ROS 2 imports failed ({exc}). Source /opt/ros/humble/setup.bash and ws_rh5dg2/install/setup.bash first!")
        return False

    from bottle_squeeze_research.fr3_sim2real.config import WorkcellConfig
    from bottle_squeeze_research.fr3_sim2real.real_backend import _decode_ros_depth_image, _decode_ros_rgb_image
    from bottle_squeeze_research.fr3_sim2real.third_person_perception import (
        ThirdPersonBottleDetector,
        get_third_person_calibration,
        render_detection_overlay,
    )

    cfg = WorkcellConfig.load()
    ns = "/" + cfg.hand_namespace.strip("/")
    if not rclpy.ok():
        rclpy.init(args=[])
    node = rclpy.create_node("bottle_squeeze_preflight_readonly")

    box = {"hs": None, "ts": None, "rgb": None, "depth": None, "info": None}
    sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
    if check_hand:
        node.create_subscription(HandState, f"{ns}/state", lambda m: box.__setitem__("hs", m), 1)
        node.create_subscription(TouchState, f"{ns}/touch", lambda m: box.__setitem__("ts", m), sensor_qos)
    if check_camera:
        node.create_subscription(RosImage, cfg.real_cam_color_topic, lambda m: box.__setitem__("rgb", m), sensor_qos)
        node.create_subscription(RosImage, cfg.real_cam_depth_topic, lambda m: box.__setitem__("depth", m), sensor_qos)
        node.create_subscription(CameraInfo, cfg.real_cam_info_topic, lambda m: box.__setitem__("info", m), sensor_qos)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        h_done = (not check_hand) or (box["hs"] is not None and box["ts"] is not None)
        c_done = (not check_camera) or (box["rgb"] is not None and box["depth"] is not None)
        if h_done and c_done:
            break

    ok = True
    if check_hand:
        hs = box["hs"]
        ts = box["ts"]
        if hs is None:
            _fail(f"No HandState received on {ns}/state within {timeout_s:.1f}s (is ws_rh5dg2 driver running?)")
            ok = False
        else:
            errs = [int(e) for e in hs.error_code if int(e) != 0]
            if hs.connected and hs.enabled and not hs.stale and hs.angle_valid and not errs:
                _ok(f"RH5DG2 {ns}/state healthy (connected=True, enabled=True, angle_raw={list(hs.angle_raw)})")
            else:
                _fail(
                    f"RH5DG2 {ns}/state NOT ready: connected={hs.connected}, enabled={hs.enabled}, "
                    f"stale={hs.stale}, angle_valid={hs.angle_valid}, errors={errs}"
                )
                ok = False
        if ts is None or not ts.valid:
            _fail(f"No valid TouchState received on {ns}/touch within {timeout_s:.1f}s")
            ok = False
        else:
            fn = [round(float(x), 2) for x in ts.normal_force_n]
            pr = list(ts.palm_raw)
            palm = [round(pr[0] * 0.01, 2), round(pr[3] * 0.01, 2), round(pr[6] * 0.01, 2)]
            _ok(f"RH5DG2 {ns}/touch healthy (fingers_N={fn}, palm_N={palm})")

    if check_camera:
        if box["rgb"] is None or box["depth"] is None:
            _fail(
                f"Missing third-person RGB-D topics (rgb={box['rgb'] is not None}, depth={box['depth'] is not None}) "
                f"on [{cfg.real_cam_color_topic}, {cfg.real_cam_depth_topic}]"
            )
            ok = False
        else:
            rgb = _decode_ros_rgb_image(box["rgb"])
            depth = _decode_ros_depth_image(box["depth"], depth_scale=cfg.real_cam_depth_scale)
            calib = get_third_person_calibration(cfg)
            if box["info"] is not None and cfg.third_person_intrinsics_fx_fy_cx_cy is None:
                K = list(box["info"].k)
                if len(K) == 9 and K[0] > 10.0:
                    calib.fx, calib.fy, calib.cx, calib.cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
                    calib.width, calib.height = int(box["info"].width), int(box["info"].height)
            det = ThirdPersonBottleDetector(cfg, calib).detect_bottle(rgb, depth)
            _ok(f"RealSense RGB-D decoded cleanly (rgb={rgb.shape}, depth={depth.shape}, valid_depth_px={int(np.sum(depth > 0.1))})")
            if det.valid:
                n_obs = 0 if det.obstacle_pts_base is None else len(det.obstacle_pts_base)
                _ok(
                    f"Bottle detected! XY=({det.center_xy_m[0]:.3f}, {det.center_xy_m[1]:.3f}) m, "
                    f"table_z={det.base_z_m:.3f} m, upright={det.is_upright}, conf={det.confidence:.2f}, obstacle_voxels={n_obs}"
                )
            else:
                _warn(f"Camera streaming OK, but no bottle currently detected in pickup zone ({det.reason}).")
            if save_overlay is not None:
                from PIL import Image

                save_overlay.parent.mkdir(parents=True, exist_ok=True)
                ov = render_detection_overlay(rgb, det, calib, cfg)
                Image.fromarray(ov).save(save_overlay)
                _ok(f"Saved live detection overlay -> {save_overlay}")

    node.destroy_node()
    rclpy.shutdown()
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only preflight check for FR3 + RH5DG2 + RealSense D455")
    parser.add_argument("--offline", action="store_true", help="Only run offline environment, asset, IK, and checkpoint checks")
    parser.add_argument("--fr3-ip", type=str, default=None, help="Franka FR3 FCI IP (read-only state check)")
    parser.add_argument("--check-ros", action="store_true", help="Check live RH5DG2 ROS 2 topics (/inspire/right/state & touch)")
    parser.add_argument("--check-camera", action="store_true", help="Check live RealSense D455 RGB-D topics + bottle detection")
    parser.add_argument("--timeout", type=float, default=4.0, help="ROS 2 topic listen timeout (seconds)")
    parser.add_argument("--save-overlay", type=Path, default=None, help="Save live camera detection overlay PNG")
    args = parser.parse_args()

    all_ok = check_offline()
    if not args.offline:
        if args.fr3_ip:
            all_ok = check_fr3(args.fr3_ip) and all_ok
        if args.check_ros or args.check_camera:
            all_ok = check_ros_hand_and_camera(args.check_ros, args.check_camera, args.timeout, args.save_overlay) and all_ok

    print("\n==================================================================")
    if all_ok:
        print(" [ALL PREFLIGHT CHECKS PASSED] Safe to proceed!")
        return 0
    print(" [PREFLIGHT FAILED] Resolve the [FAIL] items above before running live hardware.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
