"""
Real-Hardware Backend (`RealFR3RH5DG2Backend`) and Hardware-Contract Dry-Run Backend (`DryRunHardwareBackend`).

Directly bridges our unified `Sim2RealBottlePolicy` onto:
  1. Real Franka Research 3 (FR3) via `franky-control 2.0.0`:
       - Supports native `cartesian_impedance` (`franky.CartesianImpedanceTracker` + `PostureTask`, RECOMMENDED),
         `cartesian` (`franky.CartesianMotion` with `franky.Affine`), and
         `joint` (`franky.Model`-backed IK + `franky.JointMotion`).
       - Reads `robot.state.q`, `dq`, `O_T_EE`, `F_T_EE`, and `O_F_ext_hat_K` (for hover bottle weighing!).
       - Enforces exclusive FCI IP file lock, feedback-gap guard (`MAX_FEEDBACK_GAP_RAD`), and clean stop on exit.
  2. Real Inspiring Robotics RH5DG2 right hand via ROS 2 Humble (`rh5dg2_interfaces`):
       - Subscribes to `/inspire/right/state` (`HandState`), `/inspire/right/touch` (`TouchState`),
         and `/inspire/right/command_result` (`CommandResult`).
       - Publishes quantized `int16[13]` (0.1 deg) commands to `/inspire/right/angle_set` (`JointCommand`)
         strictly validated through `RH5DG2JointMapper` (`registers.hpp`).
       - Optionally subscribes to an overhead camera bead-width topic (`std_msgs/Float32`); gracefully
         runs purely from tactile + FR3 weighing when no camera is connected!
"""

from __future__ import annotations

import fcntl
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import WorkcellConfig
from .fr3_kinematics_mj import (
    FR3Kinematics,
    flange_target_for_bottle_nozzle,
    from_franky_affine,
    make_tf,
    quat_wxyz_to_rotmat,
    quat_xyzw_to_wxyz,
    rotmat_to_quat_wxyz,
    to_franky_affine,
    try_import_franky,
)
from .robot_interface import RH5DG2JointMapper, RobotAction, RobotBackend, RobotObservation
from .third_person_perception import (
    BottleDetection3D,
    CameraCalibration,
    ThirdPersonBottleDetector,
    get_third_person_calibration,
    render_detection_overlay,
)


def _decode_ros_rgb_image(msg) -> Optional[np.ndarray]:
    """Pure-NumPy decoder for ROS 2 sensor_msgs/Image RGB/BGR messages (zero cv_bridge ABI hazard)."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    enc = str(msg.encoding).lower()
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    step = int(msg.step)
    if enc in ("rgb8", "bgr8"):
        if len(buf) < h * step:
            return None
        arr = buf[: h * step].reshape(h, step)[:, : w * 3].reshape(h, w, 3)
        return arr[:, :, ::-1].copy() if enc == "bgr8" else arr.copy()
    if enc in ("rgba8", "bgra8"):
        if len(buf) < h * step:
            return None
        arr = buf[: h * step].reshape(h, step)[:, : w * 4].reshape(h, w, 4)[:, :, :3]
        return arr[:, :, ::-1].copy() if enc == "bgra8" else arr.copy()
    return None


def _decode_ros_depth_image(msg, depth_scale: float = 0.001) -> Optional[np.ndarray]:
    """Pure-NumPy decoder for ROS 2 sensor_msgs/Image depth messages (16UC1 mm or 32FC1 m -> float32 meters)."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    enc = str(msg.encoding).lower()
    step = int(msg.step)
    if enc in ("16uc1", "mono16"):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if len(buf) < h * step:
            return None
        rows = buf[: h * step].reshape(h, step)[:, : w * 2].copy()
        depth_u16 = np.frombuffer(rows.tobytes(), dtype=np.uint16).reshape(h, w)
        return depth_u16.astype(np.float32) * float(depth_scale)
    if enc == "32fc1":
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if len(buf) < h * step:
            return None
        rows = buf[: h * step].reshape(h, step)[:, : w * 4].copy()
        depth_f32 = np.frombuffer(rows.tobytes(), dtype=np.float32).reshape(h, w)
        return np.where(np.isfinite(depth_f32), depth_f32, 0.0).astype(np.float32)
    return None


class HardwareSafetyError(RuntimeError):
    """Raised when a hardware safety gate trips (stale feedback, motor error, feedback gap, driver reject)."""


class _ArmFileLock:
    """Exclusive per-FR3-IP lock preventing two local processes from commanding the same arm."""

    def __init__(self, ip: str):
        self.ip = ip
        self._fp = None

    def acquire(self):
        lock_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/fr3-bottle-{os.getuid()}")
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        self._fp = (lock_dir / f"fr3-{self.ip}.lock").open("a")
        try:
            fcntl.flock(self._fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._fp.close()
            self._fp = None
            raise HardwareSafetyError(f"Another local process already holds the FR3 lock for {self.ip}") from exc

    def release(self):
        if self._fp is not None:
            try:
                fcntl.flock(self._fp, fcntl.LOCK_UN)
                self._fp.close()
            finally:
                self._fp = None


class RealFR3RH5DG2Backend(RobotBackend):
    """
    Production real-robot backend combining Franka FR3 (`franky`) + RH5DG2 (`ROS 2`).
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        fr3_ip: str,
        fr3_control_mode: str = "cartesian_impedance",
        start_mode: str = "table_upright",
        camera_width_topic: Optional[str] = "/bottle_vision/bead_width_mm",
        enable_third_person_camera: bool = True,
        save_detect_overlay: Optional[Path] = None,
        auto_approach: bool = False,
        require_touch: bool = True,
        max_state_age_s: float = 0.60,
    ):
        if fr3_control_mode not in ("cartesian_impedance", "cartesian", "joint"):
            raise ValueError(f"Unsupported fr3_control_mode: {fr3_control_mode}")
        if start_mode not in ("table_upright", "in_hand"):
            raise ValueError(f"Unsupported start_mode: {start_mode}")
        self.cfg = cfg
        self.fr3_ip = fr3_ip
        self.fr3_control_mode = fr3_control_mode
        self.start_mode = start_mode
        self.camera_width_topic = camera_width_topic
        self.enable_third_person_camera = enable_third_person_camera
        self.save_detect_overlay = Path(save_detect_overlay) if save_detect_overlay is not None else None
        self._overlay_saved = False
        self.auto_approach = auto_approach
        self.require_touch = require_touch
        self.max_state_age_s = max_state_age_s
        self.dt = 1.0 / float(cfg.policy_hz)

        self.hand_mapper = RH5DG2JointMapper(cfg.side)
        self.tp_calib: CameraCalibration = get_third_person_calibration(cfg)
        self.tp_detector = ThirdPersonBottleDetector(cfg, self.tp_calib)
        self._lock_file = _ArmFileLock(fr3_ip)
        self._lock_file.acquire()

        self.franky = try_import_franky()
        if self.franky is None:
            self._lock_file.release()
            raise ImportError(
                "franky is not installed. Run ./scripts/setup_ubuntu22_humble.sh (or pip install franky-control)."
            )

        # Connect to real Franka FR3 via FCI
        self.robot = self.franky.Robot(fr3_ip)
        self.robot.relative_dynamics_factor = float(cfg.fr3_relative_dynamics)
        # Attach live libfranka robot.model into FR3Kinematics so IK uses exact real-arm kinematics!
        self.kin = FR3Kinematics(cfg.fr3_urdf, franky_model=self.robot.model)
        self._F_T_EE = self._read_F_T_EE()
        self._F_T_EE_inv = np.linalg.inv(self._F_T_EE)
        self._tracker = None
        self._issued_motion = False
        self._last_arm_q_goal: Optional[np.ndarray] = None

        # Connect to ROS 2 RH5DG2 driver + third-person RealSense D455 topics
        self._ros_lock = threading.RLock()
        self._hand_state_msg: Any = None
        self._hand_state_mono = 0.0
        self._touch_msg: Any = None
        self._touch_mono = 0.0
        self._cam_width_mm: Optional[float] = None
        self._cam_mono = 0.0
        self._tp_rgb: Optional[np.ndarray] = None
        self._tp_rgb_mono = 0.0
        self._tp_depth_m: Optional[np.ndarray] = None
        self._tp_depth_mono = 0.0
        self._last_bottle_det: Optional[BottleDetection3D] = None
        self._last_det_mono = 0.0
        self._T_flange_hf = make_tf(
            cfg.flange_from_hand_flange_xyz_m,
            quat_wxyz_to_rotmat(cfg.flange_from_hand_flange_wxyz),
        )
        self._p_nozzle_in_hf = np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64)
        self._prev_nozzle_base: Optional[np.ndarray] = None
        self._rgb_w_hist: list[float] = []
        self._hand_configured = False
        self._driver_fault: Optional[str] = None
        self._cmd_id = 0
        self._start_mono = time.monotonic()

        self._init_ros_node()
        # NOTE: CartesianImpedanceTracker is started LAZILY on the first send_action() AFTER
        # wait_until_ready(), tare_empty_hand(), and move_to_start_pose_safely() complete so
        # blocking JointMotion startup NEVER preempts or kills the 1 kHz impedance controller!

    def _read_F_T_EE(self) -> np.ndarray:
        """Read configured flange-to-EE transform from FR3 state (identity if unset)."""
        state = self.robot.state
        if hasattr(state, "F_T_EE"):
            f_t_ee = state.F_T_EE
            return from_franky_affine(f_t_ee) if hasattr(f_t_ee, "matrix") else np.asarray(f_t_ee, dtype=np.float64).reshape(4, 4)
        return np.eye(4, dtype=np.float64)

    def _init_ros_node(self):
        import rclpy  # type: ignore
        from rclpy.qos import QoSPresetProfiles  # type: ignore
        from rh5dg2_interfaces.msg import CommandResult, HandState, JointCommand, TouchState  # type: ignore
        from sensor_msgs.msg import CameraInfo, Image as RosImage  # type: ignore
        from std_msgs.msg import Float32  # type: ignore

        self._rclpy = rclpy
        self._JointCommand = JointCommand
        if not rclpy.ok():
            rclpy.init(args=[])
        ns = "/" + self.cfg.hand_namespace.strip("/")
        self._node = rclpy.create_node("fr3_bottle_sim2real_node")
        self._angle_pub = self._node.create_publisher(JointCommand, f"{ns}/angle_set", 1)
        self._speed_pub = self._node.create_publisher(JointCommand, f"{ns}/speed_set", 1)
        self._force_pub = self._node.create_publisher(JointCommand, f"{ns}/force_set", 1)
        self._mode_pub = self._node.create_publisher(JointCommand, f"{ns}/mode_set", 1)
        self._node.create_subscription(HandState, f"{ns}/state", self._on_hand_state, 1)
        self._node.create_subscription(
            TouchState, f"{ns}/touch", self._on_touch_state, QoSPresetProfiles.SENSOR_DATA.value
        )
        self._node.create_subscription(CommandResult, f"{ns}/command_result", self._on_cmd_result, 10)
        if self.camera_width_topic:
            self._node.create_subscription(Float32, self.camera_width_topic, self._on_cam_width, 1)
        if self.enable_third_person_camera:
            sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
            self._node.create_subscription(RosImage, self.cfg.real_cam_color_topic, self._on_tp_color, sensor_qos)
            self._node.create_subscription(RosImage, self.cfg.real_cam_depth_topic, self._on_tp_depth, sensor_qos)
            self._node.create_subscription(CameraInfo, self.cfg.real_cam_info_topic, self._on_tp_info, sensor_qos)

        # Spin ROS callbacks in a clean daemon thread so policy loop stays jitter-free
        self._stop_ros = threading.Event()
        self._ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self._ros_thread.start()

    def _spin_ros(self):
        while not self._stop_ros.is_set() and self._rclpy.ok():
            self._rclpy.spin_once(self._node, timeout_sec=0.01)

    def _on_hand_state(self, msg):
        with self._ros_lock:
            self._hand_state_msg = msg
            self._hand_state_mono = time.monotonic()

    def _on_touch_state(self, msg):
        with self._ros_lock:
            self._touch_msg = msg
            self._touch_mono = time.monotonic()

    def _on_cmd_result(self, msg):
        if not msg.accepted:
            with self._ros_lock:
                self._driver_fault = f"RH5DG2 driver rejected cmd {msg.command_id}: {msg.message}"

    def _on_cam_width(self, msg):
        val = float(msg.data)
        if math.isfinite(val) and val >= 0.0:
            with self._ros_lock:
                self._cam_width_mm = val
                self._cam_mono = time.monotonic()

    def _on_tp_color(self, msg):
        rgb = _decode_ros_rgb_image(msg)
        if rgb is not None:
            with self._ros_lock:
                self._tp_rgb = rgb
                self._tp_rgb_mono = time.monotonic()

    def _on_tp_depth(self, msg):
        depth_m = _decode_ros_depth_image(msg, depth_scale=self.cfg.real_cam_depth_scale)
        if depth_m is not None:
            with self._ros_lock:
                self._tp_depth_m = depth_m
                self._tp_depth_mono = time.monotonic()

    def _on_tp_info(self, msg):
        # Adopt real D455 factory intrinsics unless explicit overrides were saved in workcell_config.json
        if self.cfg.third_person_intrinsics_fx_fy_cx_cy is not None:
            return
        K = list(msg.k)
        if len(K) == 9 and K[0] > 10.0 and K[4] > 10.0:
            with self._ros_lock:
                self.tp_detector.update_intrinsics(
                    width=int(msg.width),
                    height=int(msg.height),
                    fx=float(K[0]),
                    fy=float(K[4]),
                    cx=float(K[2]),
                    cy=float(K[5]),
                )

    def configure_hand_defaults(self) -> None:
        """
        Explicitly initialize real RH5DG2 mode/speed/force registers before motion so leftover
        force-control mode or low force/speed settings from previous sessions NEVER sabotage grasp/squeeze!
        """
        if self._hand_configured:
            return
        spd = int(np.clip(int(self.cfg.hand_init_speed_raw), 100, 2500))
        frc = int(np.clip(int(self.cfg.hand_init_force_raw), 200, 1000))
        for pub, vals in (
            (self._mode_pub, [0] * 13),     # mode 0 = position + speed/force protection
            (self._speed_pub, [spd] * 13),  # smooth responsive speed
            (self._force_pub, [frc] * 13),  # firm holding & viscous-paste squeeze force ceiling
        ):
            msg = self._JointCommand()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = f"{self.cfg.side}_hand_base"
            self._cmd_id += 1
            msg.command_id = self._cmd_id
            msg.values = list(vals)
            pub.publish(msg)
            time.sleep(0.06)
        self._hand_configured = True
        print(f"[RealRH5DG2] Initialized mode=0 (pos+guard), speed={spd}/2500, force={frc}/1000", flush=True)

    def _ensure_impedance_tracker(self) -> None:
        """Lazily start franky CartesianImpedanceTracker AFTER startup moves finish."""
        if self._tracker is not None:
            if not self._tracker.is_running:
                raise HardwareSafetyError("FR3 CartesianImpedanceTracker stopped unexpectedly (FCI reflex/limit?).")
            return
        posture_q = self.cfg.fr3_upright_pick_seed_rad if self.start_mode == "table_upright" else self.cfg.fr3_grasp_seed_rad
        posture_k = (
            np.array([2.5, 2.5, 2.5, 2.5, 1.5, 1.5, 0.3], dtype=np.float64)
            if self.start_mode == "table_upright"
            else np.array([4.0, 4.0, 4.0, 4.0, 2.0, 2.0, 1.2], dtype=np.float64)
        )
        posture = self.franky.PostureTask(
            target=np.asarray(posture_q, dtype=np.float64),
            stiffness=posture_k,
        )
        self._tracker = self.franky.CartesianImpedanceTracker(
            self.robot,
            translational_stiffness=700.0,
            rotational_stiffness=52.0,
            translational_error_clip=np.array([0.045, 0.045, 0.045], dtype=np.float64),
            rotational_error_clip=np.array([0.28, 0.28, 0.28], dtype=np.float64),
            posture_task=posture,
            period=None,  # run_episode(realtime=True) paces exact 20 Hz loop -> zero double-sleep!
        )

    def wait_until_ready(self, timeout_s: float = 6.0) -> None:
        """Verify live FR3, fresh RH5DG2 state + touch, and third-person D455 RGB-D (if table_upright)."""
        need_tp = self.enable_third_person_camera and self.start_mode == "table_upright"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._ros_lock:
                hs = self._hand_state_msg
                ts = self._touch_msg
                hs_ok = hs is not None and hs.connected and hs.enabled and not hs.stale and hs.angle_valid and not any(hs.error_code)
                ts_ok = (not self.require_touch) or (ts is not None and ts.valid)
                tp_ok = (not need_tp) or (self._tp_rgb is not None and self._tp_depth_m is not None)
            if hs_ok and ts_ok and tp_ok:
                self.configure_hand_defaults()
                return
            time.sleep(0.05)
        with self._ros_lock:
            hs = self._hand_state_msg
            ts = self._touch_msg
            hs_detail = "none" if hs is None else f"conn={hs.connected},en={hs.enabled},stale={hs.stale},ang_ok={hs.angle_valid},err={any(hs.error_code)}"
            ts_detail = "none" if ts is None else f"valid={ts.valid}"
            rgb_ok = self._tp_rgb is not None
            depth_ok = self._tp_depth_m is not None
        raise HardwareSafetyError(
            f"Timed out waiting for ready hardware on {self.cfg.hand_namespace}: "
            f"hand_state=[{hs_detail}], touch=[{ts_detail}, required={self.require_touch}], "
            f"third_person_rgbd=[rgb={rgb_ok}, depth={depth_ok}, required={need_tp}, "
            f"topics=({self.cfg.real_cam_color_topic}, {self.cfg.real_cam_depth_topic})]"
        )

    def tare_empty_hand(self, duration_s: float = 0.8, move_to_weigh_pose: Optional[bool] = None) -> float:
        """
        Sample empty-hand FR3 vertical force (sign-normalized) and store in `cfg.hand_empty_mass_tare_n`.
        When `auto_approach` is enabled, moves the empty hand to the EXACT inverted `WEIGH_HOVER` joint
        configuration first so pose-dependent overhang torque from uncalibrated hand/adapter/cable mass
        cancels out 100% identically during bottle weighing!
        """
        do_move = self.auto_approach if move_to_weigh_pose is None else bool(move_to_weigh_pose)
        if do_move:
            nozzle_w = np.array(
                [
                    self.cfg.path_origin_xy_m[0],
                    self.cfg.path_origin_xy_m[1],
                    self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m,
                ],
                dtype=np.float64,
            )
            T_w = flange_target_for_bottle_nozzle(nozzle_w, self.cfg)
            ik_w = self.kin.solve_ik(T_w, seed_q=self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
            if ik_w.success:
                q_cur = np.asarray(self.robot.state.q, dtype=np.float64)
                if float(np.max(np.abs(ik_w.q_rad - q_cur))) > 0.03:
                    print("[RealFR3] Moving empty hand to exact WEIGH_HOVER pose for pose-matched gravity tare...", flush=True)
                    self._issued_motion = True
                    self.robot.move(self.franky.JointMotion(self.franky.JointState(ik_w.q_rad.tolist())))
                time.sleep(0.25)
        samples = []
        t_end = time.monotonic() + duration_s
        sgn = float(self.cfg.fr3_wrench_sign)
        while time.monotonic() < t_end:
            samples.append(sgn * float(self.robot.state.O_F_ext_hat_K[2]))
            time.sleep(0.02)
        tare_n = float(np.median(samples))
        self.cfg.hand_empty_mass_tare_n = tare_n
        return tare_n

    def move_to_start_pose_safely(self) -> None:
        """Check distance to start pose (scan pose for table_upright, L-corner pose for in_hand); optional supervised move."""
        q_cur = np.asarray(self.robot.state.q, dtype=np.float64)
        if self.start_mode == "table_upright":
            q_target = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64)
            label = "third-person scan pose"
        else:
            nozzle0 = np.array(
                [self.cfg.path_origin_xy_m[0], self.cfg.path_origin_xy_m[1], self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m],
                dtype=np.float64,
            )
            T_flange0 = flange_target_for_bottle_nozzle(nozzle0, self.cfg)
            ik0 = self.kin.solve_ik(T_flange0, seed_q=self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
            if not ik0.success:
                raise HardwareSafetyError(f"Start pose IK failed on real FR3 model: {ik0}")
            q_target = ik0.q_rad
            label = "bottle coating start pose"
        gap = float(np.max(np.abs(q_target - q_cur)))
        if gap <= self.cfg.fr3_max_feedback_gap_rad:
            return
        if not self.auto_approach:
            raise HardwareSafetyError(
                f"Real FR3 is {gap:.3f} rad from {label} (limit {self.cfg.fr3_max_feedback_gap_rad:.2f} rad). "
                f"Pass --auto-approach after confirming clear workspace, or jog FR3 near {np.round(q_target, 3).tolist()}."
            )
        print(f"[RealFR3] Slowly moving to {label} (gap={gap:.3f} rad, dynamics={self.cfg.fr3_relative_dynamics})...", flush=True)
        motion = self.franky.JointMotion(self.franky.JointState(q_target.tolist()))
        self._issued_motion = True
        self.robot.move(motion)  # blocking slow move to start

    def get_observation(self) -> RobotObservation:
        now = time.monotonic()
        state = self.robot.state
        q_arm = np.asarray(state.q, dtype=np.float64)
        dq_arm = np.asarray(state.dq, dtype=np.float64)
        T_ee = from_franky_affine(state.O_T_EE)
        T_flange = T_ee @ self._F_T_EE_inv
        ee_pos = T_flange[:3, 3].copy()
        ee_quat = rotmat_to_quat_wxyz(T_flange[:3, :3])
        # Apply fr3_wrench_sign (-1.0 by default) so downward bottle weight = -m*g and upward table push = +F_push!
        ee_wrench = float(self.cfg.fr3_wrench_sign) * np.asarray(state.O_F_ext_hat_K, dtype=np.float64).reshape(6)

        with self._ros_lock:
            if self._driver_fault:
                raise HardwareSafetyError(self._driver_fault)
            hs = self._hand_state_msg
            ts = self._touch_msg
            hs_age = now - self._hand_state_mono
            ts_age = now - self._touch_mono
            cam_w = self._cam_width_mm if (self._cam_width_mm is not None and now - self._cam_mono < 0.6) else None
            tp_rgb = self._tp_rgb if (self._tp_rgb is not None and now - self._tp_rgb_mono < 1.5) else None
            tp_depth = self._tp_depth_m if (self._tp_depth_m is not None and now - self._tp_depth_mono < 1.5) else None

        # Run third-person RGB-D bottle detector (throttled cleanly to <= 10 Hz)
        bottle_det = self._last_bottle_det
        if self.enable_third_person_camera and tp_rgb is not None and tp_depth is not None and (now - self._last_det_mono) >= 0.095:
            det = self.tp_detector.detect_bottle(tp_rgb, tp_depth)
            self._last_bottle_det = det
            self._last_det_mono = now
            bottle_det = det
            if det.valid and self.save_detect_overlay is not None and not self._overlay_saved:
                from PIL import Image

                self.save_detect_overlay.parent.mkdir(parents=True, exist_ok=True)
                ov = render_detection_overlay(tp_rgb, det, self.tp_calib, self.cfg)
                Image.fromarray(ov).save(self.save_detect_overlay)
                self._overlay_saved = True
                print(
                    f"[ThirdPersonCam] Saved detection verification overlay -> {self.save_detect_overlay} "
                    f"(bottle XY=({det.center_xy_m[0]:.3f}, {det.center_xy_m[1]:.3f}) m, upright={det.is_upright})",
                    flush=True,
                )

        # Auto-capture clean empty-plate RGB reference whenever nozzle is safely high above the plate!
        # Enables background-subtracted, shadow-invariant width detection for ANY fluid color & background!
        T_base_hf = T_flange @ self._T_flange_hf
        nozzle_base = T_base_hf[:3, :3] @ self._p_nozzle_in_hf + T_base_hf[:3, 3]
        if (
            self.enable_third_person_camera
            and tp_rgb is not None
            and (nozzle_base[2] - self.cfg.plate_top_z_m) > 0.085
            and len(self.tp_detector._plate_bg_frames) < 5
        ):
            self.tp_detector.capture_plate_background(tp_rgb, max_frames=5)

        # Fallback: if no dedicated bead-width topic is active, estimate bead width from third-person RGB
        # while nozzle is actively moving over the test plate!
        if cam_w is None and self.enable_third_person_camera and tp_rgb is not None and self._prev_nozzle_base is not None:
            dxy = nozzle_base[:2] - self._prev_nozzle_base[:2]
            if float(np.linalg.norm(dxy)) > 0.0005 and (nozzle_base[2] - self.cfg.plate_top_z_m) < 0.035:
                w_est = self.tp_detector.estimate_bead_width_from_rgb(tp_rgb, nozzle_base[:2], dxy)
                if w_est is not None:
                    self._rgb_w_hist.append(float(w_est))
                    if len(self._rgb_w_hist) > 3:
                        self._rgb_w_hist.pop(0)
                    cam_w = float(np.median(self._rgb_w_hist))
        self._prev_nozzle_base = nozzle_base.copy()

        hand_ok = (
            hs is not None
            and hs.connected
            and hs.enabled
            and not hs.stale
            and hs.angle_valid
            and hs_age <= self.max_state_age_s
            and not any(hs.error_code)
        )
        if not hand_ok:
            raise HardwareSafetyError(
                f"RH5DG2 feedback invalid/stale (age={hs_age:.2f}s, status={getattr(hs, 'status', 'none')})"
            )
        q_hand_rad = self.hand_mapper.raw_to_rad(hs.angle_raw)

        # Real RH5DG2 serial polls touch at ~1.0 Hz (right.yaml); allow up to 2.5 s before tripping stale-touch!
        touch_ok = ts is not None and ts.valid and ts_age <= max(self.max_state_age_s, 2.5)
        if touch_ok:
            fn_5 = np.asarray(ts.normal_force_n, dtype=np.float64)
            ft_5 = np.asarray(ts.tangential_force_n, dtype=np.float64)
            # TouchState.msg: palm_raw[9] = 3 triples of (normal_0.01N, tangential_0.01N, dir_deg)
            pr = list(ts.palm_raw)
            palm_3 = np.array([pr[0] * 0.01, pr[3] * 0.01, pr[6] * 0.01], dtype=np.float64)
        else:
            if self.require_touch:
                raise HardwareSafetyError(f"RH5DG2 touch feedback stale/invalid (age={ts_age:.2f}s)")
            fn_5 = np.zeros(5, dtype=np.float64)
            ft_5 = np.zeros(5, dtype=np.float64)
            palm_3 = np.zeros(3, dtype=np.float64)

        return RobotObservation(
            timestamp_s=now - self._start_mono,
            q_arm=q_arm,
            dq_arm=dq_arm,
            ee_pos_m=ee_pos,
            ee_quat_wxyz=ee_quat,
            ee_wrench_ext_n_nm=ee_wrench,
            q_hand_rad=q_hand_rad,
            touch_normal_n=fn_5,
            touch_tangential_n=ft_5,
            palm_normal_n=palm_3,
            camera_bead_width_mm=cam_w,
            bottle_detection=bottle_det,
            third_person_rgb=tp_rgb,
            third_person_depth_m=tp_depth,
            arm_valid=True,
            hand_valid=hand_ok,
            touch_valid=touch_ok,
        )

    def send_action(self, action: RobotAction) -> None:
        # 1. Verify FR3 feedback gap before sending any motion!
        q_meas = np.asarray(self.robot.state.q, dtype=np.float64)
        q_tgt = np.asarray(action.q_arm_target, dtype=np.float64)
        gap = float(np.max(np.abs(q_tgt - q_meas)))
        if gap > self.cfg.fr3_max_feedback_gap_rad:
            raise HardwareSafetyError(
                f"FR3 safety trip: target joint gap {gap:.3f} rad > limit {self.cfg.fr3_max_feedback_gap_rad:.2f} rad"
            )

        # 2. Send FR3 motion via franky
        if self.fr3_control_mode == "cartesian_impedance":
            self._ensure_impedance_tracker()
            assert self._tracker is not None
            T_flange = action.target_flange_T if action.target_flange_T is not None else self.kin.fk_flange(q_tgt)
            T_ee_tgt = T_flange @ self._F_T_EE
            self._tracker.set_target(to_franky_affine(T_ee_tgt))
            if self._tracker.tick() is None:
                raise HardwareSafetyError("FR3 CartesianImpedanceTracker lost control during tick.")
            self._issued_motion = True
        elif self.fr3_control_mode == "cartesian":
            if self._issued_motion:
                self.robot.poll_motion()
            T_flange = action.target_flange_T if action.target_flange_T is not None else self.kin.fk_flange(q_tgt)
            T_ee_tgt = T_flange @ self._F_T_EE
            motion = self.franky.CartesianMotion(self.franky.RobotPose(to_franky_affine(T_ee_tgt)))
            self._issued_motion = True
            self.robot.move(motion, asynchronous=True)
        else:
            if self._issued_motion:
                self.robot.poll_motion()
            if self._last_arm_q_goal is None or float(np.max(np.abs(q_tgt - self._last_arm_q_goal))) > 1e-4:
                motion = self.franky.JointMotion(self.franky.JointState(q_tgt.tolist()))
                self._issued_motion = True
                self.robot.move(motion, asynchronous=True)
                self._last_arm_q_goal = q_tgt.copy()

        # 3. Publish RH5DG2 13-channel angle_set (strictly hardware-clamped int16 in 0.1 deg)
        raw_vals, _ = self.hand_mapper.rad_to_raw(
            action.q_hand_target_rad, skip_mask=action.hand_skip_mask, clamp=True
        )
        msg = self._JointCommand()
        stamp = self._node.get_clock().now()
        msg.header.stamp = stamp.to_msg()
        msg.header.frame_id = f"{self.cfg.side}_hand_base"
        self._cmd_id += 1
        msg.command_id = self._cmd_id
        msg.values = [int(v) for v in raw_vals]
        self._angle_pub.publish(msg)

    def stop(self) -> None:
        # Stop FR3 arm gracefully (keep hand holding bottle — NEVER drop bottle on arm stop!)
        try:
            if self._tracker is not None and self._tracker.is_running:
                self._tracker.stop()
            elif self._issued_motion:
                try:
                    if self.robot.poll_motion():
                        self.robot.move(self.franky.JointStopMotion(), asynchronous=True)
                        if not self.robot.join_motion(timeout=1.0):
                            self.robot.stop()
                except Exception:
                    self.robot.stop()
        finally:
            self._stop_ros.set()
            if hasattr(self, "_node"):
                self._node.destroy_node()
            self._lock_file.release()


class DryRunHardwareBackend(RobotBackend):
    """
    Offline Hardware-Contract Validator (`--mode dry-run`).
    Exercises the EXACT same `franky.Affine` conversion, `RH5DG2JointMapper.rad_to_raw()` quantization,
    FR3 feedback-gap safety gate, and 20 Hz loop timing as `RealFR3RH5DG2Backend` — backed internally
    by MuJoCo physics so every real-robot check is verified BEFORE powering on the physical FR3!
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        fill_ratio: float = 0.50,
        viscosity_scale: float = 1.0,
        wall_stiffness_scale: float = 1.0,
        start_mode: str = "table_upright",
        bottle_pickup_xy: Optional[tuple[float, float]] = None,
        bottle_yaw_rad: Optional[float] = None,
        enable_dr: bool = True,
        save_detect_overlay: Optional[Path] = None,
        inject_gap_fault_at_step: Optional[int] = None,
        realtime_sleep: bool = False,
    ):
        from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend

        self.cfg = cfg
        self.start_mode = start_mode
        self.franky = try_import_franky()
        self.hand_mapper = RH5DG2JointMapper(cfg.side)
        self.sim = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=fill_ratio,
            viscosity_scale=viscosity_scale,
            wall_stiffness_scale=wall_stiffness_scale,
            dr_cfg=DomainRandomizationConfig(enabled=enable_dr),
            enable_camera=True,
            update_visuals=False,
            start_mode=start_mode,
            bottle_pickup_xy=bottle_pickup_xy,
        )
        if bottle_yaw_rad is not None or bottle_pickup_xy is not None:
            self.sim.reset(
                fill_ratio=fill_ratio,
                viscosity_scale=viscosity_scale,
                wall_stiffness_scale=wall_stiffness_scale,
                start_mode=start_mode,
                bottle_pickup_xy=bottle_pickup_xy,
                bottle_yaw_rad=bottle_yaw_rad,
            )
        if save_detect_overlay is not None and start_mode == "table_upright":
            from PIL import Image

            ov_path = Path(save_detect_overlay)
            ov_path.parent.mkdir(parents=True, exist_ok=True)
            obs0 = self.sim.get_observation()
            if obs0.third_person_rgb is not None and obs0.bottle_detection is not None:
                ov = render_detection_overlay(obs0.third_person_rgb, obs0.bottle_detection, self.sim.tp_calib, cfg)
                Image.fromarray(ov).save(ov_path)
        self.kin = self.sim.kin
        self.inject_gap_fault_at_step = inject_gap_fault_at_step
        self.realtime_sleep = realtime_sleep
        self.step_count = 0
        self.raw_commands_sent: list[list[int]] = []
        self.affines_verified = 0
        self.clamped_count = 0
        self.stopped = False

    def get_observation(self) -> RobotObservation:
        return self.sim.get_observation()

    def send_action(self, action: RobotAction) -> None:
        self.step_count += 1
        obs = self.sim.get_observation()

        # 1. Exact feedback-gap safety check (identical to RealFR3RH5DG2Backend!)
        q_tgt = np.asarray(action.q_arm_target, dtype=np.float64)
        if self.inject_gap_fault_at_step is not None and self.step_count == self.inject_gap_fault_at_step:
            q_tgt = obs.q_arm + 0.30  # Deliberate fault injection test!
        gap = float(np.max(np.abs(q_tgt - obs.q_arm)))
        if gap > self.cfg.fr3_max_feedback_gap_rad:
            raise HardwareSafetyError(
                f"[DRY-RUN SAFETY TRIP] FR3 joint gap {gap:.3f} rad > limit {self.cfg.fr3_max_feedback_gap_rad:.2f} rad"
            )

        # 2. Verify franky.Affine serialization if franky is installed
        if self.franky is not None and action.target_flange_T is not None:
            aff = to_franky_affine(action.target_flange_T)
            mat_back = from_franky_affine(aff)
            if float(np.max(np.abs(mat_back - action.target_flange_T))) > 1e-5:
                raise HardwareSafetyError("franky.Affine roundtrip mismatch!")
            self.affines_verified += 1

        # 3. Exact RH5DG2 int16 register encoding & range validation
        raw_vals, clamped = self.hand_mapper.rad_to_raw(
            action.q_hand_target_rad, skip_mask=action.hand_skip_mask, clamp=True
        )
        if np.any(clamped):
            self.clamped_count += int(np.sum(clamped))
        self.raw_commands_sent.append([int(v) for v in raw_vals])

        # 4. Step underlying MuJoCo physics
        self.sim.send_action(action)
        if self.realtime_sleep:
            time.sleep(1.0 / float(self.cfg.policy_hz))

    def stop(self) -> None:
        self.stopped = True
        self.sim.stop()
