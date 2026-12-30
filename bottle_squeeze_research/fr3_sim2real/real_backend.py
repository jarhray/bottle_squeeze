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
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .car_glass_workpiece import (
    CarGlassPerimeterTrajectory,
    build_workcell_trajectory,
    get_workcell_path_origin_xy,
)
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
from .robot_interface import (
    PaxiniH15MotorMapper,
    RH5DG2JointMapper,
    RobotAction,
    RobotBackend,
    RobotObservation,
    compute_paxini_327_tactile_summary,
    compute_paxini_press_position_tactile_summary,
    create_hand_mapper,
)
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


class _LiveCameraVideoRecorder:
    """
    Lightweight background MP4 video recorder for real-hardware third-person RGB-D diagnosis.
    Pipes HUD-annotated frames (phase, FR3 EE/flange projection, pickup ROI, L-corner path,
    detected bottle axis, wrist Fz, tactile sum) into `ffmpeg` so every live run — including
    startup moves, [Step-Confirm] pauses, and any [SAFETY STOP] — is captured for replay!
    """

    def __init__(self, backend: "RealFR3RH5DG2Backend", out_path: Path, fps: float = 12.0, max_width: int = 960):
        self._backend = backend
        self.out_path = Path(out_path)
        self.fps = float(fps)
        self.max_width = int(max_width)
        self._stop_evt = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._frame_count = 0
        self._out_size: Optional[tuple[int, int]] = None
        self._t0 = time.monotonic()
        self._ffmpeg = shutil.which("ffmpeg")
        self._thread: Optional[threading.Thread] = None
        if self._ffmpeg:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            print("[VideoRecorder] WARN: ffmpeg not found; skipping live camera MP4 recording.", flush=True)

    def _start_ffmpeg(self, w: int, h: int) -> bool:
        assert self._ffmpeg is not None
        cmd = [
            self._ffmpeg,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", f"{self.fps:.2f}",
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.out_path),
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self._out_size = (w, h)
            print(f"[VideoRecorder] Recording third-person camera ({w}x{h} @ {self.fps:.0f} fps) -> {self.out_path}", flush=True)
            return True
        except Exception as exc:
            print(f"[VideoRecorder] WARN: failed to start ffmpeg: {exc}", flush=True)
            self._proc = None
            return False

    def _render_frame(self, rgb: np.ndarray, det: Optional[BottleDetection3D], phase: str, detail: str) -> np.ndarray:
        from PIL import Image, ImageDraw

        src_h, src_w = rgb.shape[:2]
        scale = min(1.0, float(self.max_width) / max(1, src_w))
        out_w = max(2, int(round(src_w * scale)) & ~1)
        out_h = max(2, int(round(src_h * scale)) & ~1)
        img = Image.fromarray(rgb)
        if (out_w, out_h) != (src_w, src_h):
            img = img.resize((out_w, out_h), Image.BILINEAR)
        draw = ImageDraw.Draw(img)

        calib = self._backend.tp_calib
        cfg = self._backend.cfg
        sx = out_w / max(1.0, float(calib.width))
        sy = out_h / max(1.0, float(calib.height))

        def proj_pt(p_base):
            res = calib.project_base_point(p_base)
            if res is None:
                return None
            return (float(res[0]) * sx, float(res[1]) * sy)

        # 1. Draw pickup zone trapezoid on pickup_table_z_m (cyan)
        x0, x1 = cfg.pickup_zone_x_range_m
        y0, y1 = cfg.pickup_zone_y_range_m
        zt = float(cfg.pickup_table_z_m)
        z_corners = [proj_pt([x, y, zt]) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        if all(c is not None for c in z_corners):
            draw.polygon(z_corners, outline=(40, 200, 245))

        # 2. Draw coating reference path on plate_top_z_m (yellow, with green start marker)
        zp = float(cfg.plate_top_z_m)
        traj_hud = build_workcell_trajectory(cfg)
        if isinstance(traj_hud, CarGlassPerimeterTrajectory):
            w_pts = traj_hud.sample_world_points(n_pts=48)
            l_pts = [proj_pt([float(pt[0]), float(pt[1]), zp]) for pt in w_pts]
            if l_pts:
                l_pts.append(l_pts[0])
        else:
            ox, oy = float(cfg.path_origin_xy_m[0]), float(cfg.path_origin_xy_m[1])
            L1, R, L2 = float(cfg.l_leg1_m), float(cfg.l_radius_m), float(cfg.l_leg2_m)
            yaw_p = math.radians(float(getattr(cfg, "path_yaw_deg", 0.0)))
            cp, sp = math.cos(yaw_p), math.sin(yaw_p)
            R2_p = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)
            local_pts = [(0.0, 0.0), (L1, 0.0)]
            for k in range(1, 9):
                th = (k / 9.0) * (0.5 * math.pi)
                local_pts.append((L1 + R * math.sin(th), R * (1.0 - math.cos(th))))
            local_pts.extend([(L1 + R, R), (L1 + R, R + L2)])
            l_pts = []
            for lx, ly in local_pts:
                v = R2_p @ np.array([lx, ly], dtype=np.float64)
                l_pts.append(proj_pt([ox + float(v[0]), oy + float(v[1]), zp]))
        for a, b in zip(l_pts[:-1], l_pts[1:]):
            if a is not None and b is not None:
                draw.line([a, b], fill=(255, 220, 40), width=2)
        if l_pts and l_pts[0] is not None:
            s0 = l_pts[0]
            draw.ellipse([s0[0] - 3, s0[1] - 3, s0[0] + 3, s0[1] + 3], fill=(40, 235, 90), outline=(255, 255, 255))

        # 3. Draw bottle detection bbox + axis + midpoint dot if available
        if det is not None and det.valid:
            u0, v0, u1, v1 = det.bbox_uv
            if u1 > u0 and v1 > v0:
                draw.rectangle([u0 * sx, v0 * sy, u1 * sx, v1 * sy], outline=(50, 220, 255), width=2)
            pb = proj_pt([det.center_xy_m[0], det.center_xy_m[1], det.base_z_m])
            pt = proj_pt([det.center_xy_m[0], det.center_xy_m[1], det.top_z_m])
            pm = proj_pt(det.midpoint_xyz_m)
            if pb is not None and pt is not None:
                draw.line([pb, pt], fill=(40, 240, 120), width=2)
            if pm is not None:
                r = 5
                draw.ellipse([pm[0] - r, pm[1] - r, pm[0] + r, pm[1] + r], fill=(255, 110, 40), outline=(255, 255, 255))

        # 4. Draw live FR3 flange & palm-center markers (magenta/red) for visual hand-eye & clearance diagnosis
        ee_str = ""
        fz_str = ""
        try:
            st = self._backend.robot.state
            T_ee = from_franky_affine(st.O_T_EE)
            T_fl = T_ee @ self._backend._F_T_EE_inv
            T_hf = T_fl @ self._backend._T_flange_hf
            p_fl = T_fl[:3, 3]
            p_palm = T_hf[:3, :3] @ np.array([0.015, 0.0, 0.09]) + T_hf[:3, 3]
            p_nz = T_hf[:3, :3] @ self._backend._p_nozzle_in_hf + T_hf[:3, 3]
            ee_str = f"FL=({p_fl[0]*1000:.0f},{p_fl[1]*1000:.0f},{p_fl[2]*1000:.0f})mm"
            fz = float(self._backend.cfg.fr3_wrench_sign) * float(st.O_F_ext_hat_K[2])
            fz_str = f"Fz={fz:+.2f}N"
            u_fl = proj_pt(p_fl)
            u_pm = proj_pt(p_palm)
            u_nz = proj_pt(p_nz)
            if u_fl is not None and u_pm is not None:
                draw.line([u_fl, u_pm], fill=(255, 50, 210), width=2)
            for pt_u, col in ((u_fl, (255, 60, 220)), (u_nz, (255, 50, 50))):
                if pt_u is not None:
                    r = 4
                    draw.ellipse([pt_u[0] - r, pt_u[1] - r, pt_u[0] + r, pt_u[1] + r], fill=col, outline=(255, 255, 255))
        except Exception:
            pass

        # 5. Touch summary (works for both RH5DG2 ROS 2 TouchState and PaXini DexH15 SDK)
        touch_str = ""
        if hasattr(self._backend, "get_hud_touch_summary"):
            touch_str = self._backend.get_hud_touch_summary()
        else:
            with self._backend._ros_lock:
                ts = self._backend._touch_msg
            if ts is not None and getattr(ts, "valid", False):
                f_sum = float(np.sum(ts.normal_force_n))
                pr = list(ts.palm_raw)
                p_sum = float(pr[0] + pr[3] + pr[6]) * 0.01
                touch_str = f"Touch={f_sum:.1f}N Palm={p_sum:.1f}N"

        # 6. Top HUD banner
        dt_s = time.monotonic() - self._t0
        det_str = (
            f"Det=({det.center_xy_m[0]*1000:.0f},{det.center_xy_m[1]*1000:.0f})mm {'UP' if det.is_upright else 'INV'}"
            if (det is not None and det.valid)
            else "Det=none"
        )
        line1 = f"t={dt_s:6.2f}s | {phase} | {ee_str} | {fz_str} | {touch_str}"
        line2 = f"{det_str}" + (f" | {detail}" if detail else "")
        draw.rectangle([0, 0, out_w, 34], fill=(12, 18, 28))
        draw.text((8, 4), line1, fill=(240, 248, 255))
        draw.text((8, 18), line2, fill=(170, 225, 255))
        return np.asarray(img, dtype=np.uint8)

    def _run(self) -> None:
        period = 1.0 / max(1.0, self.fps)
        while not self._stop_evt.is_set():
            t_loop = time.monotonic()
            with self._backend._ros_lock:
                rgb = None if self._backend._tp_rgb is None else self._backend._tp_rgb.copy()
                det = self._backend._last_bottle_det
                phase = self._backend._hud_phase
                detail = self._backend._hud_detail
            if rgb is not None:
                try:
                    frame = self._render_frame(rgb, det, phase, detail)
                    h, w = frame.shape[:2]
                    if self._proc is None:
                        if not self._start_ffmpeg(w, h):
                            return
                    if self._proc is not None and self._proc.stdin is not None and self._out_size == (w, h):
                        self._proc.stdin.write(frame.tobytes())
                        self._frame_count += 1
                except BrokenPipeError:
                    break
                except Exception:
                    pass
            rem = period - (time.monotonic() - t_loop)
            if rem > 0:
                self._stop_evt.wait(rem)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None
            if self._frame_count > 0:
                print(
                    f"[VideoRecorder] Saved live camera recording ({self._frame_count} frames, {self._frame_count/self.fps:.1f}s) -> {self.out_path}",
                    flush=True,
                )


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
        record_video: Optional[Path] = None,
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
        self.record_video = Path(record_video) if record_video is not None else None
        self._overlay_saved = False
        self._hud_phase = "INIT"
        self._hud_detail = ""
        self._video_recorder: Optional[_LiveCameraVideoRecorder] = None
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
        self._touch_dt_ema_s = 1.0  # Auto-tracks live ws_rh5dg2 touch period (~0.033s in block mode vs ~1.0s in single mode)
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
        self._p_nozzle_in_hf = np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64) + np.asarray(
            getattr(cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64
        )
        self._prev_nozzle_base: Optional[np.ndarray] = None
        self._rgb_w_hist: list[float] = []
        self._hand_configured = False
        self._last_hand_raw_cmd: Optional[np.ndarray] = None
        self._last_hand_cmd_mono: float = 0.0
        self._driver_fault: Optional[str] = None
        self._cmd_id = 0
        self._start_mono = time.monotonic()

        self._init_ros_node()
        if self.enable_third_person_camera and self.record_video is not None:
            self._video_recorder = _LiveCameraVideoRecorder(self, self.record_video, fps=12.0, max_width=960)
        # NOTE: CartesianImpedanceTracker is started LAZILY on the first send_action() AFTER
        # wait_until_ready(), tare_empty_hand(), and move_to_start_pose_safely() complete so
        # blocking JointMotion startup NEVER preempts or kills the 1 kHz impedance controller!

    def set_hud_status(self, phase: str, detail: str = "") -> None:
        with self._ros_lock:
            self._hud_phase = str(phase)
            self._hud_detail = str(detail)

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
        try:
            from rh5dg2_interfaces.srv import SetEnabled  # type: ignore
            from std_srvs.srv import Trigger  # type: ignore
        except Exception:
            SetEnabled = None
            Trigger = None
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
        self._SetEnabled = SetEnabled
        self._Trigger = Trigger
        self._enable_cli = self._node.create_client(SetEnabled, f"{ns}/set_enabled") if SetEnabled is not None else None
        self._clear_stop_cli = self._node.create_client(Trigger, f"{ns}/clear_stop") if Trigger is not None else None
        self._last_reenable_mono = 0.0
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
        now = time.monotonic()
        with self._ros_lock:
            if getattr(msg, "valid", False) and self._touch_mono > 0.0:
                dt = now - self._touch_mono
                if 0.005 <= dt <= 3.0:
                    self._touch_dt_ema_s = 0.75 * self._touch_dt_ema_s + 0.25 * dt
            self._touch_msg = msg
            self._touch_mono = now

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
        Optionally initialize real RH5DG2 mode/speed/force registers before motion.

        Skipped by default (`hand_init_write_mode_force=False`, `hand_init_write_speed=False`) because
        RH5DG2 hands with 0x20 (32) block-write ACK firmware disconnect in `ws_rh5dg2/core.cpp` when
        writing `mode_set` (1220) or `force_set` (1094), which hardcode `expected_ack=1`.
        """
        if self._hand_configured:
            return
        spd = int(np.clip(int(self.cfg.hand_init_speed_raw), 100, 2500))
        frc = int(np.clip(int(self.cfg.hand_init_force_raw), 200, 1000))
        writes = []
        if bool(getattr(self.cfg, "hand_init_write_mode_force", False)):
            writes.append(("mode=0", self._mode_pub, [0] * 13))
        if bool(getattr(self.cfg, "hand_init_write_speed", False)):
            writes.append((f"speed={spd}/2500", self._speed_pub, [spd] * 13))
        if bool(getattr(self.cfg, "hand_init_write_mode_force", False)):
            writes.append((f"force={frc}/1000", self._force_pub, [frc] * 13))
        if not writes:
            self._hand_configured = True
            print(
                "[RealRH5DG2] Keeping power-on mode/speed/force registers (skipping startup 1220/1108/1094 writes for 0x20-ACK compatibility)",
                flush=True,
            )
            return
        for _, pub, vals in writes:
            msg = self._JointCommand()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = f"{self.cfg.side}_hand_base"
            self._cmd_id += 1
            msg.command_id = self._cmd_id
            msg.values = list(vals)
            pub.publish(msg)
            time.sleep(0.06)
        self._hand_configured = True
        print(f"[RealRH5DG2] Initialized {', '.join(lbl for lbl, _, _ in writes)}", flush=True)

    def _ensure_impedance_tracker(self) -> None:
        """Lazily start franky CartesianImpedanceTracker AFTER startup moves & motionless scan finish."""
        if self._tracker is not None:
            if not self._tracker.is_running:
                raise HardwareSafetyError("FR3 CartesianImpedanceTracker stopped unexpectedly (FCI reflex/limit?).")
            return
        # Always seed PostureTask to ACTUAL current joint angles (never a far-away seed pose that whips the elbow!)
        q_now = np.asarray(self.robot.state.q, dtype=np.float64)
        posture_k = np.array([5.0, 5.0, 5.0, 5.0, 3.0, 3.0, 1.5], dtype=np.float64)
        posture = self.franky.PostureTask(target=q_now, stiffness=posture_k)
        filters = None
        if hasattr(self.franky, "ImpedanceFilterParams"):
            filters = self.franky.ImpedanceFilterParams(
                target_pose_time_constant=0.04,
                q_time_constant=0.01,
                dq_time_constant=0.01,
                output_torque_time_constant=0.01,
            )
        self._tracker = self.franky.CartesianImpedanceTracker(
            self.robot,
            translational_stiffness=800.0,
            rotational_stiffness=65.0,
            translational_error_clip=np.array([0.035, 0.035, 0.035], dtype=np.float64),
            rotational_error_clip=np.array([0.22, 0.22, 0.22], dtype=np.float64),
            posture_task=posture,
            lower_joint_limits=self.kin.lower.copy(),
            upper_joint_limits=self.kin.upper.copy(),
            max_delta_tau=0.5,
            filters=filters,
            period=None,  # run_episode(realtime=True) paces exact 20 Hz loop -> zero double-sleep!
        )

    def _try_reenable_healthy_hand(self, hs) -> bool:
        """
        Re-enable ws_rh5dg2 command input ONLY when the serial link is 100% healthy and error-free
        (connected, fresh angle/error feedback, zero motor errors) after a transient >300ms poll hiccup
        caused hand_node's `if (!ready()) enabled_ = false` latch to drop.
        """
        if self._enable_cli is None or self._SetEnabled is None or hs is None:
            return False
        if not (hs.connected and not hs.stale and hs.angle_valid and not any(hs.error_code) and not hs.enabled):
            return False
        now_m = time.monotonic()
        if (now_m - self._last_reenable_mono) < 0.8:
            return False
        if not self._enable_cli.service_is_ready():
            return False
        self._last_reenable_mono = now_m
        try:
            req = self._SetEnabled.Request()
            req.enabled = True
            fut = self._enable_cli.call_async(req)
            t_wait = time.monotonic() + 0.6
            while not fut.done() and time.monotonic() < t_wait:
                time.sleep(0.01)
            res = fut.result() if fut.done() else None
            if res is not None and getattr(res, "success", False):
                print("[RealRH5DG2] Auto re-enabled command input on healthy error-free hand link.", flush=True)
                return True
        except Exception:
            pass
        return False

    def _publish_hand_raw(self, raw_vals: np.ndarray) -> None:
        msg = self._JointCommand()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = f"{self.cfg.side}_hand_base"
        self._cmd_id += 1
        msg.command_id = self._cmd_id
        msg.values = [int(v) for v in raw_vals]
        self._angle_pub.publish(msg)
        self._last_hand_raw_cmd = raw_vals.copy()
        self._last_hand_cmd_mono = time.monotonic()

    def _try_clear_stop_and_enable(self) -> bool:
        """Clear latched firmware emergency-stop register (1301) if set, then re-enable commands."""
        cleared = False
        if self._clear_stop_cli is not None and self._Trigger is not None and self._clear_stop_cli.service_is_ready():
            try:
                fut = self._clear_stop_cli.call_async(self._Trigger.Request())
                t_w = time.monotonic() + 0.6
                while not fut.done() and time.monotonic() < t_w:
                    time.sleep(0.01)
                res = fut.result() if fut.done() else None
                if res is not None and getattr(res, "success", False):
                    cleared = True
                    print(f"[RealRH5DG2] Cleared emergency stop ({res.message}).", flush=True)
            except Exception:
                pass
        time.sleep(0.10)
        with self._ros_lock:
            hs = self._hand_state_msg
        self._last_reenable_mono = 0.0
        en_ok = self._try_reenable_healthy_hand(hs)
        return cleared or en_ok

    def prepare_pregrasp_hand_pose(self, timeout_s: float = 3.2) -> None:
        """
        Command RH5DG2 to the wide-open pre-grasp posture BEFORE any FR3 arm motion (table_upright mode),
        and verify via real joint encoders that the fingers actually move into the open posture!
        Automatically attempts `/clear_stop` + `/set_enabled` once if the hand appears frozen by a prior e-stop.
        """
        if self.start_mode != "table_upright":
            return
        q_open = self.hand_mapper.clamp_rad(
            np.array([0.27, 0.27, 0.27, 0.02, 0.27, -0.04, 0.02, 0.02, 0.02, 0.02, 0.94, 0.02, 0.02], dtype=np.float64),
            margin_rad=0.004,
        )
        raw_open, _ = self.hand_mapper.rad_to_raw(q_open, clamp=True)
        with self._ros_lock:
            hs0 = self._hand_state_msg
        q_start = self.hand_mapper.raw_to_rad(hs0.angle_raw) if (hs0 is not None and hs0.angle_valid) else None
        if q_start is not None and float(np.max(np.abs(q_open - q_start))) < 0.14:
            self._publish_hand_raw(raw_open)
            print("[RealRH5DG2] Hand already in wide-open pre-grasp posture.", flush=True)
            return

        print("[RealRH5DG2] Moving hand to wide-open pre-grasp posture before arm motion...", flush=True)
        self._publish_hand_raw(raw_open)
        t0 = time.monotonic()
        tried_clear = False
        last_pub = t0
        while (time.monotonic() - t0) < timeout_s:
            time.sleep(0.05)
            with self._ros_lock:
                hs = self._hand_state_msg
                fault = self._driver_fault
            if fault is not None:
                raise HardwareSafetyError(fault)
            if hs is None or not hs.angle_valid:
                continue
            q_cur = self.hand_mapper.raw_to_rad(hs.angle_raw)
            err = float(np.max(np.abs(q_open - q_cur)))
            if err < 0.15:
                print(f"[RealRH5DG2] Pre-grasp open posture verified (max_err={err:.2f} rad).", flush=True)
                return
            elapsed = time.monotonic() - t0
            if not tried_clear and elapsed >= 0.90:
                moved = 0.0 if q_start is None else float(np.max(np.abs(q_cur - q_start)))
                if moved < 0.04:
                    tried_clear = True
                    print("[RealRH5DG2] Hand did not move after 0.9s -> attempting clear_stop + set_enabled...", flush=True)
                    self._try_clear_stop_and_enable()
                    time.sleep(0.10)
                    self._publish_hand_raw(raw_open)
                    last_pub = time.monotonic()
            elif (time.monotonic() - last_pub) >= 0.45:
                self._publish_hand_raw(raw_open)
                last_pub = time.monotonic()

        with self._ros_lock:
            hs = self._hand_state_msg
        q_fin = self.hand_mapper.raw_to_rad(hs.angle_raw) if (hs is not None and hs.angle_valid) else np.zeros(13)
        err_fin = float(np.max(np.abs(q_open - q_fin)))
        raise HardwareSafetyError(
            f"RH5DG2 failed to reach wide-open pre-grasp posture before arm motion (max_err={err_fin:.2f} rad, "
            f"status={getattr(hs, 'status', 'none')!r}). Check hand 24V power / run `/inspire/right/clear_stop` or restart hand_node!"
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
            if hs is not None and not hs.enabled:
                self._try_reenable_healthy_hand(hs)
            if hs_ok and ts_ok and tp_ok:
                self.configure_hand_defaults()
                self.prepare_pregrasp_hand_pose()
                return
            time.sleep(0.05)
        with self._ros_lock:
            hs = self._hand_state_msg
            ts = self._touch_msg
            hs_detail = (
                "none"
                if hs is None
                else f"conn={hs.connected},en={hs.enabled},stale={hs.stale},ang_ok={hs.angle_valid},err={any(hs.error_code)},status={hs.status!r}"
            )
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
        When `auto_approach` is enabled, moves the empty hand to a pose with the EXACT inverted
        `WEIGH_HOVER` wrist orientation so overhang torque cancels identically during bottle weighing —
        while in `table_upright` mode staying HIGH (+0.30 m above tabletop -> all FR3 links & fingers
        >11 cm ABOVE any standing 22.5 cm bottle so it can NEVER knock the bottle over!).
        """
        self.set_hud_status("TARE_EMPTY", "sampling empty-hand Fz")
        do_move = self.auto_approach if move_to_weigh_pose is None else bool(move_to_weigh_pose)
        if do_move:
            z_weigh = self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m + self.cfg.weigh_lift_z_m
            # In table_upright mode, keep tare pose HIGH (+0.30 m above table) so FR3 wrist/links stay >= 0.31 m
            # and NEVER sweep down into a standing 22.5 cm bottle before pickup!
            z_tare = max(z_weigh, float(self.cfg.pickup_table_z_m) + 0.30) if self.start_mode == "table_upright" else z_weigh
            orig_xy_tare = get_workcell_path_origin_xy(self.cfg)
            nozzle_w = np.array(
                [
                    float(orig_xy_tare[0]),
                    float(orig_xy_tare[1]),
                    z_tare,
                ],
                dtype=np.float64,
            )
            T_w = flange_target_for_bottle_nozzle(nozzle_w, self.cfg)
            ik_w = self.kin.solve_ik(T_w, seed_q=self.cfg.fr3_grasp_seed_rad, q_nominal=self.cfg.fr3_grasp_seed_rad)
            if ik_w.success:
                q_cur = np.asarray(self.robot.state.q, dtype=np.float64)
                if float(np.max(np.abs(ik_w.q_rad - q_cur))) > 0.03:
                    # If arm currently sits low near the table, lift to safe high scan posture first!
                    cur_fl_z = float(self.kin.fk_flange(q_cur)[2, 3])
                    if self.start_mode == "table_upright" and cur_fl_z < float(self.cfg.pickup_table_z_m) + 0.30:
                        print("[RealFR3] Lifting to safe high scan pose before gravity tare (clearing tabletop bottle)...", flush=True)
                        self._issued_motion = True
                        self.robot.move(self.franky.JointMotion(self.franky.JointState(list(self.cfg.fr3_scan_rad))))
                    print(
                        f"[RealFR3] Moving empty hand to high bottle-safe WEIGH_HOVER pose (z={z_tare:.2f} m) for gravity tare...",
                        flush=True,
                    )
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
        if abs(tare_n) > 1.5:
            print(
                f"[WARN] Empty-hand FR3 vertical force residual is {tare_n:+.2f} N (>1.5 N). "
                "Please verify End-Effector Mass & CoM in Franka Desk (Settings -> End Effector) to prevent gravity sag in torque/impedance mode!",
                flush=True,
            )
        return tare_n

    def move_to_start_pose_safely(self) -> None:
        """Check distance to start pose (scan pose for table_upright, L-corner pose for in_hand); optional supervised move."""
        q_cur = np.asarray(self.robot.state.q, dtype=np.float64)
        if self.start_mode == "table_upright":
            q_target = np.asarray(self.cfg.fr3_scan_rad, dtype=np.float64)
            label = "third-person scan pose"
        else:
            orig_xy_st = get_workcell_path_origin_xy(self.cfg)
            nozzle0 = np.array(
                [float(orig_xy_st[0]), float(orig_xy_st[1]), self.cfg.plate_top_z_m + self.cfg.nozzle_clearance_m],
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
        self.set_hud_status("MOVE_START_POSE", label)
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
                # Sample 18 mm behind nozzle (unoccluded for -X -> -Y front-camera view) with wider ±12 mm center tolerance!
                w_est = self.tp_detector.estimate_bead_width_from_rgb(
                    tp_rgb, nozzle_base[:2], dxy, trail_back_m=0.018, cross_half_m=0.024, center_tol_m=0.012
                )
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
        if not hand_ok and hs is not None and not hs.enabled and hs_age <= self.max_state_age_s:
            if self._try_reenable_healthy_hand(hs):
                time.sleep(0.06)
                with self._ros_lock:
                    hs = self._hand_state_msg
                    hs_age = time.monotonic() - self._hand_state_mono if hs is not None else 1e9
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

        # Real RH5DG2 serial polls touch at ~1.0 Hz (right.yaml); with ACK=32 angle readbacks allow up to 4.5 s!
        touch_ok = ts is not None and ts.valid and ts_age <= max(self.max_state_age_s, 4.5)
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
            # Stay in FR3's rigid internal hold while parked motionless (e.g. SCAN_DETECT / before Step-Confirm)
            if self._tracker is not None or gap >= 0.012:
                self._ensure_impedance_tracker()
                assert self._tracker is not None
                T_flange = action.target_flange_T if action.target_flange_T is not None else self.kin.fk_flange(q_tgt)
                T_ee_tgt = T_flange @ self._F_T_EE
                self._tracker.set_target(to_franky_affine(T_ee_tgt))
                self._tracker.set_gains(posture_target=q_tgt)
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

        # 3. Publish RH5DG2 13-channel angle_set (adaptive rate: full 20 Hz / 0.1 deg in ws_rh5dg2 chunked block-read mode,
        #    automatically throttled to ~5.5 Hz only if serial_read_mode fell back to legacy per-register 1 Hz polling!)
        raw_vals, _ = self.hand_mapper.rad_to_raw(
            action.q_hand_target_rad, skip_mask=action.hand_skip_mask, clamp=True
        )
        now_cmd = time.monotonic()
        with self._ros_lock:
            fast_block_bus = self._touch_dt_ema_s <= 0.25  # >= 4 Hz live touch (30 Hz in chunked block mode)
        min_raw_delta = 1 if fast_block_bus else 2
        min_cmd_dt = 0.045 if fast_block_bus else 0.18
        with self._ros_lock:
            hs_now = self._hand_state_msg
        stale_hand_err = False
        if hs_now is not None and hs_now.angle_valid and (now_cmd - self._last_hand_cmd_mono) >= 0.65:
            q_now_h = self.hand_mapper.raw_to_rad(hs_now.angle_raw)
            stale_hand_err = float(np.max(np.abs(action.q_hand_target_rad - q_now_h))) > 0.18
        need_hand_send = (
            self._last_hand_raw_cmd is None
            or stale_hand_err
            or (
                int(np.max(np.abs(raw_vals - self._last_hand_raw_cmd))) >= min_raw_delta
                and (now_cmd - self._last_hand_cmd_mono) >= min_cmd_dt
            )
        )
        if need_hand_send:
            self._publish_hand_raw(raw_vals)

    def stop(self) -> None:
        # Stop FR3 arm gracefully (keep hand holding bottle — NEVER drop bottle on arm stop!)
        try:
            if self._tracker is not None and self._tracker.is_running:
                try:
                    # Freeze pose briefly under stiff impedance before short high-damping handoff so uncalibrated payload never sags!
                    self._tracker.set_target(self.robot.current_pose.end_effector_pose)
                    self._tracker.set_gains(posture_target=np.asarray(self.robot.state.q, dtype=np.float64))
                    time.sleep(0.08)
                except Exception:
                    pass
                stop_motion = None
                if hasattr(self.franky, "TorqueStopMotion"):
                    stop_motion = self.franky.TorqueStopMotion(
                        damping=np.array([25.0, 25.0, 25.0, 25.0, 15.0, 15.0, 8.0], dtype=np.float64),
                        ramp_duration=0.06,
                        max_duration=0.18,
                    )
                self._tracker.stop(stop_motion=stop_motion)
            elif self._issued_motion:
                try:
                    # poll_motion() returns True when NO motion is running; stop only while a motion IS active!
                    if not self.robot.poll_motion():
                        self.robot.move(self.franky.JointStopMotion(), asynchronous=True)
                        if not self.robot.join_motion(timeout=1.0):
                            self.robot.stop()
                except Exception:
                    self.robot.stop()
        finally:
            if getattr(self, "_video_recorder", None) is not None:
                try:
                    self._video_recorder.stop()
                except Exception:
                    pass
                self._video_recorder = None
            if hasattr(self, "_stop_ros"):
                self._stop_ros.set()
            if hasattr(self, "_ros_thread") and self._ros_thread.is_alive():
                self._ros_thread.join(timeout=1.5)
            if hasattr(self, "_node"):
                try:
                    self._node.destroy_node()
                except Exception:
                    pass
            if hasattr(self, "_rclpy"):
                try:
                    if self._rclpy.ok():
                        self._rclpy.shutdown()
                except Exception:
                    pass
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
        plate_z_offset_m: float = 0.0,
        plate_pitch_deg: float = 0.0,
        plate_roll_deg: float = 0.0,
    ):
        self.cfg = cfg
        self.start_mode = start_mode
        self.franky = try_import_franky()
        self.hand_mapper = create_hand_mapper(cfg)

        if getattr(cfg, "task_type", "squeeze_500ml") in ("sponge_valve_50ml", "felt_chisel_120ml"):
            from .primer_applicator_scene import MuJoCoFR3PaxiniPrimerBackend, PrimerDomainRandomizationConfig

            self.sim = MuJoCoFR3PaxiniPrimerBackend(
                cfg=cfg,
                dr_cfg=PrimerDomainRandomizationConfig(
                    enabled=enable_dr,
                    plate_z_offset_m=plate_z_offset_m,
                    plate_pitch_deg=plate_pitch_deg,
                    plate_roll_deg=plate_roll_deg,
                ),
                update_visuals=False,
                start_mode=start_mode,
                bottle_pickup_xy=bottle_pickup_xy,
            )
            if bottle_yaw_rad is not None or bottle_pickup_xy is not None:
                self.sim.reset(
                    start_mode=start_mode,
                    bottle_pickup_xy=bottle_pickup_xy,
                    bottle_yaw_rad=bottle_yaw_rad,
                )
        else:
            from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend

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


# ---------------------------------------------------------------------------
# Real PaXini GMH15-E / DexH15 Python SDK (`pxdex.dh15`) Client & Live FR3 Backend
# ---------------------------------------------------------------------------

# Official SDK 15-joint order: [index(0:3), middle(3:6), ring(6:9), pinky(9:12), thumb(12:15)] (deg)
# Canonical order:             [pinky(0:3), ring(3:6), middle(6:9), index(9:12), thumb(12:15)] (rad)
_PAXINI_SDK_JOINTS15_TO_CANONICAL = (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2, 12, 13, 14)


class PaxiniDexH15Client:
    """
    Thread-safe wrapper around official PaXini `pxdex.dh15` Python SDK (`v3.9.0`):
      - `DexH15Control` (USB `/dev/ttyACM0` or RS-485 Modbus `/dev/ttyUSB0` @ 4 Mbps)
      - `DexH15Kinematic` (explicitly passes `hardware_version="E"` and uses `forwardKinematicParse`
        with `getMotorPosition + getJointMagneticEncoder` to avoid the v3.9.0 `getJointPositionsAngle(..., True)` bug!)
      - Strictly Sim-to-Real aligned tactile polling selectable via `cfg.paxini_tactile_mode`:
          * `"resultant_plus_press"` (default, ~820 Hz USB): Mode 1 `getFingerResultantForce()` (0.39 ms) +
            Mode 3 `getPressPositionForce()` (0.82 ms) -> exact 5-finger 3D force + physical press CoP `(u, v)`
            aligned 1-to-1 with MuJoCo `*_tactile_link_0`!
          * `"all_distributed"` (~218 Hz USB): Mode 1+2 `getAllTactileData()` (5 resultant + 327 taxels)
          * `"resultant_only"` (~2537 Hz USB): Mode 1 `getFingerResultantForce()` only
      - Optional built-in UVC palm camera (`DexH15Camera`, BGR->RGB conversion on background thread).
    Accepts an optional `sdk_module` override for deterministic offline mock-SDK unit testing.
    """

    def __init__(
        self,
        cfg: WorkcellConfig,
        sdk_module: Any = None,
        init_motor_home: bool = False,
        calibrate_tactile_on_connect: bool = False,
    ):
        self.cfg = cfg
        self.init_motor_home = bool(init_motor_home)
        self.calibrate_tactile_on_connect = bool(calibrate_tactile_on_connect)
        if sdk_module is None:
            try:
                import pxdex.dh15 as sdk_module  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "PaXini SDK `pxdex.dh15` is not installed in this Python environment. "
                    "Install DexHandSDK (pxdex v3.9.0) before running --mode live with PaXini DexH15."
                ) from exc
        self.sdk = sdk_module
        self.ctrl = self.sdk.DexH15Control()
        self.kin = self.sdk.DexH15Kinematic()
        self.cam = None
        self.slave_addr: int = int(getattr(cfg, "paxini_slave_address", 0))
        self.hw_ver: str = str(getattr(cfg, "paxini_hardware_version", "E") or "E")
        self.conn_mode: str = str(getattr(cfg, "paxini_connection_mode", "usb")).lower()
        self.port: str = str(getattr(cfg, "paxini_port", "/dev/ttyACM0"))
        self.baud: int = int(getattr(cfg, "paxini_baud_rate", 4000000))
        tmode = str(getattr(cfg, "paxini_tactile_mode", "resultant_plus_press") or "resultant_plus_press").strip().lower()
        if tmode not in ("resultant_plus_press", "all_distributed", "resultant_only"):
            raise ValueError(f"Unsupported paxini_tactile_mode: {tmode!r}")
        self.tactile_mode: str = tmode
        self.press_coord_scale_mm: float = float(getattr(cfg, "paxini_press_coord_scale_mm", 1.0))
        c4 = getattr(cfg, "paxini_press_four_finger_center_xy_mm", (0.0, 0.0))
        h4 = getattr(cfg, "paxini_press_four_finger_half_xy_mm", (7.65, 11.07))
        ct = getattr(cfg, "paxini_press_thumb_center_xy_mm", (0.0, 0.0))
        ht = getattr(cfg, "paxini_press_thumb_half_xy_mm", (13.21, 20.14))
        sg = getattr(cfg, "paxini_press_axis_signs_uv", (1.0, 1.0))
        self.press_four_center_xy_mm = (float(c4[0]), float(c4[1]))
        self.press_four_half_xy_mm = (float(h4[0]), float(h4[1]))
        self.press_thumb_center_xy_mm = (float(ct[0]), float(ct[1]))
        self.press_thumb_half_xy_mm = (float(ht[0]), float(ht[1]))
        self.press_axis_signs_uv = (float(sg[0]), float(sg[1]))
        self.hand_type_enum = (
            self.sdk.HandType.LEFT_HAND if cfg.side == "left" else self.sdk.HandType.RIGHT_HAND
        )

        self._bus_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._cam_thread: Optional[threading.Thread] = None

        self._connected = False
        self._q_joints_15: Optional[np.ndarray] = None
        self._motor_pos_7: Optional[np.ndarray] = None
        self._fn_5 = np.zeros(5, dtype=np.float64)
        self._ft_5 = np.zeros(5, dtype=np.float64)
        self._shear_52 = np.zeros((5, 2), dtype=np.float64)
        self._cop_52 = np.zeros((5, 2), dtype=np.float64)
        self._cov_5 = np.zeros(5, dtype=np.float64)
        self._state_mono = 0.0
        self._tactile_mono = 0.0
        self._palm_rgb: Optional[np.ndarray] = None
        self._palm_rgb_mono = 0.0
        self._consecutive_bus_errs = 0
        self._bus_fault: Optional[str] = None

    def connect(self) -> None:
        """Open USB/Modbus link, configure POSITION_CONTROL_MODE safely, start polling & palm camera."""
        with self._bus_lock:
            if self.conn_mode == "usb":
                ok, addr = self.ctrl.openUsbDevice(self.port)
                if not ok:
                    raise HardwareSafetyError(f"Failed to open PaXini DexH15 USB device on {self.port}")
                if self.slave_addr <= 0:
                    self.slave_addr = int(addr)
            else:
                if self.slave_addr <= 0:
                    ok, addr = self.ctrl.connectModbusAuto(self.port)
                    if not ok:
                        raise HardwareSafetyError(f"Failed to auto-connect PaXini DexH15 Modbus on {self.port}")
                    self.slave_addr = int(addr)
                else:
                    if not self.ctrl.openModbusDevice(self.port, self.baud):
                        raise HardwareSafetyError(f"Failed to open PaXini Modbus port {self.port} @ {self.baud}")
                    if int(self.ctrl.initModbusDevice(self.slave_addr)) != 1:
                        raise HardwareSafetyError(f"Failed to init PaXini Modbus slave {self.slave_addr}")

            # Verify hand side if firmware reports it
            if hasattr(self.ctrl, "getHandType"):
                ht = self.ctrl.getHandType(self.slave_addr)
                if ht not in (self.sdk.HandType.NONE_HAND, self.hand_type_enum):
                    raise HardwareSafetyError(
                        f"PaXini hand side mismatch: config expects {self.hand_type_enum}, hardware reports {ht}"
                    )

            # Mandatory GMH15-E safe control-mode sequence:
            # 1) optional power-on homing, 2) disableMotor BEFORE setMotorControlMode, 3) velocity/current limits, 4) enable!
            if self.init_motor_home:
                ret_home = int(self.ctrl.initMotorPosition(self.slave_addr))
                if ret_home != 1:
                    raise HardwareSafetyError("PaXini DexH15 initMotorPosition failed")

            if self.ctrl.isMotorEnabled(self.slave_addr):
                self.ctrl.disableMotor(self.slave_addr)
            if not self.ctrl.setMotorControlMode(self.slave_addr, self.sdk.ControlMode.POSITION_CONTROL_MODE):
                raise HardwareSafetyError("PaXini DexH15 setMotorControlMode(POSITION_CONTROL_MODE) failed")

            v_cap = int(np.clip(int(getattr(self.cfg, "paxini_max_velocity", 450)), 50, 1000))
            c_cap = int(np.clip(int(getattr(self.cfg, "paxini_max_current", 550)), 100, 1000))
            self.ctrl.setMotorMaxVelocity(self.slave_addr, self.sdk.Dex15MotorSpeed(v_cap))
            self.ctrl.setMotorMaxCurrent(self.slave_addr, self.sdk.Dex15MotorCurrent(c_cap))

            if not self.ctrl.enableMotor(self.slave_addr):
                raise HardwareSafetyError("PaXini DexH15 enableMotor failed")

            if self.calibrate_tactile_on_connect and hasattr(self.ctrl, "calibrateSensor"):
                self.ctrl.calibrateSensor(self.slave_addr)

            self._connected = True

        # Perform one synchronous initial state read before launching daemon thread
        self._poll_once()

        # Connect built-in UVC palm camera if configured
        cam_port = str(getattr(self.cfg, "paxini_camera_port", "") or "").strip()
        if cam_port and getattr(self.cfg, "enable_palm_ibvs", True) and hasattr(self.sdk, "DexH15Camera"):
            try:
                cam = self.sdk.DexH15Camera()
                cam.connectCameraDevice(cam_port)
                cam.setCameraConfig(
                    int(getattr(self.cfg, "paxini_camera_width", 640)),
                    int(getattr(self.cfg, "paxini_camera_height", 480)),
                    float(getattr(self.cfg, "paxini_camera_fps", 30.0)),
                )
                self.cam = cam
                self._cam_thread = threading.Thread(target=self._cam_loop, daemon=True)
                self._cam_thread.start()
                print(f"[RealPaxiniH15] Connected built-in palm camera on {cam_port}", flush=True)
            except Exception as exc:
                print(f"[RealPaxiniH15] WARN: palm camera on {cam_port} unavailable ({exc}); running without palm IBVS.", flush=True)
                self.cam = None

        self._poll_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._poll_thread.start()
        print(
            f"[RealPaxiniH15] Connected ({self.conn_mode} {self.port}, addr={self.slave_addr}, "
            f"hw={self.hw_ver}, tactile={self.tactile_mode}, v_cap={v_cap}, c_cap={c_cap})",
            flush=True,
        )

    def _poll_once(self) -> None:
        try:
            with self._bus_lock:
                mp = self.ctrl.getMotorPosition(self.slave_addr)
                mp_sdk7 = [
                    int(mp.motor1_pos),
                    int(mp.motor2_pos),
                    int(mp.motor3_pos),
                    int(mp.motor4_pos),
                    int(mp.motor5_pos),
                    int(mp.motor6_pos),
                    int(mp.motor7_pos),
                ]
                enc8 = list(self.ctrl.getJointMagneticEncoder(self.slave_addr))
                if self.tactile_mode == "resultant_plus_press":
                    res5 = self.ctrl.getFingerResultantForce(self.slave_addr)
                    press30 = self.ctrl.getPressPositionForce(self.slave_addr)
                    dist327 = None
                elif self.tactile_mode == "resultant_only":
                    res5 = self.ctrl.getFingerResultantForce(self.slave_addr)
                    press30 = None
                    dist327 = None
                else:
                    res5, dist327, _temps = self.ctrl.getAllTactileData(self.slave_addr)
                    press30 = None

            # Exact 15-joint FK with mandatory hardware_version="E"
            ok_fk, deg15 = self.kin.forwardKinematicParse(
                self.hand_type_enum, mp_sdk7, enc8, self.hw_ver, True
            )
            if int(ok_fk) != 1 or len(deg15) < 15:
                raise RuntimeError(f"forwardKinematicParse failed (ret={ok_fk}, len={len(deg15)})")

            q_canon_15 = np.array(
                [math.radians(float(deg15[i])) for i in _PAXINI_SDK_JOINTS15_TO_CANONICAL],
                dtype=np.float64,
            )
            # Reorder SDK motor [idx, mid, rng, pnk, t1, t2, t3] -> canonical [pnk, rng, mid, idx, t1, t2, t3]
            mp_canon7 = np.array(
                [mp_sdk7[3], mp_sdk7[2], mp_sdk7[1], mp_sdk7[0], mp_sdk7[4], mp_sdk7[5], mp_sdk7[6]],
                dtype=np.int32,
            )
            if self.tactile_mode == "all_distributed":
                fn_5, ft_5, shear_52, cop_52, cov_5 = compute_paxini_327_tactile_summary(res5, dist327)
            else:
                fn_5, ft_5, shear_52, cop_52, cov_5 = compute_paxini_press_position_tactile_summary(
                    res5,
                    press30,
                    coord_scale_mm=self.press_coord_scale_mm,
                    four_center_xy_mm=self.press_four_center_xy_mm,
                    four_half_xy_mm=self.press_four_half_xy_mm,
                    thumb_center_xy_mm=self.press_thumb_center_xy_mm,
                    thumb_half_xy_mm=self.press_thumb_half_xy_mm,
                    axis_signs_uv=self.press_axis_signs_uv,
                )
            now = time.monotonic()
            with self._state_lock:
                self._q_joints_15 = q_canon_15
                self._motor_pos_7 = mp_canon7
                self._fn_5 = fn_5
                self._ft_5 = ft_5
                self._shear_52 = shear_52
                self._cop_52 = cop_52
                self._cov_5 = cov_5
                self._state_mono = now
                self._tactile_mono = now
                self._consecutive_bus_errs = 0
        except Exception as exc:
            with self._state_lock:
                self._consecutive_bus_errs += 1
                if self._consecutive_bus_errs >= 5:
                    self._bus_fault = f"PaXini DexH15 bus error ({self._consecutive_bus_errs}x): {exc}"

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            self._poll_once()
            rem = 0.020 - (time.monotonic() - t0)  # ~50 Hz background polling
            if rem > 0.0:
                self._stop_evt.wait(rem)

    def _cam_loop(self) -> None:
        while not self._stop_evt.is_set() and self.cam is not None:
            t0 = time.monotonic()
            try:
                bgr = self.cam.getFrame()
                if bgr is not None and getattr(bgr, "size", 0) > 0 and bgr.ndim == 3 and bgr.shape[2] == 3:
                    rgb = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
                    with self._state_lock:
                        self._palm_rgb = rgb
                        self._palm_rgb_mono = time.monotonic()
            except Exception:
                pass
            rem = 0.030 - (time.monotonic() - t0)  # ~30 fps
            if rem > 0.0:
                self._stop_evt.wait(rem)

    def send_canonical_raw7(self, raw7: Sequence[int]) -> None:
        """Send 7 canonical motor targets [pinky, ring, middle, index, t_cmc, t_mcp, t_ip] in [0, 10000]."""
        r = [int(np.clip(int(v), 0, 10000)) for v in raw7]
        if len(r) != 7:
            raise ValueError(f"Expected 7 GMH15-E motor targets, got {len(r)}")
        pos = self.sdk.Dex15MotorPosition()
        pos.motor1_pos = r[3]  # INDEX_MOTOR
        pos.motor2_pos = r[2]  # MIDDLE_MOTOR
        pos.motor3_pos = r[1]  # RING_MOTOR
        pos.motor4_pos = r[0]  # PINKY_MOTOR
        pos.motor5_pos = r[4]  # THUMB_MOTOR_1 (CMC)
        pos.motor6_pos = r[5]  # THUMB_MOTOR_2 (MCP)
        pos.motor7_pos = r[6]  # THUMB_MOTOR_3 (IP)
        with self._bus_lock:
            ret = int(self.ctrl.setMotorTargetPosition(self.slave_addr, pos))
        if ret != 1:
            raise HardwareSafetyError(f"PaXini DexH15 setMotorTargetPosition rejected (ret={ret})")

    def get_snapshot(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "fault": self._bus_fault,
                "q_joints_15": None if self._q_joints_15 is None else self._q_joints_15.copy(),
                "motor_pos_7": None if self._motor_pos_7 is None else self._motor_pos_7.copy(),
                "fn_5": self._fn_5.copy(),
                "ft_5": self._ft_5.copy(),
                "shear_52": self._shear_52.copy(),
                "cop_52": self._cop_52.copy(),
                "cov_5": self._cov_5.copy(),
                "state_mono": self._state_mono,
                "tactile_mono": self._tactile_mono,
                "palm_rgb": None if self._palm_rgb is None else self._palm_rgb.copy(),
                "palm_rgb_mono": self._palm_rgb_mono,
            }

    def close(self, keep_grip: bool = True) -> None:
        self._stop_evt.set()
        if self._poll_thread is not None and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=1.5)
        if self._cam_thread is not None and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=1.5)
        if self.cam is not None:
            try:
                self.cam.releaseCameraDevice()
            except Exception:
                pass
            self.cam = None
        if self._connected:
            try:
                with self._bus_lock:
                    if not keep_grip:
                        self.ctrl.disableMotor(self.slave_addr)
                    if self.conn_mode == "usb":
                        self.ctrl.disconnectUsb()
                    else:
                        self.ctrl.disconnectModbus()
            except Exception:
                pass
            self._connected = False


class RealFR3PaxiniH15Backend(RealFR3RH5DG2Backend):
    """
    Production real-robot backend combining Franka FR3 (`franky`) + PaXini DexH15 (`pxdex.dh15` SDK,
    7 motors / 15 real joints / 327-taxel PX6AX-GEN3 tactile / built-in UVC palm camera) + optional
    third-person RealSense D455 over ROS 2.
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
        record_video: Optional[Path] = None,
        auto_approach: bool = False,
        require_touch: bool = True,
        max_state_age_s: float = 0.60,
        paxini_sdk_module: Any = None,
        franky_override: Any = None,
        init_motor_home: bool = False,
        calibrate_tactile_on_connect: bool = False,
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
        self.record_video = Path(record_video) if record_video is not None else None
        self._overlay_saved = False
        self._hud_phase = "INIT"
        self._hud_detail = ""
        self._video_recorder: Optional[_LiveCameraVideoRecorder] = None
        self.auto_approach = auto_approach
        self.require_touch = require_touch
        self.max_state_age_s = max_state_age_s
        self.dt = 1.0 / float(cfg.policy_hz)

        self.hand_mapper = PaxiniH15MotorMapper(cfg.side)
        self.tp_calib: CameraCalibration = get_third_person_calibration(cfg)
        self.tp_detector = ThirdPersonBottleDetector(cfg, self.tp_calib)
        self._lock_file = _ArmFileLock(fr3_ip)
        self._lock_file.acquire()

        self.franky = franky_override if franky_override is not None else try_import_franky()
        if self.franky is None:
            self._lock_file.release()
            raise ImportError(
                "franky is not installed. Run ./scripts/setup_ubuntu22_humble.sh (or pip install franky-control)."
            )

        try:
            self.robot = self.franky.Robot(fr3_ip)
            self.robot.relative_dynamics_factor = float(cfg.fr3_relative_dynamics)
            self.kin = FR3Kinematics(cfg.fr3_urdf, franky_model=getattr(self.robot, "model", None))
            self._F_T_EE = self._read_F_T_EE()
            self._F_T_EE_inv = np.linalg.inv(self._F_T_EE)
            self._tracker = None
            self._issued_motion = False
            self._last_arm_q_goal: Optional[np.ndarray] = None

            self._ros_lock = threading.RLock()
            self._hand_state_msg = None
            self._touch_msg = None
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
            self._p_nozzle_in_hf = np.asarray(cfg.bottle_nozzle_in_hand_flange_m, dtype=np.float64) + np.asarray(
                getattr(cfg, "coating_nozzle_offset_hf_m", (0.0, 0.0, 0.0)), dtype=np.float64
            )
            self._prev_nozzle_base: Optional[np.ndarray] = None
            self._rgb_w_hist: list[float] = []
            self._last_hand_raw_cmd: Optional[np.ndarray] = None
            self._last_hand_cmd_mono = 0.0
            self._driver_fault: Optional[str] = None
            self._start_mono = time.monotonic()

            # Connect PaXini DexH15 SDK + built-in UVC palm camera
            self.paxini = PaxiniDexH15Client(
                cfg,
                sdk_module=paxini_sdk_module,
                init_motor_home=init_motor_home,
                calibrate_tactile_on_connect=calibrate_tactile_on_connect,
            )
            self.paxini.connect()

            # Start ROS 2 ONLY when third-person RealSense D455 or ROS bead-width topic is enabled
            if self.enable_third_person_camera or self.camera_width_topic:
                self._init_ros_camera_only()
            if self.enable_third_person_camera and self.record_video is not None:
                self._video_recorder = _LiveCameraVideoRecorder(self, self.record_video, fps=12.0, max_width=960)
        except Exception:
            self._lock_file.release()
            raise

    def _init_ros_camera_only(self) -> None:
        """Subscribe only to RealSense D455 & optional bead-width topic (zero rh5dg2_interfaces dependency!)."""
        import rclpy  # type: ignore
        from rclpy.qos import QoSPresetProfiles  # type: ignore
        from sensor_msgs.msg import CameraInfo, Image as RosImage  # type: ignore
        from std_msgs.msg import Float32  # type: ignore

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init(args=[])
        self._node = rclpy.create_node("fr3_paxini_h15_sim2real_node")
        if self.camera_width_topic:
            self._node.create_subscription(Float32, self.camera_width_topic, self._on_cam_width, 1)
        if self.enable_third_person_camera:
            sensor_qos = QoSPresetProfiles.SENSOR_DATA.value
            self._node.create_subscription(RosImage, self.cfg.real_cam_color_topic, self._on_tp_color, sensor_qos)
            self._node.create_subscription(RosImage, self.cfg.real_cam_depth_topic, self._on_tp_depth, sensor_qos)
            self._node.create_subscription(CameraInfo, self.cfg.real_cam_info_topic, self._on_tp_info, sensor_qos)
        self._stop_ros = threading.Event()
        self._ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self._ros_thread.start()

    def get_hud_touch_summary(self) -> str:
        snap = self.paxini.get_snapshot()
        f_sum = float(np.sum(snap["fn_5"]))
        n_act = int(np.sum(snap["fn_5"] >= 0.35))
        return f"PX6AX={f_sum:.1f}N({n_act}/5) Palm=none"

    def prepare_pregrasp_hand_pose(self, timeout_s: float = 2.5) -> None:
        """Open PaXini DexH15 wide before arm motion in table_upright mode and verify via 15 real encoders."""
        if self.start_mode != "table_upright":
            return
        if getattr(self.cfg, "task_type", "squeeze_500ml") in ("sponge_valve_50ml", "felt_chisel_120ml"):
            from .primer_policies import RoleDecoupledPrimerPinchMapper

            q_open_7 = RoleDecoupledPrimerPinchMapper(self.cfg.task_type, self.cfg.side).open_pose_rad(1.0)
        else:
            from .policies import RoleDecoupledPaxiniHandMapper

            q_open_7 = RoleDecoupledPaxiniHandMapper(self.cfg.side).open_pose_rad(1.0)
        raw_open, _ = self.hand_mapper.rad_to_raw(q_open_7, clamp=True)
        self.paxini.send_canonical_raw7(raw_open)
        self._last_hand_raw_cmd = raw_open.copy()
        self._last_hand_cmd_mono = time.monotonic()
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_s:
            snap = self.paxini.get_snapshot()
            if snap["fault"] is not None:
                raise HardwareSafetyError(snap["fault"])
            if snap["motor_pos_7"] is not None:
                err_raw = int(np.max(np.abs(snap["motor_pos_7"] - raw_open)))
                if err_raw <= 450:
                    print(f"[RealPaxiniH15] Pre-grasp wide-open posture verified (max_motor_err={err_raw}/10000).", flush=True)
                    return
            time.sleep(0.05)

    def wait_until_ready(self, timeout_s: float = 6.0) -> None:
        need_tp = self.enable_third_person_camera and self.start_mode == "table_upright"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            snap = self.paxini.get_snapshot()
            if snap["fault"] is not None:
                raise HardwareSafetyError(snap["fault"])
            hand_ok = snap["q_joints_15"] is not None and snap["state_mono"] > 0.0
            with self._ros_lock:
                tp_ok = (not need_tp) or (self._tp_rgb is not None and self._tp_depth_m is not None)
            if hand_ok and tp_ok:
                self.prepare_pregrasp_hand_pose()
                return
            time.sleep(0.05)
        raise HardwareSafetyError(
            f"Timed out waiting for PaXini DexH15 ({self.paxini.port}) + third-person D455 (need_tp={need_tp})"
        )

    def get_observation(self) -> RobotObservation:
        now = time.monotonic()
        state = self.robot.state
        q_arm = np.asarray(state.q, dtype=np.float64)
        dq_arm = np.asarray(state.dq, dtype=np.float64)
        T_ee = from_franky_affine(state.O_T_EE)
        T_flange = T_ee @ self._F_T_EE_inv
        ee_pos = T_flange[:3, 3].copy()
        ee_quat = rotmat_to_quat_wxyz(T_flange[:3, :3])
        ee_wrench = float(self.cfg.fr3_wrench_sign) * np.asarray(state.O_F_ext_hat_K, dtype=np.float64).reshape(6)

        with self._ros_lock:
            cam_w = self._cam_width_mm if (self._cam_width_mm is not None and now - self._cam_mono < 0.6) else None
            tp_rgb = self._tp_rgb if (self._tp_rgb is not None and now - self._tp_rgb_mono < 1.5) else None
            tp_depth = self._tp_depth_m if (self._tp_depth_m is not None and now - self._tp_depth_mono < 1.5) else None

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

        T_base_hf = T_flange @ self._T_flange_hf
        nozzle_base = T_base_hf[:3, :3] @ self._p_nozzle_in_hf + T_base_hf[:3, 3]
        if (
            self.enable_third_person_camera
            and tp_rgb is not None
            and (nozzle_base[2] - self.cfg.plate_top_z_m) > 0.085
            and len(self.tp_detector._plate_bg_frames) < 5
        ):
            self.tp_detector.capture_plate_background(tp_rgb, max_frames=5)

        if cam_w is None and self.enable_third_person_camera and tp_rgb is not None and self._prev_nozzle_base is not None:
            dxy = nozzle_base[:2] - self._prev_nozzle_base[:2]
            if float(np.linalg.norm(dxy)) > 0.0005 and (nozzle_base[2] - self.cfg.plate_top_z_m) < 0.035:
                w_est = self.tp_detector.estimate_bead_width_from_rgb(
                    tp_rgb, nozzle_base[:2], dxy, trail_back_m=0.018, cross_half_m=0.024, center_tol_m=0.012
                )
                if w_est is not None:
                    self._rgb_w_hist.append(float(w_est))
                    if len(self._rgb_w_hist) > 3:
                        self._rgb_w_hist.pop(0)
                    cam_w = float(np.median(self._rgb_w_hist))
        self._prev_nozzle_base = nozzle_base.copy()

        snap = self.paxini.get_snapshot()
        if snap["fault"] is not None:
            raise HardwareSafetyError(snap["fault"])
        st_age = now - float(snap["state_mono"])
        if snap["q_joints_15"] is None or st_age > self.max_state_age_s:
            raise HardwareSafetyError(f"PaXini DexH15 state stale/missing (age={st_age:.2f}s)")
        palm_rgb = snap["palm_rgb"] if (snap["palm_rgb"] is not None and (now - float(snap["palm_rgb_mono"])) < 0.8) else None

        return RobotObservation(
            timestamp_s=now - self._start_mono,
            q_arm=q_arm,
            dq_arm=dq_arm,
            ee_pos_m=ee_pos,
            ee_quat_wxyz=ee_quat,
            ee_wrench_ext_n_nm=ee_wrench,
            q_hand_rad=snap["q_joints_15"],
            touch_normal_n=snap["fn_5"],
            touch_tangential_n=snap["ft_5"],
            palm_normal_n=np.zeros(3, dtype=np.float64),  # Real DexH15 has NO palm tactile sensor!
            camera_bead_width_mm=cam_w,
            bottle_detection=bottle_det,
            third_person_rgb=tp_rgb,
            third_person_depth_m=tp_depth,
            palm_rgb=palm_rgb,
            touch_cop_uv=snap["cop_52"],
            touch_active_taxels=snap["cov_5"],
            touch_shear_xy_n=snap["shear_52"],
            arm_valid=True,
            hand_valid=True,
            touch_valid=(now - float(snap["tactile_mono"])) <= max(self.max_state_age_s, 1.0),
        )

    def send_action(self, action: RobotAction) -> None:
        # 1. Exact FR3 feedback-gap safety gate
        q_meas = np.asarray(self.robot.state.q, dtype=np.float64)
        q_tgt = np.asarray(action.q_arm_target, dtype=np.float64)
        gap = float(np.max(np.abs(q_tgt - q_meas)))
        if gap > self.cfg.fr3_max_feedback_gap_rad:
            raise HardwareSafetyError(
                f"FR3 safety trip: target joint gap {gap:.3f} rad > limit {self.cfg.fr3_max_feedback_gap_rad:.2f} rad"
            )

        # 2. Send FR3 motion via franky
        if self.fr3_control_mode == "cartesian_impedance":
            if self._tracker is not None or gap >= 0.012:
                self._ensure_impedance_tracker()
                assert self._tracker is not None
                T_flange = action.target_flange_T if action.target_flange_T is not None else self.kin.fk_flange(q_tgt)
                T_ee_tgt = T_flange @ self._F_T_EE
                self._tracker.set_target(to_franky_affine(T_ee_tgt))
                self._tracker.set_gains(posture_target=q_tgt)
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

        # 3. Quantize & send 7-motor GMH15-E command in [0, 10000]
        raw7, _ = self.hand_mapper.rad_to_raw(action.q_hand_target_rad, skip_mask=action.hand_skip_mask, clamp=True)
        # Preserve previous or measured motor target on any skipped channel (-1) so we never zero-open a held finger!
        if np.any(raw7 < 0):
            snap_cur = self.paxini.get_snapshot()
            fallback7 = (
                self._last_hand_raw_cmd
                if self._last_hand_raw_cmd is not None
                else (snap_cur["motor_pos_7"] if snap_cur["motor_pos_7"] is not None else np.zeros(7, dtype=np.int32))
            )
            raw7 = np.where(raw7 < 0, fallback7, raw7)
        now_cmd = time.monotonic()
        if (
            self._last_hand_raw_cmd is None
            or int(np.max(np.abs(raw7 - self._last_hand_raw_cmd))) >= 12
            or (now_cmd - self._last_hand_cmd_mono) >= 0.25
        ):
            self.paxini.send_canonical_raw7(raw7)
            self._last_hand_raw_cmd = raw7.copy()
            self._last_hand_cmd_mono = now_cmd

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            if hasattr(self, "paxini") and self.paxini is not None:
                # Keep motors enabled holding bottle on emergency/normal stop!
                self.paxini.close(keep_grip=True)
