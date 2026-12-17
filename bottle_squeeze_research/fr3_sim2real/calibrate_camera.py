"""
Third-Person Camera Hand-Eye Extrinsics & Intrinsics Utility (`calibrate_camera.py`).

Lets you start immediately with a coarse tripod placement (`--pos`, `--lookat`) and later drop in
precise hand-eye calibration (`--matrix-json` or Kabsch SVD fit from 3+ corresponding 3D points
measured in camera frame vs FR3 base frame) directly into `workcell_config.json`!

Examples:
  # 1. Quick coarse tripod setup (measure tape: camera at [1.05, -0.50, 0.58] looking at [0.50, -0.10, 0.12]):
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
      --pos 1.05 -0.50 0.58 --lookat 0.50 -0.10 0.12 --write

  # 2. Import directly from ROS 2 `easy_handeye2` `.calib` YAML file (`eye_on_base`):
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
      --easy-handeye-calib ~/.ros2/easy_handeye2/calibrations/fr3_calibration.calib --write

  # 3. Drop in exact calibrated 4x4 T_base_cam_opencv & D455 intrinsics JSON:
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
      --matrix-json my_d455_handeye.json --fx 615.2 --fy 615.0 --cx 321.4 --cy 238.9 --write

  # 4. Fit rigid T_base_cam_opencv via Kabsch SVD from >=3 paired 3D points (e.g. FR3 EE touching markers):
  python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_camera \
      --correspondences-json paired_points.json --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np

from .config import DEFAULT_WORKCELL_CONFIG, WorkcellConfig
from .fr3_kinematics_mj import quat_xyzw_to_wxyz, quat_wxyz_to_rotmat
from .third_person_perception import build_lookat_T_base_cam_opencv


def parse_easy_handeye_calib(calib_path: Path) -> Tuple[np.ndarray, dict]:
    """
    Parse a ROS 2 `easy_handeye2` `.calib` YAML file (`eye_on_base`) into a 4x4 `T_base_cam_opencv`.

    Automatically detects whether `tracking_base_frame` already uses OpenCV optical axes
    (+X right, +Y down, +Z optical forward — e.g. `camera_color_optical_frame` or OpenCV-stamped
    `camera_color_frame`) versus ROS REP-103 camera link axes (+X forward, +Y left, +Z up).
    """
    text = calib_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
    except Exception:
        # Minimal indentation-aware YAML fallback for easy_handeye2 `.calib` structure
        data = {"parameters": {}, "transform": {"translation": {}, "rotation": {}}}
        sec = None
        sub = None
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip())
            k, _, v = [s.strip() for s in line.strip().partition(":")]
            if indent == 0:
                sec, sub = k, None
            elif indent == 2 and sec == "transform" and v == "":
                sub = k
            elif indent == 2 and sec == "parameters":
                data["parameters"][k] = v
            elif indent == 4 and sec == "transform" and sub in ("translation", "rotation"):
                data["transform"][sub][k] = float(v)

    params = data.get("parameters", {}) or {}
    cal_type = str(params.get("calibration_type", "eye_on_base")).strip()
    if cal_type != "eye_on_base":
        raise ValueError(f"Expected easy_handeye2 `eye_on_base` calibration, got `{cal_type}`")

    tf = data["transform"]
    tr = tf["translation"]
    rot = tf["rotation"]
    pos = np.array([float(tr["x"]), float(tr["y"]), float(tr["z"])], dtype=np.float64)
    q_wxyz = quat_xyzw_to_wxyz([float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])])
    R_raw = quat_wxyz_to_rotmat(q_wxyz)

    # Check whether optical axis pointing at FR3 tabletop workspace [0.45, 0.0, 0.15] is +Z (OpenCV) or +X (REP-103)
    ws_target = np.array([0.45, 0.0, 0.15], dtype=np.float64)
    to_ws = ws_target - pos
    to_ws /= max(float(np.linalg.norm(to_ws)), 1e-9)
    dot_z = float(np.dot(R_raw[:, 2], to_ws))
    dot_x = float(np.dot(R_raw[:, 0], to_ws))

    if dot_x > 0.5 >= dot_z:
        # Convert REP-103 (+X fwd, +Y left, +Z up) -> OpenCV (+X right=-Y, +Y down=-Z, +Z fwd=+X)
        R_rep103_to_opencv = np.array(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        R_ocv = R_raw @ R_rep103_to_opencv
        frame_convention = "rep103_converted_to_opencv"
    else:
        R_ocv = R_raw
        frame_convention = "opencv_optical_direct"

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_ocv
    T[:3, 3] = pos
    meta = {
        "easy_handeye_name": params.get("name", ""),
        "robot_base_frame": params.get("robot_base_frame", "fr3_link0"),
        "tracking_base_frame": params.get("tracking_base_frame", ""),
        "frame_convention": frame_convention,
        "optical_axis_workspace_cos": round(float(np.dot(R_ocv[:, 2], to_ws)), 4),
    }
    return T, meta


def fit_rigid_kabsch(pts_cam: np.ndarray, pts_base: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit 4x4 rigid transform T_base_cam minimizing ||R p_cam + t - p_base|| via Kabsch SVD."""
    P = np.asarray(pts_cam, dtype=np.float64)
    Q = np.asarray(pts_base, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[1] != 3 or P.shape[0] < 3:
        raise ValueError("Require at least 3 paired 3D points of shape (N, 3)")
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = (P @ R.T) + t[None, :]
    rmse_m = float(np.sqrt(np.mean(np.sum((pred - Q) ** 2, axis=1))))
    return T, rmse_m


def main():
    parser = argparse.ArgumentParser(description="Update third-person RGB-D camera calibration in workcell_config.json")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG)
    parser.add_argument("--pos", type=float, nargs=3, default=None, help="Coarse camera XYZ in FR3 base frame (m)")
    parser.add_argument("--lookat", type=float, nargs=3, default=None, help="Coarse look-at XYZ in FR3 base frame (m)")
    parser.add_argument(
        "--easy-handeye-calib",
        type=Path,
        default=None,
        help="Path to ROS 2 `easy_handeye2` `.calib` YAML file (`eye_on_base`)",
    )
    parser.add_argument("--matrix-json", type=Path, default=None, help="JSON file containing 4x4 `T_base_cam_opencv`")
    parser.add_argument(
        "--correspondences-json",
        type=Path,
        default=None,
        help="JSON file with `pts_cam_m` and `pts_base_m` lists of [x,y,z] pairs (>=3) for Kabsch fit",
    )
    parser.add_argument("--fovy-deg", type=float, default=None, help="Fallback vertical FOV (deg) when CameraInfo is offline")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--write", action="store_true", help="Write calibration to workcell_config.json")
    args = parser.parse_args()

    cfg = WorkcellConfig.load(args.config)
    T = None
    info = {}

    if args.easy_handeye_calib is not None:
        T, meta = parse_easy_handeye_calib(args.easy_handeye_calib)
        cfg.third_person_T_base_cam_opencv = T.tolist()
        cfg.third_person_cam_pos_base_m = T[:3, 3].tolist()
        if T[2, 2] < -1e-3:
            s_table = (float(cfg.pickup_table_z_m) - float(T[2, 3])) / float(T[2, 2])
            if s_table > 0.05:
                cfg.third_person_cam_lookat_base_m = np.round(T[:3, 3] + s_table * T[:3, 2], 6).tolist()
        info["source"] = str(args.easy_handeye_calib)
        info.update(meta)
    elif args.matrix_json is not None:
        raw = json.loads(args.matrix_json.read_text(encoding="utf-8"))
        mat = raw["T_base_cam_opencv"] if isinstance(raw, dict) and "T_base_cam_opencv" in raw else raw
        T = np.asarray(mat, dtype=np.float64).reshape(4, 4)
        cfg.third_person_T_base_cam_opencv = T.tolist()
        cfg.third_person_cam_pos_base_m = T[:3, 3].tolist()
        info["source"] = str(args.matrix_json)
    elif args.correspondences_json is not None:
        raw = json.loads(args.correspondences_json.read_text(encoding="utf-8"))
        T, rmse = fit_rigid_kabsch(np.asarray(raw["pts_cam_m"]), np.asarray(raw["pts_base_m"]))
        cfg.third_person_T_base_cam_opencv = T.tolist()
        cfg.third_person_cam_pos_base_m = T[:3, 3].tolist()
        info["kabsch_rmse_mm"] = round(rmse * 1000.0, 3)
    elif args.pos is not None or args.lookat is not None:
        if args.pos is not None:
            cfg.third_person_cam_pos_base_m = [float(v) for v in args.pos]
        if args.lookat is not None:
            cfg.third_person_cam_lookat_base_m = [float(v) for v in args.lookat]
        cfg.third_person_T_base_cam_opencv = None
        T = build_lookat_T_base_cam_opencv(cfg.third_person_cam_pos_base_m, cfg.third_person_cam_lookat_base_m)
        info["mode"] = "coarse_lookat"

    if args.fovy_deg is not None:
        cfg.third_person_cam_fovy_deg = float(args.fovy_deg)
        info["fovy_deg"] = cfg.third_person_cam_fovy_deg
    if all(v is not None for v in (args.fx, args.fy, args.cx, args.cy)):
        cfg.third_person_intrinsics_fx_fy_cx_cy = [float(args.fx), float(args.fy), float(args.cx), float(args.cy)]
        info["intrinsics"] = cfg.third_person_intrinsics_fx_fy_cx_cy
    if args.width is not None:
        cfg.third_person_cam_width = int(args.width)
    if args.height is not None:
        cfg.third_person_cam_height = int(args.height)

    if T is not None:
        info["T_base_cam_opencv"] = np.round(T, 6).tolist()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    if args.write:
        cfg.save(args.config)
        print(f"[CalibrateCamera] Saved updated camera calibration -> {args.config}")


if __name__ == "__main__":
    main()
