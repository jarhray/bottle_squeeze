"""
Unified configuration for Franka FR3 + RH5DG2 soft bottle simulation and real-robot deployment.

All paths, transforms, hardware register mappings, and physical parameters live here so
simulation and real hardware share a single source of truth.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PACKAGE_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = PACKAGE_DIR.parent
REPO_ROOT = RESEARCH_DIR.parent
BUNDLED_ROBOTS_DIR = PACKAGE_DIR / "assets" / "robots"


def _first_existing_path(*candidates: Path) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


DEFAULT_FR3_URDF = _first_existing_path(
    BUNDLED_ROBOTS_DIR / "fr3/urdf/fr3.urdf",
    REPO_ROOT / "retarget/ws_imu_hand_retarget/src/imu_fr3_description/urdf/fr3.urdf",
)
DEFAULT_FR3_MESH_ROOT = _first_existing_path(
    BUNDLED_ROBOTS_DIR / "fr3/meshes",
    REPO_ROOT / "retarget/ws_imu_hand_retarget/src/imu_fr3_description/meshes/robots/fr3",
)
DEFAULT_RH5DG2_URDF = _first_existing_path(
    BUNDLED_ROBOTS_DIR / "rh5dg2/urdf/RH5DG2_R_2026_01_12.urdf",
    REPO_ROOT / "rh5dg2/RH5DG2_URDF/src/urdf/RH5DG2_R_2026_01_12.urdf",
)
DEFAULT_RH5DG2_MESH_DIR = _first_existing_path(
    BUNDLED_ROBOTS_DIR / "rh5dg2/meshes",
    REPO_ROOT / "rh5dg2/RH5DG2_URDF/src/meshes",
    REPO_ROOT.parent / "ws_rh5dg2/src/rh5dg2_description/meshes",
)
DEFAULT_FR3_DUAL_CONFIG = REPO_ROOT / "retarget/ws_imu_hand_retarget/config/fr3_dual.json"
DEFAULT_WORKCELL_CONFIG = PACKAGE_DIR / "workcell_config.json"

# Canonical 13 active RH5DG2 joints in exact ROS driver wire order (ws_rh5dg2/registers.hpp)
RH5DG2_WIRE_JOINT_SUFFIXES: Tuple[str, ...] = (
    "pinky_mcp_joint",
    "ring_mcp_joint",
    "middle_pitch_joint",
    "middle_mcp_joint",
    "index_pitch_joint",
    "index_mcp_joint",
    "pinky_pip_joint",
    "ring_pip_joint",
    "middle_pip_joint",
    "index_pip_joint",
    "thumb_yaw_joint",
    "thumb_mcp_joint",
    "thumb_dip_joint",
)

# Exact driver calibration constants from ws_rh5dg2/src/rh5dg2_driver/include/rh5dg2_driver/registers.hpp
# and hand_node.cpp (raw register unit = 0.1 degree; q_rad = (raw - zero_raw) * dir * pi / 1800)
RH5DG2_ZERO_RAW: Tuple[float, ...] = (
    1800.0, 1800.0, 1800.0, 0.0, 1800.0, 0.0,
    1850.0, 1850.0, 1850.0, 1850.0, 1700.0, 1600.0, 2040.0,
)
RH5DG2_DIRECTIONS: Tuple[float, ...] = (
    -1.0, -1.0, -1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
)
RH5DG2_RAW_MIN: Tuple[int, ...] = (
    1000, 1000, 1000, -150, 1000, -150,
    1150, 1150, 1150, 1150, 650, 1300, 1500,
)
RH5DG2_RAW_MAX: Tuple[int, ...] = (
    1650, 1650, 1650, 150, 1650, 150,
    1850, 1850, 1850, 1850, 1700, 1600, 2040,
)

# TouchState.msg finger order: pinky, ring, middle, index, thumb
TOUCH_FINGER_ORDER: Tuple[str, ...] = ("pinky", "ring", "middle", "index", "thumb")
# palm_mapping.json order: thumb_side, center, pinky_side
TOUCH_PALM_ORDER: Tuple[str, ...] = ("thumb_side", "center", "pinky_side")

FR3_JOINT_NAMES: Tuple[str, ...] = tuple(f"fr3_joint{i}" for i in range(1, 8))


@dataclass
class WorkcellConfig:
    """Shared workcell, hardware mount, bottle physics, and safety config for Sim & Real."""

    # Robot side & model paths
    side: str = "right"
    fr3_urdf: str = str(DEFAULT_FR3_URDF)
    fr3_mesh_root: str = str(DEFAULT_FR3_MESH_ROOT)
    rh5dg2_urdf: str = str(DEFAULT_RH5DG2_URDF)
    rh5dg2_mesh_dir: str = str(DEFAULT_RH5DG2_MESH_DIR)

    # Exact physical mounting of right_hand_flange on fr3_link8 (10 mm adapter plate along +Z, +135 deg around +Z).
    flange_from_hand_flange_xyz_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.01])
    flange_from_hand_flange_wxyz: List[float] = field(
        default_factory=lambda: [0.382683432365, 0.0, 0.0, 0.923879532511]
    )

    # FR3 ergonomic elbow-up grasp posture seed (rad) verified with >0.85 rad margin on all 7 joints
    fr3_home_rad: List[float] = field(
        default_factory=lambda: [0.0, -0.7853981634, 0.0, -2.3561944902, 0.0, 1.5707963268, 0.7853981634]
    )
    fr3_grasp_seed_rad: List[float] = field(
        default_factory=lambda: [-0.31, 0.66, -0.22, -2.09, 1.84, 1.54, -1.93]
    )
    # Verified upright-bottle pickup seed (pinky/ring UP near shoulder, thumb/idx DOWN on belly;
    # smoothly rolls +180 deg around forearm Z_hand to fr3_grasp_seed_rad with >0.65 rad margin!)
    fr3_upright_pick_seed_rad: List[float] = field(
        default_factory=lambda: [-0.47, 0.64, -0.38, -2.26, 1.57, 1.34, 1.06]
    )
    # Safe out-of-view scan posture so FR3 arm does not occlude the third-person camera during detection
    fr3_scan_rad: List[float] = field(
        default_factory=lambda: [0.15, -0.55, 0.0, -2.20, 0.0, 1.65, 0.78]
    )

    # Pickup zone on table (FR3 base frame, m) cleanly separated from test_plate (y >= -0.14)
    pickup_bottle_default_xy_m: List[float] = field(default_factory=lambda: [0.490, -0.245])
    pickup_zone_x_range_m: List[float] = field(default_factory=lambda: [0.37, 0.61])
    pickup_zone_y_range_m: List[float] = field(default_factory=lambda: [-0.36, -0.185])
    pickup_table_z_m: float = 0.000
    pickup_standoff_m: float = 0.115
    pickup_lift_z_m: float = 0.285  # Bottle midpoint height during 180-deg wrist flip (table-safe!)

    # Third-person RGB-D camera (e.g. tripod-mounted RealSense D455) in FR3 base frame.
    # Coarse extrinsics work immediately thanks to tactile-guarded wide-aperture grasping;
    # later replace pos/lookat (or T_base_cam_opencv_4x4) with precise hand-eye calibration!
    third_person_cam_pos_base_m: List[float] = field(default_factory=lambda: [1.10, -0.54, 0.56])
    third_person_cam_lookat_base_m: List[float] = field(default_factory=lambda: [0.51, -0.12, 0.12])
    third_person_cam_fovy_deg: float = 46.0
    third_person_cam_width: int = 640
    third_person_cam_height: int = 480
    # Optional explicit calibrated 4x4 OpenCV camera-to-base extrinsic matrix (None -> derived from pos+lookat)
    third_person_T_base_cam_opencv: Optional[List[List[float]]] = None
    # Optional explicit calibrated intrinsics [fx, fy, cx, cy] (None -> derived from fovy & resolution)
    third_person_intrinsics_fx_fy_cx_cy: Optional[List[float]] = None
    # ROS 2 topics for real D455 third-person camera
    real_cam_color_topic: str = "/camera/camera/color/image_raw"
    real_cam_depth_topic: str = "/camera/camera/aligned_depth_to_color/image_raw"
    real_cam_info_topic: str = "/camera/camera/color/camera_info"
    real_cam_depth_scale: float = 0.001  # RealSense uint16 depth mm -> meters

    # Workcell layout in FR3 base frame (fr3_link0 origin = [0, 0, 0], +X forward, +Y left, +Z up)
    # Test plate top surface height in FR3 base frame (m).
    # Standard tabletop mounting: FR3 base sits on table z=0, test plate top at z=0.02 m.
    plate_top_z_m: float = 0.020
    # L-corner trajectory start point [x, y] of nozzle tip on test plate (m, in FR3 base frame)
    # Verified peak-manipulability sweet spot (manip > 0.11, min joint limit margin > 0.85 rad)!
    path_origin_xy_m: List[float] = field(default_factory=lambda: [0.560, -0.050])
    # Planar rotation of L-corner path in FR3 base frame (deg):
    #   0 deg   -> Leg 1 along +X, Leg 2 along +Y (default MuJoCo side camera)
    #   180 deg -> Leg 1 along -X (away from front camera), Leg 2 along -Y (unoccluded front-camera view!)
    path_yaw_deg: float = 0.0
    # Nozzle hover clearance above plate top during coating (m)
    # 11 mm nominal ensures even heavy 80% full bottles (~470 g) maintain >=4 mm safe clearance!
    nozzle_clearance_m: float = 0.011
    # L-corner dimensions (m): Straight Leg 1 (+X) -> 90 deg arc -> Straight Leg 2 (+Y)
    l_leg1_m: float = 0.070
    l_radius_m: float = 0.020
    l_leg2_m: float = 0.070
    v_straight_m_s: float = 0.042
    v_corner_m_s: float = 0.015
    target_bead_width_mm: float = 6.5

    # Hand orientation yaw in FR3 base frame (rad) while holding the vertical inverted bottle:
    # Verified at +0.85 rad (~48.7 deg): natural human right-hand approach from the front-right,
    # keeping all FR3 links safely above table (min_z > 0.136 m) and >0.85 rad from every joint limit.
    hand_approach_yaw_rad: float = 0.85

    # Nominal bottle-center offset in hand_flange frame (computed from CAD geometry, calibrated in sim/real)
    # In right_hand_flange frame:
    #   +X_h: palm -> bottle center (~ +0.057 m)
    #   +Y_h: hand vertical center -> bottle nozzle offset (~ -0.108 m so pinky@64mm, ring@88mm, mid/idx/thumb on belly)
    #   +Z_h: flange -> bottle center along fingers (~ +0.128 m)
    # Note: right_hand_base is at z=+0.030 m from right_hand_flange, so in right_hand_flange frame:
    #   hand_flange origin sits at [-0.057, -0.128, -0.108] relative to bottle? Let's define explicitly
    #   the exact vector from bottle_root (nozzle tip) to right_hand_flange in bottle-aligned hand axes:
    #   In previous rh5dg2_bottle_sim.py (where right_hand_flange had X_h=+Xw, Y_h=+Zw, Z_h=-Yw):
    #     flange_pos - bottle_root = [-0.057, +0.128, +0.108] in world ->
    #     in hand_flange coords (X_h, Y_h, Z_h): bottle_root is at [+0.057, -0.108, +0.128]!
    bottle_nozzle_in_hand_flange_m: List[float] = field(default_factory=lambda: [0.055, -0.106, 0.128])
    # Optional real-bottle inverted-coating nozzle offset in right_hand_flange frame (m).
    # Compensates consistent real-bottle conical-shoulder pitch/nozzle geometry during inverted coating
    # WITHOUT shifting upright pickup midpoint (`p_mid_in_hf`). Zero in ideal simulation.
    coating_nozzle_offset_hf_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # Measured Ø66 mm × 225 mm (500 mL) soft bottle physical parameters (calibratable from real bottle!)
    bottle_total_volume_ml: float = 500.0
    bottle_empty_mass_kg: float = 0.052
    fluid_density_kg_per_l: float = 1.05
    yield_pressure_pa: float = 1400.0
    suckback_pressure_pa: float = 250.0
    flow_coeff: float = 0.045
    flow_index_n: float = 0.55
    nozzle_inertia_tau_s: float = 0.055
    panel_effective_area_m2: float = 2.2e-3
    wall_stiffness_n_m: float = 480.0
    bead_thickness_coeff_mm: float = 1.40

    # Policy & hardware control rate (20 Hz matches real serial RH5DG2 tactile + FR3 bridge cleanly!)
    policy_hz: float = 20.0
    # Weighing & probe timing (0.72 s ensures arm PD deceleration completely settles before Fz sampling!)
    weigh_duration_s: float = 0.72
    weigh_lift_z_m: float = 0.015
    # Safety parameters (aligned with retarget/ws_imu_hand_retarget/fr3_bridge.py)
    fr3_relative_dynamics: float = 0.06
    fr3_max_feedback_gap_rad: float = 0.15
    fr3_max_joint_step_rad: float = 0.06
    hand_namespace: str = "/inspire/right"
    hand_use_skip_mask_for_hold: bool = False
    hand_empty_mass_tare_n: float = 0.0  # Extra tare offset for real FR3 payload residual (N)
    # libfranka O_F_ext_hat_K is positive for force exerted BY robot ON environment (+m*g holding bottle,
    # -F_push hitting table). Multiplying by -1.0 aligns real FR3 with our canonical environment-on-robot
    # convention (downward bottle weight = -m*g, upward table contact = +F_push, matching MuJoCo!).
    fr3_wrench_sign: float = -1.0
    # Safe real RH5DG2 startup register defaults (ws_rh5dg2 registers.hpp: mode=0 pos+force-guard, speed<=2500, force<=1000)
    # NOTE: Disabled by default because RH5DG2 0x20-ACK (32) firmware causes ws_rh5dg2 `core.cpp` (which hardcodes
    # expected_ack=1 for mode_set@1220 & force_set@1094) to disconnect! Enable only on ACK=1 firmware if needed.
    hand_init_write_mode_force: bool = False
    hand_init_write_speed: bool = False
    hand_init_speed_raw: int = 1000
    hand_init_force_raw: int = 800

    # Checkpoint path for trained sim-to-real tactile-proprioceptive estimator / residual policy
    policy_checkpoint: str = str(PACKAGE_DIR / "checkpoints/sim2real_tactile_policy.pt")

    _PORTABLE_PATH_FIELDS: Tuple[str, ...] = (
        "fr3_urdf",
        "fr3_mesh_root",
        "rh5dg2_urdf",
        "rh5dg2_mesh_dir",
        "policy_checkpoint",
    )

    def save(self, path: Path | str = DEFAULT_WORKCELL_CONFIG) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        # Store paths located inside PACKAGE_DIR as portable relative paths so the repo works on any machine!
        for key in self._PORTABLE_PATH_FIELDS:
            raw = payload.get(key)
            if isinstance(raw, str) and raw:
                rp = Path(raw)
                if rp.is_absolute():
                    try:
                        payload[key] = rp.resolve().relative_to(PACKAGE_DIR.resolve()).as_posix()
                    except ValueError:
                        pass
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str = DEFAULT_WORKCELL_CONFIG) -> "WorkcellConfig":
        p = Path(path)
        defaults = cls()
        if not p.exists():
            return defaults
        data = json.loads(p.read_text(encoding="utf-8"))
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        # Resolve relative paths against PACKAGE_DIR and gracefully fall back if an old foreign absolute path is missing!
        for key in cls._PORTABLE_PATH_FIELDS:
            val = filtered.get(key)
            if not isinstance(val, str) or not val:
                continue
            cand = Path(val)
            if not cand.is_absolute():
                resolved = (PACKAGE_DIR / cand).resolve()
                filtered[key] = str(resolved) if resolved.exists() else getattr(defaults, key)
            elif not cand.exists():
                filtered[key] = getattr(defaults, key)
        return cls(**filtered)
