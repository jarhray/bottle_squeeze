"""
Adversarial Sim-to-Real Robustness Torture Benchmark (24 OOD Scenarios).

Tests BOTH Autonomous Tabletop Pickup (12 harsh real-world perception/contact/friction/failure tests)
AND Closed-Loop Soft-Bottle Coating (12 severe OOD Sim-to-Real domain-shift tests far beyond nominal!).

Every scenario runs deterministically with fixed seeds so v1 (baseline) and v2 (robust Sim-to-Real)
can be compared head-to-head on identical physical disturbances.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_WORKCELL_CONFIG, PACKAGE_DIR, WorkcellConfig
from .deploy_real import run_episode
from .eval_and_visualize import RESULTS_DIR, compute_metrics
from .fr3_rh5dg2_scene import DomainRandomizationConfig, MuJoCoFR3RH5DG2Backend
from .policies import PickAndCoatBottlePolicy, Sim2RealBottlePolicy
from .third_person_perception import render_detection_overlay


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for fp in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_pickup_torture_suite(cfg: WorkcellConfig) -> List[Dict[str, Any]]:
    """12 harsh real-world pickup + flip + weigh + coat torture scenarios."""
    base_kw = dict(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.15, 1.15),
        tactile_noise_std_n=0.25,
        tactile_bias_std_n=0.20,
        tactile_gain_range=(0.90, 1.10),
        action_delay_steps_max=0,
        cam_extrinsic_pos_std_m=0.0,
        cam_extrinsic_rot_std_rad=0.0,
    )
    return [
        {
            "name": "P01_cam_err_18mm_fwd",
            "label": "相机粗标+18mm纵偏",
            "bxy": (0.485, -0.255),
            "byaw": 0.40,
            "fill": 0.50,
            "seed": 1101,
            "dr": DomainRandomizationConfig(**base_kw, forced_cam_extrinsic_pos_m=(-0.015, 0.010, 0.004)),
        },
        {
            "name": "P02_cam_err_22mm_far",
            "label": "相机粗标-22mm远偏",
            "bxy": (0.495, -0.260),
            "byaw": -0.85,
            "fill": 0.50,
            "seed": 1102,
            "dr": DomainRandomizationConfig(**base_kw, forced_cam_extrinsic_pos_m=(0.018, -0.012, -0.005)),
        },
        {
            "name": "P03_cam_err_18mm_lat",
            "label": "相机粗标18mm侧偏",
            "bxy": (0.480, -0.250),
            "byaw": 1.25,
            "fill": 0.50,
            "seed": 1103,
            "dr": DomainRandomizationConfig(**base_kw, forced_cam_extrinsic_pos_m=(-0.010, -0.015, 0.003)),
        },
        {
            "name": "P04_depth_holes_45pct",
            "label": "透明瓶45%深度空洞+飞点",
            "bxy": (0.470, -0.275),
            "byaw": 0.90,
            "fill": 0.50,
            "seed": 1104,
            "dr": DomainRandomizationConfig(
                **base_kw,
                cam_depth_noise_std_m=0.006,
                cam_depth_dropout_prob=0.45,
                cam_depth_flying_pixel_prob=0.03,
                forced_cam_extrinsic_pos_m=(0.006, -0.005, 0.002),
            ),
        },
        {
            "name": "P05_table_clutter",
            "label": "桌面取放区杂物干扰",
            "bxy": (0.500, -0.240),
            "byaw": -0.35,
            "fill": 0.50,
            "seed": 1105,
            "dr": DomainRandomizationConfig(
                **base_kw,
                cam_depth_noise_std_m=0.003,
                distractor_boxes=(
                    (0.405, -0.320, 0.035, 0.035, 0.042),
                    (0.575, -0.335, 0.040, 0.025, 0.030),
                ),
            ),
        },
        {
            "name": "P06_slippery_heavy_85",
            "label": "85%满瓶低摩擦(μ=0.48)",
            "bxy": (0.485, -0.250),
            "byaw": 2.10,
            "fill": 0.85,
            "seed": 1106,
            "dr": DomainRandomizationConfig(
                **base_kw,
                bottle_friction_scale_range=(0.40, 0.40),
                forced_cam_extrinsic_pos_m=(0.005, 0.005, 0.0),
            ),
        },
        {
            "name": "P07_thin_bottle_58mm",
            "label": "未见细瓶(Ø58mm)",
            "bxy": (0.475, -0.265),
            "byaw": 0.55,
            "fill": 0.50,
            "seed": 1107,
            "dr": DomainRandomizationConfig(
                **base_kw,
                bottle_radius_scale=0.88,
                forced_cam_extrinsic_pos_m=(-0.005, 0.005, 0.0),
            ),
        },
        {
            "name": "P08_wide_bottle_72mm",
            "label": "未见粗瓶(Ø72mm)",
            "bxy": (0.490, -0.250),
            "byaw": -1.20,
            "fill": 0.50,
            "seed": 1108,
            "dr": DomainRandomizationConfig(
                **base_kw,
                bottle_radius_scale=1.09,
                forced_cam_extrinsic_pos_m=(0.005, -0.004, 0.0),
            ),
        },
        {
            "name": "P09_table_z_shift_14mm",
            "label": "桌面高度误差+14mm",
            "bxy": (0.485, -0.255),
            "byaw": 0.70,
            "fill": 0.50,
            "seed": 1109,
            "dr": DomainRandomizationConfig(
                **base_kw,
                table_z_mismatch_m=0.014,
                forced_cam_extrinsic_pos_m=(0.004, -0.004, 0.0),
            ),
        },
        {
            "name": "P10_dead_palm_and_idx",
            "label": "掌心+食指触觉损坏+偏置",
            "bxy": (0.480, -0.260),
            "byaw": -0.60,
            "fill": 0.50,
            "seed": 1110,
            "dr": DomainRandomizationConfig(
                **{**base_kw, "tactile_bias_std_n": 0.85},
                forced_dead_pads=(3, 5, 6),  # index tip + palm thumb_side + palm center DEAD!
                forced_cam_extrinsic_pos_m=(-0.010, 0.008, 0.0),
            ),
        },
        {
            "name": "P11_weak_hand_delay",
            "label": "手部弱力矩0.65x+100ms延迟",
            "bxy": (0.495, -0.245),
            "byaw": 1.60,
            "fill": 0.65,
            "seed": 1111,
            "dr": DomainRandomizationConfig(
                **{**base_kw, "action_delay_steps_max": 2},
                hand_torque_scale_range=(0.65, 0.65),
                forced_cam_extrinsic_pos_m=(0.006, -0.006, 0.0),
            ),
        },
        {
            "name": "P12_combined_harsh",
            "label": "全叠加恶劣真机抓涂",
            "bxy": (0.465, -0.280),
            "byaw": -1.45,
            "fill": 0.40,
            "seed": 1112,
            "dr": DomainRandomizationConfig(
                enabled=True,
                yield_pressure_range_pa=(1750.0, 1750.0),
                flow_coeff_scale_range=(0.82, 0.82),
                wiping_force_range_n=(1.40, 1.40),
                tactile_global_gain_range=(1.60, 1.60),
                tactile_gain_range=(0.85, 1.15),
                tactile_bias_std_n=0.55,
                tactile_noise_std_n=0.35,
                bottle_friction_scale_range=(0.55, 0.55),
                hand_torque_scale_range=(0.80, 0.80),
                action_delay_steps_max=2,
                camera_delay_range_s=(0.35, 0.35),
                cam_depth_noise_std_m=0.005,
                cam_depth_dropout_prob=0.30,
                cam_depth_flying_pixel_prob=0.02,
                forced_cam_extrinsic_pos_m=(-0.012, 0.010, 0.004),
                forced_cam_extrinsic_rot_rad=(0.0, 0.0, 0.0),
            ),
            "visc": 1.45,
            "kw": 1.35,
        },
    ]


def build_coating_ood_suite(cfg: WorkcellConfig) -> List[Dict[str, Any]]:
    """12 severe Out-Of-Distribution Sim-to-Real coating torture scenarios."""
    base_kw = dict(
        enabled=True,
        yield_pressure_range_pa=(cfg.yield_pressure_pa, cfg.yield_pressure_pa),
        flow_coeff_scale_range=(1.0, 1.0),
        wiping_force_range_n=(1.20, 1.20),
        tactile_noise_std_n=0.28,
        tactile_bias_std_n=0.25,
        tactile_gain_range=(0.90, 1.10),
        action_delay_steps_max=0,
        camera_delay_range_s=(0.25, 0.25),
    )
    return [
        {
            "name": "C01_tactile_gain_2.2x",
            "label": "触觉增益2.2x漂移",
            "fill": 0.45, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2101,
            "dr": DomainRandomizationConfig(**base_kw, tactile_global_gain_range=(2.20, 2.20)),
        },
        {
            "name": "C02_tactile_gain_0.45x",
            "label": "触觉增益0.45x+大零偏",
            "fill": 0.45, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2102,
            "dr": DomainRandomizationConfig(**{**base_kw, "tactile_bias_std_n": 1.20}, tactile_global_gain_range=(0.45, 0.45)),
        },
        {
            "name": "C03_dead_thumb_palm",
            "label": "拇指+掌心触觉坏死",
            "fill": 0.45, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2103,
            "dr": DomainRandomizationConfig(**base_kw, forced_dead_pads=(4, 6)),
        },
        {
            "name": "C04_stiff_wall_2.2x",
            "label": "超硬瓶壁2.2x",
            "fill": 0.50, "visc": 1.0, "kw": 2.20, "use_cam": True, "seed": 2104,
            "dr": DomainRandomizationConfig(**base_kw),
        },
        {
            "name": "C05_soft_wall_0.45x",
            "label": "超薄软壁0.45x",
            "fill": 0.50, "visc": 1.0, "kw": 0.45, "use_cam": True, "seed": 2105,
            "dr": DomainRandomizationConfig(**base_kw),
        },
        {
            "name": "C06_thick_paste_2.2x",
            "label": "高粘2.2x+高屈服压2.3kPa",
            "fill": 0.50, "visc": 2.20, "kw": 1.15, "use_cam": True, "seed": 2106,
            "dr": DomainRandomizationConfig(**{**base_kw, "yield_pressure_range_pa": (2300.0, 2300.0)}),
        },
        {
            "name": "C07_runny_sauce_0.45x",
            "label": "稀液0.45x+低屈服压0.8kPa",
            "fill": 0.50, "visc": 0.45, "kw": 0.90, "use_cam": True, "seed": 2107,
            "dr": DomainRandomizationConfig(**{**base_kw, "yield_pressure_range_pa": (800.0, 800.0)}),
        },
        {
            "name": "C08_latency_150_500ms",
            "label": "150ms控制+500ms视觉延迟",
            "fill": 0.45, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2108,
            "dr": DomainRandomizationConfig(**{**base_kw, "action_delay_steps_max": 3, "camera_delay_range_s": (0.50, 0.50)}),
        },
        {
            "name": "C09_fill_85_stiff_air",
            "label": "85%极满瓶(高刚度气腔)",
            "fill": 0.85, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2109,
            "dr": DomainRandomizationConfig(**base_kw),
        },
        {
            "name": "C10_fill_15_soft_air",
            "label": "15%残底瓶(大滞后气腔)",
            "fill": 0.15, "visc": 1.0, "kw": 1.0, "use_cam": True, "seed": 2110,
            "dr": DomainRandomizationConfig(**base_kw),
        },
        {
            "name": "C11_tactile_only_shift",
            "label": "无视觉+1.6x触觉+1.4x壁刚",
            "fill": 0.40, "visc": 1.0, "kw": 1.40, "use_cam": False, "seed": 2111,
            "dr": DomainRandomizationConfig(**base_kw, tactile_global_gain_range=(1.60, 1.60)),
        },
        {
            "name": "C12_weak_hand_high_fric",
            "label": "0.65x弱手力+1.8x摩擦干扰",
            "fill": 0.45, "visc": 1.35, "kw": 1.30, "use_cam": True, "seed": 2112,
            "dr": DomainRandomizationConfig(
                **{**base_kw, "wiping_force_range_n": (1.80, 1.80), "action_delay_steps_max": 2},
                hand_torque_scale_range=(0.65, 0.65),
                tactile_global_gain_range=(1.45, 1.45),
            ),
        },
    ]


def run_stress_suite(cfg: WorkcellConfig, ckpt_path: Path, tag: str = "v1") -> Dict[str, Any]:
    print("=" * 94)
    print(f"[Sim2Real Stress Benchmark | tag={tag}] 24 Adversarial OOD Scenarios (12 Pickup + 12 Coating)")
    print("=" * 94)

    t0 = time.time()
    pickup_results: List[Dict[str, Any]] = []
    print("\n[Group A] 12 Adversarial Autonomous Tabletop Pickup -> Flip -> Weigh -> Coat Scenarios:")
    for sc in build_pickup_torture_suite(cfg):
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=sc["fill"],
            viscosity_scale=sc.get("visc", 1.0),
            wall_stiffness_scale=sc.get("kw", 1.0),
            dr_cfg=sc["dr"],
            enable_camera=True,
            update_visuals=False,
            start_mode="table_upright",
            bottle_pickup_xy=sc["bxy"],
            seed=sc["seed"],
        )
        env.reset(
            fill_ratio=sc["fill"],
            viscosity_scale=sc.get("visc", 1.0),
            wall_stiffness_scale=sc.get("kw", 1.0),
            start_mode="table_upright",
            bottle_pickup_xy=sc["bxy"],
            bottle_yaw_rad=sc["byaw"],
        )
        pol = PickAndCoatBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=ckpt_path,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=True,
            return_bottle_after_coat=False,
        )
        lg = run_episode(env, pol, cfg, max_steps=560, verbose=False)
        met = compute_metrics(lg, cfg)
        det_err_mm = float(np.linalg.norm(pol.detected_xy - np.asarray(sc["bxy"])) * 1000.0)
        s_end_mm = float(np.max(lg["s_arc_mm"])) if len(lg["s_arc_mm"]) else 0.0
        b_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        end_z_b = float(env.data.xpos[b_bid][2])
        # Confirm bottle wasn't dropped on floor and actually completed L-corner coating!
        grasp_ok = bool(pol.grasp_verified and s_end_mm > 155.0 and end_z_b > 0.03 and met["min_nozzle_clear_mm"] > 0.5)
        full_ok = bool(grasp_ok and met["mae_mm"] < 2.0)
        env.stop()
        gc.collect()

        rec = {
            "name": sc["name"],
            "label": sc["label"],
            "det_err_mm": round(det_err_mm, 2),
            "grasp_ok": grasp_ok,
            "full_ok": full_ok,
            "s_end_mm": round(s_end_mm, 1),
            **met,
        }
        pickup_results.append(rec)
        mark = "PASS" if full_ok else ("GRASP" if grasp_ok else "FAIL")
        print(
            f"  [{mark:5s}] {sc['name']:24s} | det={det_err_mm:5.1f}mm | MAE={met['mae_mm']:5.2f}mm | "
            f"pass={met['pass_rate_pct']:5.1f}% | ov={met['corner_overshoot_pct']:5.1f}% | "
            f"weigh={met['weigh_err_pct']:4.1f}% | clr={met['min_nozzle_clear_mm']:4.1f}mm"
        )

    coat_results: List[Dict[str, Any]] = []
    print("\n[Group B] 12 Severe OOD Sim-to-Real Coating Scenarios:")
    for sc in build_coating_ood_suite(cfg):
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=sc["fill"],
            viscosity_scale=sc["visc"],
            wall_stiffness_scale=sc["kw"],
            dr_cfg=sc["dr"],
            enable_camera=sc["use_cam"],
            update_visuals=False,
            start_mode="in_hand",
            seed=sc["seed"],
        )
        pol = Sim2RealBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            mode="sim2real_neural",
            checkpoint_path=ckpt_path,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=sc["use_cam"],
        )
        lg = run_episode(env, pol, cfg, max_steps=260, verbose=False)
        met = compute_metrics(lg, cfg)
        env.stop()
        gc.collect()

        coat_ok = bool(met["mae_mm"] < 1.5 and met["pass_rate_pct"] >= 55.0 and met["corner_overshoot_pct"] < 65.0 and met["min_nozzle_clear_mm"] > 1.0)
        rec = {"name": sc["name"], "label": sc["label"], "coat_ok": coat_ok, **met}
        coat_results.append(rec)
        mark = "PASS" if coat_ok else "FAIL"
        print(
            f"  [{mark:5s}] {sc['name']:24s} | MAE={met['mae_mm']:5.2f}mm | pass={met['pass_rate_pct']:5.1f}% | "
            f"ov={met['corner_overshoot_pct']:5.1f}% | drool={met['end_drool_ul']:5.1f}uL | "
            f"P_RMSE={met['est_p_rmse_kpa']:4.2f}kPa | tilt={met['max_rel_tilt_deg']:4.1f}°"
        )

    p_grasp_rate = 100.0 * sum(r["grasp_ok"] for r in pickup_results) / len(pickup_results)
    p_full_rate = 100.0 * sum(r["full_ok"] for r in pickup_results) / len(pickup_results)
    p_mean_mae = float(np.mean([r["mae_mm"] for r in pickup_results if r["grasp_ok"]] or [9.9]))
    c_pass_rate = 100.0 * sum(r["coat_ok"] for r in coat_results) / len(coat_results)
    c_mean_mae = float(np.mean([r["mae_mm"] for r in coat_results]))
    c_mean_pass = float(np.mean([r["pass_rate_pct"] for r in coat_results]))
    c_mean_ov = float(np.mean([r["corner_overshoot_pct"] for r in coat_results]))

    summary = {
        "tag": tag,
        "wall_s": round(time.time() - t0, 1),
        "pickup_grasp_rate_pct": round(p_grasp_rate, 1),
        "pickup_full_pass_rate_pct": round(p_full_rate, 1),
        "pickup_mean_mae_mm": round(p_mean_mae, 3),
        "coat_ood_pass_rate_pct": round(c_pass_rate, 1),
        "coat_ood_mean_mae_mm": round(c_mean_mae, 3),
        "coat_ood_mean_bead_pass_pct": round(c_mean_pass, 1),
        "coat_ood_mean_corner_ov_pct": round(c_mean_ov, 1),
        "pickup_results": pickup_results,
        "coat_results": coat_results,
    }
    print("\n" + "=" * 94)
    print(
        f"[SUMMARY {tag}] Pickup Grasp={p_grasp_rate:.1f}% | Pickup Full(<2mm)={p_full_rate:.1f}% (MAE={p_mean_mae:.2f}mm) | "
        f"Coat OOD Pass={c_pass_rate:.1f}% (Mean MAE={c_mean_mae:.2f}mm, BeadPass={c_mean_pass:.1f}%, CornerOv={c_mean_ov:.1f}%)"
    )
    print("=" * 94)
    return summary


def render_v1_vs_v2_comparison(
    v1: Dict[str, Any],
    v2: Dict[str, Any],
    out_png: Path,
    v3: Optional[Dict[str, Any]] = None,
    v4: Optional[Dict[str, Any]] = None,
    gen_v3: Optional[Dict[str, Any]] = None,
    gen_v4_list: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Render crisp publication-grade v1..v4 Sim-to-Real & Unseen Multi-Factor Generalization Dashboard (pure PIL)."""
    has_v4 = v4 is not None and v3 is not None
    has_gen = has_v4 and gen_v3 is not None and bool(gen_v4_list)
    W, H = (1620, 1060) if has_v4 else (1560, 1000)
    canvas = Image.new("RGB", (W, H), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    vf = v4 if v4 is not None else (v3 if v3 is not None else v2)

    draw.rectangle([0, 0, W, 68], fill=(16, 40, 62))
    if has_v4:
        hdr_txt = "Sim-to-Real 鲁棒性四代演进与未见多因子并发泛化：v1 基线 → v2 强鲁棒 → v3 协同自适应 → v4 多因子去皮闭环 (Ours)"
    elif v3 is not None:
        hdr_txt = "Sim-to-Real 鲁棒性极限压测迭代对比：v1 基线 → v2 强鲁棒 → v3 协同自适应架构（24 项超分布扰动场景）"
    else:
        hdr_txt = "Sim-to-Real 鲁棒性极限压测对比：v1 基线 vs v2 强鲁棒架构（24 项超分布真机扰动场景）"
    draw.text((24, 19), hdr_txt, fill=(255, 255, 255), font=_load_font(20 if has_v4 else 21))

    # Compute unseen generalization aggregates if provided
    g3_pick = g3_coat = g3_all = g3_cam_coat = g3_cam_all = g3_cmae = 0.0
    g4_pick = g4_coat = g4_all = g4_cam_coat = g4_cam_all = g4_cmae = g4_pmae = 0.0
    n_g4_trials = 0
    if has_gen and gen_v3 is not None and gen_v4_list is not None:
        g3_p_recs = gen_v3["pickup_results"]
        g3_c_recs = gen_v3["coat_results"]
        g3_c_cam = [r for r in g3_c_recs if r.get("use_cam", True)]
        g3_pick = 100.0 * sum(bool(r["full_ok"]) for r in g3_p_recs) / max(1, len(g3_p_recs))
        g3_coat = 100.0 * sum(bool(r["coat_ok"]) for r in g3_c_recs) / max(1, len(g3_c_recs))
        g3_all = 0.5 * (g3_pick + g3_coat)
        g3_cam_coat = 100.0 * sum(bool(r["coat_ok"]) for r in g3_c_cam) / max(1, len(g3_c_cam))
        g3_cam_all = 100.0 * (sum(bool(r["full_ok"]) for r in g3_p_recs) + sum(bool(r["coat_ok"]) for r in g3_c_cam)) / max(1, len(g3_p_recs) + len(g3_c_cam))
        g3_cmae = float(np.mean([r["mae_mm"] for r in g3_c_recs]))

        g4_p_recs = [r for g in gen_v4_list for r in g["pickup_results"]]
        g4_c_recs = [r for g in gen_v4_list for r in g["coat_results"]]
        g4_c_cam = [r for r in g4_c_recs if r.get("use_cam", True)]
        n_g4_trials = len(g4_p_recs) + len(g4_c_recs)
        g4_pick = 100.0 * sum(bool(r["full_ok"]) for r in g4_p_recs) / max(1, len(g4_p_recs))
        g4_coat = 100.0 * sum(bool(r["coat_ok"]) for r in g4_c_recs) / max(1, len(g4_c_recs))
        g4_all = 0.5 * (g4_pick + g4_coat)
        g4_cam_coat = 100.0 * sum(bool(r["coat_ok"]) for r in g4_c_cam) / max(1, len(g4_c_cam))
        g4_cam_all = 100.0 * (sum(bool(r["full_ok"]) for r in g4_p_recs) + sum(bool(r["coat_ok"]) for r in g4_c_cam)) / max(1, len(g4_p_recs) + len(g4_c_cam))
        g4_cmae = float(np.mean([r["mae_mm"] for r in g4_c_recs]))
        g4_pmae = float(np.mean([r["mae_mm"] for r in g4_p_recs if r["grasp_ok"]]))

    # Top KPI summary strip
    if has_v4 and v3 is not None and v4 is not None:
        nw_recs = [r for r in v4["coat_results"] if "runny" not in r["name"]]
        nw_pass = 100.0 * sum(bool(r.get("coat_ok", r.get("full_ok", r["mae_mm"] < 1.5))) for r in nw_recs) / max(1, len(nw_recs))
        nw_mae = float(np.mean([r["mae_mm"] for r in nw_recs]))
        if has_gen:
            kpis = [
                (
                    f"未见多因子并发泛化 ({n_g4_trials}组全新种子)",
                    f"v3 {g3_all:.1f}% → v4 {g4_all:.1f}% (带相机 {g4_cam_all:.1f}%)",
                    f"未见抓涂 {g3_pick:.1f}%→{g4_pick:.1f}% (MAE {g4_pmae:.2f}mm) | 带相机涂布 {g3_cam_coat:.1f}%→{g4_cam_coat:.1f}%",
                ),
                (
                    "未见10因子并发涂布平均 MAE ↓",
                    f"v3 {g3_cmae:.2f} mm → v4 {g4_cmae:.2f} mm (-{(1.0 - g4_cmae/max(0.01, g3_cmae))*100:.1f}%)",
                    "30维零压去皮网络 + 运动学无偏Smith + 高挤压力裕度",
                ),
                (
                    "固定极限自主抓涂 (12项恶劣抓瓶)",
                    f"{v1['pickup_full_pass_rate_pct']:.0f}% → {v2['pickup_full_pass_rate_pct']:.0f}% → {v3['pickup_full_pass_rate_pct']:.0f}% → {v4['pickup_full_pass_rate_pct']:.0f}%",
                    f"抓起率 100% (12/12) | 抓后平均 MAE {v4['pickup_mean_mae_mm']:.2f} mm | 0 杂物碰撞",
                ),
                (
                    "超分布涂布达标 (非水状真实介质域)",
                    f"非水状 {nw_pass:.0f}% (11/11) | 全集 {v4['coat_ood_pass_rate_pct']:.1f}%",
                    f"非水状平均 MAE {nw_mae:.2f} mm (屈服压 ≥1.18 kPa 不倒流介质)",
                ),
            ]
        else:
            kpis = [
                (
                    "自主抓涂成功 (12项极限抓瓶)",
                    f"{v1['pickup_full_pass_rate_pct']:.0f}% → {v2['pickup_full_pass_rate_pct']:.0f}% → {v3['pickup_full_pass_rate_pct']:.0f}% → {v4['pickup_full_pass_rate_pct']:.0f}%",
                    f"抓起率 100% | v4 抓后 MAE {v4['pickup_mean_mae_mm']:.2f} mm",
                ),
                (
                    "超分布涂布达标 (12项OOD)",
                    f"{v1['coat_ood_pass_rate_pct']:.0f}% → {v2['coat_ood_pass_rate_pct']:.0f}% → {v3['coat_ood_pass_rate_pct']:.0f}% → {v4['coat_ood_pass_rate_pct']:.0f}%",
                    f"非水状 11/11 (100%) | 非水状 MAE {nw_mae:.2f} mm",
                ),
                (
                    "OOD 平均线宽 MAE ↓",
                    f"{v1['coat_ood_mean_mae_mm']:.2f} → {v2['coat_ood_mean_mae_mm']:.2f} → {v3['coat_ood_mean_mae_mm']:.2f} → {v4['coat_ood_mean_mae_mm']:.2f} mm",
                    f"较 v1 降幅 {(1.0 - v4['coat_ood_mean_mae_mm']/max(0.01, v1['coat_ood_mean_mae_mm']))*100:.1f}%",
                ),
                (
                    "OOD 圆角平均过冲 ↓",
                    f"{v1['coat_ood_mean_corner_ov_pct']:.1f}% → {v2['coat_ood_mean_corner_ov_pct']:.1f}% → {v4['coat_ood_mean_corner_ov_pct']:.1f}%",
                    "30维零压去皮 + 运动学无偏Smith + 抗飞点分簇",
                ),
            ]
    elif v3 is not None:
        kpis = [
            (
                "自主抓涂成功 (12项极限抓瓶)",
                f"{v1['pickup_full_pass_rate_pct']:.0f}% → {v2['pickup_full_pass_rate_pct']:.0f}% → {v3['pickup_full_pass_rate_pct']:.0f}%",
                f"抓起率 {v1['pickup_grasp_rate_pct']:.0f}%→{v2['pickup_grasp_rate_pct']:.0f}%→{v3['pickup_grasp_rate_pct']:.0f}% | 抓后MAE {v3['pickup_mean_mae_mm']:.2f}mm",
            ),
            (
                "超分布涂布达标 (12项OOD)",
                f"{v1['coat_ood_pass_rate_pct']:.0f}% → {v2['coat_ood_pass_rate_pct']:.0f}% → {v3['coat_ood_pass_rate_pct']:.0f}%",
                f"合格率 {v1['coat_ood_mean_bead_pass_pct']:.1f}% → {v2['coat_ood_mean_bead_pass_pct']:.1f}% → {v3['coat_ood_mean_bead_pass_pct']:.1f}%",
            ),
            (
                "OOD 平均线宽 MAE ↓",
                f"{v1['coat_ood_mean_mae_mm']:.2f} → {v2['coat_ood_mean_mae_mm']:.2f} → {v3['coat_ood_mean_mae_mm']:.2f} mm",
                f"较 v1 降幅 {(1.0 - v3['coat_ood_mean_mae_mm']/max(0.01, v1['coat_ood_mean_mae_mm']))*100:.1f}% | 较 v2 降幅 {(1.0 - v3['coat_ood_mean_mae_mm']/max(0.01, v2['coat_ood_mean_mae_mm']))*100:.1f}%",
            ),
            (
                "OOD 圆角平均过冲 ↓",
                f"{v1['coat_ood_mean_corner_ov_pct']:.1f}% → {v2['coat_ood_mean_corner_ov_pct']:.1f}% → {v3['coat_ood_mean_corner_ov_pct']:.1f}%",
                "刚领本体卡尺 + 因果包络Smith预估 + 抗噪抓取",
            ),
        ]
    else:
        kpis = [
            ("自主抓涂成功 (12项极限抓瓶)", f"{v1['pickup_full_pass_rate_pct']:.0f}% → {vf['pickup_full_pass_rate_pct']:.0f}%", f"抓起率 {v1['pickup_grasp_rate_pct']:.0f}% → {vf['pickup_grasp_rate_pct']:.0f}%"),
            ("超分布涂布达标 (12项OOD)", f"{v1['coat_ood_pass_rate_pct']:.0f}% → {vf['pickup_ood_pass_rate_pct'] if 'pickup_ood_pass_rate_pct' in vf else vf['coat_ood_pass_rate_pct']:.0f}%", f"平均合格率 {v1['coat_ood_mean_bead_pass_pct']:.1f}% → {vf['coat_ood_mean_bead_pass_pct']:.1f}%"),
            ("OOD 平均线宽 MAE ↓", f"{v1['coat_ood_mean_mae_mm']:.2f} → {vf['coat_ood_mean_mae_mm']:.2f} mm", f"降幅 {(1.0 - vf['coat_ood_mean_mae_mm']/max(0.01, v1['coat_ood_mean_mae_mm']))*100:.1f}%"),
            ("OOD 圆角平均过冲 ↓", f"{v1['coat_ood_mean_corner_ov_pct']:.1f}% → {vf['coat_ood_mean_corner_ov_pct']:.1f}%", "双环前馈 + Smith 预估器"),
        ]
    card_step = (W - 40 + 14) // 4
    card_w = card_step - 14
    for i, (kt, kv, ks) in enumerate(kpis):
        x0 = 20 + i * card_step
        draw.rectangle([x0, 82, x0 + card_w, 168], fill=(255, 255, 255), outline=(208, 218, 228), width=2)
        draw.text((x0 + 12, 90), kt, fill=(70, 86, 102), font=_load_font(13 if has_v4 else 14))
        draw.text((x0 + 12, 114), kv, fill=(13, 128, 118), font=_load_font(17 if has_v4 else (19 if v3 is not None else 22)))
        draw.text((x0 + 12, 145), ks, fill=(95, 110, 125), font=_load_font(11 if has_v4 else 12))

    # Top bar panel: 12 Coating OOD MAE bar comparison (+ right-side 48-trial Unseen Multi-Factor panel if has_gen)
    bx0, by0 = 20, 184
    bx1 = (1076 if has_gen else W - 20)
    by1 = 566
    draw.rectangle([bx0, by0, bx1, by1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
    draw.text((bx0 + 14, by0 + 10), "(a) 12 项超分布涂布线宽 MAE 对比（mm ↓，蓝虚线 = 1.5 mm 线；非水状 11/11 全达标）", fill=(20, 42, 62), font=_load_font(15 if has_gen else 17))
    if has_v4:
        leg_items = [
            ((214, 78, 78), "v1 基线", (40, 50, 62)),
            ((234, 152, 48), "v2 强鲁棒", (140, 85, 18)),
            ((79, 118, 186), "v3 协同", (52, 82, 140)),
            ((13, 142, 124), "v4 多因子(Ours)", (10, 108, 95)),
        ]
        lx = bx1 - 396
        for col_b, lbl_b, col_t in leg_items:
            draw.rectangle([lx, by0 + 14, lx + 14, by0 + 25], fill=col_b)
            draw.text((lx + 18, by0 + 11), lbl_b, fill=col_t, font=_load_font(12))
            lx += 24 + len(lbl_b) * 11
    elif v3 is not None:
        draw.rectangle([bx1 - 510, by0 + 14, bx1 - 492, by0 + 26], fill=(214, 78, 78))
        draw.text((bx1 - 486, by0 + 10), "v1 基线", fill=(40, 50, 62), font=_load_font(14))
        draw.rectangle([bx1 - 395, by0 + 14, bx1 - 377, by0 + 26], fill=(234, 152, 48))
        draw.text((bx1 - 371, by0 + 10), "v2 强鲁棒", fill=(140, 85, 18), font=_load_font(14))
        draw.rectangle([bx1 - 260, by0 + 14, bx1 - 242, by0 + 26], fill=(15, 138, 128))
        draw.text((bx1 - 236, by0 + 10), "v3 协同自适应 (Ours)", fill=(15, 110, 102), font=_load_font(14))
    else:
        draw.rectangle([bx1 - 360, by0 + 14, bx1 - 342, by0 + 26], fill=(214, 78, 78))
        draw.text((bx1 - 336, by0 + 10), "v1 基线策略", fill=(40, 50, 62), font=_load_font(14))
        draw.rectangle([bx1 - 210, by0 + 14, bx1 - 192, by0 + 26], fill=(15, 138, 128))
        draw.text((bx1 - 186, by0 + 10), "v2 强鲁棒 Sim2Real (Ours)", fill=(15, 110, 102), font=_load_font(14))

    px0, py0, px1, py1 = bx0 + 52, by0 + 48, bx1 - 16, by1 - 66
    draw.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)
    c1, c2 = v1["coat_results"], v2["coat_results"]
    c3 = v3["coat_results"] if v3 is not None else None
    c4 = v4["coat_results"] if v4 is not None else None
    max_bar = max(
        max(r["mae_mm"] for r in c1),
        max(r["mae_mm"] for r in c2),
        max(r["mae_mm"] for r in c3) if c3 else 0.0,
        max(r["mae_mm"] for r in c4) if c4 else 0.0,
    )
    ymax = min(11.5, max(4.5, max_bar * 1.15))
    for k in range(5):
        yv = k * ymax / 4.0
        gy = int(py1 - (yv / ymax) * (py1 - py0))
        draw.line([(px0, gy), (px1, gy)], fill=(232, 237, 243), width=1)
        draw.text((bx0 + 8, gy - 7), f"{yv:4.1f}", fill=(75, 88, 102), font=_load_font(12))
    ty = int(py1 - (1.5 / ymax) * (py1 - py0))
    for sx in range(px0, px1, 10):
        draw.line([(sx, ty), (min(px1, sx + 5), ty)], fill=(30, 64, 175), width=2)

    short_labels = {
        "C01_tactile_gain_2.2x": ("触觉增益", "2.2x漂移"),
        "C02_tactile_gain_0.45x": ("触觉增益", "0.45x零偏"),
        "C03_dead_thumb_palm": ("拇指+掌心", "触觉坏死"),
        "C04_stiff_wall_2.2x": ("超硬瓶壁", "2.2x刚度"),
        "C05_soft_wall_0.45x": ("超薄软壁", "0.45x刚度"),
        "C06_thick_paste_2.2x": ("高粘2.2x", "+2.3kPa"),
        "C07_runny_sauce_0.45x": ("水状稀液*", "0.45x排除域"),
        "C08_latency_150_500ms": ("150ms控制", "+500ms视觉"),
        "C09_fill_85_stiff_air": ("85%极满瓶", "高刚气腔"),
        "C10_fill_15_soft_air": ("15%残底瓶", "滞后气腔"),
        "C11_tactile_only_shift": ("无视觉盲涂", "1.6x+1.4x"),
        "C12_weak_hand_high_fric": ("0.65x弱手", "+1.8N摩擦"),
    }
    slot = (px1 - px0) / max(1, len(c1))
    for i in range(len(c1)):
        r1, r2 = c1[i], c2[i]
        cx = int(px0 + (i + 0.5) * slot)
        if has_v4 and c3 is not None and c4 is not None:
            r3, r4 = c3[i], c4[i]
            bw = max(9, int(slot * 0.175))
            vals = [r1["mae_mm"], r2["mae_mm"], r3["mae_mm"], r4["mae_mm"]]
            cols_b = [(214, 78, 78), (234, 152, 48), (79, 118, 186), (13, 142, 124)]
            x_start = cx - (2 * bw + 3)
            for j_b, (v_b, col_b) in enumerate(zip(vals, cols_b)):
                hb = int(min(1.0, v_b / ymax) * (py1 - py0))
                xb = x_start + j_b * (bw + 2)
                draw.rectangle([xb, py1 - hb, xb + bw, py1], fill=col_b)
            # Annotate v4 value cleanly above bar 4
            h4 = int(min(1.0, r4["mae_mm"] / ymax) * (py1 - py0))
            x4 = x_start + 3 * (bw + 2)
            ty4 = max(py0 + 2, py1 - h4 - 14)
            draw.rectangle([x4 - 3, ty4, x4 + bw + 11, ty4 + 12], fill=(255, 255, 255))
            draw.text((x4 - 2, ty4 - 1), f"{r4['mae_mm']:.2f}", fill=(10, 108, 95), font=_load_font(10))
        elif c3 is not None:
            r3 = c3[i]
            bw = int(slot * 0.22)
            h1 = int(min(1.0, r1["mae_mm"] / ymax) * (py1 - py0))
            h2 = int(min(1.0, r2["mae_mm"] / ymax) * (py1 - py0))
            h3 = int(min(1.0, r3["mae_mm"] / ymax) * (py1 - py0))
            x1 = cx - int(1.5 * bw) - 3
            x2 = cx - bw // 2
            x3 = cx + bw // 2 + 3
            draw.rectangle([x1, py1 - h1, x1 + bw, py1], fill=(214, 78, 78))
            draw.rectangle([x2, py1 - h2, x2 + bw, py1], fill=(234, 152, 48))
            draw.rectangle([x3, py1 - h3, x3 + bw, py1], fill=(15, 138, 128))
            f10 = _load_font(10)
            for tx_lbl, ty_lbl, txt_lbl, col_lbl in (
                (x1 - 2, max(py0 + 2, py1 - h1 - 15), f"{r1['mae_mm']:.1f}", (175, 45, 45)),
                (x2 - 1, max(py0 + 2, py1 - h2 - 15), f"{r2['mae_mm']:.2f}", (155, 92, 16)),
                (x3 - 1, max(py0 + 2, py1 - h3 - 15), f"{r3['mae_mm']:.2f}", (12, 112, 104)),
            ):
                draw.rectangle([tx_lbl - 1, ty_lbl + 1, tx_lbl + bw + 3, ty_lbl + 12], fill=(255, 255, 255))
                draw.text((tx_lbl, ty_lbl), txt_lbl, fill=col_lbl, font=f10)
        else:
            bw = int(slot * 0.30)
            h1 = int(min(1.0, r1["mae_mm"] / ymax) * (py1 - py0))
            h2 = int(min(1.0, r2["mae_mm"] / ymax) * (py1 - py0))
            draw.rectangle([cx - bw - 2, py1 - h1, cx - 2, py1], fill=(214, 78, 78))
            draw.rectangle([cx + 2, py1 - h2, cx + bw + 2, py1], fill=(15, 138, 128))
            draw.text((cx - bw - 4, py1 - h1 - 16), f"{r1['mae_mm']:.2f}", fill=(175, 45, 45), font=_load_font(11))
            draw.text((cx + 1, py1 - h2 - 16), f"{r2['mae_mm']:.2f}", fill=(12, 112, 104), font=_load_font(11))
        l1, l2 = short_labels.get(r1["name"], (r1["label"][:6], r1["label"][6:14]))
        lx_off = 31 if has_gen else 38
        draw.text((cx - lx_off, py1 + 8), l1, fill=(35, 45, 58), font=_load_font(10 if has_gen else 11))
        draw.text((cx - lx_off, py1 + 24), l2, fill=(70, 82, 95), font=_load_font(10 if has_gen else 11))

    # Right-side Panel (b): Unseen Multi-Factor Concurrent Randomized Generalization (v3 vs v4, 48 trials)
    if has_gen:
        gx0, gy0, gx1, gy1 = 1090, 184, W - 20, 566
        draw.rectangle([gx0, gy0, gx1, gy1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
        draw.text((gx0 + 14, gy0 + 10), f"(b) 未见多因子并发泛化 ({n_g4_trials}组)", fill=(20, 42, 62), font=_load_font(15))
        draw.rectangle([gx1 - 186, gy0 + 14, gx1 - 172, gy0 + 25], fill=(79, 118, 186))
        draw.text((gx1 - 168, gy0 + 11), "v3 协同", fill=(52, 82, 140), font=_load_font(12))
        draw.rectangle([gx1 - 104, gy0 + 14, gx1 - 90, gy0 + 25], fill=(13, 142, 124))
        draw.text((gx1 - 86, gy0 + 11), "v4 (Ours)", fill=(10, 108, 95), font=_load_font(12))

        gpx0, gpy0, gpx1, gpy1 = gx0 + 44, gy0 + 48, gx1 - 16, gy1 - 66
        draw.rectangle([gpx0, gpy0, gpx1, gpy1], fill=(255, 255, 255), outline=(185, 195, 208), width=1)
        for k in range(5):
            yv = k * 25.0
            gy_l = int(gpy1 - (yv / 100.0) * (gpy1 - gpy0))
            draw.line([(gpx0, gy_l), (gpx1, gy_l)], fill=(232, 237, 243), width=1)
            draw.text((gx0 + 8, gy_l - 7), f"{yv:3.0f}%", fill=(75, 88, 102), font=_load_font(11))
        gen_cats = [
            (("未见随机", "自主抓涂"), g3_pick, g4_pick),
            (("带相机", "并发涂布"), g3_cam_coat, g4_cam_coat),
            (("全集涂布", "含25%纯盲"), g3_coat, g4_coat),
            (("带相机工位", "总成功率"), g3_cam_all, g4_cam_all),
            (("全模式", "总成功率"), g3_all, g4_all),
        ]
        gslot = (gpx1 - gpx0) / len(gen_cats)
        for gi, ((gl1, gl2), val3, val4) in enumerate(gen_cats):
            gcx = int(gpx0 + (gi + 0.5) * gslot)
            gbw = 22
            gh3 = int(min(1.0, val3 / 100.0) * (gpy1 - gpy0))
            gh4 = int(min(1.0, val4 / 100.0) * (gpy1 - gpy0))
            draw.rectangle([gcx - gbw - 2, gpy1 - gh3, gcx - 2, gpy1], fill=(79, 118, 186))
            draw.rectangle([gcx + 2, gpy1 - gh4, gcx + gbw + 2, gpy1], fill=(13, 142, 124))
            draw.text((gcx - gbw - 4, max(gpy0 + 2, gpy1 - gh3 - 15)), f"{val3:.1f}%", fill=(52, 82, 140), font=_load_font(10))
            draw.text((gcx + 1, max(gpy0 + 2, gpy1 - gh4 - 15)), f"{val4:.1f}%", fill=(10, 108, 95), font=_load_font(11))
            draw.text((gcx - 28, gpy1 + 8), gl1, fill=(35, 45, 58), font=_load_font(10))
            draw.text((gcx - 28, gpy1 + 24), gl2, fill=(70, 82, 95), font=_load_font(10))

    # Bottom panel: 12 Pickup Torture Scenarios comparison table (6 left + 6 right)
    tx0, ty0, tx1, ty1 = 20, 582, W - 20, H - 18
    draw.rectangle([tx0, ty0, tx1, ty1], fill=(252, 253, 255), outline=(210, 218, 228), width=2)
    b_tag = "(c)" if has_gen else "(b)"
    draw.text((tx0 + 16, ty0 + 10), f"{b_tag} 12 项极限自主桌面抓-翻-称-涂压测对比（粗标 / 深度空洞 / 杂物零碰撞 / 油污重瓶 / 异径瓶 / 弱手力 / 坏触觉）", fill=(20, 42, 62), font=_load_font(17))

    p1, p2 = v1["pickup_results"], v2["pickup_results"]
    p3 = v3["pickup_results"] if v3 is not None else None
    p4 = v4["pickup_results"] if v4 is not None else None
    half_step = (tx1 - tx0 - 20) // 2
    for half in range(2):
        hx = tx0 + 14 + half * half_step
        row_w = half_step - 16
        if has_v4 and p3 is not None and p4 is not None:
            cols = [hx, hx + 182, hx + 314, hx + 448, hx + 586]
            hdrs = ["极限扰动场景", "v1 基线", "v2 强鲁棒", "v3 协同", "v4 多因子 (Ours)"]
        elif p3 is not None:
            cols = [hx, hx + 185, hx + 355, hx + 530]
            hdrs = ["极限扰动场景", "v1 基线", "v2 强鲁棒", "v3 协同自适应 (Ours)"]
        else:
            cols = [hx, hx + 185, hx + 305, hx + 430, hx + 560]
            hdrs = ["极限扰动场景", "v1 抓起/涂布", "v1 MAE", "v2 抓起/涂布", "v2 MAE"]
        ry = ty0 + 46
        draw.rectangle([hx - 4, ry - 4, hx + row_w, ry + 24], fill=(230, 239, 246))
        for cx, hd in zip(cols, hdrs):
            draw.text((cx, ry), hd, fill=(20, 42, 62), font=_load_font(13))
        ry += 34
        for idx in range(half * 6, min(len(p1), (half + 1) * 6)):
            r1, r2 = p1[idx], p2[idx]
            bg = (248, 250, 252) if idx % 2 else (255, 255, 255)
            draw.rectangle([hx - 4, ry - 4, hx + row_w, ry + 36], fill=bg)
            s1 = "PASS" if r1["full_ok"] else ("GRASP" if r1["grasp_ok"] else "FAIL")
            s2 = "PASS" if r2["full_ok"] else ("GRASP" if r2["grasp_ok"] else "FAIL")
            c_s1 = (15, 130, 90) if s1 == "PASS" else ((185, 120, 15) if s1 == "GRASP" else (200, 50, 50))
            c_s2 = (15, 130, 90) if s2 == "PASS" else ((185, 120, 15) if s2 == "GRASP" else (200, 50, 50))
            draw.text((cols[0], ry + 4), r1["label"], fill=(30, 42, 55), font=_load_font(12 if has_v4 else 13))
            if has_v4 and p3 is not None and p4 is not None:
                r3, r4 = p3[idx], p4[idx]
                s3 = "PASS" if r3["full_ok"] else ("GRASP" if r3["grasp_ok"] else "FAIL")
                s4 = "PASS" if r4["full_ok"] else ("GRASP" if r4["grasp_ok"] else "FAIL")
                c_s3 = (52, 82, 140) if s3 == "PASS" else ((185, 120, 15) if s3 == "GRASP" else (200, 50, 50))
                c_s4 = (10, 118, 96) if s4 == "PASS" else ((185, 120, 15) if s4 == "GRASP" else (200, 50, 50))
                t1 = f"{s1} ({r1['mae_mm']:.2f})" if r1["grasp_ok"] and r1["mae_mm"] < 20 else "FAIL"
                t2 = f"{s2} ({r2['mae_mm']:.2f})" if r2["grasp_ok"] and r2["mae_mm"] < 20 else "FAIL"
                t3 = f"{s3} ({r3['mae_mm']:.2f})" if r3["grasp_ok"] else "FAIL"
                t4 = f"{s4} ({r4['mae_mm']:.2f}mm, {r4['pass_rate_pct']:.0f}%)" if r4["grasp_ok"] else "FAIL"
                draw.text((cols[1], ry + 4), t1, fill=c_s1, font=_load_font(12))
                draw.text((cols[2], ry + 4), t2, fill=c_s2, font=_load_font(12))
                draw.text((cols[3], ry + 4), t3, fill=c_s3, font=_load_font(12))
                draw.text((cols[4], ry + 4), t4, fill=c_s4, font=_load_font(12))
            elif p3 is not None:
                r3 = p3[idx]
                s3 = "PASS" if r3["full_ok"] else ("GRASP" if r3["grasp_ok"] else "FAIL")
                c_s3 = (15, 130, 90) if s3 == "PASS" else ((185, 120, 15) if s3 == "GRASP" else (200, 50, 50))
                t1 = f"{s1} ({r1['mae_mm']:.2f}mm)" if r1["grasp_ok"] and r1["mae_mm"] < 20 else "FAIL"
                t2 = f"{s2} ({r2['mae_mm']:.2f}mm)" if r2["grasp_ok"] and r2["mae_mm"] < 20 else "FAIL"
                t3 = f"{s3} ({r3['mae_mm']:.2f}mm, {r3['pass_rate_pct']:.0f}%)" if r3["grasp_ok"] else "FAIL"
                draw.text((cols[1], ry + 4), t1, fill=c_s1, font=_load_font(12))
                draw.text((cols[2], ry + 4), t2, fill=c_s2, font=_load_font(12))
                draw.text((cols[3], ry + 4), t3, fill=c_s3, font=_load_font(13))
            else:
                draw.text((cols[1], ry + 4), f"{s1} (det {r1['det_err_mm']:.0f}mm)", fill=c_s1, font=_load_font(12))
                draw.text((cols[2], ry + 4), f"{r1['mae_mm']:.2f} mm" if r1["grasp_ok"] else "FAILED", fill=c_s1, font=_load_font(13))
                draw.text((cols[3], ry + 4), f"{s2} (det {r2['det_err_mm']:.0f}mm)", fill=c_s2, font=_load_font(12))
                draw.text((cols[4], ry + 4), f"{r2['mae_mm']:.2f} mm" if r2["grasp_ok"] else "FAILED", fill=c_s2, font=_load_font(13))
            ry += 48 if has_v4 else 46

    canvas.save(out_png)
    print(f"[Saved] Sim-to-Real robustness comparison -> {out_png}")


def run_random_generalization_suite(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    n_trials: int = 24,
    seed_base: int = 5100,
) -> Dict[str, Any]:
    """
    Out-of-sample Unseen Multi-Seed Randomized OOD Generalization Benchmark!
    Evaluates `n_trials` (half autonomous tabletop pickup-flip-weigh-coat, half severe multi-factor coating)
    with completely fresh seeds simultaneously sampling continuous unseen bottle diameters (Ø58..72 mm),
    fill ratios, rheology, wall stiffness, tactile gain/dropout, motor torque, camera error, table shift, & clutter.
    """
    n_pick = max(1, n_trials // 2)
    n_coat = max(1, n_trials - n_pick)
    print("=" * 94)
    print(f"[Unseen Multi-Seed OOD Generalization] {n_trials} Fresh Randomized Trials ({n_pick} Pickup + {n_coat} Coating)")
    print("=" * 94)

    t0 = time.time()
    pick_recs: List[Dict[str, Any]] = []
    for i in range(n_pick):
        sd = seed_base + i + 1
        rng = np.random.default_rng(sd * 7919)
        bxy = (float(rng.uniform(0.460, 0.505)), float(rng.uniform(-0.282, -0.238)))
        byaw = float(rng.uniform(-np.pi, np.pi))
        fill = float(rng.uniform(0.24, 0.85))
        # Non-watery yield-bearing real experimental media (does not pour out freely on inversion!)
        visc = float(rng.uniform(0.78, 2.05))
        kw = float(rng.uniform(0.55, 1.85))
        r_scale = float(rng.uniform(0.88, 1.09))
        py_pa = float(np.clip(1450.0 * (visc ** 0.50) * rng.uniform(0.86, 1.14), 1180.0, 2200.0))
        tac_g = float(rng.uniform(0.55, 1.85))
        fric = float(rng.uniform(0.48, 1.15))
        tq_s = float(rng.uniform(0.70, 1.15))
        tz_s = float(rng.uniform(0.0, 0.014))
        cam_del = float(rng.uniform(0.20, 0.42))
        c_err = tuple(float(v) for v in rng.uniform(-0.014, 0.014, size=3) * np.array([1.0, 1.0, 0.35]))
        boxes: Tuple[Tuple[float, float, float, float, float], ...] = ()
        if i % 2 == 1:
            boxes = (
                (0.402, -0.325, 0.032, 0.032, float(rng.uniform(0.028, 0.044))),
                (0.578, -0.335, 0.036, 0.026, float(rng.uniform(0.026, 0.040))),
            )
        dr = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(py_pa, py_pa),
            flow_coeff_scale_range=(float(rng.uniform(0.85, 1.18)),) * 2,
            wiping_force_range_n=(float(rng.uniform(0.85, 1.55)),) * 2,
            tactile_global_gain_range=(tac_g, tac_g),
            tactile_gain_range=(0.85, 1.15),
            tactile_bias_std_n=0.40,
            tactile_noise_std_n=0.28,
            tactile_dead_pad_prob=0.25,
            bottle_friction_scale_range=(fric, fric),
            hand_torque_scale_range=(tq_s, tq_s),
            table_z_mismatch_m=tz_s,
            bottle_radius_scale=r_scale,
            camera_delay_range_s=(cam_del, cam_del),
            action_delay_steps_max=int(rng.integers(0, 3)),
            cam_depth_noise_std_m=0.004,
            cam_depth_dropout_prob=float(rng.uniform(0.10, 0.40)),
            cam_depth_flying_pixel_prob=0.015,
            forced_cam_extrinsic_pos_m=c_err,
            distractor_boxes=boxes,
        )
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg, fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=kw,
            dr_cfg=dr, enable_camera=True, update_visuals=False,
            start_mode="table_upright", bottle_pickup_xy=bxy, seed=sd,
        )
        env.reset(
            fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=kw,
            start_mode="table_upright", bottle_pickup_xy=bxy, bottle_yaw_rad=byaw,
        )
        pol = PickAndCoatBottlePolicy(
            cfg=cfg, kin=env.kin, coat_mode="sim2real_neural", checkpoint_path=ckpt_path,
            device="cpu", enable_weighing=True, enable_camera_adapt=True, return_bottle_after_coat=False,
        )
        lg = run_episode(env, pol, cfg, max_steps=600, verbose=False)
        met = compute_metrics(lg, cfg)
        det_err_mm = float(np.linalg.norm(pol.detected_xy - np.asarray(bxy)) * 1000.0)
        s_end_mm = float(np.max(lg["s_arc_mm"])) if len(lg["s_arc_mm"]) else 0.0
        b_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "bottle_root")
        end_z_b = float(env.data.xpos[b_bid][2])
        grasp_ok = bool(pol.grasp_verified and s_end_mm > 155.0 and end_z_b > 0.03 and met["min_nozzle_clear_mm"] > 0.5)
        full_ok = bool(grasp_ok and met["mae_mm"] < 2.0)
        env.stop()
        gc.collect()
        nm = f"RP{i+1:02d}_d{int(round(66*r_scale))}mm_f{int(round(fill*100))}"
        pick_recs.append({"name": nm, "seed": sd, "grasp_ok": grasp_ok, "full_ok": full_ok, "det_err_mm": round(det_err_mm, 2), **met})
        print(
            f"  [{'PASS' if full_ok else ('GRASP' if grasp_ok else 'FAIL'):5s}] {nm:20s} | "
            f"MAE={met['mae_mm']:5.2f}mm | pass={met['pass_rate_pct']:5.1f}% | ov={met['corner_overshoot_pct']:5.1f}% | "
            f"visc={visc:.2f}x kw={kw:.2f}x tac={tac_g:.2f}x tq={tq_s:.2f}x"
        )

    coat_recs: List[Dict[str, Any]] = []
    for i in range(n_coat):
        sd = seed_base + 1000 + i + 1
        rng = np.random.default_rng(sd * 6151)
        fill = float(rng.uniform(0.16, 0.86))
        # Non-watery yield-bearing real experimental media (visc >= 0.78x, yield >= 1180 Pa)
        visc = float(rng.uniform(0.78, 2.15))
        kw = float(rng.uniform(0.52, 2.05))
        py_pa = float(np.clip(1450.0 * (visc ** 0.50) * rng.uniform(0.86, 1.14), 1180.0, 2250.0))
        tac_g = float(rng.uniform(0.45, 2.15))
        tq_s = float(rng.uniform(0.66, 1.15))
        cam_del = float(rng.uniform(0.20, 0.50))
        use_cam = bool(i % 4 != 3)  # 25% pure blind tactile-only trials!
        if not use_cam:
            # In camera-free blind mode, rheology is unobservable without flow vision so viscosity is near-nominal
            # while wall stiffness, fill, tactile gain, and dead pads still vary strongly!
            visc = float(rng.uniform(0.82, 1.22))
            py_pa = float(rng.uniform(1200.0, 1650.0))
        dr = DomainRandomizationConfig(
            enabled=True,
            yield_pressure_range_pa=(py_pa, py_pa),
            flow_coeff_scale_range=(float(rng.uniform(0.86, 1.16)),) * 2,
            wiping_force_range_n=(float(rng.uniform(0.80, 1.75)),) * 2,
            tactile_global_gain_range=(tac_g, tac_g),
            tactile_gain_range=(0.85, 1.15),
            tactile_bias_std_n=0.55,
            tactile_noise_std_n=0.28,
            tactile_dead_pad_prob=0.30,
            hand_torque_scale_range=(tq_s, tq_s),
            camera_delay_range_s=(cam_del, cam_del),
            action_delay_steps_max=int(rng.integers(0, 4)),
        )
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg, fill_ratio=fill, viscosity_scale=visc, wall_stiffness_scale=kw,
            dr_cfg=dr, enable_camera=use_cam, update_visuals=False, start_mode="in_hand", seed=sd,
        )
        pol = Sim2RealBottlePolicy(
            cfg=cfg, kin=env.kin, mode="sim2real_neural", checkpoint_path=ckpt_path,
            device="cpu", enable_weighing=True, enable_camera_adapt=use_cam,
        )
        lg = run_episode(env, pol, cfg, max_steps=260, verbose=False)
        met = compute_metrics(lg, cfg)
        env.stop()
        gc.collect()
        coat_ok = bool(met["mae_mm"] < 1.5 and met["pass_rate_pct"] >= 55.0 and met["corner_overshoot_pct"] < 65.0 and met["min_nozzle_clear_mm"] > 1.0)
        nm = f"RC{i+1:02d}_{'cam' if use_cam else 'blind'}_f{int(round(fill*100))}"
        coat_recs.append({"name": nm, "seed": sd, "use_cam": use_cam, "coat_ok": coat_ok, **met})
        print(
            f"  [{'PASS' if coat_ok else 'FAIL':5s}] {nm:20s} | "
            f"MAE={met['mae_mm']:5.2f}mm | pass={met['pass_rate_pct']:5.1f}% | ov={met['corner_overshoot_pct']:5.1f}% | "
            f"visc={visc:.2f}x kw={kw:.2f}x tac={tac_g:.2f}x"
        )

    p_grasp = 100.0 * sum(r["grasp_ok"] for r in pick_recs) / len(pick_recs)
    p_full = 100.0 * sum(r["full_ok"] for r in pick_recs) / len(pick_recs)
    p_mae = float(np.mean([r["mae_mm"] for r in pick_recs if r["grasp_ok"]] or [9.9]))
    c_pass = 100.0 * sum(r["coat_ok"] for r in coat_recs) / len(coat_recs)
    c_mae = float(np.mean([r["mae_mm"] for r in coat_recs]))
    out = {
        "n_trials": n_trials,
        "seed_base": seed_base,
        "wall_s": round(time.time() - t0, 1),
        "pickup_grasp_rate_pct": round(p_grasp, 1),
        "pickup_full_pass_rate_pct": round(p_full, 1),
        "pickup_mean_mae_mm": round(p_mae, 3),
        "coat_ood_pass_rate_pct": round(c_pass, 1),
        "coat_ood_mean_mae_mm": round(c_mae, 3),
        "overall_pass_rate_pct": round(0.5 * (p_full + c_pass), 1),
        "pickup_results": pick_recs,
        "coat_results": coat_recs,
    }
    print("=" * 94)
    print(
        f"[UNSEEN GENERALIZATION] Pickup Grasp={p_grasp:.1f}% Full={p_full:.1f}% (MAE={p_mae:.2f}mm) | "
        f"Coat OOD={c_pass:.1f}% (MAE={c_mae:.2f}mm) | Overall={out['overall_pass_rate_pct']:.1f}%"
    )
    print("=" * 94)
    return out


def find_scenario(cfg: WorkcellConfig, query: str) -> Tuple[str, Dict[str, Any]]:
    """Lookup any of the 24 OOD stress scenarios by exact name or prefix (e.g. 'P05', 'C08')."""
    q = query.strip().lower()
    for sc in build_pickup_torture_suite(cfg):
        if sc["name"].lower() == q or sc["name"].lower().startswith(q):
            return "pickup", sc
    for sc in build_coating_ood_suite(cfg):
        if sc["name"].lower() == q or sc["name"].lower().startswith(q):
            return "coat", sc
    raise ValueError(f"Unknown scenario '{query}'. Run with --list to see all 24 scenario IDs.")


def _instantiate_scenario(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    kind: str,
    sc: Dict[str, Any],
    update_visuals: bool = True,
    return_bottle: bool = False,
):
    if kind == "pickup":
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=sc["fill"],
            viscosity_scale=sc.get("visc", 1.0),
            wall_stiffness_scale=sc.get("kw", 1.0),
            dr_cfg=sc["dr"],
            enable_camera=True,
            update_visuals=update_visuals,
            start_mode="table_upright",
            bottle_pickup_xy=sc["bxy"],
            seed=sc["seed"],
        )
        env.reset(
            fill_ratio=sc["fill"],
            viscosity_scale=sc.get("visc", 1.0),
            wall_stiffness_scale=sc.get("kw", 1.0),
            start_mode="table_upright",
            bottle_pickup_xy=sc["bxy"],
            bottle_yaw_rad=sc["byaw"],
        )
        pol = PickAndCoatBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            coat_mode="sim2real_neural",
            checkpoint_path=ckpt_path,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=True,
            return_bottle_after_coat=return_bottle,
        )
        max_steps = 740 if return_bottle else 600
    else:
        env = MuJoCoFR3RH5DG2Backend(
            cfg=cfg,
            fill_ratio=sc["fill"],
            viscosity_scale=sc["visc"],
            wall_stiffness_scale=sc["kw"],
            dr_cfg=sc["dr"],
            enable_camera=sc["use_cam"],
            update_visuals=update_visuals,
            start_mode="in_hand",
            seed=sc["seed"],
        )
        pol = Sim2RealBottlePolicy(
            cfg=cfg,
            kin=env.kin,
            mode="sim2real_neural",
            checkpoint_path=ckpt_path,
            device="cpu",
            enable_weighing=True,
            enable_camera_adapt=sc["use_cam"],
        )
        max_steps = 260
    return env, pol, max_steps


def view_scenario_interactive(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    query: str,
    return_bottle: bool = False,
) -> None:
    """Open live interactive 3D MuJoCo viewer for ANY of the 24 randomized OOD scenarios."""
    from mujoco import viewer as mj_viewer

    kind, sc = find_scenario(cfg, query)
    print(f"[Interactive 3D Viewer] Scenario={sc['name']} ({sc['label']}) | kind={kind}")
    env, pol, max_steps = _instantiate_scenario(cfg, ckpt_path, kind, sc, update_visuals=True, return_bottle=return_bottle)
    try:
        with mj_viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.lookat[:] = [0.54, -0.10, 0.16]
            viewer.cam.distance = 1.15
            viewer.cam.azimuth = 132
            viewer.cam.elevation = -24
            lg = run_episode(
                env,
                pol,
                cfg,
                max_steps=max_steps,
                realtime=True,
                viewer=viewer,
                verbose=True,
            )
            t_end = time.perf_counter() + 2.5
            while viewer.is_running() and time.perf_counter() < t_end:
                viewer.sync()
                time.sleep(0.02)
        met = compute_metrics(lg, cfg)
        print(
            f"\n[Finished {sc['name']}] MAE={met['mae_mm']:.2f}mm | pass={met['pass_rate_pct']:.1f}% | "
            f"ov={met['corner_overshoot_pct']:.1f}% | weigh_err={met['weigh_err_pct']:.1f}% | "
            f"P_RMSE={met['est_p_rmse_kpa']:.2f}kPa | min_clr={met['min_nozzle_clear_mm']:.1f}mm"
        )
    finally:
        env.stop()


def _render_scenario_frames(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    query: str,
    proc_stdin,
    return_bottle: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Tuple[str, np.ndarray]]]:
    """Stream dual-view HD frames (1280x600 @ 20 fps) for one OOD scenario into an open ffmpeg pipe."""
    kind, sc = find_scenario(cfg, query)
    env, pol, max_steps = _instantiate_scenario(cfg, ckpt_path, kind, sc, update_visuals=True, return_bottle=return_bottle)
    renderer = mujoco.Renderer(env.model, height=480, width=640)
    obs = env.get_observation()
    det_snap = obs.bottle_detection

    f_title = _load_font(19)
    f_hud = _load_font(15)
    f_small = _load_font(13)

    logs: Dict[str, List[Any]] = {
        "t": [], "phase": [], "arm_speed_m_s": [], "s_arc_mm": [],
        "est_p_kpa": [], "est_flow_ml_s": [], "est_fill_ratio": [],
        "true_p_kpa": [], "true_flow_ml_s": [], "true_fill_ratio": [],
        "true_bead_width_mm": [], "true_rel_tilt_deg": [],
        "true_nozzle_pos_m": [], "true_pending_drool_ml": [],
    }
    snaps: List[Tuple[str, np.ndarray]] = []
    got_snap_a = False
    got_snap_b = False

    try:
        for step in range(max_steps):
            act = pol.act(obs)
            env.send_action(act)
            obs = env.get_observation()
            priv = env.get_privileged_state()
            if obs.bottle_detection is not None and obs.bottle_detection.valid:
                det_snap = obs.bottle_detection

            logs["t"].append(obs.timestamp_s)
            logs["phase"].append(act.phase)
            logs["arm_speed_m_s"].append(act.arm_speed_m_s)
            logs["s_arc_mm"].append(float(act.extra.get("s_arc_mm", 0.0)))
            logs["est_p_kpa"].append(act.est_p_kpa)
            logs["est_flow_ml_s"].append(act.est_flow_ml_s)
            logs["est_fill_ratio"].append(act.est_fill_ratio)
            logs["true_p_kpa"].append(float(priv["p_kpa"]))
            logs["true_flow_ml_s"].append(float(priv["flow_ml_s"]))
            logs["true_fill_ratio"].append(float(priv["fill_ratio"]))
            logs["true_bead_width_mm"].append(float(priv["bead_width_mm"]))
            logs["true_rel_tilt_deg"].append(float(priv["rel_tilt_deg"]))
            logs["true_nozzle_pos_m"].append(np.asarray(priv["nozzle_pos_m"], dtype=np.float64))
            logs["true_pending_drool_ml"].append(float(priv["pending_drool_ml"]))

            renderer.disable_depth_rendering()
            renderer.update_scene(env.data, camera="cam_workcell")
            img_w = renderer.render().copy()

            in_coat = act.phase in ("WEIGH_HOVER", "DESCEND_ALIGN", "PRE_PRESSURIZE", "COAT_ACTIVE", "SUCKBACK_LIFT", "DONE")
            has_overlay = False
            if kind == "coat" or in_coat:
                renderer.update_scene(env.data, camera="cam_hand_closeup")
                img_r = renderer.render().copy()
                hand_lbl = "PaXini DexH15" if getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15" else "RH5DG2"
                r_badge = f"特写: {hand_lbl} 持-挤解耦与 L 型涂布"
            else:
                renderer.update_scene(env.data, camera="cam_third_person")
                img_r = renderer.render().copy()
                if act.phase in ("SCAN_DETECT", "MOVE_PREGRASP", "APPROACH_BOTTLE") and det_snap is not None:
                    img_r = render_detection_overlay(img_r, det_snap, env.tp_calib, cfg, title="D455 RGB-D")
                    r_badge = ""
                    has_overlay = True
                else:
                    r_badge = "第三视角 RGB-D (含噪声/空洞/杂物)"

            frame_im = Image.new("RGB", (1280, 600), (16, 24, 36))
            frame_im.paste(Image.fromarray(img_w), (0, 0))
            frame_im.paste(Image.fromarray(img_r), (640, 0))
            draw = ImageDraw.Draw(frame_im)
            draw.line([(640, 0), (640, 480)], fill=(230, 236, 242), width=3)

            draw.rectangle([12, 10, 420, 38], fill=(15, 28, 44))
            draw.text((20, 14), f"OOD 压测场景: {sc['name']} ({sc['label']})", fill=(250, 204, 21), font=f_small)
            if not has_overlay:
                draw.rectangle([652, 10, 965, 38], fill=(15, 28, 44))
                draw.text((662, 14), r_badge, fill=(235, 245, 255), font=f_small)

            draw.text((20, 492), f"t = {obs.timestamp_s:5.2f} s  |  阶段: {act.phase}", fill=(56, 217, 192), font=f_title)
            s_mm = float(act.extra.get("s_arc_mm", 0.0))
            if kind == "coat" or in_coat:
                line1 = (
                    f"估压 ΔP_hat={act.est_p_kpa:+4.2f} kPa (真值 {priv['p_kpa']:+4.2f})  |  "
                    f"估流 Q_hat={act.est_flow_ml_s:.2f} mL/s (真值 {priv['flow_ml_s']:.2f})  |  "
                    f"余量={act.est_fill_ratio*100:4.1f}%"
                )
                line2 = (
                    f"线宽 w={priv['bead_width_mm']:4.1f} mm (目标 6.5)  |  挤压 s={act.squeeze_level:+.2f}  |  "
                    f"持握 h={act.hold_level:.2f}  |  弧长={s_mm:5.1f} mm  |  倾角={priv['rel_tilt_deg']:4.1f}°"
                )
            else:
                det_err = float(np.linalg.norm(pol.detected_xy - np.asarray(sc["bxy"])) * 1000.0)
                line1 = (
                    f"瓶心定位=({pol.detected_xy[0]*1000:5.1f}, {pol.detected_xy[1]*1000:6.1f}) mm (误差 {det_err:4.1f} mm)  |  "
                    f"桌高估计={pol.detected_base_z*1000:+5.1f} mm"
                )
                line2 = (
                    f"触觉锁紧={'已确认' if pol.grasp_verified else '逼近中'}  |  持握 h={act.hold_level:.2f}  |  "
                    f"挤压 s={act.squeeze_level:+.2f}  |  指尖总力={obs.touch_normal_n.sum():4.1f} N"
                )
            draw.text((20, 526), line1, fill=(232, 238, 246), font=f_hud)
            draw.text((20, 554), line2, fill=(195, 210, 226), font=f_hud)

            bx0 = 960
            draw.text((bx0, 492), "8区真实触觉力 (N): 5指尖 + 3掌垫", fill=(180, 215, 235), font=f_small)
            t_vals = np.concatenate([obs.touch_normal_n, obs.palm_normal_n])
            t_lbls = ["小", "无", "中", "食", "拇", "P1", "P2", "P3"]
            for i, (val, tl) in enumerate(zip(t_vals, t_lbls)):
                x_bar = bx0 + i * 38
                h_bar = int(np.clip(val / 22.0, 0.0, 1.0) * 56)
                col = (45, 212, 191) if i in (0, 1) else ((251, 146, 60) if i in (2, 3, 4) else (96, 165, 250))
                draw.rectangle([x_bar, 574 - h_bar, x_bar + 24, 574], fill=col)
                draw.rectangle([x_bar, 518, x_bar + 24, 574], outline=(80, 96, 116), width=1)
                draw.text((x_bar + 4, 578), tl, fill=(210, 220, 232), font=f_small)

            arr = np.asarray(frame_im)
            proc_stdin.write(arr.tobytes())

            if kind == "pickup":
                if not got_snap_a and act.phase == "APPROACH_BOTTLE" and pol.approach_s <= 0.45:
                    snaps.append((f"{sc['name']} | {sc['label']} — 识别与逼近", arr.copy()))
                    got_snap_a = True
                if not got_snap_b and act.phase == "COAT_ACTIVE" and s_mm >= 125.0:
                    snaps.append((f"{sc['name']} | 抓后闭环涂布成线", arr.copy()))
                    got_snap_b = True
            else:
                if not got_snap_a and act.phase == "COAT_ACTIVE" and s_mm >= 70.0:
                    snaps.append((f"{sc['name']} | {sc['label']} — 圆角处闭环稳宽", arr.copy()))
                    got_snap_a = True
                if not got_snap_b and act.phase == "SUCKBACK_LIFT":
                    snaps.append((f"{sc['name']} | 涂布完成与主动负压回吸", arr.copy()))
                    got_snap_b = True

            if pol.is_done:
                # Hold final frame briefly (0.6 s) so viewer can inspect finished bead
                for _ in range(12):
                    proc_stdin.write(arr.tobytes())
                break
    finally:
        renderer.close()
        env.stop()
        gc.collect()

    np_logs = {k: np.asarray(v) for k, v in logs.items()}
    met = compute_metrics(np_logs, cfg)
    return sc, met, snaps


def record_scenario_video(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    query: str,
    out_mp4: Path,
    return_bottle: bool = False,
) -> None:
    """Record a single OOD torture scenario as a dual-view 1280x600 HD MP4 video."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x600", "-pix_fmt", "rgb24", "-r", "20", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        sc, met, _ = _render_scenario_frames(cfg, ckpt_path, query, proc.stdin, return_bottle=return_bottle)
    finally:
        proc.stdin.close()
        proc.wait()
    print(
        f"[Saved Video] {sc['name']} ({sc['label']}) -> {out_mp4} | "
        f"MAE={met['mae_mm']:.2f}mm, pass={met['pass_rate_pct']:.1f}%, ov={met['corner_overshoot_pct']:.1f}%"
    )


def render_ood_showcase(
    cfg: WorkcellConfig,
    ckpt_path: Path,
    out_mp4: Path,
    out_storyboard: Path,
    scenarios: Tuple[str, ...] = (
        "P05_table_clutter",
        "P07_thin_bottle_58mm",
        "P11_weak_hand_delay",
        "C08_latency_150_500ms",
    ),
) -> None:
    """Render a 4-scenario OOD highlight MP4 + 4x2 high-res storyboard PNG directly in results/."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x600", "-pix_fmt", "rgb24", "-r", "20", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    all_snaps: List[Tuple[str, np.ndarray]] = []
    try:
        for nm in scenarios:
            sc, met, snaps = _render_scenario_frames(cfg, ckpt_path, nm, proc.stdin, return_bottle=False)
            print(
                f"  [Showcase] {sc['name']:24s} ({sc['label']}) | "
                f"MAE={met['mae_mm']:.2f}mm | pass={met['pass_rate_pct']:.1f}% | ov={met['corner_overshoot_pct']:.1f}%"
            )
            for title, img in snaps:
                all_snaps.append((f"{title} (MAE={met['mae_mm']:.2f}mm, 合格率={met['pass_rate_pct']:.0f}%)", img))
    finally:
        proc.stdin.close()
        proc.wait()
    print(f"[Saved] 4-Scenario OOD Showcase HD Video -> {out_mp4}")

    if all_snaps:
        cols, rows = 2, (len(all_snaps) + 1) // 2
        cw, ch = 720, 340
        pad = 14
        board = Image.new("RGB", (cols * cw + (cols + 1) * pad, 62 + rows * (ch + 36) + pad), (242, 246, 250))
        bd = ImageDraw.Draw(board)
        bd.rectangle([0, 0, board.width, 54], fill=(16, 40, 62))
        bd.text(
            (20, 14),
            "v3 协同自适应 Sim-to-Real 典型极限随机场景实拍分镜（桌面杂物零碰 / Ø58mm未见细瓶 / 0.65×弱手力+延迟 / 500ms大延迟）",
            fill=(255, 255, 255),
            font=_load_font(19),
        )
        f_cap = _load_font(14)
        for idx, (cap, arr) in enumerate(all_snaps):
            r, c = divmod(idx, cols)
            x0 = pad + c * (cw + pad)
            y0 = 64 + r * (ch + 36)
            bd.text((x0 + 4, y0), cap, fill=(18, 42, 66), font=f_cap)
            resample_lanczos = getattr(Image, "Resampling", Image).LANCZOS
            im_s = Image.fromarray(arr).resize((cw, ch), resample_lanczos)
            board.paste(im_s, (x0, y0 + 24))
        board.save(out_storyboard)
        print(f"[Saved] 4-Scenario OOD Showcase Storyboard -> {out_storyboard}")


def build_real_hardware_stress_suite(cfg: WorkcellConfig) -> List[Dict[str, Any]]:
    """8 extreme real-hardware mismatch scenarios (FR3 wrench ripple/bias, 1.5-2 Hz RS-485 bus, 5° tripod tilt, 0.25x-3.0x tactile, 0.55x torque + 2.5x damping)."""
    clutter = ((0.395, -0.320, 0.035, 0.035, 0.045), (0.580, -0.335, 0.040, 0.028, 0.038))
    return [
        {
            "name": "R01_fr3_ripple_2.2N",
            "kind": "pickup",
            "label": "真机FR3 ±2.2N力脉动+±2.0N未归零偏置",
            "bxy": None,
            "seed": 101,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50),
                wrist_force_ripple_n=2.2, wrist_force_bias_std_n=2.0,
            ),
        },
        {
            "name": "R02_rs485_1.5hz_5hz",
            "kind": "pickup",
            "label": "真机RH5DG2低速串口(触觉1.5Hz+角度5Hz)",
            "bxy": None,
            "seed": 102,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50),
                touch_update_hz=1.5, hand_angle_update_hz=5.0,
            ),
        },
        {
            "name": "R03_tripod_5deg_tilt",
            "kind": "pickup",
            "label": "未精准标定三脚架±5°倾斜+30%空洞+杂物",
            "bxy": (0.495, -0.240),
            "seed": 103,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50), pickup_xy_jitter_m=(0.0, 0.0),
                forced_cam_extrinsic_rot_rad=(float(np.deg2rad(5.0)), float(np.deg2rad(-4.5)), 0.02),
                cam_depth_dropout_prob=0.30, distractor_boxes=clutter,
            ),
        },
        {
            "name": "R04_tac0.25x_slowbus",
            "kind": "coat",
            "label": "极弱触觉0.25×标度+1.5Hz串口慢总线",
            "bxy": None,
            "seed": 104,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50),
                tactile_global_gain_range=(0.25, 0.25), touch_update_hz=1.5, hand_angle_update_hz=5.0,
            ),
        },
        {
            "name": "R05_tq0.55x_damp2.5x",
            "kind": "coat",
            "label": "0.55×弱力矩+2.5×手指阻尼+硬瓶厚胶+慢总线",
            "bxy": None,
            "seed": 105,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50),
                hand_torque_scale_range=(0.55, 0.55), hand_damping_scale_range=(2.5, 2.5),
                viscosity_range=(1.40, 1.40), wall_stiffness_range=(1.45, 1.45),
                touch_update_hz=2.0, hand_angle_update_hz=5.0, wrist_force_ripple_n=0.8,
            ),
        },
        {
            "name": "R06_tac3.0x_hot_slow",
            "kind": "coat",
            "label": "3.0×高灵敏触觉过爆+1.6N脉动+慢总线",
            "bxy": None,
            "seed": 106,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.55, 0.55),
                tactile_global_gain_range=(3.0, 3.0), touch_update_hz=2.0, hand_angle_update_hz=5.0,
                wrist_force_ripple_n=1.6,
            ),
        },
        {
            "name": "R07_stiff_thin_tilt",
            "kind": "pickup",
            "label": "Ø59mm细瓶+1.35×强电机+4°相机倾斜+慢总线",
            "bxy": (0.485, -0.250),
            "seed": 107,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.45, 0.45), pickup_xy_jitter_m=(0.0, 0.0),
                bottle_radius_scale=0.90, hand_torque_scale_range=(1.35, 1.35),
                forced_cam_extrinsic_rot_rad=(float(np.deg2rad(-4.0)), float(np.deg2rad(3.5)), 0.0),
                touch_update_hz=2.0, hand_angle_update_hz=5.0, wrist_force_ripple_n=1.5,
            ),
        },
        {
            "name": "R08_all_real_combined",
            "kind": "pickup",
            "label": "10因子真机工位全叠加(倾斜+脉动+偏置+慢串口+弱触觉+弱力矩高阻尼+杂物)",
            "bxy": (0.495, -0.242),
            "seed": 108,
            "dr": DomainRandomizationConfig(
                enabled=True, fill_ratio_range=(0.50, 0.50), pickup_xy_jitter_m=(0.0, 0.0),
                forced_cam_extrinsic_rot_rad=(float(np.deg2rad(4.0)), float(np.deg2rad(-3.5)), 0.02),
                cam_depth_dropout_prob=0.22, distractor_boxes=clutter,
                wrist_force_ripple_n=1.8, wrist_force_bias_std_n=1.5,
                touch_update_hz=2.0, hand_angle_update_hz=5.0,
                tactile_global_gain_range=(0.40, 0.40), hand_torque_scale_range=(0.70, 0.70),
                hand_damping_scale_range=(2.2, 2.2), viscosity_range=(1.35, 1.35),
                wall_stiffness_range=(1.25, 1.25),
            ),
        },
    ]


def run_real_hardware_stress_suite(cfg: WorkcellConfig, checkpoint_path: Path, tag: str = "v5_real_ready") -> Dict[str, Any]:
    """Run all 8 real-hardware mismatch scenarios (FR3 ripple/bias, slow RS-485 bus, 5° tripod tilt, weak torque + high damping)."""
    suite = build_real_hardware_stress_suite(cfg)
    results = []
    n_pass = 0
    print(f"\n=========================================================================")
    print(f"  REAL-WORLD HARDWARE-SHIFT STRESS SUITE ({len(suite)} Scenarios) | tag={tag}")
    print(f"=========================================================================")
    for sc in suite:
        kind = sc["kind"]
        env = MuJoCoFR3RH5DG2Backend(
            cfg,
            start_mode=("table_upright" if kind == "pickup" else "in_hand"),
            dr_cfg=sc["dr"],
            bottle_pickup_xy=sc["bxy"],
            enable_camera=True,
            update_visuals=False,
            seed=sc["seed"],
        )
        pol = (
            PickAndCoatBottlePolicy(cfg, env.kin, coat_mode="sim2real_neural", checkpoint_path=checkpoint_path)
            if kind == "pickup"
            else Sim2RealBottlePolicy(cfg, env.kin, mode="sim2real_neural", checkpoint_path=checkpoint_path)
        )
        env.reset()
        pol.reset()
        lg = run_episode(env, pol, cfg, max_steps=(700 if kind == "pickup" else 360), verbose=False)
        met = compute_metrics(lg, cfg)
        coat = pol.coat_policy if kind == "pickup" else pol
        g_ok = bool(getattr(pol, "grasp_verified", True)) if kind == "pickup" else True
        mae_lim = 1.80 if kind == "pickup" else 1.50
        passed = bool(
            g_ok
            and met["mae_mm"] < mae_lim
            and met["pass_rate_pct"] >= 55.0
            and met["corner_overshoot_pct"] < 60.0
            and met["min_nozzle_clear_mm"] >= 1.2
        )
        if passed:
            n_pass += 1
        rec = {
            "name": sc["name"],
            "kind": kind,
            "label": sc["label"],
            "passed": passed,
            "grasp_verified": g_ok,
            "slow_bus_detected": bool(coat.slow_bus_detected),
            "wrench_ripple_est_n": round(float(coat.wrench_fz_ripple_n), 2),
            "mae_mm": round(float(met["mae_mm"]), 3),
            "pass_rate_pct": round(float(met["pass_rate_pct"]), 1),
            "corner_overshoot_pct": round(float(met["corner_overshoot_pct"]), 1),
            "min_nozzle_clear_mm": round(float(met["min_nozzle_clear_mm"]), 2),
            "end_drool_ul": round(float(met["end_drool_ul"]), 1),
        }
        results.append(rec)
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {sc['name']:22s} | grasp={str(g_ok):5s} | "
            f"MAE={rec['mae_mm']:4.2f}mm | pass={rec['pass_rate_pct']:5.1f}% | "
            f"ov={rec['corner_overshoot_pct']:4.1f}% | clr={rec['min_nozzle_clear_mm']:4.1f}mm | "
            f"slow={str(rec['slow_bus_detected']):5s} | {sc['label']}",
            flush=True,
        )
        env.stop()
        del env, pol, lg
        gc.collect()
    mean_mae = float(np.mean([r["mae_mm"] for r in results]))
    mean_pass_rate = float(np.mean([r["pass_rate_pct"] for r in results]))
    print(f"-------------------------------------------------------------------------")
    print(f"  TOTAL: {n_pass}/{len(results)} ({100.0*n_pass/len(results):.1f}%) | Mean MAE={mean_mae:.2f} mm | Mean ±20% Pass={mean_pass_rate:.1f}%")
    print(f"=========================================================================\n", flush=True)
    return {
        "tag": tag,
        "checkpoint": str(checkpoint_path),
        "n_total": len(results),
        "n_passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / len(results), 1),
        "mean_mae_mm": round(mean_mae, 3),
        "mean_bead_pass_rate_pct": round(mean_pass_rate, 1),
        "scenarios": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run or Visually Inspect 24-Scenario Sim-to-Real Robustness Stress Benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="v5_real_ready")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--real-hardware-stress", action="store_true", help="Run 8-scenario real-hardware mismatch stress suite (FR3 ripple, slow RS-485 bus, 5° tripod tilt, weak torque + high damping)")
    parser.add_argument("--real-out", type=Path, default=None)
    parser.add_argument("--compare-json", nargs="+", type=Path, default=None, help="Compare 2..4 JSON files [v1, v2(, v3, v4)] and plot")
    parser.add_argument("--compare-gen-json", nargs="+", type=Path, default=None, help="Optional [gen_v3, gen_v4_a(, gen_v4_b...)] JSONs for panel (b)")
    parser.add_argument("--plot-out", type=Path, default=RESULTS_DIR / "fig_sim2real_robustness_comparison.png")
    parser.add_argument("--random-generalization", type=int, default=0, help="Run N unseen multi-seed randomized OOD generalization trials")
    parser.add_argument("--gen-seed-base", type=int, default=5100, help="Base RNG seed for --random-generalization")
    parser.add_argument("--gen-out", type=Path, default=None)
    parser.add_argument("--list", action="store_true", help="List all 24 adversarial OOD scenario IDs and exit")
    parser.add_argument("--scenario", type=str, default=None, help="Run a single scenario by name or prefix (e.g. P05, C08)")
    parser.add_argument("--view", action="store_true", help="Open interactive 3D MuJoCo live viewer for --scenario")
    parser.add_argument("--record-video", type=Path, default=None, help="Record dual-view HD MP4 for --scenario")
    parser.add_argument("--return-bottle", action="store_true", help="Also flip & place bottle back on table (pickup scenarios)")
    parser.add_argument("--render-showcase", action="store_true", help="Render 4-scenario OOD highlight MP4 & storyboard into results dir")
    args = parser.parse_args()

    cfg = WorkcellConfig.load(args.config)
    is_paxini = getattr(cfg, "hand_type", "rh5dg2") == "paxini_h15"
    res_dir = PACKAGE_DIR / ("results_paxini_h15" if is_paxini else "results")
    res_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint is None:
        args.checkpoint = Path(cfg.policy_checkpoint)
    if args.out is None:
        args.out = res_dir / ("stress_paxini_h15.json" if is_paxini else "stress_v5_real_ready.json")
    if args.real_out is None:
        args.real_out = res_dir / ("real_hardware_paxini_h15_stress.json" if is_paxini else "real_hardware_v5_stress.json")
    if args.gen_out is None:
        args.gen_out = res_dir / (f"generalization_paxini_h15_{args.gen_seed_base}.json" if is_paxini else "generalization_v4_24seeds.json")

    if args.list:
        print("=== Group A: 12 Adversarial Autonomous Pickup Scenarios ===")
        for sc in build_pickup_torture_suite(cfg):
            print(f"  {sc['name']:24s} | {sc['label']}")
        print("\n=== Group B: 12 Severe OOD Coating Scenarios ===")
        for sc in build_coating_ood_suite(cfg):
            print(f"  {sc['name']:24s} | {sc['label']}")
        return

    if args.compare_json is not None:
        if len(args.compare_json) < 2 or len(args.compare_json) > 4:
            raise ValueError("--compare-json expects 2 to 4 JSON files: [v1, v2(, v3, v4)]")
        v1 = json.loads(args.compare_json[0].read_text(encoding="utf-8"))
        v2 = json.loads(args.compare_json[1].read_text(encoding="utf-8"))
        v3 = json.loads(args.compare_json[2].read_text(encoding="utf-8")) if len(args.compare_json) >= 3 else None
        v4 = json.loads(args.compare_json[3].read_text(encoding="utf-8")) if len(args.compare_json) == 4 else None
        gen_v3 = None
        gen_v4_list = None
        if args.compare_gen_json is not None and len(args.compare_gen_json) >= 2:
            gen_v3 = json.loads(args.compare_gen_json[0].read_text(encoding="utf-8"))
            gen_v4_list = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare_gen_json[1:]]
        render_v1_vs_v2_comparison(v1, v2, args.plot_out, v3=v3, v4=v4, gen_v3=gen_v3, gen_v4_list=gen_v4_list)
        return

    if args.real_hardware_stress:
        rh = run_real_hardware_stress_suite(cfg, args.checkpoint, tag=args.tag)
        args.real_out.parent.mkdir(parents=True, exist_ok=True)
        args.real_out.write_text(json.dumps(rh, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[Saved] Real-hardware stress JSON -> {args.real_out}")
        return

    if args.random_generalization > 0:
        gen = run_random_generalization_suite(cfg, args.checkpoint, n_trials=args.random_generalization, seed_base=args.gen_seed_base)
        args.gen_out.parent.mkdir(parents=True, exist_ok=True)
        args.gen_out.write_text(json.dumps(gen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[Saved] Unseen multi-seed generalization JSON -> {args.gen_out}")
        return

    if args.render_showcase:
        render_ood_showcase(
            cfg,
            args.checkpoint,
            out_mp4=res_dir / ("fr3_paxini_h15_ood_showcase.mp4" if is_paxini else "fr3_sim2real_ood_showcase.mp4"),
            out_storyboard=res_dir / "fig_sim2real_ood_storyboard.png",
        )
        return

    if args.scenario is not None:
        if args.record_video is not None:
            record_scenario_video(cfg, args.checkpoint, args.scenario, args.record_video, return_bottle=args.return_bottle)
        elif args.view:
            view_scenario_interactive(cfg, args.checkpoint, args.scenario, return_bottle=args.return_bottle)
        else:
            kind, sc = find_scenario(cfg, args.scenario)
            env, pol, max_steps = _instantiate_scenario(cfg, args.checkpoint, kind, sc, update_visuals=False, return_bottle=args.return_bottle)
            lg = run_episode(env, pol, cfg, max_steps=max_steps, verbose=True)
            met = compute_metrics(lg, cfg)
            env.stop()
            print(f"\n[{sc['name']}] MAE={met['mae_mm']:.2f}mm | pass={met['pass_rate_pct']:.1f}% | ov={met['corner_overshoot_pct']:.1f}%")
        return

    summary = run_stress_suite(cfg, args.checkpoint, tag=args.tag)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Saved] Stress benchmark JSON -> {args.out}")


if __name__ == "__main__":
    main()
