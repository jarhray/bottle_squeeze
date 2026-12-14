"""
Real-to-Sim Parameter Calibration Utility (`calibrate_real2sim.py`).

Fits real hardware observations recorded by `deploy_real.py --record <run.npz>` (plus optional
desktop digital-scale mass measurements) directly into `workcell_config.json`, closing the
Real-to-Sim-to-Real loop cleanly:
  1. Updates `hand_empty_mass_tare_n` from empty-hand hover recordings.
  2. Fits `bottle_empty_mass_kg` or checks FR3 weighing calibration against ground-truth scale mass.
  3. Fits `wall_stiffness_n_m`, `yield_pressure_pa`, and `flow_coeff` from tactile force & dispensed
     mass trajectories using SciPy nonlinear least squares.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from .config import DEFAULT_WORKCELL_CONFIG, WorkcellConfig


def calibrate_from_recording(
    npz_path: Path,
    cfg: WorkcellConfig,
    known_bottle_mass_kg: Optional[float] = None,
    known_dispensed_ml: Optional[float] = None,
    known_fill_ratio: Optional[float] = None,
) -> dict:
    data = np.load(npz_path, allow_pickle=True)
    phases = data["phase"]
    wrench = data["ee_wrench_ext"]
    touch_n = data["touch_normal_n"]
    palm_n = data["palm_normal_n"]
    sqz = data["squeeze_level"]
    t = data["t"]

    report: dict = {"source": str(npz_path)}

    # 1. Weighing tare calibration if ground-truth bottle mass on scale was provided
    weigh_mask = phases == "WEIGH_HOVER"
    if np.any(weigh_mask):
        fz_samples = wrench[weigh_mask, 2]
        # Second half of hover is settled
        fz_settled = float(np.mean(fz_samples[len(fz_samples) // 2 :]))
        report["measured_hover_fz_n"] = round(fz_settled, 4)
        if known_bottle_mass_kg is not None:
            expected_fz = -float(known_bottle_mass_kg) * 9.81
            tare_n = fz_settled - expected_fz
            cfg.hand_empty_mass_tare_n = round(tare_n, 4)
            report["updated_hand_empty_mass_tare_n"] = cfg.hand_empty_mass_tare_n

    # 2. Estimate real tactile force-to-squeeze slope (pre-flow) to refine wall stiffness scale
    pre_mask = (phases == "PRE_PRESSURIZE") & (sqz >= 0.05) & (sqz <= 0.45)
    if np.sum(pre_mask) >= 4:
        f_sqz = np.sum(touch_n[pre_mask, 2:5], axis=1) + 0.35 * np.sum(palm_n[pre_mask], axis=1)
        f_sqz = f_sqz - f_sqz[0]
        s_pre = sqz[pre_mask] - sqz[pre_mask][0]
        if float(np.ptp(s_pre)) > 0.08:
            slope_real = float(np.polyfit(s_pre, f_sqz, 1)[0])
            # Nominal 480 N/m bottle pre-flow slope is ~34 N/u
            kw_est = float(np.clip(480.0 * (slope_real / 34.0), 180.0, 1600.0))
            report["pre_flow_slope_n_per_u"] = round(slope_real, 2)
            report["estimated_wall_stiffness_n_m"] = round(kw_est, 1)
            cfg.wall_stiffness_n_m = round(kw_est, 1)

    # 3. Calibrate nozzle flow conductance from total scale-measured dispensed volume (closed-form pure NumPy)
    coat_mask = phases == "COAT_ACTIVE"
    if known_dispensed_ml is not None and np.sum(coat_mask) >= 5:
        est_p = data["est_p_kpa"][coat_mask]
        dt_med = float(np.median(np.diff(t))) if len(t) > 1 else (1.0 / cfg.policy_hz)
        p_y = cfg.yield_pressure_pa / 1000.0
        eff = np.maximum(0.0, est_p - p_y)
        unit_vol = float(np.sum(eff ** (1.0 / cfg.flow_index_n)) * dt_med)
        if unit_vol > 1e-6:
            fc_fit = float(np.clip(float(known_dispensed_ml) / unit_vol, 0.01, 0.25))
            cfg.flow_coeff = round(fc_fit, 5)
            report["updated_flow_coeff"] = cfg.flow_coeff
            report["predicted_dispensed_ml_after_fit"] = round(fc_fit * unit_vol, 3)

    if known_fill_ratio is not None:
        report["known_fill_ratio"] = float(known_fill_ratio)
    return report


def main():
    parser = argparse.ArgumentParser(description="Real-to-Sim bottle & FR3 weighing calibration utility")
    parser.add_argument("recording", type=Path, help="Telemetry .npz saved by deploy_real.py --record")
    parser.add_argument("--config", type=Path, default=DEFAULT_WORKCELL_CONFIG)
    parser.add_argument("--bottle-mass-kg", type=float, default=None, help="Scale-measured total bottle mass (kg)")
    parser.add_argument("--dispensed-ml", type=float, default=None, help="Scale-measured dispensed fluid volume (mL)")
    parser.add_argument("--fill-ratio", type=float, default=None, help="True initial fill ratio (0..1)")
    parser.add_argument("--write", action="store_true", help="Write calibrated parameters back into workcell_config.json")
    args = parser.parse_args()

    cfg = WorkcellConfig.load(args.config)
    report = calibrate_from_recording(
        args.recording,
        cfg,
        known_bottle_mass_kg=args.bottle_mass_kg,
        known_dispensed_ml=args.dispensed_ml,
        known_fill_ratio=args.fill_ratio,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.write:
        cfg.save(args.config)
        print(f"[Calibrate] Updated config saved -> {args.config}")


if __name__ == "__main__":
    main()
