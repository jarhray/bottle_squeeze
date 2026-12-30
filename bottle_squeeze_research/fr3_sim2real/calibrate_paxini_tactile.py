"""
Live Real-Hardware Tactile Alignment & Calibration Utility for PaXini DexH15 (GMH15-E).

Connects directly to a real PaXini DexH15 hand (`pxdex.dh15` v3.9.0 over USB `/dev/ttyACM0` or
RS-485 Modbus `/dev/ttyUSB0`) to inspect and strictly align Mode 1 (`getFingerResultantForce`) +
Mode 3 (`getPressPositionForce`) coordinates with our MuJoCo URDF `*_tactile_link_0` frame!

Usage:
  1) Live monitor (press each fingertip pad and inspect raw ForcePoint & PressForcePoint values + normalized CoP):
     python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_paxini_tactile --port /dev/ttyACM0 --duration 15

  2) Interactive sweep calibration (roll your finger across all edges of index & thumb pads to auto-fit exact
     center_xy_mm, half_xy_mm, and verify coord_scale_mm, then write straight into workcell_config_paxini_h15.json!):
     python3 -m bottle_squeeze_research.fr3_sim2real.calibrate_paxini_tactile --port /dev/ttyACM0 --calibrate --write
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import DEFAULT_PAXINI_WORKCELL_CONFIG, WorkcellConfig
from .robot_interface import (
    PAXINI_PRESS_MODEL_TO_CANONICAL,
    compute_paxini_press_position_tactile_summary,
)

CANONICAL_NAMES = ("pinky", "ring", "middle", "index", "thumb")


def _connect_dexh15(port: str, mode: str, baud: int, slave_addr: int):
    import pxdex.dh15 as dh15  # type: ignore

    ctrl = dh15.DexH15Control()
    if mode == "usb":
        ok, addr = ctrl.openUsbDevice(port)
        if not ok:
            raise RuntimeError(f"Failed to open PaXini DexH15 USB port {port}")
        if slave_addr <= 0:
            slave_addr = int(addr)
    else:
        if slave_addr <= 0:
            ok, addr = ctrl.connectModbusAuto(port)
            if not ok:
                raise RuntimeError(f"Failed to auto-connect PaXini Modbus on {port}")
            slave_addr = int(addr)
        else:
            if not ctrl.openModbusDevice(port, baud):
                raise RuntimeError(f"Failed to open PaXini Modbus port {port} @ {baud}")
            if int(ctrl.initModbusDevice(slave_addr)) != 1:
                raise RuntimeError(f"Failed to init PaXini Modbus slave {slave_addr}")
    return ctrl, slave_addr


def _disconnect_dexh15(ctrl, mode: str) -> None:
    try:
        if mode == "usb":
            ctrl.disconnectUsb()
        else:
            ctrl.disconnectModbus()
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify & calibrate PaXini DexH15 Mode 1 + Mode 3 tactile alignment")
    parser.add_argument("--config", type=Path, default=DEFAULT_PAXINI_WORKCELL_CONFIG)
    parser.add_argument("--port", type=str, default=None, help="Override USB/Modbus port (e.g. /dev/ttyACM0)")
    parser.add_argument("--conn-mode", choices=("usb", "modbus"), default=None)
    parser.add_argument("--addr", type=int, default=None, help="Optional slave address")
    parser.add_argument("--zero", action="store_true", help="Run empty-hand calibrateSensor() before sampling")
    parser.add_argument("--duration", type=float, default=12.0, help="Live monitor duration in seconds")
    parser.add_argument("--calibrate", action="store_true", help="Collect edge-sweep min/max bounds to auto-fit center & half-extents")
    parser.add_argument("--flip-u", action="store_true", help="Set paxini_press_axis_signs_uv[0] = -1.0")
    parser.add_argument("--flip-v", action="store_true", help="Set paxini_press_axis_signs_uv[1] = -1.0")
    parser.add_argument("--write", action="store_true", help="Write calibrated parameters back into workcell_config_paxini_h15.json")
    args = parser.parse_args(argv)

    cfg = WorkcellConfig.load(args.config)
    port = args.port or cfg.paxini_port
    conn_mode = (args.conn_mode or cfg.paxini_connection_mode).lower()
    slave_addr = int(cfg.paxini_slave_address if args.addr is None else args.addr)

    ctrl, slave_addr = _connect_dexh15(port, conn_mode, int(cfg.paxini_baud_rate), slave_addr)
    print(f"[CalibPaxini] Connected {conn_mode} {port} (slave_addr={slave_addr})", flush=True)

    try:
        if args.zero:
            ok_z = bool(ctrl.calibrateSensor(slave_addr))
            print(f"[CalibPaxini] Empty-hand calibrateSensor() -> {ok_z}", flush=True)
            time.sleep(0.2)

        raw_xy_four: List[Tuple[float, float]] = []
        raw_xy_thumb: List[Tuple[float, float]] = []

        if args.calibrate:
            print(
                "\n[CalibPaxini] EDGE-SWEEP CALIBRATION MODE:\n"
                "  1) Firmly sweep across ALL 4 edges (left, right, base, tip) of one 4-finger pad (index/middle/ring/pinky).\n"
                "  2) Firmly sweep across ALL 4 edges of the THUMB pad.\n"
                f"  Collecting for {args.duration:.1f} s (press Ctrl+C early when done)...\n",
                flush=True,
            )
        else:
            print(
                f"\n[CalibPaxini] LIVE MONITOR ({args.duration:.1f} s) — press fingertip pads to inspect Mode 1 + Mode 3:\n"
                "  Pressing +X_tac (lateral) should move u -> +1.0; pressing distal tip (+Y_tac) should move v -> +1.0.\n",
                flush=True,
            )

        t_end = time.monotonic() + float(args.duration)
        last_print = 0.0
        n_reads = 0
        t_start = time.monotonic()
        while time.monotonic() < t_end:
            res5 = ctrl.getFingerResultantForce(slave_addr)
            press30 = ctrl.getPressPositionForce(slave_addr)
            n_reads += 1

            for p_idx, pt in enumerate(press30):
                f_n = float(getattr(pt, "force_value", 0)) * 0.1
                if f_n < 0.30:
                    continue
                mname = str(getattr(pt, "model_name", "") or "").strip().lower()
                c_idx = PAXINI_PRESS_MODEL_TO_CANONICAL.get(mname, -1)
                if c_idx < 0:
                    grp = p_idx // 6
                    if 0 <= grp < 5:
                        c_idx = (3, 2, 1, 0, 4)[grp]
                if c_idx == 4:
                    raw_xy_thumb.append((float(pt.x), float(pt.y)))
                elif 0 <= c_idx <= 3:
                    raw_xy_four.append((float(pt.x), float(pt.y)))

            now = time.monotonic()
            if (now - last_print) >= 0.25:
                last_print = now
                fn_5, ft_5, _sh, cop_52, cov_5 = compute_paxini_press_position_tactile_summary(
                    res5,
                    press30,
                    coord_scale_mm=float(cfg.paxini_press_coord_scale_mm),
                    four_center_xy_mm=(float(cfg.paxini_press_four_finger_center_xy_mm[0]), float(cfg.paxini_press_four_finger_center_xy_mm[1])),
                    four_half_xy_mm=(float(cfg.paxini_press_four_finger_half_xy_mm[0]), float(cfg.paxini_press_four_finger_half_xy_mm[1])),
                    thumb_center_xy_mm=(float(cfg.paxini_press_thumb_center_xy_mm[0]), float(cfg.paxini_press_thumb_center_xy_mm[1])),
                    thumb_half_xy_mm=(float(cfg.paxini_press_thumb_half_xy_mm[0]), float(cfg.paxini_press_thumb_half_xy_mm[1])),
                    axis_signs_uv=(
                        -1.0 if args.flip_u else float(cfg.paxini_press_axis_signs_uv[0]),
                        -1.0 if args.flip_v else float(cfg.paxini_press_axis_signs_uv[1]),
                    ),
                )
                active_raw = [
                    f"{pt.model_name}({pt.x:+d},{pt.y:+d},{pt.z:+d}|F={pt.force_value*0.1:.1f}N)"
                    for pt in press30
                    if getattr(pt, "force_value", 0) >= 2
                ]
                parts = [
                    f"{CANONICAL_NAMES[i][:3]}:{fn_5[i]:4.1f}N({cop_52[i,0]:+.2f},{cop_52[i,1]:+.2f})"
                    for i in range(5)
                ]
                print(
                    f"  [{' | '.join(parts)}]  raw_press={active_raw[:4] if active_raw else 'none'}",
                    flush=True,
                )
            time.sleep(0.01)

        hz = n_reads / max(1e-3, time.monotonic() - t_start)
        print(f"\n[CalibPaxini] Completed {n_reads} Mode 1 + Mode 3 reads (loop ~{hz:.1f} Hz).", flush=True)

        if args.calibrate or args.write:
            updated = False
            if len(raw_xy_four) >= 15:
                arr4 = np.asarray(raw_xy_four, dtype=np.float64)
                x_lo, x_hi = float(np.percentile(arr4[:, 0], 2)), float(np.percentile(arr4[:, 0], 98))
                y_lo, y_hi = float(np.percentile(arr4[:, 1], 2)), float(np.percentile(arr4[:, 1], 98))
                span_x = max(1e-3, x_hi - x_lo)
                span_y = max(1e-3, y_hi - y_lo)
                # Auto-detect 0.1 mm vs 1.0 mm integer scale from physical 15.3 mm width / 22.1 mm length
                scale_est = 0.1 if max(span_x, span_y) > 45.0 else 1.0
                cfg.paxini_press_coord_scale_mm = scale_est
                cfg.paxini_press_four_finger_center_xy_mm = [
                    round(0.5 * (x_lo + x_hi) * scale_est, 2),
                    round(0.5 * (y_lo + y_hi) * scale_est, 2),
                ]
                cfg.paxini_press_four_finger_half_xy_mm = [
                    round(max(3.0, 0.5 * span_x * scale_est), 2),
                    round(max(4.0, 0.5 * span_y * scale_est), 2),
                ]
                print(
                    f"[CalibPaxini] 4-Finger fit ({len(raw_xy_four)} pts): scale={scale_est} mm/cnt | "
                    f"center={cfg.paxini_press_four_finger_center_xy_mm} mm | half={cfg.paxini_press_four_finger_half_xy_mm} mm"
                )
                updated = True
            else:
                print(f"[CalibPaxini] WARN: only {len(raw_xy_four)} 4-finger samples (<15); keeping existing 4-finger bounds.")

            if len(raw_xy_thumb) >= 15:
                arrt = np.asarray(raw_xy_thumb, dtype=np.float64)
                x_lo, x_hi = float(np.percentile(arrt[:, 0], 2)), float(np.percentile(arrt[:, 0], 98))
                y_lo, y_hi = float(np.percentile(arrt[:, 1], 2)), float(np.percentile(arrt[:, 1], 98))
                sc = float(cfg.paxini_press_coord_scale_mm)
                cfg.paxini_press_thumb_center_xy_mm = [
                    round(0.5 * (x_lo + x_hi) * sc, 2),
                    round(0.5 * (y_lo + y_hi) * sc, 2),
                ]
                cfg.paxini_press_thumb_half_xy_mm = [
                    round(max(5.0, 0.5 * (x_hi - x_lo) * sc), 2),
                    round(max(8.0, 0.5 * (y_hi - y_lo) * sc), 2),
                ]
                print(
                    f"[CalibPaxini] Thumb fit ({len(raw_xy_thumb)} pts): scale={sc} mm/cnt | "
                    f"center={cfg.paxini_press_thumb_center_xy_mm} mm | half={cfg.paxini_press_thumb_half_xy_mm} mm"
                )
                updated = True
            else:
                print(f"[CalibPaxini] WARN: only {len(raw_xy_thumb)} thumb samples (<15); keeping existing thumb bounds.")

            if args.flip_u or args.flip_v:
                cfg.paxini_press_axis_signs_uv = [
                    -1.0 if args.flip_u else float(cfg.paxini_press_axis_signs_uv[0]),
                    -1.0 if args.flip_v else float(cfg.paxini_press_axis_signs_uv[1]),
                ]
                updated = True

            cfg.paxini_tactile_mode = "resultant_plus_press"
            if args.write and updated:
                out_p = cfg.save(args.config)
                print(f"[CalibPaxini] Saved strict Mode 1 + Mode 3 alignment params -> {out_p}", flush=True)
            elif args.write:
                print("[CalibPaxini] Nothing new fitted to write (sweep pads harder and re-run with --calibrate --write).")
    except KeyboardInterrupt:
        print("\n[CalibPaxini] Stopped by operator.", flush=True)
    finally:
        _disconnect_dexh15(ctrl, conn_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
