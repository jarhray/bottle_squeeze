"""
Lumped Fluid-Air-Solid Coupled Soft Bottle Physics Kernel.

Models a compressible thin-walled LDPE squeeze bottle filled with a
shear-thinning non-Newtonian fluid (e.g., 1%-2% Xanthan gum aqueous solution)
and an internal air headspace.

Physical phenomena captured:
1. Boyle/polytropic air-spring compliance: residual fill ratio strongly alters
   effective bulk stiffness, start-of-flow delay, and stop-of-flow tailing.
2. Herschel-Bulkley shear-thinning nozzle flow with yield stress.
3. Elastic wall rebound & negative-pressure suck-back for anti-drool cutoff.
4. Time-varying mass & center-of-mass shift as liquid is dispensed.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BottleFluidParams:
    # Geometry & capacity
    total_volume_ml: float = 150.0        # Total internal cavity volume (mL)
    initial_fill_ratio: float = 0.50      # Initial liquid fill ratio in [0.15, 0.85]
    empty_mass_kg: float = 0.022          # Empty LDPE bottle mass (kg)
    fluid_density_kg_per_l: float = 1.02  # Aqueous Xanthan gum density (~1.02 kg/L)

    # Air headspace thermodynamics
    p_atm_pa: float = 101325.0            # Atmospheric pressure (Pa)
    polytropic_gamma: float = 1.15        # Near-isothermal compression of headspace air
    air_leak_rate: float = 0.35           # Slow air intake when strongly negative pressure + cleared nozzle

    # Non-Newtonian Herschel-Bulkley nozzle flow (Xanthan gum solution)
    yield_pressure_pa: float = 1600.0     # Minimum gauge pressure to initiate flow (Pa)
    suckback_pressure_pa: float = 400.0   # Negative gauge pressure threshold for active suck-back (Pa)
    viscosity_scale: float = 1.0          # Relative consistency index K (1.0 = ~1.5% Xanthan gum)
    flow_coeff: float = 0.036             # Nozzle conductance (mL/s at eff_dp = 1 kPa, viscosity=1)
    flow_index_n: float = 0.55            # Shear-thinning index n < 1 (Xanthan gum ~0.4-0.6)
    nozzle_inertia_tau_s: float = 0.055   # Fluid column inertia + viscoelastic relaxation lag (s)

    # Wall deformation mapping: sum of radial panel displacements -> cavity delta V
    # 4 side panels of effective area ~ 22 mm x 42 mm = 9.24 cm^2 each -> 3.7 cm^2 per mm -> ~3.7 mL/mm
    panel_effective_area_m2: float = 8.5e-4  # Effective pressurized area per deformable belly panel (m^2)
    wall_stiffness_scale: float = 1.0        # Multiplier for bottle wall stiffness (0.7 soft .. 1.4 stiff)


class LumpedFluidBottle:
    """Real-time lumped-parameter fluid-air-structure state machine for a squeeze bottle."""

    def __init__(self, params: BottleFluidParams | None = None):
        self.p = params or BottleFluidParams()
        self.reset()

    def reset(self, fill_ratio: float | None = None, viscosity_scale: float | None = None):
        if fill_ratio is not None:
            self.p.initial_fill_ratio = float(fill_ratio)
        if viscosity_scale is not None:
            self.p.viscosity_scale = float(viscosity_scale)

        self.v_total_ml = self.p.total_volume_ml
        self.v_liq_ml = self.v_total_ml * self.p.initial_fill_ratio
        # Nominal atmospheric air volume (proportional to air moles n*R*T / P_atm)
        self.v_air_ref_ml = max(5.0, self.v_total_ml - self.v_liq_ml)

        self.delta_v_wall_ml = 0.0
        self.p_gauge_pa = 0.0
        self.flow_rate_ml_s = 0.0
        self.dispensed_total_ml = 0.0
        self.pending_drool_ml = 0.0  # Fluid hanging at nozzle tip when flow stops without suck-back
        self.has_started_flow = False

    @property
    def fill_ratio(self) -> float:
        return float(np.clip(self.v_liq_ml / self.v_total_ml, 0.0, 1.0))

    @property
    def current_mass_kg(self) -> float:
        return self.p.empty_mass_kg + (self.v_liq_ml * 1e-3) * self.p.fluid_density_kg_per_l

    def step(self, panel_displacements_m: np.ndarray, dt: float) -> dict:
        """
        Advance fluid-air dynamics given inward radial displacements (m, >=0) of belly panels.

        Returns dictionary containing internal gauge pressure, outward panel forces,
        instantaneous flow rate, and cumulative dispensed volume.
        """
        disp = np.maximum(0.0, np.asarray(panel_displacements_m, dtype=float))
        # m^3 -> mL (1 m^3 = 1e6 mL)
        delta_v_m3 = float(np.sum(disp) * self.p.panel_effective_area_m2)
        self.delta_v_wall_ml = delta_v_m3 * 1e6

        # Current physical headspace volume
        v_headspace_ml = max(2.5, (self.v_total_ml - self.v_liq_ml) - self.delta_v_wall_ml)

        # Polytropic gas law: P_in = P_atm * (V_air_ref / V_headspace)^gamma
        compression_ratio = np.clip(self.v_air_ref_ml / v_headspace_ml, 0.55, 2.2)
        p_in = self.p.p_atm_pa * (compression_ratio ** self.p.polytropic_gamma)
        self.p_gauge_pa = float(p_in - self.p.p_atm_pa)

        # Steady-state Herschel-Bulkley nozzle flow (pressure normalized in kPa)
        if self.p_gauge_pa > self.p.yield_pressure_pa and self.v_liq_ml > 0.5:
            eff_dp_kpa = (self.p_gauge_pa - self.p.yield_pressure_pa) / 1000.0
            q_ss = self.p.flow_coeff * ((eff_dp_kpa / self.p.viscosity_scale) ** (1.0 / self.p.flow_index_n))
            # Physical cap for 1.8 mm nozzle
            q_ss = float(np.clip(q_ss, 0.0, 4.0))
        else:
            q_ss = 0.0

        # First-order fluid inertia / viscoelastic relaxation
        alpha = dt / max(dt, self.p.nozzle_inertia_tau_s)
        self.flow_rate_ml_s += alpha * (q_ss - self.flow_rate_ml_s)
        if self.flow_rate_ml_s < 1e-4:
            self.flow_rate_ml_s = 0.0

        # Update liquid inventory
        dv_out = min(self.v_liq_ml, self.flow_rate_ml_s * dt)
        self.v_liq_ml -= dv_out
        self.dispensed_total_ml += dv_out
        if self.flow_rate_ml_s > 0.05:
            self.has_started_flow = True

        # Active negative-pressure suck-back vs residual drool accumulation
        if self.p_gauge_pa < -self.p.suckback_pressure_pa:
            # Elastic rebound pulls meniscus back into nozzle -> prevents tail drool
            suck_strength = (-self.p_gauge_pa - self.p.suckback_pressure_pa) / 2000.0
            self.pending_drool_ml = max(0.0, self.pending_drool_ml - 0.8 * suck_strength * dt)
            self.flow_rate_ml_s *= max(0.0, 1.0 - 12.0 * dt)
            # Slow air gulp through cleared nozzle relaxes vacuum
            if self.pending_drool_ml < 0.005:
                v_target_ref = max(v_headspace_ml, self.v_air_ref_ml)
                self.v_air_ref_ml += self.p.air_leak_rate * (v_target_ref - self.v_air_ref_ml) * dt
        elif self.flow_rate_ml_s > 0.02:
            # Small meniscus hangs on nozzle during extrusion
            self.pending_drool_ml = min(0.08, self.pending_drool_ml + 0.04 * self.flow_rate_ml_s * dt)

        # Outward pressure force acting back on each belly panel (Newtons)
        # Positive gauge pressure pushes panels outward against fingers -> felt by tactile sensors!
        # Clamp negative vacuum pull so panels do not collapse abnormally
        p_panel = float(np.clip(self.p_gauge_pa, -3500.0, 40000.0))
        outward_panel_force_n = p_panel * self.p.panel_effective_area_m2

        # Theoretical instantaneous pneumatic stiffness dP/dV (Pa/mL)
        dp_dv_pa_per_ml = (
            self.p.polytropic_gamma
            * p_in
            / max(2.5, v_headspace_ml)
        )

        return {
            "p_gauge_pa": self.p_gauge_pa,
            "flow_rate_ml_s": self.flow_rate_ml_s,
            "dispensed_ml": self.dispensed_total_ml,
            "v_liq_ml": self.v_liq_ml,
            "fill_ratio": self.fill_ratio,
            "delta_v_wall_ml": self.delta_v_wall_ml,
            "outward_panel_force_n": outward_panel_force_n,
            "pending_drool_ml": self.pending_drool_ml,
            "dp_dv_pa_per_ml": dp_dv_pa_per_ml,
            "mass_kg": self.current_mass_kg,
        }
