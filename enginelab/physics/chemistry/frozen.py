"""Tier-0 combustion: publish chamber gas properties into the state.

**This does not compute equilibrium.** It takes the gas properties the caller
supplied on the spec and publishes them, applying the c* efficiency correction
factor. That is a deliberate staging decision, not an oversight: it lets the
Tier-0 path run without CEA, which is what keeps `pip install enginelab` with no
extras and no Fortran compiler able to produce a result.

The honest consequence, recorded in the confidence label rather than glossed:
these numbers are **as good as what the caller passed in**. Until
``props/cea.py`` lands there is nothing here to check against Huzel & Huang, so
the first genuine regression validation arrives with CEA, not with this module.

``eta_cstar`` is read from the state as a first-class entry rather than hardcoded
here (section 8). It defaults to 1.0 when calibration has not run, which is an
uncalibrated model saying so, not a claim of perfection.
"""

from __future__ import annotations

from dataclasses import replace

from enginelab.core.schema import EngineSpec
from enginelab.core.state import EngineState, QuantityMeta

#: Universal gas constant [J/(mol K)]. CODATA 2019, exact by SI definition.
R_UNIVERSAL = 8.31446261815324


class FrozenChemistry:
    """Publishes chamber gas properties and the corrected c*.

    Units: bare SI throughout (R7). Pressure Pa, temperature K, molar mass
    kg/mol, velocity m/s.
    """

    name = "chemistry.frozen"
    version = "0.1.0"
    fidelity = 0
    requires: frozenset[str] = frozenset()
    #: Reads spec.propellant.gas, which is categorical and FIXED, so no
    #: optimizer-driven spec field reaches this solver.
    spec_requires: frozenset[str] = frozenset()
    #: Correction factors this solver applies (section 8). Declared so the
    #: OpenMDAO bridge can expose them as inputs; otherwise a calibrated model is
    #: unreachable from that surface.
    calibration_factors = frozenset({"eta_cstar"})
    provides = frozenset({"gamma", "mw", "t_c", "r_specific", "c_star"})

    #: Units and confidence per output, declared once. ``solve`` builds its
    #: metadata from this and the bridge reads it for OpenMDAO variable tags, so
    #: there is no second copy to drift out of step.
    #:
    #: Everything here is ``correlated``: these values were handed to us on the
    #: spec, not computed. They become ``predicted`` when props/cea.py lands.
    OUTPUT_META = {
        "gamma": QuantityMeta("", "correlated"),
        "mw": QuantityMeta("kg/mol", "correlated"),
        "t_c": QuantityMeta("K", "correlated"),
        "r_specific": QuantityMeta("J/(kg K)", "correlated", source="R_universal / mw"),
        "c_star": QuantityMeta("m/s", "correlated"),
    }

    def solve(self, spec: EngineSpec, state: EngineState) -> EngineState:
        """Always returns; there is nothing here that can fail to converge (R1)."""
        gas = spec.propellant.gas
        eta_cstar = state.get("eta_cstar", 1.0)

        r_specific = R_UNIVERSAL / gas.mw
        c_star = gas.c_star_ideal * eta_cstar

        # Units and confidence come from OUTPUT_META; only the provenance string
        # is per-evaluation, because it names where the caller's numbers came
        # from and what was applied to them.
        meta = dict(self.OUTPUT_META)
        for key in ("gamma", "mw", "t_c"):
            meta[key] = replace(meta[key], source=gas.source)
        meta["c_star"] = replace(
            meta["c_star"],
            source=f"{gas.source}, corrected by eta_cstar={eta_cstar}",
        )

        return state.with_values(
            {
                "gamma": gas.gamma,
                "mw": gas.mw,
                "t_c": gas.t_c,
                "r_specific": r_specific,
                "c_star": c_star,
            },
            meta,
        )

    def compute_partials(self, spec: EngineSpec, state: EngineState) -> None:
        """None: let OpenMDAO complex-step it (R5)."""
        return None
