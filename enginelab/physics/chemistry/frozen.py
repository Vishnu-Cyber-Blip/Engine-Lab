"""Tier-0 combustion: chamber gas properties into the state.

**This now computes equilibrium chamber properties**, from the fitted NASA CEA
surrogate in ``props/surrogate.py``, and labels them ``predicted``. That label is
earned here for the first time anywhere in this package: until CEA was wired in,
gamma, molar mass and ideal c* were whatever the caller typed on the spec, and
calling a number derived from them ``predicted`` would have been a section 13
violation.

**The override path is still first-class.** Supply ``PropellantSpec.gas`` and
those values are used verbatim -- for a propellant nobody has fitted, or for a
caller with better data than CEA. The confidence label follows the source rather
than the code path: an override is ``correlated``, because this package did not
compute it and cannot vouch for it.

``eta_cstar`` is read from the state as a first-class entry rather than hardcoded
(section 8). It defaults to 1.0 when calibration has not run, which is an
uncalibrated model saying so, not a claim of perfection.

**What the surrogate knowingly gets wrong**, carried here because it reaches the
output through this module: for LOX/RP-1 below ``mr_ratio ~= 0.45`` the fit
smooths through a real thermodynamic kink where condensed carbon appears, costing
up to 1.1e-2 relative in T_c inside that band against 1.9e-3 above it. Smoothing
is deliberate -- an optimizer stalls on a kink, which is what R3 exists to prevent
-- and both numbers are recorded in ``props/_fitted.py``.

Units: bare SI throughout (R7). Pressure Pa, temperature K, molar mass kg/mol,
velocity m/s.
"""

from __future__ import annotations

from dataclasses import replace

from enginelab.core.schema import EngineSpec
from enginelab.core.state import Confidence, EngineState, QuantityMeta
# Imported as `from ...surrogate import` rather than `from enginelab.props import
# surrogate`: R10 permits physics/ to reach props.surrogate and nothing else, and
# the second form resolves to the props PACKAGE, which the gate correctly rejects.
from enginelab.props.surrogate import chamber as surrogate_chamber
from enginelab.props.surrogate import pair_key

#: Universal gas constant [J/(mol K)]. CODATA 2019, exact by SI definition.
R_UNIVERSAL = 8.31446261815324


class FrozenChemistry:
    """Chamber gas properties and the corrected c*.

    Named for the *expansion* assumption downstream, not for what it computes:
    Tier 0 carries one gamma through the whole nozzle, and this publishes the
    chamber value it uses. Equilibrium expansion is a separate solver
    (``physics/chemistry/equilibrium.py``, not yet written).
    """

    name = "chemistry.frozen"
    version = "0.2.0"
    fidelity = 0
    requires: frozenset[str] = frozenset()
    #: ``p_c`` and ``mr_ratio`` are now genuinely read: the surrogate is a
    #: function of both, so both carry a derivative path into every downstream
    #: quantity. Declared rather than inferred -- an undeclared spec field is
    #: silently pinned on the OpenMDAO surface, which shows up as a mysteriously
    #: flat design direction rather than as an error.
    spec_requires = frozenset({"p_c", "mr_ratio"})
    calibration_factors = frozenset({"eta_cstar"})
    provides = frozenset({"gamma", "mw", "t_c", "r_specific", "c_star"})

    #: Units and confidence per output, declared once. ``solve`` starts from this
    #: and overrides the confidence when the caller supplied an override, so the
    #: two public surfaces cannot disagree about what a number is worth.
    OUTPUT_META = {
        "gamma": QuantityMeta("", "predicted"),
        "mw": QuantityMeta("kg/mol", "predicted"),
        "t_c": QuantityMeta("K", "predicted"),
        "r_specific": QuantityMeta("J/(kg K)", "predicted", source="R_universal / mw"),
        "c_star": QuantityMeta("m/s", "predicted"),
    }

    def output_meta(self, spec: EngineSpec) -> dict[str, QuantityMeta]:
        """Output metadata for this spec, with the confidence label resolved.

        Confidence here follows the **source**, not the quantity: surrogate values
        are ``predicted``, a caller's override is ``correlated``. Section 13 is
        explicit that a label describes where a number came from, and this package
        cannot vouch for one it did not compute.

        Exposed as a method because the OpenMDAO bridge needs the same answer at
        setup time. The choice is categorical and FIXED during optimization, so
        resolving it once per problem is exact. ``solve`` starts from this too, so
        there is one definition rather than two that can drift -- which is the
        defect this pattern was introduced to fix in the first place.
        """
        confidence: Confidence = "correlated" if spec.propellant.gas else "predicted"
        return {
            key: replace(value, confidence=confidence)
            for key, value in self.OUTPUT_META.items()
        }

    def solve(self, spec: EngineSpec, state: EngineState) -> EngineState:
        """Always returns; there is no iteration here that can fail to converge (R1).

        The surrogate is finite for every input including absurd ones, and the
        propellant pair is categorical and validated at the boundary, so there is
        no design the optimizer can reach that this cannot answer.
        """
        propellant = spec.propellant
        eta_cstar = state.get("eta_cstar", 1.0)
        override = propellant.gas

        if override is None:
            pair = pair_key(propellant.oxidiser, propellant.fuel)
            props = surrogate_chamber(pair, spec.p_c, spec.mr_ratio)
            gamma, mw, t_c, c_star_ideal = (
                props.gamma, props.mw, props.t_c, props.c_star
            )
            source = props.source
            out_of_envelope = props.out_of_envelope
        else:
            gamma, mw, t_c, c_star_ideal = (
                override.gamma, override.mw, override.t_c, override.c_star_ideal
            )
            source = f"caller-supplied override: {override.source}"
            out_of_envelope = False

        r_specific = R_UNIVERSAL / mw
        c_star = c_star_ideal * eta_cstar

        meta = {
            key: replace(
                value,
                source=value.source or source,
                out_of_envelope=out_of_envelope,
            )
            for key, value in self.output_meta(spec).items()
        }
        meta["c_star"] = replace(
            meta["c_star"], source=f"{source}, corrected by eta_cstar={eta_cstar}"
        )

        return state.with_values(
            {
                "gamma": gamma,
                "mw": mw,
                "t_c": t_c,
                "r_specific": r_specific,
                "c_star": c_star,
            },
            meta,
        )

    def compute_partials(self, spec: EngineSpec, state: EngineState) -> None:
        """None: let OpenMDAO complex-step it (R5)."""
        return None
