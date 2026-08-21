"""Assembled OpenMDAO groups.

Ordering comes from ``core.registry.resolve_order``, not from the sequence the
subsystems happen to be added in: OpenMDAO propagates derivatives through the
connections, and the connections come from ``requires``/``provides``.

When the chamber-pressure cycle of section 6 arrives, it gets an
``om.NewtonSolver`` (or ``om.NonlinearBlockGS(use_aitken=True)`` if Newton
stalls) wrapped around the participants -- never a hand-written iteration (R8).
"""

from __future__ import annotations

from typing import Any

import openmdao.api as om

from enginelab.core.registry import resolve_order
from enginelab.core.schema import EngineSpec
from enginelab.coupling.om_bridge import SolverComponent

__all__ = ["build_tier0_group", "TIER0_SPEC_INPUTS"]

#: EngineSpec fields the optimizer drives, as OpenMDAO input name -> dotted path.
#: Only what the Tier-0 chain actually reads; the rest stay fixed on the spec.
#:
#: ``mr_ratio`` became live when the CEA surrogate landed. Before that, gamma and
#: c* were constants the caller typed on the spec, so mixture ratio moved nothing
#: and exposing it would have handed the optimizer a design direction with an
#: identically zero gradient. It now drives every chamber property and therefore
#: Isp and thrust -- which is the whole point of computing properties rather than
#: being told them.
TIER0_SPEC_INPUTS = {
    "p_c": "p_c",
    "mr_ratio": "mr_ratio",
    "eps": "geometry.eps",
    "area_throat": "area_throat",
}


def build_tier0_group(spec: EngineSpec) -> om.Group:
    """Assemble the Tier-0 chain as an embeddable ``om.Group``.

    A consumer already on OpenMDAO adds this as a subsystem, and derivatives flow
    through the whole vehicle model rather than the engine being a black box
    inside it.
    """
    from enginelab.physics.chemistry.frozen import FrozenChemistry
    from enginelab.physics.nozzle.tier0_isentropic import IsentropicNozzle

    solvers = resolve_order(
        (FrozenChemistry(), IsentropicNozzle()),
        available=TIER0_SPEC_INPUTS,
    )

    group = om.Group()
    for solver in solvers:
        # Each component takes only the spec inputs it actually reads, so the
        # Jacobian stays as sparse as the physics is.
        spec_inputs = {
            name: path
            for name, path in TIER0_SPEC_INPUTS.items()
            if name in _spec_fields_used(solver)
        }
        # Correction factors default to 1.0 -- uncalibrated, and saying so. They
        # are exposed as inputs so a consumer can drive them from a calibration
        # fit; without this a calibrated model is reachable through
        # api.evaluate(initial=...) but not through this surface.
        factors = {name: 1.0 for name in getattr(solver, "calibration_factors", ())}
        group.add_subsystem(
            solver.name.replace(".", "_"),
            SolverComponent(
                solver=solver, spec=spec, spec_inputs=spec_inputs, factors=factors
            ),
            promotes=["*"],
        )
    return group


def _spec_fields_used(solver: Any) -> frozenset[str]:
    """Which optimizer-driven spec fields a solver reads.

    Declared per solver rather than inferred: inferring it would mean parsing the
    solver body, and a wrong answer here silently drops a derivative path.
    """
    return frozenset(getattr(solver, "spec_requires", frozenset()))
