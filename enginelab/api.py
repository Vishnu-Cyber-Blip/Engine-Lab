"""The public surface. This is the only module a consuming project imports (R10).

Integration is by **direct Python import in the same environment** (section 7,
LOCKED). Never REST, CLI-plus-files, or subprocess: serialising through JSON
destroys gradient propagation across the boundary and adds per-evaluation
overhead that compounds across 10^4 evaluations.

Both surfaces are first-class, because this package targets more than one
consumer and cannot assume what any of them is built on:

* ``evaluate`` / ``optimize`` for a consumer driving it directly.
* ``as_om_group`` for a consumer already built on OpenMDAO, which embeds the
  result as a subsystem so derivatives flow through the whole vehicle model.

**Nothing heavy is imported at module scope.** OpenMDAO lives behind the ``[om]``
extra and CEA behind ``[cea]``, so importing them here would break the guarantee
that a no-extras install still runs Tier 0. They are imported inside the
functions that need them, failing with an error that names the missing extra.

What MUST NOT cross this boundary (R10): ``EngineState`` internals, solver
classes, ``pint.Quantity`` objects, raw library handles, or any OpenMDAO object
other than the returned ``Group``.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from enginelab.core.errors import MissingExtraError, SpecValidationError
from enginelab.core.schema import DESIGN_VARIABLES, DesignVariable, EngineSpec
from enginelab.core.state import EngineState

__all__ = ["__version__", "evaluate", "as_om_group", "optimize", "design_variables"]

__version__ = "0.1.0.dev0"

# A library configures no handlers; the consumer decides where output goes.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _tier0_solvers() -> tuple[Any, ...]:
    """The Tier-0 chain. Imported here so the module stays cheap to import."""
    from enginelab.physics.chemistry.frozen import FrozenChemistry
    from enginelab.physics.nozzle.tier0_isentropic import IsentropicNozzle

    return (FrozenChemistry(), IsentropicNozzle())


def design_variables() -> tuple[DesignVariable, ...]:
    """The continuous design variables, with bounds and R6 scaling references.

    Returned as plain tuples so a consumer can build its own optimizer problem
    without importing anything internal.
    """
    return DESIGN_VARIABLES


def evaluate(
    spec: EngineSpec,
    fidelity: int = 0,
    initial: EngineState | None = None,
) -> EngineState:
    """Evaluate an engine design and return its state.

    Parameters
    ----------
    spec
        A validated ``EngineSpec``. Validation happens here, at the boundary --
        raising is correct at this point because no optimizer is running yet.
    fidelity
        0 = algebraic (~10 ms). Higher tiers are not implemented yet.
    initial
        Seed state, e.g. carrying calibration factors (``eta_cstar``,
        ``eta_nozzle``). Defaults to empty, in which case factors default to 1.0
        and the result is explicitly uncalibrated.

    Returns
    -------
    EngineState
        Always finite, always returned. If a solver failed to converge the state
        carries ``converged=False`` with the last finite iterate, not NaN and not
        a penalty constant (R1).

    Notes
    -----
    Tier 0 currently takes gamma, molar mass and ideal c* from the spec rather
    than computing them, so results are only as good as those inputs and are
    labelled ``correlated``, not ``predicted``. The first regression validation
    against published engines arrives with ``props/cea.py``.
    """
    if not isinstance(spec, EngineSpec):
        raise SpecValidationError(
            f"expected an EngineSpec, got {type(spec).__name__}. "
            "Build one with EngineSpec(...) or EngineSpec.from_quantities(...)."
        )
    if fidelity != 0:
        raise NotImplementedError(
            f"fidelity={fidelity} is not implemented; only Tier 0 exists so far. "
            "Tier 1 (1D marched regen + MOC nozzle) is the next milestone."
        )

    state = initial if initial is not None else EngineState()
    for solver in _tier0_solvers():
        state = solver.solve(spec, state)
    return state


def as_om_group(spec_template: EngineSpec) -> Any:
    """Build an ``om.Group`` a consumer can embed as a subsystem.

    This is the better interface for a consumer already on OpenMDAO: derivatives
    flow through the whole vehicle model and the coupled solver converges engine
    and vehicle together, rather than the engine being a black box inside it.

    Raises
    ------
    MissingExtraError
        OpenMDAO is not installed. It is an optional extra so that a consumer
        wanting only a Tier-0 estimate does not have to install it.
    """
    try:
        import openmdao.api  # noqa: F401
    except ImportError as exc:
        raise MissingExtraError("openmdao", "om", "as_om_group()") from exc

    from enginelab.coupling.groups import build_tier0_group

    return build_tier0_group(spec_template)


def optimize(
    spec: EngineSpec,
    objective: str = "stage_gross_mass",
    design_vars: Iterable[str] | None = None,
    constraints: Any = None,
) -> Any:
    """Optimize an engine design.

    The objective is **locked** to minimising stage gross mass at fixed thrust
    and fixed delta-v budget (section 9). An optimizer needs one scalar, and Isp
    trades directly against thrust-to-weight -- only mission context resolves
    that trade, which is why thrust-to-weight is a constraint or a mass-model
    input here, never an objective.

    Not implemented yet: it needs the mass model and the coupled thermal solve,
    neither of which exists. Raising is better than returning something that
    looks like an optimum.
    """
    raise NotImplementedError(
        "optimize() needs the mass model (physics/mass) and the coupled regen "
        "solve (physics/cooling), which are not implemented yet. "
        "api.evaluate(spec, fidelity=0) works today."
    )
