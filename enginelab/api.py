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
from typing import Any, Iterable, cast

from enginelab.core.errors import MissingExtraError, SpecValidationError
from enginelab.core.schema import DESIGN_VARIABLES, DesignVariable, EngineSpec
from enginelab.core.state import EngineState

__all__ = [
    "__version__",
    "evaluate",
    "geometry",
    "as_om_group",
    "optimize",
    "design_variables",
]

__version__ = "0.1.0.dev0"

# A library configures no handlers; the consumer decides where output goes.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

#: Relative disagreement between the spec's ``mr_stoich`` and the value CEA
#: reported at fit time, above which the mismatch is warned about. Loose enough
#: that quoting a published 3.4 against CEA's 3.403149 stays quiet; tight enough
#: that a genuinely different stoichiometry does not.
MR_STOICH_TOLERANCE = 0.01


def _tier0_solvers() -> tuple[Any, ...]:
    """The Tier-0 chain. Imported here so the module stays cheap to import."""
    from enginelab.physics.chemistry.frozen import FrozenChemistry
    from enginelab.physics.nozzle.tier0_isentropic import IsentropicNozzle

    return (FrozenChemistry(), IsentropicNozzle())


def _require_properties(spec: EngineSpec) -> None:
    """Check the propellant pair can be evaluated, before any solving starts.

    Raising here is correct and is not in tension with R1. The propellant pair is
    **categorical and FIXED** during optimization (section 9), so an unfitted pair
    cannot appear part-way through a run -- it is a setup error, and setup is one
    of the two places ``core/errors.py`` sanctions raising. R1 governs the
    continuous design space, where the surrogate is finite everywhere.

    Skipped entirely when the caller supplied ``gas``: an override needs no fitted
    table, which is what makes an unfitted propellant usable at all.

    Also warns on a stoichiometry mismatch. ``mr_ratio`` is a fraction of
    ``mr_stoich`` (R9), so if the spec's denominator disagrees with the one CEA
    reported when the pair was fitted, the actual mixture silently shifts and
    every downstream number moves with it. Checked **here** rather than in the
    solver for two reasons: it is a comparison of fixed categorical constants, so
    re-running it on every one of 10^4 evaluations buys nothing; and a float
    comparison inside a differentiated module is an R3 branch that would need an
    exemption to exist at all.
    """
    if spec.propellant.gas is not None:
        return
    from enginelab.props.surrogate import mr_stoich_of, resolve_pair

    pair = resolve_pair(spec.propellant.oxidiser, spec.propellant.fuel)

    fitted = mr_stoich_of(pair)
    if abs(spec.propellant.mr_stoich - fitted) / fitted > MR_STOICH_TOLERANCE:
        logger.warning(
            "mr_stoich=%.6g on the spec differs from the %.6g CEA reported when "
            "%s was fitted. mr_ratio is a fraction of this number, so the actual "
            "mixture ratio is shifted by %.1f%% from what you asked for.",
            spec.propellant.mr_stoich,
            fitted,
            pair,
            100.0 * abs(spec.propellant.mr_stoich - fitted) / fitted,
        )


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
    Gamma, molar mass, chamber temperature and ideal c* come from a surrogate
    fitted offline to NASA CEA, and are labelled ``predicted``. Supplying
    ``PropellantSpec.gas`` overrides them, and everything derived from an override
    is labelled ``correlated`` instead -- this package cannot vouch for a number
    it did not compute.

    The nozzle relations remain first-principles isentropic theory. What is still
    *not* done is section 11.1: no result here has yet been checked against a
    published engine, so ``predicted`` means "derived from physics", not
    "validated".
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
    _require_properties(spec)

    state = initial if initial is not None else EngineState()
    for solver in _tier0_solvers():
        state = solver.solve(spec, state)
    return state


def geometry(spec: EngineSpec, refine: int = 1) -> dict[str, Any]:
    """The wall profile and channel layout, for a geometry kernel to build from.

    Returns **plain Python floats and lists** -- no ``EngineState``, no numpy, no
    internal dataclass -- so it crosses R10 cleanly and serialises straight to
    JSON for a kernel that is not written in Python.

    Parameters
    ----------
    spec
        A validated ``EngineSpec``.
    refine
        Multiplier on the station count. ``1`` gives 200 stations; raise it to
        check that whatever you build from this is insensitive to the
        discretisation (section 11.4).

    Returns
    -------
    dict
        ``x``, ``r_hot``, ``r_cold``, ``channel_width``, ``channel_height`` and
        ``land_width`` are parallel lists of the same length. ``x`` runs from the
        **injector face at 0** toward the exit. Lengths are metres.

    Notes
    -----
    **This is a one-shot handoff, not an evaluation path.** Section 7 locks
    integration to direct Python import specifically to keep a serialising
    boundary out of the optimizer loop, which is crossed 10^4-10^5 times per run
    and where JSON would destroy both the gradients and the runtime. Geometry is
    crossed **once per accepted design**, so writing it to a file for another
    process is fine here and only here.

    A geometry kernel must therefore never sit *inside* an optimization loop.
    Drive the design with ``evaluate`` or ``as_om_group``, and call this on the
    designs that survive.

    **What this is not.** These are exact analytic curves, so they are
    ``predicted`` in section 13's sense -- derived from geometry, not measured.
    That says nothing about whether the engine works: no thermal or fluid
    physics has run, so the channel layout here is *shape only* and carries no
    claim that the wall survives or that the coolant fits through it.
    """
    if not isinstance(spec, EngineSpec):
        raise SpecValidationError(
            f"expected an EngineSpec, got {type(spec).__name__}. "
            "Build one with EngineSpec(...) or EngineSpec.from_quantities(...)."
        )

    from enginelab.physics.geometry.contour import build_contour

    contour = build_contour(spec, refine=refine)

    # Contour fields are `Numeric`, because they are genuinely complex during a
    # complex-step pass. At this boundary they are real, and a consumer outside
    # Python needs plain floats -- numpy scalars do not survive json.dumps.
    def as_float(value: Any) -> float:
        return float(cast(float, value))

    def as_list(values: Any) -> list[float]:
        return [float(v) for v in values]

    return {
        "x": as_list(contour.x),
        "r_hot": as_list(contour.r_hot),
        "r_cold": as_list(contour.r_cold),
        "channel_width": as_list(contour.channel_width),
        "channel_height": as_list(contour.channel_height),
        "land_width": as_list(contour.land_width),
        "x_throat": as_float(contour.x_throat),
        "r_throat": as_float(contour.r_throat),
        "r_chamber": as_float(contour.r_chamber),
        "r_exit": as_float(contour.r_exit),
        "l_total": as_float(contour.l_total),
        # Rounded here and ONLY here: R3 keeps the count continuous through every
        # solver, because rounding a design variable mid-model puts a staircase in
        # the gradient. Output serialisation is where it becomes an integer.
        "n_channels": int(spec.channels.n_channels_manufactured),
        "units": "m",
        "confidence": "predicted",
        "contour_kind": "cone" if spec.geometry.theta_n is None else "rao-parabola",
        # True when l_star leaves no room for a cylindrical chamber section. The
        # profile is still valid and closed; the chamber is just all contraction.
        "chamber_degenerate": bool(contour.chamber_degenerate),
    }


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
