"""The solver protocol. Everything under ``physics/`` implements this.

``requires`` and ``provides`` are what make the graph orderable and cycle
detection possible (``core/registry.py``), so they are part of the contract
rather than documentation.

**The known physical cycle** -- and it MUST NOT be hand-unrolled::

    chamber pressure -> hot gas properties -> Bartz h -> wall heat flux
        -> coolant temperature rise -> coolant properties -> channel pressure drop
        -> required feed pressure -> injector delta-p -> chamber pressure

Wrap the participants in ``om.NewtonSolver``, or ``om.NonlinearBlockGS`` with
``use_aitken=True`` if Newton will not converge (R8). Writing a
``while not converged:`` loop spanning more than one solver is the thing R8
exists to prevent.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from enginelab.core.schema import EngineSpec
from enginelab.core.state import EngineState

__all__ = ["Solver", "Fidelity"]

#: Fidelity tiers (section 8).
#:
#: 0  algebraic: ideal rocket theory, Bartz, correlations   ~10 ms
#: 1  1D marched: MOC nozzle, regen with real fluid props   1-10 s
#: 2  2D axisymmetric conjugate heat transfer               minutes
#: 3  3D CFD -- MUST stay outside the optimization loop     hours
Fidelity = int


@runtime_checkable
class Solver(Protocol):
    """One physics model at one fidelity.

    Implementations are pure: they read a spec and a state and return a new
    state. No mutation, no hidden state between calls, no I/O in ``solve``.
    That is what R3 requires for complex-step, and it is also what would make a
    later move to JAX reverse-mode mechanical rather than a rewrite.
    """

    #: Unique across every installed package. Used as the registry key.
    name: str

    #: Bumped on any deliberate behaviour change. Note that the cache does not
    #: rely on this being maintained -- it hashes the source closure too
    #: (``core/cache.py``) -- but it remains the human-readable signal.
    version: str

    #: 0=algebraic 1=1D-marched 2=2D-FEM 3=3D-CFD
    fidelity: Fidelity

    #: EngineState keys read. Used to order the graph and to detect cycles.
    requires: frozenset[str]

    #: EngineState keys written. Two solvers providing the same key is an error.
    provides: frozenset[str]

    #: EngineSpec fields the optimizer drives that this solver reads, e.g.
    #: ``{"p_c", "eps"}``. Declared rather than inferred from the body: inferring
    #: it would mean parsing the source, and a wrong answer silently drops a
    #: derivative path, which is the kind of bug that shows up as a mysteriously
    #: flat design direction rather than as an error.
    spec_requires: frozenset[str]

    #: Correction factors this solver reads from the state (section 8), e.g.
    #: ``{"eta_cstar"}``. Declared rather than discovered, because the OpenMDAO
    #: bridge must expose them as inputs at setup time: an undeclared factor is
    #: pinned at its default on that surface while ``api.evaluate(initial=...)``
    #: honours it, and the two public surfaces then disagree silently.
    calibration_factors: frozenset[str]

    #: ``{key: QuantityMeta}`` for everything in ``provides``, declared once as a
    #: class attribute. ``solve`` builds its returned metadata from this, and the
    #: bridge reads it to tag OpenMDAO variables -- so section 13's confidence
    #: labels survive on both surfaces and there is no second copy to drift.
    #: Per-evaluation provenance (which propellant, which factor value) is filled
    #: in by ``solve``; units and confidence are static and live here.
    OUTPUT_META: dict[str, object]

    def solve(self, spec: EngineSpec, state: EngineState) -> EngineState:
        """Advance the state.

        **MUST always return. MUST NOT raise into the optimizer (R1).**

        A gradient optimizer deliberately evaluates infeasible designs to locate
        constraint boundaries, so this will be called with physically absurd
        input. On non-convergence, return the last finite iterate with
        ``state.as_failed(residual, fallback_source)`` -- not NaN, which poisons
        the line search, and not a large penalty constant, whose zero gradient
        the optimizer reads as convergence.

        Every quantity written MUST carry a ``QuantityMeta`` recording its units,
        its confidence label, and an uncertainty band where one is known
        (section 13).
        """
        ...

    def compute_partials(
        self, spec: EngineSpec, state: EngineState
    ) -> dict[tuple[str, str], float] | None:
        """Analytic partials, or ``None`` to let OpenMDAO use complex-step.

        Return ``None`` unless profiling showed a need. Complex-step is machine
        precision with no step-size tuning, and its code requirements are
        identical to R3, which is mandatory anyway. Hand-written partials must be
        verified against ``check_partials`` (R5).
        """
        ...
