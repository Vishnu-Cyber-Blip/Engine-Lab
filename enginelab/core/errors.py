"""Exception types for this package.

**None of these may be raised from inside a solver.** R1 is categorical: a solver
returns a finite ``EngineState`` with ``converged=False`` for every input,
including physically absurd ones, because a gradient optimizer deliberately
evaluates infeasible designs to find constraint boundaries. An exception thrown
there does not read as an error, it reads as a hang, and the run stalls
permanently.

These exist for the two places where failing loudly is correct:

* **The boundary.** ``api.evaluate`` validating a spec, before any solving.
* **Setup.** Wiring, registry discovery, a missing optional dependency -- all
  resolved once, before the optimizer starts.

The rule checker enforces this: ``raise`` inside a differentiated module is a
violation, and the facade modules where these are raised are not differentiated.
"""

from __future__ import annotations

__all__ = [
    "EngineLabError",
    "MissingExtraError",
    "SpecValidationError",
    "SolverConfigurationError",
    "DependencyCycleError",
]


class EngineLabError(Exception):
    """Base class for every error this package raises."""


class MissingExtraError(EngineLabError, ImportError):
    """An optional dependency is needed but not installed.

    Subclasses ``ImportError`` so that consumers can catch it with the exception
    they would already be catching around an optional import.
    """

    def __init__(self, package: str, extra: str, purpose: str) -> None:
        self.package = package
        self.extra = extra
        self.purpose = purpose
        super().__init__(
            f"{purpose} requires {package!r}, which is not installed.\n"
            f"Install it with:  pip install enginelab[{extra}]"
        )


class SpecValidationError(EngineLabError, ValueError):
    """A spec was rejected at the public boundary, before any solving."""


class SolverConfigurationError(EngineLabError):
    """Solvers could not be assembled: a missing provider, a duplicate, a bad graph."""


class DependencyCycleError(SolverConfigurationError):
    """The solver graph contains a cycle that was not declared as one.

    Not every cycle is an error. The chamber-pressure loop in CLAUDE.md section 6
    is a real physical cycle and MUST be handed to ``om.NewtonSolver`` or
    ``om.NonlinearBlockGS`` rather than unrolled by hand (R8). This is raised
    when a cycle appears where the caller asked for a strict ordering.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        chain = " -> ".join([*cycle, cycle[0]]) if cycle else "<empty>"
        super().__init__(
            f"solver dependency cycle: {chain}\n"
            "If this cycle is physical, wrap the participants in "
            "om.NewtonSolver (or om.NonlinearBlockGS with use_aitken=True) "
            "rather than unrolling it by hand -- see CLAUDE.md R8."
        )
