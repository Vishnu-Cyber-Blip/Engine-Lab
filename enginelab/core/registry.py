"""Solver discovery and graph ordering.

Discovery goes through ``entry_points``, which is what makes this package
genuinely extensible: another project can register its own solver and have it
sorted into the graph without forking ``enginelab``.

.. warning::
   Scanning imports third-party code. ``entry_points`` discovery executes
   whatever a consumer has installed under the group, so it is not
   side-effect-free. Consumers are told this in the public API contract.

Ordering comes from each solver's ``requires``/``provides`` sets rather than a
hand-maintained list, so adding a solver cannot silently leave the graph in the
wrong order.

``core/`` imports nothing internal (R10), so this module cannot import the
``Solver`` protocol from ``physics/``. It works structurally instead, on anything
carrying ``name``/``requires``/``provides`` -- which ``physics.protocols.Solver``
does by construction.
"""

from __future__ import annotations

from importlib.metadata import entry_points
from typing import Iterable, Protocol, runtime_checkable

from enginelab.core.errors import DependencyCycleError, SolverConfigurationError

__all__ = ["SOLVER_GROUP", "SolverLike", "discover", "resolve_order"]

#: Entry-point group third-party solvers register under.
SOLVER_GROUP = "enginelab.solvers"


@runtime_checkable
class SolverLike(Protocol):
    """The part of the solver protocol the registry needs. See physics/protocols.py."""

    name: str
    requires: frozenset[str]
    provides: frozenset[str]


def discover(group: str = SOLVER_GROUP) -> dict[str, SolverLike]:
    """Load every registered solver, keyed by name.

    Imports third-party code -- see the module warning.
    """
    found: dict[str, SolverLike] = {}
    for ep in entry_points(group=group):
        solver = ep.load()
        instance = solver() if isinstance(solver, type) else solver
        name = getattr(instance, "name", ep.name)
        if name in found:
            raise SolverConfigurationError(
                f"two solvers registered under the name {name!r}; "
                "names must be unique across all installed packages"
            )
        found[name] = instance
    return found


def resolve_order(
    solvers: Iterable[SolverLike],
    available: Iterable[str] = (),
) -> tuple[SolverLike, ...]:
    """Order solvers so each one's ``requires`` are satisfied before it runs.

    ``available`` is what the initial ``EngineState`` already carries.

    Raises
    ------
    SolverConfigurationError
        A required key is provided by nobody. Better to fail here, at setup, than
        to have a solver discover the gap mid-optimization.
    DependencyCycleError
        A cycle that was not declared as one. Physical cycles -- notably the
        chamber-pressure loop in section 6 -- must go to ``om.NewtonSolver`` or
        ``om.NonlinearBlockGS`` rather than being unrolled here (R8).
    """
    pending = list(solvers)
    producers: dict[str, str] = {}
    for solver in pending:
        for key in solver.provides:
            if key in producers:
                raise SolverConfigurationError(
                    f"{key!r} is provided by both {producers[key]!r} and "
                    f"{solver.name!r}; the graph is ambiguous"
                )
            producers[key] = solver.name

    have = set(available)
    unsatisfiable = {
        key
        for solver in pending
        for key in solver.requires
        if key not in have and key not in producers
    }
    if unsatisfiable:
        raise SolverConfigurationError(
            "no solver provides: " + ", ".join(sorted(unsatisfiable))
        )

    ordered: list[SolverLike] = []
    remaining = list(pending)
    while remaining:
        ready = [s for s in remaining if not (s.requires - have)]
        if not ready:
            raise DependencyCycleError(_shortest_cycle(remaining, producers, have))
        # Deterministic order among independent solvers keeps runs reproducible
        # and keeps the content-addressed cache hitting.
        ready.sort(key=lambda s: s.name)
        for solver in ready:
            ordered.append(solver)
            have |= set(solver.provides)
            remaining.remove(solver)

    return tuple(ordered)


def _shortest_cycle(
    blocked: list[SolverLike],
    producers: dict[str, str],
    have: set[str],
) -> tuple[str, ...]:
    """Recover one concrete cycle, so the error names the loop it found."""
    by_name = {s.name: s for s in blocked}
    edges = {
        s.name: {
            producers[key]
            for key in s.requires
            if key not in have and producers.get(key) in by_name
        }
        for s in blocked
    }

    for start in sorted(edges):
        path: list[str] = []
        seen: set[str] = set()
        node = start
        while node not in seen:
            seen.add(node)
            path.append(node)
            nxt = sorted(edges.get(node, ()))
            if not nxt:
                break
            node = nxt[0]
        if node in path:
            return tuple(path[path.index(node) :])

    return tuple(sorted(by_name))
