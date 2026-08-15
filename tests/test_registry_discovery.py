from __future__ import annotations

import pytest

from enginelab.core.errors import SolverConfigurationError
from enginelab.core.registry import discover, resolve_order


class _FakeEntryPoint:
    def __init__(self, name: str, loaded):
        self.name = name
        self._loaded = loaded

    def load(self):
        return self._loaded


class _SourceSolver:
    name = "source"
    requires = frozenset()
    provides = frozenset({"raw"})


class _TransformSolver:
    name = "transform"
    requires = frozenset({"raw"})
    provides = frozenset({"prepared"})


def test_discover_loads_entry_point_classes_and_instances(monkeypatch):
    """Registered classes are instantiated while instances are preserved."""
    instance = _TransformSolver()
    entry_points = [
        _FakeEntryPoint("source", _SourceSolver),
        _FakeEntryPoint("transform", instance),
    ]

    monkeypatch.setattr(
        "enginelab.core.registry.entry_points",
        lambda *, group: entry_points if group == "enginelab.solvers" else [],
    )

    found = discover()

    assert set(found) == {"source", "transform"}
    assert isinstance(found["source"], _SourceSolver)
    assert found["transform"] is instance


def test_discover_rejects_duplicate_solver_names(monkeypatch):
    """Two installed solvers with one public name must fail closed."""
    class DuplicateSolver:
        name = "duplicate"
        requires = frozenset()
        provides = frozenset()

    monkeypatch.setattr(
        "enginelab.core.registry.entry_points",
        lambda *, group: [
            _FakeEntryPoint("first", DuplicateSolver),
            _FakeEntryPoint("second", DuplicateSolver),
        ],
    )

    with pytest.raises(SolverConfigurationError, match="two solvers registered"):
        discover()


def test_discovered_solvers_can_be_ordered_by_the_registry(monkeypatch):
    """Discovery output participates in the same deterministic dependency graph."""
    monkeypatch.setattr(
        "enginelab.core.registry.entry_points",
        lambda *, group: [
            _FakeEntryPoint("transform", _TransformSolver),
            _FakeEntryPoint("source", _SourceSolver),
        ],
    )

    ordered = resolve_order(discover().values())

    assert [solver.name for solver in ordered] == ["source", "transform"]
