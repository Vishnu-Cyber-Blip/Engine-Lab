"""The core spine: state, schema, registry, cache."""

from __future__ import annotations

import sys
import textwrap

import pytest
from pydantic import ValidationError

from enginelab.core.cache import (
    cache_key,
    module_closure,
    solver_fingerprint,
    source_fingerprint,
    spec_fingerprint,
)
from enginelab.core.errors import DependencyCycleError, SolverConfigurationError
from enginelab.core.registry import resolve_order
from enginelab.core.schema import DESIGN_VARIABLES, ChannelSpec, GeometrySpec
from enginelab.core.state import EngineState, QuantityMeta
from enginelab.core.units import Q_, to_si, ureg


# ---------------------------------------------------------------------------
# EngineState
# ---------------------------------------------------------------------------


def test_with_values_never_mutates():
    """R3 bans in-place mutation: complex-step dies the moment a complex value is
    written into a real store, and pure functions keep a JAX move mechanical."""
    original = EngineState().with_values({"a": 1.0})
    derived = original.with_values({"b": 2.0})
    assert "b" not in original
    assert original.get("a") == 1.0 and derived.get("a") == 1.0


def test_values_mapping_is_not_writable():
    state = EngineState().with_values({"a": 1.0})
    with pytest.raises(TypeError):
        state.values["a"] = 2.0


def test_complex_values_survive_the_container():
    """Complex-step passes complex numbers through the state between solvers."""
    state = EngineState().with_values({"x": complex(1.0, 1e-30)})
    assert state.get("x").imag == 1e-30


def test_as_failed_keeps_the_last_iterate():
    """R1: not NaN, which poisons the line search, and not a penalty constant,
    whose zero gradient reads as convergence."""
    failed = EngineState().with_values({"isp": 300.0}).as_failed(1e-3, "tier0")
    assert failed.converged is False
    assert failed.get("isp") == 300.0
    assert failed.residual == 1e-3
    assert failed.fallback_source == "tier0"


def test_missing_reports_unsatisfied_requires():
    state = EngineState().with_values({"gamma": 1.2})
    assert state.missing({"gamma", "c_star"}) == frozenset({"c_star"})


def test_band_is_none_when_no_uncertainty_was_recorded():
    """"Unrecorded" and "exact" are different answers (section 13)."""
    state = EngineState().with_values(
        {"isp": 300.0}, {"isp": QuantityMeta("s", "predicted")}
    )
    assert state.band("isp") is None


def test_band_brackets_the_value():
    state = EngineState().with_values(
        {"mass": 100.0}, {"mass": QuantityMeta("kg", "correlated", 0.30, "MER")}
    )
    assert state.band("mass") == pytest.approx((70.0, 130.0))


def test_overlapping_bands_mean_indistinguishable():
    """Section 13: designs whose bands overlap are equivalent, not ranked.

    Ranking two MER masses that differ by less than their +-30% is reading noise.
    """
    meta = {"mass": QuantityMeta("kg", "correlated", 0.30, "MER")}
    a = EngineState().with_values({"mass": 142.0}, meta)
    b = EngineState().with_values({"mass": 160.0}, meta)
    far = EngineState().with_values({"mass": 400.0}, meta)
    assert a.bands_overlap(b, "mass") is True
    assert a.bands_overlap(far, "mass") is False


def test_overlap_is_none_when_either_band_is_missing():
    a = EngineState().with_values({"m": 1.0}, {"m": QuantityMeta("kg", "correlated")})
    b = EngineState().with_values(
        {"m": 1.0}, {"m": QuantityMeta("kg", "correlated", 0.3)}
    )
    assert a.bands_overlap(b, "m") is None


def test_screening_only_quantities_are_identifiable():
    """Combustion instability is never predicted here; the checks are rules of thumb."""
    state = EngineState().with_values(
        {"chug_margin": 0.2, "isp": 300.0},
        {
            "chug_margin": QuantityMeta("", "screening_only", source="empirical guard"),
            "isp": QuantityMeta("s", "predicted"),
        },
    )
    assert state.screening_only() == frozenset({"chug_margin"})


def test_out_of_envelope_is_flagged():
    state = EngineState().with_values(
        {"eta": 0.9},
        {"eta": QuantityMeta("", "correlated", source="MFK", out_of_envelope=True)},
    )
    assert state.flagged_out_of_envelope() == frozenset({"eta"})


# ---------------------------------------------------------------------------
# Schema (R6, R9)
# ---------------------------------------------------------------------------


def test_every_design_variable_carries_a_scaling_reference():
    """R6: p_c ~ 1e7 and t_w ~ 1e-3 in one vector destroys the conditioning."""
    for dv in DESIGN_VARIABLES:
        assert dv.ref and dv.ref > 0.0, f"{dv.name} has no ref"
        assert dv.lower < dv.upper


def test_strictly_positive_variables_are_log_scaled():
    """R9: a logarithm removes the non-positive region and conditions the search."""
    logged = {dv.name for dv in DESIGN_VARIABLES if dv.log}
    assert {"p_c", "eps", "t_w", "area_throat"} <= logged


def test_channel_count_stays_continuous_in_the_model():
    """R3: rounding a design variable inside the model puts a staircase in the
    gradient. Round at output serialisation only."""
    channels = ChannelSpec(n_channels=112.4, w_frac=0.5, ar_ch=3.0, t_w=1e-3)
    assert channels.n_channels == 112.4
    assert channels.n_channels_manufactured == 112


def test_width_fraction_cannot_over_subscribe_the_circumference():
    """R9: the invalid state is unreachable rather than validated against.

    Free (channel_width, land_width, n_channels) can demand more circumference
    than exists. A fraction of the pitch cannot, so there is no check to write.
    """
    channels = ChannelSpec(n_channels=200.0, w_frac=0.8, ar_ch=8.0, t_w=1e-3)
    assert 0.0 < channels.w_frac < 1.0
    assert channels.land_fraction == pytest.approx(0.2)


def test_out_of_range_inputs_are_rejected_at_the_boundary():
    """Raising here is correct: this is the boundary, not a solver (R1)."""
    with pytest.raises(ValidationError):
        GeometrySpec(eps=1.0, l_star=1.1, eps_c=6.0, pct_bell=80.0)
    with pytest.raises(ValidationError):
        ChannelSpec(n_channels=112.0, w_frac=1.5, ar_ch=3.0, t_w=1e-3)


def test_specs_are_frozen(spec):
    with pytest.raises(ValidationError):
        spec.p_c = 3e6


def test_mixture_ratio_derives_from_the_stoichiometric_fraction(spec):
    assert spec.mixture_ratio == pytest.approx(spec.mr_ratio * 3.4)


# ---------------------------------------------------------------------------
# Units (R7)
# ---------------------------------------------------------------------------


def test_registry_is_the_application_registry():
    """A private UnitRegistry would make every Quantity from a consumer unusable."""
    import pint

    assert ureg is pint.get_application_registry()


def test_conversion_happens_at_the_boundary():
    assert to_si(Q_(20.0, "bar"), "Pa") == pytest.approx(2e6)
    assert to_si(5.0, "m") == 5.0  # bare floats are assumed already SI


def test_incompatible_units_are_rejected():
    with pytest.raises(Exception):
        to_si(Q_(20.0, "kelvin"), "Pa")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class _FakeSolver:
    def __init__(self, name, requires=(), provides=()):
        self.name = name
        self.requires = frozenset(requires)
        self.provides = frozenset(provides)


def test_ordering_follows_requires_and_provides():
    a = _FakeSolver("a", provides={"x"})
    b = _FakeSolver("b", requires={"x"}, provides={"y"})
    c = _FakeSolver("c", requires={"y"})
    assert [s.name for s in resolve_order([c, b, a])] == ["a", "b", "c"]


def test_ordering_is_deterministic_for_independent_solvers():
    """Non-deterministic order would make the content-addressed cache miss."""
    solvers = [_FakeSolver("z", provides={"z"}), _FakeSolver("a", provides={"a"})]
    assert [s.name for s in resolve_order(solvers)] == ["a", "z"]


def test_initially_available_keys_satisfy_requires():
    solver = _FakeSolver("a", requires={"p_c"}, provides={"isp"})
    assert [s.name for s in resolve_order([solver], available={"p_c"})] == ["a"]


def test_unprovided_requirement_fails_at_setup():
    """Better here, once, than mid-optimization."""
    with pytest.raises(SolverConfigurationError, match="no solver provides"):
        resolve_order([_FakeSolver("a", requires={"nobody_makes_this"})])


def test_duplicate_providers_are_rejected():
    with pytest.raises(SolverConfigurationError, match="provided by both"):
        resolve_order(
            [_FakeSolver("a", provides={"x"}), _FakeSolver("b", provides={"x"})]
        )


def test_cycle_is_detected_and_named():
    """A physical cycle belongs in om.NewtonSolver, not unrolled by hand (R8)."""
    a = _FakeSolver("a", requires={"y"}, provides={"x"})
    b = _FakeSolver("b", requires={"x"}, provides={"y"})
    with pytest.raises(DependencyCycleError) as exc:
        resolve_order([a, b])
    assert set(exc.value.cycle) == {"a", "b"}
    assert "NewtonSolver" in str(exc.value)


# ---------------------------------------------------------------------------
# Cache invalidation
# ---------------------------------------------------------------------------


def test_closure_follows_internal_imports():
    """core/schema.py imports core/units.py, so both belong in the key."""
    assert module_closure("enginelab.core.schema") == (
        "enginelab.core.schema",
        "enginelab.core.units",
    )


def test_closure_excludes_third_party_modules():
    """Hashing all of numpy on every call would cost more than the solve."""
    assert all(m.startswith("enginelab") for m in module_closure("enginelab.api"))


def test_spec_fingerprint_is_stable_and_discriminating(spec):
    assert spec_fingerprint(spec) == spec_fingerprint(spec.model_copy())
    assert spec_fingerprint(spec) != spec_fingerprint(
        spec.model_copy(update={"p_c": 3e6})
    )


def test_fingerprint_changes_when_a_DEPENDENCY_source_changes(tmp_path, monkeypatch):
    """The defect a version-string cache has.

    Editing a module a solver *imports* -- say the value of ``eps`` in
    core/smooth.py -- changes the answer without touching the solver or its
    declared version. A key built from ``Solver.version`` alone would keep
    serving the old result, silently, in a way that looks like the model not
    responding to the change.
    """
    pkg = tmp_path / "enginelab"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    dep = pkg / "dep.py"
    dep.write_text("VALUE = 1.0\n", encoding="utf-8")
    (pkg / "solver.py").write_text(
        textwrap.dedent(
            """
            from enginelab.dep import VALUE

            def solve(x):
                return x * VALUE
            """
        ),
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [m for m in sys.modules if m.startswith("enginelab")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    source_fingerprint.cache_clear()
    before = source_fingerprint("enginelab.solver")

    dep.write_text("VALUE = 2.0\n", encoding="utf-8")
    source_fingerprint.cache_clear()
    after = source_fingerprint("enginelab.solver")

    assert before != after, "editing an imported module must invalidate the cache"


def test_cache_key_covers_spec_solvers_and_fidelity(spec):
    class _S:
        name, version = "s", "1.0"

    a = cache_key(spec, [_S()], fidelity=0)
    assert a == cache_key(spec, [_S()], fidelity=0)
    assert a != cache_key(spec, [_S()], fidelity=1)
    assert a != cache_key(spec.model_copy(update={"p_c": 3e6}), [_S()], fidelity=0)


def test_solver_fingerprint_reflects_the_declared_version():
    class _S:
        name, version = "s", "1.0"

    class _T:
        name, version = "s", "2.0"

    assert solver_fingerprint(_S()) != solver_fingerprint(_T())


def test_cache_dir_is_never_the_working_directory(monkeypatch, tmp_path):
    """A library that litters a consumer's project is not reusable."""
    from enginelab.core import cache

    monkeypatch.delenv(cache.CACHE_DIR_ENV, raising=False)
    assert cache.cache_dir().is_absolute()
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path))
    assert cache.cache_dir() == tmp_path
