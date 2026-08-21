"""The property surrogate: accuracy, differentiability, and honest labelling.

The tests that matter most here are the ones that would catch a *silent* failure:
a derivative that is quietly zero (R5's worst mode), a fit that drifts past its
own recorded tolerance, or a number that keeps the ``predicted`` label after
somebody typed it in by hand.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from enginelab import api
from enginelab.core.errors import SpecValidationError
from enginelab.core.schema import (
    ChannelSpec,
    EngineSpec,
    GasProperties,
    GeometrySpec,
    PropellantSpec,
)
from enginelab.props import surrogate
from enginelab.props._fitted import ACCURACY, TABLES, WORST_REL

PAIRS = sorted(TABLES)
QUANTITIES = ("c_star", "t_c", "mw", "gamma")


# --------------------------------------------------------------------------
# The basis: two independent implementations, checked against each other
# --------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [0, 1, 2, 6, 16])
def test_recurrence_matches_numpys_chebvander(degree):
    """``surrogate.chebyshev_basis`` reimplements what ``props/fit.py`` fits with.

    They are deliberately separate: the fitter may use numpy's real-only
    ``chebvander``, while the evaluator needs a recurrence that survives complex
    input. Since the fit's coefficients are only meaningful against the basis
    that produced them, a divergence here would corrupt every value silently --
    so it is checked rather than assumed.
    """
    x = np.linspace(-1.25, 1.25, 41)
    theirs = np.polynomial.chebyshev.chebvander(x, degree)
    ours = np.array([surrogate.chebyshev_basis(xi, degree) for xi in x])
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------
# R5: the derivative has to be real, and it has to be right
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("quantity", QUANTITIES)
def test_complex_step_matches_central_difference(pair, quantity):
    """Complex-step through the surrogate agrees with a central difference.

    This is the check that catches a silently zero derivative -- the failure R5
    calls the worst available, because nothing raises and the optimizer simply
    sees a flat direction.
    """
    p_c, mr = 3.0e6, 0.8
    step, delta = 1e-20, 1e-6

    def value(pc, r):
        return getattr(surrogate.chamber(pair, pc, r), quantity)

    for name, seed in (("p_c", (complex(p_c, step), mr)), ("mr_ratio", (p_c, complex(mr, step)))):
        cs = value(*seed).imag / step
        if name == "p_c":
            fd = (value(p_c + delta * p_c, mr) - value(p_c - delta * p_c, mr)) / (2 * delta * p_c)
        else:
            fd = (value(p_c, mr + delta) - value(p_c, mr - delta)) / (2 * delta)
        assert cs != 0.0, f"d({quantity})/d({name}) is identically zero"
        assert abs(cs / fd - 1.0) < 1e-6, f"d({quantity})/d({name}): cs={cs} fd={fd}"


# --------------------------------------------------------------------------
# R1: finite for every input, including absurd ones
# --------------------------------------------------------------------------


@settings(max_examples=300, deadline=None)
@given(
    pair=st.sampled_from(PAIRS),
    # Deliberately far outside the fitted box. A gradient optimizer probes
    # infeasible designs to locate constraint boundaries, and the surrogate has
    # to answer there rather than stall the run.
    p_c=st.floats(min_value=1e-6, max_value=1e12, allow_nan=False, allow_infinity=False),
    mr_ratio=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_always_finite_far_outside_the_fitted_box(pair, p_c, mr_ratio):
    """R1 is categorical. Without the ±1.25 confinement this overflows to inf."""
    props = surrogate.chamber(pair, p_c, mr_ratio)
    for name in QUANTITIES:
        value = getattr(props, name)
        assert np.isfinite(value), f"{name} = {value} at p_c={p_c}, mr_ratio={mr_ratio}"


@settings(max_examples=200, deadline=None)
@given(
    pair=st.sampled_from(PAIRS),
    p_c=st.floats(min_value=1e-6, max_value=1e12),
    mr_ratio=st.floats(min_value=-50.0, max_value=50.0),
)
def test_outputs_stay_physically_admissible(pair, p_c, mr_ratio):
    """Positivity and ``gamma > 1`` hold by construction, not by checking.

    The fit is in ``log`` variables and ``log(gamma - 1)``, so these come back
    through ``exp`` and ``1 + exp``. That is R9 applied to an output space: the
    invalid region is unreachable rather than rejected afterwards. It matters
    because ``GasProperties`` declares ``gamma`` with ``Field(gt=1.0)`` -- an
    extrapolated fit that undershot would produce a spec failing its own schema.
    """
    props = surrogate.chamber(pair, p_c, mr_ratio)
    assert props.c_star > 0.0
    assert props.t_c > 0.0
    assert props.mw > 0.0
    assert props.gamma > 1.0


def test_gamma_never_reaches_exactly_one():
    """``gamma == 1`` is a zero in every ``(gamma - 1)`` denominator downstream.

    A regression test for a real defect, found by the hypothesis probe above at
    ``mr_ratio = 0``. Gamma is rebuilt as ``1 + exp(P)``, and deep in the confined
    extrapolation ``exp(P)`` reaches ~1e-57 -- which does not underflow, but *is*
    absorbed by the addition, since it sits eight orders below the 2.2e-16 spacing
    of 1.0. The surrogate stayed finite; ``tier0_isentropic`` then produced
    ``sqrt(inf * 0)``. The failure was one module away from the cause, which is
    why the chain test below matters as much as this one.
    """
    for pair in PAIRS:
        for mr_ratio in (-40.0, -1.0, 0.0, 0.05):
            gamma = surrogate.chamber(pair, 9.3e6, mr_ratio).gamma
            assert gamma > 1.0, f"{pair} at mr_ratio={mr_ratio}: gamma={gamma!r}"
            assert gamma - 1.0 > 0.0, "the excess must survive the addition"


@st.composite
def surrogate_design_points(draw) -> EngineSpec:
    """A spec from the section 9 box with ``gas`` unset, so CEA supplies it.

    Built as a strategy rather than from a fixture, matching ``test_tier0.py``:
    hypothesis does not reset function-scoped fixtures between examples, and the
    health check that says so is right to.
    """
    return EngineSpec(
        thrust_target=draw(st.floats(1e3, 2e6)),
        p_c=draw(st.floats(5e5, 1e7)),
        area_throat=draw(st.floats(1e-4, 1.0)),
        mr_ratio=draw(st.floats(0.3, 1.2)),
        dp_inj_frac=draw(st.floats(0.15, 0.35)),
        p_ambient=draw(st.floats(0.0, 101325.0)),
        propellant=PropellantSpec(
            fuel="RP-1", oxidiser="LOX", mr_stoich=3.403149, gas=None
        ),
        geometry=GeometrySpec(
            eps=draw(st.floats(3.0, 200.0)),
            l_star=draw(st.floats(0.6, 1.5)),
            eps_c=draw(st.floats(2.0, 10.0)),
            pct_bell=draw(st.floats(60.0, 100.0)),
        ),
        channels=ChannelSpec(
            n_channels=draw(st.floats(40.0, 200.0)),
            w_frac=draw(st.floats(0.3, 0.8)),
            ar_ch=draw(st.floats(1.0, 8.0)),
            t_w=draw(st.floats(5e-4, 3e-3)),
        ),
    )


@given(surrogate_design_points())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_whole_tier0_chain_stays_finite_on_the_surrogate(design):
    """R1 across the assembled chain, not just the surrogate in isolation.

    The gamma defect above was invisible here until it was not: the surrogate
    returned a finite 1.0 and the *nozzle* produced the NaN. Finiteness has to be
    asserted where the optimizer actually reads, which is the end of the chain.

    ``test_tier0.py`` already property-tests this chain, but only through the
    caller-supplied override path -- so every one of its gammas came from a
    bounded strategy and none of them could ever have been 1.0.
    """
    result = api.evaluate(design)
    for key in ("gamma", "c_star", "isp", "thrust", "thrust_residual", "mach_exit"):
        value = result.get(key)
        assert np.isfinite(value), f"{key} = {value} for {design.p_c=}, {design.mr_ratio=}"


def test_confinement_leaves_the_fitted_box_untouched():
    """The ±1.25 confinement must not perturb any admissible design.

    Measured at 1.5 ulps, which propagates to ~8.5e-14 relative -- seven orders
    below the best recorded fit accuracy. Asserted loosely at 1e-10 so this
    catches a real regression without being a float-noise tripwire.
    """
    pc_lo, pc_hi, mr_lo, mr_hi = TABLES["LOX/RP-1"]["box"]
    for frac in np.linspace(0.0, 1.0, 21):
        p_c = float(np.exp(np.log(pc_lo) + frac * (np.log(pc_hi) - np.log(pc_lo))))
        unconfined = (2.0 * np.log(p_c) - (np.log(pc_lo) + np.log(pc_hi))) / (
            np.log(pc_hi) - np.log(pc_lo)
        )
        confined = surrogate._to_unit(p_c, pc_lo, pc_hi, log=True)
        assert abs(confined - unconfined) < 1e-10


def test_out_of_envelope_is_flagged_not_rejected():
    """Section 8: an out-of-envelope query is answered *and* labelled."""
    inside = surrogate.chamber("LOX/RP-1", 2.0e6, 0.8)
    outside = surrogate.chamber("LOX/RP-1", 2.0e8, 0.8)
    assert inside.out_of_envelope is False
    assert outside.out_of_envelope is True
    assert np.isfinite(outside.c_star)


# --------------------------------------------------------------------------
# The fit has to still be as good as it says it is
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pair", PAIRS)
def test_surrogate_matches_cea_within_its_recorded_tolerance(pair):
    """The surrogate reproduces rocketcea to the tolerance stored beside it.

    The tolerance is **read from ``_fitted.py``**, not restated here. A
    regenerated fit that quietly got worse would therefore still have to record
    that it got worse, which is the point -- a hand-copied threshold in a test is
    a number nobody updates.

    Skipped where rocketcea is unavailable: it ships win_amd64 wheels only, so on
    Linux and macOS it needs gfortran. CI runs this on the Windows row.
    """
    rocketcea = pytest.importorskip("rocketcea")
    del rocketcea
    from enginelab.props.cea import CEASource

    cea = CEASource()
    pc_lo, pc_hi, mr_lo, mr_hi = TABLES[pair]["box"]
    rng = np.random.default_rng(11)
    samples = 60
    p_cs = np.exp(rng.uniform(np.log(pc_lo), np.log(pc_hi), samples))
    mrs = rng.uniform(mr_lo, mr_hi, samples)

    for p_c, mr_ratio in zip(p_cs, mrs):
        got = surrogate.chamber(pair, float(p_c), float(mr_ratio))
        want = cea.chamber(pair, float(p_c), float(mr_ratio))
        for name in QUANTITIES:
            tolerance = ACCURACY[pair][name]["max_rel"]
            a, b = getattr(got, name), getattr(want, name)
            # 1.5x headroom: the recorded figure is a max over a *different*
            # random validation sample, so a new draw can land slightly worse
            # without the fit having changed at all.
            assert abs(a / b - 1.0) <= 1.5 * tolerance, (
                f"{pair} {name} at p_c={p_c:.4g}, mr_ratio={mr_ratio:.4g}: "
                f"{a:.6g} vs {b:.6g}, recorded tolerance {tolerance:.3e}"
            )


def test_recorded_accuracy_is_worse_at_the_soot_kink_than_away_from_it():
    """The LOX/RP-1 residual is concentrated at the condensed-carbon boundary.

    Not a performance assertion -- a documentation one. If a future fit ever made
    these equal, the claim in ``props/fit.py`` about *why* the error is there
    would have quietly become false.
    """
    accuracy = ACCURACY["LOX/RP-1"]
    for name in QUANTITIES:
        assert accuracy[name]["max_rel"] > accuracy[name]["max_rel_above_kink"]
    assert WORST_REL["N2O4/MMH"] < WORST_REL["LOX/RP-1"] / 100.0


# --------------------------------------------------------------------------
# Section 13: the label follows the source
# --------------------------------------------------------------------------


def test_surrogate_values_are_labelled_predicted(spec_surrogate):
    result = api.evaluate(spec_surrogate)
    for key in ("gamma", "mw", "t_c", "c_star"):
        assert result.confidence_of(key) == "predicted"
    assert "CEA surrogate" in result.meta["gamma"].source


def test_caller_supplied_values_are_labelled_correlated(spec):
    """An override is ``correlated`` however good it is.

    The label describes provenance, not quality: this package did not compute the
    number and cannot vouch for it.
    """
    result = api.evaluate(spec)
    for key in ("gamma", "mw", "t_c", "c_star"):
        assert result.confidence_of(key) == "correlated"
    assert "override" in result.meta["gamma"].source


def test_the_label_actually_flips_between_the_two_paths(spec, spec_surrogate):
    """One spec, one field changed, opposite labels. Guards against a constant."""
    assert api.evaluate(spec).confidence_of("gamma") == "correlated"
    assert api.evaluate(spec_surrogate).confidence_of("gamma") == "predicted"


# --------------------------------------------------------------------------
# Boundary behaviour
# --------------------------------------------------------------------------


def test_unfitted_pair_is_rejected_at_the_boundary(spec_surrogate):
    """Raising is correct here: the pair is categorical, so this is setup."""
    unfitted = spec_surrogate.model_copy(
        update={
            "propellant": PropellantSpec(
                fuel="LH2", oxidiser="LOX", mr_stoich=8.0, gas=None
            )
        }
    )
    with pytest.raises(SpecValidationError, match="no fitted property table"):
        api.evaluate(unfitted)


def test_unfitted_pair_is_fine_when_the_caller_supplies_properties(spec_surrogate, gas):
    """An override is exactly what makes an unfitted propellant usable."""
    unfitted = spec_surrogate.model_copy(
        update={
            "propellant": PropellantSpec(
                fuel="LH2", oxidiser="LOX", mr_stoich=8.0, gas=gas
            )
        }
    )
    assert np.isfinite(api.evaluate(unfitted).get("isp"))


def test_mr_stoich_mismatch_warns_rather_than_passing_silently(spec_surrogate, caplog):
    """``mr_ratio`` is a fraction of ``mr_stoich``, so a wrong denominator shifts
    the real mixture. Silence there would be a section 13 failure."""
    off = spec_surrogate.model_copy(
        update={
            "propellant": PropellantSpec(
                fuel="RP-1", oxidiser="LOX", mr_stoich=2.5, gas=None
            )
        }
    )
    with caplog.at_level(logging.WARNING, logger="enginelab.api"):
        api.evaluate(off)
    assert "mr_stoich" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="enginelab.api"):
        api.evaluate(spec_surrogate)
    assert caplog.text == ""


def test_propellant_aliases_resolve(spec_surrogate):
    """Spelling is normalised in one place; ``rp 1`` and ``RP-1`` are one fuel."""
    assert surrogate.pair_key("lox", "rp 1") == "LOX/RP-1"
    assert surrogate.pair_key("NTO", "MMH") == "N2O4/MMH"


def test_mixture_ratio_is_a_live_design_variable(spec_surrogate):
    """Changing ``mr_ratio`` must actually move the answer.

    Before the surrogate, gamma and c* were constants on the spec, so this
    variable moved nothing and its gradient was identically zero. This is the
    test that would catch a regression back to that state.
    """
    lean = api.evaluate(spec_surrogate.model_copy(update={"mr_ratio": 0.7}))
    rich = api.evaluate(spec_surrogate.model_copy(update={"mr_ratio": 0.9}))
    assert lean.get("c_star") != rich.get("c_star")
    assert lean.get("isp") != rich.get("isp")


def _problem_at(spec: EngineSpec):
    """An assembled Tier-0 problem with its inputs **set to the spec**.

    Setting them is not optional. OpenMDAO defaults every unconnected input to
    1.0, and ``p_c = 1.0`` Pa sits far outside the fitted box, deep in the region
    where ``props/surrogate`` deliberately confines the polynomial -- so every
    gradient there is legitimately ~0 and a derivative test would "fail" while
    measuring nothing.
    """
    om = pytest.importorskip("openmdao.api")

    problem = om.Problem()
    problem.model.add_subsystem("engine", api.as_om_group(spec), promotes=["*"])
    problem.setup(force_alloc_complex=True)
    for name, value in (
        ("p_c", spec.p_c),
        ("mr_ratio", spec.mr_ratio),
        ("eps", spec.geometry.eps),
        ("area_throat", spec.area_throat),
    ):
        problem.set_val(name, value)
    problem.run_model()
    return problem


def test_openmdao_surface_agrees_with_evaluate_on_the_surrogate_path(spec_surrogate):
    """The two public surfaces must produce the same numbers and the same labels.

    They diverged once already (calibration factors were unreachable through the
    group), so this is checked rather than assumed every time either grows a path.
    """
    problem = _problem_at(spec_surrogate)

    direct = api.evaluate(spec_surrogate)
    for key in ("gamma", "mw", "t_c", "c_star", "isp", "thrust"):
        assert float(problem.get_val(key)[0]) == pytest.approx(
            float(direct.get(key)), rel=1e-12
        ), key

    tags = problem.model.get_io_metadata("output", metadata_keys=["tags"])
    labels = {
        name.rsplit(".", 1)[-1]: {
            t.split(":")[-1] for t in meta["tags"] if t.startswith("enginelab:confidence:")
        }
        for name, meta in tags.items()
    }
    assert labels["gamma"] == {"predicted"}, "the group must not report the static label"


def test_mixture_ratio_has_a_live_gradient_through_the_group(spec_surrogate):
    """``mr_ratio`` was inert before CEA: gamma and c* were spec constants.

    A zero here is the exact failure R5 calls the worst available -- nothing
    raises, and the optimizer simply never moves the variable.
    """
    problem = _problem_at(spec_surrogate)
    totals = problem.compute_totals(
        of=["isp", "c_star", "gamma"], wrt=["p_c", "mr_ratio"]
    )
    for of in ("isp", "c_star", "gamma"):
        assert abs(float(totals[(of, "mr_ratio")][0][0])) > 0.0, f"d({of})/d(mr_ratio)"
    assert abs(float(totals[("isp", "p_c")][0][0])) > 0.0


def test_check_partials_on_the_surrogate_backed_components(spec_surrogate):
    """Section 11.6 for the new code path.

    The reference must be a *relative* step. OpenMDAO's default is an absolute
    1e-6, which against ``p_c ~ 2e6`` is a relative step of 5e-13 and is drowned
    in subtractive cancellation -- that already produced one spurious failure on
    this project, and the derivative was fine.

    ``step=1e-5`` comes from a convergence study rather than a guess. Measured
    worst-case disagreement against complex-step, by relative step:

    ==========  =========
    step        worst rel
    ==========  =========
    1e-2        6.1e-03
    1e-3        6.2e-05
    1e-4        6.2e-07
    **1e-5**    **3.2e-09**
    1e-6        6.5e-08
    ==========  =========

    Clean O(h^2) truncation down to 1e-5, then round-off takes over and it climbs
    again. That the finite difference converges *toward* complex-step
    quadratically is the actual evidence complex-step is right here.
    """
    problem = _problem_at(spec_surrogate)

    data = problem.check_partials(
        method="fd", form="central", step=1e-5, step_calc="rel", out_stream=None
    )
    compared = 0
    for component in data.values():
        for (of, wrt), entry in component.items():
            magnitude = np.abs(entry["J_fwd"]).max()
            if magnitude < 1e-12:
                continue  # genuinely independent; nothing to compare
            error = np.abs(entry["J_fwd"] - entry["J_fd"]).max() / magnitude
            compared += 1
            assert error < 1e-7, f"d({of})/d({wrt}) rel error {error:.3e}"
    assert compared > 0, "no derivative was actually compared"


def test_gas_properties_override_still_validates(spec_surrogate):
    """The override path keeps its schema guarantees; only the default changed."""
    with pytest.raises(ValueError):
        GasProperties(
            gamma=0.5, mw=0.02, t_c=3000.0, c_star_ideal=1700.0, source="invalid"
        )
