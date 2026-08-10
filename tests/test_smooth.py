"""Tests for the C1 primitives every differentiated path is built on.

These land in Phase B rather than with the rest of the test suite because
everything downstream depends on them: they cannot be the last thing verified.

The two properties that matter are checked directly rather than assumed --
derivatives via complex-step against known closed forms, and continuity across
the transitions where the prohibited constructs would have had a kink.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from enginelab.core.smooth import (
    EPS,
    blend,
    churchill_1977,
    sigmoid,
    smooth_abs,
    smooth_max,
    smooth_min,
    smooth_relu,
)

#: Complex-step perturbation. Far below any tolerance in the model, and free of
#: the subtractive cancellation that limits finite differences.
H = 1e-30


def deriv(fn, x, *args, **kwargs):
    """d fn / dx at x, by complex-step."""
    return fn(complex(x, H), *args, **kwargs).imag / H


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x", [-1e3, -1.0, -0.1, 0.1, 1.0, 1e3])
def test_smooth_abs_matches_abs_away_from_the_corner(x):
    assert smooth_abs(x) == pytest.approx(abs(x), rel=1e-12)


@pytest.mark.parametrize("x", [-1e3, -1.0, 1.0, 1e3])
def test_smooth_relu_matches_relu_away_from_the_corner(x):
    assert smooth_relu(x) == pytest.approx(max(x, 0.0), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(
    "a, b", [(5.0, 2.0), (2.0, 5.0), (-3.0, -7.0), (1e4, 1.0), (0.5, 0.5)]
)
def test_smooth_max_and_min_match_the_real_thing(a, b):
    # The corner is rounded over a width of eps, so a == b is off by eps/2.
    # That error is the smoothing, not a defect.
    assert smooth_max(a, b) == pytest.approx(max(a, b), rel=1e-9, abs=EPS)
    assert smooth_min(a, b) == pytest.approx(min(a, b), rel=1e-9, abs=EPS)


def test_smooth_max_is_symmetric_in_its_arguments():
    assert smooth_max(3.0, 8.0) == pytest.approx(smooth_max(8.0, 3.0))
    assert smooth_min(3.0, 8.0) == pytest.approx(smooth_min(8.0, 3.0))


def test_max_min_identity_holds():
    a, b = 2.3, 7.1
    assert smooth_max(a, b) + smooth_min(a, b) == pytest.approx(a + b, rel=1e-9)


def test_sigmoid_endpoints_and_centre():
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(-40.0) == pytest.approx(0.0, abs=1e-12)
    assert sigmoid(40.0) == pytest.approx(1.0, abs=1e-12)


def test_blend_reaches_both_ends():
    assert blend(10.0, 20.0, -40.0) == pytest.approx(10.0, abs=1e-9)
    assert blend(10.0, 20.0, 40.0) == pytest.approx(20.0, abs=1e-9)
    assert blend(10.0, 20.0, 0.0) == pytest.approx(15.0)


# ---------------------------------------------------------------------------
# Derivatives (R5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x, expected", [(-5.0, -1.0), (5.0, 1.0)])
def test_smooth_abs_derivative(x, expected):
    assert deriv(smooth_abs, x) == pytest.approx(expected, rel=1e-9)


def test_smooth_abs_derivative_is_zero_at_the_origin():
    """True abs has no derivative here. That is the whole point of smoothing."""
    assert deriv(smooth_abs, 0.0) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("x, expected", [(-5.0, 0.0), (5.0, 1.0)])
def test_smooth_relu_derivative(x, expected):
    assert deriv(smooth_relu, x) == pytest.approx(expected, abs=1e-9)


def test_smooth_max_derivative_selects_the_active_argument():
    assert deriv(smooth_max, 5.0, 2.0) == pytest.approx(1.0, abs=1e-9)
    assert deriv(smooth_max, 1.0, 2.0) == pytest.approx(0.0, abs=1e-9)


def test_sigmoid_derivative_matches_closed_form():
    """d/dx of (1+tanh(x/2))/2 is s(1-s)."""
    for x in (-2.0, -0.5, 0.0, 0.5, 2.0):
        s = sigmoid(x)
        assert deriv(sigmoid, x) == pytest.approx(s * (1 - s), rel=1e-9)


def test_derivatives_are_finite_across_the_design_range():
    """R1: a gradient run probes the whole box, including its corners."""
    for x in np.linspace(-1e3, 1e3, 401):
        for fn in (smooth_abs, smooth_relu, sigmoid):
            assert np.isfinite(deriv(fn, float(x)))


def test_complex_step_beats_finite_difference_on_precision():
    """The reason R5 prefers complex-step: no subtractive cancellation."""
    x, step = 3.0, 1e-30
    cs = smooth_abs(complex(x, step)).imag / step
    fd = (smooth_abs(x + step) - smooth_abs(x)) / step  # cancels to nothing
    assert cs == pytest.approx(1.0, rel=1e-12)
    assert fd == 0.0


# ---------------------------------------------------------------------------
# Continuity -- the property the prohibited constructs lack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", [smooth_abs, smooth_relu, sigmoid])
def test_derivative_is_continuous_through_the_transition(fn):
    """Refining the sampling must shrink the largest step in the derivative.

    That *is* C1 continuity, and it is exactly what ``abs`` / ``max(x, 0)`` /
    ``np.where`` fail: their derivative jump is a fixed size however finely you
    sample, and the optimizer reads that jump as a stationary point.

    The sweep is scaled to the transition width -- ``eps`` for the smoothed
    corners, order 1 for the sigmoid -- because a corner rounded over 1e-8 looks
    exactly like a step if you sample it every 1e-6.
    """
    width = 1.0 if fn is sigmoid else EPS

    def max_jump(n: int) -> float:
        xs = np.linspace(-50 * width, 50 * width, n)
        ds = np.array([deriv(fn, float(x)) for x in xs])
        assert np.all(np.isfinite(ds))
        return float(np.abs(np.diff(ds)).max())

    coarse = max_jump(2001)
    fine = max_jump(4001)
    assert fine < 0.6 * coarse, f"{fn.__name__}: {coarse=} {fine=}"


# ---------------------------------------------------------------------------
# Churchill 1977
# ---------------------------------------------------------------------------

#: Published in the fluids docstring for Churchill_1977(1E5, 1E-4). Used as an
#: independent reference so this reimplementation is validated, not just tested
#: against itself.
FLUIDS_REFERENCE = (1e5, 1e-4, 0.018462624566280075)


def test_churchill_matches_the_published_reference_value():
    Re, eD, expected = FLUIDS_REFERENCE
    assert churchill_1977(Re, eD) == pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize("Re", [10.0, 100.0, 500.0, 1000.0])
def test_churchill_recovers_the_laminar_limit(Re):
    """f = 64/Re is exact laminar theory, so this is an analytic check (11.2)."""
    assert churchill_1977(Re, 0.0) == pytest.approx(64.0 / Re, rel=1e-9)


def test_churchill_departs_from_the_laminar_limit_entering_transition():
    """Measured, so the boundary of the laminar check above is a known fact.

    The turbulent term is already contributing ~0.1% by Re=2000, which is why
    the analytic check above stops at 1000 rather than being loosened to cover it.
    """
    assert churchill_1977(1500.0, 0.0) == pytest.approx(64.0 / 1500.0, rel=1e-6)
    assert churchill_1977(2000.0, 0.0) != pytest.approx(64.0 / 2000.0, rel=1e-5)


def test_churchill_is_in_the_right_range_for_turbulent_flow():
    """Smooth-pipe turbulent friction factors sit in roughly 0.008-0.05."""
    for Re in (1e4, 1e5, 1e6, 1e7):
        f = churchill_1977(Re, 0.0)
        assert 0.005 < f < 0.06, f"Re={Re} gave f={f}"


def test_churchill_increases_with_roughness():
    f = [churchill_1977(1e5, eD) for eD in (0.0, 1e-4, 1e-3, 1e-2)]
    assert all(b > a for a, b in zip(f, f[1:]))


def test_churchill_decreases_with_reynolds_number_in_turbulent_flow():
    f = [churchill_1977(Re, 1e-4) for Re in (1e4, 1e5, 1e6)]
    assert all(b < a for a, b in zip(f, f[1:]))


def test_churchill_is_smooth_through_the_laminar_turbulent_transition():
    """The transition is exactly where ``if Re < 2300`` would put a cliff.

    Measured against the overall scale of the derivative rather than its local
    value: the derivative genuinely changes sign inside the transition (see the
    test below), so a relative measure would divide by ~0 at the crossings and
    report a discontinuity that is not there.
    """
    Re = np.linspace(1500.0, 5000.0, 1401)
    d = np.array([churchill_1977(complex(float(r), H), 1e-4).imag / H for r in Re])
    assert np.all(np.isfinite(d))
    scale = np.abs(d).max()
    assert np.abs(np.diff(d)).max() < 0.05 * scale


def test_churchill_is_not_monotonic_through_the_transition():
    """Documented, because it is surprising and it is not a bug.

    Churchill interpolates smoothly between the laminar and turbulent branches
    rather than reproducing the real transition, so df/dRe changes sign inside
    it. Smooth, single-valued and differentiable -- which is all R3 asks for --
    but code that assumes monotonicity in Re will be wrong here.
    """
    d = [churchill_1977(complex(Re, H), 1e-4).imag / H for Re in (2000.0, 2500.0)]
    assert d[0] < 0.0 < d[1]


@pytest.mark.parametrize("Re", [1e-3, 1.0, 1e3, 1e5, 1e12, 1e30])
def test_churchill_stays_finite_over_an_absurd_range(Re):
    """R1: the optimizer will probe here, and a crash reads as a hang."""
    value = churchill_1977(Re, 1e-4)
    assert np.isfinite(value)
    assert value > 0.0


def test_churchill_derivative_is_finite_across_regimes():
    for Re in (1e2, 1e3, 2.3e3, 1e4, 1e6, 1e9):
        assert np.isfinite(churchill_1977(complex(Re, H), 1e-4).imag / H)


def test_churchill_cross_checked_against_fluids_if_installed():
    """Validation-only comparison against the source library (R4 pattern).

    ``fluids`` is an optional extra precisely because it cannot be reached under
    complex-step; it is a reference here, never a dependency of physics/.
    """
    fluids_friction = pytest.importorskip(
        "fluids.friction", reason="fluids is an optional [props] extra"
    )
    for Re in (5e2, 2.3e3, 1e4, 1e5, 1e7):
        for eD in (0.0, 1e-4, 1e-2):
            assert churchill_1977(Re, eD) == pytest.approx(
                fluids_friction.Churchill_1977(Re, eD), rel=1e-12
            )


# ---------------------------------------------------------------------------
# Documented limits
# ---------------------------------------------------------------------------


def test_smooth_abs_overflow_threshold_is_where_the_docstring_says():
    """Pin the documented domain so it stays a known property, not a surprise.

    ~1.3e154 is sqrt(float64 max); it is ~140 orders of magnitude above the
    largest quantity this module handles, which is why it is documented rather
    than guarded.
    """
    safe = math.sqrt(np.finfo(np.float64).max)
    assert np.isfinite(smooth_abs(safe * 0.9))
    with np.errstate(over="ignore"):
        assert not np.isfinite(smooth_abs(safe * 10.0))


def test_sigmoid_saturates_instead_of_overflowing():
    """Written as tanh rather than 1/(1+exp(-x)) exactly so this holds."""
    assert sigmoid(-1e300) == 0.0
    assert sigmoid(1e300) == 1.0
    assert np.isfinite(sigmoid(-1e300))


def test_eps_default_is_the_documented_value():
    assert EPS == 1e-8
