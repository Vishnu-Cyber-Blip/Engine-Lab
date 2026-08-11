"""Tier-0 nozzle and chemistry.

Covers three of section 11's mandatory categories:

* **Analytic limits (11.2)** -- Isp approaches the theoretical maximum as the
  area ratio grows, which is checkable against theory rather than against a
  stored number.
* **Property-based (11.5)** -- ``hypothesis`` over the bounded design space,
  asserting nothing is ever NaN or infinite. This is what enforces R1 in
  practice.
* **Derivative verification (11.6)** -- complex-step against closed forms.

**Not** covered, and deliberately so: regression against published engines
(11.1). Gas properties are supplied by the caller rather than computed, so there
is nothing here to check against Huzel & Huang. That gate arrives with CEA.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from enginelab import api
from enginelab.core.schema import (
    ChannelSpec,
    EngineSpec,
    GasProperties,
    GeometrySpec,
    PropellantSpec,
)
from enginelab.physics.nozzle.tier0_isentropic import (
    G0,
    area_ratio_of_mach,
    mach_from_area_ratio,
    vandenkerckhove,
)

H = 1e-30


# ---------------------------------------------------------------------------
# The area-Mach inversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [3.0, 10.0, 40.0, 120.0, 200.0])
@pytest.mark.parametrize("gamma", [1.10, 1.21, 1.30, 1.40])
def test_mach_inversion_round_trips(eps, gamma):
    """The fixed-step Newton must actually solve, not merely terminate."""
    mach = mach_from_area_ratio(eps, gamma)
    assert area_ratio_of_mach(mach, gamma) == pytest.approx(eps, rel=1e-12)


@pytest.mark.parametrize("eps", [3.0, 40.0, 200.0])
def test_mach_inversion_picks_the_supersonic_root(eps):
    """The area-Mach relation has a subsonic root too. A nozzle needs the other one."""
    assert mach_from_area_ratio(eps, 1.21) > 1.0


def test_mach_inversion_is_converged_well_before_the_step_count():
    """Justifies NEWTON_STEPS: 5 already reaches machine precision, 12 is margin."""
    converged = mach_from_area_ratio(40.0, 1.21, steps=5)
    generous = mach_from_area_ratio(40.0, 1.21, steps=40)
    assert converged == pytest.approx(generous, rel=1e-14)


@pytest.mark.parametrize("eps", [1.0, 1.0001, 2.0, 1e3, 1e6, 1e8])
def test_mach_inversion_stays_finite_outside_the_design_box(eps):
    """R1: bounds live on the optimizer, so the model still has to cope."""
    mach = mach_from_area_ratio(eps, 1.21)
    assert np.isfinite(mach) and mach >= 1.0


@pytest.mark.parametrize("eps", [0.9, 0.7, 0.6065, 0.6, 0.5, 0.1, 1e-9])
@pytest.mark.parametrize("gamma", [1.10, 1.21, 1.40])
def test_mach_inversion_is_finite_below_an_area_ratio_of_one(eps, gamma):
    """Regression: this returned NaN below eps = e**-0.5 ~ 0.607.

    The starting guess took the square root of ``2*ln(eps) + 1``, which goes
    negative there. An optimizer honouring its bounds never reaches it, but R1
    is categorical about every input, and this was the one place it did not hold.
    """
    mach = mach_from_area_ratio(eps, gamma)
    assert np.isfinite(mach), f"NaN at eps={eps}, gamma={gamma}"
    assert mach == pytest.approx(1.0, abs=1e-3), (
        "an area ratio at or below 1 is the throat, so M -> 1 is the answer"
    )


def test_flooring_at_the_throat_does_not_touch_the_design_range():
    """The R2 tension, pinned: the floor must be inert wherever designs live.

    ``smooth_relu`` is the identity to machine precision for eps >= 3, so the
    derivative the optimizer sees is unchanged. Only below eps = 1, where no
    supersonic root exists, does it do anything.
    """
    for eps in (3.0, 40.0, 200.0):
        assert area_ratio_of_mach(mach_from_area_ratio(eps, 1.21), 1.21) == pytest.approx(
            eps, rel=1e-12
        )
    # Derivative is still exactly the analytic one inside the box.
    analytic = mach_from_area_ratio(complex(40.0, H), 1.21).imag / H
    central = (
        mach_from_area_ratio(40.0 + 1e-4, 1.21) - mach_from_area_ratio(40.0 - 1e-4, 1.21)
    ) / 2e-4
    assert analytic == pytest.approx(central, rel=1e-7)


def test_mach_inversion_is_differentiable():
    """Complex-step propagates through the fixed-count Newton exactly."""
    analytic = mach_from_area_ratio(complex(40.0, H), 1.21).imag / H
    central = (
        mach_from_area_ratio(40.0 + 1e-4, 1.21) - mach_from_area_ratio(40.0 - 1e-4, 1.21)
    ) / 2e-4
    assert analytic == pytest.approx(central, rel=1e-7)


def test_vandenkerckhove_matches_its_closed_form():
    for gamma in (1.1, 1.21, 1.4):
        expected = np.sqrt(
            gamma * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0))
        )
        assert vandenkerckhove(gamma) == pytest.approx(expected, rel=1e-14)


# ---------------------------------------------------------------------------
# Analytic limits (section 11.2)
# ---------------------------------------------------------------------------


def _with(spec: EngineSpec, **geometry) -> EngineSpec:
    return spec.model_copy(
        update={"geometry": spec.geometry.model_copy(update=geometry)}
    )


def test_isp_approaches_the_theoretical_maximum_as_area_ratio_grows(spec):
    """As eps -> infinity the exit pressure goes to zero and C_F saturates.

    The limit is ``c* * Gamma * sqrt(2g/(g-1)) / g0``, from theory rather than
    from a stored value, which is what makes this an analytic check.
    """
    gamma = spec.propellant.gas.gamma
    c_star = spec.propellant.gas.c_star_ideal
    ceiling = (
        c_star
        * vandenkerckhove(gamma)
        * np.sqrt(2.0 * gamma / (gamma - 1.0))
        / G0
    )

    isp = [float(api.evaluate(_with(spec, eps=e)).get("isp")) for e in (10, 50, 200)]

    assert all(a < b for a, b in zip(isp, isp[1:])), "Isp must rise with area ratio"
    assert all(v < ceiling for v in isp), "Isp cannot exceed the complete-expansion limit"
    # Measured: 78.6% / 85.6% / 89.6% of the ceiling at eps = 10 / 50 / 200.
    # The approach is genuinely slow -- diminishing returns in area ratio is why
    # real engines stop well short of eps = 1000 -- so this bound is set from
    # measurement rather than from an intuition about what "close" should mean.
    assert isp[-1] > 0.85 * ceiling


def test_thrust_coefficient_converges_to_the_complete_expansion_limit():
    """The asymptote itself, checked past the schema's eps <= 200 design bound.

    Uses the raw relations rather than the public API because ``EngineSpec``
    correctly refuses an area ratio of 1e10. Measured approach to the ceiling:
    92.8% at 1e3, 95.6% at 1e4, 98.4% at 1e6, 99.77% at 1e10.
    """
    gamma = 1.21
    ceiling = vandenkerckhove(gamma) * np.sqrt(2.0 * gamma / (gamma - 1.0))

    def c_f_vacuum(eps):
        mach = mach_from_area_ratio(eps, gamma)
        ratio = (1.0 + 0.5 * (gamma - 1.0) * mach * mach) ** (-gamma / (gamma - 1.0))
        momentum = vandenkerckhove(gamma) * np.sqrt(
            (2.0 * gamma / (gamma - 1.0)) * (1.0 - ratio ** ((gamma - 1.0) / gamma))
        )
        return momentum + ratio * eps

    values = [float(c_f_vacuum(e)) for e in (1e3, 1e4, 1e6, 1e10)]
    assert all(a < b for a, b in zip(values, values[1:])), "must be monotonic"
    assert all(v < ceiling for v in values), "must never exceed the limit"
    assert values[-1] > 0.997 * ceiling, "must actually converge to it"


def test_exit_pressure_falls_as_area_ratio_grows(spec):
    p_exit = [float(api.evaluate(_with(spec, eps=e)).get("p_exit")) for e in (5, 40, 200)]
    assert all(b < a for a, b in zip(p_exit, p_exit[1:]))


def test_thrust_is_computed_not_assumed(spec):
    """``F = F_target`` is a constraint the optimizer enforces, not an identity.

    The fixture is sized to sit on the constraint, so the residual is ~0 here --
    but thrust is genuinely computed from ``C_F p_c A_t`` and would move if the
    throat did.
    """
    result = api.evaluate(spec)
    assert float(result.get("thrust")) == pytest.approx(spec.thrust_target, rel=1e-3)
    assert abs(float(result.get("thrust_residual"))) < 1e-3


def test_thrust_responds_to_throat_area(spec):
    """If thrust were satisfied by construction this would be flat, and the
    equality constraint would have nothing to act on."""
    bigger = api.evaluate(spec.model_copy(update={"area_throat": spec.area_throat * 2}))
    assert float(bigger.get("thrust")) == pytest.approx(
        2.0 * spec.thrust_target, rel=1e-3
    )
    assert float(bigger.get("thrust_residual")) == pytest.approx(1.0, rel=1e-2)


def test_negative_thrust_coefficient_stays_finite(spec):
    """The case that produced NaN before the R9 reformulation.

    A small, heavily overexpanded nozzle at sea level genuinely produces negative
    net thrust. That is a real answer the optimizer needs to see and move away
    from -- not a crash, and not a clamped zero (R1, R2).
    """
    bad = _with(
        spec.model_copy(update={"p_c": 5e5, "p_ambient": 101325.0}), eps=200.0
    )
    result = api.evaluate(bad)
    assert float(result.get("c_f")) < 0.0
    assert np.isfinite(float(result.get("thrust")))
    assert all(np.isfinite(float(v)) for v in result.values.values())


def test_mass_flow_is_consistent_with_cstar_and_throat_area(spec):
    """Conservation-style check (11.3): mdot = p_c A_t / c*."""
    r = api.evaluate(spec)
    expected = spec.p_c * spec.area_throat / float(r.get("c_star"))
    assert float(r.get("mdot")) == pytest.approx(expected, rel=1e-12)


def test_ambient_pressure_reduces_thrust_coefficient(spec):
    """Sea level must be worse than vacuum at a large area ratio."""
    vacuum = api.evaluate(spec.model_copy(update={"p_ambient": 0.0}))
    sea_level = api.evaluate(spec.model_copy(update={"p_ambient": 101325.0}))
    assert float(sea_level.get("c_f")) < float(vacuum.get("c_f"))


def test_overexpansion_is_not_clipped(spec):
    """R2: a large nozzle at sea level is genuinely worse, and must be allowed to be.

    Clipping the negative pressure term would hide real thrust loss and hand the
    optimizer a flat region where there is a gradient.
    """
    over = api.evaluate(
        _with(spec.model_copy(update={"p_ambient": 101325.0}), eps=200.0)
    )
    assert float(over.get("p_exit")) < 101325.0
    assert np.isfinite(float(over.get("c_f")))


def test_eta_factors_are_read_from_state_not_hardcoded(spec):
    """Section 8: correction factors are first-class EngineState entries."""
    from enginelab.core.state import EngineState

    seeded = EngineState().with_values({"eta_cstar": 0.95, "eta_nozzle": 0.98})
    base = api.evaluate(spec)
    corrected = api.evaluate(spec, initial=seeded)
    assert float(corrected.get("isp")) == pytest.approx(
        float(base.get("isp")) * 0.95 * 0.98, rel=1e-12
    )


# ---------------------------------------------------------------------------
# Honesty (section 13)
# ---------------------------------------------------------------------------


def test_every_output_carries_a_confidence_label(spec):
    result = api.evaluate(spec)
    unlabelled = [k for k in result.values if result.confidence_of(k) is None]
    assert unlabelled == []


def test_caller_supplied_gas_is_not_labelled_predicted(spec):
    """The gas properties are an input. Labelling them 'predicted' would be a lie."""
    result = api.evaluate(spec)
    assert result.confidence_of("gamma") == "correlated"
    assert result.confidence_of("c_star") == "correlated"


def test_isentropic_relations_are_labelled_predicted(spec):
    result = api.evaluate(spec)
    assert result.confidence_of("isp") == "predicted"
    assert result.confidence_of("mach_exit") == "predicted"


# ---------------------------------------------------------------------------
# Property-based: R1 finiteness over the bounded design space (section 11.5)
# ---------------------------------------------------------------------------

finite_floats = st.floats(allow_nan=False, allow_infinity=False)


@st.composite
def design_points(draw) -> EngineSpec:
    """A spec drawn from the section 9 design box."""
    return EngineSpec(
        thrust_target=draw(st.floats(1e3, 2e6)),
        p_c=draw(st.floats(5e5, 1e7)),
        area_throat=draw(st.floats(1e-4, 1.0)),
        mr_ratio=draw(st.floats(0.3, 1.2)),
        dp_inj_frac=draw(st.floats(0.15, 0.35)),
        p_ambient=draw(st.floats(0.0, 101325.0)),
        propellant=PropellantSpec(
            fuel="F",
            oxidiser="O",
            mr_stoich=draw(st.floats(0.5, 8.0)),
            gas=GasProperties(
                gamma=draw(st.floats(1.05, 1.45)),
                mw=draw(st.floats(0.002, 0.05)),
                t_c=draw(st.floats(1000.0, 4500.0)),
                c_star_ideal=draw(st.floats(800.0, 2500.0)),
                source="hypothesis",
            ),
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


@given(design_points())
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_no_nan_or_inf_anywhere_in_the_design_space(spec):
    """R1, enforced rather than asserted.

    A gradient optimizer will visit every corner of this box. One NaN escaping
    into it stalls the run permanently, and the stall looks like a hang.
    """
    result = api.evaluate(spec, fidelity=0)
    for name, value in result.values.items():
        assert np.isfinite(float(value)), f"{name} was {value} for {spec!r}"


@given(design_points())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_physical_invariants_hold_across_the_design_space(spec):
    r = api.evaluate(spec, fidelity=0)
    assert float(r.get("mach_exit")) > 1.0, "exit must be supersonic"
    assert float(r.get("p_exit")) > 0.0, "pressure cannot be negative"
    assert float(r.get("area_exit")) > spec.area_throat, "eps > 1"
    assert float(r.get("mdot")) > 0.0


@given(design_points())
@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_evaluation_always_reports_convergence_state(spec):
    """Tier 0 has no iteration, so it always converges. That is what makes it the
    R1 fallback for every higher tier (section 8)."""
    assert api.evaluate(spec, fidelity=0).converged is True
