"""Station geometry: closure, discretisation, differentiability, and the handoff.

The strong tests here are the **round-trips**. Asserting that the exit radius is
some number I chose proves nothing; recomputing `eps` from the generated points
and getting back the `eps` that was asked for closes a loop. The `l_star`
round-trip is the best of them, because chamber length is sized from a closed-form
volume integral and the test recovers it by numerically integrating the generated
stations -- two independent routes to the same number, so a wrong integral shows
up as a plateau instead of convergence.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from enginelab import api
from enginelab.core.schema import (
    ChannelSpec,
    EngineSpec,
    GeometrySpec,
    PropellantSpec,
)
from enginelab.core.smooth import deg_to_rad
from enginelab.physics.geometry.contour import N_STATIONS, build_contour
from enginelab.physics.nozzle import rao


def make_spec(geometry: dict | None = None, channels: dict | None = None, **kwargs):
    """A mid-box design point. Chamber properties come from the CEA surrogate."""
    geo = dict(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0) | (geometry or {})
    chan = dict(n_channels=112.0, w_frac=0.5, ar_ch=3.0, t_w=1.0e-3) | (channels or {})
    base = dict(
        thrust_target=25_000.0, p_c=2.0e6, area_throat=6.34098e-3,
        mr_ratio=0.85, dp_inj_frac=0.2, p_ambient=0.0,
    ) | kwargs
    return EngineSpec(
        **base,
        propellant=PropellantSpec(fuel="RP-1", oxidiser="LOX", mr_stoich=3.403149),
        geometry=GeometrySpec(**geo),
        channels=ChannelSpec(**chan),
    )


def chamber_volume(contour) -> float:
    """Numerically integrate the generated stations from injector face to throat."""
    upstream = contour.x <= contour.x_throat
    return float(
        np.trapezoid(np.pi * contour.r_hot[upstream] ** 2, contour.x[upstream])
    )


# --------------------------------------------------------------------------
# Closure: does the generated profile actually describe the engine asked for?
# --------------------------------------------------------------------------


def test_area_ratios_round_trip():
    """`eps` and `eps_c` recomputed from the points return what was asked for."""
    spec = make_spec()
    contour = build_contour(spec)
    assert (contour.r_hot[-1] / contour.r_throat) ** 2 == pytest.approx(
        spec.geometry.eps, rel=1e-12
    )
    assert (contour.r_hot[0] / contour.r_throat) ** 2 == pytest.approx(
        spec.geometry.eps_c, rel=1e-12
    )


def test_l_star_round_trips_through_numerical_integration():
    """Chamber length is sized from a closed form; this recovers it by quadrature.

    Two independent routes to the same number. `_convergent_arc_volume` is an
    analytic integral written out by hand, and if it were wrong this is what
    would catch it.
    """
    spec = make_spec()
    contour = build_contour(spec, refine=8)
    recovered = chamber_volume(contour) / (np.pi * float(contour.r_throat) ** 2)
    assert recovered == pytest.approx(spec.geometry.l_star, rel=1e-5)


def test_throat_is_the_narrowest_point():
    """Nothing upstream or downstream may dip below the throat radius."""
    contour = build_contour(make_spec())
    assert float(np.min(contour.r_hot)) == pytest.approx(
        float(contour.r_throat), rel=1e-12
    )


def test_stations_are_ordered_and_physical():
    contour = build_contour(make_spec())
    assert len(contour.x) == N_STATIONS
    assert np.all(np.diff(contour.x) > 0.0), "x must strictly increase"
    assert np.all(contour.r_hot > 0.0)
    assert np.all(contour.r_cold > contour.r_hot), "the wall has thickness"


def test_no_step_at_the_segment_joints():
    """Segments must meet. A gap would be a hole in anything lofted from this."""
    contour = build_contour(make_spec(), refine=4)
    steps = np.abs(np.diff(contour.r_hot))
    # Every station-to-station change must be small compared with the throat
    # radius; a segment that failed to meet would jump by a sizeable fraction.
    assert steps.max() < 0.05 * float(contour.r_throat)


# --------------------------------------------------------------------------
# Section 11.4 -- the first place in this project where it means anything
# --------------------------------------------------------------------------


def test_discretisation_independence():
    """The `l_star` round-trip error must fall as stations are added.

    Measured second-order: each doubling of `refine` quarters the error, which is
    what a trapezoid rule should do and is evidence the analytic volume is right
    rather than merely self-consistent.
    """
    spec = make_spec()
    errors = []
    for refine in (1, 2, 4, 8):
        contour = build_contour(spec, refine=refine)
        recovered = chamber_volume(contour) / (np.pi * float(contour.r_throat) ** 2)
        errors.append(abs(recovered / spec.geometry.l_star - 1.0))

    assert errors == sorted(errors, reverse=True), f"not converging: {errors}"
    for coarse, fine in zip(errors, errors[1:]):
        ratio = coarse / fine
        assert 3.0 < ratio < 5.0, f"expected ~4x per refinement, got {ratio:.2f}"


# --------------------------------------------------------------------------
# R5 -- geometry has to be differentiable, or it is useless to an optimizer
# --------------------------------------------------------------------------


def _perturb(spec: EngineSpec, where: str, field: str, value):
    """Substitute a possibly-complex value, bypassing validation.

    Exactly what `coupling/om_bridge._spec_with` does during a complex-step pass:
    pydantic rejects a complex float, and re-validating here would reject the
    imaginary perturbation and silently kill the derivative.
    """
    sub = getattr(spec, where)
    nested = dict(sub) | {field: value}
    fields = dict(spec) | {where: type(sub).model_construct(**nested)}
    return EngineSpec.model_construct(**fields)


@pytest.mark.parametrize(
    ("where", "field", "nominal", "output"),
    [
        ("geometry", "l_star", 1.1, "l_total"),
        ("geometry", "eps_c", 6.0, "l_total"),
        ("geometry", "pct_bell", 80.0, "l_total"),
        ("geometry", "eps", 40.0, "l_total"),
        ("geometry", "theta_conv", 30.0, "l_total"),
        ("channels", "t_w", 1.0e-3, "channel_width"),
        ("channels", "w_frac", 0.5, "channel_width"),
        ("channels", "ar_ch", 3.0, "channel_height"),
        ("channels", "n_channels", 112.0, "channel_width"),
    ],
)
def test_complex_step_matches_central_difference(where, field, nominal, output):
    """Non-zero, and correct. A silent zero is R5's worst failure mode."""
    spec = make_spec()
    step, delta = 1e-20, 1e-6 * nominal

    def value(v):
        quantity = getattr(build_contour(_perturb(spec, where, field, v)), output)
        return quantity if np.ndim(quantity) == 0 else quantity[100]

    cs = value(complex(nominal, step)).imag / step
    fd = (value(nominal + delta) - value(nominal - delta)) / (2.0 * delta)
    assert cs != 0.0, f"d({output})/d({field}) is identically zero"
    assert abs(cs / fd - 1.0) < 1e-6, f"cs={cs} fd={fd}"


def test_degree_conversion_is_complex_safe():
    """`np.radians` raises on complex; `deg_to_rad` is why this module has one.

    Guards the reason the helper exists. If somebody "simplifies" it back to
    `np.radians`, complex-step dies at the top of every contour call and this is
    what says so.
    """
    probe = complex(30.0, 1e-20)
    assert deg_to_rad(probe).imag == pytest.approx(1e-20 * np.pi / 180.0, rel=1e-12)
    assert deg_to_rad(180.0) == pytest.approx(np.pi, rel=1e-15)
    with pytest.raises(TypeError):
        np.radians(probe)


# --------------------------------------------------------------------------
# R1 -- finite everywhere, including where the schema would not let you go
# --------------------------------------------------------------------------


@st.composite
def design_points(draw) -> EngineSpec:
    return make_spec(
        geometry=dict(
            eps=draw(st.floats(3.0, 200.0)),
            l_star=draw(st.floats(0.6, 1.5)),
            eps_c=draw(st.floats(2.0, 10.0)),
            pct_bell=draw(st.floats(60.0, 100.0)),
        ),
        channels=dict(
            n_channels=draw(st.floats(40.0, 200.0)),
            w_frac=draw(st.floats(0.3, 0.8)),
            ar_ch=draw(st.floats(1.0, 8.0)),
            t_w=draw(st.floats(5e-4, 3e-3)),
        ),
        area_throat=draw(st.floats(1e-4, 1.0)),
    )


@given(design_points())
@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_contour_is_finite_and_ordered_across_the_design_box(spec):
    contour = build_contour(spec)
    for name in ("x", "r_hot", "r_cold", "channel_width", "channel_height", "land_width"):
        values = getattr(contour, name)
        assert np.all(np.isfinite(values)), f"{name} not finite"
    assert np.all(np.diff(contour.x) > 0.0)
    assert np.all(contour.r_hot > 0.0)
    assert np.all(contour.channel_width > 0.0)
    assert np.all(contour.land_width > 0.0)


def test_degenerate_chamber_is_flagged_not_crashed():
    """Short `l_star` with a fat contraction leaves no room for a cylinder.

    The honest answer is a zero-length cylindrical section and a flag, not a
    negative length and not a silently relocated throat. `smooth_relu` floors it,
    which is the same treatment `mach_from_area_ratio` gives the identical
    tension.
    """
    spec = make_spec(geometry=dict(l_star=0.6, eps_c=10.0), area_throat=1.0)
    contour = build_contour(spec)
    assert contour.chamber_degenerate is True
    assert float(contour.l_cylinder_raw) < 0.0
    assert np.all(np.isfinite(contour.r_hot))
    assert np.all(np.diff(contour.x) > 0.0), "still a usable, ordered profile"


# --------------------------------------------------------------------------
# Cone vs Rao parabola
# --------------------------------------------------------------------------


def test_cone_is_the_default_and_the_parabola_is_opt_in():
    cone = build_contour(make_spec())
    parabola = build_contour(
        make_spec(geometry=dict(theta_n=33.0, theta_e=8.0))
    )
    assert not np.allclose(cone.r_hot, parabola.r_hot), "the angles must change the wall"
    # Both must still reach the same exit area over the same length: pct_bell
    # fixes the length and eps fixes the exit, for either contour.
    assert float(parabola.r_hot[-1]) == pytest.approx(float(cone.r_hot[-1]), rel=1e-12)
    assert float(parabola.l_total) == pytest.approx(float(cone.l_total), rel=1e-12)


def test_rao_angles_must_be_given_together_and_ordered():
    """Rejected at the boundary, where raising is correct -- these are conventions
    a designer fixes once, not anything an optimizer drives."""
    with pytest.raises(ValueError, match="together"):
        GeometrySpec(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0, theta_n=33.0)
    with pytest.raises(ValueError, match="less than"):
        GeometrySpec(
            eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0, theta_n=8.0, theta_e=33.0
        )


def test_bell_length_follows_its_own_definition():
    """`pct_bell` percent of a 15-degree cone reaching the same area ratio."""
    r_throat, eps = 0.05, 40.0
    reference = rao.bell_length(r_throat, eps, 100.0)
    expected = r_throat * (np.sqrt(eps) - 1.0) / np.tan(deg_to_rad(15.0))
    assert reference == pytest.approx(expected, rel=1e-12)
    assert rao.bell_length(r_throat, eps, 80.0) == pytest.approx(0.8 * expected, rel=1e-12)


# --------------------------------------------------------------------------
# Channels
# --------------------------------------------------------------------------


def test_channels_and_lands_tile_the_circumference():
    """`n_channels * (channel + land)` is exactly the local circumference.

    This is R9 visible in the output: `w_frac` is a *fraction of pitch*, so a
    design demanding more circumference than exists is unreachable rather than
    rejected.
    """
    spec = make_spec()
    contour = build_contour(spec)
    pitch = contour.channel_width + contour.land_width
    circumference = 2.0 * np.pi * contour.r_cold
    np.testing.assert_allclose(
        pitch * spec.channels.n_channels, circumference, rtol=1e-12
    )


def test_channel_aspect_ratio_is_honoured():
    spec = make_spec(channels=dict(ar_ch=5.0))
    contour = build_contour(spec)
    np.testing.assert_allclose(
        contour.channel_height / contour.channel_width, 5.0, rtol=1e-12
    )


# --------------------------------------------------------------------------
# The kernel handoff
# --------------------------------------------------------------------------


def test_geometry_serialises_to_json_without_a_custom_encoder():
    """The PicoGK-facing claim, exercised rather than asserted.

    The kernel is C#/.NET, so whatever crosses has to survive plain JSON. numpy
    scalars do not; that is why `api.geometry` converts.
    """
    payload = api.geometry(make_spec())
    restored = json.loads(json.dumps(payload))
    assert restored == payload

    for key in ("x", "r_hot", "r_cold", "channel_width", "channel_height"):
        assert all(type(v) is float for v in payload[key]), f"{key} leaked a numpy type"
    assert type(payload["n_channels"]) is int
    assert payload["units"] == "m"
    assert payload["confidence"] == "predicted"


def test_geometry_arrays_are_parallel_and_start_at_the_injector():
    payload = api.geometry(make_spec())
    lengths = {len(payload[k]) for k in
               ("x", "r_hot", "r_cold", "channel_width", "channel_height", "land_width")}
    assert lengths == {N_STATIONS}
    assert payload["x"][0] == pytest.approx(0.0, abs=1e-15)
    assert 0.0 < payload["x_throat"] < payload["l_total"]


def test_geometry_reports_which_contour_it_built():
    assert api.geometry(make_spec())["contour_kind"] == "cone"
    assert api.geometry(
        make_spec(geometry=dict(theta_n=33.0, theta_e=8.0))
    )["contour_kind"] == "rao-parabola"


def test_refine_multiplies_the_station_count():
    assert len(api.geometry(make_spec(), refine=3)["x"]) == 3 * N_STATIONS


def test_geometry_rejects_a_non_spec():
    with pytest.raises(Exception, match="EngineSpec"):
        api.geometry({"not": "a spec"})  # type: ignore[arg-type]
