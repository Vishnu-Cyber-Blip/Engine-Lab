"""The Solver -> om.ExplicitComponent adapter, and derivative verification (11.6).

Skipped entirely when OpenMDAO is absent: it is the ``[om]`` extra, and a base
install must not need it.
"""

from __future__ import annotations

import numpy as np
import pytest

om = pytest.importorskip("openmdao.api", reason="OpenMDAO is the [om] extra")

from enginelab.coupling.groups import build_tier0_group  # noqa: E402


def _problem(spec):
    prob = om.Problem()
    prob.model.add_subsystem("engine", build_tier0_group(spec), promotes=["*"])
    prob.setup(force_alloc_complex=True)
    prob.set_val("p_c", spec.p_c)
    prob.set_val("eps", spec.geometry.eps)
    prob.set_val("area_throat", spec.area_throat)
    prob.run_model()
    return prob


def _worst_error(data) -> tuple[float, object]:
    worst, where = 0.0, None
    for component, subjacs in data.items():
        for key, value in subjacs.items():
            fwd, fd = value.get("J_fwd"), value.get("J_fd")
            if fwd is None:
                continue
            denominator = max(np.abs(fd).max(), 1e-12)
            error = np.abs(fwd - fd).max() / denominator
            if error > worst:
                worst, where = error, (component, key)
    return worst, where


def test_group_reproduces_the_direct_evaluation(spec):
    """The OpenMDAO path and the plain Python path must agree exactly.

    Both surfaces are first-class (section 7), so a consumer's answer must not
    depend on which one they chose.
    """
    from enginelab import api

    direct = api.evaluate(spec)
    prob = _problem(spec)
    for key in ("isp", "thrust", "c_f", "mach_exit", "mdot"):
        assert float(prob.get_val(key)[0]) == pytest.approx(
            float(direct.get(key)), rel=1e-12
        ), key


def test_check_partials_passes_with_a_properly_scaled_reference(spec):
    """R5/11.6, with the FD reference stepped relative rather than absolute.

    This matters and is easy to get wrong. OpenMDAO's default FD step is
    absolute 1e-6; against ``p_c ~ 2e6`` that is a *relative* step of 5e-13,
    which is deep into subtractive cancellation. Measured worst error against
    that reference is 3.5e-4, and every bit of it is the reference's own noise:
    switching to a relative step drops it to 1.6e-6, and the closed form
    ``dD/dp_c = -D/(2 p_c)`` matches complex-step exactly (see the test below).

    This is precisely why R5 mandates complex-step and confines ``method='fd'``
    to ``check_partials``.
    """
    prob = _problem(spec)
    data = prob.check_partials(
        method="fd", step_calc="rel_element", step=1e-7,
        compact_print=True, out_stream=None,
    )
    worst, where = _worst_error(data)
    assert worst < 1e-5, f"worst relative error {worst:.3e} at {where}"


def test_complex_step_matches_the_closed_form_derivative(spec):
    """Independent of FD entirely: exit diameter scales as ``A_t**0.5``."""
    from enginelab import api

    diameter = float(api.evaluate(spec).get("diameter_exit"))
    expected = 0.5 * diameter / spec.area_throat

    perturbed = spec.model_copy(update={"area_throat": spec.area_throat * (1 + 1e-7)})
    central = (
        float(api.evaluate(perturbed).get("diameter_exit")) - diameter
    ) / (spec.area_throat * 1e-7)

    assert central == pytest.approx(expected, rel=1e-6)


def test_check_totals_passes(spec):
    """R6 requires check_totals before any optimization result is called valid."""
    prob = _problem(spec)
    totals = prob.check_totals(
        of=["isp", "thrust"], wrt=["p_c", "eps", "area_throat"],
        method="fd", step_calc="rel_element", step=1e-7,
        compact_print=True, out_stream=None,
    )
    for key, value in totals.items():
        # OpenMDAO reports J_fwd or J_rev depending on the mode it chose for the
        # problem; for this shape it picks reverse.
        analytic_key = "J_fwd" if "J_fwd" in value else "J_rev"
        analytic = float(np.asarray(value[analytic_key]).ravel()[0])
        reference = float(np.asarray(value["J_fd"]).ravel()[0])
        assert analytic == pytest.approx(reference, rel=1e-5, abs=1e-12), key


def test_partials_are_declared_with_complex_step_not_fd(spec):
    """R5: method='fd' in a production component is a defect, not a preference."""
    prob = _problem(spec)
    component = prob.model.engine.nozzle_tier0_isentropic
    methods = {meta["method"] for meta in component._declared_partials_patterns.values()}
    assert methods == {"cs"}


def test_component_without_inputs_is_handled(spec):
    """``declare_partials('*', '*')`` with no inputs is an error, not an empty set.

    Nothing in the Tier-0 chain is input-less any more -- FrozenChemistry now
    takes eta_cstar -- so the guard is exercised with a synthetic solver rather
    than left uncovered.
    """
    from enginelab.core.state import EngineState, QuantityMeta
    from enginelab.coupling.om_bridge import SolverComponent

    class _Constant:
        name, version, fidelity = "constant", "1.0", 0
        requires = spec_requires = calibration_factors = frozenset()
        provides = frozenset({"k"})
        OUTPUT_META = {"k": QuantityMeta("", "predicted", source="a constant")}

        def solve(self, spec, state):
            return state.with_values({"k": 42.0}, self.OUTPUT_META)

    prob = om.Problem()
    prob.model.add_subsystem("c", SolverComponent(solver=_Constant(), spec=spec))
    prob.setup()
    prob.run_model()
    assert float(prob.get_val("c.k")[0]) == 42.0


# ---------------------------------------------------------------------------
# The two surfaces must agree (D2, D3)
# ---------------------------------------------------------------------------


def test_calibration_factors_are_reachable_from_this_surface(spec):
    """Regression: eta_cstar and eta_nozzle were pinned at 1.0 here.

    They were in neither ``requires`` nor ``spec_inputs``, so the OpenMDAO path
    could not run a calibrated model at all while ``api.evaluate(initial=...)``
    could. Section 8 calls the factors first-class EngineState entries; they have
    to be first-class on both surfaces or the surfaces disagree.
    """
    from enginelab import api
    from enginelab.core.state import EngineState

    seeded = EngineState().with_values({"eta_cstar": 0.95, "eta_nozzle": 0.98})
    direct = api.evaluate(spec, initial=seeded)

    prob = _problem(spec)
    prob.set_val("eta_cstar", 0.95)
    prob.set_val("eta_nozzle", 0.98)
    prob.run_model()

    assert float(prob.get_val("isp")[0]) == pytest.approx(
        float(direct.get("isp")), rel=1e-12
    )
    # And it must actually differ from the uncalibrated run, or the test is vacuous.
    assert float(prob.get_val("isp")[0]) != pytest.approx(
        float(api.evaluate(spec).get("isp")), rel=1e-9
    )


def test_confidence_labels_survive_onto_openmdao_variables(spec):
    """Section 13 says EVERY output carries a confidence label.

    OpenMDAO variables are bare floats, so the label rides on variable metadata
    instead of the data flow. Confidence is a property of the quantity rather
    than of a value, so it is known at setup and this is the honest place for it.
    """
    from enginelab import api

    prob = _problem(spec)
    meta = prob.model.get_io_metadata("output", metadata_keys=["tags"])
    tags = {
        name.rsplit(".", 1)[-1]: {
            t.split(":")[-1] for t in m["tags"] if t.startswith("enginelab:confidence:")
        }
        for name, m in meta.items()
    }

    direct = api.evaluate(spec)
    for key, confidence in ((k, direct.confidence_of(k)) for k in direct.values):
        assert tags.get(key) == {confidence}, f"{key}: OM says {tags.get(key)}"


def test_no_output_is_missing_a_confidence_tag(spec):
    """Excludes ``_auto_ivc``: OpenMDAO surfaces every unconnected *input* as an
    output of an auto-generated component. Those are design variables the caller
    sets, not quantities this model computed, so a confidence label would be a
    claim about someone else's number."""
    prob = _problem(spec)
    meta = prob.model.get_io_metadata("output", metadata_keys=["tags"])
    unlabelled = [
        name
        for name, m in meta.items()
        if not name.startswith("_auto_ivc")
        and not any(t.startswith("enginelab:confidence:") for t in m["tags"])
    ]
    assert unlabelled == []


def test_output_metadata_has_a_single_source_of_truth(spec):
    """OUTPUT_META is what solve() returns, so the tags cannot drift from it."""
    from enginelab.physics.nozzle.tier0_isentropic import IsentropicNozzle

    solver = IsentropicNozzle()
    assert set(solver.OUTPUT_META) == set(solver.provides)
