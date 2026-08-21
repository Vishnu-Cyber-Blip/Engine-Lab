"""Adapter: a ``Solver`` becomes an ``om.ExplicitComponent``.

One adapter, not one component per solver. A solver already declares its
``requires`` and ``provides``, which is exactly the information OpenMDAO needs
for inputs and outputs, so writing the components by hand would duplicate a
declaration that already exists and let the two drift apart.

Derivatives come from complex-step (R5). ``method='fd'`` is for ``check_partials``
only: finite differences need step-size tuning and lose precision to subtractive
cancellation, while complex-step is exact to machine precision and its code
requirements are identical to R3, which is mandatory anyway.
"""

from __future__ import annotations

from typing import Any

import openmdao.api as om

from enginelab.core.schema import EngineSpec
from enginelab.core.state import EngineState

__all__ = ["SolverComponent"]


class SolverComponent(om.ExplicitComponent):
    """Wraps one solver. Inputs are its ``requires``, outputs its ``provides``."""

    def initialize(self) -> None:
        self.options.declare("solver", types=object, desc="A physics.protocols.Solver")
        self.options.declare("spec", types=EngineSpec, desc="Fixed (non-optimized) spec")
        self.options.declare(
            "spec_inputs",
            types=dict,
            default={},
            desc="EngineSpec field paths exposed as OpenMDAO inputs, name -> dotted path",
        )
        self.options.declare(
            "factors",
            types=dict,
            default={},
            desc=(
                "Calibration factor name -> default value. Exposed as inputs so a "
                "calibrated model is reachable from this surface too; without them "
                "every factor is pinned at 1.0 here while api.evaluate() accepts "
                "them, and the two public surfaces silently disagree."
            ),
        )

    def setup(self) -> None:
        solver = self.options["solver"]
        factors = self.options["factors"]

        names = sorted(solver.requires) + sorted(self.options["spec_inputs"])
        for key in names:
            self.add_input(key, val=1.0)
        # Calibration factors default to 1.0 -- an uncalibrated model saying so,
        # not a claim of perfection (section 8).
        for key, default in sorted(factors.items()):
            self.add_input(key, val=default)
        names += sorted(factors)

        declared = _declared_meta(solver, self.options["spec"])
        for key in sorted(solver.provides):
            self.add_output(key, **self._output_metadata(declared, key))

        self._input_names = tuple(names)

    @staticmethod
    def _output_metadata(declared: dict[str, Any], key: str) -> dict[str, Any]:
        """Carry section 13's confidence label onto the OpenMDAO variable.

        Confidence is fixed for the life of the problem, so it is known at setup
        and belongs in variable metadata rather than in the data flow -- which is
        fortunate, because OpenMDAO variables are bare floats and could not carry
        it otherwise. Without this, "every output MUST carry a confidence label"
        holds for ``api.evaluate`` and fails here.

        Note "fixed for the life of the problem", not "a property of the quantity
        alone". ``chemistry.frozen`` labels its outputs ``predicted`` when they
        come from the CEA surrogate and ``correlated`` when the caller overrode
        them with ``PropellantSpec.gas`` -- the label follows the *source*, per
        section 13. That choice is categorical and FIXED during optimization, so
        resolving it once at setup is exact, not an approximation. It does mean
        the metadata must be asked for **with the spec**; reading the static
        class attribute alone reintroduces the disagreement between the two public
        surfaces that this method exists to prevent.

        The unit goes in a tag rather than OpenMDAO's ``units=``. Ours are pint
        strings (``J/(kg K)``, ``m**2``); OpenMDAO has its own unit system with
        its own spelling, and a silent mismatch between two unit systems is
        precisely the class of error R7 exists to prevent. One source of truth,
        recorded verbatim, converted deliberately if anyone needs it.
        """
        meta = declared.get(key)
        if meta is None:
            return {"val": 1.0}
        return {
            "val": 1.0,
            "tags": [
                f"enginelab:confidence:{meta.confidence}",
                f"enginelab:units:{meta.units or 'dimensionless'}",
            ],
            "desc": f"[{meta.confidence}] {meta.source}".strip(),
        }

    def setup_partials(self) -> None:
        # A solver with no inputs is a source: it reads only fixed spec fields,
        # so its outputs are constant with respect to the design vector and there
        # is nothing to differentiate. Declaring '*' wrt '*' with no inputs is an
        # error in OpenMDAO, not an empty set.
        if not self._input_names:
            return
        # Complex-step, everything against everything. Cost is O(n) in input
        # count -- acceptable on a Tier-0/Tier-1 model, and it needs no step-size
        # tuning to be right.
        self.declare_partials("*", "*", method="cs")

    def compute(self, inputs: Any, outputs: Any) -> None:
        solver = self.options["solver"]
        spec = _spec_with(self.options["spec"], self.options["spec_inputs"], inputs)

        seed = {k: inputs[k][0] for k in solver.requires}
        seed.update({k: inputs[k][0] for k in self.options["factors"]})
        state = EngineState().with_values(seed)
        result = solver.solve(spec, state)

        for key in solver.provides:
            outputs[key] = result.get(key)


def _declared_meta(solver: Any, spec: EngineSpec) -> dict[str, Any]:
    """The solver's output metadata for this spec.

    Prefers ``solver.output_meta(spec)`` where a solver defines it, because some
    labels legitimately depend on the spec (see ``_output_metadata``). Falls back
    to the static ``OUTPUT_META`` for solvers whose labels genuinely are constant,
    which is most of them -- so implementing the hook stays optional and the
    protocol keeps its single declaration point.
    """
    hook = getattr(solver, "output_meta", None)
    if callable(hook):
        return dict(hook(spec))
    return dict(getattr(solver, "OUTPUT_META", {}))


def _spec_with(spec: EngineSpec, spec_inputs: dict[str, str], inputs: Any) -> EngineSpec:
    """Rebuild the spec with optimizer-driven fields substituted in.

    Returns a new spec rather than mutating: the models are frozen, and R3 bans
    in-place mutation on the differentiated path regardless.

    Note that the substituted values may be *complex* during a complex-step
    derivative pass, which is why they bypass pydantic validation via
    ``model_construct``. Validation already happened at the public boundary on
    real values; re-running it here would reject the imaginary perturbation and
    silently kill the derivative.
    """
    if not spec_inputs:
        return spec

    overrides: dict[str, dict[str, Any]] = {}
    for name, path in spec_inputs.items():
        value = inputs[name][0]
        head, _, tail = path.partition(".")
        if tail:
            overrides.setdefault(head, {})[tail] = value
        else:
            overrides.setdefault("", {})[head] = value

    fields = dict(spec)
    for head, updates in overrides.items():
        if head == "":
            fields.update(updates)
        else:
            nested = dict(getattr(spec, head))
            nested.update(updates)
            fields[head] = type(getattr(spec, head)).model_construct(**nested)

    return EngineSpec.model_construct(**fields)
