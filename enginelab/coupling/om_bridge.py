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

    def setup(self) -> None:
        solver = self.options["solver"]
        names = sorted(solver.requires) + sorted(self.options["spec_inputs"])
        for key in names:
            self.add_input(key, val=1.0)
        for key in sorted(solver.provides):
            self.add_output(key, val=1.0)
        self._input_names = tuple(names)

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

    def compute(self, inputs, outputs) -> None:
        solver = self.options["solver"]
        spec = _spec_with(self.options["spec"], self.options["spec_inputs"], inputs)

        state = EngineState().with_values({k: inputs[k][0] for k in solver.requires})
        result = solver.solve(spec, state)

        for key in solver.provides:
            outputs[key] = result.get(key)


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
