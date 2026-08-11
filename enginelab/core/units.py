"""The one unit registry (R7).

Rocket literature mixes SI and imperial freely -- Bartz is commonly published in
imperial -- and a unit error there is silent and catastrophic. So anything
crossing a public boundary carries units.

**The registry is obtained, not constructed.** ``pint.get_application_registry()``
returns the process-wide application registry, creating a default lazily if
nobody has set one. A private ``UnitRegistry()`` would be wrong here: Pint raises
``ValueError: Cannot operate with Quantity and Quantity of different registries``,
so a consuming project with its own registry could not pass a ``Quantity`` across
our boundary at all. This package is imported by other projects, so that case is
the normal one, not the exotic one.

A consumer with an existing registry should install it before importing us::

    import pint
    pint.set_application_registry(my_registry)
    from enginelab import api

R7's permitted exception keeps the blast radius small: solver numeric cores work
in bare SI floats, so units only appear at public boundaries.
"""

from __future__ import annotations

from typing import Any

import pint

__all__ = ["ureg", "Q_", "to_si", "as_quantity"]

#: The process-wide registry. See the module docstring for why this is obtained
#: rather than constructed.
#:
#: Typed as Any: pint's get_application_registry() carries no annotations and
#: UnitRegistry is generic, so a precise type here would be invented rather than
#: derived. Saying Any is the honest description of what pint actually promises.
ureg: Any = pint.get_application_registry()  # type: ignore[no-untyped-call]

#: Shorthand for constructing quantities.
Q_ = ureg.Quantity


def as_quantity(value: Any, unit: str) -> Any:
    """Attach ``unit`` to a bare number, or verify a Quantity is compatible.

    Bare numbers are *assumed* to already be in ``unit`` rather than rejected,
    because solver cores hand back bare SI floats by design (R7). Passing a
    ``Quantity`` in a different but compatible unit converts it; an incompatible
    one raises, which is the point.
    """
    if isinstance(value, ureg.Quantity):
        return value.to(unit)
    return Q_(value, unit)


def to_si(value: Any, unit: str) -> float:
    """Convert to a bare float in ``unit``, for handing into a numeric core.

    Use this at the entry of a solver, once, and work in bare SI thereafter.
    Document the assumed unit in the solver's docstring (R7).
    """
    return float(as_quantity(value, unit).magnitude)
