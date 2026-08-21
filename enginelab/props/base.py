"""The ``PropertySource`` protocol: what a chamber-property backend must provide.

Written before any backend, the same way ``physics/protocols.py`` was written
before any solver. The point is that the differentiated path depends on the
*protocol*, never on which library happens to be installed.

**Two implementations, deliberately asymmetric.**

``props/cea.py`` calls rocketcea. It is accurate, compiled, real-valued and slow,
and complex-step cannot traverse it (R4). It runs **offline only**.

``props/surrogate.py`` evaluates a fitted polynomial in pure numpy. It is the only
module under ``props/`` that ``physics/`` may import, and the only one that is
complex-safe.

``props/fit.py`` is the bridge: it samples the first to produce the coefficients
the second reads. That direction is one-way and must stay so.

Units: bare SI throughout (R7). Pressure Pa, temperature K, molar mass kg/mol,
velocity m/s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from enginelab.core.smooth import Numeric

__all__ = ["ChamberProperties", "PropertySource"]


@dataclass(frozen=True)
class ChamberProperties:
    """Equilibrium combustion products at the chamber, in SI.

    These are exactly the four numbers ``core.schema.GasProperties`` carries, so a
    backend result and a caller-supplied override are interchangeable at the point
    of use. ``mw`` is **kg/mol**, not g/mol: CEA reports g/mol and the conversion
    happens once, at the wrapper boundary (R7).

    The four values are ``Numeric``, not ``float``, and that is not laxity. During
    a complex-step derivative pass they are genuinely **complex** -- the imaginary
    part is the derivative. Annotating them ``float`` would have been a type that
    lies about the one code path R5 depends on, and mypy was right to object.

    ``out_of_envelope`` is not an error. A gradient optimizer deliberately probes
    infeasible designs (R1), so a query outside the fitted region must return a
    finite number *and* say that it did.
    """

    gamma: Numeric
    mw: Numeric
    t_c: Numeric
    c_star: Numeric
    source: str
    out_of_envelope: bool = False


class PropertySource(Protocol):
    """A backend that supplies chamber properties for a propellant pair.

    ``mr_ratio`` is the mixture ratio **as a fraction of stoichiometric**, not the
    absolute ratio (R9). One bound, ``[0.3, 1.2]``, then works for every pair, and
    the caller never has to know the pair's stoichiometry to stay in range.
    """

    #: Human-readable backend name, used in the ``source`` provenance string.
    name: str

    def chamber(self, pair: str, p_c: float, mr_ratio: float) -> ChamberProperties:
        """Chamber properties at ``(p_c, mr_ratio)`` for the named pair.

        ``pair`` is a normalised key from ``props/resolve.py``, never a raw user
        string -- resolution and spelling live in exactly one place.
        """
        ...
