"""``EngineState`` -- the result container passed between solvers.

Two things live here that are usually bolted on afterwards, and are first-class
because leaving them optional is how a model starts producing confident wrong
answers:

**The R1 failure contract.** ``converged``, ``residual`` and ``fallback_source``
travel with the numbers. A solver that does not converge still returns its last
finite iterate and says so; it does not raise, and it does not return a large
penalty constant, because a constant has zero gradient and the optimizer reads
the resulting plateau as convergence.

**Section 13's honesty fields.** Every quantity carries a confidence label, and
uncertain quantities carry a band rather than a bare number. Mass estimating
relations are regressions with roughly +-30% error; reporting one to three
significant figures implies a precision that does not exist.

The container is a frozen dataclass of plain values, not an xarray object. That
was decided by measurement against the ~10 ms Tier-0 budget, and both criteria
came out against xarray:

* **Cost.** ``Dataset`` construction measured 2.17 ms, 21.7% of the budget, against
  3.7 us for this dataclass -- 588x. Solvers run 10^4-10^5 times.
* **Correctness, and this is the serious one.** Assigning a complex value into a
  real ``DataArray`` emits a ``ComplexWarning`` and *silently discards the
  imaginary part*. Raw numpy 2.x raises ``TypeError`` on the same operation.
  A silently zeroed derivative is the worst failure mode complex-step has,
  because nothing raises and the optimizer simply sees a flat direction.

``to_dataset()`` converts at the *output* boundary, where the cost is paid once
and no derivative is in flight. xarray is an optional extra so the hot path
cannot quietly come to depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Iterable, Literal, Mapping

__all__ = ["Confidence", "QuantityMeta", "EngineState"]

#: What a number in an ``EngineState`` actually is (section 13).
#:
#: ``predicted``       derived from first-principles physics (Isp, c*, area ratios)
#: ``correlated``      empirical correlation fitted to data (Bartz, friction, MERs)
#: ``screening_only``  a rule of thumb for rejecting bad designs, NOT a prediction
Confidence = Literal["predicted", "correlated", "screening_only"]


@dataclass(frozen=True, slots=True)
class QuantityMeta:
    """Provenance for one quantity. Kept alongside the value, never inferred."""

    units: str
    confidence: Confidence
    #: Relative half-width of the uncertainty band, e.g. 0.30 for a +-30% MER.
    #: ``None`` means "no band recorded", which is not the same as "no uncertainty".
    uncertainty_rel: float | None = None
    #: Where the number came from: solver name, correlation, or citation.
    source: str = ""
    #: True when the query fell outside a correction factor's calibration
    #: envelope. Extrapolating an MFK fit outside its sampled region is
    #: unreliable and section 8 requires it be flagged, not silently returned.
    out_of_envelope: bool = False


@dataclass(frozen=True, slots=True)
class EngineState:
    """An immutable bag of physical quantities plus how much to trust them.

    Immutable because R3 bans in-place mutation: complex-step dies the moment a
    complex value is written into a real array, and pure functions are also what
    keeps a later move to JAX reverse-mode mechanical.
    """

    # default_factory, not default=MappingProxyType({}): Python 3.11's
    # dataclasses rejects any unhashable default, and mappingproxy is
    # unhashable, so a shared frozen default raises at import time there. 3.12
    # relaxed the check, which is why this only ever failed on one CI row.
    # __post_init__ re-wraps whatever arrives, so a plain dict is the right
    # default -- the instance still ends up holding a mappingproxy.
    values: Mapping[str, Any] = field(default_factory=dict)
    meta: Mapping[str, QuantityMeta] = field(default_factory=dict)

    # -- R1 failure contract ------------------------------------------------
    converged: bool = True
    residual: float = 0.0
    #: Which tier supplied the numbers when the intended solver failed.
    #: ``None`` means they came from the solver that was asked for.
    fallback_source: str | None = None

    def __post_init__(self) -> None:
        # Freeze the mappings so "frozen" means the contents too, not just the
        # attribute bindings.
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))

    # -- access -------------------------------------------------------------

    def __contains__(self, name: str) -> bool:
        return name in self.values

    def get(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)

    def missing(self, names: Iterable[str]) -> frozenset[str]:
        """Which of ``names`` this state does not carry.

        Used against a solver's ``requires`` to order the graph, rather than
        letting a solver discover the gap by indexing into nothing.
        """
        return frozenset(n for n in names if n not in self.values)

    # -- derivation ---------------------------------------------------------

    def with_values(
        self,
        values: Mapping[str, Any],
        meta: Mapping[str, QuantityMeta] | None = None,
    ) -> EngineState:
        """Return a new state with ``values`` merged in. Never mutates."""
        merged = dict(self.values)
        merged.update(values)
        merged_meta = dict(self.meta)
        if meta:
            merged_meta.update(meta)
        return replace(self, values=merged, meta=merged_meta)

    def as_failed(self, residual: float, fallback_source: str) -> EngineState:
        """Mark non-convergence while keeping the last finite iterate.

        The values are deliberately preserved. Returning NaN would poison the
        optimizer's line search, and returning a fixed large penalty would give
        it a zero-gradient plateau to mistake for an optimum (R1).
        """
        return replace(
            self,
            converged=False,
            residual=float(residual),
            fallback_source=fallback_source,
        )

    # -- section 13 ---------------------------------------------------------

    def confidence_of(self, name: str) -> Confidence | None:
        m = self.meta.get(name)
        return m.confidence if m else None

    def band(self, name: str) -> tuple[float, float] | None:
        """``(lo, hi)`` for a quantity with a recorded uncertainty, else ``None``.

        ``None`` means no band was recorded. Treating that as "exact" is exactly
        the mistake section 13 is guarding against.
        """
        m = self.meta.get(name)
        if m is None or m.uncertainty_rel is None:
            return None
        value = float(self.values[name])
        half = abs(value) * m.uncertainty_rel
        return (value - half, value + half)

    def bands_overlap(self, other: EngineState, name: str) -> bool | None:
        """Whether two designs are distinguishable in ``name``.

        Section 13: designs whose uncertainty bands overlap MUST be treated as
        equivalent, not ranked. Ranking two mass estimates that differ by less
        than their +-30% bands is reading noise as signal.

        Returns ``None`` when either side has no band, because "unknown" and
        "distinguishable" are different answers.
        """
        a, b = self.band(name), other.band(name)
        if a is None or b is None:
            return None
        return a[0] <= b[1] and b[0] <= a[1]

    def flagged_out_of_envelope(self) -> frozenset[str]:
        """Quantities whose correction factors were extrapolated (section 8)."""
        return frozenset(n for n, m in self.meta.items() if m.out_of_envelope)

    def screening_only(self) -> frozenset[str]:
        """Quantities that are rules of thumb, not predictions.

        Combustion instability is never predicted by this module. Anything here
        must not be described as a prediction in a report or a docstring.
        """
        return frozenset(
            n for n, m in self.meta.items() if m.confidence == "screening_only"
        )

    # -- output boundary ----------------------------------------------------

    def to_dataset(self) -> Any:
        """Convert to an ``xarray.Dataset`` for inspection, storage or plotting.

        Output boundary only -- never call this inside a solver. xarray is an
        optional extra precisely so the in-loop path cannot come to depend on it.
        """
        try:
            import xarray as xr
        except ImportError as exc:  # pragma: no cover - exercised by packaging test
            from enginelab.core.errors import MissingExtraError

            raise MissingExtraError("xarray", "xr", "EngineState.to_dataset()") from exc

        data = {}
        for name, value in self.values.items():
            m = self.meta.get(name)
            attrs = (
                {
                    "units": m.units,
                    "confidence": m.confidence,
                    "uncertainty_rel": (
                        "unrecorded" if m.uncertainty_rel is None else m.uncertainty_rel
                    ),
                    "source": m.source,
                    "out_of_envelope": int(m.out_of_envelope),
                }
                if m
                else {}
            )
            data[name] = xr.DataArray(value, attrs=attrs)

        return xr.Dataset(
            data,
            attrs={
                "converged": int(self.converged),
                "residual": self.residual,
                "fallback_source": self.fallback_source or "",
            },
        )
