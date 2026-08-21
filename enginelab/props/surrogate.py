"""Smooth chamber-property fits. EVALUATION ONLY.

**The only module under ``props/`` that ``physics/`` may import** (R4), and the
only one that is complex-safe. Everything here is pure numpy over the literal
coefficients in ``props/_fitted.py``; nothing compiled, nothing real-valued,
nothing that can raise.

Why a polynomial and not Kriging. ``smt`` lives behind the ``[surrogate]`` extra,
and section 7 requires that a bare ``pip install enginelab`` run Tier 0 end to end.
A tensor-product Chebyshev polynomial needs nothing but numpy, is C-infinity
rather than merely C1 (R3), and evaluates in microseconds.

**What this surrogate knowingly gets wrong.** For LOX/RP-1 below
``mr_ratio ~= 0.45``, CEA's chamber properties have a genuine kink where condensed
carbon appears -- 4.4% by mass of ``C(gr)`` at ``mr_ratio = 0.30``, none by 0.40.
A polynomial cannot reproduce a kink, and it should not try: R3 exists precisely
because an optimizer stalls on one. So the fit smooths through it, and the price
is a worst-case 1.1e-2 relative error in T_c inside that band, against 1.9e-3
above it. Both numbers are recorded in ``_fitted.ACCURACY`` and neither is
averaged away. N2O4/MMH has no such boundary and agrees with CEA to ~1e-6.

Units: bare SI (R7). Pressure Pa, temperature K, molar mass kg/mol, velocity m/s.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from enginelab.core.smooth import Numeric, smooth_max, smooth_min
from enginelab.props._fitted import ACCURACY, PROVENANCE, TABLES, WORST_REL
from enginelab.props.base import ChamberProperties
from enginelab.props.resolve import normalise, resolve_pair

__all__ = [
    "chamber",
    "chebyshev_basis",
    "fitted_pairs",
    "accuracy_of",
    "mr_stoich_of",
    "pair_key",
    "resolve_pair",
    "SurrogateSource",
]

#: This module is on the differentiated path and opts in explicitly: the layer
#: default for ``props/`` is False, and everything else in this package is offline.
__DIFFERENTIATED__ = True


def fitted_pairs() -> frozenset[str]:
    """Propellant pairs with a fitted table."""
    return frozenset(TABLES)


def accuracy_of(pair: str) -> dict[str, dict[str, float]]:
    """Measured held-out accuracy for a pair, per quantity.

    Public because section 13 requires an output to carry what it is worth, and a
    consumer deciding whether 1e-2 matters needs to be able to read the number
    rather than take the docstring's word for it.
    """
    return ACCURACY[pair]


def pair_key(oxidiser: str, fuel: str) -> str:
    """Normalise a propellant pair to its table key. **Never raises.**

    The raising variant is ``resolve_pair``, re-exported here for the boundary.
    Both live in ``props/resolve.py``; they are surfaced through this module
    because R10 lets ``physics/`` reach ``props.surrogate`` and nothing else, and
    a second copy of the alias table is precisely the drift R10 is guarding
    against. ``props`` importing ``props`` is a same-layer import and allowed.
    """
    return f"{normalise(oxidiser)}/{normalise(fuel)}"


def mr_stoich_of(pair: str) -> float:
    """Stoichiometric mixture ratio used when the pair was fitted.

    Taken from CEA at equivalence ratio 1, not from a table of typed-in constants.
    """
    return float(TABLES[pair]["mr_stoich"])


def chebyshev_basis(x: Numeric, degree: int) -> tuple[Numeric, ...]:
    """``(T_0(x), ..., T_degree(x))`` by the three-term recurrence.

    ``T_0 = 1``, ``T_1 = x``, ``T_{n+1} = 2x T_n - T_{n-1}``.

    Written out rather than delegated to ``numpy.polynomial``, for two reasons
    that both matter here. It has to survive a complex ``x``, and it has to avoid
    preallocating an array and filling it -- numpy 2.x raises on assigning a
    complex value into a real array, which is exactly the trap section 10 records
    and exactly what R3's ban on in-place mutation prevents. Building a tuple by
    appending whole values sidesteps both: every element is created at the dtype
    of the arithmetic that produced it.

    ``props/fit.py`` builds the same basis independently with ``chebvander``, and
    ``tests/test_props.py`` asserts the two agree. The duplication is deliberate:
    the recurrence is the part that could be wrong, so it is checked against a
    reference rather than shared with one.

    Built unconditionally up to degree 1 and sliced, rather than guarded by
    ``if degree >= 1``. The guard would be a branch, and the gate is right to
    reject it even though ``degree`` is an integer: the cheapest way to keep a
    differentiated module obviously branch-free is to not write the branch.
    """
    terms: list[Numeric] = [1.0 + 0.0 * x, x]
    for _ in range(2, degree + 1):
        terms.append(2.0 * x * terms[-1] - terms[-2])
    return tuple(terms[: degree + 1])


def _evaluate(coeffs: Any, u: Numeric, v: Numeric) -> Numeric:
    """Tensor-product Chebyshev sum, ``sum_ij c_ij T_i(u) T_j(v)``.

    A pure expression with no mutation and no branching, so complex-step passes
    straight through it (R3, R5).
    """
    basis_u = chebyshev_basis(u, len(coeffs) - 1)
    basis_v = chebyshev_basis(v, len(coeffs[0]) - 1)
    total = sum(
        t_u * sum(c * t_v for c, t_v in zip(row, basis_v))
        for row, t_u in zip(coeffs, basis_u)
    )
    # cast, not float(): the value is genuinely complex during a complex-step
    # pass, and coercing it here would discard the derivative silently.
    return cast(Numeric, total)


#: Where the normalised coordinate is smoothly confined, in units of the box
#: half-width. Chosen by measurement, not by taste -- see ``_to_unit``.
SATURATION = 1.25

#: Floor on ``gamma - 1``, applied smoothly.
#:
#: Not a physical constant, and not a fudge either: it repairs a floating-point
#: absorption. Gamma is reconstructed as ``1 + exp(P)``, and deep in the confined
#: extrapolation ``exp(P)`` reaches ~1e-57, at which point ``1 + 1e-57`` rounds to
#: exactly 1.0 -- eight orders below the 2.2e-16 spacing of 1.0. A gamma of
#: exactly 1 puts a zero in the ``(gamma - 1)`` denominators all through
#: ``tier0_isentropic``, and ``sqrt(inf * 0)`` there is NaN. So the surrogate
#: stays finite while the solver reading it does not, which is an R1 violation one
#: module downstream. Found by a hypothesis probe at ``mr_ratio = 0``.
#:
#: 1e-6 is comfortably representable in ``gamma - 1`` and is ~1e5 times smaller
#: than any real combustion gamma excess (0.11-0.30), so it cannot bind anywhere
#: an admissible design can reach. Applied with ``smooth_max``, so it is C1 and
#: complex-safe; measured interior disturbance is ~2e-16 relative.
MIN_GAMMA_EXCESS = 1e-6


def _to_unit(x: Numeric, lo: float, hi: float, log: bool) -> Numeric:
    """Map a physical variable onto ``[-1, 1]``, confined smoothly at ±1.25.

    **Why confinement is needed at all.** A degree-16 Chebyshev polynomial grows
    like ``(2u)^16`` outside ``[-1, 1]``, and these fits are exponentiated on the
    way out. Measured: without confinement ``np.exp`` overflows to ``inf``, which
    is a flat R1 violation -- found by probing absurd inputs, not by reading the
    code.

    **Why 1.25.** Measured across every stored coefficient block: the largest
    fitted log value on the boundary is 130 at ±1.25 (so ``exp`` reaches 4e56,
    finite with room to spare) and 791 at ±1.35, which overflows. 1.25 is the
    round number comfortably inside that.

    **The R2 tension, named rather than hidden.** Confinement does asymptotically
    flatten the gradient far outside the box, and R2 exists to stop exactly that.
    Three things make it the right call here rather than a clamp in disguise:

    * The fitted box **is** the design box -- ``props/fit.py`` reads its bounds
      from ``DESIGN_VARIABLES`` rather than restating them -- and ``EngineSpec``
      validates ``p_c`` and ``mr_ratio`` to those same bounds. No admissible spec
      can reach the confined region at all.
    * ±1.25 leaves 25% of the box half-width as headroom, which is far more than
      an SLSQP line search overshooting a bound will ever use.
    * Inside the box the map is the identity to **1.5 ulps**, giving a worst-case
      induced error of ~8.5e-14 against a best recorded fit accuracy of 6.3e-7 --
      seven orders of magnitude down, so nothing measurable is given up.

    This follows the precedent already set by ``mach_from_area_ratio``, which
    floors its target for the same reason and documents the same tension.
    """
    if log:
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    unit = (2.0 * x - (lo + hi)) / (hi - lo)
    return smooth_min(smooth_max(unit, -SATURATION), SATURATION)


def chamber(pair: str, p_c: Numeric, mr_ratio: Numeric) -> ChamberProperties:
    """Chamber properties at ``(p_c, mr_ratio)``, always finite (R1).

    ``mr_ratio`` is a fraction of stoichiometric, not an absolute ratio (R9).

    Returns a value for every input, including inputs far outside the fitted box:
    a gradient optimizer deliberately probes infeasible designs, and a solver that
    refuses to answer there stalls the run. Outputs are positive by construction --
    ``c*``, ``T_c`` and ``MW`` come back through ``exp``, and gamma through
    ``1 + exp``, so the ``gamma > 1`` the schema requires cannot be violated by an
    extrapolated fit.
    """
    table = TABLES[pair]
    pc_lo, pc_hi, mr_lo, mr_hi = table["box"]
    u = _to_unit(p_c, pc_lo, pc_hi, log=True)
    v = _to_unit(mr_ratio, mr_lo, mr_hi, log=False)

    coeffs = table["coeffs"]
    c_star = np.exp(_evaluate(coeffs["c_star"], u, v))
    t_c = np.exp(_evaluate(coeffs["t_c"], u, v))
    mw = np.exp(_evaluate(coeffs["mw"], u, v))
    gamma = 1.0 + smooth_max(np.exp(_evaluate(coeffs["gamma"], u, v)), MIN_GAMMA_EXCESS)

    # Precomputed in _fitted.py rather than reduced here: max() is a prohibited
    # construct in a differentiated module (R3), and this is a constant anyway.
    worst = WORST_REL[pair]
    return ChamberProperties(
        gamma=gamma,
        mw=mw,
        t_c=t_c,
        c_star=c_star,
        source=(
            f"CEA surrogate, {pair}, fitted {PROVENANCE['generated']} "
            f"(rocketcea {PROVENANCE['rocketcea']}); "
            f"max held-out error {worst:.1e} relative"
        ),
        out_of_envelope=_outside(p_c, mr_ratio, table["box"]),
    )


def _outside(p_c: Numeric, mr_ratio: Numeric, box: Any) -> bool:
    """Whether a query sits outside the fitted box.

    This is a comparison on quantities that vary with a design variable, which is
    the R3 detection trigger -- but it feeds ``QuantityMeta.out_of_envelope``
    metadata and never the returned numbers, so it puts no branch on the
    differentiated path. ``np.real`` keeps it well-defined under complex-step,
    where the imaginary part is the derivative probe and not part of the value.
    """
    pc_lo, pc_hi, mr_lo, mr_hi = box
    p = float(cast(float, np.real(p_c)))
    r = float(cast(float, np.real(mr_ratio)))
    # The marker must sit on the line of the comparisons themselves: is_exempt
    # scans the violating node's own line span, and these Compares are one line.
    outside = (
        p < pc_lo or p > pc_hi or r < mr_lo or r > mr_hi  # R3-EXEMPT: metadata only
    )
    return bool(outside)


class SurrogateSource:
    """``props.base.PropertySource`` over the fitted tables. Complex-safe."""

    name = "surrogate"

    def chamber(self, pair: str, p_c: Numeric, mr_ratio: Numeric) -> ChamberProperties:
        """See :func:`chamber`."""
        return chamber(pair, p_c, mr_ratio)
