"""C1-continuous, complex-safe replacements for the constructs R3 prohibits.

Every differentiated path in this package is built on these primitives, which is
why this module declares ``__DIFFERENTIATED__ = True`` even though it lives under
``core/`` (where the default would be False) and why the rule checker refuses to
let it opt out.

Two properties are required of everything here and are tested rather than
asserted:

* **C1 continuous.** No branch on a floating-point quantity, so the optimizer
  never sees a kink it can mistake for a stationary point.
* **Complex-safe.** Every operation is analytic, so complex-step
  differentiation (R5) propagates through it at machine precision.

The smoothing parameter ``eps`` must be narrower than the solver's convergence
tolerance and wide enough that the derivative stays finite (R3). ``1e-8`` is the
default; profile before changing it.

All quantities are dimensionless or bare SI floats (R7): these are numeric
primitives, called from inside solver cores where units have already been
stripped at the boundary.
"""

from __future__ import annotations

__DIFFERENTIATED__ = True

import numpy as np

__all__ = [
    "EPS",
    "Numeric",
    "deg_to_rad",
    "smooth_abs",
    "smooth_relu",
    "smooth_max",
    "smooth_min",
    "sigmoid",
    "blend",
    "churchill_1977",
]

#: What every primitive here accepts and returns.
#:
#: Complex is not an afterthought in this alias -- it is the point. Complex-step
#: (R5) pushes an imaginary perturbation through these functions, so a signature
#: narrowed to ``float`` would be a lie about the contract, and one a type
#: checker would then enforce against the calling code.
Numeric = float | complex | np.ndarray

#: Default smoothing parameter. See R3 on selection.
EPS = 1e-8


def deg_to_rad(degrees: Numeric) -> Numeric:
    """Degrees to radians, complex-safe.

    **Use this instead of ``np.radians``.** Measured on numpy 2.x:
    ``np.radians``, ``np.degrees``, ``np.deg2rad``, ``np.rad2deg``,
    ``np.arctan2`` and ``np.hypot`` all raise
    ``TypeError: ufunc ... not supported for the input types`` on a complex
    argument, exactly as ``fluids`` does with ``math.log`` (section 10). Every
    transcendental you would expect to be fussier -- ``sin``, ``cos``, ``tan``,
    ``arctan``, ``sqrt``, ``exp``, ``log`` -- is complex-safe, which is what makes
    this set so easy to walk into.

    The degree conversions are the dangerous ones. Rocketry literature quotes
    every wall angle, cone angle and gimbal limit in degrees, so converting is the
    first thing any contour or geometry routine does, and reaching for
    ``np.radians`` there kills complex-step at the very top of the call.

    A multiplication has none of that problem, and is exact for the same inputs.
    """
    return degrees * (np.pi / 180.0)


def smooth_abs(x: Numeric, eps: float = EPS) -> Numeric:
    """``|x|``, smoothed.

    ``sqrt(x**2 + eps**2)``. Exact for ``|x| >> eps``; rounds the corner at the
    origin into an arc of radius ``eps``, where true ``abs`` has no derivative.

    Replaces ``abs(x)`` / ``np.abs(x)``, which are not analytic and therefore
    silently wrong under complex-step.

    **Domain.** ``x * x`` overflows for ``|x|`` above ``sqrt(float64 max)``,
    about ``1.3e154``, and the result is ``inf`` beyond that. This is left
    unguarded deliberately: the threshold sits some 140 orders of magnitude above
    the largest quantity this module handles (chamber pressure, ~1e7 Pa), and an
    overflow-safe rewrite would either branch on magnitude (R3) or diverge the
    real and complex code paths, which is a far likelier source of a wrong
    derivative than an input that cannot occur. The bound is pinned by a test so
    it stays a known property rather than a latent surprise.
    """
    return np.sqrt(x * x + eps * eps)


def smooth_relu(x: Numeric, eps: float = EPS) -> Numeric:
    """``max(x, 0)``, smoothed.

    ``(x + smooth_abs(x)) / 2``. Approaches ``x`` for ``x >> eps`` and ``0`` for
    ``x << -eps``, with a continuous derivative through the transition.
    """
    return 0.5 * (x + smooth_abs(x, eps))


def smooth_max(a: Numeric, b: Numeric, eps: float = EPS) -> Numeric:
    """``max(a, b)``, smoothed, via the shift identity ``max(a,b) = b + relu(a-b)``.

    Deliberately *not* LogSumExp. Naive LSE overflows, and the standard
    stabilisation subtracts a ``max(...)`` -- which R3 bans and which breaks
    under complex input. This form needs no exponentials, so it cannot overflow,
    and every operation stays analytic.

    For an n-way maximum across stations use ``om.KSComp`` (R8), not a fold over
    this function: KS gives a smooth conservative approximation in one shot and
    OpenMDAO already provides it.
    """
    return b + smooth_relu(a - b, eps)


def smooth_min(a: Numeric, b: Numeric, eps: float = EPS) -> Numeric:
    """``min(a, b)``, smoothed, via ``min(a,b) = a - relu(a-b)``."""
    return a - smooth_relu(a - b, eps)


def sigmoid(x: Numeric, x0: Numeric = 0.0, width: float = 1.0) -> Numeric:
    """Smooth 0 -> 1 transition centred on ``x0``, reaching ~0.88 at ``x0 + width``.

    Written as ``(1 + tanh(z/2)) / 2`` rather than ``1 / (1 + exp(-z))``: they are
    algebraically identical, but ``tanh`` saturates to +-1 rather than dividing by
    an overflowed exponential, so the result is finite for every input (R1).

    Note that "saturates" describes the *value*, not the computation. numpy's
    real ``tanh`` saturates silently, but its complex ``tanh`` -- the one
    complex-step actually goes through -- raises an overflow RuntimeWarning at
    large arguments while still returning the correct saturated value. The
    warning is suppressed here rather than left to surface as a spurious failure
    under ``-W error``.

    ``width`` controls how abrupt the blend is. Narrow widths approach a step
    and give the optimizer a near-discontinuity to fall into, which is the thing
    R3 exists to prevent -- keep it comparable to the scale over which the
    blended quantity genuinely changes.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return 0.5 * (1.0 + np.tanh(0.5 * (x - x0) / width))


def blend(
    lo: Numeric, hi: Numeric, x: Numeric, x0: Numeric = 0.0, width: float = 1.0
) -> Numeric:
    """Blend smoothly from ``lo`` to ``hi`` as ``x`` passes ``x0``.

    The sanctioned replacement for ``np.where(x > x0, hi, lo)``. A genuine smooth
    blend still needs an ``# R3-EXEMPT:`` comment at the call site explaining why
    a blend is physically justified there -- the checker cannot judge that.
    """
    s = sigmoid(x, x0, width)
    return lo + (hi - lo) * s


def churchill_1977(Re: Numeric, eD: Numeric) -> Numeric:
    """Darcy friction factor, Churchill (1977), spanning all flow regimes.

    Analytically continuous across the laminar-turbulent transition and includes
    roughness, which is why R3 prescribes it in place of
    ``if Re < 2300: laminar else: turbulent``.

    .. math::
        f_D = 8\\left[\\left(\\frac{8}{Re}\\right)^{12}
              + (A_2 + A_3)^{-3/2}\\right]^{1/12}

    with :math:`A_2 = \\left[2.457\\ln\\left((7/Re)^{0.9}
    + 0.27\\,\\epsilon/D\\right)\\right]^{16}` and
    :math:`A_3 = (37530/Re)^{16}`.

    Parameters
    ----------
    Re : float
        Reynolds number, dimensionless. Must be strictly positive; see Domain.
    eD : float
        Relative roughness, dimensionless.

    Returns
    -------
    float
        Darcy friction factor, dimensionless.

    Notes
    -----
    **Confidence: correlated.** This is an empirical correlation, not
    first-principles physics.

    **Validity range: unrecorded.** The source states "No range of validity
    specified for this equation." That is reported rather than guessed at
    (CLAUDE.md section 14). It does reproduce the laminar limit ``64/Re``
    exactly, which is a meaningful check but not a validity range.

    **Why this is not ``fluids.friction.Churchill_1977``.** That implementation
    calls ``math.log``, which raises ``TypeError`` on complex input, so it cannot
    be reached under complex-step. This reimplementation on ``np.log`` reproduces
    it to zero relative error at the published reference point and is
    complex-safe. ``fluids`` remains the validation reference -- see
    ``tests/test_smooth.py``.

    **Domain.** ``Re`` must be strictly positive. The correlation is genuinely
    unbounded as ``Re -> 0`` (it recovers ``64/Re``), so no finite value can be
    returned there and none is invented. Callers must supply a positive Reynolds
    number by construction (R9), not by clamping (R2).

    References
    ----------
    Churchill, S.W. "Friction factor equation spans all fluid flow regimes."
    Chemical Engineering Journal 91 (1977): 91-92.
    """
    # Overflow is mathematically benign here and is allowed to happen: as Re
    # falls, A3 grows until it saturates to inf, at which point (A2+A3)**-1.5
    # underflows to zero and the expression collapses to exactly the laminar
    # 64/Re limit -- the correct answer, reached by the correct route. Letting a
    # RuntimeWarning escape would turn a right answer into a test failure.
    with np.errstate(over="ignore", divide="ignore"):
        A3 = (37530.0 / Re) ** 16
        A2 = (2.457 * np.log((7.0 / Re) ** 0.9 + 0.27 * eD)) ** 16
        inner = (8.0 / Re) ** 12 + 1.0 / (A2 + A3) ** 1.5
        return 8.0 * inner ** (1.0 / 12.0)
