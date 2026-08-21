"""The divergent section: an exact cone, or a Rao parabola when told the angles.

Owns everything downstream of the throat plane. ``physics/geometry/contour.py``
owns the chamber, the contraction and the assembly.

**Conical is the default, and it is exact.** ``pct_bell`` is *defined* as length
relative to a 15-degree cone at the same area ratio, so the length follows from
its definition and the half-angle follows from the length. No empirical data is
involved, and ``pct_bell`` genuinely changes the shape rather than sitting inert.

**The Rao parabola is opt-in, because this package does not have the data.** The
thrust-optimised contour needs two wall angles, ``theta_n`` at the start of the
parabola and ``theta_e`` at the exit, and those exist only as a **chart** --
Rao's 1961 wall-angle graph, which every implementation re-digitises by eye.
Section 14 forbids inventing coefficients, and R3 separately bans ``np.interp``
on raw tables inside a differentiated module, so shipping a digitisation would
break two rules at once. Supply the angles and you get the parabola; leave them
unset and you get the cone.

Where to get them: G.V.R. Rao, *Approximation of Optimum Thrust Nozzle Contour*
(1960) and *Recent Developments in Rocket Nozzle Configurations* (1961); the
charts are reproduced in Sutton & Biblarz, in Huzel & Huang, and in NASA SP-8120.

**On ``np.arctan2``: do not use it here.** It raises
``TypeError: ufunc 'arctan2' not supported for the input types`` the moment
complex-step reaches it -- the same trap section 10 records for ``fluids`` and
``math.log``, in numpy itself. ``np.arctan`` is complex-safe and is used instead,
which is fine because every denominator below is positive by construction.

Units: bare SI (R7). Lengths m, angles **radians** internally; ``GeometrySpec``
carries degrees because that is how the charts and the literature quote them, and
the conversion happens once on entry.
"""

from __future__ import annotations

import numpy as np

from enginelab.core.smooth import Numeric, deg_to_rad, smooth_max

__all__ = [
    "REFERENCE_HALF_ANGLE_DEG",
    "bell_length",
    "throat_arc",
    "cone_half_angle",
    "divergent_profile",
]

#: The reference cone against which ``pct_bell`` is defined: a 15-degree
#: half-angle conical nozzle at the same area ratio. This is the definition of
#: "percent bell", not a modelling choice.
REFERENCE_HALF_ANGLE_DEG = 15.0

#: Fixed-point steps for the cone-angle solve. A FIXED count, not a
#: ``while not converged`` loop: branch-free, so it is C1 and complex-safe (R3),
#: it cannot fail to terminate (R1), and complex-step differentiates straight
#: through it. Same reasoning as ``NEWTON_STEPS`` in ``tier0_isentropic``.
#: The map is a mild contraction -- the throat arc perturbs the naive angle by a
#: few percent -- so this is generous.
ANGLE_STEPS = 8

#: Floor on the axial run available to the divergent section, as a fraction of
#: throat radius. Inside the design box (eps >= 3, pct_bell >= 60) the run is
#: ~1.6 throat radii against an arc reach of at most 0.382, so this never binds.
#: It exists because R1 is categorical about inputs the schema forbids but a
#: property test will still hand us -- as eps approaches 1 the bell length goes
#: to zero and the tangent solve would divide by it.
MIN_RUN_FRACTION = 1e-3


def bell_length(r_throat: Numeric, eps: Numeric, pct_bell: Numeric) -> Numeric:
    """Axial length from the throat plane to the exit plane [m].

    ``pct_bell`` percent of a 15-degree conical nozzle reaching the same area
    ratio. Straight from the definition:
    ``L_15 = R_t (sqrt(eps) - 1) / tan(15 deg)``.
    """
    reference = (
        r_throat * (np.sqrt(eps) - 1.0) / np.tan(deg_to_rad(REFERENCE_HALF_ANGLE_DEG))
    )
    return 0.01 * pct_bell * reference


def throat_arc(
    angle: Numeric, r_throat: Numeric, r_arc_div: Numeric
) -> tuple[Numeric, Numeric]:
    """A point on the divergent throat arc, at ``angle`` radians from the throat.

    The arc is tangent to the throat plane, so its centre sits directly above the
    throat at ``r = R_t + R2``. At ``angle = 0`` this returns the throat itself,
    which is what makes the assembled contour close exactly.
    """
    r_arc = r_arc_div * r_throat
    return r_arc * np.sin(angle), r_throat + r_arc * (1.0 - np.cos(angle))


def _axial_run(length: Numeric, x_arc: Numeric, r_throat: Numeric) -> Numeric:
    """Axial distance still to cover after the throat arc, floored (R1).

    ``smooth_max`` rather than ``max``: this is a differentiated path. The floor
    is documented on ``MIN_RUN_FRACTION`` and cannot bind on an admissible design.
    """
    return smooth_max(length - x_arc, MIN_RUN_FRACTION * r_throat)


def cone_half_angle(
    r_throat: Numeric,
    eps: Numeric,
    pct_bell: Numeric,
    r_arc_div: Numeric,
    steps: int = ANGLE_STEPS,
) -> Numeric:
    """Half-angle of the conical divergent section [rad].

    Not simply ``atan((R_e - R_t)/L)``: the cone does not start at the throat, it
    starts where the divergent throat arc leaves off, and *that* point depends on
    the angle being solved for. Fixed-point iteration closes the loop:

        theta <- atan( (R_e - r_arc(theta)) / (L - x_arc(theta)) )

    The result is the angle at which the cone is tangent to the arc, so the
    contour has no kink at the join.
    """
    r_exit = r_throat * np.sqrt(eps)
    length = bell_length(r_throat, eps, pct_bell)

    # Naive cone from the throat, ignoring the arc. Only a starting point.
    angle = np.arctan((r_exit - r_throat) / _axial_run(length, 0.0 * r_throat, r_throat))
    for _ in range(steps):
        x_arc, r_arc = throat_arc(angle, r_throat, r_arc_div)
        angle = np.arctan((r_exit - r_arc) / _axial_run(length, x_arc, r_throat))
    return angle


def _control_point(
    x_n: Numeric, r_n: Numeric, theta_n: Numeric,
    x_e: Numeric, r_e: Numeric, theta_e: Numeric,
) -> tuple[Numeric, Numeric]:
    """Where the two wall tangents meet -- the Bezier control point.

    Rao's construction is a quadratic through the arc-exit point and the nozzle
    exit, with its control point at the intersection of the wall tangents there.

    The denominator is ``tan(theta_n) - tan(theta_e)``, which is strictly
    positive for a real contour because the wall always turns *inward* from
    throat to exit. It is floored anyway with ``smooth_max``: equal angles are a
    straight cone, which is the correct limit rather than an error, and R1 does
    not care that the schema already forbids it.
    """
    slope_n, slope_e = np.tan(theta_n), np.tan(theta_e)
    intercept_n = r_n - slope_n * x_n
    intercept_e = r_e - slope_e * x_e
    spread = smooth_max(slope_n - slope_e, 1e-9)
    x_q = (intercept_e - intercept_n) / spread
    return x_q, slope_n * x_q + intercept_n


def divergent_profile(
    t: np.ndarray,
    r_throat: Numeric,
    eps: Numeric,
    pct_bell: Numeric,
    r_arc_div: Numeric,
    theta_n: Numeric | None = None,
    theta_e: Numeric | None = None,
) -> tuple[Numeric, Numeric, Numeric]:
    """``(x, r, theta_start)`` for the divergent section, throat plane at x = 0.

    ``t`` is a **fixed real** parameter array on ``[0, 1]``. No design variable
    touches it; only the mapping below is design-dependent. That is what keeps
    complex-step alive through an array: every value takes its dtype from the
    arithmetic that produced it, so nothing is ever written into a preallocated
    real buffer (R3, and the numpy 2.x trap in section 10).

    ``theta_start`` is returned so the caller can build the throat arc that meets
    this section tangentially, without solving the same fixed point twice.

    Angles are radians. Passing both ``theta_n`` and ``theta_e`` selects the Rao
    parabola; passing neither selects the exact cone. Branching on ``is None`` is
    a branch on *configuration*, not on a float, so it is R3-clean.
    """
    r_exit = r_throat * np.sqrt(eps)
    length = bell_length(r_throat, eps, pct_bell)

    if theta_n is None or theta_e is None:
        angle = cone_half_angle(r_throat, eps, pct_bell, r_arc_div)
        x_start, r_start = throat_arc(angle, r_throat, r_arc_div)
        # Straight line from the arc tangent point to the exit lip.
        return (
            x_start + t * (length - x_start),
            r_start + t * (r_exit - r_start),
            angle,
        )

    x_start, r_start = throat_arc(theta_n, r_throat, r_arc_div)
    x_q, r_q = _control_point(x_start, r_start, theta_n, length, r_exit, theta_e)

    # Quadratic Bezier. Pure algebra: C-infinity in t and smooth in every design
    # variable, which is more than R3 asks for.
    one_minus = 1.0 - t
    x = one_minus**2 * x_start + 2.0 * t * one_minus * x_q + t**2 * length
    r = one_minus**2 * r_start + 2.0 * t * one_minus * r_q + t**2 * r_exit
    return x, r, theta_n
