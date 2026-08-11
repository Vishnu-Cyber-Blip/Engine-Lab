"""Tier-0 nozzle performance from ideal rocket theory.

Algebraic, ~10 ms, intended for 10^4-10^5 evaluations (section 8).

**Tier 0 must never be deleted.** It has no convergence loop, so it always
returns a finite answer, and that is precisely what makes the R1 fallback
possible for every higher tier. A Tier-1 regen solve that fails to converge falls
back to a Tier-0 extrapolation rather than to NaN or to a penalty constant.

Units: bare SI throughout (R7). Pressure Pa, area m^2, velocity m/s, thrust N.
"""

from __future__ import annotations

import numpy as np

from enginelab.core.schema import EngineSpec
from enginelab.core.smooth import Numeric, smooth_relu
from enginelab.core.state import EngineState, QuantityMeta

#: Standard gravity, for the conventional definition of specific impulse [m/s^2].
G0 = 9.80665

#: Newton steps for the area-Mach inversion. Measured: the residual reaches
#: machine precision by 5 across the whole design box (gamma 1.10-1.40,
#: eps 3-200), and stays finite out to eps ~ 1e8. Twelve is margin for the
#: absurd corners a gradient optimizer will probe, at negligible cost.
#:
#: A FIXED count, not a `while not converged` loop: it is branch-free, so it is
#: C1 and complex-safe (R3), it cannot fail to terminate (R1), and complex-step
#: differentiates straight through it. This is a scalar inversion inside one
#: solver, not the multi-solver orchestration R8 prohibits.
NEWTON_STEPS = 12


def vandenkerckhove(gamma: Numeric) -> Numeric:
    """Gamma function of ideal rocket theory, ``sqrt(g) (2/(g+1))^((g+1)/(2(g-1)))``.

    Dimensionless. Relates c*, throat area and mass flow.
    """
    return np.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def area_ratio_of_mach(mach: Numeric, gamma: Numeric) -> Numeric:
    """``Ae/At`` for a given exit Mach number. Isentropic, dimensionless."""
    return (1.0 / mach) * (
        (2.0 + (gamma - 1.0) * mach * mach) / (gamma + 1.0)
    ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))


def mach_from_area_ratio(
    eps: Numeric, gamma: Numeric, steps: int = NEWTON_STEPS
) -> Numeric:
    """Invert the area-Mach relation for the supersonic branch.

    Newton in ``x = ln(M)``. Working in log space keeps ``M`` strictly positive
    by construction rather than by clamping, which is R9's reformulation
    principle applied to an internal iterate: the invalid region is not
    reachable, so there is nothing to clip and no gradient to flatten (R2).

    The relation has two roots for any ``eps > 1``; the starting guess selects
    the supersonic one.

    **Below ``eps = 1`` there is no root at all.** A converging-diverging nozzle
    cannot have an area ratio under 1 -- ``Ae/At = 1`` *is* the throat, and it is
    the minimum of the relation. So the target is floored at ``ln(eps) = 0``,
    which sends any ``eps <= 1`` to ``M -> 1``: the correct limiting answer, not
    a fudge. Without it the starting guess takes the square root of a negative
    number and returns NaN below ``eps = e**-0.5 ~ 0.607``, which R1 forbids.

    On the R2 tension, because it is real and worth naming rather than hiding:
    the floor does zero the derivative with respect to ``eps`` below 1. That is
    not a clamp concealing a valid design, it is the physics -- there is no
    supersonic solution there for the gradient to point at. Above 1, where every
    admissible design lives (the schema bounds ``eps >= 3``), ``smooth_relu`` is
    the identity to machine precision and the derivative is untouched.
    """
    # Floored at the throat; see the docstring on why this is not an R2 clamp.
    target = smooth_relu(np.log(eps))

    # Supersonic starting guess. Only has to land in the right basin -- Newton
    # does the rest, and the residual is at machine precision within 5 steps.
    # The 1.1 keeps the start strictly off M = 1, where dA/dM vanishes and a
    # Newton step would divide by zero.
    x = np.log(1.1 + np.sqrt(smooth_relu(2.0 * target + 1.0)))

    exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    for _ in range(steps):
        mach = np.exp(x)
        m2 = mach * mach
        residual = (
            -np.log(mach)
            + exponent * np.log((2.0 + (gamma - 1.0) * m2) / (gamma + 1.0))
            - target
        )
        # d(residual)/dM, then chain-ruled to x since M = exp(x).
        d_dmach = -1.0 / mach + ((gamma + 1.0) * mach) / (2.0 + (gamma - 1.0) * m2)
        x = x - residual / (d_dmach * mach)

    return np.exp(x)


class IsentropicNozzle:
    """Ideal-rocket-theory nozzle performance at the design point."""

    name = "nozzle.tier0_isentropic"
    version = "0.1.0"
    fidelity = 0
    requires = frozenset({"gamma", "c_star"})
    #: EngineSpec fields the optimizer drives that this solver reads. Declared,
    #: not inferred: inferring it means parsing the body, and a wrong answer
    #: silently drops a derivative path.
    spec_requires = frozenset({"p_c", "eps", "area_throat"})
    #: Correction factors this solver applies (section 8), declared so the
    #: OpenMDAO bridge can expose them as inputs.
    calibration_factors = frozenset({"eta_nozzle"})
    provides = frozenset(
        {
            "mach_exit",
            "p_exit",
            "c_f",
            "isp",
            "isp_vac",
            "area_exit",
            "diameter_exit",
            "mdot",
            "thrust",
            "thrust_residual",
        }
    )

    #: Units and confidence per output, declared once. ``solve`` returns this
    #: directly and the OpenMDAO bridge reads it for variable tags, so the two
    #: public surfaces cannot disagree about what a number is worth.
    #:
    #: ``predicted`` throughout: these are first-principles isentropic relations.
    #: Note that eta_nozzle multiplies several of them, so once calibration has
    #: actually run these become correlated -- the label here describes the
    #: underlying physics, which is what it is for while the factor is 1.0.
    OUTPUT_META = {
        "mach_exit": QuantityMeta("", "predicted", source="isentropic area-Mach"),
        "p_exit": QuantityMeta("Pa", "predicted", source="isentropic expansion"),
        "c_f": QuantityMeta("", "predicted", source="ideal rocket theory"),
        "isp": QuantityMeta("s", "predicted", source="c* C_F / g0"),
        "isp_vac": QuantityMeta("s", "predicted", source="c* C_F_vac / g0"),
        "area_exit": QuantityMeta("m**2", "predicted", source="eps * A_t"),
        "diameter_exit": QuantityMeta("m", "predicted", source="circular exit"),
        "mdot": QuantityMeta("kg/s", "predicted", source="p_c A_t / c*"),
        "thrust": QuantityMeta("N", "predicted", source="C_F p_c A_t"),
        "thrust_residual": QuantityMeta(
            "", "predicted", source="(F - F_target)/F_target; drive to zero"
        ),
    }

    def solve(self, spec: EngineSpec, state: EngineState) -> EngineState:
        """Compute nozzle performance. Always returns (R1).

        There is no iteration to fail here: the only inversion runs a fixed
        number of Newton steps, so the control flow is identical for every input.
        """
        gamma = state.get("gamma")
        c_star = state.get("c_star")
        eta_nozzle = state.get("eta_nozzle", 1.0)

        p_c = spec.p_c
        p_a = spec.p_ambient
        eps = spec.geometry.eps

        mach_exit = mach_from_area_ratio(eps, gamma)

        # Isentropic exit pressure ratio.
        pressure_ratio = (
            1.0 + 0.5 * (gamma - 1.0) * mach_exit * mach_exit
        ) ** (-gamma / (gamma - 1.0))
        p_exit = p_c * pressure_ratio

        # Momentum thrust coefficient, then the pressure term. The pressure term
        # goes negative when overexpanded, which is correct and must not be
        # clipped: that is real thrust loss the optimizer needs to see (R2).
        gamma_fn = vandenkerckhove(gamma)
        momentum = gamma_fn * np.sqrt(
            (2.0 * gamma / (gamma - 1.0))
            * (1.0 - pressure_ratio ** ((gamma - 1.0) / gamma))
        )
        c_f_ideal = momentum + (p_exit - p_a) / p_c * eps
        c_f = c_f_ideal * eta_nozzle

        # Throat area is an INPUT, and thrust an output. The obvious alternative
        # -- A_t = F_target / (C_F p_c) -- is singular: C_F genuinely passes
        # through zero for a heavily overexpanded nozzle, giving a negative area
        # and then NaN from the sqrt below. Clamping C_F would violate R2, so the
        # parameterisation is changed instead so the invalid state cannot arise
        # (R9). The optimizer drives thrust_residual to zero.
        area_throat = spec.area_throat
        area_exit = area_throat * eps
        diameter_exit = 2.0 * np.sqrt(area_exit / np.pi)

        mdot = p_c * area_throat / c_star
        thrust = c_f * p_c * area_throat

        # Normalised so the equality constraint is O(1) whatever the engine size
        # (R6). thrust_target is validated strictly positive, so this is safe.
        thrust_residual = (thrust - spec.thrust_target) / spec.thrust_target

        isp = c_star * c_f / G0
        c_f_vac = momentum + pressure_ratio * eps
        isp_vac = c_star * c_f_vac * eta_nozzle / G0

        # Isp and c_F are first-principles isentropic relations: predicted.
        # eta_nozzle is a calibration factor, so anything it multiplies is
        return state.with_values(
            {
                "mach_exit": mach_exit,
                "p_exit": p_exit,
                "c_f": c_f,
                "isp": isp,
                "isp_vac": isp_vac,
                "area_exit": area_exit,
                "diameter_exit": diameter_exit,
                "mdot": mdot,
                "thrust": thrust,
                "thrust_residual": thrust_residual,
            },
            self.OUTPUT_META,
        )

    def compute_partials(self, spec: EngineSpec, state: EngineState) -> None:
        """None: let OpenMDAO complex-step it (R5)."""
        return None
