"""Validated inputs (pydantic v2), and the design-variable table.

Two things this module is deliberately responsible for.

**R9 parameterisation.** The variables are chosen so invalid states cannot be
expressed, rather than being expressible and then rejected. Channel geometry is
``(n_channels, width_fraction in (0,1))``, so a combination demanding more
circumference than exists is unreachable. Mixture ratio is a fraction of
stoichiometric, so one bound works for every propellant pair. The wall is
``(radius, thickness > 0)``, so negative thickness is unreachable. A validator
that rejects a *combination* of individually valid inputs is a sign the
parameterisation is wrong -- reformulate instead of adding the check.

**R6 scaling.** ``DESIGN_VARIABLES`` carries the ``ref``/``ref0`` for every
optimizer quantity in one place. ``p_c ~ 1e7 Pa`` and ``t_w ~ 1e-3 m`` in the
same design vector destroy the conditioning of the optimizer's Hessian
approximation, so no ``add_design_var`` call may omit them.

Units: fields are **bare SI floats**, each named in its description, per R7's
permitted exception. ``from_quantities`` converts at the boundary for callers
holding ``pint`` quantities.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from enginelab.core.units import to_si

__all__ = [
    "DesignVariable",
    "DESIGN_VARIABLES",
    "GasProperties",
    "PropellantSpec",
    "GeometrySpec",
    "ChannelSpec",
    "EngineSpec",
]


class DesignVariable(NamedTuple):
    """One continuous design variable, with everything the optimizer needs.

    ``log`` marks a strictly positive quantity that should be handed to the
    optimizer in log space (R9): it removes the non-positive region from the
    search entirely and improves conditioning at the same time.
    """

    name: str
    lower: float
    upper: float
    units: str
    ref: float
    ref0: float | None = None
    log: bool = False


#: The continuous design variables of CLAUDE.md section 9, plus ``area_throat``.
#:
#: **On ``area_throat``, which section 9 does not list.** Every one of section 9's
#: eleven variables is intensive -- pressures, ratios, fractions, percentages --
#: so none of them sets the absolute size of the engine. Section 9 also makes
#: ``F = F_target`` an *equality constraint*, and an equality constraint needs a
#: free variable to act on. Throat area is that variable.
#:
#: The alternative, solving ``A_t = F_target / (C_F p_c)`` inside the model, was
#: tried and is wrong: ``C_F`` genuinely passes through zero for a heavily
#: overexpanded nozzle, so the division is singular and yields a negative area
#: and then NaN. A property test found it. Clamping ``C_F`` would have been an R2
#: violation; this is the R9 answer -- reformulate so the invalid state cannot be
#: expressed. Thrust becomes an output and the optimizer enforces the equality.
#:
#: Propellant pair, wall material and channel cross-section type are
#: **categorical**. They break gradient methods and are FIXED. When they are
#: eventually enabled it must be as an outer enumeration around an inner
#: continuous optimization, never as entries in a flat design vector.
DESIGN_VARIABLES: tuple[DesignVariable, ...] = (
    DesignVariable("p_c", 5e5, 1e7, "Pa", ref=1e7, log=True),
    DesignVariable("area_throat", 1e-4, 1.0, "m**2", ref=1e-2, log=True),
    DesignVariable("mr_ratio", 0.3, 1.2, "", ref=1.0),
    DesignVariable("eps", 3.0, 200.0, "", ref=1e2, log=True),
    DesignVariable("l_star", 0.6, 1.5, "m", ref=1.0),
    DesignVariable("eps_c", 2.0, 10.0, "", ref=10.0),
    DesignVariable("pct_bell", 60.0, 100.0, "percent", ref=1e2, ref0=60.0),
    DesignVariable("n_channels", 40.0, 200.0, "", ref=2e2),
    DesignVariable("w_frac", 0.3, 0.8, "", ref=1.0),
    DesignVariable("ar_ch", 1.0, 8.0, "", ref=10.0),
    DesignVariable("t_w", 5e-4, 3e-3, "m", ref=1e-3, log=True),
    DesignVariable("dp_inj_frac", 0.15, 0.35, "", ref=1.0),
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GasProperties(BaseModel):
    """Combustion gas properties at the chamber.

    **Supplied by the caller for now.** Until ``props/cea.py`` lands these are an
    input, not a prediction, and anything derived from them inherits that: a
    Tier-0 result computed from hand-supplied gamma and c* is only as good as
    those numbers. The confidence label on downstream quantities reflects the
    source, which is why ``source`` is required rather than optional.

    Once CEA is wired in, these become computed and the label becomes
    ``predicted``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gamma: float = Field(gt=1.0, lt=2.0, description="Ratio of specific heats [-]")
    mw: float = Field(gt=0.0, description="Molar mass [kg/mol]")
    t_c: float = Field(gt=0.0, description="Chamber temperature [K]")
    c_star_ideal: float = Field(gt=0.0, description="Ideal characteristic velocity [m/s]")
    source: str = Field(
        min_length=1,
        description="Where these came from: a CEA run, a citation, or 'user-supplied'",
    )


class PropellantSpec(_Frozen):
    """A propellant pair. Categorical, therefore FIXED during optimization."""

    fuel: str = Field(min_length=1)
    oxidiser: str = Field(min_length=1)
    mr_stoich: float = Field(
        gt=0.0,
        description="Stoichiometric mixture ratio (oxidiser/fuel by mass) [-]",
    )
    gas: GasProperties


class GeometrySpec(_Frozen):
    """Nozzle and chamber geometry."""

    eps: float = Field(ge=3.0, le=200.0, description="Nozzle area ratio Ae/At [-]")
    l_star: float = Field(
        ge=0.6, le=1.5, description="Characteristic length, chamber volume / At [m]"
    )
    eps_c: float = Field(ge=2.0, le=10.0, description="Chamber contraction ratio Ac/At [-]")
    pct_bell: float = Field(
        ge=60.0, le=100.0, description="Rao bell length as % of a 15-deg cone [%]"
    )


class ChannelSpec(_Frozen):
    """Regenerative cooling channel geometry.

    Parameterised as ``(n_channels, w_frac)`` rather than
    ``(channel_width, land_width, n_channels)`` free (R9). Independent widths can
    demand more circumference than the engine has; a width *fraction* of the
    available pitch cannot.
    """

    n_channels: float = Field(
        ge=40.0,
        le=200.0,
        description=(
            "Number of channels [-]. Deliberately CONTINUOUS: rounding a design "
            "variable inside the model puts a staircase in the gradient (R3). "
            "Round at output serialisation only -- see n_channels_manufactured."
        ),
    )
    w_frac: float = Field(
        ge=0.3,
        le=0.8,
        description="Channel width as a fraction of channel pitch [-]",
    )
    ar_ch: float = Field(ge=1.0, le=8.0, description="Channel aspect ratio, height/width [-]")
    t_w: float = Field(
        ge=5e-4, le=3e-3, description="Hot-gas-side wall thickness [m]"
    )

    @property
    def n_channels_manufactured(self) -> int:
        """The integer channel count to actually cut. **Output only.**

        Never feed this back into a solver: that is the discretisation R3 bans.
        """
        return int(round(self.n_channels))

    @property
    def land_fraction(self) -> float:
        """Fraction of the pitch taken by land rather than channel [-]."""
        return 1.0 - self.w_frac


class EngineSpec(_Frozen):
    """A complete engine design point.

    Steady-state, pressure-fed. Results do not transfer to pump-fed cycles, where
    the cooling jacket and turbine are implicitly coupled and cannot be solved
    sequentially (section 13).
    """

    thrust_target: float = Field(
        gt=0.0,
        description=(
            "Required thrust [N]. A TARGET, not an output: section 9 makes "
            "F = F_target an equality constraint the optimizer enforces against "
            "area_throat. The model reports thrust and thrust_residual; it does "
            "not silently satisfy the requirement by construction."
        ),
    )
    p_c: float = Field(ge=5e5, le=1e7, description="Chamber pressure [Pa]")
    area_throat: float = Field(
        gt=0.0,
        le=1.0,
        description=(
            "Throat area [m^2]. The engine's absolute size, and the variable the "
            "F = F_target equality acts on. Strictly positive by construction "
            "(R9), and handed to the optimizer in log space."
        ),
    )
    mr_ratio: float = Field(
        ge=0.3,
        le=1.2,
        description=(
            "Mixture ratio as a fraction of stoichiometric [-]. Expressed this "
            "way so one bound works for every propellant pair (R9)."
        ),
    )
    dp_inj_frac: float = Field(
        ge=0.15,
        le=0.35,
        description="Injector pressure drop as a fraction of chamber pressure [-]",
    )
    p_ambient: float = Field(
        ge=0.0, default=101325.0, description="Ambient pressure [Pa]"
    )

    propellant: PropellantSpec
    geometry: GeometrySpec
    channels: ChannelSpec

    @property
    def mixture_ratio(self) -> float:
        """Absolute mixture ratio, oxidiser/fuel by mass [-]."""
        return self.mr_ratio * self.propellant.mr_stoich

    @property
    def dp_injector(self) -> float:
        """Injector pressure drop [Pa]."""
        return self.dp_inj_frac * self.p_c

    @classmethod
    def from_quantities(cls, **kwargs: Any) -> EngineSpec:
        """Build a spec from ``pint`` quantities or bare SI floats.

        Converts once, at the boundary, per R7. Nested models are passed through
        untouched; only the scalar fields carry units.
        """
        units = {
            "thrust_target": "N",
            "p_c": "Pa",
            "p_ambient": "Pa",
            "mr_ratio": "",
            "dp_inj_frac": "",
        }
        converted = {
            key: (to_si(value, units[key]) if key in units and units[key] else value)
            for key, value in kwargs.items()
        }
        # mypy cannot see that the nested-model fields pass through untouched
        # while only the scalars are converted; **kwargs into a pydantic model
        # defeats it. pydantic validates all of this at runtime, which is the
        # check that actually matters here.
        return cls(**converted)  # type: ignore[arg-type]
