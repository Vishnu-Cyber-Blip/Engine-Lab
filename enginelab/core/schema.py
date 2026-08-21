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

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    """Combustion gas properties at the chamber. **An override, not the default.**

    Leave ``PropellantSpec.gas`` unset and the values are computed from the fitted
    NASA CEA surrogate, and labelled ``predicted``. Supply this and your numbers
    are used instead, and everything derived from them is labelled ``correlated``
    -- because a value this package did not compute is only as good as whoever
    typed it, and section 13 requires the output to say so rather than inherit an
    unearned label.

    ``source`` is therefore required rather than optional: an override with no
    stated provenance is exactly the confidently-wrong number section 13 exists to
    prevent.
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
    """A propellant pair. Categorical, therefore FIXED during optimization.

    Because it is fixed, an unfitted pair is a *setup* error rather than a
    design-space one: the optimizer never varies it, so it cannot appear
    mid-run. That is why resolution raises at the public boundary (``api``) while
    R1 still holds everywhere the optimizer actually goes.
    """

    fuel: str = Field(min_length=1)
    oxidiser: str = Field(min_length=1)
    mr_stoich: float = Field(
        gt=0.0,
        description=(
            "Stoichiometric mixture ratio (oxidiser/fuel by mass) [-]. Checked "
            "against the value CEA reported when the surrogate was fitted; a "
            "mismatch is flagged, because mr_ratio is a fraction of THIS number "
            "and a different one silently shifts the whole mixture."
        ),
    )
    gas: GasProperties | None = Field(
        default=None,
        description=(
            "Optional override. Unset (the default) means gamma, molar mass, "
            "chamber temperature and ideal c* come from the fitted CEA "
            "surrogate and are labelled 'predicted'. Set it and your values are "
            "used and labelled 'correlated'."
        ),
    )


class GeometrySpec(_Frozen):
    """Nozzle and chamber geometry.

    Two kinds of field live here, and the distinction matters.

    The first four are **design variables**: they appear in ``DESIGN_VARIABLES``
    and an optimizer drives them. The rest are **shape conventions** -- choices a
    designer makes once, which do not appear in ``DESIGN_VARIABLES`` and which no
    optimizer varies. They are fields rather than buried constants because they
    genuinely differ between engines, and because a number hardcoded inside a
    solver is a number nobody can question.
    """

    eps: float = Field(ge=3.0, le=200.0, description="Nozzle area ratio Ae/At [-]")
    l_star: float = Field(
        ge=0.6, le=1.5, description="Characteristic length, chamber volume / At [m]"
    )
    eps_c: float = Field(ge=2.0, le=10.0, description="Chamber contraction ratio Ac/At [-]")
    pct_bell: float = Field(
        ge=60.0, le=100.0, description="Rao bell length as % of a 15-deg cone [%]"
    )

    # -- shape conventions, not design variables --------------------------
    #
    # The two arc radii are quoted as 1.5 R_t and 0.382 R_t in the Rao (1960)
    # construction and are reproduced widely. The source that states them calls
    # them *rules of thumb*, and real engines depart from them -- the SSME uses
    # 0.494 R_t upstream against a literature range of 0.5-1.5 -- so they are
    # defaults you can override, not constants anyone should trust blindly. The
    # primary texts (Huzel & Huang, NASA SP-8120) were not readable end-to-end
    # from here, so treat these as convention rather than as a verified citation.
    r_arc_conv: float = Field(
        default=1.5,
        gt=0.0,
        description="Convergent throat arc radius, as a multiple of throat radius [-]",
    )
    r_arc_div: float = Field(
        default=0.382,
        gt=0.0,
        description="Divergent throat arc radius, as a multiple of throat radius [-]",
    )
    theta_conv: float = Field(
        default=30.0,
        gt=0.0,
        lt=90.0,
        description="Convergent cone half-angle [deg]. Convention; 25-45 deg is usual.",
    )

    # -- Rao wall angles: optional, because this package has no chart ------
    #
    # Supplying BOTH switches the divergent section from an exact cone to the
    # thrust-optimised parabola. They are optional rather than defaulted because
    # they exist only as a digitised graph (Rao 1961), and section 14 forbids
    # inventing coefficients while R3 bans np.interp on raw tables inside a
    # differentiated module. See physics/nozzle/rao.py.
    theta_n: float | None = Field(
        default=None,
        gt=0.0,
        lt=90.0,
        description="Rao parabola initial wall angle [deg]. Needs theta_e too.",
    )
    theta_e: float | None = Field(
        default=None,
        ge=0.0,
        lt=90.0,
        description="Rao parabola exit wall angle [deg]. Must be less than theta_n.",
    )

    @model_validator(mode="after")
    def _check_wall_angles(self) -> GeometrySpec:
        """Reject a half-specified or inverted Rao contour, at the boundary.

        On the R9 tension, because there is one: R9 says reformulate rather than
        validate a *combination* of individually valid inputs, and the textbook
        fix would be to parameterise as ``(theta_n, turn_angle > 0)``. That is
        rejected here deliberately. These are not optimizer-driven -- they are
        fixed shape conventions read off a chart, and the chart is published as
        ``theta_n`` and ``theta_e``. Reparameterising would force every user to
        convert published values by hand, which trades a caught error for a
        silent one. R9's concern is a gradient flattened by a rejected design;
        no gradient passes through here.

        ``physics/nozzle/rao.py`` stays R1-safe regardless, so a spec built
        around this validator still returns finite numbers.
        """
        supplied = (self.theta_n is not None, self.theta_e is not None)
        if any(supplied) and not all(supplied):
            raise ValueError(
                "theta_n and theta_e must be given together: one without the "
                "other does not define a Rao contour. Omit both for an exact "
                "conical divergent section."
            )
        if self.theta_n is not None and self.theta_e is not None:
            if self.theta_e >= self.theta_n:
                raise ValueError(
                    f"theta_e ({self.theta_e}) must be less than theta_n "
                    f"({self.theta_n}): the wall turns inward from throat to "
                    "exit, and equal angles are a cone, which you get by "
                    "omitting both."
                )
        return self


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
