"""NASA CEA chamber properties, via ``rocketcea``.

**Offline only.** ``physics/`` must never import this (R4): rocketcea is compiled
and real-valued, so complex-step cannot propagate through it, and it is far too
slow for the 10^4-10^5 evaluations of section 8. Its output reaches the
differentiated path exactly one way -- ``props/fit.py`` samples it offline and
``props/surrogate.py`` evaluates the resulting coefficients.

**Not thread-safe.** rocketcea keeps Fortran module globals, so concurrent calls
return silently corrupted, non-deterministic results (section 10). This module
therefore does no parallelism at all, and callers must not add any: measured on
this machine, 308 chamber queries take ~0.2 s, so there is nothing to gain by
risking it. If a future fit ever does need parallelism it must use **processes**.

**Installation is platform-dependent, and CLAUDE.md section 10 has this
backwards.** rocketcea 1.2.3 publishes eight wheels and every one of them is
``win_amd64``. On Windows it installs without a compiler; on Linux and macOS it
builds from the sdist and needs ``gfortran``. That is why the fitted coefficients
are committed to the repository rather than regenerated at install time, and why
the CEA job in CI runs on the Windows row.

Units: this module converts once, at the boundary, and returns bare SI (R7).
rocketcea's native units are imperial; ``cea_obj_w_units.CEA_Obj`` performs the
conversion and was verified against a hand conversion before being relied on.
Molar mass is returned by CEA in **g/mol** and converted to kg/mol here.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from enginelab.core.errors import MissingExtraError
from enginelab.props.base import ChamberProperties

__all__ = ["CEASource", "cea_available"]

#: ``eps`` is a required argument of rocketcea's combined chamber query, but the
#: chamber is upstream of the nozzle and its properties do not depend on it. That
#: was verified rather than assumed: c*, T_c, MW and gamma were computed at
#: eps = 3, 20, 40 and 200 and agreed to every digit printed. The value here is
#: therefore arbitrary, and it is named rather than inlined so nobody later
#: mistakes it for a modelling choice.
_EPS_IRRELEVANT = 40.0


def cea_available() -> bool:
    """Whether ``rocketcea`` can be imported, without raising if it cannot."""
    try:
        import rocketcea  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=None)
def _cea_obj(oxidiser: str, fuel: str) -> Any:
    """Build (and reuse) a rocketcea object configured for SI output.

    Cached because constructing one is expensive and the object is stateful in
    Fortran. Reuse is safe *only* because this module is single-threaded.
    """
    try:
        from rocketcea.cea_obj_w_units import CEA_Obj
    except ImportError as exc:  # pragma: no cover - exercised by the extra-less job
        raise MissingExtraError("rocketcea", "cea", "CEA chamber properties") from exc

    return CEA_Obj(
        oxName=oxidiser,
        fuelName=fuel,
        pressure_units="Pa",
        cstar_units="m/s",
        temperature_units="K",
        isp_units="sec",
    )


class CEASource:
    """Chamber properties straight from NASA CEA. Reference, not production.

    Implements ``props.base.PropertySource``. Used by ``props/fit.py`` to build
    the surrogate, and by the test suite to check the surrogate has not drifted.
    """

    name = "rocketcea"

    def mr_stoich(self, oxidiser: str, fuel: str) -> float:
        """Stoichiometric mixture ratio, oxidiser/fuel by mass.

        Taken from CEA itself at equivalence ratio 1 rather than typed in from a
        table. Section 14 forbids fabricating this class of constant, and a value
        computed by the same code that generates the fit cannot disagree with it.
        """
        return float(_cea_obj(oxidiser, fuel).getMRforER(ERphi=1.0))

    def chamber_raw(
        self, oxidiser: str, fuel: str, p_c: float, mr: float
    ) -> tuple[float, float, float, float]:
        """``(gamma, mw, t_c, c_star)`` in SI, at an **absolute** mixture ratio.

        The one place CEA's ordering and units are unpacked. rocketcea returns
        ``(Isp_vac, c*, T_c, MW, gamma)``; Isp is discarded because Tier 0
        computes its own from gamma and c* via the thrust coefficient, and taking
        CEA's would hide how good that computation is.
        """
        _isp, c_star, t_c, mw_g_per_mol, gamma = _cea_obj(
            oxidiser, fuel
        ).get_IvacCstrTc_ChmMwGam(Pc=float(p_c), MR=float(mr), eps=_EPS_IRRELEVANT)
        return float(gamma), float(mw_g_per_mol) / 1000.0, float(t_c), float(c_star)

    def chamber(self, pair: str, p_c: float, mr_ratio: float) -> ChamberProperties:
        """Chamber properties at a mixture ratio given as a fraction of stoichiometric."""
        oxidiser, fuel = pair.split("/", 1)
        gamma, mw, t_c, c_star = self.chamber_raw(
            oxidiser, fuel, p_c, mr_ratio * self.mr_stoich(oxidiser, fuel)
        )
        return ChamberProperties(
            gamma=gamma,
            mw=mw,
            t_c=t_c,
            c_star=c_star,
            source=f"NASA CEA via rocketcea, {pair}",
        )
