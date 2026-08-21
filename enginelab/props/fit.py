"""OFFLINE fitting of the chamber-property surrogates. Run by a human, not by CI.

Regenerate with::

    python -m enginelab.props.fit          # rewrites props/_fitted.py

Requires the ``[cea]`` extra. Nothing on the differentiated path imports this
module, and nothing at runtime calls it -- it exists to produce
``props/_fitted.py``, which *is* committed, so that a bare ``pip install
enginelab`` needs neither rocketcea nor a Fortran compiler (section 7).

What is fitted, and why in these variables
------------------------------------------

Four chamber quantities as functions of ``(p_c, mr_ratio)``, per propellant pair.
``eps`` is not a fit variable: the chamber is upstream of the nozzle, and c*, T_c,
MW and gamma were verified identical at eps = 3, 20, 40 and 200.

Each is fitted in a **log variable**, which is R9's reformulation principle applied
to a fit rather than to a design variable -- the invalid region is removed from the
output space instead of being clipped out of it afterwards:

===================  ==========================================================
fitted quantity      why
===================  ==========================================================
``log(c*)``          strictly positive by construction on the way back out
``log(T_c)``         likewise
``log(MW)``          likewise
``log(gamma - 1)``   forces ``gamma > 1`` structurally, which the schema requires
                     (``Field(gt=1.0)``); a raw fit could undershoot it near a
                     corner and produce a spec that fails its own validation
===================  ==========================================================

Fitting the log also makes the least-squares residual a *relative* error, which is
the error that matters for every one of these.

The soot kink, and why more coefficients will not help
------------------------------------------------------

LOX/RP-1 does **not** converge spectrally. Measured on held-out points, raising the
degree from 55 to 171 coefficients moves the worst-case error from 5.6e-3 to only
2.3e-3, and molar mass gets slightly *worse* -- the signature of Gibbs oscillation
around a discontinuity rather than of an unresolved smooth function.

The cause was identified rather than guessed at: **condensed-phase carbon**. CEA
reports ``C(gr)`` at 4.4% by mass at ``mr_ratio = 0.30``, and none at all by 0.40,
and the largest second difference in T_c sits at ``mr_ratio ~= 0.34`` -- 16x the
median. That is a genuine thermodynamic phase boundary, so the property surfaces
have a real kink in them, and it is the same class of trap section 10 records for
CoolProp. R4's surrogate layer is the sanctioned answer: the polynomial smooths
through the kink, which is exactly what a gradient optimizer needs (R3).

**So the residual there is deliberate, not a defect.** It is reported per band in
``_fitted.py`` rather than averaged away, because a global RMS would hide the one
place the surrogate knowingly disagrees with CEA. N2O4/MMH has no such boundary in
the box and converges to ~1e-6.

Units: bare SI (R7), inherited from ``props/cea.py``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import cast

import numpy as np

from enginelab.core.schema import DESIGN_VARIABLES
from enginelab.props.cea import CEASource
from enginelab.props.resolve import KNOWN_PAIRS

__all__ = ["FitConfig", "FittedTable", "fit_pair", "render_module", "main"]

#: Quantities fitted, in the order they are stored. The names match
#: ``core.schema.GasProperties`` fields so the mapping downstream is by name, not
#: by position.
QUANTITIES = ("c_star", "t_c", "mw", "gamma")

#: Boundary of the band where the LOX/RP-1 soot kink lives. Errors are reported
#: both globally and above this value, so the localisation is visible in the data
#: rather than only in this docstring.
KINK_BAND_TOP = 0.45


def _box() -> tuple[float, float, float, float]:
    """``(p_c lo, p_c hi, mr_ratio lo, mr_ratio hi)`` from the design-variable table.

    Read from ``DESIGN_VARIABLES`` rather than restated, so the fitted envelope
    cannot drift away from the bounds the optimizer is actually given (R6).
    """
    bounds = {dv.name: (dv.lower, dv.upper) for dv in DESIGN_VARIABLES}
    return (*bounds["p_c"], *bounds["mr_ratio"])


@dataclass(frozen=True)
class FitConfig:
    """Degrees and sample counts.

    Chosen by measurement on held-out points, not by preference. Degrees below
    this leave LOX/RP-1 visibly under-resolved away from the kink; degrees above
    it buy nothing and start to oscillate.
    """

    deg_pc: int = 6
    deg_mr: int = 16
    n_grid_pc: int = 14
    n_grid_mr: int = 22
    n_validate: int = 800
    seed: int = 20260816


@dataclass(frozen=True)
class FittedTable:
    """One propellant pair's fitted coefficients and its measured accuracy."""

    pair: str
    mr_stoich: float
    box: tuple[float, float, float, float]
    deg_pc: int
    deg_mr: int
    coeffs: dict[str, np.ndarray]
    accuracy: dict[str, dict[str, float]]
    n_grid: int
    n_validate: int


def _cgl(n: int) -> np.ndarray:
    """Chebyshev-Gauss-Lobatto nodes on ``[-1, 1]``.

    Clustered at the ends, which is what keeps a high-degree least-squares fit
    conditioned; a uniform grid at degree 16 would be badly behaved.
    """
    return np.cos(np.pi * np.arange(n) / (n - 1))


def _to_unit(x: np.ndarray, lo: float, hi: float, log: bool) -> np.ndarray:
    """Map a physical variable onto ``[-1, 1]``, in log space if asked."""
    if log:
        x, lo, hi = np.log(x), np.log(lo), np.log(hi)
    return (2.0 * x - (lo + hi)) / (hi - lo)


def _design(u: np.ndarray, v: np.ndarray, deg_pc: int, deg_mr: int) -> np.ndarray:
    """Tensor-product Chebyshev design matrix.

    Uses numpy's ``chebvander``. ``props/surrogate.py`` deliberately implements the
    same basis a **second** time, via the three-term recurrence, because that one
    has to survive complex input. The two are checked against each other in
    ``tests/test_props.py`` -- an independent implementation plus an equivalence
    test is worth more here than a shared helper, since the thing that can be
    wrong is the recurrence itself.
    """
    t_u = np.polynomial.chebyshev.chebvander(u, deg_pc)
    t_v = np.polynomial.chebyshev.chebvander(v, deg_mr)
    return (t_u[:, :, None] * t_v[:, None, :]).reshape(len(u), -1)


def _observe(
    source: CEASource, oxidiser: str, fuel: str, mr_stoich: float,
    p_c: np.ndarray, mr_ratio: np.ndarray,
) -> dict[str, np.ndarray]:
    """Sample CEA and return the fitted (log) variables.

    Single-threaded on purpose: rocketcea is not thread-safe (section 10).
    """
    raw = [
        source.chamber_raw(oxidiser, fuel, float(p), float(r) * mr_stoich)
        for p, r in zip(p_c, mr_ratio)
    ]
    gamma, mw, t_c, c_star = (np.array(col) for col in zip(*raw))
    return {
        "c_star": np.log(c_star),
        "t_c": np.log(t_c),
        "mw": np.log(mw),
        "gamma": np.log(gamma - 1.0),
    }


def _physical(name: str, fitted: np.ndarray) -> np.ndarray:
    """Invert the fitted log variable back to the physical quantity.

    The ``cast`` is not decoration, and removing it will break CI on one row
    only. ``np.exp(x) + 1.0`` is typed precisely by numpy 2.5's stubs but falls
    back to ``Any`` under 2.4's, and mypy's ``no-any-return`` then fires. numpy
    2.5 requires Python >= 3.12, so the **3.11 CI row resolves 2.4 and fails
    while every other row passes** -- which looks like a Python-version problem
    and is actually a stub-version one. Reproduced on 3.13 by pinning numpy
    2.4.6, so the diagnosis is measured rather than inferred.
    """
    value = np.exp(fitted) + 1.0 if name == "gamma" else np.exp(fitted)
    return cast(np.ndarray, value)


def fit_pair(pair: str, config: FitConfig | None = None) -> FittedTable:
    """Fit one propellant pair and measure the result on held-out points."""
    config = config or FitConfig()
    oxidiser, fuel = pair.split("/", 1)
    source = CEASource()
    mr_stoich = source.mr_stoich(oxidiser, fuel)
    pc_lo, pc_hi, mr_lo, mr_hi = _box()

    grid_u, grid_v = np.meshgrid(
        _cgl(config.n_grid_pc), _cgl(config.n_grid_mr), indexing="ij"
    )
    u, v = grid_u.ravel(), grid_v.ravel()
    p_c = np.exp(0.5 * (u * (np.log(pc_hi) - np.log(pc_lo)) + np.log(pc_lo) + np.log(pc_hi)))
    mr_ratio = 0.5 * (v * (mr_hi - mr_lo) + mr_lo + mr_hi)
    observed = _observe(source, oxidiser, fuel, mr_stoich, p_c, mr_ratio)

    # Held-out validation points, uniformly random in the box and deliberately
    # NOT on the fit grid: scoring a fit at its own nodes measures nothing.
    rng = np.random.default_rng(config.seed)
    v_pc = np.exp(rng.uniform(np.log(pc_lo), np.log(pc_hi), config.n_validate))
    v_mr = rng.uniform(mr_lo, mr_hi, config.n_validate)
    v_observed = _observe(source, oxidiser, fuel, mr_stoich, v_pc, v_mr)

    matrix = _design(u, v, config.deg_pc, config.deg_mr)
    v_matrix = _design(
        _to_unit(v_pc, pc_lo, pc_hi, log=True),
        _to_unit(v_mr, mr_lo, mr_hi, log=False),
        config.deg_pc,
        config.deg_mr,
    )

    coeffs: dict[str, np.ndarray] = {}
    accuracy: dict[str, dict[str, float]] = {}
    above = v_mr >= KINK_BAND_TOP
    for name in QUANTITIES:
        flat, *_ = np.linalg.lstsq(matrix, observed[name], rcond=None)
        coeffs[name] = flat.reshape(config.deg_pc + 1, config.deg_mr + 1)
        predicted = _physical(name, v_matrix @ flat)
        truth = _physical(name, v_observed[name])
        rel = np.abs(predicted - truth) / np.abs(truth)
        accuracy[name] = {
            "max_rel": float(rel.max()),
            "rms_rel": float(np.sqrt((rel**2).mean())),
            "max_rel_above_kink": float(rel[above].max()),
        }

    return FittedTable(
        pair=pair,
        mr_stoich=float(mr_stoich),
        box=(pc_lo, pc_hi, mr_lo, mr_hi),
        deg_pc=config.deg_pc,
        deg_mr=config.deg_mr,
        coeffs=coeffs,
        accuracy=accuracy,
        n_grid=len(u),
        n_validate=config.n_validate,
    )


def _fmt_rows(a: np.ndarray, indent: str) -> list[str]:
    """Render a 2-D array as one nested tuple per line, at round-trip precision.

    ``repr(float(x))`` rather than a fixed format: a truncated coefficient would
    silently degrade the fit below its own recorded tolerance.
    """
    return [
        indent + "(" + ", ".join(repr(float(x)) for x in row) + "),"
        for row in a
    ]


def render_module(tables: list[FittedTable], cea_version: str) -> str:
    """Render ``props/_fitted.py``: coefficients plus the provenance to judge them."""
    today = _dt.date.today().isoformat()
    worst = max(
        t.accuracy[q]["max_rel"] for t in tables for q in QUANTITIES
    )
    lines = [
        '"""GENERATED FILE -- do not edit by hand.',
        "",
        "Chamber-property surrogate coefficients, produced by ``props/fit.py`` from",
        "NASA CEA via rocketcea. Regenerate with::",
        "",
        "    python -m enginelab.props.fit",
        "",
        "Committed rather than fitted at install time so that a bare",
        "``pip install enginelab`` needs neither rocketcea nor a Fortran compiler",
        "(CLAUDE.md section 7). Kept as literal Python rather than as ``.npz`` so that",
        "a regenerated fit shows up as a reviewable diff.",
        "",
        f"Generated   : {today}",
        f"rocketcea   : {cea_version}",
        f"Worst error : {worst:.3e} relative, on held-out points, across every pair",
        "              and quantity. See ACCURACY below for the breakdown -- the",
        "              worst case is concentrated at the LOX/RP-1 soot boundary and",
        "              is deliberate smoothing of a real thermodynamic kink, not",
        "              unresolved fit error. props/fit.py explains why at length.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "__all__ = [\"TABLES\", \"ACCURACY\", \"PROVENANCE\", \"WORST_REL\"]",
        "",
        "# Annotated explicitly. Without it mypy infers dict[str, dict[str, object]]",
        "# from the heterogeneous literals below, and every downstream use of a",
        "# coefficient block becomes an error about indexing `object`.",
        f"PROVENANCE: dict[str, str] = {{",
        f"    \"generated\": {today!r},",
        f"    \"rocketcea\": {cea_version!r},",
        f"    \"method\": \"tensor-product Chebyshev least squares on a \"",
        f"              \"Chebyshev-Gauss-Lobatto grid; fitted in log variables\",",
        "}",
        "",
        "#: pair -> fitted table. ``box`` is (p_c lo, p_c hi, mr_ratio lo, mr_ratio hi)",
        "#: in SI; queries outside it are flagged out_of_envelope, never rejected (R1).",
        "TABLES: dict[str, dict[str, Any]] = {",
    ]
    for t in tables:
        lines += [
            f"    {t.pair!r}: {{",
            f"        \"mr_stoich\": {t.mr_stoich!r},",
            f"        \"box\": {t.box!r},",
            f"        \"deg_pc\": {t.deg_pc},",
            f"        \"deg_mr\": {t.deg_mr},",
            f"        \"n_grid\": {t.n_grid},",
            f"        \"n_validate\": {t.n_validate},",
            "        \"coeffs\": {",
        ]
        for q in QUANTITIES:
            lines.append(f"            {q!r}: (")
            lines += _fmt_rows(t.coeffs[q], " " * 16)
            lines.append("            ),")
        lines += ["        },", "    },"]
    lines += ["}", "", "#: Measured on held-out points -- NOT on the fit grid, which would measure",
              "#: nothing. ``max_rel_above_kink`` excludes mr_ratio < 0.45, where the",
              "#: LOX/RP-1 condensed-carbon boundary sits.",
              "ACCURACY: dict[str, dict[str, dict[str, float]]] = {"]
    for t in tables:
        lines.append(f"    {t.pair!r}: {{")
        for q in QUANTITIES:
            a = t.accuracy[q]
            lines.append(
                f"        {q!r}: {{\"max_rel\": {a['max_rel']!r}, "
                f"\"rms_rel\": {a['rms_rel']!r}, "
                f"\"max_rel_above_kink\": {a['max_rel_above_kink']!r}}},"
            )
        lines.append("    },")
    lines += [
        "}",
        "",
        "#: Worst ``max_rel`` over all four quantities, per pair. Precomputed here",
        "#: rather than reduced at call time: ``props/surrogate.py`` is a",
        "#: differentiated module, where ``max()`` is a prohibited construct (R3,",
        "#: section 4), and a constant folded into the data cannot be a branch.",
        "WORST_REL: dict[str, float] = {",
    ]
    for t in tables:
        worst_pair = max(t.accuracy[q]["max_rel"] for q in QUANTITIES)
        lines.append(f"    {t.pair!r}: {worst_pair!r},")
    lines += ["}", ""]
    return "\n".join(lines)


def main() -> None:
    """Fit every known pair and rewrite ``props/_fitted.py``."""
    import pathlib

    import rocketcea

    tables = [fit_pair(pair) for pair in sorted(KNOWN_PAIRS)]
    version = getattr(rocketcea, "__version__", "unknown")
    target = pathlib.Path(__file__).with_name("_fitted.py")
    target.write_text(render_module(tables, version), encoding="utf-8")

    print(f"wrote {target}")
    for t in tables:
        print(f"\n{t.pair}  (MR_stoich = {t.mr_stoich:.6f}, "
              f"{t.n_grid} fit / {t.n_validate} validation points)")
        for q in QUANTITIES:
            a = t.accuracy[q]
            print(f"  {q:>7}  max {a['max_rel']:.3e}   rms {a['rms_rel']:.3e}"
                  f"   max above kink {a['max_rel_above_kink']:.3e}")


if __name__ == "__main__":
    main()
