# Decision log

Findings and decisions that are expensive to re-derive, with the evidence that
settled them. Each entry records what was measured, not what was assumed.

CLAUDE.md remains authoritative for the rules themselves; this records *why*
several of them now read the way they do.

---

## D1. `fluids.friction.Churchill_1977` cannot be used under complex-step

**Status:** resolved, CLAUDE.md R3 amended.

R3 originally prescribed the Churchill (1977) correlation "in `fluids`", and §5
listed `fluids` as a permitted `physics/` dependency. Those two are
unsatisfiable together with R5.

`fluids/friction.py` begins `from math import cos, exp, isinf, log, log10, pi,
radians, sin, sqrt, tan`, and `Churchill_1977` calls `log`. `math.log` raises
`TypeError: must be real number, not complex`, so any differentiated path
reaching it fails outright under complex-step.

**Decision.** Reimplemented on `np.log` in `core/smooth.py`. `fluids` is
demoted to a validation-only reference — the same pattern R4 already applies to
CoolProp.

**Evidence.** The reimplementation reproduces the `fluids` reference value at
Re=1e5, eD=1e-4 to *zero* relative error (`0.018462624566280075`), is
complex-safe, and recovers the laminar `64/Re` limit exactly. A test
cross-checks it against the real library across Re=5e2–1e7 and eD=0–1e-2 at
rel=1e-12 when the `[props]` extra is installed.

**Also recorded:** the source states *"No range of validity specified for this
equation."* That is carried in the docstring rather than guessed at (§14).

---

## D2. LogSumExp is not used for smooth min/max

**Status:** resolved, CLAUDE.md R3 amended.

R3 prescribed "LogSumExp with smoothing parameter" for `min(a,b)`/`max(a,b)`.
Naive LSE overflows, and the standard stabilisation subtracts a `max(...)` —
which R3 itself bans and which breaks under complex input.

**Decision.** Use the shift identity `max(a,b) = b + relu(a-b)` composed with
the smooth relu. No exponentials, so it cannot overflow; every operation stays
analytic. For *n*-way aggregation across stations, use `om.KSComp` as R8
already requires. LogSumExp is therefore used nowhere.

---

## D3. The pint registry is obtained, not constructed

**Status:** resolved, CLAUDE.md R7 amended.

R7 said "one global `pint.UnitRegistry` instance, **created** in
`core/units.py`". Correct for an application, wrong for a library: Pint raises
`ValueError: Cannot operate with Quantity and Quantity of different registries`,
so a consumer with its own registry could not pass a `Quantity` across our
boundary at all.

**Decision.** `core/units.py` calls `pint.get_application_registry()`. If the
consumer set one we use theirs; if not, Pint lazily supplies a default. Either
way there is exactly one, which is what R7 actually cares about.

**Caveat.** Pint's documentation does not address the library case. This is a
deliberate local decision, not a cited best practice.

---

## D4. `EngineState` is a frozen dataclass, not xarray — decided by measurement

**Status:** resolved, CLAUDE.md §5 and §15 updated.

§5 specified `core/state.py` as "xarray-backed". The decision rule agreed in
advance was: use a plain dataclass if `Dataset` construction exceeds ~10% of
the 10 ms Tier-0 budget, **or** if complex dtypes do not round-trip.

**Both criteria failed, and the second one badly.**

| measurement | result |
|---|---|
| `xr.Dataset` construction | 2.17 ms = **21.7%** of the Tier-0 budget |
| frozen dataclass construction | 3.7 µs (**588×** faster) |
| full `api.evaluate()` Tier 0 | 0.035 ms = 0.35% of budget |
| complex into a real `DataArray` | **silently discards the imaginary part** |

The correctness finding is the serious one. Raw numpy 2.x *raises* `TypeError`
on complex→real assignment; xarray emits a `ComplexWarning` and drops the
imaginary part. That is a silently zeroed derivative — the worst failure mode
complex-step has, because nothing raises and the optimizer simply sees a flat
direction.

**Decision.** Frozen dataclass in-loop; `to_dataset()` at the output boundary
only, behind the `[xr]` extra so the hot path cannot come to depend on it.

---

## D5. Throat area is a design variable — §9 was incomplete

**Status:** resolved, `DESIGN_VARIABLES` extended, CLAUDE.md §9 gap recorded.

Tier 0 originally sized the throat from the thrust requirement:
`A_t = F_target / (C_F p_c)`. A `hypothesis` property test found this produces
**NaN**: `C_F` genuinely passes through zero for a heavily overexpanded nozzle,
so the division is singular, the area goes negative, and `sqrt` of it is NaN.

Reproduced at γ=1.25, ε=19, p_c=5e5 Pa, p_a=46762 Pa, where the momentum term
`+1.6896` and the pressure term `−1.6896` cancel exactly.

Clamping `C_F` would have been an R2 violation. The R9 answer is to reformulate
so the invalid state cannot be expressed.

**Decision.** `area_throat` becomes a design variable (log-scaled, strictly
positive); thrust becomes an output; `F = F_target` is the equality constraint
§9 already specified, acting on `area_throat` via `thrust_residual`.

**The underlying gap.** All eleven of §9's design variables are *intensive* —
pressures, ratios, fractions, percentages — so none of them sets the absolute
size of the engine, and the `F = F_target` equality had nothing to act on. A
size variable was always required; §9 simply omits it.

---

## D6. `check_partials` against an absolute FD step is not a valid reference

**Status:** understood; tests use a relative step.

The first `check_partials` run reported a worst relative error of **3.5e-4**,
which looks like a failing derivative. It is not: OpenMDAO's default FD step is
*absolute* `1e-6`, and against `p_c ~ 2e6` that is a **relative** step of
`5e-13` — deep into subtractive cancellation.

| FD reference | worst relative error |
|---|---|
| default absolute step 1e-6 | 3.5e-4 |
| relative step 1e-6 | 2.4e-6 |
| relative step 1e-7 | 1.6e-6 |

Confirmed independently: the closed form `dD/dp_c = −D/(2 p_c)` matches
complex-step exactly. Complex-step was right; the FD reference was the
inaccurate one — a direct demonstration of why R5 mandates complex-step and
confines `method='fd'` to `check_partials`.

---

## D7. Six defects in the original `check_rules.py`

**Status:** resolved; the checker was rewritten and now has its own test suite.

Found by running the original checker against probe modules rather than reading
it:

1. `layer_of()` returned `None` for files at the package root, so **`api.py` and
   `cli.py` were skipped entirely** — `import CoolProp` and a bare `raise` both
   passed silently.
2. `validation/` was absent from `ALLOWED_UPSTREAM`, so `validation/invariants.py`
   — a file §5's own map requires — could not import `core` *or* `physics`,
   making §5 unimplementable.
3. `//` is an `ast.BinOp`/`AugAssign` operator, never a `Call`, so the banned-call
   table could never reach it however many spellings it listed.
4. `numpy.maximum`/`numpy.minimum` were missing (only the `np.*` spellings were
   listed).
5. `from numpy import clip` and `import numpy as onp` both evaded detection
   entirely.
6. R4 was gated on `layer == "physics"` although §4 bans those imports in
   `coupling/` and `calibration/` too.

**Decisions taken.**

- **Name resolution replaces string matching.** A per-file binding table is built
  from `Import`/`ImportFrom` (honouring relative `level`, which the original
  ignored) and call targets are matched on the *resolved qualified name*. A list
  of spellings grows forever and still leaks.
- **`__DIFFERENTIATED__` replaces the directory tuple.** Differentiated vs offline
  does not partition by directory: `calibration/factors.py` is in-loop while
  `calibration/fit.py` runs offline against heavy libraries. The flag defaults to
  `True` under `physics/`, `coupling/`, `calibration/`, `manufacturing/` so the
  safe case is what you get by saying nothing, and **every opt-out is printed in
  the report even on a clean run** so it can never be silent.
- **`MUST_BE_DIFFERENTIATED`.** `core/` defaults to `False`, which would have left
  `core/smooth.py` — the file every solver's differentiability rests on —
  outside the gate. It is on a list that fails the build if the flag is missing
  or `False`.
- **Exemptions scan the node's full line span**, so a marker on the continuation
  line of a wrapped comparison is honoured.
- **The R3 comparison check is narrowed** to skip provably-integral operands
  (`len(...)`, `.shape`/`.size`/`.ndim`, int literals, `range`/`enumerate`
  indices), so an `R3-EXEMPT` comment still means something.

---

## D8. Environment facts

- **CPython 3.13.5.** The whole stack resolves as prebuilt Windows wheels, no
  compilation: `openmdao 3.45.0`, `pint 0.25.3`, `xarray 2026.7.0`, `smt 2.14.1`,
  `fluids 1.3.1`, `CoolProp 8.0.0`, `cantera 3.2.0`, `hypothesis`, `SALib`,
  `diskcache`, `thermo`.
- **`pyoptsparse` does not resolve from PyPI.** §9's "escalate to
  pyOptSparseDriver if SLSQP stalls" needs conda-forge or a source build.
- **`rocketcea 1.2.3` installs from a wheel here, with no Fortran toolchain.**
  See D9 — §10 had this backwards.
- **OpenMDAO writes `<problem>_out/reports/`** beside whatever invoked it. Set
  `OPENMDAO_REPORTS=0` before importing it in tests.

---

## D9. `rocketcea` ships Windows wheels only — §10 had the trap inverted

CLAUDE.md §10 said *"needs a Fortran compiler at install / install fails on clean
machines / document `gfortran` as a system prerequisite."* Checked against the
PyPI JSON API for `rocketcea 1.2.3`:

```
rocketcea-1.2.3-cp313-cp313-win_amd64.whl     <- 8 wheels, every one win_amd64
rocketcea-1.2.3.tar.gz                        <- everyone else builds from source
```

So it is the **opposite way round on the platform this project is developed on**:
Windows takes a wheel and needs nothing, while Linux and macOS — including three
of CI's four rows — build from the sdist and do need `gfortran`. `gfortran` is
not installed on this machine and was never required.

**Consequences, all of them acted on.** The fit runs offline and the coefficients
are committed (`props/_fitted.py`), so evaluation never needs rocketcea on any
platform. The surrogate-vs-CEA test `importorskip`s. The CEA job is pinned to
CI's existing `windows-latest` row, with an explicit import check so it cannot
silently degrade into a skip everywhere and leave the fit unverified.

## D10. The LOX/RP-1 surrogate smooths through a soot kink, and says so

**The fit does not converge for LOX/RP-1, and more coefficients do not help.**
Measured on held-out points, worst-case relative error against coefficient count:

| coefficients | c\* | T_c | MW | gamma |
|---|---|---|---|---|
| 55 | 5.6e-3 | 1.4e-2 | 6.7e-3 | 5.1e-3 |
| 105 | 3.4e-3 | 8.4e-3 | 6.9e-3 | 3.0e-3 |
| 171 | 2.3e-3 | 5.9e-3 | **6.4e-3** | 3.2e-3 |

Tripling the coefficients barely moves it and molar mass gets *worse* — Gibbs
oscillation around a discontinuity, not an unresolved smooth function. N2O4/MMH
over the same box converges spectrally to ~1e-6, so it is not the method.

**The cause was identified, not guessed.** CEA reports condensed carbon `C(gr)`
at 4.4% by mass at `mr_ratio = 0.30` and none at all by 0.40, and the largest
second difference in T_c sits at `mr_ratio ~= 0.34`, 16x the median. It is a
genuine thermodynamic phase boundary — the same class of trap §10 already records
for CoolProp, arriving through a different library.

**Decision: smooth through it, and report where the residual lives.** R4's
surrogate layer exists for exactly this, and R3 exists because an optimizer stalls
on a kink. So the polynomial is C-infinity and knowingly disagrees with CEA near
the boundary. `_fitted.py` records error *per band* rather than as one RMS, which
would have hidden the one place it disagrees:

| mr_ratio band | worst relative error |
|---|---|
| 0.30–0.40 (soot) | 8.3e-3 |
| 0.40–0.50 | 3.0e-3 |
| 0.50–0.70 | 1.4e-3 |
| 0.70–1.20 (where engines run) | 8.9e-4 |

Degree was chosen the same way: `(6, 16)` measured better than both lower and
higher, so it is evidence rather than preference.

**A second defect fell out of this.** `gamma = 1 + exp(fit)` returns *exactly*
1.0 deep in extrapolation — not underflow but absorption, the excess reaching
~1e-57 against the 2.2e-16 spacing of 1.0. The surrogate stayed finite while
`tier0_isentropic` produced NaN from `sqrt(inf * 0)` in its `(gamma - 1)`
denominators: an R1 violation one module from its cause. Found by a `hypothesis`
probe at `mr_ratio = 0`, fixed with a `smooth_max` floor. §11.5 earning its place
again.

## D11. Polynomial confinement at ±1.25, not clipping

A degree-16 Chebyshev grows like `(2u)^16` outside `[-1, 1]`, and these fits are
exponentiated, so raw extrapolation overflows to `inf` — a flat R1 violation.

Bounds picked by measurement across every stored coefficient block: the largest
fitted log value on the confinement boundary is 130 at ±1.25 (`exp` reaches 4e56,
finite) and 791 at ±1.35, which overflows.

**The R2 tension is real and is named rather than hidden.** Confinement does
asymptotically flatten the gradient far outside the box. Three things make it
right here rather than a clamp in disguise: the fitted box *is* the design box
(`props/fit.py` reads its bounds from `DESIGN_VARIABLES` instead of restating
them) and `EngineSpec` validates to those same bounds, so no admissible spec can
reach it; ±1.25 leaves 25% headroom for a line search overshooting; and inside the
box the map is the identity to **1.5 ulps**, ~8.5e-14 relative against a best fit
accuracy of 6.3e-7. Same precedent as `mach_from_area_ratio`'s floor (D5).

---

## D12. The Rao wall-angle chart is not shipped, because it cannot be verified

The thrust-optimised parabolic contour needs two wall angles, `theta_n` and
`theta_e`. They do not exist as an equation. They exist as a **graph** — Rao's
1961 wall-angle chart — and every open implementation re-digitises it by eye;
`ravi4ram/Bell-Nozzle` (MIT) says so explicitly, interpolating a built-in table
extracted from the published figure.

That collides with two rules at once. §14 forbids inventing correlation
coefficients, and I cannot verify numbers read off a graph image by running
anything. R3 separately bans `np.interp` on raw tables inside a differentiated
module, so even correct data would need the offline-fit treatment the CEA
properties got.

**Decision: the divergent section is an exact cone by default, and the parabola
is opt-in.** `pct_bell` is *defined* as length relative to a 15° cone at the same
area ratio, so both the length and the resulting half-angle follow from pure
geometry with no empirical input at all. Supply `theta_n` and `theta_e` — from
Rao (1960/1961), Sutton, Huzel & Huang, or NASA SP-8120 — and you get the
parabola. The package ships no chart and says so.

Adding a fitted chart later is additive and changes no signature.

**The throat arc radii got the same treatment, and needed it.** I expected the
usual 1.5 `R_t` / 0.382 `R_t` to be a settled constant. It is not: the SSME uses
`R_u = 0.494 R_t`, against a literature range of 0.5–1.5. Those values are now
`GeometrySpec` fields with those defaults, documented as *convention* — the
source that states them calls them rules of thumb — rather than as physics
anybody should trust unexamined. The primary texts were not readable end to end
from here (the SP-125 PDF exceeds the fetch limit), so **the citation is
outstanding**, and the docstring says that rather than implying otherwise.

## D13. Six numpy ufuncs reject complex, and the harmless-looking ones are the trap

Measured directly, not recalled:

```
radians  degrees  deg2rad  rad2deg  arctan2  hypot     -> TypeError on complex
sin cos tan arctan arcsin arccos sqrt exp log power sign -> fine
```

This is the `fluids`/`math.log` trap of §10, inside numpy itself. The dangerous
members are the **degree conversions**, because rocketry quotes every wall angle,
cone angle and gimbal limit in degrees, so `np.radians` is the first call any
geometry routine makes — and it would kill complex-step at the top of the stack,
before any of the interesting arithmetic.

`core.smooth.deg_to_rad` exists for this and is a multiplication.
`tests/test_geometry.py` asserts both that it is complex-safe and that
`np.radians` raises, so nobody can "simplify" it back.

## D14. About 30% of §9's design box has no cylindrical chamber

Found by a property test, then quantified: over a uniform sample of §9's own
bounds, **1194 of 4000 design points (29.8%)** leave no room for a cylindrical
chamber section at all.

The cause is dimensional. `L* = V_chamber / A_t` has units of length and
therefore scales with engine size, but §9 caps it at 1.5 m regardless. The
contraction volume grows with throat radius, so past a certain size the
contraction alone consumes the entire `L*` budget. Largest throat that still
admits a cylindrical section, at the most generous `L* = 1.5 m`:

| `eps_c` | max `A_t` | throat diameter |
|---|---|---|
| 2 | ≥ 1 m² | ≥ 1128 mm |
| 4 | 0.353 m² | 671 mm |
| 6 | 0.102 m² | 360 mm |
| 8 | 0.042 m² | 232 mm |
| 10 | 0.022 m² | 166 mm |

**§9's `L*` range is implicitly a small-engine range.** That is not wrong — this
module is scoped to pressure-fed engines, which are small — but it is unstated,
and an optimizer exploring the declared box will spend roughly a third of its
time somewhere `l_star` cannot be honoured.

The code does the honest thing rather than the convenient one: the cylindrical
length is floored with `smooth_max` (not clipped), `chamber_degenerate` is
reported, and the profile stays ordered and usable so a kernel can still build
it. Raising `L*`'s upper bound is a change to §9 and is **not** made unilaterally.

## D15. Geometry is a handoff, not an evaluation path

`api.geometry(spec)` returns plain Python lists and floats — no `EngineState`, no
numpy, no internal dataclass — and `tests/test_geometry.py` round-trips it
through `json.dumps`/`loads` to prove it, because the consumer this was built for
(PicoGK) is C#/.NET and cannot import anything from here.

**§7 is not violated by that.** §7 locks direct Python import to keep a
serialising boundary out of the **optimizer↔physics** path, which is crossed
10⁴–10⁵ times per run and where JSON would destroy both gradients and runtime.
Geometry is crossed **once per accepted design**. The rule protects a hot loop;
this is not one, and the docstring says a kernel must never sit inside that loop.

`build_contour` is deliberately **not** a `Solver` and is absent from the
OpenMDAO group. Nothing downstream consumes stations yet, so registering it would
force array plumbing into `om_bridge` for no caller — the same speculative
mistake corrected in `core/cache.py` (D1). It becomes a solver, and the bridge
grows array outputs, when Tier-1 cooling reads stations and the KS-aggregated
wall-temperature constraint needs them.

Licence-wise this composes: PicoGK and LEAP71_ShapeKernel are both Apache-2.0,
identical to this package.

---

## Open, and deliberately not resolved

- Wall material set and property sources.
- Whether §9's `L*` upper bound should rise. It is a length and therefore scales
  with engine size, so 1.5 m is implicitly a small-engine cap — see D14. Not
  changed unilaterally.
- A citable primary source for the throat arc radii, and for the Rao wall-angle
  chart. Both are currently caller-supplied or documented as unverified
  convention — see D12.
- SU2 vs OpenFOAM for Tier 3 (licence implications differ).
- Target reliability level for the constraint back-off procedure.

## Known not-yet-true

**§11.1 regression against published engines is still unmet.** Chamber properties
are now computed from NASA CEA rather than typed in, which is what *unblocks* that
work — but no result in this repository has yet been compared against Huzel &
Huang or any other published engine. `predicted` means "derived from physics", not
"validated". The nozzle relations, the mass model and the constraint set all
remain unchecked against reality.

**Design variables, split by what they actually move.** Four affect
*performance* — `p_c`, `mr_ratio`, `eps`, `area_throat` — and that number has not
changed since the CEA work. The contour made a further seven affect *geometry*
(`l_star`, `eps_c`, `pct_bell`, `t_w`, `n_channels`, `w_frac`, `ar_ch`), with
verified non-zero derivatives, but none of them yet moves Isp, thrust or any
constraint. Only `dp_inj_frac` is read by nothing at all.

The distinction matters and is easy to overstate: a variable that shapes a
profile an optimizer never scores is not yet an optimizable variable. It becomes
one when cooling and mass land.
