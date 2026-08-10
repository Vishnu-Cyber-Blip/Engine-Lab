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
- **`rocketcea 1.2.3` is already installed** in the system Python, so the Fortran
  toolchain §10 warns about works on this machine. It is still an extra, because
  it does not work on a clean one.
- **OpenMDAO writes `<problem>_out/reports/`** beside whatever invoked it. Set
  `OPENMDAO_REPORTS=0` before importing it in tests.

---

## Open, and deliberately not resolved

- Propellant pairs — **blocks CEA, and therefore blocks the first regression
  validation (§11.1)**. Tier 0 is built propellant-agnostic to defer it.
- Wall material set and property sources.
- SU2 vs OpenFOAM for Tier 3 (licence implications differ).
- Target reliability level for the constraint back-off procedure.

## Known not-yet-true

**§11.1 regression against published engines is unmet.** Gas properties are
caller-supplied rather than computed, so nothing here has been checked against
Huzel & Huang. The Tier-0 slice validates *plumbing, not physics*. The first
genuine validation gate arrives with CEA.
