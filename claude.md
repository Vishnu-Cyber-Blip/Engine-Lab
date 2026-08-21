# CLAUDE.md

```
DOCUMENT TYPE   : agent directive
APPLIES TO       : this repository only
SCOPE            : rocket engine physics + optimization module (NOT the parent vehicle project)
LANGUAGE         : Python >=3.11  [LOCKED]
STATUS           : pre-implementation, no source code exists yet
COMPLIANCE       : rules R1-R10 are MUST-level. Violating one is a defect, not a style choice.
KEYWORDS         : MUST / MUST NOT / SHOULD / MAY are used in the RFC 2119 sense.
```

## 0. PRE-FLIGHT — execute before writing or editing any code

Run this sequence every session. Do not skip it because the task looks small.

```
STEP 1  Read sections 2 (SCOPE GATE) and 3 (RULES).
STEP 2  Classify the request against the SCOPE GATE table.
        -> IN SCOPE      : proceed
        -> OUT OF SCOPE  : refuse, state which row matched, propose the correct repository
        -> AMBIGUOUS     : ask, do not guess
STEP 3  Identify which module directory the change belongs in (section 5 FILE MAP).
STEP 4  Determine whether the module is DIFFERENTIATED (evaluated inside the
        optimizer loop). It is, unless its own `__DIFFERENTIATED__ = False`
        says otherwise. Default is True under physics/**, coupling/**,
        calibration/**, manufacturing/**, and False elsewhere; core/smooth.py
        opts in explicitly and MUST NOT opt out.
        If DIFFERENTIATED: rules R1, R2, R3, R4, R5 all apply.
STEP 5  Check section 10 KNOWN TRAPS for the libraries involved.
STEP 6  Write the code.
STEP 7  Run section 12 DEFINITION OF DONE before reporting completion.
```

**Conflict resolution order.** If a user instruction contradicts this file: state the conflict explicitly, cite the rule ID, and ask for confirmation. Do not silently comply, and do not silently refuse. If this file contradicts itself, say so and stop.

**This file is authoritative over your priors.** Where your training data suggests a different idiom (for example `if Re < 2300`, or calling `CoolProp.PropsSI` inside a loop), this file wins.

---

## 1. PROJECT IDENTITY

| Field | Value |
|---|---|
| What it is | Multi-fidelity multidisciplinary design optimization (MDO) module for liquid rocket engines |
| What it is NOT | A "physics engine". That term means rigid-body dynamics and collision solving. **Never use it in code, comments, docstrings, commits, or prose.** |
| Consumed by | One or more separate projects handling vehicle-level concerns. This is a reusable installable package, not one repository's subfolder. |
| Long-term deliverable | A Computational Engineering Model (CEM): a fast, differentiable, queryable surrogate of engine behaviour, calibrated against higher-fidelity physics |
| Package name | `enginelab` (PLACEHOLDER — see section 14) |

---

## 2. SCOPE GATE

Match the request against this table before acting.

| Request concerns | Verdict | Action |
|---|---|---|
| Chamber, injector, nozzle, cooling channels, feed lines, engine mass, engine structures | IN SCOPE | proceed |
| Equilibrium/frozen combustion performance | IN SCOPE | proceed |
| Engine-level optimization, DOE, sensitivity, surrogate | IN SCOPE | proceed |
| Pressure-fed feed system | IN SCOPE | proceed |
| Turbopump, gas generator, staged combustion, expander cycle | INTERFACE ONLY | do not implement; stub with `NotImplementedError` at module import time, never inside a solver call |
| 2D/3D CFD or FEM execution | INTERFACE ONLY | same as above |
| Multi-objective, categorical propellant search | INTERFACE ONLY | same as above |
| Propellant tank sizing or mass | OUT OF SCOPE | refuse. Belongs to parent. This module emits densities and mass flows only. |
| Stage structure, interstage, fairing | OUT OF SCOPE | refuse |
| Aerodynamics, trajectory, staging, cost | OUT OF SCOPE | refuse |
| Transient startup/shutdown simulation | OUT OF SCOPE | refuse. Steady-state design point only. |

---

## 3. RULES

Each rule has a **detection trigger**: a condition that, if you notice it in your own draft, means stop and revise.

### R1 — MUST always return a finite number

**Rule.** Every solver MUST return a finite value for every input, including physically absurd ones. `NaN`, `inf`, and uncaught exceptions escaping into the optimizer are defects.

**Why.** Gradient optimizers deliberately evaluate infeasible designs to locate constraint boundaries. A crash there stalls the run permanently, and the stall looks like a hang, not an error.

**Failure contract.**
```python
# on non-convergence:
return EngineState(
    ...,                      # last iterate, NOT NaN
    converged=False,
    residual=float(res),
    fallback_source="tier0",  # finite objective extrapolated from Tier-0
)
```

**MUST NOT.** Return a fixed large penalty (`1e10`, `1e30`). Zero gradient produces a plateau the optimizer reads as convergence.

**Detection trigger.** You are about to write `raise`, `assert`, or return a hardcoded large constant inside anything under `physics/`.

**Verification.** `hypothesis` property test asserting `np.isfinite(...)` across the full bounded design space.

---

### R2 — MUST NOT clamp design variables inside solvers

**Rule.** No `np.clip`, no `min(x, x_max)`, no silent correction of an out-of-range input inside a solver.

**Why.** Clamping zeroes the gradient in the clamped region. The optimizer reads a stationary point and reports success at a physically invalid design. Silent, and worse than a crash.

**Correct separation.**
```
bounds       -> declared on design variables at the optimizer level (om.add_design_var)
feasibility  -> expressed as constraint functions that return finite values when violated
```
A wall-temperature constraint at 800 K means the thermal solver MUST return a usable number when the design produces 2400 K.

**Detection trigger.** You are writing `clip`, `clamp`, or `if x > limit: x = limit` inside `physics/`.

---

### R3 — MUST be C1 continuous and complex-safe

**Rule.** Differentiated code paths MUST be continuously differentiable and MUST survive a complex-valued input.

**Prohibited constructs and their replacements:**

| Prohibited | Replacement |
|---|---|
| `if Re < 2300: f_lam else: f_turb` | Churchill (1977) correlation, via `core.smooth.churchill_1977`. Analytically continuous across all Re, includes roughness. **NOT `fluids.friction.Churchill_1977`** — see below. |
| `max(x, 0)` | `(x + np.sqrt(x**2 + eps**2)) / 2` |
| `abs(x)` | `np.sqrt(x**2 + eps**2)` |
| `min(a, b)`, `max(a, b)` | shift identity: `max(a,b) = b + smooth_relu(a-b)` — see below |
| n-way `max` over stations | `om.KSComp` (R8) |
| `np.interp` on raw tables | pre-fitted smooth surrogate |
| in-place mutation (`arr[i] = ...`) | return new arrays; write pure functions |
| `CoolProp.PropsSI(...)` inside a loop | `props.surrogate` fit (see R4) |
| `int()`, `round()`, `//` on a design variable | keep continuous; round only at output serialisation |

**eps selection.** Narrower than the solver convergence tolerance, wide enough that the derivative stays finite. Default `eps = 1e-8` unless profiled otherwise.

**Why not `fluids` for Churchill.** `fluids/friction.py` does `from math import ... log ...`, and `math.log` raises `TypeError: must be real number, not complex`. Calling it from a differentiated path under complex-step therefore fails outright, so R3-as-originally-written and R5 were mutually unsatisfiable. `core/smooth.py` reimplements the same correlation on `np.log`; it reproduces the `fluids` reference value at Re=1e5, eD=1e-4 to zero relative error, is complex-safe, and recovers `64/Re` exactly in the laminar limit. `fluids` remains a **validation-only** reference, exactly as CoolProp is under R4. Note the source records **no stated range of validity** for the correlation — that fact is carried in the docstring rather than guessed at (section 14).

**Why not LogSumExp for two-argument min/max.** Naive LSE overflows, and the standard stabilisation subtracts a `max(...)` — which R3 bans and which breaks under complex input. The shift identity `max(a,b) = b + relu(a-b)` composed with the smooth relu above is C1, complex-safe, and needs no exponentials. LogSumExp is therefore not used anywhere in this codebase.

**Detection trigger.** Any conditional branching on a floating-point quantity that varies with a design variable.

---

### R4 — MUST use property surrogates inside solvers

**Rule.** `physics/**` MUST NOT import or call `CoolProp`, `cantera`, `rocketcea`, or `thermo` directly.

**Why.** All four are compiled and real-valued. Complex-step cannot propagate through them. They are also discontinuous at phase boundaries and slow per call.

**Allowed data flow:**
```
props/coolprop_.py ──(offline fit)──► props/surrogate.py ──(import)──► physics/**
       ▲                                      │
       └────────── validation only ───────────┘
```

Fitting happens offline, is cached, and is validated against the source library to a recorded tolerance stored alongside the fit.

**Detection trigger.** An import of `CoolProp`, `cantera`, `rocketcea`, or `thermo` appearing in a file under `physics/`.

---

### R5 — MUST provide derivatives via complex-step

**Rule.** Default to `self.declare_partials('*', '*', method='cs')`. Hand-written analytic partials are permitted only where profiling shows a need and MUST be verified against `check_partials`.

**Why.** Machine precision, no step-size tuning, and its code requirements are identical to R3 which is mandatory regardless. Cost is O(n) in design-variable count: ~11 evaluations per gradient here, acceptable on a 1-second Tier-1 model.

**MUST NOT.** Use `method='fd'` in production components. Finite differences are permitted only inside `check_partials` as the reference.

**Forward compatibility.** Write pure functions with no mutation so a migration to JAX reverse-mode stays mechanical if the variable count exceeds ~50.

---

### R6 — MUST scale every optimizer quantity

**Rule.** Every `add_design_var`, `add_objective`, and `add_constraint` call MUST pass `ref` (and `ref0` where the quantity does not start near zero).

**Why.** `p_c ~ 1e7 Pa` and `t_w ~ 1e-3 m` in the same design vector destroys the conditioning of the optimizer's Hessian approximation.

**Verification.** `prob.driver.scaling_report()` and `prob.check_totals()` MUST both be run and inspected before any optimization result is reported as valid.

---

### R7 — MUST enforce units at module boundaries

**Rule.** One registry, held in `core/units.py`, imported everywhere. Anything crossing a public boundary carries units.

**Obtained, not constructed.** `core/units.py` MUST call `pint.get_application_registry()`, NOT `pint.UnitRegistry()`. This package is imported by other projects; Pint raises `ValueError: Cannot operate with Quantity and Quantity of different registries`, so constructing a private registry breaks every `Quantity` crossing the boundary into a consumer that has its own. Obtaining the application registry uses the consumer's if they set one and lazily supplies a default if nobody did — either way there is exactly one, which is what this rule is actually about. (Pint's documentation does not address the library case; this is a deliberate local decision, not a cited practice.)

**Permitted exception.** Inside a solver's numeric core, bare floats in SI are allowed for speed. Convert on entry, convert on exit. Document the assumed unit in the docstring.

**Why.** Rocket literature mixes SI and imperial constants (Bartz is commonly published in imperial). Unit errors here are silent and catastrophic. The exception also confines the registry hazard above to `api.py` and `core/schema.py` — a small, auditable surface.

---

### R8 — MUST NOT build orchestration machinery

**Rule.** Do not write a custom DAG executor, fixed-point iterator, convergence loop, constraint aggregator, or optimizer wrapper.

**Use instead:**

| Need | Use |
|---|---|
| Coupled nonlinear solve | `om.NewtonSolver` or `om.NonlinearBlockGS` |
| Relaxation on a stiff loop | `use_aitken=True` on `NonlinearBlockGS` |
| Constraint aggregation | `om.KSComp` |
| Design of experiments | `om.DOEDriver` |
| Optimization | `om.ScipyOptimizeDriver`, or `pyOptSparseDriver` if SLSQP stalls |
| Derivative propagation | OpenMDAO handles it; do not chain manually |

**Detection trigger.** You are writing a `while not converged:` loop that spans more than one solver.

---

### R9 — MUST reformulate rather than catch

**Rule.** Prefer a parameterisation in which invalid states cannot be expressed.

| MUST NOT parameterise as | MUST parameterise as | Failure eliminated |
|---|---|---|
| `(channel_width, land_width, N_channels)` free | `(N_channels, width_fraction ∈ (0,1))` | individually valid values demanding more circumference than exists |
| absolute mixture ratio | `MR / MR_stoich ∈ [0.3, 1.2]` | bounds that differ per propellant pair |
| `(r_inner, r_outer)` independent | `(r_inner, thickness > 0)` | negative thickness |
| any strictly positive quantity, linear | its logarithm | non-positive values; also improves conditioning |

**Detection trigger.** You are adding a validation check that rejects a combination of otherwise-valid inputs. Reformulate instead.

---

### R10 — MUST keep one public surface

**Rule.** `enginelab/api.py` is the only module the parent project imports.

**MUST NOT cross the boundary:** `EngineState` internals, solver classes, `pint.Quantity` objects, OpenMDAO internals other than the returned `om.Group`, raw library handles.

**Import direction is one-way.** `core/` imports nothing internal. `props/` imports `core/`. `physics/` imports `core/` and `props/surrogate` only. `coupling/` imports `physics/`. `optimize/` imports `coupling/`. Never reverse.

---

## 4. PROHIBITED TOKEN LIST

These constructs MUST NOT appear in any DIFFERENTIATED module (section 0 STEP 4) — by default everything under `physics/`, `coupling/`, `calibration/` and `manufacturing/`, plus `core/smooth.py`.

```
abs(              np.abs(           np.clip(          np.maximum(       np.minimum(
max(              min(              round(            int(              //
np.interp(        np.where(         PropsSI           import CoolProp   import cantera
import rocketcea  import thermo     method='fd'       raise             assert
from x import *
```

**These are constructs, not strings.** The checker resolves every call target through a per-file import binding table and matches the *resolved qualified name*, so `np.clip`, `numpy.clip`, `onp.clip` and `from numpy import clip` are all the same violation without any of those spellings being listed. Do not try to extend enforcement by adding spellings — a list of strings grows forever and still leaks. `//` is enforced separately as a `BinOp`/`AugAssign` operator, because it is never a call and no list of call names can reach it. `from x import *` is banned in differentiated modules because it makes names unresolvable, which defeats the resolution the other checks depend on.

`manufacturing/` is included because its producibility constraints are evaluated inside the optimizer loop, so R3 applies to them exactly as it does to physics.

`np.where` is listed because it is a branch. If a genuine smooth blend is needed, use an explicit sigmoid and add `# R3-EXEMPT: smooth blend, see <reason>`. Exemptions MUST carry a reason or CI fails; for a construct spanning several lines the marker may sit on any line of that construct.

---

## 5. FILE MAP

Format: `D  path — responsibility — MAY import`

The leading column is the module's `__DIFFERENTIATED__` value. **`D`** = evaluated
inside the optimizer loop, so R1–R5 apply. **`.`** = offline, exempt. The flag lives
in the module itself and the checker reads it from there, so this map and the gate
cannot drift apart. Where the value matches the layer default it may be omitted from
the source; where it does not, it MUST be declared explicitly.

```
.  core/units.py            registry via get_application_registry() (R7)      stdlib, pint
.  core/schema.py           EngineSpec, PropellantSpec, GeometrySpec,         pydantic, core.units
                            ChannelSpec (pydantic v2), validated on entry
.  core/state.py            EngineState result container                      xarray, core.units
.  core/registry.py         solver discovery via entry_points                 importlib.metadata
.  core/cache.py            content-addressed: hash(spec + solver SOURCE)     diskcache, core.schema
.  core/errors.py           exception types — NEVER raised into optimizer     stdlib
D  core/smooth.py           C1 primitives: smooth_abs/relu/max/min,           numpy
                            sigmoid_blend, churchill_1977. MUST declare
                            __DIFFERENTIATED__ = True; MUST NOT opt out.

.  props/base.py            PropertySource protocol                           core
.  props/cea.py             rocketcea wrapper                                 rocketcea, core
.  props/cantera_.py        kinetics, transport properties                    cantera, core
.  props/coolprop_.py       real-fluid coolant states                         CoolProp, core
.  props/thermo_.py         fallback for fluids CoolProp lacks                thermo, core
.  props/fit.py             OFFLINE fitting of the surrogates below           smt, props.*
D  props/surrogate.py       smooth fits, EVALUATION ONLY — THE ONLY props     numpy, scipy
                            module physics/ may import (R4)
.  props/resolve.py         backend selection; RP-1 -> n-dodecane fallback    props.*

D  physics/protocols.py     Solver protocol. WRITE THIS FIRST.                typing, core
D  physics/chemistry/       equilibrium.py, frozen.py                         core, props.surrogate
D  physics/nozzle/          tier0_isentropic.py, tier1_moc.py, rao.py,        core, props.surrogate
                            separation.py. rao.py owns the DIVERGENT
                            section only: an exact cone by default, a Rao
                            parabola when the caller supplies theta_n and
                            theta_e. Those angles exist only as a digitised
                            chart, so no table ships — see section 14.
D  physics/geometry/        contour.py — the full station profile from the     core, physics.nozzle
                            injector face to the exit, plus the per-station
                            channel layout. THE HANDOFF TO A GEOMETRY
                            KERNEL. Emits arrays, not scalars; owns where the
                            wall goes, never how a solid is built.
D  physics/cooling/         bartz.py, regen_1d.py, roughness.py,              core, props.surrogate
                            cht_fem.py [INTERFACE ONLY]
D  physics/feed/            injector.py, network.py                           core, props.surrogate,
                                                                              scipy
D  physics/structures/      stress.py, fatigue.py                             core, numpy
D  physics/mass/            mer.py — regressions + uncertainty band           core, numpy
D  physics/stability/       acoustic.py — SCREENING ONLY, not prediction      core, numpy

D  manufacturing/lpbf.py    min printable width, land thickness, overhang     core
D  manufacturing/constraints.py  producibility constraints for optimizer      core, manufacturing.lpbf

D  coupling/om_bridge.py    Solver -> om.ExplicitComponent adapter            openmdao, physics
D  coupling/groups.py       assembled OpenMDAO Groups                         openmdao, coupling
D  coupling/aggregation.py  KSComp wrappers                                   openmdao

.  optimize/problem.py      design vars, objective, constraints, refs         openmdao, coupling
.  optimize/drivers.py      driver configuration                              openmdao
.  optimize/doe.py          LHS sampling, multistart                          smt, openmdao
.  optimize/surrogate.py    SMT Kriging / multi-fidelity Kriging              smt
.  optimize/sensitivity.py  SALib Sobol and Morris                            SALib

D  calibration/factors.py   c* efficiency, divergence/friction efficiency,    core
                            Bartz multiplier, channel friction multiplier
                            — FIRST-CLASS EngineState entries, never
                            hardcoded constants inside solvers
.  calibration/fit.py       OFFLINE fit of factors vs design variables.       smt, props.*
                            MUST declare __DIFFERENTIATED__ = False.

.  runtime/executor.py      local | joblib | SLURM. PROCESS-based ONLY.       joblib, dask_jobqueue
.  runtime/store.py         persistence, warm-start lookup                    core.cache

.  validation/cases/        reference engines as pytest-regressions fixtures
.  validation/invariants.py analytic limits, conservation, discretisation     anything internal

.  api.py                   public surface (R10). R4 applies; R10 exempt.     everything internal
.  cli.py                   typer batch wrapper — NOT the primary boundary    typer, api
```

**Two files split by lifecycle, not by subject.** `props/surrogate.py` and
`calibration/fit.py` each had a foot in both worlds: fitting runs offline against heavy
libraries, evaluation runs in-loop and must be complex-safe. Fitting has been separated
out (`props/fit.py`, `calibration/fit.py`) so that every module has one answer to the
differentiated question. `fluids` no longer appears as a `physics/` dependency — see R3
on Churchill.

---

## 6. CANONICAL PROTOCOL — write this file first

```python
# physics/protocols.py
from typing import Protocol
from enginelab.core.schema import EngineSpec
from enginelab.core.state import EngineState


class Solver(Protocol):
    name: str
    version: str
    fidelity: int                 # 0=algebraic 1=1D-marched 2=2D-FEM 3=3D-CFD
    requires: frozenset[str]      # EngineState keys read
    provides: frozenset[str]      # EngineState keys written

    def solve(self, spec: EngineSpec, state: EngineState) -> EngineState:
        """MUST always return. MUST NOT raise into the optimizer. See R1."""

    def compute_partials(self, spec: EngineSpec, state: EngineState) -> dict | None:
        """Return None to let OpenMDAO use complex-step. See R5."""
```

`requires` / `provides` allow automatic topological sorting and cycle detection.

**Known cycle — MUST NOT be hand-unrolled:**
```
chamber pressure -> hot gas properties -> Bartz h -> wall heat flux
    -> coolant temperature rise -> coolant properties -> channel pressure drop
    -> required feed pressure -> injector delta-p -> chamber pressure
```
Wrap in `om.NewtonSolver`, or `om.NonlinearBlockGS(use_aitken=True)` if Newton fails to converge (R8).

---

## 7. PUBLIC API CONTRACT

```python
from enginelab import api

result = api.evaluate(spec, fidelity=1)
group  = api.as_om_group(spec_template)
result = api.optimize(spec, objective="stage_gross_mass",
                      design_vars={...}, constraints={...})
```

**Integration mode: direct Python import, same environment. [LOCKED]**

MUST NOT be implemented as REST, CLI-plus-files, or subprocess. Serialising through JSON destroys gradient propagation across the boundary and adds per-evaluation overhead compounding across 10^4 evaluations. With more than one consuming project this matters more, not less: a serialising boundary would break gradients for every consumer.

**Both surfaces are first-class.** Because the package targets more than one consumer, `evaluate()`/`optimize()` and `as_om_group()` ship together and neither is privileged. For a consumer also built on OpenMDAO, `as_om_group()` is the better interface — the consumer embeds it as a subsystem, derivatives flow through the whole vehicle model, and the coupled solver converges engine and vehicle together.

**Heavy dependencies are optional and imported lazily.** The base install pulls only pure/wheeled packages. `openmdao` lives behind the `[om]` extra, CEA behind `[cea]` (which needs a Fortran compiler — section 10), real-fluid properties behind `[props]`. `as_om_group()` therefore MUST import OpenMDAO *inside the function*, failing with an error naming the missing extra; the same applies to anything reachable from `evaluate()`. **`pip install enginelab` with no extras and no compiler MUST still run a Tier-0 evaluation end to end** — this is a test, not an aspiration.

**Two consumer-visible hazards.** `rocketcea` is not thread-safe (section 10), so a consumer parallelising calls MUST use processes. And `core/registry.py` discovers solvers through `entry_points`, which imports third-party code at scan time — scanning is not side-effect-free.

---

## 8. FIDELITY MODEL

| Tier | Model | Cost/run | Evaluations/study |
|---|---|---|---|
| 0 | Algebraic: ideal rocket theory, Bartz, correlations | ~10 ms | 10^4–10^5 |
| 1 | 1D marched: MOC nozzle, regen with real fluid props, feed network | 1–10 s | 10^3–10^4 |
| 2 | 2D axisymmetric CHT | minutes | 10–100 |
| 3 | 3D CFD | hours | one-off calibration |

**Tiers are linked by correction factors, not model replacement.** The four factors (`eta_cstar`, `eta_nozzle`, `bartz_mult`, `friction_mult`) live in `calibration/factors.py` as EngineState entries. Fit them against high-fidelity samples with `smt.MFK`.

**Invariants:**
- Tier 3 MUST stay outside the optimization loop.
- Tier 0 MUST never be deleted. It has no iteration, therefore always converges, which is what makes the R1 fallback possible.
- Correction factors MUST record their calibration envelope. Queries outside it MUST be flagged in output metadata.

---

## 9. OPTIMIZATION PROBLEM

**Objective (LOCKED): minimise stage gross mass at fixed thrust and fixed Δv budget.**

If asked to "optimise everything", refuse and cite this line. An optimizer requires one scalar. Isp and thrust-to-weight trade directly against each other; only mission context resolves the trade. Thrust-to-weight is a constraint or a mass-model input, never an objective.

### Continuous design variables (11)

| Variable | Range | Note |
|---|---|---|
| `p_c` | 5–100 bar | log |
| `MR / MR_stoich` | 0.3–1.2 | R9 |
| `eps` | 3–200 | log |
| `L_star` | 0.6–1.5 m | |
| `eps_c` | 2–10 | |
| `pct_bell` | 60–100 % | Rao contour |
| `N_ch` | 40–200 | relaxed continuous; round at output only (R3) |
| `w_frac` | 0.3–0.8 | R9 |
| `AR_ch` | 1–8 | |
| `t_w` | 0.5–3 mm | log |
| `dp_inj / p_c` | 0.15–0.35 | |

Propellant pair, wall material, and channel cross-section type are **categorical**, break gradient methods, and are FIXED. When enabled: outer enumeration with inner continuous optimization, or `pymoo` mixed-variable. Never a flat design vector.

### Constraints (11)

| Constraint | Type | Note |
|---|---|---|
| `T_wall_hot <= T_limit` | ineq | **KS-aggregate over stations** |
| `dp_coolant <= dp_budget` | ineq | |
| `T_coolant_out <= T_coking/T_crit` | ineq | |
| `N_cycles >= N_required` | ineq | |
| `sigma_combined <= sigma_yield / SF` | ineq | KS-aggregate |
| `dp_inj / p_c >= 0.15` | ineq | empirical chugging guard — CONFIDENCE: screening_only |
| acoustic mode / injector response separation | ineq | CONFIDENCE: screening_only |
| `D_exit <= D_envelope` | ineq | |
| sea-level separation margin | ineq | Summerfield-type |
| min printable width, land thickness | ineq | LPBF |
| `F = F_target` | **eq** | |

### Driver configuration

```
driver          : om.ScipyOptimizeDriver(optimizer='SLSQP')
                  escalate to pyOptSparseDriver/SNOPT only if SLSQP stalls
derivatives     : complex-step (R5)
scaling         : ref/ref0 on every quantity (R6)
aggregation     : om.KSComp on all station-wise constraints
multistart      : LHS 100-200 points at Tier 0, cluster converged results,
                  refine best basins at Tier 1. Design space is non-convex;
                  a single gradient run finds a LOCAL optimum only.
warm start      : initialise regen_1d from nearest cached converged solution
```

---

## 10. KNOWN TRAPS

Library-specific facts that will produce wrong code if assumed otherwise.

| Trap | Consequence | Required handling |
|---|---|---|
| `rocketcea` is NOT thread-safe (Fortran module globals) | Corrupted results under threading, non-deterministic | `runtime/executor.py` MUST use processes. Never `ThreadPoolExecutor`. |
| `rocketcea` ships **`win_amd64` wheels only** (checked against the PyPI API for 1.2.3: eight wheels, all Windows) | Windows installs with no compiler; Linux and macOS build from the sdist and fail without `gfortran`. The original entry here said the compiler was needed everywhere, which is backwards for the platform this project is developed on | Document `gfortran` as a prerequisite **on Linux/macOS only**. Fit offline and **commit the coefficients** (`props/_fitted.py`) so evaluation never needs rocketcea at all. Pin the CEA job in CI to the Windows row |
| **CEA chamber properties have a phase-boundary kink**, exactly as CoolProp does | Fuel-rich LOX/RP-1 condenses solid carbon: `C(gr)` is 4.4% by mass at `mr_ratio = 0.30` and absent by 0.40, putting a derivative discontinuity at `mr_ratio ~= 0.34`. A polynomial fit stops converging there — measured, tripling the coefficient count barely moved the error and molar mass got *worse* (Gibbs oscillation) | R4's surrogate layer is the answer: smooth **through** it, since an optimizer stalls on a kink (R3). Record the residual per band rather than as a global RMS, which would hide it. Measured: 1.1e-2 in T_c inside the soot band against 1.9e-3 above it |
| Reconstructing `gamma = 1 + exp(fit)` can yield **exactly 1.0** | Not underflow — *absorption*. Far outside the fitted box the excess reaches ~1e-57, eight orders below the 2.2e-16 spacing of 1.0, so the addition discards it. `gamma == 1` then puts a zero in every `(gamma - 1)` denominator downstream and `tier0_isentropic` returns NaN — an R1 violation one module away from its cause | Floor the excess with `core.smooth.smooth_max`. Found by a `hypothesis` probe, which is the point of section 11.5 |
| `CoolProp` has no RP-1 | Silent wrong properties or a raised error | `props/resolve.py` maps RP-1 to n-dodecane surrogate; MUST log the substitution |
| `CoolProp` is discontinuous at phase boundaries | Optimizer stalls on a kink | R4 surrogate layer |
| `numba` cannot handle complex-step | Wrong or zero derivatives | Apply `@njit` only to non-differentiated paths |
| `fluids` uses `from math import log, sqrt, ...` throughout | `TypeError: must be real number, not complex` the moment complex-step reaches it — including `Churchill_1977`, which R3 previously recommended | `fluids` is a VALIDATION-ONLY reference. Differentiated code uses `core/smooth.py`, which reimplements on numpy. See R3. |
| numpy 2.x raises `TypeError` on assigning a complex value into a real array | Complex-step dies at the assignment (numpy 1.x silently discarded the imaginary part instead, which was worse) | Never preallocate and fill. R3 already bans in-place mutation; this is why. |
| **Six numpy ufuncs reject complex outright**: `radians`, `degrees`, `deg2rad`, `rad2deg`, `arctan2`, `hypot` | `TypeError: ufunc ... not supported for the input types` the moment complex-step reaches one. Measured: every transcendental you would expect to be fussier — `sin`, `cos`, `tan`, `arctan`, `arcsin`, `sqrt`, `exp`, `log`, `power`, `sign` — is complex-safe, which is what makes this set so easy to walk into | The degree conversions are the dangerous ones: rocketry quotes every wall and cone angle in degrees, so converting is the first thing any geometry routine does. Use `core.smooth.deg_to_rad`, which is a multiplication. For `arctan2` use `np.arctan(y/x)` where the sign of `x` is known; for `hypot`, `np.sqrt(x*x + y*y)` |
| **`xarray` does NOT inherit that protection.** Assigning a complex value into a real `DataArray` emits a `ComplexWarning` and silently discards the imaginary part | A silently ZERO derivative — the worst R5 failure available, because nothing raises and the optimizer just sees a flat direction | `EngineState` is a plain frozen dataclass in the loop. xarray appears at the OUTPUT boundary only (`to_dataset()`), behind the `[xr]` extra so the hot path cannot come to depend on it. |
| `pint` raises on operations between Quantities of different registries | Every `Quantity` crossing into a consumer with its own registry fails | `core/units.py` uses `get_application_registry()`, not `UnitRegistry()`. See R7. |
| `pyoptsparse` is not installable from PyPI | Section 9's SLSQP escalation path silently unavailable | conda-forge or source build. Document before relying on it. |
| Bartz correlation is commonly published in imperial units | Order-of-magnitude heat flux error | Convert explicitly; document the source form in the docstring |
| `om.KSComp` gives a smooth conservative approximation of `max` | Slight over-conservatism | Acceptable and intended. Do not replace with a true max. |
| OpenFOAM is GPL | License propagation to the parent project | Verify before adopting. SU2 is the safer Tier-3 choice. |
| Detailed engine data is often export-controlled | Validation data scarcer than expected | Use only the sources in section 11 |

---

## 11. VALIDATION AND TESTING

Six mandatory categories. A framework that has never reproduced a known answer is worth nothing.

| # | Category | Implementation |
|---|---|---|
| 1 | Regression | Reference engines reproduce stored values within tolerance (`pytest-regressions`) |
| 2 | Analytic limits | As `eps` grows, Isp approaches theoretical max. As `L*` grows, `eta_cstar` approaches 1. |
| 3 | Conservation | Coolant energy pickup equals integrated wall heat flux within tolerance |
| 4 | Discretisation independence | Results converge as axial station count increases |
| 5 | Property-based (`hypothesis`) | Random valid specs: no NaN anywhere, energy balance closes, monotonicity holds. **This is what enforces R1 in practice.** |
| 6 | Derivative verification | `prob.check_totals()` against FD on every component |

**Permitted validation sources.** Huzel & Huang, NASA SP-125, worked example engines A-1 to A-4 (includes intermediate values; best available fixture). Sutton & Biblarz, *Rocket Propulsion Elements*. Sutton, *History of Liquid Propellant Rocket Engines* (published RL10, F-1, J-2, RS-25, RD-170 data). University publications from Purdue, DLR Lampoldshausen, TU München.

---

## 12. DEFINITION OF DONE

Do not report a task complete until every applicable line passes.

```
[ ] SCOPE GATE checked; request is IN SCOPE
[ ] `python scripts/check_rules.py enginelab` exits 0                         (§16)
[ ] `pytest tests/test_check_rules.py` passes if the checker changed          (§16)
[ ] Any new __DIFFERENTIATED__ = False is justified and appears in the report (§16)
[ ] No differentiated module imports CoolProp / cantera / rocketcea / thermo  (R4)
[ ] No clip / clamp / raise / assert in differentiated modules                (R1, R2)
[ ] declare_partials uses method='cs', not 'fd'                               (R5)
[ ] ref (and ref0 where applicable) passed on every optimizer quantity        (R6)
[ ] Import direction respects the one-way rule                                (R10)
[ ] Solver implements the full protocol including requires/provides           (§6)
[ ] Units converted at the boundary, assumed unit stated in docstring         (R7)
[ ] Heavy imports stay lazy; no-extras install still runs Tier 0              (§7)
[ ] hypothesis test added or extended for any new solver                      (§11.5)
[ ] check_partials passes for any new component                               (§11.6)
[ ] Output carries a confidence label: predicted | correlated | screening_only (§13)
[ ] Uncertain quantities carry an uncertainty band, not a bare number          (§13)
```

**Report unmet items as unmet.** A line that cannot pass yet (no optimizer quantities exist, so R6 and `check_totals` are unverifiable; no CEA yet, so §11.1 regression is unreachable) is reported as blocked, with what blocks it. Ticking it early is a section 13 violation, not a shortcut.

---

## 13. HONESTY REQUIREMENTS

These govern what the code reports, not just what it computes. Violating them produces confident wrong answers, which is the worst failure mode available to this project.

**Every output MUST carry a confidence label.**

| Label | Meaning | Applies to |
|---|---|---|
| `predicted` | Derived from first-principles physics | Isp, c*, area ratios, isentropic relations |
| `correlated` | Derived from empirical correlation fitted to data | Bartz heat transfer, friction factors, mass estimates |
| `screening_only` | Not a prediction; a rule of thumb used to reject obviously bad designs | acoustic mode separation, chugging guard |

**Mass estimation is regression, not physics.** MERs (Zandbergen; Humble, Henry & Larson; NASA databases) carry roughly ±30 % error. MUST be returned with an uncertainty band. MUST NOT be reported to three significant figures. Designs whose bands overlap MUST be treated as equivalent, not ranked.

**Combustion instability is not predicted anywhere in this module.** It is historically the dominant cause of new engine failure, and 1D models say nothing about it. The acoustic and chugging checks are `screening_only`. Never describe them as predicting stability.

**Deterministic optimization drives designs onto constraint boundaries.** An 800 K wall limit produces a design at exactly 800 K, which fails under real variation. Required mitigation: optimize deterministically, run a local Monte Carlo at the optimum over uncertain inputs, back off binding constraints until the reliability target is met, re-solve. Two or three passes converge.

**Correction factors are valid only inside their calibration envelope.** Extrapolating `smt.MFK` outside the sampled region is unreliable. Flag out-of-envelope queries in metadata.

**Pressure-fed only.** Results do not transfer to pump-fed cycles, where the cooling jacket and turbine are implicitly coupled and cannot be solved sequentially.

---

## 14. UNCERTAINTY PROTOCOL

| Situation | Required action |
|---|---|
| A correlation's validity range is unknown | Do not guess. State that the range is unrecorded and ask, or find a citable source. |
| A material property is missing | Do not invent a plausible value. Add to section 15 and stop. |
| A rule appears to conflict with a physical requirement | Say so, cite the rule ID, propose an amendment. Do not work around it silently. |
| A design decision in section 15 is still open | Do not choose one and proceed. Ask. |
| You are unsure whether something is in scope | Ask. Do not default to helpful. |

**MUST NOT fabricate:** correlation coefficients, material properties, validation reference values, citation page numbers, or library API signatures you have not verified.

---

## 15. OPEN DECISIONS — do not resolve unilaterally

```
[x] Repository and package name           `enginelab`, CONFIRMED. Free on PyPI.
[x] Which two propellant pairs to start with   LOX/RP-1 and N2O4/MMH, CONFIRMED.
        -> One cryogenic, one storable. The storable pair is the realistic
           pressure-fed case, which is what this module actually models
           (section 13: pressure-fed only), so a purely cryogenic pair set would
           have validated against a class of engine explicitly out of scope.
        -> CoolProp has no RP-1: props/resolve.py maps it to n-dodecane and MUST
           log the substitution (section 10).
        -> Unblocks props/cea.py and therefore the first REGRESSION validation
           (section 11.1). Tier 0 remains propellant-agnostic by construction.
[~] Whether the parent project uses OpenMDAO
        -> NO LONGER BLOCKING. The package targets more than one consumer, so
           both surfaces ship regardless (section 7). Affects documentation
           order only.
[ ] SU2 vs OpenFOAM for eventual Tier 3   (license implications differ)
[ ] Wall material set and property sources
[ ] Target reliability level for the constraint back-off procedure
[ ] Whether section 9's `L*` upper bound of 1.5 m should rise
        L* is a LENGTH (chamber volume / throat area), so it scales with engine
        size, while the bound is fixed. Measured: over a uniform sample of
        section 9's own box, 1194 of 4000 points (29.8%) leave no room for a
        cylindrical chamber at all -- the contraction alone consumes the whole
        budget. Past ~360 mm throat diameter at eps_c = 6 it is unreachable.
        The bound is implicitly a small-engine bound, which is defensible for a
        pressure-fed module but is nowhere stated. `physics/geometry/contour.py`
        handles it honestly (smooth floor, `chamber_degenerate` flag) rather
        than working around it. See docs/DECISIONS.md D14.
[ ] Citable primary sources for two pieces of nozzle geometry
        (a) Throat arc radii. Shipped as GeometrySpec fields defaulting to
            1.5 R_t / 0.382 R_t, but the source that states them calls them
            rules of thumb and the SSME uses 0.494 R_t against a literature
            range of 0.5-1.5. Recorded as CONVENTION, not verified citation.
        (b) Rao's theta_n / theta_e wall-angle chart. Exists only as a graph,
            so no table ships and the divergent section is an exact cone unless
            the caller supplies the angles. Section 14 forbids inventing them
            and R3 bans np.interp on raw tables regardless. See D12.
[x] EngineState in-loop container          RESOLVED BY MEASUREMENT, not preference.
        Decision rule was: dataclass if Dataset construction exceeds ~10% of the
        10 ms Tier-0 budget, or if complex dtypes do not round-trip.
        Measured: Dataset construction 2.17 ms = 21.7% of budget (588x the
        dataclass at 3.7 us), and assigning a complex value into a real
        DataArray silently discards the imaginary part. Both criteria failed,
        the second one badly. -> frozen dataclass in-loop, xarray at the output
        boundary behind the [xr] extra. For reference, full Tier-0
        api.evaluate() measured 0.035 ms, 0.35% of budget.
```

---

## 16. MECHANICAL ENFORCEMENT

A context file raises compliance. It does not guarantee it, for a human contributor or for an agent. The rules that can be machine-checked are machine-checked.

`scripts/check_rules.py` parses the AST of every module and fails the build on violations of R1, R2, R3, R4, R5, and R10. It is not a linter suggestion; it is a gate.

```bash
python scripts/check_rules.py enginelab     # exit 0 = clean, 1 = violations
pytest tests/test_check_rules.py            # the gate's own tests
```

**The checker has its own test suite, and that is not optional.** A gate nobody tests is a gate nobody can trust: the first version of this script shipped untested and contained six defects, including silently skipping `api.py` and `cli.py` entirely, and blocking `validation/invariants.py` from importing anything at all. Any change to the checker MUST come with a test.

**How a module is classified.** `__DIFFERENTIATED__` is read from the module itself (section 0 STEP 4). Absent, it defaults True under `physics/`, `coupling/`, `calibration/`, `manufacturing/` and False elsewhere, so the safe answer is the one you get by saying nothing. The value must be a literal `True`/`False`; anything else cannot be resolved statically and is itself a violation. **Every module that opts out is printed in the report even on a clean run** — an opt-out is a reviewable decision, never a silent one. `core/smooth.py` is on a `MUST_BE_DIFFERENTIATED` list and cannot opt out at all, because it is the file every solver's differentiability rests on.

**Enforcement is by resolved name, not by spelling.** See section 4. Do not extend the checker by adding string variants.

Wire it in:

```yaml
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: claude-md-rules
        name: CLAUDE.md rule check (R1-R10)
        entry: python scripts/check_rules.py enginelab
        language: system
        pass_filenames: false
        always_run: true
```

**Exemption syntax.** Append `# R<n>-EXEMPT: <reason>` to the offending line. The reason is mandatory; a bare marker still fails. For a construct spanning several lines the marker may sit on any line of that construct. An exemption covers only the rule it names. Every exemption is a deliberate, reviewable decision.

```python
if residual > tol:  # R3-EXEMPT: convergence check on a tolerance constant,
                    # not on a design variable; outside the differentiated path
    continue
```

**What the script cannot check**, and therefore what stays a human and agent responsibility: R6 (scaling refs are present but may be wrong values), R7 (units converted but possibly to the wrong unit), R8 (recognising that a hand-rolled loop duplicates OpenMDAO), R9 (parameterisation quality), and every requirement in section 13. Treat the checker as a floor, not a ceiling.

---

## 17. GLOSSARY

```
MDO / MDAO      Multidisciplinary Design Optimization / Analysis and Optimization
CEM             Computational Engineering Model: fast queryable surrogate of system behaviour
CEA             NASA Chemical Equilibrium with Applications
c*              Characteristic velocity; combustion efficiency measure
C_F             Thrust coefficient; nozzle efficiency measure
L*              Characteristic length: chamber volume / throat area
MR              Mixture ratio: oxidiser mass flow / fuel mass flow
Bartz           1957 correlation for hot-gas-side film coefficient
KS              Kreisselmeier-Steinhauser constraint aggregation
LCF             Low-cycle fatigue
LPBF            Laser powder bed fusion
MER             Mass estimating relation
CHT             Conjugate heat transfer
MOC             Method of characteristics
Chugging        Low-frequency feed-system-coupled combustion instability
Complex-step    Derivative method using imaginary perturbations; machine precision,
                no subtractive cancellation
```
