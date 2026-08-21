# enginelab

**A fast, differentiable design-point model for pressure-fed liquid rocket engines.**

[![CI](https://github.com/Vishnu-Cyber-Blip/Engine-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Vishnu-Cyber-Blip/Engine-Lab/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/enginelab.svg)](https://pypi.org/project/enginelab/)
[![Python](https://img.shields.io/pypi/pyversions/enginelab.svg)](https://pypi.org/project/enginelab/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

You describe an engine — chamber pressure, throat area, area ratio, propellant —
and it tells you what that engine does, in about 30 microseconds, **along with the
exact gradient of every output with respect to every input.**

That last part is the whole point. A number tells you where you are; a gradient
tells you which way to go. It means an optimizer can run this model a hundred
thousand times and actually find something.

---

## ⚠️ Status: early, and not validated against any real engine

Please read this before using it for anything that matters.

| | |
|---|---|
| **What works** | Tier-0 nozzle and combustion at a design point, CEA-derived chamber properties, the wall profile and channel layout, the differentiable core, the OpenMDAO bridge, packaging |
| **Design variables affecting performance** | **4 of 12** — `p_c`, `mr_ratio`, `area_throat`, `eps` |
| **Design variables affecting geometry** | **7 more** — `l_star`, `eps_c`, `pct_bell`, `t_w`, `n_channels`, `w_frac`, `ar_ch` |
| **Constraints implemented** | **1 of 11** — thrust matching |
| **Validated against a published engine** | **No. Not once.** |
| **Tests** | 298 passing, CI green on Python 3.11–3.13 |

Those two design-variable rows are deliberately separate. Seven variables now
shape a real profile with verified non-zero gradients — but **none of them yet
moves Isp, thrust, or any constraint.** A variable that shapes geometry the
optimizer never scores is not yet an optimizable variable.

Chamber properties (γ, molar mass, T_c, ideal c\*) **are now computed**, from a
smooth surrogate fitted offline to NASA CEA for LOX/RP-1 and N2O4/MMH. The fitted
coefficients ship with the package, so you get them with no compiler and no
rocketcea. They are labelled `predicted`. You can still supply your own via
`PropellantSpec.gas` — those are labelled `correlated`, because the label
describes where a number came from, and this package cannot vouch for one it did
not compute.

**`predicted` means "derived from physics", not "validated".** Nothing here has
been checked against a published engine yet. That work is now *unblocked* rather
than done.

Two things the model gets knowingly wrong, both by choice:

- **Fuel-rich LOX/RP-1.** Below `mr_ratio ≈ 0.45`, CEA's chamber properties have a
  real kink where solid carbon condenses. A smooth fit cannot follow a kink, and
  should not try — a gradient optimizer stalls on one. So the surrogate smooths
  through it, costing up to 1.1 % in T_c inside that band against 0.09 % where
  engines actually run. The per-band error is recorded in `props/_fitted.py`.
- **No flow-separation model**, so an overexpanded nozzle at sea level reports a
  large *negative* thrust. That is the correct answer to the question ideal rocket
  theory was asked, and the wrong answer about a real engine, which would have
  separated first.

**The model tells you exactly what it models.**

---

## Install

```bash
pip install enginelab
```

The base install is deliberately light — pure-Python and universally-wheeled
packages only. **No compiler required.** Heavier tools are optional:

```bash
pip install enginelab[om]      # OpenMDAO, for embedding in a larger MDO model
pip install enginelab[cea]     # rocketcea — only to REGENERATE the fits
pip install enginelab[props]   # CoolProp, cantera, thermo, fluids
pip install enginelab[all]     # everything
```

**You do not need `[cea]` to get CEA properties.** The fits are generated offline
and the coefficients are committed, so a bare install evaluates them in pure
numpy. `[cea]` is only for re-running `python -m enginelab.props.fit`.

Splitting them up is not tidiness. `rocketcea` publishes `win_amd64` wheels
only — on Linux and macOS it builds from source and needs `gfortran` — so
bundling it would make the package uninstallable for a large fraction of people
who only wanted a quick performance estimate.

There is a check that builds a wheel, installs it bare in a throwaway virtualenv
with no compiler, and asserts the evaluation ran **and** that its chamber
properties came from the CEA surrogate — so the promise is verified, not stated.

## Quick start

```python
from enginelab import api
from enginelab.core.schema import (
    EngineSpec, PropellantSpec, GeometrySpec, ChannelSpec,
)

spec = EngineSpec(
    thrust_target=25_000.0,     # N
    p_c=2.0e6,                  # chamber pressure, Pa
    area_throat=6.34098e-3,     # m^2
    mr_ratio=0.85,              # mixture ratio, as a fraction of stoichiometric
    dp_inj_frac=0.20,           # injector pressure drop / p_c
    p_ambient=0.0,              # vacuum
    # No `gas=...`: chamber properties come from the fitted CEA surrogate.
    propellant=PropellantSpec(fuel="RP-1", oxidiser="LOX", mr_stoich=3.403149),
    geometry=GeometrySpec(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0),
    channels=ChannelSpec(n_channels=112.0, w_frac=0.5, ar_ch=3.0, t_w=1.0e-3),
)

result = api.evaluate(spec, fidelity=0)

print(result.get("isp"))              # 350.44
print(result.confidence_of("isp"))    # 'predicted'
print(result.meta["c_star"].source)   # 'CEA surrogate, LOX/RP-1, fitted ...'
print(result.converged)               # True
```

### What comes back

One call computes **all 15 outputs at that one design point**, and every one of
them carries its unit, where it came from, and how much to trust it:

| quantity | value | unit | confidence |
|---|---|---|---|
| `isp`, `isp_vac` | 350.44 | s | `predicted` |
| `c_f` | 1.971 | – | `predicted` |
| `mach_exit` | 3.847 | – | `predicted` |
| `p_exit` | 5577 | Pa | `predicted` |
| `mdot` | 7.274 | kg/s | `predicted` |
| `thrust` | 25 000 | N | `predicted` |
| `area_exit`, `diameter_exit` | 0.254 / 0.568 | m², m | `predicted` |
| `gamma`, `mw`, `t_c` | 1.127, 0.02398 kg/mol, 3518 K | – | `predicted` ← *from CEA* |
| `c_star`, `r_specific` | 1743 m/s, 346.7 J/(kg·K) | – | `predicted` |

Supply `gas=GasProperties(...)` instead and those last five become `correlated`,
because then they are your numbers rather than CEA's.

Plus `converged`, `residual` and `fallback_source`, so a failed solve is
something you can detect rather than something you discover later.

## Geometry, for a CAD or voxel kernel

`api.geometry(spec)` returns the wall profile and the cooling-channel layout as
**plain lists and floats** — no numpy, nothing internal — so it serialises to
JSON and crosses into a kernel that is not written in Python.

```python
profile = api.geometry(spec)

profile["x"]              # 200 stations, injector face at 0.0, metres
profile["r_hot"]          # hot-gas wall radius
profile["r_cold"]         # outer wall, r_hot + t_w
profile["channel_width"]  # per station, from n_channels and w_frac
profile["channel_height"] # per station, from ar_ch
profile["x_throat"]       # where the throat sits along x
profile["contour_kind"]   # 'cone', or 'rao-parabola' if you supplied the angles
```

It was built for [PicoGK](https://github.com/leap71/PicoGK) (Apache-2.0, same
licence as this package), but there is nothing PicoGK-specific about it: it is a
polyline plus channel dimensions, which any kernel can revolve and pattern.
**This package does not build solids** — lofting, booleans, filleting and
voxelisation belong to the kernel, and reimplementing them here would be worse
than what already exists.

```mermaid
flowchart LR
    opt["optimizer"]
    el["<b>enginelab</b><br/>scalars, in-process<br/>gradients intact"]
    geo["<b>api.geometry()</b><br/>profile + channels"]
    k["geometry kernel<br/><i>solid, mesh, build file</i>"]

    opt -- "12 scalars" --> el
    el -- "objective, constraints" --> opt
    el -.-> geo
    geo -- "JSON, once per<br/>ACCEPTED design" --> k

    style el fill:#e6f4ea,stroke:#34a853
    style k stroke-dasharray: 5 5
```

**A kernel must never sit inside the optimization loop.** That loop runs 10⁴–10⁵
times and a serialising boundary would destroy both the gradients and the
runtime, which is why direct Python import is locked for `evaluate` and
`as_om_group`. Geometry is crossed once per design that survives, so writing it
to a file there is fine — and only there.

Two honest limits. The divergent section is an **exact cone** unless you supply
`theta_n` and `theta_e`; the thrust-optimised parabola needs wall angles that
exist only as a digitised chart, and this package will not ship numbers it cannot
verify. And **no thermal or fluid physics has run**, so the channel layout is
*shape only* — it carries no claim that the wall survives or that the coolant
fits through it.

## How it works

An `EngineSpec` goes in, solvers run in an order derived from what each one
needs and produces, and an `EngineState` comes out.

```mermaid
flowchart LR
    spec["<b>EngineSpec</b><br/>17 inputs<br/><i>validated at the boundary</i>"]
    chem["<b>chemistry.frozen</b><br/>γ · MW · T_c · c*<br/><i>from the CEA surrogate</i>"]
    noz["<b>nozzle.tier0_isentropic</b><br/>Isp · C_F · thrust · ṁ"]
    state["<b>EngineState</b><br/>15 outputs<br/><i>+ confidence + convergence</i>"]

    spec --> chem
    chem -- "γ, c*" --> noz
    noz --> state

    style spec fill:#e8f0fe,stroke:#4285f4
    style state fill:#e6f4ea,stroke:#34a853
```

Nothing above is wired by hand. Each solver declares `requires` and `provides`,
and the registry topologically sorts them — so adding a solver puts it in the
right place automatically, and a genuine physical feedback loop is *detected and
reported* rather than silently mis-ordered.

### Two ways to call it, both first-class

```mermaid
flowchart LR
    a["<b>api.evaluate(spec)</b><br/>direct call<br/>~30 µs"]
    b["<b>api.as_om_group(spec)</b><br/>an om.Group you embed<br/>in a larger model"]
    core(("Tier-0<br/>solver chain"))
    a --> core
    b --> core
```

If your wider project is built on OpenMDAO, `as_om_group()` is the better door:
the engine becomes a subsystem, and derivatives flow through your whole vehicle
model rather than the engine being an opaque box inside it.

## The idea behind the tiers

This is the part that makes it a *computational engineering model* rather than a
calculator, and it is worth understanding before judging the accuracy.

Expensive physics does not run inside the optimization loop — it never could, at
hours per evaluation. Instead, high-fidelity runs **calibrate correction factors**
that the fast, differentiable model carries.

```mermaid
flowchart TD
    T3["Tier 3 — 3D CFD<br/><i>hours · one-off</i>"]
    T2["Tier 2 — 2D conjugate heat transfer<br/><i>minutes</i>"]
    FIT["calibration fit<br/><i>multi-fidelity Kriging</i>"]
    T0["<b>Tier 0 / 1 — fast and differentiable</b><br/>runs inside the optimizer<br/>10⁴–10⁵ times"]
    OPT["optimizer"]

    T3 -- samples --> FIT
    T2 -- samples --> FIT
    FIT -- "η_c*, η_nozzle,<br/>Bartz ×, friction ×" --> T0
    T0 <--> OPT

    style T0 fill:#e6f4ea,stroke:#34a853
    style T3 stroke-dasharray: 5 5
    style T2 stroke-dasharray: 5 5
    style FIT stroke-dasharray: 5 5
```

Solid box exists today; dashed boxes are designed but not built. The four
correction factors are already read by the Tier-0 code and default to `1.0` —
an uncalibrated model saying so plainly, rather than pretending.

## Why the code looks unusual

Almost every design rule follows from one fact: **a gradient optimizer
deliberately evaluates impossible designs** in order to find where the
constraint boundaries are. So:

- **Solvers always return a finite number**, even for nonsense input. A crash
  inside a gradient run doesn't look like an error — it looks like a hang.
- **Solvers never clamp their inputs.** Clamping flattens the gradient, so the
  optimizer reports success at a design that is physically invalid. Silent, and
  worse than crashing.
- **Every differentiated path is smooth and complex-safe**, so derivatives come
  from complex-step at machine precision with no step-size tuning.
- **Invalid states are made inexpressible** rather than validated away. Channel
  geometry is a *fraction* of the available pitch, so it cannot demand more
  circumference than the engine has.

These are enforced mechanically, not by good intentions — `scripts/check_rules.py`
parses every module and fails the build on a violation, and it has its own test
suite because a gate nobody tests is a gate nobody can trust.

## Honesty requirements

These are load-bearing, not decoration:

- Every output carries `predicted`, `correlated`, or `screening_only`.
- Mass estimates are regressions with roughly ±30 % error. They ship with an
  uncertainty band, and two designs whose bands overlap are treated as
  **equivalent, not ranked** — ranking them would be reading noise as signal.
- **Combustion instability is not predicted anywhere in this module.** It is
  historically the leading cause of new engine failure, and a 1D model has
  nothing useful to say about it. The acoustic and chugging checks are
  `screening_only` rules of thumb for rejecting obviously bad designs.
- Results **do not transfer to pump-fed cycles**, where the cooling jacket and
  turbine are coupled in a way this module does not model.

## Documentation

| | |
|---|---|
| [`CLAUDE.md`](claude.md) | The full design directive — scope, rules R1–R10, fidelity model, honesty requirements |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Design decisions and the measurements that settled them |
| [PicoGK](https://github.com/leap71/PicoGK) | The geometry kernel this profile was shaped for. Apache-2.0, C#/.NET |

## Development

```bash
git clone https://github.com/Vishnu-Cyber-Blip/Engine-Lab.git
cd Engine-Lab
pip install -e ".[test,om,xr]"        # add ,cea only to refit the surrogates

python scripts/check_rules.py enginelab   # the R1–R10 gate; exit 0 = clean
python -m mypy                            # keeps py.typed honest
pytest                                    # 298 tests
python scripts/check_clean_install.py     # proves the no-extras promise
```

Contributions are welcome. The gate and the type check both run in CI, so a
change that breaks either will be caught before merge rather than after.

## Roadmap

1. ~~**NASA CEA + property surrogates**~~ — **done.** Chamber properties are
   computed rather than supplied, for LOX/RP-1 and N2O4/MMH.
2. **Reproduce a published engine** — now unblocked, and still the thing that
   would turn `predicted` into *validated*. Huzel & Huang's worked examples are
   the intended fixtures.
3. **Mass model** — §9's objective is minimum stage gross mass, which does not
   exist yet, so there is currently nothing to optimise.
4. **Tier-1 regenerative cooling** — Bartz plus a 1D marched jacket. This is what
   turns the channel geometry above from a shape into a prediction, and brings
   the chamber-pressure feedback loop with it.
5. **Flow separation and the Rao parabola** — the rest of the nozzle work.

## Licence

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Apache rather
than MIT for the explicit patent grant.
