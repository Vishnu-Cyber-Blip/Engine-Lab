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
| **What works** | Tier-0 nozzle and combustion at a design point, the differentiable core, the OpenMDAO bridge, packaging |
| **Design variables that do anything** | **3 of 12** — `p_c`, `area_throat`, `eps` |
| **Constraints implemented** | **1 of 11** — thrust matching |
| **Validated against a published engine** | **No. Not once.** |
| **Tests** | 236 passing, CI green on Python 3.11–3.13 |

The gas properties (γ, molar mass, c\*) are **supplied by you**, not computed, so
every result is only as good as the numbers you hand it. That is why the model
labels them `correlated` rather than `predicted`. The first genuine validation
arrives when NASA CEA is wired in.

There is also no flow-separation model yet, so an overexpanded nozzle at sea
level will report a large *negative* thrust. That is the correct answer to the
question ideal rocket theory was asked, and the wrong answer about a real engine,
which would have separated first. **The model tells you exactly what it models.**

---

## Install

```bash
pip install enginelab
```

The base install is deliberately light — pure-Python and universally-wheeled
packages only. **No compiler required.** Heavier tools are optional:

```bash
pip install enginelab[om]      # OpenMDAO, for embedding in a larger MDO model
pip install enginelab[cea]     # NASA CEA (needs a Fortran compiler)
pip install enginelab[props]   # CoolProp, cantera, thermo, fluids
pip install enginelab[all]     # everything
```

Splitting them up is not tidiness. `rocketcea` needs `gfortran` at install time
and fails on a clean machine, so bundling it would make the package
uninstallable for anyone who only wanted a quick performance estimate. There is a
test that builds a wheel, installs it bare in a throwaway virtualenv with no
compiler, and runs a full evaluation — so the promise stays true.

## Quick start

```python
from enginelab import api
from enginelab.core.schema import (
    EngineSpec, PropellantSpec, GasProperties, GeometrySpec, ChannelSpec,
)

spec = EngineSpec(
    thrust_target=25_000.0,     # N
    p_c=2.0e6,                  # chamber pressure, Pa
    area_throat=6.6708e-3,      # m^2
    mr_ratio=0.85,              # mixture ratio, as a fraction of stoichiometric
    dp_inj_frac=0.20,           # injector pressure drop / p_c
    p_ambient=0.0,              # vacuum
    propellant=PropellantSpec(
        fuel="RP-1", oxidiser="LOX", mr_stoich=3.4,
        gas=GasProperties(
            gamma=1.21, mw=0.0234, t_c=3500.0, c_star_ideal=1800.0,
            source="hand-supplied, not from CEA",
        ),
    ),
    geometry=GeometrySpec(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0),
    channels=ChannelSpec(n_channels=112.0, w_frac=0.5, ar_ch=3.0, t_w=1.0e-3),
)

result = api.evaluate(spec, fidelity=0)

print(result.get("isp"))              # 343.93
print(result.confidence_of("isp"))    # 'predicted'
print(result.converged)               # True
```

### What comes back

One call computes **all 15 outputs at that one design point**, and every one of
them carries its unit, where it came from, and how much to trust it:

| quantity | value | unit | confidence |
|---|---|---|---|
| `isp`, `isp_vac` | 343.93 | s | `predicted` |
| `c_f` | 1.874 | – | `predicted` |
| `mach_exit` | 4.297 | – | `predicted` |
| `p_exit` | 4014 | Pa | `predicted` |
| `mdot` | 7.41 | kg/s | `predicted` |
| `thrust` | 24 999 | N | `predicted` |
| `area_exit`, `diameter_exit` | 0.267 / 0.583 | m², m | `predicted` |
| `gamma`, `mw`, `t_c`, `r_specific`, `c_star` | — | — | `correlated` ← *you supplied these* |

Plus `converged`, `residual` and `fallback_source`, so a failed solve is
something you can detect rather than something you discover later.

## How it works

An `EngineSpec` goes in, solvers run in an order derived from what each one
needs and produces, and an `EngineState` comes out.

```mermaid
flowchart LR
    spec["<b>EngineSpec</b><br/>22 inputs<br/><i>validated at the boundary</i>"]
    chem["<b>chemistry.frozen</b><br/>γ · MW · T_c · c*"]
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

## Development

```bash
git clone https://github.com/Vishnu-Cyber-Blip/Engine-Lab.git
cd Engine-Lab
pip install -e ".[test,om,xr]"

python scripts/check_rules.py enginelab   # the R1–R10 gate; exit 0 = clean
python -m mypy                            # keeps py.typed honest
pytest                                    # 236 tests
python scripts/check_clean_install.py     # proves the no-extras promise
```

Contributions are welcome. The gate and the type check both run in CI, so a
change that breaks either will be caught before merge rather than after.

## Roadmap

1. **NASA CEA + property surrogates** — computed gas properties, and the first
   validation against a published engine.
2. **Mass model** — §9's objective is minimum stage gross mass, which does not
   exist yet, so there is currently nothing to optimise.
3. **Tier-1 regenerative cooling** — brings the chamber-pressure feedback loop,
   and with it most of the nine currently inert design variables.

## Licence

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Apache rather
than MIT for the explicit patent grant.
