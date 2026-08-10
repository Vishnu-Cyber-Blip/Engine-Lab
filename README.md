# enginelab

Multi-fidelity multidisciplinary design optimization (MDO) module for **pressure-fed
liquid rocket engines**: chamber, injector, nozzle, cooling channels, feed lines, engine
mass and structures, at a steady-state design point.

The long-term deliverable is a **Computational Engineering Model** — a fast,
differentiable, queryable surrogate of engine behaviour, calibrated against
higher-fidelity physics — importable by one or more vehicle-level projects.

`CLAUDE.md` is the authoritative design directive. Rules R1–R10 there are MUST-level;
violating one is a defect, not a style choice.

## Install

```bash
pip install enginelab              # base: runs Tier 0, no compiler needed
pip install enginelab[om]          # + OpenMDAO, for as_om_group()
pip install enginelab[cea]         # + rocketcea (REQUIRES a Fortran compiler)
pip install enginelab[props]       # + CoolProp, cantera, thermo, fluids
pip install enginelab[all]
```

The base install deliberately pulls only pure-Python or universally-wheeled packages.
`pip install enginelab` with no extras must run a Tier-0 evaluation end to end on a
clean machine with no compiler — that is a test, not an aspiration.

## Use

```python
from enginelab import api

result = api.evaluate(spec, fidelity=0)
group  = api.as_om_group(spec_template)   # requires enginelab[om]
```

Integration is by **direct Python import in the same environment**. Never REST, CLI-plus-files,
or subprocess: serialising through JSON destroys gradient propagation across the boundary.

## Why the code looks the way it does

A gradient optimizer deliberately evaluates physically absurd designs in order to locate
constraint boundaries. Almost every rule follows from that one fact:

- Solvers **always return a finite number**, even for nonsense input. A crash inside a
  gradient run does not look like an error, it looks like a hang.
- Solvers **never clamp** their inputs. Clamping zeroes the gradient, so the optimizer
  reports success at a physically invalid design — silent, and worse than a crash.
- Differentiated code is **C1 continuous and complex-safe**, so derivatives come from
  complex-step at machine precision with no step-size tuning.

## Honesty requirements

These are load-bearing, not decoration:

- Every output carries a confidence label: `predicted`, `correlated`, or `screening_only`.
- Mass estimates are regressions carrying roughly ±30% error. They ship with an
  uncertainty band, and designs whose bands overlap are treated as equivalent, not ranked.
- **Combustion instability is not predicted anywhere in this module.** The acoustic and
  chugging checks are `screening_only` rules of thumb for rejecting obviously bad designs.

## Development

```bash
python scripts/check_rules.py enginelab   # the R1-R10 gate; exit 0 = clean
pytest                                    # includes the gate's own tests
```

`scripts/check_rules.py` is a gate, not a linter suggestion, and it has its own test
suite. A checker nobody tests is a checker nobody can trust.

`docs/DECISIONS.md` records the design decisions that were expensive to derive, with
the measurements that settled them.

## Status

Early. The framework is built and verified; most of the physics is not.

- **Working:** Tier-0 nozzle and chemistry, the C1 primitive library, the solver
  protocol, the OpenMDAO bridge, and the packaging.
- **Live design variables: 3 of 12** — `p_c`, `area_throat`, `eps`. The other nine
  carry correct bounds and scaling but nothing consumes them until the cooling,
  feed, structures and mass models exist.
- **Constraints: 1 of 11** — `thrust_residual`, for `F = F_target`.
- **Not validated against any published engine.** Gas properties are caller-supplied
  rather than computed, so the Tier-0 slice exercises the plumbing, not the physics.
  The first regression gate arrives with CEA.

## Licence

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). The patent grant
in Apache-2.0 is the reason for choosing it over MIT.
