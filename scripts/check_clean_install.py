#!/usr/bin/env python3
"""Verify the no-extras acceptance criterion in a genuinely clean environment.

CLAUDE.md section 7: ``pip install enginelab`` with no extras and no compiler must
run a Tier-0 evaluation end to end. The in-process tests in
``tests/test_packaging.py`` approximate this by blocking imports, which is fast
enough for the normal suite but proves less: it cannot catch a dependency that is
declared in ``pyproject.toml`` yet only ever satisfied by something already
present in the development environment.

This builds a wheel, installs it into a fresh virtualenv, and runs from a
directory outside the repository so nothing resolves by accident.

    python scripts/check_clean_install.py

Exit code 0 = clean. Takes a minute or two; not part of ``pytest``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: Must NOT be present after a bare install. Each is behind an extra, and every
#: one of them is either a compiled wheel or needs a toolchain.
FORBIDDEN = [
    "openmdao",
    "rocketcea",
    "CoolProp",
    "cantera",
    "thermo",
    "fluids",
    "smt",
    "SALib",
    "diskcache",
    "xarray",
]

PROBE = '''
import importlib.util, json, sys

leaked = []
for name in {forbidden!r}:
    if importlib.util.find_spec(name) is not None:
        leaked.append(name)

from enginelab import api
from enginelab.core.schema import (
    ChannelSpec, EngineSpec, GeometrySpec, PropellantSpec,
)

# `gas` is deliberately UNSET, so chamber properties come from the committed CEA
# surrogate. That is the guarantee under test: no rocketcea, no Fortran compiler,
# and the properties are still CEA-derived rather than hand-typed. Supplying an
# override here would have made this pass without ever loading the fit -- which
# it previously did, and the `predicted` it printed was the nozzle's label, not
# chemistry's.
spec = EngineSpec(
    thrust_target=25_000.0, p_c=2.0e6, area_throat=6.6708e-3,
    mr_ratio=0.85, dp_inj_frac=0.2, p_ambient=0.0,
    propellant=PropellantSpec(fuel="RP-1", oxidiser="LOX", mr_stoich=3.403149),
    geometry=GeometrySpec(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0),
    channels=ChannelSpec(n_channels=112.0, w_frac=0.5, ar_ch=3.0, t_w=1.0e-3),
)
result = api.evaluate(spec, fidelity=0)

# as_om_group must fail cleanly, naming the extra, rather than crashing obscurely.
try:
    api.as_om_group(spec)
    om_error = "NO ERROR RAISED"
except Exception as exc:
    om_error = type(exc).__name__ + ": " + str(exc).replace("\\n", " ")

print("RESULT" + json.dumps({{
    "leaked": leaked,
    "isp": float(result.get("isp")),
    "thrust": float(result.get("thrust")),
    "converged": result.converged,
    "confidence": result.confidence_of("gamma"),
    "gas_source": result.meta["gamma"].source,
    "om_error": om_error,
    "cwd_outside_repo": str(sys.path[0]),
}}))
'''


def run(*args: str, **kwargs) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, check=True, capture_output=True, text=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        # Swallowing this output would turn a clear failure into a mystery.
        print(f"\ncommand failed: {' '.join(args)}\n--- stdout ---\n{exc.stdout}"
              f"\n--- stderr ---\n{exc.stderr}", file=sys.stderr)
        raise


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        venv = root / "venv"
        elsewhere = root / "elsewhere"
        elsewhere.mkdir()

        print("creating a clean virtualenv ...")
        run(sys.executable, "-m", "venv", str(venv))
        python = venv / ("Scripts" if sys.platform == "win32" else "bin") / "python"

        print(f"installing {REPO.name} with NO extras ...")
        run(str(python), "-m", "pip", "install", "--quiet", str(REPO))

        probe = elsewhere / "probe.py"
        probe.write_text(PROBE.format(forbidden=FORBIDDEN), encoding="utf-8")

        print("running a Tier-0 evaluation from outside the repository ...")
        completed = run(str(python), str(probe), cwd=str(elsewhere))

        line = next(
            line for line in completed.stdout.splitlines() if line.startswith("RESULT")
        )
        data = json.loads(line[len("RESULT") :])

    print()
    ok = True

    if data["leaked"]:
        print(f"  FAIL  optional packages present after a bare install: {data['leaked']}")
        ok = False
    else:
        print("  ok    no optional dependency leaked into the base install")

    if data["converged"] and data["isp"] > 0:
        print(
            f"  ok    Tier-0 evaluation ran: Isp = {data['isp']:.2f} s, "
            f"thrust = {data['thrust']:.0f} N, chamber properties = {data['confidence']}"
        )
    else:
        print("  FAIL  Tier-0 evaluation did not produce a converged result")
        ok = False

    if data["confidence"] == "predicted" and "CEA surrogate" in data["gas_source"]:
        print("  ok    chamber properties came from the committed CEA surrogate,")
        print(f"        with no rocketcea and no Fortran compiler: {data['gas_source']}")
    else:
        print(
            f"  FAIL  chamber properties were '{data['confidence']}' from "
            f"{data['gas_source']!r}; the fitted surrogate was not exercised"
        )
        ok = False

    if "MissingExtraError" in data["om_error"] and "enginelab[om]" in data["om_error"]:
        print("  ok    as_om_group() failed cleanly and named the [om] extra")
    else:
        print(f"  FAIL  as_om_group() error was unhelpful: {data['om_error']}")
        ok = False

    print()
    print("clean-install check: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
