"""Tests for the CLAUDE.md rule checker.

The checker is a gate, not a linter suggestion, so it needs to be at least as
trustworthy as the code it rejects. Every defect fixed in the rewrite has a test
here so it stays fixed.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import check_rules
from check_rules import ModuleFlag, Violation, run

PKG = "enginelab"


def build(tmp_path: Path, files: dict[str, str]) -> Path:
    """Materialise a fake package and return its root."""
    root = tmp_path / PKG
    for rel, source in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source).lstrip(), encoding="utf-8")
    return root


def check(tmp_path: Path, files: dict[str, str]) -> list[Violation]:
    violations, _ = run(build(tmp_path, files))
    return violations


def rules(violations: list[Violation]) -> list[str]:
    return sorted(v.rule for v in violations)


def flags(tmp_path: Path, files: dict[str, str]) -> dict[str, ModuleFlag]:
    root = build(tmp_path, files)
    _, module_flags = run(root)
    return {f.path.relative_to(root).as_posix(): f for f in module_flags}


# ---------------------------------------------------------------------------
# R4 -- heavy real-valued libraries
# ---------------------------------------------------------------------------


def test_r4_blocks_coolprop_in_physics(tmp_path):
    v = check(tmp_path, {"physics/cool.py": "import CoolProp\n"})
    assert rules(v) == ["R4"]


def test_r4_catches_from_import_form(tmp_path):
    v = check(tmp_path, {"physics/cool.py": "from CoolProp.CoolProp import PropsSI\n"})
    assert rules(v) == ["R4"]


def test_r4_allows_offline_module_that_opts_out(tmp_path):
    """calibration/fit.py runs offline and may legitimately touch heavy libraries.

    This is the case neither the prose nor the directory-based checker could
    express: same directory as factors.py, opposite rules.
    """
    v = check(
        tmp_path,
        {
            "calibration/fit.py": """
                __DIFFERENTIATED__ = False
                import cantera
                from CoolProp.CoolProp import PropsSI
            """
        },
    )
    assert v == []


def test_r4_still_applies_to_in_loop_sibling(tmp_path):
    v = check(tmp_path, {"calibration/factors.py": "import cantera\n"})
    assert rules(v) == ["R4"]


def test_r4_applies_to_root_facade(tmp_path):
    """api.py used to be skipped entirely -- layer_of returned None for it."""
    v = check(tmp_path, {"api.py": "import CoolProp\n"})
    assert rules(v) == ["R4"]


# ---------------------------------------------------------------------------
# R10 -- one-way import direction
# ---------------------------------------------------------------------------


def test_r10_physics_may_import_props_surrogate_only(tmp_path):
    ok = check(tmp_path, {"physics/n.py": f"from {PKG}.props.surrogate import cp\n"})
    assert ok == []
    bad = check(tmp_path, {"physics/n.py": f"from {PKG}.props.coolprop_ import raw\n"})
    assert rules(bad) == ["R10"]


def test_r10_validation_may_import_what_it_validates(tmp_path):
    """validation/ was absent from ALLOWED_UPSTREAM, so section 5's own file map
    was unimplementable: invariants.py could not import core or physics."""
    v = check(
        tmp_path,
        {
            "validation/invariants.py": f"""
                from {PKG}.core.units import ureg
                from {PKG}.physics.nozzle import tier0
                from {PKG}.coupling.groups import build
            """
        },
    )
    assert v == []


def test_r10_root_facade_may_import_everything(tmp_path):
    v = check(
        tmp_path,
        {
            "api.py": f"""
                from {PKG}.core.schema import EngineSpec
                from {PKG}.physics.nozzle import tier0
                from {PKG}.optimize.problem import build
            """
        },
    )
    assert v == []


def test_r10_optimize_may_not_reach_past_coupling(tmp_path):
    v = check(tmp_path, {"optimize/o.py": f"from {PKG}.physics.nozzle import t\n"})
    assert rules(v) == ["R10"]


def test_r10_honours_relative_import_level(tmp_path):
    """`level` was ignored entirely, so relative imports resolved by accident."""
    v = check(tmp_path, {"physics/nozzle/n.py": "from ...props.coolprop_ import raw\n"})
    assert rules(v) == ["R10"]


# ---------------------------------------------------------------------------
# R2/R3 -- name resolution, not string matching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, expected",
    [
        ("import numpy as np\nx = np.clip(a, 0, 1)\n", "R2"),
        ("import numpy as onp\nx = onp.clip(a, 0, 1)\n", "R2"),
        ("import numpy\nx = numpy.clip(a, 0, 1)\n", "R2"),
        ("from numpy import clip\nx = clip(a, 0, 1)\n", "R2"),
        ("from numpy import clip as c\nx = c(a, 0, 1)\n", "R2"),
        ("import numpy as np\nx = np.maximum(a, 0)\n", "R3"),
        ("import numpy\nx = numpy.maximum(a, 0)\n", "R3"),
        ("import numpy\nx = numpy.minimum(a, 0)\n", "R3"),
        ("from numpy import maximum as mx\nx = mx(a, 0)\n", "R3"),
        ("x = abs(a)\n", "R3"),
        ("x = max(a, 0)\n", "R3"),
        ("x = round(a)\n", "R3"),
        ("x = int(a)\n", "R3"),
    ],
)
def test_banned_calls_are_caught_through_any_spelling(tmp_path, source, expected):
    """A flat list of spellings leaks; a resolved qualified name does not."""
    v = check(tmp_path, {"physics/p.py": source})
    assert rules(v) == [expected], f"{source!r} produced {v}"


def test_floor_division_is_caught(tmp_path):
    """`//` is a BinOp operator, never a Call, so BANNED_CALLS can never reach it."""
    v = check(tmp_path, {"physics/p.py": "def f(x):\n    return x // 2\n"})
    assert rules(v) == ["R3"]


def test_augmented_floor_division_is_caught(tmp_path):
    v = check(tmp_path, {"physics/p.py": "def f(x):\n    x //= 2\n    return x\n"})
    assert rules(v) == ["R3"]


def test_star_import_is_rejected_in_differentiated_code(tmp_path):
    """A star import makes call targets unresolvable, so it defeats the checker."""
    v = check(tmp_path, {"physics/p.py": "from numpy import *\n"})
    assert rules(v) == ["R3"]


def test_shadowing_a_builtin_resolves_to_the_import(tmp_path):
    v = check(tmp_path, {"physics/p.py": "from numpy import abs\nx = abs(a)\n"})
    assert rules(v) == ["R3"]


# ---------------------------------------------------------------------------
# R3 -- comparison narrowing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "len(stations) > 0",
        "arr.shape[0] > 3",
        "arr.size > 0",
        "arr.ndim > 1",
        "n > 2",  # bound by `for n in range(...)` below
    ],
)
def test_integral_comparisons_are_not_branches(tmp_path, expr):
    v = check(
        tmp_path,
        {
            "physics/p.py": f"""
                def f(arr, stations):
                    for n in range(10):
                        if {expr}:
                            pass
            """
        },
    )
    assert v == [], f"{expr!r} should not be flagged: {v}"


@pytest.mark.parametrize(
    "expr",
    ["x > 0", "x < tol", "p_c >= 1e5", "t_w <= limit", "x > len(stations)"],
)
def test_float_comparisons_are_still_branches(tmp_path, expr):
    v = check(
        tmp_path,
        {
            "physics/p.py": f"""
                def f(x, tol, p_c, t_w, limit, stations):
                    if {expr}:
                        pass
            """
        },
    )
    assert rules(v) == ["R3"], f"{expr!r} should be flagged"


def test_equality_and_identity_are_not_flagged(tmp_path):
    v = check(
        tmp_path,
        {
            "physics/p.py": """
                def f(x, mode):
                    if x is None:
                        pass
                    if mode == "frozen":
                        pass
                    if mode != "equilibrium":
                        pass
            """
        },
    )
    assert v == []


# ---------------------------------------------------------------------------
# R1 / R5
# ---------------------------------------------------------------------------


def test_raise_and_assert_are_blocked(tmp_path):
    v = check(
        tmp_path,
        {
            "physics/p.py": """
                def f(x):
                    assert x is not None
                    raise ValueError("boom")
            """
        },
    )
    assert rules(v) == ["R1", "R1"]


def test_raise_is_allowed_in_the_non_differentiated_facade(tmp_path):
    """api.py is the facade, not a solver path; a clear error there is correct."""
    v = check(
        tmp_path,
        {
            "api.py": """
                def as_om_group(spec):
                    raise ImportError("install enginelab[om]")
            """
        },
    )
    assert v == []


def test_method_fd_is_blocked(tmp_path):
    v = check(
        tmp_path,
        {"coupling/c.py": "def f(self):\n    self.declare_partials('*', '*', method='fd')\n"},
    )
    assert rules(v) == ["R5"]


def test_method_cs_is_fine(tmp_path):
    v = check(
        tmp_path,
        {"coupling/c.py": "def f(self):\n    self.declare_partials('*', '*', method='cs')\n"},
    )
    assert v == []


# ---------------------------------------------------------------------------
# Exemptions
# ---------------------------------------------------------------------------


def test_exemption_with_reason_is_honoured(tmp_path):
    v = check(
        tmp_path,
        {
            "physics/p.py": """
                def f(res, tol):
                    if res > tol:  # R3-EXEMPT: convergence check on a tolerance
                        pass
            """
        },
    )
    assert v == []


def test_bare_exemption_marker_without_reason_still_fails(tmp_path):
    v = check(
        tmp_path,
        {
            "physics/p.py": """
                def f(res, tol):
                    if res > tol:  # R3-EXEMPT:
                        pass
            """
        },
    )
    assert rules(v) == ["R3"]


def test_exemption_on_a_continuation_line_is_honoured(tmp_path):
    """Previously only node.lineno was scanned, so a wrapped comparison whose
    marker sat on the continuation line was still reported."""
    v = check(
        tmp_path,
        {
            "physics/p.py": """
                def f(x):
                    if (x
                            > 0):  # R3-EXEMPT: reviewed, outside the gradient path
                        pass
            """
        },
    )
    assert v == []


def test_exemption_for_one_rule_does_not_excuse_another(tmp_path):
    v = check(
        tmp_path,
        {"physics/p.py": "import numpy as np\nx = np.clip(a, 0, 1)  # R3-EXEMPT: wrong rule\n"},
    )
    assert rules(v) == ["R2"]


# ---------------------------------------------------------------------------
# __DIFFERENTIATED__
# ---------------------------------------------------------------------------


def test_default_is_true_for_in_loop_layers(tmp_path):
    got = flags(tmp_path, {"physics/p.py": "x = 1\n", "manufacturing/m.py": "x = 1\n"})
    assert got["physics/p.py"].differentiated is True
    assert got["manufacturing/m.py"].differentiated is True
    assert got["physics/p.py"].explicit is False


def test_default_is_false_elsewhere(tmp_path):
    got = flags(tmp_path, {"optimize/o.py": "x = 1\n", "runtime/r.py": "x = 1\n"})
    assert got["optimize/o.py"].differentiated is False
    assert got["runtime/r.py"].differentiated is False


def test_manufacturing_is_differentiated(tmp_path):
    """Its constraints are evaluated inside the optimizer loop, so R3 applies."""
    v = check(tmp_path, {"manufacturing/lpbf.py": "def f(w):\n    return max(w, 4e-4)\n"})
    assert rules(v) == ["R3"]


def test_opt_out_is_reported_even_on_a_clean_run(tmp_path, capsys):
    """A silent opt-out would turn the flag into a bypass."""
    root = build(tmp_path, {"calibration/fit.py": "__DIFFERENTIATED__ = False\nimport smt\n"})
    _, module_flags = run(root)
    opted_out = [f for f in module_flags if f.opted_out]
    assert [f.path.name for f in opted_out] == ["fit.py"]


def test_explicit_opt_in_outside_default_layers(tmp_path):
    v = check(
        tmp_path,
        {"core/helper.py": "__DIFFERENTIATED__ = True\n\ndef f(x):\n    return abs(x)\n"},
    )
    assert rules(v) == ["R3"]


def test_non_constant_flag_is_a_violation(tmp_path):
    v = check(tmp_path, {"physics/p.py": "import os\n__DIFFERENTIATED__ = bool(os.environ)\n"})
    assert "FLAG" in rules(v)


# ---------------------------------------------------------------------------
# MUST_BE_DIFFERENTIATED
# ---------------------------------------------------------------------------


def test_core_smooth_must_declare_the_flag(tmp_path):
    """core/ defaults to False, which would leave the single most
    differentiation-critical file in the repository outside the gate."""
    v = check(tmp_path, {"core/smooth.py": "def f(x):\n    return x\n"})
    assert rules(v) == ["FLAG"]


def test_core_smooth_may_not_opt_out(tmp_path):
    v = check(tmp_path, {"core/smooth.py": "__DIFFERENTIATED__ = False\n"})
    assert rules(v) == ["FLAG"]


def test_core_smooth_with_the_flag_passes(tmp_path):
    v = check(
        tmp_path,
        {
            "core/smooth.py": """
                __DIFFERENTIATED__ = True

                import numpy as np

                def smooth_abs(x, eps=1e-8):
                    return np.sqrt(x * x + eps * eps)
            """
        },
    )
    assert v == []


def test_core_smooth_is_actually_checked_once_flagged(tmp_path):
    v = check(
        tmp_path,
        {"core/smooth.py": "__DIFFERENTIATED__ = True\n\ndef f(x):\n    return abs(x)\n"},
    )
    assert rules(v) == ["R3"]


def test_guard_list_names_a_real_file(tmp_path):
    assert "core/smooth.py" in check_rules.MUST_BE_DIFFERENTIATED


# ---------------------------------------------------------------------------
# Housekeeping
# ---------------------------------------------------------------------------


def test_syntax_error_is_reported_not_raised(tmp_path):
    v = check(tmp_path, {"physics/p.py": "def f(:\n"})
    assert rules(v) == ["SYNTAX"]


def test_clean_package_produces_no_violations(tmp_path):
    v = check(
        tmp_path,
        {
            "__init__.py": "",
            "api.py": f"from {PKG}.core.schema import EngineSpec\n",
            "core/units.py": "import pint\n\nureg = pint.get_application_registry()\n",
            "physics/nozzle/tier0.py": f"""
                import numpy as np
                from {PKG}.core.smooth import smooth_max
                from {PKG}.props.surrogate import gamma_of

                def solve(spec, state):
                    eps = np.asarray(state.eps)
                    return smooth_max(eps, 1.0)
            """,
        },
    )
    assert v == []
