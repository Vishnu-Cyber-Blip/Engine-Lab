#!/usr/bin/env python3
"""
Enforces the MUST-level rules in CLAUDE.md.

Prose in a context file raises compliance; it does not guarantee it.
This script is the actual enforcement mechanism. Wire it into pre-commit and CI.

Usage:
    python scripts/check_rules.py [package_root]

Exit code 0 = clean, 1 = violations found.

Exemptions: append a comment `# R<n>-EXEMPT: <reason>` to the offending line.
An exemption without a reason is itself a violation.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Rule configuration
# --------------------------------------------------------------------------

# Directories whose code is evaluated inside the optimizer loop.
DIFFERENTIATED = ("physics", "coupling", "calibration", "manufacturing")

# R4: compiled, real-valued libraries that complex-step cannot traverse.
BANNED_IMPORTS_IN_PHYSICS = {"CoolProp", "cantera", "rocketcea", "thermo"}

# R3: non-differentiable or branching calls.
BANNED_CALLS = {
    "abs": "R3",
    "max": "R3",
    "min": "R3",
    "round": "R3",
    "int": "R3",
    "np.abs": "R3",
    "np.clip": "R2",
    "np.maximum": "R3",
    "np.minimum": "R3",
    "np.where": "R3",
    "np.interp": "R3",
    "numpy.abs": "R3",
    "numpy.clip": "R2",
    "numpy.where": "R3",
    "numpy.interp": "R3",
}

# R1: control flow that escapes into the optimizer.
BANNED_STATEMENTS = {ast.Raise: "R1", ast.Assert: "R1"}

# R10: one-way import direction. layer -> layers it may import from.
IMPORT_ORDER = ["core", "props", "physics", "manufacturing",
                "coupling", "optimize", "calibration", "runtime", "api"]
ALLOWED_UPSTREAM = {
    "core": set(),
    "props": {"core"},
    "physics": {"core"},  # plus props.surrogate only, handled specially
    "manufacturing": {"core"},
    "coupling": {"core", "props", "physics", "manufacturing"},
    "calibration": {"core"},
    "optimize": {"core", "coupling", "calibration"},
    "runtime": {"core"},
}


class Violation:
    def __init__(self, path: Path, line: int, rule: str, message: str):
        self.path, self.line, self.rule, self.message = path, line, rule, message

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def dotted_name(node: ast.AST) -> str:
    """Reconstruct a dotted call target, e.g. np.clip."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted_name(node.value)}.{node.attr}"
    return ""


def layer_of(path: Path, root: Path) -> str | None:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return None
    return rel.parts[0] if len(rel.parts) > 1 else None


def is_exempt(source_lines: list[str], lineno: int, rule: str) -> bool:
    if lineno > len(source_lines):
        return False
    line = source_lines[lineno - 1]
    marker = f"# {rule}-EXEMPT:"
    if marker not in line:
        return False
    reason = line.split(marker, 1)[1].strip()
    return bool(reason)


def check_file(path: Path, root: Path) -> list[Violation]:
    layer = layer_of(path, root)
    if layer is None:
        return []

    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [Violation(path, exc.lineno or 0, "SYNTAX", str(exc))]

    out: list[Violation] = []
    differentiated = layer in DIFFERENTIATED

    for node in ast.walk(tree):

        # ---- imports -------------------------------------------------
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                mods = [node.module or ""]

            pkg = root.name
            for mod in mods:
                parts = mod.split(".")
                # strip the package prefix: enginelab.optimize.doe -> optimize.doe
                if parts and parts[0] == pkg:
                    parts = parts[1:]
                    mod = ".".join(parts)
                head = parts[0] if parts else ""

                # R4
                if layer == "physics" and head in BANNED_IMPORTS_IN_PHYSICS:
                    if not is_exempt(lines, node.lineno, "R4"):
                        out.append(Violation(
                            path, node.lineno, "R4",
                            f"physics/ must not import {head}; "
                            "use props.surrogate (fitted, complex-safe)"))

                # R10 import direction
                if head in ALLOWED_UPSTREAM and head != layer:
                    allowed = ALLOWED_UPSTREAM.get(layer, set())
                    special_ok = (layer == "physics" and mod.startswith("props.surrogate"))
                    if head not in allowed and not special_ok:
                        if not is_exempt(lines, node.lineno, "R10"):
                            out.append(Violation(
                                path, node.lineno, "R10",
                                f"{layer}/ must not import {head}/ "
                                "(one-way import direction)"))

        # ---- banned statements (R1) ----------------------------------
        if differentiated:
            for stmt_type, rule in BANNED_STATEMENTS.items():
                if isinstance(node, stmt_type):
                    if not is_exempt(lines, node.lineno, rule):
                        kind = stmt_type.__name__.lower()
                        out.append(Violation(
                            path, node.lineno, rule,
                            f"`{kind}` must not escape into the optimizer; "
                            "return converged=False with a finite fallback"))

        # ---- banned calls (R2, R3) -----------------------------------
        if differentiated and isinstance(node, ast.Call):
            name = dotted_name(node.func)
            if name in BANNED_CALLS:
                rule = BANNED_CALLS[name]
                if not is_exempt(lines, node.lineno, rule):
                    out.append(Violation(
                        path, node.lineno, rule,
                        f"`{name}()` is not C1 continuous; "
                        "use the smooth replacement in CLAUDE.md section 3"))

            # R5: finite differences in production components
            for kw in node.keywords:
                if kw.arg == "method" and isinstance(kw.value, ast.Constant):
                    if kw.value.value == "fd":
                        if not is_exempt(lines, node.lineno, "R5"):
                            out.append(Violation(
                                path, node.lineno, "R5",
                                "method='fd' is for check_partials only; "
                                "use method='cs'"))

        # ---- R3: branching on floats ---------------------------------
        if differentiated and isinstance(node, ast.Compare):
            ops = {type(o) for o in node.ops}
            if ops & {ast.Lt, ast.LtE, ast.Gt, ast.GtE}:
                parent_line = getattr(node, "lineno", 0)
                if not is_exempt(lines, parent_line, "R3"):
                    out.append(Violation(
                        path, parent_line, "R3",
                        "numeric comparison creates a branch; "
                        "use a sigmoid blend or an exemption comment"))

    return out


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "enginelab").resolve()
    if not root.exists():
        print(f"package root not found: {root}")
        return 1

    violations: list[Violation] = []
    for path in sorted(root.rglob("*.py")):
        if "test" in path.parts or path.name.startswith("test_"):
            continue
        violations.extend(check_file(path, root))

    if not violations:
        print("CLAUDE.md rule check: clean")
        return 0

    by_rule: dict[str, int] = {}
    for v in violations:
        print(v)
        by_rule[v.rule] = by_rule.get(v.rule, 0) + 1

    print(f"\n{len(violations)} violation(s): "
          + ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items())))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
