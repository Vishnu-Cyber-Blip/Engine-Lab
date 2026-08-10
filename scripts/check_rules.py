#!/usr/bin/env python3
"""
Enforces the MUST-level rules in CLAUDE.md.

Prose in a context file raises compliance; it does not guarantee it.
This script is the actual enforcement mechanism. Wire it into pre-commit and CI.

Usage:
    python scripts/check_rules.py [package_root]

Exit code 0 = clean, 1 = violations found.

Exemptions: append a comment `# R<n>-EXEMPT: <reason>` to the offending line.
An exemption without a reason is itself a violation. For a construct spanning
several lines, the marker may sit on any line of that construct.

Which rules apply to a module is decided by a module-level flag, not by its
directory:

    __DIFFERENTIATED__ = False      # module runs offline, outside the optimizer

Absent, it defaults to True for physics/, coupling/, calibration/ and
manufacturing/ and False elsewhere, so the safe case is what you get by saying
nothing. Every module that opts out is listed in the report even on a clean run:
an opt-out is a reviewable decision, never a silent one.

This matters because "differentiated" does not partition by directory.
calibration/factors.py is evaluated in-loop; calibration/fit.py runs offline
against high-fidelity samples and legitimately touches heavy libraries. Same
directory, opposite rules.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Rule configuration
# ---------------------------------------------------------------------------

#: Sentinel layer for modules sitting directly in the package root (api.py,
#: cli.py, __init__.py). Non-differentiated, subject to R4, exempt from R10 --
#: the public facade is allowed to import everything beneath it.
ROOT_LAYER = "<root>"

#: Layers whose modules run inside the optimizer loop unless they say otherwise.
DEFAULT_DIFFERENTIATED = frozenset(
    {"physics", "coupling", "calibration", "manufacturing"}
)

#: Modules outside DEFAULT_DIFFERENTIATED that are differentiation-critical
#: regardless of where they live. A missing or False __DIFFERENTIATED__ on one
#: of these fails the build, so the opt-out mechanism can never be used to
#: exempt the very code every solver is built on. Paths are relative to the
#: package root, posix-style.
MUST_BE_DIFFERENTIATED = frozenset({"core/smooth.py"})

#: R4: compiled, real-valued libraries that complex-step cannot traverse. They
#: are also discontinuous at phase boundaries and slow per call.
BANNED_IMPORTS = frozenset({"CoolProp", "cantera", "rocketcea", "thermo"})

#: R2/R3: non-differentiable or branching calls, keyed by *resolved* qualified
#: name. Resolution happens through a per-file binding table, so `np.clip`,
#: `onp.clip`, `numpy.clip` and `from numpy import clip` all land on the same
#: key. A flat list of spellings leaks; a resolved name does not.
BANNED_CALLS = {
    # -- CLAUDE.md section 4, verbatim ------------------------------------
    "builtins.abs": "R3",
    "builtins.max": "R3",
    "builtins.min": "R3",
    "builtins.round": "R3",
    "builtins.int": "R3",
    "numpy.abs": "R3",
    "numpy.clip": "R2",
    "numpy.maximum": "R3",
    "numpy.minimum": "R3",
    "numpy.where": "R3",
    "numpy.interp": "R3",
    # -- additions beyond section 4's literal list -------------------------
    # Same defect, different spelling. Name resolution makes these free to
    # cover, and omitting them would reintroduce exactly the leak that
    # resolution was adopted to close.
    "numpy.absolute": "R3",  # np.abs is an alias of this
    "numpy.fmax": "R3",
    "numpy.fmin": "R3",
    "numpy.amax": "R3",
    "numpy.amin": "R3",
    "numpy.sign": "R3",  # discontinuous at 0
    "numpy.heaviside": "R3",
    "numpy.floor": "R3",  # discretisation, same defect as round()/int()
    "numpy.ceil": "R3",
    "numpy.trunc": "R3",
    "numpy.rint": "R3",
    "numpy.round": "R3",
    "numpy.argmax": "R3",
    "numpy.argmin": "R3",
}

#: R1: control flow that escapes into the optimizer. A crash inside a gradient
#: run does not look like an error, it looks like a hang.
BANNED_STATEMENTS = {ast.Raise: "R1", ast.Assert: "R1"}

#: Builtins that resolve to `builtins.<name>` when not shadowed by an import.
BUILTIN_NAMES = frozenset({"abs", "max", "min", "round", "int", "len"})

#: R10: one-way import direction. layer -> layers it may import from.
ALLOWED_UPSTREAM = {
    "core": set(),
    "props": {"core"},
    "physics": {"core"},  # plus props.surrogate only, handled specially
    "manufacturing": {"core"},
    "coupling": {"core", "props", "physics", "manufacturing"},
    "calibration": {"core"},
    "optimize": {"core", "coupling", "calibration"},
    "runtime": {"core"},
    # validation/ sits below everything: it exists to check the other layers,
    # so it must be able to import what it validates.
    "validation": {
        "core",
        "props",
        "physics",
        "manufacturing",
        "coupling",
        "optimize",
        "calibration",
        "runtime",
    },
}

#: Attributes that are always integral, never a design variable.
INTEGRAL_ATTRS = frozenset({"shape", "size", "ndim", "nbytes", "itemsize"})

#: Calls whose result is always integral.
INTEGRAL_CALLS = frozenset({"builtins.len", "builtins.int"})


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


@dataclass(frozen=True)
class ModuleFlag:
    """How a module answered the differentiated question, and whether it said so."""

    path: Path
    differentiated: bool
    explicit: bool
    default: bool

    @property
    def opted_out(self) -> bool:
        return self.explicit and not self.differentiated and self.default

    @property
    def opted_in(self) -> bool:
        return self.explicit and self.differentiated and not self.default


# ---------------------------------------------------------------------------
# Name resolution
# ---------------------------------------------------------------------------


def dotted_name(node: ast.AST) -> str:
    """Reconstruct a dotted attribute chain, e.g. ``np.linalg.norm``."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted_name(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def module_parts(path: Path, root: Path) -> tuple[str, ...]:
    """Dotted path of the module at *path*, including the package name."""
    rel = path.relative_to(root)
    stem_parts = rel.parts[:-1] if rel.name == "__init__.py" else rel.parts[:-1] + (
        rel.stem,
    )
    return (root.name,) + stem_parts


def absolute_import_target(node: ast.ImportFrom, parts: tuple[str, ...]) -> str:
    """Resolve a possibly-relative ``from ... import`` to an absolute module path.

    ``parts`` is the dotted path of the *importing* module. Relative levels are
    counted from its containing package, matching Python's own semantics --
    the previous checker ignored ``level`` entirely.
    """
    if not node.level:
        return node.module or ""
    package = parts[:-1]
    trimmed = package[: len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join(trimmed + tuple((node.module or "").split(".") if node.module else ()))


def build_bindings(
    tree: ast.Module, parts: tuple[str, ...]
) -> tuple[dict[str, str], list[ast.ImportFrom]]:
    """Map each locally bound name to the fully qualified thing it refers to.

    This is what lets ``import numpy as onp; onp.clip(...)`` be caught without
    ever adding the string "onp" to a list.
    """
    bindings: dict[str, str] = {}
    star_imports: list[ast.ImportFrom] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    # import numpy as onp        -> onp -> numpy
                    # import numpy.linalg as la  -> la  -> numpy.linalg
                    bindings[alias.asname] = alias.name
                else:
                    # import numpy              -> numpy    -> numpy
                    # import CoolProp.CoolProp  -> CoolProp -> CoolProp
                    head = alias.name.split(".")[0]
                    bindings[head] = head
        elif isinstance(node, ast.ImportFrom):
            base = absolute_import_target(node, parts)
            for alias in node.names:
                if alias.name == "*":
                    star_imports.append(node)
                    continue
                local = alias.asname or alias.name
                bindings[local] = f"{base}.{alias.name}" if base else alias.name

    return bindings, star_imports


def resolve(name: str, bindings: dict[str, str]) -> str:
    """Resolve a dotted call target to a fully qualified name."""
    if not name:
        return ""
    head, _, rest = name.partition(".")
    if head in bindings:
        base = bindings[head]
        return f"{base}.{rest}" if rest else base
    if not rest and name in BUILTIN_NAMES:
        return f"builtins.{name}"
    return name


# ---------------------------------------------------------------------------
# Module classification
# ---------------------------------------------------------------------------


def layer_of(path: Path, root: Path) -> str:
    """Which layer a module belongs to.

    Files sitting directly in the package root get ROOT_LAYER rather than being
    skipped -- previously they were exempt from every check, so `import CoolProp`
    and a bare `raise` in api.py both passed silently.
    """
    rel = path.relative_to(root)
    return rel.parts[0] if len(rel.parts) > 1 else ROOT_LAYER


def read_differentiated_flag(
    tree: ast.Module, path: Path, root: Path, layer: str
) -> tuple[ModuleFlag, list[Violation]]:
    """Read ``__DIFFERENTIATED__``, falling back to the per-layer default."""
    default = layer in DEFAULT_DIFFERENTIATED
    value: bool | None = None
    violations: list[Violation] = []

    for node in tree.body:
        target = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        if not isinstance(target, ast.Name) or target.id != "__DIFFERENTIATED__":
            continue

        val = node.value
        if isinstance(val, ast.Constant) and isinstance(val.value, bool):
            value = val.value
        else:
            violations.append(
                Violation(
                    path,
                    node.lineno,
                    "FLAG",
                    "__DIFFERENTIATED__ must be a literal True or False; "
                    "it cannot be resolved statically otherwise",
                )
            )

    rel = path.relative_to(root).as_posix()
    if rel in MUST_BE_DIFFERENTIATED and value is not True:
        violations.append(
            Violation(
                path,
                1,
                "FLAG",
                f"{rel} is differentiation-critical and must declare "
                "__DIFFERENTIATED__ = True explicitly "
                "(every solver's differentiability depends on it)",
            )
        )

    flag = ModuleFlag(
        path=path,
        differentiated=default if value is None else value,
        explicit=value is not None,
        default=default,
    )
    return flag, violations


# ---------------------------------------------------------------------------
# R3 comparison narrowing
# ---------------------------------------------------------------------------


def integral_loop_targets(tree: ast.Module, bindings: dict[str, str]) -> set[str]:
    """Names bound by ``for i in range(...)`` / ``enumerate(...)`` -- always ints."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if not isinstance(node.iter, ast.Call):
            continue
        func = resolve(dotted_name(node.iter.func), bindings)
        if func == "range" or func == "builtins.range":
            if isinstance(node.target, ast.Name):
                names.add(node.target.id)
        elif func in ("enumerate", "builtins.enumerate"):
            # for i, x in enumerate(...) -- only the first element is the index
            if isinstance(node.target, ast.Tuple) and node.target.elts:
                first = node.target.elts[0]
                if isinstance(first, ast.Name):
                    names.add(first.id)
    return names


def is_integral(node: ast.AST, bindings: dict[str, str], loop_ints: set[str]) -> bool:
    """True when *node* provably cannot carry a design variable.

    Deliberately conservative: anything not recognised counts as a float, so an
    unrecognised expression still fails the R3 check.
    """
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, bool, str)) and not isinstance(
            node.value, float
        )
    if isinstance(node, ast.Name):
        return node.id in loop_ints
    if isinstance(node, ast.Attribute):
        return node.attr in INTEGRAL_ATTRS
    if isinstance(node, ast.Call):
        return resolve(dotted_name(node.func), bindings) in INTEGRAL_CALLS
    if isinstance(node, ast.Subscript):
        # arr.shape[0]
        return is_integral(node.value, bindings, loop_ints)
    if isinstance(node, ast.BinOp):
        return is_integral(node.left, bindings, loop_ints) and is_integral(
            node.right, bindings, loop_ints
        )
    if isinstance(node, ast.UnaryOp):
        return is_integral(node.operand, bindings, loop_ints)
    return False


# ---------------------------------------------------------------------------
# Exemptions
# ---------------------------------------------------------------------------


def is_exempt(lines: list[str], node: ast.AST, rule: str) -> bool:
    """Look for `# R<n>-EXEMPT: <reason>` anywhere in the node's source span.

    Scanning the whole span, not just ``node.lineno``, is what makes an
    exemption on the continuation line of a wrapped expression work.
    """
    start = getattr(node, "lineno", 0)
    end = getattr(node, "end_lineno", None) or start
    if start <= 0:
        return False
    marker = f"# {rule}-EXEMPT:"
    for lineno in range(start, min(end, len(lines)) + 1):
        line = lines[lineno - 1]
        if marker not in line:
            continue
        reason = line.split(marker, 1)[1].strip()
        if reason:
            return True
    return False


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------


def check_imports(
    tree: ast.Module,
    lines: list[str],
    path: Path,
    root: Path,
    parts: tuple[str, ...],
    layer: str,
    differentiated: bool,
) -> list[Violation]:
    out: list[Violation] = []
    pkg = root.name

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            targets = [absolute_import_target(node, parts)]
        else:
            continue

        for target in targets:
            if not target:
                continue
            head = target.split(".")[0]

            # -- R4: heavy real-valued libraries ---------------------------
            # Gated on the module flag, not the directory. calibration/fit.py
            # runs offline and may legitimately touch these; factors.py may not.
            # The root facade is covered too: it should never pull them in.
            if head in BANNED_IMPORTS and (differentiated or layer == ROOT_LAYER):
                if not is_exempt(lines, node, "R4"):
                    out.append(
                        Violation(
                            path,
                            node.lineno,
                            "R4",
                            f"differentiated code must not import {head}; "
                            "use props.surrogate (fitted, complex-safe)",
                        )
                    )

            # -- R10: one-way import direction -----------------------------
            # The root facade is exempt: api.py is allowed to import everything.
            if layer == ROOT_LAYER:
                continue
            internal = target
            if internal.split(".")[0] == pkg:
                internal = ".".join(internal.split(".")[1:])
            if not internal:
                continue
            imported_layer = internal.split(".")[0]
            if imported_layer not in ALLOWED_UPSTREAM or imported_layer == layer:
                continue
            allowed = ALLOWED_UPSTREAM.get(layer, set())
            # physics/ may reach exactly one module in props/, and no other.
            special_ok = layer == "physics" and internal.startswith("props.surrogate")
            if imported_layer not in allowed and not special_ok:
                if not is_exempt(lines, node, "R10"):
                    out.append(
                        Violation(
                            path,
                            node.lineno,
                            "R10",
                            f"{layer}/ must not import {imported_layer}/ "
                            "(one-way import direction)",
                        )
                    )

    return out


def check_differentiated_body(
    tree: ast.Module,
    lines: list[str],
    path: Path,
    bindings: dict[str, str],
    loop_ints: set[str],
) -> list[Violation]:
    out: list[Violation] = []

    for node in ast.walk(tree):
        # -- R1: control flow escaping into the optimizer -------------------
        for stmt_type, rule in BANNED_STATEMENTS.items():
            if isinstance(node, stmt_type) and not is_exempt(lines, node, rule):
                kind = stmt_type.__name__.lower()
                out.append(
                    Violation(
                        path,
                        node.lineno,
                        rule,
                        f"`{kind}` must not escape into the optimizer; "
                        "return converged=False with a finite fallback",
                    )
                )

        # -- R2/R3: non-differentiable calls -------------------------------
        if isinstance(node, ast.Call):
            resolved = resolve(dotted_name(node.func), bindings)
            rule = BANNED_CALLS.get(resolved)
            if rule and not is_exempt(lines, node, rule):
                out.append(
                    Violation(
                        path,
                        node.lineno,
                        rule,
                        f"`{resolved}()` is not C1 continuous; "
                        "use the smooth replacement in CLAUDE.md section 3",
                    )
                )

            # -- R5: finite differences in production components ------------
            for kw in node.keywords:
                if (
                    kw.arg == "method"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "fd"
                    and not is_exempt(lines, node, "R5")
                ):
                    out.append(
                        Violation(
                            path,
                            node.lineno,
                            "R5",
                            "method='fd' is for check_partials only; use method='cs'",
                        )
                    )

        # -- R3: floor division --------------------------------------------
        # `//` is a BinOp/AugAssign operator, never a Call, so the banned-call
        # table can never reach it however many spellings it lists.
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
            node.op, ast.FloorDiv
        ):
            if not is_exempt(lines, node, "R3"):
                out.append(
                    Violation(
                        path,
                        node.lineno,
                        "R3",
                        "`//` discretises a continuous quantity; "
                        "keep it continuous and round at output serialisation",
                    )
                )

        # -- R3: branching on a float --------------------------------------
        if isinstance(node, ast.Compare):
            ops = {type(o) for o in node.ops}
            if not (ops & {ast.Lt, ast.LtE, ast.Gt, ast.GtE}):
                continue
            operands = [node.left, *node.comparators]
            if all(is_integral(o, bindings, loop_ints) for o in operands):
                continue  # counts and lengths are not design variables
            if not is_exempt(lines, node, "R3"):
                out.append(
                    Violation(
                        path,
                        node.lineno,
                        "R3",
                        "numeric comparison creates a branch; "
                        "use a sigmoid blend or an exemption comment",
                    )
                )

    return out


def check_file(path: Path, root: Path) -> tuple[list[Violation], ModuleFlag | None]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [Violation(path, exc.lineno or 0, "SYNTAX", str(exc))], None

    layer = layer_of(path, root)
    parts = module_parts(path, root)
    bindings, star_imports = build_bindings(tree, parts)
    flag, out = read_differentiated_flag(tree, path, root, layer)

    out += check_imports(
        tree, lines, path, root, parts, layer, flag.differentiated
    )

    if flag.differentiated:
        for node in star_imports:
            if not is_exempt(lines, node, "R3"):
                out.append(
                    Violation(
                        path,
                        node.lineno,
                        "R3",
                        "`from ... import *` hides what a name refers to, so "
                        "banned calls cannot be resolved; import names explicitly",
                    )
                )
        loop_ints = integral_loop_targets(tree, bindings)
        out += check_differentiated_body(tree, lines, path, bindings, loop_ints)

    return out, flag


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def iter_sources(root: Path):
    for path in sorted(root.rglob("*.py")):
        parts = set(path.parts)
        if parts & {"test", "tests"} or path.name.startswith("test_"):
            continue
        yield path


def run(root: Path) -> tuple[list[Violation], list[ModuleFlag]]:
    violations: list[Violation] = []
    flags: list[ModuleFlag] = []
    for path in iter_sources(root):
        file_violations, flag = check_file(path, root)
        violations.extend(file_violations)
        if flag is not None:
            flags.append(flag)
    return violations, flags


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "enginelab").resolve()
    if not root.exists():
        print(f"package root not found: {root}")
        return 1

    violations, flags = run(root)

    # Opt-outs are reported whether or not the run is clean. A silent opt-out
    # would turn the flag into a bypass; a listed one stays a reviewable
    # decision.
    opted_out = [f for f in flags if f.opted_out]
    opted_in = [f for f in flags if f.opted_in]
    for label, group in (
        ("opted OUT of differentiated checks", opted_out),
        ("opted IN to differentiated checks", opted_in),
    ):
        if group:
            print(f"{len(group)} module(s) {label}:")
            for f in group:
                print(f"  {f.path.relative_to(root).as_posix()}")
            print()

    if not violations:
        print("CLAUDE.md rule check: clean")
        return 0

    by_rule: dict[str, int] = {}
    for v in sorted(violations, key=lambda v: (str(v.path), v.line, v.rule)):
        print(v)
        by_rule[v.rule] = by_rule.get(v.rule, 0) + 1

    print(
        f"\n{len(violations)} violation(s): "
        + ", ".join(f"{k}={n}" for k, n in sorted(by_rule.items()))
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
