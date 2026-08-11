"""Content addresses for solver results.

**Scope: this module computes cache *keys*. It does not store anything.** There is
no read/write layer here, and nothing in the package calls it yet.

That is deliberate rather than unfinished. Tier 0 evaluates in ~0.035 ms, so
there is nothing yet whose recomputation is worth avoiding; a store written now
would be speculative code. Persistence and warm-start lookup arrive with
``runtime/store.py`` alongside Tier 1, where a query costs seconds and caching
starts to pay. What lives here is the part that is hard to get right and easy to
get silently wrong -- deciding when two results are genuinely the same.

**The key is derived from source, not from a version string.** A cache keyed on a
hand-maintained ``Solver.version`` serves stale results the first time somebody
edits the physics and forgets to bump it -- silently, and in a way that looks
like the model simply not responding to a change.

So the fingerprint covers the **transitive closure of internal modules** the
solver's own module imports, not just that one file. Hashing a single module
would miss ``core/smooth.py`` changing ``eps``, which affects every solver
downstream of it. The declared version is still mixed in, so a deliberate bump
also invalidates.

Third-party libraries are represented by their *distribution version*, not their
source: hashing all of numpy on every call would cost more than the solve.

``cache_dir()`` resolves where a future store should write, via ``platformdirs``
and overridable by environment variable. It is here because getting it wrong is a
reusability defect -- a library that writes into a consumer's working directory
is not importable in good conscience -- and because the answer should be settled
once, before anything depends on it.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Iterable

import platformdirs

__all__ = [
    "PACKAGE",
    "cache_dir",
    "module_closure",
    "source_fingerprint",
    "solver_fingerprint",
    "spec_fingerprint",
    "cache_key",
]

PACKAGE = "enginelab"

#: Overrides the platform cache location. Useful in CI and in tests.
CACHE_DIR_ENV = "ENGINELAB_CACHE_DIR"


def cache_dir() -> Path:
    """Where cached results live.

    Never the current working directory: a library that litters a consumer's
    project is not reusable.
    """
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override)
    return Path(platformdirs.user_cache_dir(PACKAGE, appauthor=False))


def _module_file(name: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin or not spec.origin.endswith(".py"):
        return None
    return Path(spec.origin)


def _internal_imports(source: str, module_name: str) -> set[str]:
    """Absolute names of the in-package modules ``source`` imports."""
    package = module_name.rsplit(".", 1)[0] if "." in module_name else module_name
    out: set[str] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names if a.name.split(".")[0] == PACKAGE)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                target = ".".join(base + (node.module.split(".") if node.module else []))
            else:
                target = node.module or ""
            if target.split(".")[0] == PACKAGE:
                out.add(target)
                # `from enginelab.core import smooth` names the module in .names
                out.update(f"{target}.{a.name}" for a in node.names)
    return out


def module_closure(root_module: str) -> tuple[str, ...]:
    """Every in-package module reachable from ``root_module`` by import.

    This is the correct invalidation boundary: a solver's behaviour depends on
    what it imports, so the cache key must too.
    """
    seen: set[str] = set()
    queue = [root_module]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        path = _module_file(name)
        if path is None:
            continue
        seen.add(name)
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            continue
        queue.extend(_internal_imports(source, name) - seen)
    return tuple(sorted(seen))


@functools.lru_cache(maxsize=None)
def source_fingerprint(root_module: str) -> str:
    """Hash of the source of ``root_module`` and everything internal it imports.

    Cached per process: the files cannot change under a running interpreter in
    any way that would already be safe.
    """
    digest = hashlib.blake2b(digest_size=16)
    for name in module_closure(root_module):
        path = _module_file(name)
        if path is None:
            continue
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def solver_fingerprint(solver: Any) -> str:
    """Identity of a solver for caching: name, declared version, and real source."""
    module = type(solver).__module__
    parts = [
        str(getattr(solver, "name", type(solver).__name__)),
        str(getattr(solver, "version", "0")),
        source_fingerprint(module),
    ]
    return hashlib.blake2b("|".join(parts).encode(), digest_size=16).hexdigest()


def spec_fingerprint(spec: Any) -> str:
    """Stable hash of a pydantic spec.

    ``model_dump_json`` is deterministic for a given model definition, so two
    equal specs hash equal across processes.
    """
    payload = spec.model_dump_json() if hasattr(spec, "model_dump_json") else repr(spec)
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()


def cache_key(spec: Any, solvers: Iterable[Any], fidelity: int) -> str:
    """The full content address of a result."""
    parts = [spec_fingerprint(spec), f"fidelity={fidelity}"]
    parts.extend(sorted(solver_fingerprint(s) for s in solvers))
    return hashlib.blake2b("|".join(parts).encode(), digest_size=20).hexdigest()
