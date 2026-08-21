"""Reusability as an installable module.

The package is imported by other projects, so "works on my machine with every
extra installed" is not the bar. The bar is: ``pip install enginelab`` with no
extras and no compiler runs a Tier-0 evaluation end to end.

These tests enforce that in-process. The full clean-virtualenv check lives in
``scripts/check_clean_install.py``, which is too slow for the normal suite.
"""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import pytest

import enginelab
from enginelab import api
from enginelab.core.errors import MissingExtraError

PACKAGE_ROOT = Path(enginelab.__file__).parent

#: Everything behind an extra. None of it may be imported at module scope on a
#: path reachable from `import enginelab` or `api.evaluate`.
OPTIONAL = {
    "openmdao": "om",
    "rocketcea": "cea",
    "CoolProp": "props",
    "cantera": "props",
    "thermo": "props",
    "fluids": "props",
    "smt": "surrogate",
    "SALib": "sens",
    "diskcache": "cache",
    "xarray": "xr",
}


def _module_level_imports(path: Path) -> set[str]:
    """Top-level import names in a file, ignoring those inside functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in tree.body:  # module scope only
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def test_the_tier0_import_path_never_pulls_an_extra_at_module_scope():
    """Static check, so it holds whether or not the extras happen to be installed.

    The runtime test below can only prove absence for what it manages to block;
    this proves it for every optional package at once.
    """
    tier0_path = [
        PACKAGE_ROOT / "__init__.py",
        PACKAGE_ROOT / "api.py",
        PACKAGE_ROOT / "core" / "schema.py",
        PACKAGE_ROOT / "core" / "state.py",
        PACKAGE_ROOT / "core" / "units.py",
        PACKAGE_ROOT / "core" / "errors.py",
        PACKAGE_ROOT / "core" / "smooth.py",
        PACKAGE_ROOT / "physics" / "protocols.py",
        PACKAGE_ROOT / "physics" / "chemistry" / "frozen.py",
        PACKAGE_ROOT / "physics" / "nozzle" / "tier0_isentropic.py",
    ]
    for path in tier0_path:
        leaked = _module_level_imports(path) & OPTIONAL.keys()
        assert not leaked, f"{path.name} imports {leaked} at module scope"


def test_coupling_may_import_openmdao_because_it_is_never_on_the_tier0_path():
    """Stated so the exemption above is deliberate rather than an oversight."""
    assert "openmdao" in _module_level_imports(PACKAGE_ROOT / "coupling" / "om_bridge.py")


def test_evaluate_works_with_every_extra_blocked(spec, monkeypatch):
    """The acceptance criterion, exercised rather than asserted."""

    class _Blocker:
        def find_module(self, name, path=None):  # pragma: no cover - legacy hook
            return None

        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in OPTIONAL:
                raise ImportError(f"{name} blocked by test")
            return None

    for name in list(sys.modules):
        if name.split(".")[0] in OPTIONAL:
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_Blocker(), *sys.meta_path])

    importlib.reload(importlib.import_module("enginelab.api"))
    reloaded = importlib.import_module("enginelab.api")

    result = reloaded.evaluate(spec, fidelity=0)
    assert result.converged
    assert float(result.get("isp")) > 0.0


def test_as_om_group_names_the_missing_extra(spec, monkeypatch):
    """A consumer without OpenMDAO must be told exactly what to install."""

    class _Blocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "openmdao":
                raise ImportError("blocked")
            return None

    for name in list(sys.modules):
        if name.split(".")[0] == "openmdao":
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_Blocker(), *sys.meta_path])

    with pytest.raises(MissingExtraError) as exc:
        api.as_om_group(spec)
    message = str(exc.value)
    assert "openmdao" in message
    assert "pip install enginelab[om]" in message


def test_to_dataset_names_the_missing_extra(spec, monkeypatch):
    from enginelab.core.state import EngineState

    class _Blocker:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "xarray":
                raise ImportError("blocked")
            return None

    for name in list(sys.modules):
        if name.split(".")[0] == "xarray":
            monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_Blocker(), *sys.meta_path])

    with pytest.raises(MissingExtraError, match=r"enginelab\[xr\]"):
        EngineState().with_values({"a": 1.0}).to_dataset()


def test_to_dataset_carries_the_honesty_metadata(spec):
    """Output boundary only -- but the labels must survive the conversion."""
    pytest.importorskip("xarray")
    from enginelab.core.state import QuantityMeta

    result = api.evaluate(spec).with_values(
        {"mass": 142.0}, {"mass": QuantityMeta("kg", "correlated", 0.30, "Zandbergen")}
    )
    dataset = result.to_dataset()
    assert dataset["mass"].attrs["confidence"] == "correlated"
    assert dataset["mass"].attrs["uncertainty_rel"] == 0.30
    assert dataset["isp"].attrs["uncertainty_rel"] == "unrecorded"
    assert dataset.attrs["converged"] == 1


def test_public_surface_is_small_and_stable():
    """R10: one public surface. Growing this list is a deliberate act.

    ``geometry`` was added deliberately, for a geometry kernel that is not
    written in Python. It is the one entry here that returns plain data rather
    than an ``EngineState`` or an ``om.Group``, precisely so nothing internal
    crosses to a consumer that cannot import this package at all.
    """
    assert set(api.__all__) == {
        "__version__",
        "evaluate",
        "geometry",
        "as_om_group",
        "optimize",
        "design_variables",
    }


def test_version_is_exposed():
    assert enginelab.__version__ == api.__version__


def test_library_installs_no_logging_handlers():
    """A library configures no handlers; the consumer decides where output goes."""
    import logging

    logger = logging.getLogger("enginelab.api")
    assert all(isinstance(h, logging.NullHandler) for h in logger.handlers)


def test_unimplemented_paths_say_so_instead_of_guessing(spec):
    with pytest.raises(NotImplementedError, match="Tier 0"):
        api.evaluate(spec, fidelity=1)
    with pytest.raises(NotImplementedError, match="mass model"):
        api.optimize(spec)
