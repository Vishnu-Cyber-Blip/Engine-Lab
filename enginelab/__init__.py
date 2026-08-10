"""enginelab -- multi-fidelity MDO for pressure-fed liquid rocket engines.

Import the public surface, never the internals::

    from enginelab import api
    result = api.evaluate(spec, fidelity=0)

Importing this package is deliberately cheap: no optional dependency is pulled in
at module scope, so ``import enginelab`` works on a base install with no compiler.
``api`` itself is safe to import eagerly -- it touches only base dependencies, and
the heavy ones (OpenMDAO, CEA, CoolProp) are imported inside the functions that
need them.
"""

from __future__ import annotations

from enginelab import api
from enginelab.api import __version__

__all__ = ["__version__", "api"]
