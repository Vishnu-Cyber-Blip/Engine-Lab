"""Shared fixtures, and making ``scripts/check_rules.py`` importable."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Must be set before OpenMDAO is imported. Otherwise it writes a
# <problem>_out/reports/ tree (n2.html, inputs.html) beside the repo for every
# Problem built -- useful interactively, pure litter in a test run, and large
# enough to swamp anything that indexes the repository.
os.environ.setdefault("OPENMDAO_REPORTS", "0")

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from enginelab.core.schema import (  # noqa: E402
    ChannelSpec,
    EngineSpec,
    GasProperties,
    GeometrySpec,
    PropellantSpec,
)


@pytest.fixture
def gas() -> GasProperties:
    """LOX/RP-1-ish chamber gas, as a caller-supplied **override**.

    Values are representative rather than authoritative, so they are used for
    structural and analytic-limit tests only -- never as a regression reference.

    Anything built on this fixture exercises the override path and is therefore
    labelled ``correlated``. The surrogate path, which is the default and is
    labelled ``predicted``, is exercised by ``spec_surrogate`` below.
    """
    return GasProperties(
        gamma=1.21,
        mw=0.0234,
        t_c=3500.0,
        c_star_ideal=1800.0,
        source="representative test value, NOT a validated reference",
    )


@pytest.fixture
def spec(gas: GasProperties) -> EngineSpec:
    """A mid-box design point, vacuum ambient."""
    return EngineSpec(
        thrust_target=25_000.0,
        p_c=2.0e6,
        # Sized so the nominal point sits on F = F_target. The optimizer drives
        # thrust_residual to zero via this variable; the model does not satisfy
        # the requirement by construction.
        area_throat=6.6708e-3,
        mr_ratio=0.85,
        dp_inj_frac=0.2,
        p_ambient=0.0,
        propellant=PropellantSpec(
            fuel="RP-1", oxidiser="LOX", mr_stoich=3.4, gas=gas
        ),
        geometry=GeometrySpec(eps=40.0, l_star=1.1, eps_c=6.0, pct_bell=80.0),
        channels=ChannelSpec(n_channels=112.0, w_frac=0.5, ar_ch=3.0, t_w=1.0e-3),
    )


@pytest.fixture
def spec_surrogate(spec: EngineSpec) -> EngineSpec:
    """The same design point with ``gas`` unset, so properties come from CEA.

    ``mr_stoich`` is CEA's own value at equivalence ratio 1, not the rounded 3.4
    used above -- the rounded one is deliberately left in ``spec`` so the
    mismatch warning has something to fire on.
    """
    return spec.model_copy(
        update={
            "propellant": PropellantSpec(
                fuel="RP-1", oxidiser="LOX", mr_stoich=3.403149, gas=None
            )
        }
    )
