"""Backend selection and propellant-name resolution.

Propellant names arrive as free strings on ``PropellantSpec`` and are spelled a
dozen ways in the literature. Normalisation happens **here and nowhere else**, so
that a new alias is one entry rather than a search through every backend.

**On the RP-1 -> n-dodecane substitution.** CLAUDE.md section 10 requires that
``props/resolve.py`` map RP-1 to an n-dodecane surrogate for *coolant* properties,
because CoolProp has no RP-1, and that it **log the substitution**. That mapping is
not implemented here yet, deliberately: its only consumer is the regenerative
cooling solver, which does not exist. Writing it now would produce an unreferenced
function whose docstring describes a data path nothing walks -- the same defect
that was corrected in ``core/cache.py``.

It is recorded as an obligation rather than pre-built:

    RP-1 coolant properties MUST resolve to n-dodecane, and the substitution MUST
    be logged at WARNING, when physics/cooling/regen_1d.py lands.

Note that CEA has no such gap -- it models RP-1 directly, and the chamber
properties this module resolves today involve no substitution at all.
"""

from __future__ import annotations

import logging

from enginelab.core.errors import SpecValidationError

__all__ = ["normalise", "resolve_pair", "KNOWN_PAIRS"]

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


#: Alias -> canonical name. Lower-cased, punctuation-stripped keys; see
#: ``normalise``. CEA's own spellings are the canonical ones, since CEA is what
#: generated the fitted tables.
_ALIASES: dict[str, str] = {
    # Oxidisers
    "lox": "LOX",
    "o2": "LOX",
    "o2l": "LOX",
    "liquidoxygen": "LOX",
    "n2o4": "N2O4",
    "nto": "N2O4",
    "mon3": "N2O4",
    # Fuels
    "rp1": "RP-1",
    "rp": "RP-1",
    "kerosene": "RP-1",
    "kero": "RP-1",
    "mmh": "MMH",
    "monomethylhydrazine": "MMH",
}

#: Propellant pairs with a fitted surrogate table, as ``"OX/FUEL"``.
#:
#: Settled in CLAUDE.md section 15: one cryogenic, one storable. The storable pair
#: is the realistic pressure-fed case this module actually models, so a purely
#: cryogenic set would have validated against a class of engine that section 13
#: puts out of scope.
KNOWN_PAIRS: frozenset[str] = frozenset({"LOX/RP-1", "N2O4/MMH"})


def normalise(name: str) -> str:
    """Map a propellant name to its canonical spelling.

    Case, spaces, hyphens and underscores are all ignored, so ``"RP-1"``,
    ``"rp 1"`` and ``"RP_1"`` are one propellant. An unrecognised name is returned
    unchanged rather than rejected -- ``resolve_pair`` reports the failure, with
    the full list of what is available, which is more useful than an error about
    one half of a pair.
    """
    key = "".join(ch for ch in name.lower() if ch.isalnum())
    return _ALIASES.get(key, name)


def resolve_pair(oxidiser: str, fuel: str) -> str:
    """Resolve a propellant pair to its fitted-table key.

    Raises
    ------
    SpecValidationError
        The pair has no fitted table. Raising is correct **here**: this runs at
        the public boundary during spec validation, before any optimizer exists.
        R1 governs what happens inside a solver, not what happens on the way in --
        and a design point evaluated against a propellant nobody fitted would be a
        confidently wrong number, which section 13 treats as the worst available
        failure.
    """
    key = f"{normalise(oxidiser)}/{normalise(fuel)}"
    if key not in KNOWN_PAIRS:
        available = ", ".join(sorted(KNOWN_PAIRS))
        raise SpecValidationError(
            f"no fitted property table for {oxidiser!r}/{fuel!r} (resolved to {key!r}).\n"
            f"Fitted pairs: {available}.\n"
            "Either use a fitted pair, or supply GasProperties explicitly on "
            "PropellantSpec -- a caller-supplied override is labelled 'correlated' "
            "rather than 'predicted', which is the honest description of a number "
            "this package did not compute."
        )
    return key
