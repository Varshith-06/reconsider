"""Task families (§3). Look one up by name or short alias."""
from __future__ import annotations

from .base import Family, Score
from .code import CodeFamily
from .maths import MathsFamily
from .planning import PlanningFamily

FAMILIES: dict[str, type[Family]] = {
    "F1_code": CodeFamily,
    "F2_planning": PlanningFamily,
    "F3_maths": MathsFamily,
}
ALIASES = {"f1": "F1_code", "code": "F1_code", "f2": "F2_planning", "planning": "F2_planning",
           "f3": "F3_maths", "maths": "F3_maths", "math": "F3_maths"}


def get_family(name: str) -> Family:
    key = ALIASES.get(name.lower(), name)
    if key not in FAMILIES:
        raise KeyError(f"unknown family {name!r}; choose from {sorted(FAMILIES)} or {sorted(ALIASES)}")
    return FAMILIES[key]()


__all__ = ["Family", "Score", "FAMILIES", "get_family"]
