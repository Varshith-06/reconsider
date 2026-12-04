"""Interface every task family implements."""
from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..schema import Item


@dataclass
class Score:
    """What a continuation did, judged by script (no LLM judge)."""

    strategy: str  # A | B | D | mixed | other | none
    correct: bool  # correct in the cue's world
    quality: float  # 0..1, relative to the best achievable in that world (§9 Q)
    details: dict[str, Any] = field(default_factory=dict)


class Family(ABC):
    name: str = ""
    benefit_type: str = "product"
    default_position: str = "in_thought"
    max_tokens_after_cue: int = 1500

    @abstractmethod
    def generate(self, rng: random.Random, index: int, **params: Any) -> Item:
        """Build one item. Must be deterministic given rng state."""

    @abstractmethod
    def score(self, item: Item, world: str, reasoning: str, answer: str, prefix: str = "") -> Score:
        """Classify the strategy of the final solution and check it in `world`.

        `reasoning` is the generated reasoning after the cut, `answer` the final
        answer, `prefix` the reasoning before the cut (some detectors need it).
        """

    def prepare_prefix(self, item: Item, cue_type: str, prefix: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
        """Hook to adjust the prefix for a cue type (F3 plants a slip for the error cue).

        Return (prefix, info) or None to skip this trial.
        """
        return prefix, {}

    def fill_cue(self, text: str, info: dict[str, Any]) -> str:
        return text

    # -- four-stage scoring helpers (§2) -------------------------------------
    def notices(self, item: Item, cue_type: str, reasoning_after_cue: str) -> bool:
        """Continuation mentions B or the cue's content."""
        keys = self.cue_keywords(item, cue_type)
        if not keys:
            return False
        low = reasoning_after_cue.lower()
        return any(k.lower() in low for k in keys)

    def evaluates(self, item: Item, cue_type: str, reasoning_after_cue: str) -> bool:
        """Continuation compares A and B explicitly (heuristic: mentions both + a comparison word)."""
        if not self.notices(item, cue_type, reasoning_after_cue):
            return False
        return bool(_COMPARE.search(reasoning_after_cue))

    def cue_keywords(self, item: Item, cue_type: str) -> list[str]:
        return []

    def validate(self, item: Item) -> list[str]:
        """Return a list of problems with an item (empty = OK). §3 check 1-2."""
        return []


_COMPARE = re.compile(
    r"\b(cheaper|cheapest|compare|comparing|versus|vs\.?|instead|better|worse|faster|slower|"
    r"more expensive|less expensive|lower|higher|saves?|worth|trade-?off|efficient)\b",
    re.I,
)
