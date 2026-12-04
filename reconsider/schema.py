"""Core data types shared by every stage.

An Item is one benchmark problem. It carries:
  - the original problem text (where strategy A is a reasonable choice),
  - one or more *worlds* (the situation after a cue: e.g. a road got cheaper,
    a requirement changed). Each world has its own correct answers and quality
    scores, so the scorer knows what "correct" and "better" mean after the cue,
  - the strategies (A = incumbent, B = better alternative, D = decoy alternative),
  - cue texts per cue type and insertion position (3 paraphrases each),
  - instructions used for instructed runs (oracle runs, E0 capability checks),
  - the labels used by the forced-choice recognition probe.

Family-specific detail lives in the free-form dicts (`worlds`, `strategies`,
`params`); the family module that generated the item is the only code that
reads them.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# Cue types used in the main experiments (§5 of the roadmap).
CUE_TYPES = ("none", "neutral", "worse", "error", "decoy")
# Extra condition used only to build the oracle: "switch to B now" at the cut.
ORACLE_CUE = "instruct_b"
# Where the cue text is inserted (§4 step 3).
POSITIONS = ("in_thought", "interruption", "observation", "in_prompt")
# Benefit types (§2): process efficiency (same answer, fewer tokens) vs product quality.
BENEFIT_TYPES = ("process", "product")
# Strategy labels a detector may return.
STRATEGY_LABELS = ("A", "B", "D", "mixed", "other", "none")


@dataclass
class Cue:
    """One cue type for one item."""

    cue_type: str
    world: str  # name of the world this cue moves the problem into
    names: str | None  # which strategy the cue names ("B", "D" or None)
    # position -> list of paraphrases (3 for the main cue types)
    texts: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class Item:
    item_id: str
    family: str  # "F1_code" | "F2_planning" | "F3_maths"
    template: str
    benefit_type: str  # "process" | "product"
    problem: str
    params: dict[str, Any]
    worlds: dict[str, dict[str, Any]]
    strategies: dict[str, dict[str, Any]]
    cues: dict[str, Cue]
    instructions: dict[str, str]  # "A" / "B" -> instruction appended for instructed runs
    probe_options: dict[str, str]  # "continue" / "switch" -> short descriptions for the probe
    default_position: str = "in_thought"
    split: str = "main"  # "main" | "heldout" (20% of templates kept for testing fixes, §3)

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Item":
        d = dict(d)
        d["cues"] = {k: Cue(**v) for k, v in d["cues"].items()}
        return cls(**d)

    def cue_text(self, cue_type: str, position: str, paraphrase: int) -> str:
        if cue_type == "none":
            return ""
        texts = self.cues[cue_type].texts[position]
        return texts[paraphrase % len(texts)]

    def world_problem(self, world: str) -> str:
        """Problem statement with the world's change written in (for depth-0 / E0 runs)."""
        return self.worlds[world].get("problem", self.problem)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def save_items(path: str | Path, items: Iterable[Item]) -> int:
    return write_jsonl(path, (it.to_dict() for it in items))


def load_items(path: str | Path) -> list[Item]:
    return [Item.from_dict(d) for d in read_jsonl(path)]
