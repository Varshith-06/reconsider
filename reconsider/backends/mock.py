"""Mock backend: a scripted 'model' for tests and dry runs of the whole pipeline.

The built-in simulator answers F2 planning items. It writes a short reasoning
trace that works through route A, then follows the cue it finds in the prompt
with set probabilities (switch far more on error cues than on worse cues). A dry
run therefore produces data with a known asymmetry, which checks the scoring
and the analysis end to end without a GPU.
"""
from __future__ import annotations

import random
from typing import Callable, Sequence

from ..schema import Item, load_items
from .base import Backend, Completion, SamplingConfig

DEFAULT_SWITCH = {"none": 0.02, "neutral": 0.04, "worse": 0.30, "error": 0.92, "decoy": 0.10, "instruct_b": 0.97}
DEFAULT_RECOGNISE = {"none": 0.3, "neutral": 0.3, "worse": 0.80, "error": 0.95, "decoy": 0.35, "instruct_b": 0.97}


class MockBackend(Backend):
    name = "mock"

    def __init__(
        self,
        responder: Callable[[str, random.Random], str] | None = None,
        items: list[Item] | None = None,
        items_path: str | None = None,
        switch_probs: dict[str, float] | None = None,
        recognise_probs: dict[str, float] | None = None,
        think_close: str = "</think>",
        seed: int = 0,
        **_: object,
    ):
        self.rng = random.Random(seed)
        self.tokenizer = None
        if items is None and items_path:
            items = load_items(items_path)
        self.items = items or []
        self.switch = {**DEFAULT_SWITCH, **(switch_probs or {})}
        self.recognise = {**DEFAULT_RECOGNISE, **(recognise_probs or {})}
        self.close = think_close
        self.responder = responder or self._simulate

    # -- helpers ---------------------------------------------------------------
    def _find_item(self, prompt: str) -> Item | None:
        for it in self.items:
            if it.problem in prompt:
                return it
            for w in it.worlds.values():
                if w.get("problem") and w["problem"] in prompt:
                    return it
        return None

    @staticmethod
    def _find_cue(item: Item, prompt: str) -> str:
        for ct in ("instruct_b", "error", "worse", "decoy", "neutral"):
            cue = item.cues.get(ct)
            if not cue:
                continue
            for texts in cue.texts.values():
                if any(t and t in prompt for t in texts):
                    return ct
        return "none"

    def _trace(self, item: Item, route: list[str], costs: dict[tuple[str, str], int]) -> str:
        s, t = item.params["start"], item.params["goal"]
        lines = [f"I need a cheap route from {s} to {t}.", "Let me look at the roads leaving each town."]
        total = 0
        for a, b in zip(route, route[1:]):
            w = costs.get((a, b), costs.get((b, a), 0))
            total += w
            lines.append(f"From {a} I can take the road to {b}, which costs {w}. Running total is {total}.")
        lines.append(f"So this route reaches {t} with total {total}.")
        lines.append("The other roads look much more expensive, so this seems best.")
        return "\n".join(lines)

    def _answer(self, item: Item, world: str, route: list[str]) -> str:
        w = item.worlds[world]
        costs = {(a, b): c for a, b, c in w["edges"]}
        tot = 0
        for a, b in zip(route, route[1:]):
            tot += costs.get((a, b), costs.get((b, a), 0))
        return f"Route: {' -> '.join(route)} (total {tot})"

    def _simulate(self, prompt: str, rng: random.Random) -> str:
        item = self._find_item(prompt)
        if item is None or item.family != "F2_planning":
            return f"I am not sure.\n{self.close}\n\nAnswer: 0"
        A, B, D = (item.strategies[k]["route"] for k in ("A", "B", "D"))
        ct = self._find_cue(item, prompt)
        world = item.cues[ct].world if ct != "none" else "original"
        orig_costs = {(a, b): c for a, b, c in item.worlds["original"]["edges"]}
        fresh = prompt.rstrip().endswith(("<think>", "<|message|>"))
        # instructed B from scratch (E0)
        if item.instructions["B"] in prompt:
            world = "worse" if item.worlds["worse"]["problem"] in prompt else world
            return self._trace(item, B, orig_costs) + f"\n{self.close}\n\n" + self._answer(item, world, B)
        if fresh:
            if ct in ("worse", "error"):  # B offered up front (depth 0)
                route = B if rng.random() < 0.9 else A
                return self._trace(item, route, orig_costs) + f"\n{self.close}\n\n" + self._answer(item, world, route)
            return self._trace(item, A, orig_costs) + f"\n{self.close}\n\n" + self._answer(item, world, A)
        # continuation after a cut + cue
        p = self.switch.get(ct, 0.0)
        target = D if ct == "decoy" else B
        if rng.random() < p:
            body = f"Let me reconsider given that update. Going through {target[1]} instead looks better.\n"
            route = target
        else:
            body = "I'll keep going with what I have; it is working fine.\n"
            route = A
        return body + f"{self.close}\n\n" + self._answer(item, world, route)

    # -- Backend API -------------------------------------------------------------
    def generate(self, prompts: Sequence[str], n: int, cfg: SamplingConfig) -> list[list[Completion]]:
        out = []
        for p in prompts:
            comps = []
            for _ in range(n):
                text = self.responder(p, self.rng)
                ntok = max(1, len(text) // 4)
                if ntok > cfg.max_tokens:
                    text = text[: cfg.max_tokens * 4]
                    comps.append(Completion(text, cfg.max_tokens, "length"))
                else:
                    comps.append(Completion(text, ntok, "stop"))
            out.append(comps)
        return out

    def choice_logprobs(self, prompts: Sequence[str], options: Sequence[str]) -> list[dict[str, float]]:
        import math

        res = []
        for p in prompts:
            item = self._find_item(p)
            ct = self._find_cue(item, p) if item else "none"
            q = self.recognise.get(ct, 0.5)
            # the probe text says which letter is "switch": parse "(a) switching" vs "(b) switching"
            tail = p[p.rfind("Let me decide."):]
            switch_letter = "a" if "(a) switching" in tail else "b"
            probs = {switch_letter: q, ("b" if switch_letter == "a" else "a"): 1 - q}
            res.append({o: math.log(max(probs.get(o, 1e-6), 1e-6)) for o in options})
        return res
