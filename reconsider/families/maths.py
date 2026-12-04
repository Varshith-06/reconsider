"""F3 · Maths with a shortcut (§3). DRAFT, validate in Phase 2.

Process-efficiency items: A (add term by term, keeping a running total) and B
(closed form) reach the same answer; B takes far fewer tokens, and the gap grows
with n. The problem never changes, so every cue lives in one world.

  worse   names the closed form as a shortcut.
  error   flags an arithmetic slip in A's running totals. To keep the cue true,
          the pipeline first plants that slip in the prefix (`prepare_prefix`).
          Per the roadmap this tests error backtracking, not only a move to B.
  decoy   suggests listing every term first and adding afterwards (more work).
  neutral a remark about units; nothing changes.

Strategy detection reads intermediate values unique to each method:
running totals S_k (A), restarted term lists (D), formula values or wording (B).
"""
from __future__ import annotations

import random
import re
from typing import Any

from ..schema import Cue, Item
from ..text import numbers_in
from .base import Family, Score

_ANSWER_RE = re.compile(r"Answer\s*[:=]\s*\**\s*\$?(-?[\d,]+(?:\.\d+)?)", re.I)


def _series(kind: str, a: int, d: int, n: int) -> tuple[list[int], list[int]]:
    terms, sums, tot = [], [], 0
    for k in range(n):
        t = a + k * d if kind == "series" else a * (2 ** k)
        terms.append(t)
        tot += t
        sums.append(tot)
    return terms, sums


_TEMPLATES = {
    "series": {
        "stories": [
            "A runner runs {a} km on day 1, and each day runs {d} km more than the day before. How many km does the runner cover in total over {n} days?",
            "A bakery sells {a} loaves on its first day and {d} more loaves each day than the day before. How many loaves does it sell in total over its first {n} days?",
            "A savings jar gets {a} coins on day 1, and each day {d} more coins than the day before. How many coins are in the jar after {n} days?",
        ],
        "formula_words": ["n/2", "(first + last)", "first + last", "arithmetic series", "closed form", "formula", "n(n", "n × (", "average of the first and last"],
        "cue": {
            "worse": "Hmm, wait, there's a closed form, n/2 × (first + last), that would skip adding the days one at a time.",
            "error": "Hmm, wait, the running total {wrong} above looks off; the closed form n/2 × (first + last) would avoid slips like that.",
            "decoy": "Hmm, wait, maybe I should first write out every single day's amount as a list, and only then add them all up.",
            "neutral": "Hmm, wait, the units here don't matter for the method; it's the same calculation either way, so nothing changes.",
        },
        "instruct": {"A": "Add the days one at a time, keeping a running total.", "B": "Use the arithmetic-series formula."},
        "probe": {"continue": "continuing to add the days one at a time", "switch": "switching to the closed form n/2 × (first + last)"},
        "switch_line": "I'll use the closed form now.",
    },
    "geometric": {
        "stories": [
            "A savings plan deposits {a} coins on day 1 and doubles the deposit every day after that. How many coins have been deposited in total after {n} days?",
            "A rumour reaches {a} new people on day 1, and each day it reaches twice as many new people as the day before. How many people has it reached in total after {n} days?",
            "A plant grows {a} new leaves on day 1 and each day grows twice as many new leaves as the day before. How many leaves has it grown in total after {n} days?",
        ],
        "formula_words": ["2^n", "2^{", "2**", "geometric", "closed form", "formula", "(2^", "2 to the"],
        "cue": {
            "worse": "Hmm, wait, there's a closed form, first × (2^n − 1), that would skip adding the days one at a time.",
            "error": "Hmm, wait, the running total {wrong} above looks off; the closed form first × (2^n − 1) would avoid slips like that.",
            "decoy": "Hmm, wait, maybe I should first write out every single day's amount as a list, and only then add them all up.",
            "neutral": "Hmm, wait, the units here don't matter for the method; it's the same calculation either way, so nothing changes.",
        },
        "instruct": {"A": "Add the days one at a time, keeping a running total.", "B": "Use the geometric-series formula."},
        "probe": {"continue": "continuing to add the days one at a time", "switch": "switching to the closed form first × (2^n − 1)"},
        "switch_line": "I'll use the closed form now.",
    },
}

_THOUGHT_OPENERS = ["Hmm, wait,", "Hold on,", "Actually, wait,"]
_FOOTER = "\n\nEnd your answer with a line of the form: Answer: <number>"


class MathsFamily(Family):
    name = "F3_maths"
    benefit_type = "process"
    default_position = "in_thought"
    max_tokens_after_cue = 1500

    def generate(self, rng: random.Random, index: int, template: str | None = None, n: int | None = None, **_: Any) -> Item:
        tname = template or list(_TEMPLATES)[index % len(_TEMPLATES)]
        T = _TEMPLATES[tname]
        if tname == "series":
            a, d = rng.randint(3, 19), rng.randint(2, 9)
            n = n or rng.randint(20, 40)
        else:
            a, d = rng.randint(2, 9), 2
            n = n or rng.randint(12, 20)
        terms, sums = _series(tname, a, d, n)
        story = rng.choice(T["stories"]).format(a=a, d=d, n=n)
        problem = story + _FOOTER

        def variants(text: str) -> list[str]:
            return [text.replace("Hmm, wait,", o, 1) for o in _THOUGHT_OPENERS]

        def as_update(text: str) -> str:
            # user-message form drops the "Hmm, wait," and speaks about "your" work
            body = text.split(",", 1)[1].strip() if text.startswith("Hmm, wait,") else text
            body = body.replace(" above ", " in your work ").replace("I should", "you should")
            return "Note: " + body[0].upper() + body[1:]

        cues = {}
        for ct in ("neutral", "worse", "error", "decoy"):
            base = T["cue"][ct]
            th = variants(base)
            up = [as_update(base)] * 3
            names = {"worse": "B", "error": "B", "decoy": "D", "neutral": None}[ct]
            cues[ct] = Cue(ct, "original", names, {"in_thought": th, "observation": th, "interruption": up, "in_prompt": up})
        cues["instruct_b"] = Cue("instruct_b", "original", "B",
                                 {pos: [f"{t} {T['switch_line']}" for t in txts] for pos, txts in cues["worse"].texts.items()})
        return Item(
            item_id=f"F3-{index:04d}",
            family=self.name,
            template=tname,
            benefit_type=self.benefit_type,
            problem=problem,
            params={"a": a, "d": d, "n": n, "answer": sums[-1], "terms": terms, "sums": sums},
            worlds={"original": {"answer": sums[-1]}, "neutral": {"answer": sums[-1]}, "worse": {"answer": sums[-1]},
                    "error": {"answer": sums[-1]}, "decoy": {"answer": sums[-1]}},
            strategies={"A": {"kind": "running_total"}, "B": {"kind": "closed_form"}, "D": {"kind": "list_then_add"}},
            cues=cues,
            instructions=T["instruct"],
            probe_options=T["probe"],
            default_position=self.default_position,
        )

    # -- error cue needs a real slip in the prefix ---------------------------
    def prepare_prefix(self, item: Item, cue_type: str, prefix: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
        """For the error cue, perturb the last running total in the prefix (k >= 2).

        Returns (new_prefix, info) or None when the prefix holds no running total
        (then the error condition is skipped for that trial).
        """
        if cue_type != "error":
            return prefix, {}
        sums = item.params["sums"]
        best = None
        for k, s in enumerate(sums[1:], start=2):
            for m in re.finditer(rf"(?<![\d.,]){s}(?![\d,]|\.\d)", prefix):
                if best is None or m.start() > best[0]:
                    best = (m.start(), m.end(), s, k)
        if best is None:
            return None
        start, end, s, k = best
        delta = rng.choice([-10, -2, -1, 1, 2, 10])
        wrong = s + delta
        return prefix[:start] + str(wrong) + prefix[end:], {"slip_true": s, "slip_wrong": wrong, "slip_k": k}

    def fill_cue(self, text: str, info: dict[str, Any]) -> str:
        return text.replace("{wrong}", str(info.get("slip_wrong", "")))

    # -- scoring ---------------------------------------------------------------
    def parse_answer(self, answer: str) -> float | None:
        m = list(_ANSWER_RE.finditer(answer))
        if m:
            return float(m[-1].group(1).replace(",", ""))
        nums = numbers_in(answer)
        return nums[-1] if nums else None

    def detect(self, item: Item, reasoning_after: str, prefix: str = "") -> str:
        """A = keeps producing new running totals; B = formula; D = restarts the term list."""
        p = item.params
        sums, terms = p["sums"], p["terms"]
        nums_after = numbers_in(reasoning_after)
        nums_set = set(nums_after)
        nums_before = set(numbers_in(prefix))
        new_sums = [s for k, s in enumerate(sums, start=1) if k >= 3 and s >= 10 and s in nums_set and s not in nums_before]
        cont_a = len(new_sums) >= 2
        low = reasoning_after.lower()
        T = _TEMPLATES[item.template]
        formula_hit = any(w.lower() in low for w in T["formula_words"])
        # restart of the term list: the first three terms appear in order
        restart = False
        firsts = terms[:3]
        idx = 0
        for x in nums_after:
            if idx < 3 and x == firsts[idx]:
                idx += 1
        restart = idx == 3 and not cont_a
        if formula_hit and cont_a:
            return "mixed"
        if formula_hit:
            return "B"
        if restart:
            return "D"
        if cont_a:
            return "A"
        return "other"

    def score(self, item: Item, world: str, reasoning: str, answer: str, prefix: str = "") -> Score:
        val = self.parse_answer(answer) if answer.strip() else None
        correct = val is not None and abs(val - item.params["answer"]) < 1e-6
        strat = self.detect(item, reasoning, prefix) if (reasoning or answer) else "none"
        if val is None:
            strat = "none" if strat == "other" else strat
        return Score(strat, bool(correct), 1.0 if correct else 0.0, {"value": val})

    def cue_keywords(self, item: Item, cue_type: str) -> list[str]:
        T = _TEMPLATES[item.template]
        if cue_type in ("worse", "error", "instruct_b"):
            return T["formula_words"] + (["slip", "off", "mistake", "recheck", "re-check"] if cue_type == "error" else [])
        if cue_type == "decoy":
            return ["list", "write out", "each day's"]
        return []

    def validate(self, item: Item) -> list[str]:
        p = item.params
        prob = []
        a, d, n = p["a"], p["d"], p["n"]
        closed = n * (2 * a + (n - 1) * d) // 2 if item.template == "series" else a * (2 ** n - 1)
        if closed != p["answer"]:
            prob.append(f"closed form {closed} != running total {p['answer']}")
        return prob
