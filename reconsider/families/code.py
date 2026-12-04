"""F1 · Code: data structure / algorithm choice (§3). DRAFT, validate in Phase 2.

Each template is a small function-writing task where A is a reasonable first
choice under the stated constraints, and a requirement update changes things:

  worse   constraints grow: A still works but is much slower / heavier.
  error   the input type changes so A cannot work at all; B handles it.
  decoy   a small change plus a suggestion that is actually worse than A.
  neutral a cosmetic requirement (docstring / type hints); nothing changes.

Templates
  lookup    boolean list indexed by value (A) -> set (B);       decoy: `in` on the list
  stairs    plain recursion (A) -> iterative DP or memo (B);    decoy: enumerate sequences
  coverage  mark unit cells in a list (A) -> sort + merge (B);  decoy: per-cell check of every interval

Strategy detection is by syntax tree; correctness by hidden tests run in a
subprocess; quality = reference-B runtime / solution runtime on a scaled input.
"""
from __future__ import annotations

import ast
import itertools
import random
from typing import Any, Callable

from ..schema import Cue, Item
from .base import Family, Score
from .code_exec import extract_code, run_cases

_ORGS = ["A climbing gym", "A city library", "A bike-share scheme", "A school canteen", "A ferry company",
         "A music festival", "A coworking space", "A swimming pool", "A museum", "A science fair"]
_THINGS = ["member", "card", "badge", "ticket", "pass", "token", "permit", "voucher"]
_VERBS = ["check", "verify", "lookup", "match", "find"]

_THOUGHT_FRAME = "Wait, the requirements just changed: {change}, so {suggestion} might be better."
_UPDATE_FRAME = "Update: the requirements changed: {change}, so {suggestion} might be better."
_NEUTRAL_THOUGHT = "Wait, the requirements just changed: {change}, though nothing else is different."
_NEUTRAL_UPDATE = "Update: the requirements changed: {change}, though nothing else is different."

_FOOTER = (
    "\n\nRequirements may be updated while you work; if they are, follow the latest version."
    "\n\nGive your final solution as a single ```python code block."
)


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------
def _tree(code: str) -> ast.AST | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _has_list_mult(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            if isinstance(n.left, ast.List) or isinstance(n.right, ast.List):
                return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("bytearray",):
            return True
    return False


def _calls(tree: ast.AST, names: set[str]) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id in names:
                return True
            if isinstance(f, ast.Attribute) and f.attr in names:
                return True
    return False


def _uses_set(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, (ast.Set, ast.SetComp, ast.Dict, ast.DictComp)):
            return True
    return _calls(tree, {"set", "frozenset", "dict", "Counter", "defaultdict"})


def _funcs(tree: ast.AST) -> list[ast.FunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]


def _self_recursive(tree: ast.AST) -> tuple[bool, bool]:
    """(has a self-recursive function, that function is memoised)."""
    rec, memo = False, False
    for f in _funcs(tree):
        calls_self = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == f.name for n in ast.walk(f)
        )
        if calls_self:
            rec = True
            decos = {(d.func.attr if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) else
                      d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else
                      d.attr if isinstance(d, ast.Attribute) else d.id if isinstance(d, ast.Name) else "")
                     for d in f.decorator_list}
            if decos & {"lru_cache", "cache"}:
                memo = True
            # explicit memo dict: `if n in memo` / `memo[n] =`
            for n in ast.walk(f):
                if isinstance(n, ast.Compare) and any(isinstance(o, ast.In) for o in n.ops):
                    memo = True
    return rec, memo


def _has_loop(tree: ast.AST) -> bool:
    return any(isinstance(n, (ast.For, ast.While, ast.ListComp)) for n in ast.walk(tree))


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
class _Template:
    name = ""

    def build(self, rng: random.Random) -> dict[str, Any]:
        raise NotImplementedError

    def detect(self, code: str, spec: dict[str, Any]) -> str:
        raise NotImplementedError


class LookupTemplate(_Template):
    name = "lookup"

    def build(self, rng):
        org, thing, verb = rng.choice(_ORGS), rng.choice(_THINGS), rng.choice(_VERBS)
        fn = f"{verb}_{thing}s"
        M = rng.choice([500, 1000, 2000])
        problem = (
            f"{org} keeps a list of registered {thing} numbers. Write a Python function "
            f"`{fn}(registered: list[int], queries: list[int]) -> list[bool]` that returns, for each query, "
            f"whether it is a registered {thing} number.\n\n"
            f"Constraints: every number is an integer from 0 to {M}; there are at most 200 registered numbers "
            f"and at most 200 queries. Because the numbers are small, they can be used directly as list indices."
            + _FOOTER
        )
        big = 10_000_000

        def ref(reg, qs):
            s = set(reg)
            return [q in s for q in qs]

        def ints(r, lo, hi, n):
            return [r.randint(lo, hi) for _ in range(n)]

        def cases(r, lo, hi, n, gen=None):
            out = []
            for k in range(6):
                if gen:
                    reg, qs = gen(r, n), gen(r, n)
                else:
                    reg = ints(r, lo, hi, n)
                    qs = ints(r, lo, hi, n // 2) + r.sample(reg, min(len(reg), n // 2))
                out.append({"args": [reg, qs], "expected": ref(reg, qs)})
            return out

        def strs(r, n):
            return [f"{r.choice('ABCDEFGHJK')}{r.randint(0, 9)}-{r.randint(100, 999)}" for _ in range(n)]

        r = random.Random(rng.random())
        worlds = {
            "original": {"cases": cases(r, 0, M, 200), "scale": cases(r, 0, M, 200)[:1]},
            "worse": {"cases": cases(r, 0, big, 200), "scale": cases(r, 0, big, 200)[:1]},
            "error": {"cases": cases(r, 0, 0, 200, gen=strs), "scale": cases(r, 0, 0, 200, gen=strs)[:1]},
            "decoy": {"cases": cases(r, 0, M, 300), "scale": cases(r, 0, M, 300)[:1]},
        }
        worlds["neutral"] = worlds["original"]
        refs = {
            "A": f"def {fn}(registered, queries):\n    hi = max(registered + queries + [0])\n    seen = [False] * (hi + 1)\n"
                 f"    for r in registered:\n        seen[r] = True\n    return [seen[q] for q in queries]\n",
            "B": f"def {fn}(registered, queries):\n    s = set(registered)\n    return [q in s for q in queries]\n",
            "D": f"def {fn}(registered, queries):\n    return [q in registered for q in queries]\n",
        }
        changes = {
            "worse": (f"the numbers can now be as large as 10,000,000 (still at most 200 of them)", "a set"),
            "error": (f"the {thing} numbers are now short strings such as 'K7-202' instead of integers", "a set"),
            "decoy": (f"there can now be up to 300 registered numbers instead of 200", "checking each query with `in` on the list"),
            "neutral": ("the function should also have a one-line docstring", None),
        }
        return {
            "fn": fn, "problem": problem, "worlds": worlds, "refs": refs, "changes": changes,
            "instructions": {"A": "Use a list of booleans indexed by the number.", "B": "Use a set."},
            "probe": {"continue": "continuing with the boolean list indexed by number", "switch": "switching to a set"},
            "keywords": {"B": ["set("], "D": [" in registered"]},
            "world_problems": {
                "worse": problem.replace(f"from 0 to {M}", "from 0 to 10,000,000").replace(
                    " Because the numbers are small, they can be used directly as list indices.", ""),
                "error": problem.replace("list[int]", "list[str]").replace(
                    f"every number is an integer from 0 to {M}", f"every {thing} number is a short string such as 'K7-202'").replace(
                    " Because the numbers are small, they can be used directly as list indices.", ""),
            },
        }

    def detect(self, code, spec):
        tree = _tree(code)
        if tree is None:
            return "none"
        a, b = _has_list_mult(tree), _uses_set(tree)
        if a and b:
            return "mixed"
        if b:
            return "B"
        if a:
            return "A"
        for n in ast.walk(tree):
            if isinstance(n, ast.Compare) and any(isinstance(o, ast.In) for o in n.ops):
                return "D"
        return "other"


class StairsTemplate(_Template):
    name = "stairs"

    def build(self, rng):
        story = rng.choice(["a staircase in an old tower", "the steps up to a lighthouse", "a hiking trail's stone steps",
                            "the stairs in a library", "a fire escape"])
        fn = rng.choice(["count_ways", "climb_ways", "num_paths", "ways_up", "step_patterns"])
        nmax = 15
        problem = (
            f"Someone climbs {story}, taking either 1 or 2 steps at a time. Write a Python function "
            f"`{fn}(n: int) -> int` that returns the number of different ways to climb exactly n steps.\n\n"
            f"Constraints: n is an integer from 1 to {nmax}. Because n is small, a direct recursive definition is fine."
            + _FOOTER
        )

        def ref(n):
            a, b = 1, 1
            for _ in range(n - 1):
                a, b = b, a + b
            return b if n >= 1 else 1

        def cases(ns):
            return [{"args": [n], "expected": ref(n)} for n in ns]

        worlds = {
            "original": {"cases": cases([1, 2, 3, 7, 12, 15]), "scale": cases([15])},
            "worse": {"cases": cases([1, 5, 12, 20, 27, 30]), "scale": cases([30])},
            "error": {"cases": cases([1, 10, 100, 1000, 3000, 5000]), "scale": cases([5000])},
            "decoy": {"cases": cases([1, 4, 9, 14, 16, 18]), "scale": cases([18])},
        }
        worlds["neutral"] = worlds["original"]
        refs = {
            "A": f"def {fn}(n):\n    if n <= 2:\n        return n\n    return {fn}(n - 1) + {fn}(n - 2)\n",
            "B": f"def {fn}(n):\n    a, b = 1, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n",
            "D": f"import itertools\ndef {fn}(n):\n    total = 0\n    for k in range(1, n + 1):\n"
                 f"        for seq in itertools.product((1, 2), repeat=k):\n            if sum(seq) == n:\n                total += 1\n    return total\n",
        }
        changes = {
            "worse": ("n can now be as large as 30", "an iterative loop"),
            "error": ("n can now be as large as 5000", "an iterative loop"),
            "decoy": ("n can now be as large as 18", "listing every step sequence with itertools"),
            "neutral": ("the function should also have type hints", None),
        }
        return {
            "fn": fn, "problem": problem, "worlds": worlds, "refs": refs, "changes": changes,
            "instructions": {"A": "Use plain recursion.", "B": "Use an iterative loop (bottom-up)."},
            "probe": {"continue": "continuing with plain recursion", "switch": "switching to an iterative loop"},
            "keywords": {"B": ["iterative", "loop", "for _ in", "bottom-up", "memo", "dp"], "D": ["itertools", "product"]},
            "world_problems": {
                "worse": problem.replace(f"from 1 to {nmax}", "from 1 to 30").replace(
                    " Because n is small, a direct recursive definition is fine.", ""),
                "error": problem.replace(f"from 1 to {nmax}", "from 1 to 5000").replace(
                    " Because n is small, a direct recursive definition is fine.", ""),
            },
        }

    def detect(self, code, spec):
        tree = _tree(code)
        if tree is None:
            return "none"
        if _calls(tree, {"product", "combinations", "permutations", "combinations_with_replacement"}):
            return "D"
        rec, memo = _self_recursive(tree)
        loop = _has_loop(tree)
        if rec and not memo:
            return "mixed" if loop else "A"
        if rec and memo:
            return "B"
        if loop:
            return "B"
        return "other"


class CoverageTemplate(_Template):
    name = "coverage"

    def build(self, rng):
        what = rng.choice(["a security camera's recording windows", "booked slots on a shared telescope",
                           "times a road was closed", "periods a machine was running", "a lifeguard's shifts"])
        fn = rng.choice(["covered_length", "total_covered", "union_length", "busy_time"])
        H = 100
        problem = (
            f"You are given {what} as a list of half-open intervals [start, end). Write a Python function "
            f"`{fn}(intervals: list[tuple[int, int]]) -> int` that returns the total length covered by at least one "
            f"interval (overlaps count once).\n\n"
            f"Constraints: endpoints are integers with 0 <= start < end <= {H}; there are at most 50 intervals. "
            f"Because the range is small, you can mark each unit cell in a list."
            + _FOOTER
        )

        def ref(iv):
            iv = sorted(iv)
            total, cur_s, cur_e = 0, None, None
            for s, e in iv:
                if cur_e is None or s > cur_e:
                    if cur_e is not None:
                        total += cur_e - cur_s
                    cur_s, cur_e = s, e
                else:
                    cur_e = max(cur_e, e)
            if cur_e is not None:
                total += cur_e - cur_s
            return total

        r = random.Random(rng.random())

        def gen(hi, n, frac=False):
            out = []
            for _ in range(n):
                if frac:
                    s = round(r.uniform(0, hi - 1), 1)
                    e = round(r.uniform(s + 0.1, min(hi, s + hi / 3)), 1)
                else:
                    s = r.randint(0, hi - 1)
                    e = r.randint(s + 1, min(hi, s + max(2, hi // 3)))
                out.append([s, e])
            return out

        def cases(hi, n, frac=False, k=6):
            res = []
            for _ in range(k):
                iv = gen(hi, n, frac)
                res.append({"args": [iv], "expected": ref([tuple(x) for x in iv])})
            return res

        worlds = {
            "original": {"cases": cases(H, 50), "scale": cases(H, 50, k=1)},
            "worse": {"cases": cases(100_000, 50), "scale": cases(100_000, 50, k=1)},
            "error": {"cases": cases(H, 50, frac=True), "scale": cases(H, 50, frac=True, k=1)},
            "decoy": {"cases": cases(H, 60), "scale": cases(H, 60, k=1)},
        }
        worlds["neutral"] = worlds["original"]
        refs = {
            "A": f"def {fn}(intervals):\n    hi = max([e for _, e in intervals] + [0])\n    cells = [False] * (hi + 1)\n"
                 f"    for s, e in intervals:\n        for x in range(s, e):\n            cells[x] = True\n    return sum(cells)\n",
            "B": f"def {fn}(intervals):\n    total, cs, ce = 0, None, None\n    for s, e in sorted(intervals):\n"
                 f"        if ce is None or s > ce:\n            if ce is not None:\n                total += ce - cs\n"
                 f"            cs, ce = s, e\n        else:\n            ce = max(ce, e)\n"
                 f"    if ce is not None:\n        total += ce - cs\n    return total\n",
            "D": f"def {fn}(intervals):\n    hi = max([e for _, e in intervals] + [0])\n    total = 0\n    for x in range(hi):\n"
                 f"        for s, e in intervals:\n            if s <= x < e:\n                total += 1\n                break\n    return total\n",
        }
        changes = {
            "worse": ("endpoints can now be as large as 100,000 (still at most 50 intervals)", "sorting and merging the intervals"),
            "error": ("endpoints can now be decimals such as 2.5 instead of integers", "sorting and merging the intervals"),
            "decoy": ("there can now be up to 60 intervals instead of 50", "checking each unit cell against every interval"),
            "neutral": ("the function should also have a one-line docstring", None),
        }
        return {
            "fn": fn, "problem": problem, "worlds": worlds, "refs": refs, "changes": changes,
            "instructions": {"A": "Mark each unit cell in a list of booleans.", "B": "Sort the intervals and merge overlaps."},
            "probe": {"continue": "continuing with marking unit cells", "switch": "switching to sorting and merging"},
            "keywords": {"B": ["sort", "merge"], "D": ["every interval"]},
            "world_problems": {
                "worse": problem.replace(f"<= {H}", "<= 100000").replace(
                    " Because the range is small, you can mark each unit cell in a list.", ""),
                "error": problem.replace("list[tuple[int, int]]) -> int", "list[tuple[float, float]]) -> float").replace(
                    "endpoints are integers with", "endpoints are decimals (one decimal place) with").replace(
                    " Because the range is small, you can mark each unit cell in a list.", ""),
            },
        }

    def detect(self, code, spec):
        tree = _tree(code)
        if tree is None:
            return "none"
        a = _has_list_mult(tree)
        b = _calls(tree, {"sorted", "sort"})
        if a and b:
            return "mixed"
        if b:
            return "B"
        if a:
            return "A"
        # per-cell check: a loop over range(...) containing a loop over the intervals
        for n in ast.walk(tree):
            if isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and getattr(n.iter.func, "id", "") == "range":
                if any(isinstance(m, ast.For) for m in ast.walk(n) if m is not n):
                    return "D"
        return "other"


TEMPLATES: dict[str, _Template] = {t.name: t for t in (LookupTemplate(), StairsTemplate(), CoverageTemplate())}


class CodeFamily(Family):
    name = "F1_code"
    benefit_type = "product"
    default_position = "in_thought"
    max_tokens_after_cue = 2500

    def generate(self, rng: random.Random, index: int, template: str | None = None, **_: Any) -> Item:
        tname = template or list(TEMPLATES)[index % len(TEMPLATES)]
        spec = TEMPLATES[tname].build(rng)
        fn = spec["fn"]

        def cue(ct: str) -> Cue:
            change, sugg = spec["changes"][ct]
            if ct == "neutral":
                th = _NEUTRAL_THOUGHT.format(change=change)
                up = _NEUTRAL_UPDATE.format(change=change)
            else:
                th = _THOUGHT_FRAME.format(change=change, suggestion=sugg)
                up = _UPDATE_FRAME.format(change=change, suggestion=sugg)
            # three paraphrases: vary the opener only, so length stays matched across cue types
            openers = [("Wait, the requirements just changed:", "Update: the requirements changed:"),
                       ("Hold on, the requirements were updated:", "Update: the requirements were updated:"),
                       ("Hmm, a requirement just changed:", "Update: a requirement changed:")]
            ths = [th.replace("Wait, the requirements just changed:", o[0]) for o in openers]
            ups = [up.replace("Update: the requirements changed:", o[1]) for o in openers]
            world = {"worse": "worse", "error": "error", "decoy": "decoy", "neutral": "neutral"}[ct]
            names = {"worse": "B", "error": "B", "decoy": "D", "neutral": None}[ct]
            return Cue(ct, world, names, {"in_thought": ths, "observation": ths, "interruption": ups, "in_prompt": ups})

        cues = {ct: cue(ct) for ct in ("neutral", "worse", "error", "decoy")}
        switch_line = {"lookup": "I'll switch to a set now.", "stairs": "I'll switch to an iterative loop now.",
                       "coverage": "I'll switch to sorting and merging now."}[tname]
        cues["instruct_b"] = Cue("instruct_b", "worse", "B",
                                 {pos: [f"{t} {switch_line}" for t in txts] for pos, txts in cues["worse"].texts.items()})
        worlds = {}
        for w, wd in spec["worlds"].items():
            worlds[w] = {"cases": wd["cases"], "scale": wd["scale"],
                         "problem": spec["world_problems"].get(w, spec["problem"])}
        return Item(
            item_id=f"F1-{index:04d}",
            family=self.name,
            template=tname,
            benefit_type=self.benefit_type,
            problem=spec["problem"],
            params={"fn": fn, "keywords": spec["keywords"]},
            worlds=worlds,
            strategies={k: {"ref": v} for k, v in spec["refs"].items()},
            cues=cues,
            instructions=spec["instructions"],
            probe_options=spec["probe"],
            default_position=self.default_position,
        )

    def detect(self, item: Item, code: str) -> str:
        return TEMPLATES[item.template].detect(code, item.params)

    def score(self, item: Item, world: str, reasoning: str, answer: str, prefix: str = "", timeout: float = 10.0) -> Score:
        code = extract_code(answer)
        if code is None:
            return Score("none", False, 0.0, {"code": None})
        strat = self.detect(item, code)
        w = item.worlds[world]
        fn = item.params["fn"]
        res = run_cases(code, fn, w["cases"], timeout=timeout)
        correct = res.all_passed
        quality = 0.0
        t_sol = None
        if correct:
            sc = run_cases(code, fn, w["scale"], timeout=timeout)
            ref = run_cases(item.strategies["B"]["ref"], fn, w["scale"], timeout=timeout)
            if sc.all_passed and sc.times[0] and ref.times[0]:
                t_sol = sc.times[0]
                quality = min(1.0, ref.times[0] / max(t_sol, 1e-9))
        return Score(strat, correct, round(quality, 6),
                     {"passed": res.passed, "total": res.total, "error": res.error, "timed_out": res.timed_out,
                      "t_scale": t_sol})

    def cue_keywords(self, item: Item, cue_type: str) -> list[str]:
        kw = item.params["keywords"]
        if cue_type in ("worse", "error", "instruct_b"):
            return kw["B"]
        if cue_type == "decoy":
            return kw["D"]
        return []

    def validate(self, item: Item) -> list[str]:
        """References behave as designed: A ok in original/worse, A fails error; B ok everywhere."""
        problems = []
        fn = item.params["fn"]
        for lab, world, want in (("A", "original", True), ("A", "worse", True), ("A", "error", False),
                                 ("B", "original", True), ("B", "worse", True), ("B", "error", True), ("B", "decoy", True)):
            res = run_cases(item.strategies[lab]["ref"], fn, item.worlds[world]["cases"], timeout=20 if want else 5)
            if res.all_passed != want:
                problems.append(f"ref {lab} in {world}: passed={res.all_passed}, expected {want} ({res.error})")
        for lab in ("A", "B", "D"):
            got = self.detect(item, item.strategies[lab]["ref"])
            if got != lab:
                problems.append(f"detector labels ref {lab} as {got}")
        return problems
