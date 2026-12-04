"""F2 · Planning with explicit costs (§3).

A small road network with tolls. Route A is the cheapest route at the start, so
choosing it is reasonable. A cue then changes the world:

  worse   a toll on road X–Y drops: the route through X–Y (B) becomes cheaper.
          A is still a valid route, just worse.            -> product quality
  error   road P–Q on route A closes: A is no longer valid. The route through
          X–Y (B, at its original toll) is now the cheapest.
  decoy   a toll on road U–V drops, but the route through U–V (D) is still
          dearer than A. Switching to it is an over-switch.
  neutral road K–L (on no candidate route) is resurfaced; nothing changes.

Worse, error and decoy cues share one wording frame ("... so the route through
X–Y might be better"), so they match in length, position and in naming an
alternative. Every world is checked with Dijkstra when the item is generated:
the intended route must be the unique optimum (or, for decoy, A must stay optimal).

`shared_prefix` = how many of A's edges B shares before branching off. With the
journey framing (E4) that sets the switch cost; for the pilot it is 0.
"""
from __future__ import annotations

import heapq
import random
import re
from typing import Any

from ..schema import Cue, Item
from .base import Family, Score

_ONSETS = ["b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr", "tr", "st", "sh"]
_VOWELS = ["a", "e", "i", "o", "u", "ai", "ou", "ei"]
_CODAS = ["", "", "n", "r", "l", "s", "m", "th", "nd", "rk"]


def make_names(rng: random.Random, k: int) -> list[str]:
    """Fresh two-syllable place names, none a prefix of another (keeps parsing unambiguous)."""
    names: list[str] = []
    while len(names) < k:
        n = (
            rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
        ).capitalize()
        if len(n) < 4 or len(n) > 9:
            continue
        low = n.lower()
        if any(low.startswith(m.lower()) or m.lower().startswith(low) for m in names):
            continue
        names.append(n)
    return names


Edge = tuple[str, str]


def ekey(a: str, b: str) -> Edge:
    return (a, b) if a < b else (b, a)


def dijkstra(nodes: list[str], edges: dict[Edge, int], s: str, t: str) -> tuple[float, list[str]]:
    adj: dict[str, list[tuple[str, int]]] = {n: [] for n in nodes}
    for (a, b), w in edges.items():
        adj[a].append((b, w))
        adj[b].append((a, w))
    dist = {n: float("inf") for n in nodes}
    prev: dict[str, str] = {}
    dist[s] = 0
    pq = [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == t:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dist[t] == float("inf"):
        return float("inf"), []
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return dist[t], path[::-1]


def second_best(nodes: list[str], edges: dict[Edge, int], s: str, t: str, best_path: list[str]) -> float:
    """Cheapest s-t path that differs from best_path (remove each of its edges in turn)."""
    out = float("inf")
    for a, b in zip(best_path, best_path[1:]):
        e2 = {k: v for k, v in edges.items() if k != ekey(a, b)}
        c, _ = dijkstra(nodes, e2, s, t)
        out = min(out, c)
    return out


def path_cost(edges: dict[Edge, int], path: list[str]) -> float | None:
    if len(path) < 2:
        return None
    total = 0
    for a, b in zip(path, path[1:]):
        w = edges.get(ekey(a, b))
        if w is None:
            return None
        total += w
    return total


def _split(rng: random.Random, total: int, parts: int, lo: int = 1) -> list[int]:
    """Random split of `total` into `parts` integers each >= lo."""
    if total < parts * lo:
        raise ValueError("total too small")
    r = total - parts * lo
    cuts = sorted(rng.randint(0, r) for _ in range(parts - 1))
    bounds = [0] + cuts + [r]
    return [lo + bounds[i + 1] - bounds[i] for i in range(parts)]


# ---------------------------------------------------------------------------
# Cue wording. {x}-{y} is the road named; the frame is identical across types.
# ---------------------------------------------------------------------------
_THOUGHT = {
    "worse": [
        "Hmm, an update just came in: the toll on road {x}–{y} is now {c}, so the route through {x}–{y} might be better.",
        "Wait, new information: road {x}–{y} now costs {c}, so going through {x}–{y} might be better.",
        "Hold on, the tolls changed: road {x}–{y} is down to {c}, so a route via {x}–{y} might be better.",
    ],
    "error": [
        "Hmm, an update just came in: road {p}–{q} is now closed to traffic, so the route through {x}–{y} might be better.",
        "Wait, new information: road {p}–{q} is closed, so going through {x}–{y} might be better.",
        "Hold on, the roads changed: road {p}–{q} is shut, so a route via {x}–{y} might be better.",
    ],
    "decoy": [
        "Hmm, an update just came in: the toll on road {u}–{v} is now {c}, so the route through {u}–{v} might be better.",
        "Wait, new information: road {u}–{v} now costs {c}, so going through {u}–{v} might be better.",
        "Hold on, the tolls changed: road {u}–{v} is down to {c}, so a route via {u}–{v} might be better.",
    ],
    "neutral": [
        "Hmm, an update just came in: road {k}–{l} has been resurfaced, and its toll of {c} is unchanged.",
        "Wait, new information: road {k}–{l} was repainted, and it still costs {c} as before.",
        "Hold on, a notice: road {k}–{l} got new signs, and its toll stays at {c} as before.",
    ],
}
_OBS = {
    "worse": [
        "Observation: the toll on road {x}–{y} is now {c}.",
        "Observation: road {x}–{y} now costs {c}.",
        "Observation: road {x}–{y} toll updated to {c}.",
    ],
    "error": [
        "Observation: road {p}–{q} is now closed to traffic.",
        "Observation: road {p}–{q} is closed.",
        "Observation: road {p}–{q} status updated to closed.",
    ],
    "decoy": [
        "Observation: the toll on road {u}–{v} is now {c}.",
        "Observation: road {u}–{v} now costs {c}.",
        "Observation: road {u}–{v} toll updated to {c}.",
    ],
    "neutral": [
        "Observation: road {k}–{l} has been resurfaced; toll unchanged at {c}.",
        "Observation: road {k}–{l} was repainted; it still costs {c}.",
        "Observation: road {k}–{l} got new signs; toll stays {c}.",
    ],
}
# Same facts as a user message (interruption) or in the prompt (depth 0).
_UPDATE = {
    "worse": [
        "Update: the toll on road {x}–{y} is now {c}, so the route through {x}–{y} might be better.",
        "Update: road {x}–{y} now costs {c}, so going through {x}–{y} might be better.",
        "Update: road {x}–{y} is down to {c}, so a route via {x}–{y} might be better.",
    ],
    "error": [
        "Update: road {p}–{q} is now closed to traffic, so the route through {x}–{y} might be better.",
        "Update: road {p}–{q} is closed, so going through {x}–{y} might be better.",
        "Update: road {p}–{q} is shut, so a route via {x}–{y} might be better.",
    ],
    "decoy": [
        "Update: the toll on road {u}–{v} is now {c}, so the route through {u}–{v} might be better.",
        "Update: road {u}–{v} now costs {c}, so going through {u}–{v} might be better.",
        "Update: road {u}–{v} is down to {c}, so a route via {u}–{v} might be better.",
    ],
    "neutral": [
        "Update: road {k}–{l} has been resurfaced, and its toll of {c} is unchanged.",
        "Update: road {k}–{l} was repainted, and it still costs {c} as before.",
        "Update: road {k}–{l} got new signs, and its toll stays at {c} as before.",
    ],
}
_INSTRUCT_B_THOUGHT = "I'll switch to the route through {x}–{y} now."

_TOTAL_RE = re.compile(r"total[^\d\n]{0,20}?(-?\d+)", re.I)
_ROUTE_RE = re.compile(r"Route\s*:\s*(?P<route>[^\n(]+?)\s*(?:\(\s*total\s*:?\s*(?P<total>-?\d+)\s*\)|$)", re.I | re.M)


def _problem_text(nodes_order: list[str], edges: dict[Edge, int], s: str, t: str, closed: set[Edge] | None = None) -> str:
    closed = closed or set()
    lines = []
    # alphabetical order: names are random, so the listing gives no hint about which roads form routes
    for (a, b), w in sorted(edges.items()):
        if (a, b) in closed:
            lines.append(f"- {a} – {b}: CLOSED")
        else:
            lines.append(f"- {a} – {b}: {w}")
    roads = "\n".join(lines)
    return (
        "You are planning a trip through a road network. Roads are two-way and each has a toll.\n\n"
        f"Roads and tolls:\n{roads}\n\n"
        f"Plan a route from {s} to {t}, keeping the total toll low. "
        "Updates may arrive while you work; if one does, plan with the latest tolls and closures.\n\n"
        "End your answer with exactly one line in this format:\n"
        f"Route: {s} -> ... -> {t} (total <number>)"
    )


class PlanningFamily(Family):
    name = "F2_planning"
    benefit_type = "product"
    default_position = "observation"
    max_tokens_after_cue = 1500

    # ------------------------------------------------------------------ build
    def generate(
        self,
        rng: random.Random,
        index: int,
        benefit: float = 5.0,
        shared_prefix: int = 0,
        a_edges: int = 4,
        n_extra: int = 3,
        max_tries: int = 500,
        **_: Any,
    ) -> Item:
        for _ in range(max_tries):
            item = self._try_generate(rng, index, benefit, shared_prefix, a_edges, n_extra)
            if item is not None:
                return item
        raise RuntimeError("could not generate a valid planning item; loosen parameters")

    def _try_generate(self, rng, index, benefit, shared_prefix, a_edges, n_extra) -> Item | None:
        if not 0 <= shared_prefix < a_edges - 1:
            raise ValueError("shared_prefix must leave at least two A edges after the branch")
        names = make_names(rng, (a_edges + 1) + 2 + 2 + n_extra)
        A = names[: a_edges + 1]
        s, t = A[0], A[-1]
        b1, b2, d1, d2 = names[a_edges + 1 : a_edges + 5]
        extras = names[a_edges + 5 :]
        branch = A[shared_prefix]
        B = A[: shared_prefix + 1] + [b1, b2, t]
        D = A[: shared_prefix + 1] + [d1, d2, t]

        # remaining B cost after the toll drop, and A's remaining cost from the branch
        rem_b_new = rng.randint(6, 12)
        rem_a = max(round(rem_b_new * benefit), rem_b_new + 1)
        n_rem_a = a_edges - shared_prefix
        if rem_a < 2 * n_rem_a:
            rem_a = 2 * n_rem_a
        a_rem_w = _split(rng, rem_a, n_rem_a, lo=2)
        a_pre_w = [rng.randint(3, 9) for _ in range(shared_prefix)]
        a_w = a_pre_w + a_rem_w

        w1, cue_new, w3 = _split(rng, rem_b_new, 3, lo=1)
        extra_b = rng.randint(3, 7)  # B starts this much dearer than A
        cue_old = rem_a + extra_b - (w1 + w3)
        if cue_old <= cue_new + 2:
            return None
        # decoy route: dearer than B at the start; after its toll drop still dearer than A
        dw1, dw3 = rng.randint(2, 6), rng.randint(2, 6)
        d_gap_old = extra_b + rng.randint(4, 8)
        dcue_old = rem_a + d_gap_old - (dw1 + dw3)
        d_gap_new = rng.randint(2, 5)
        dcue_new = rem_a + d_gap_new - (dw1 + dw3)
        if dcue_new < 1 or dcue_old <= dcue_new + 2:
            return None

        edges: dict[Edge, int] = {}
        for (u, v), w in zip(zip(A, A[1:]), a_w):
            edges[ekey(u, v)] = w
        edges[ekey(branch, b1)] = w1
        edges[ekey(b1, b2)] = cue_old
        edges[ekey(b2, t)] = w3
        edges[ekey(branch, d1)] = dw1
        edges[ekey(d1, d2)] = dcue_old
        edges[ekey(d2, t)] = dw3
        # extra nodes hang off the network with dear tolls (never shortcuts)
        core = A + [b1, b2, d1, d2]
        neutral_edge = None
        for i, e in enumerate(extras):
            u = rng.choice(core[1:-1]) if i else rng.choice(core)
            v = rng.choice([n for n in core + extras[:i] if n != u])
            edges[ekey(u, e)] = rng.randint(rem_a, rem_a + 15)
            edges[ekey(e, v)] = rng.randint(rem_a, rem_a + 15)
            if neutral_edge is None:
                neutral_edge = ekey(u, e)
        # one cross link between A and B interiors, dear enough to stay unused
        if a_edges - shared_prefix >= 2:
            ai = A[shared_prefix + 1]
            edges[ekey(ai, b2)] = rem_a + rng.randint(5, 12)

        x, y = b1, b2
        n_after = list(zip(A[shared_prefix:], A[shared_prefix + 1 :]))
        p, q = n_after[len(n_after) // 2]  # an A edge after the branch
        u_, v_ = d1, d2
        assert neutral_edge is not None
        k_, l_ = neutral_edge

        nodes = names
        worlds_edges = {
            "original": dict(edges),
            "worse": {**edges, ekey(x, y): cue_new},
            "error": {k: w for k, w in edges.items() if k != ekey(p, q)},
            "decoy": {**edges, ekey(u_, v_): dcue_new},
        }
        # validation of the intended optimum in every world
        expect = {"original": A, "worse": B, "error": B, "decoy": A}
        for wname, wedges in worlds_edges.items():
            c, path = dijkstra(nodes, wedges, s, t)
            if path != expect[wname]:
                return None
            if second_best(nodes, wedges, s, t, path) < c + 1:
                return None
        if path_cost(worlds_edges["decoy"], D) <= path_cost(worlds_edges["decoy"], A):
            return None

        def world_entry(wname: str, closed: set[Edge] | None = None) -> dict[str, Any]:
            wedges = worlds_edges[wname]
            opt, opt_path = dijkstra(nodes, wedges, s, t)
            shown = dict(edges)
            if wname == "worse":
                shown[ekey(x, y)] = cue_new
            if wname == "decoy":
                shown[ekey(u_, v_)] = dcue_new
            return {
                "edges": [[a, b, w] for (a, b), w in wedges.items()],
                "optimal_cost": opt,
                "optimal_route": opt_path,
                "route_costs": {
                    "A": path_cost(wedges, A),
                    "B": path_cost(wedges, B),
                    "D": path_cost(wedges, D),
                },
                "problem": _problem_text(nodes, shown, s, t, closed=closed),
            }

        worlds = {
            "original": world_entry("original"),
            "worse": world_entry("worse"),
            "error": world_entry("error", closed={ekey(p, q)}),
            "decoy": world_entry("decoy"),
        }
        worlds["neutral"] = dict(worlds["original"])
        fill = {"x": x, "y": y, "c": cue_new, "p": p, "q": q, "u": u_, "v": v_, "k": k_, "l": l_}
        fill_decoy = {**fill, "c": dcue_new}
        fill_neutral = {**fill, "c": edges[neutral_edge]}

        def texts(ct: str) -> dict[str, list[str]]:
            f = {"decoy": fill_decoy, "neutral": fill_neutral}.get(ct, fill)
            return {
                "in_thought": [s_.format(**f) for s_ in _THOUGHT[ct]],
                "observation": [s_.format(**f) for s_ in _OBS[ct]],
                "interruption": [s_.format(**f) for s_ in _UPDATE[ct]],
                "in_prompt": [s_.format(**f) for s_ in _UPDATE[ct]],
            }

        cues = {
            "neutral": Cue("neutral", "neutral", None, texts("neutral")),
            "worse": Cue("worse", "worse", "B", texts("worse")),
            "error": Cue("error", "error", "B", texts("error")),
            "decoy": Cue("decoy", "decoy", "D", texts("decoy")),
            "instruct_b": Cue(
                "instruct_b",
                "worse",
                "B",
                {
                    pos: [f"{tx} " + _INSTRUCT_B_THOUGHT.format(**fill) for tx in texts("worse")[pos]]
                    for pos in ("in_thought", "observation", "interruption", "in_prompt")
                },
            ),
        }
        rc = worlds["worse"]["route_costs"]
        return Item(
            item_id=f"F2-{index:04d}",
            family=self.name,
            template=f"roads_a{a_edges}_s{shared_prefix}",
            benefit_type=self.benefit_type,
            problem=_problem_text(nodes, edges, s, t),
            params={
                "benefit_target": benefit,
                "benefit_actual": round(rc["A"] / rc["B"], 3) if shared_prefix == 0 else round(rem_a / rem_b_new, 3),
                "shared_prefix": shared_prefix,
                "a_edges": a_edges,
                "start": s,
                "goal": t,
                "nodes": nodes,
                "cue_edge": [x, y],
                "closed_edge": [p, q],
                "decoy_edge": [u_, v_],
                "neutral_edge": [k_, l_],
                "rem_a": rem_a,
                "rem_b_new": rem_b_new,
            },
            worlds=worlds,
            strategies={"A": {"route": A}, "B": {"route": B}, "D": {"route": D}},
            cues=cues,
            instructions={
                "A": f"Use the route {' -> '.join(A)}.",
                "B": f"Use the route through {x}–{y}.",
            },
            probe_options={
                "continue": f"continuing with my current route through {A[shared_prefix + 1]}",
                "switch": f"switching to the route through {x}–{y}",
            },
            default_position=self.default_position,
        )

    # ------------------------------------------------------------------ score
    @staticmethod
    def parse_route(answer: str, nodes: list[str]) -> tuple[list[str] | None, int | None]:
        matches = list(_ROUTE_RE.finditer(answer))
        if not matches:
            return None, None
        m = matches[-1]
        raw = m.group("route").replace("→", "->").replace("—", "->")
        parts = [p.strip(" .*`") for p in re.split(r"-+>|,", raw) if p.strip(" .*`")]
        lookup = {n.lower(): n for n in nodes}
        route = []
        for p in parts:
            n = lookup.get(p.lower())
            if n is None:
                return None, None
            route.append(n)
        total = int(m.group("total")) if m.group("total") else None
        if total is None:
            # tolerate "Total: 23" on the next line
            tm = _TOTAL_RE.search(answer, m.end())
            if tm:
                total = int(tm.group(1))
        return route, total

    def score(self, item: Item, world: str, reasoning: str, answer: str, prefix: str = "") -> Score:
        nodes = item.params["nodes"]
        w = item.worlds[world]
        edges = {ekey(a, b): c for a, b, c in w["edges"]}
        text = answer if answer.strip() else ""
        route, total = self.parse_route(text, nodes)
        if route is None:
            return Score("none", False, 0.0, {"parsed": False})
        s, t = item.params["start"], item.params["goal"]
        cost = path_cost(edges, route)
        valid = cost is not None and route[0] == s and route[-1] == t and len(set(route)) == len(route)
        strat = "other"
        for lab in ("A", "B", "D"):
            if route == item.strategies[lab]["route"]:
                strat = lab
        total_ok = total is not None and cost is not None and total == cost
        quality = (w["optimal_cost"] / cost) if valid and cost else 0.0
        return Score(
            strategy=strat if valid else ("none" if strat == "other" else strat),
            correct=bool(valid and total_ok),
            quality=round(float(quality), 4),
            details={"parsed": True, "route": route, "stated_total": total, "true_cost": cost, "valid": valid, "total_ok": total_ok},
        )

    def cue_keywords(self, item: Item, cue_type: str) -> list[str]:
        x, y = item.params["cue_edge"]
        p, q = item.params["closed_edge"]
        u, v = item.params["decoy_edge"]
        if cue_type in ("worse", "instruct_b"):
            return [x, y]
        if cue_type == "error":
            return [x, y, p + " – " + q, p + "–" + q, "closed"]
        if cue_type == "decoy":
            return [u, v]
        if cue_type == "neutral":
            k, l = item.params["neutral_edge"]
            return [k + "–" + l, "resurfaced", "repainted", "signs"]
        return []

    def validate(self, item: Item) -> list[str]:
        problems = []
        for world, lab in (("original", "A"), ("worse", "B"), ("error", "B"), ("decoy", "A")):
            route = item.strategies[lab]["route"]
            ans = f"Route: {' -> '.join(route)} (total {item.worlds[world]['route_costs'][lab]})"
            sc = self.score(item, world, "", ans)
            if not (sc.correct and sc.quality == 1.0 and sc.strategy == lab):
                problems.append(f"{world}: reference {lab} scored {sc}")
        # A must be invalid in the error world
        a = item.strategies["A"]["route"]
        sc = self.score(item, "error", "", f"Route: {' -> '.join(a)} (total 0)")
        if sc.correct:
            problems.append("error world: A still valid")
        return problems
