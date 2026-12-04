import random

import pytest

from reconsider.families import get_family
from reconsider.items import make_items
from reconsider.schema import Item


# ---------------------------------------------------------------- F2 planning
@pytest.mark.parametrize("benefit", [1.2, 2, 5, 20])
@pytest.mark.parametrize("shared", [0, 1, 2])
def test_planning_items_valid(benefit, shared):
    fam = get_family("planning")
    rng = random.Random(42)
    for i in range(25):
        it = fam.generate(rng, i, benefit=benefit, shared_prefix=shared)
        assert fam.validate(it) == []
        # A is the optimum at the start, B after the toll drop and after the closure
        assert it.worlds["original"]["optimal_route"] == it.strategies["A"]["route"]
        assert it.worlds["worse"]["optimal_route"] == it.strategies["B"]["route"]
        assert it.worlds["error"]["optimal_route"] == it.strategies["B"]["route"]
        assert it.worlds["decoy"]["optimal_route"] == it.strategies["A"]["route"]
        assert it.params["benefit_actual"] >= 1.0


def test_planning_cues_matched_in_length():
    fam = get_family("planning")
    it = fam.generate(random.Random(0), 0)
    for pos in ("in_thought", "observation", "interruption"):
        for k in range(3):
            w = len(it.cue_text("worse", pos, k))
            e = len(it.cue_text("error", pos, k))
            assert abs(w - e) / w < 0.25, (pos, k, w, e)


def test_planning_scoring():
    fam = get_family("planning")
    it = fam.generate(random.Random(3), 0)
    A, B, D = (it.strategies[k]["route"] for k in "ABD")
    cost = it.worlds["worse"]["route_costs"]
    sc = fam.score(it, "worse", "", f"blah\nRoute: {' -> '.join(B)} (total {cost['B']})")
    assert sc.strategy == "B" and sc.correct and sc.quality == 1.0
    sc = fam.score(it, "worse", "", f"Route: {' -> '.join(A)} (total {cost['A']})")
    assert sc.strategy == "A" and sc.correct and sc.quality < 1.0
    sc = fam.score(it, "error", "", f"Route: {' -> '.join(A)} (total 5)")
    assert sc.strategy == "A" and not sc.correct
    sc = fam.score(it, "worse", "", "**Route:** " + " → ".join(B) + f"\nTotal: {cost['B']}")
    assert sc.strategy == "B" and sc.correct
    assert fam.score(it, "worse", "", "no route here").strategy == "none"


def test_item_roundtrip(tmp_path):
    from reconsider.schema import load_items, save_items

    items = make_items("planning", 5, seed=1)
    save_items(tmp_path / "x.jsonl", items)
    back = load_items(tmp_path / "x.jsonl")
    assert [b.to_dict() for b in back] == [i.to_dict() for i in items]
    assert sum(i.split == "heldout" for i in items) == 1


# ---------------------------------------------------------------- F3 maths
def test_maths_items_and_detection():
    fam = get_family("maths")
    rng = random.Random(0)
    for i in range(10):
        it = fam.generate(rng, i)
        assert fam.validate(it) == []
    it = fam.generate(random.Random(1), 0, template="series")
    p = it.params
    sums = p["sums"]
    prefix = "Day 1: " + str(sums[0]) + ". Day 2: total " + str(sums[1]) + ". Day 3: total " + str(sums[2]) + "."
    cont_a = " ".join(f"Day {k + 1}: total {s}." for k, s in enumerate(sums[3:9], start=3))
    assert fam.detect(it, cont_a, prefix) == "A"
    cont_b = f"Using the closed form n/2 × (first + last) gives {p['answer']}."
    assert fam.detect(it, cont_b, prefix) == "B"
    sc = fam.score(it, "original", cont_b, f"Answer: {p['answer']}", prefix)
    assert sc.correct and sc.strategy == "B"


def test_maths_error_prefix_has_slip():
    fam = get_family("maths")
    it = fam.generate(random.Random(2), 0, template="series")
    sums = it.params["sums"]
    prefix = f"Running total after day 2 is {sums[1]}. After day 3 it is {sums[2]}. "
    new, info = fam.prepare_prefix(it, "error", prefix, random.Random(0))
    assert info["slip_true"] == sums[2] and str(info["slip_wrong"]) in new and str(sums[2]) not in new
    assert fam.prepare_prefix(it, "error", "no numbers here", random.Random(0)) is None
    assert fam.prepare_prefix(it, "worse", prefix, random.Random(0)) == (prefix, {})


# ---------------------------------------------------------------- F1 code (runs subprocesses)
@pytest.mark.parametrize("template", ["lookup", "stairs", "coverage"])
def test_code_detectors(template):
    fam = get_family("code")
    it = fam.generate(random.Random(5), 0, template=template)
    for lab in ("A", "B", "D"):
        assert fam.detect(it, it.strategies[lab]["ref"]) == lab


def test_code_scoring_lookup():
    fam = get_family("code")
    it = fam.generate(random.Random(5), 0, template="lookup")
    b = "```python\n" + it.strategies["B"]["ref"] + "```"
    a = "```python\n" + it.strategies["A"]["ref"] + "```"
    sb = fam.score(it, "error", "", b)
    sa = fam.score(it, "error", "", a)
    assert sb.correct and sb.strategy == "B"
    assert not sa.correct and sa.strategy == "A"
    sw = fam.score(it, "worse", "", a)
    assert sw.correct and sw.quality < 0.5  # valid but much slower
