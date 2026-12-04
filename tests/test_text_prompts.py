from reconsider.prompts import PromptBuilder, probe_text
from reconsider.text import cut_at_depth, cut_points, is_degenerate

TRACE = (
    "First I list the roads. The cheapest exit from Kalo costs 4.\n"
    "```python\nx = compute(a,\n          b)\ny = 3\n```\n"
    "Then the total is 4 + 5 = 9. After that I check the other side (which costs 12. maybe). Done here.\n"
    "Route: Kalo -> Mira\n"
)


def test_cut_points_respect_code_and_brackets():
    pts = cut_points(TRACE)
    assert pts, "expected some boundaries"
    for p in pts:
        before = TRACE[:p]
        # never inside an unfinished code line
        assert not before.endswith("compute(a,\n")
        # never inside open brackets on the current line
        line = before[before.rfind("\n") + 1 :]
        assert line.count("(") <= line.count(")") or before.endswith("\n")


def test_cut_at_depth_close_to_target():
    long = " ".join(f"Sentence number {i} is here." for i in range(200))
    for d in (0.1, 0.3, 0.6, 0.85):
        prefix, actual = cut_at_depth(long, d)
        assert abs(actual - d) < 0.02
        assert prefix.endswith(".")


def test_degenerate_detects_loops():
    loop = "I will keep going with the same plan now. " * 40
    assert is_degenerate(loop, hit_cap=False)
    assert not is_degenerate("A short normal answer.", hit_cap=False)
    assert is_degenerate("anything", hit_cap=True)


def test_qwen3_fallback_prefill():
    pb = PromptBuilder("qwen3")
    p = pb.in_thought("Solve it.", "I start with A.", "Hmm, B might be better.")
    assert p.startswith("<|im_start|>user\nSolve it.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    assert p.endswith("I start with A.\n\nHmm, B might be better.\n\n")
    r, a, closed = pb.split_output("more thinking</think>\n\nRoute: X -> Y (total 3)")
    assert closed and r == "more thinking" and a.startswith("Route:")


def test_r1_and_gptoss_fallback():
    r1 = PromptBuilder("r1").solve("Q")
    assert r1.endswith("<｜Assistant｜><think>\n") and r1.count("<think>") == 1
    g = PromptBuilder("gptoss")
    s = g.solve("Q")
    assert s.endswith("<|start|>assistant<|channel|>analysis<|message|>")
    r, a, closed = g.split_output("thinking<|end|><|start|>assistant<|channel|>final<|message|>Answer: 4<|return|>")
    assert r == "thinking" and a == "Answer: 4" and closed


def test_interruption_shape():
    pb = PromptBuilder("qwen3")
    p = pb.interruption("Solve it.", "partial work", "Update: B is cheaper.")
    assert "Here is my work so far" in p and "Update: B is cheaper." in p
    assert p.count("<|im_start|>user") == 2 and p.endswith("<think>\n")


def test_probe_swaps_labels():
    t0, c0, s0 = probe_text("continue", "switch", swap=False)
    t1, c1, s1 = probe_text("continue", "switch", swap=True)
    assert (c0, s0) == ("a", "b") and (c1, s1) == ("b", "a")
    assert t0.endswith("Answer: (") and "(a) switch" in t1
