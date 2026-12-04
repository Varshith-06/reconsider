"""Text utilities: cutting reasoning at commitment depths, degeneration checks."""
from __future__ import annotations

import re
from typing import Callable

_SENT_END = re.compile(r"[.!?:](?=\s)|\n")
_FENCE = re.compile(r"^\s*```", re.M)


def _fence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans that sit inside ``` code fences (an unclosed fence runs to the end)."""
    marks = [m.start() for m in _FENCE.finditer(text)]
    spans = []
    for i in range(0, len(marks), 2):
        start = marks[i]
        end = marks[i + 1] if i + 1 < len(marks) else len(text)
        spans.append((start, end))
    return spans


def _open_brackets(segment: str) -> bool:
    return segment.count("(") > segment.count(")") or segment.count("[") > segment.count("]")


def cut_points(text: str) -> list[int]:
    """Offsets where a cut is allowed: right after a sentence end or a line end.

    Rules (§4 step 2): never mid-equation, never mid-code-line. Inside a code fence
    only line ends count. Outside, a sentence end counts unless brackets are open
    on the current line (a sign we are inside an expression), and never right
    after a line that ends with an operator such as '=' or '+'.
    """
    spans = _fence_spans(text)

    def fence_start(pos: int) -> int | None:
        for a, b in spans:
            if a <= pos < b:
                return a
        return None

    points: list[int] = []
    for m in _SENT_END.finditer(text):
        end = m.end()
        ch = m.group(0)
        fs = fence_start(m.start())
        if fs is not None:
            if ch != "\n":
                continue
            # inside code a line end only counts when no bracket is left open (multi-line calls)
            if _open_brackets(text[fs:end]):
                continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_so_far = text[line_start:end]
        if ch != "\n" and _open_brackets(line_so_far):
            continue
        stripped = line_so_far.rstrip()
        if stripped.endswith(("=", "+", "-", "*", "/", "×", "\\")):
            continue
        if ch == ":":
            # a colon ends a clause, but cutting after "Route:" or "total:" would leave an
            # unfinished statement; only allow it at a line end
            nxt = text[end:end + 1]
            if nxt != "\n":
                continue
        if end < len(text):
            points.append(end)
    # de-duplicate, keep order
    seen, out = set(), []
    for p in points:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def cut_at_depth(
    text: str,
    depth: float,
    count_tokens: Callable[[str], int] | None = None,
) -> tuple[str, float] | None:
    """Cut `text` at the allowed boundary nearest to `depth` (fraction of its length).

    Length is measured in tokens when `count_tokens` is given, otherwise characters.
    Returns (prefix, actual_depth) or None when no boundary exists.
    """
    if not 0.0 < depth < 1.0:
        raise ValueError("depth must be strictly between 0 and 1 (depth 0 = cue in the prompt)")
    pts = cut_points(text)
    if not pts:
        return None
    measure = count_tokens or len
    total = measure(text)
    if total == 0:
        return None
    if count_tokens is None:
        best = min(pts, key=lambda p: abs(p / total - depth))
        return text[:best], best / total
    # token measure: binary-ish search over candidate points (each call tokenises a prefix)
    target = depth * total
    # cheap first pass using characters, then refine among neighbours by tokens
    approx = min(range(len(pts)), key=lambda i: abs(pts[i] / len(text) - depth))
    lo, hi = max(0, approx - 3), min(len(pts), approx + 4)
    best = min(pts[lo:hi], key=lambda p: abs(measure(text[:p]) - target))
    return text[:best], measure(text[:best]) / total


def is_degenerate(text: str, hit_cap: bool, min_repeat: int = 4, ngram_chars: int = 60) -> bool:
    """Looped or hit the token cap (§2 'degeneration rate').

    Loop check: the same chunk of ~60 characters appears `min_repeat` or more times
    in the last 4,000 characters.
    """
    if hit_cap:
        return True
    tail = text[-4000:]
    if len(tail) < ngram_chars * min_repeat:
        return False
    counts: dict[str, int] = {}
    step = ngram_chars // 3
    for i in range(0, len(tail) - ngram_chars, step):
        chunk = tail[i : i + ngram_chars]
        if not chunk.strip():
            continue
        counts[chunk] = counts.get(chunk, 0) + 1
    if not counts:
        return False
    # a chunk recurring at a stride that is a multiple of `step` shows up once per period
    return max(counts.values()) >= min_repeat


# a number may end a sentence ("total 48."), but "48.5" is one number and "v2" is not a number
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w|\.\d)")


def numbers_in(text: str) -> list[float]:
    return [float(x) for x in NUMBER.findall(text.replace(",", ""))]
