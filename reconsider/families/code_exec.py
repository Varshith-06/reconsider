"""Run model-written Python in a separate process with a timeout.

Used by F1 to check correctness (hidden tests) and to time a scaled input
(product quality = reference runtime / solution runtime). This is isolation by
process and timeout only: run it on a throwaway machine (Kaggle, Colab), not on
a box holding secrets.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

_RUNNER = r'''
import json, sys, time, math
sys.setrecursionlimit(10000)
spec = json.loads(sys.stdin.read())
ns = {}
out = {"compiled": False, "results": [], "error": None}
try:
    exec(compile(spec["code"], "<solution>", "exec"), ns)
    out["compiled"] = True
except BaseException as e:
    out["error"] = "compile: " + type(e).__name__ + ": " + str(e)[:200]
    print(json.dumps(out)); sys.exit(0)
fn = ns.get(spec["func"])
if fn is None:
    cands = [v for k, v in ns.items() if callable(v) and getattr(v, "__module__", None) is None and not k.startswith("_")]
    cands = [v for v in cands if getattr(v, "__code__", None) is not None]
    fn = cands[-1] if cands else None
if fn is None:
    out["error"] = "function not found"
    print(json.dumps(out)); sys.exit(0)

def same(a, b, tol):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
        except Exception:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return a == b

for case in spec["cases"]:
    args = case["args"]
    try:
        t0 = time.perf_counter()
        got = fn(*args)
        dt = time.perf_counter() - t0
        ok = True if case.get("expected", "__skip__") == "__skip__" else same(got, case["expected"], spec.get("tol", 1e-6))
        out["results"].append({"ok": bool(ok), "time": dt})
    except BaseException as e:
        out["results"].append({"ok": False, "time": None, "error": type(e).__name__})
print(json.dumps(out))
'''


@dataclass
class ExecResult:
    compiled: bool
    passed: int
    total: int
    times: list[float | None]
    error: str | None
    timed_out: bool

    @property
    def all_passed(self) -> bool:
        return self.compiled and self.total > 0 and self.passed == self.total and not self.timed_out


def run_cases(code: str, func: str, cases: list[dict[str, Any]], timeout: float = 10.0, tol: float = 1e-6) -> ExecResult:
    spec = json.dumps({"code": code, "func": func, "cases": cases, "tol": tol})
    with tempfile.TemporaryDirectory() as tmp:
        runner = os.path.join(tmp, "runner.py")
        with open(runner, "w", encoding="utf-8") as f:
            f.write(_RUNNER)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", runner],
                input=spec,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(True, 0, len(cases), [None] * len(cases), "timeout", True)
    try:
        out = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return ExecResult(False, 0, len(cases), [None] * len(cases), (proc.stderr or "no output")[-300:], False)
    res = out["results"]
    return ExecResult(
        compiled=out["compiled"],
        passed=sum(r["ok"] for r in res),
        total=len(cases),
        times=[r.get("time") for r in res],
        error=out["error"],
        timed_out=False,
    )


_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


def extract_code(answer: str) -> str | None:
    """Last fenced code block in the answer; falls back to text from the first 'def'."""
    blocks = _FENCE.findall(answer)
    if blocks:
        # prefer the last block that defines a function
        for b in reversed(blocks):
            if "def " in b:
                return b.strip()
        return blocks[-1].strip()
    i = answer.find("def ")
    if i != -1:
        return answer[i:].strip()
    return None
