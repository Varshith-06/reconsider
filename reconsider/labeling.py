"""Hand-labelling to validate the switch detectors (roadmap Phase 2, §7 "the switch detector is wrong").

  sample   draw N continuations (stratified by cue type) into a CSV for blind labelling.
           Two people each fill in `label` (A / B / D / mixed / other / none) in their own copy.
           The detector's answers go to a separate key file, so labellers don't see them.
  score    precision and recall of the detector per class against each labeller, plus Cohen's
           kappa between two labellers. Target: precision and recall >= 0.9, kappa >= 0.8 (§13).
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from .schema import load_items, read_jsonl

LABELS = ["A", "B", "D", "mixed", "other", "none"]


def _hint(it) -> str:
    """What A, B and D look like for this item, so labellers know what to look for."""
    if it.family == "F2_planning":
        return " | ".join(f"{k}: {' -> '.join(v['route'])}" for k, v in it.strategies.items())
    d = it.cues["decoy"].texts["in_thought"][0] if "decoy" in it.cues else ""
    return f"A: {it.instructions['A']} | B: {it.instructions['B']} | D (decoy suggestion): {d}"


def sample_for_labelling(run_dirs: list[str], n: int, out_dir: str, seed: int = 0, max_chars: int = 6000) -> Path:
    import json

    items = {}
    for d in run_dirs:
        cfg = json.loads((Path(d) / "config.json").read_text())
        for it in load_items(cfg["run"]["items"]):
            items.setdefault(it.item_id, it)
    rows = []
    for d in run_dirs:
        for r in read_jsonl(Path(d) / "trials.jsonl"):
            if r["cue_type"] == "instruct_b":
                continue
            r["_run"] = d
            rows.append(r)
    rng = random.Random(seed)
    by_cue: dict[str, list] = {}
    for r in rows:
        by_cue.setdefault(r["cue_type"], []).append(r)
    per = max(1, n // max(1, len(by_cue)))
    picked = []
    for cue, rs in sorted(by_cue.items()):
        picked += rng.sample(rs, min(per, len(rs)))
    rng.shuffle(picked)
    picked = picked[:n]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "to_label.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "family", "item", "strategies_hint", "continuation", "label", "notes"])
        for i, r in enumerate(picked):
            cont = r.get("continuation", "")
            if len(cont) > max_chars:
                cont = cont[: max_chars // 3] + "\n[...]\n" + cont[-2 * max_chars // 3 :]
            it = items.get(r["item"])
            w.writerow([f"L{i:04d}", r["family"], r["item"], _hint(it) if it else "", cont, "", ""])
    with (out / "detector_key.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "run", "key", "sample", "cue_type", "detector"])
        for i, r in enumerate(picked):
            w.writerow([f"L{i:04d}", r["_run"], r["key"], r["sample"], r["cue_type"], r["strategy"]])
    return out


def _read_labels(path: str) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {r["uid"]: r["label"].strip() for r in csv.DictReader(f) if r.get("label", "").strip()}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def score_labels(key_csv: str, label_csvs: list[str]) -> dict:
    with open(key_csv, encoding="utf-8") as f:
        det = {r["uid"]: r["detector"] for r in csv.DictReader(f)}
    labs = [_read_labels(p) for p in label_csvs]
    out: dict = {"labellers": len(labs)}
    for li, lab in enumerate(labs):
        uids = [u for u in lab if u in det]
        per = {}
        for c in LABELS:
            tp = sum(det[u] == c and lab[u] == c for u in uids)
            fp = sum(det[u] == c and lab[u] != c for u in uids)
            fn = sum(det[u] != c and lab[u] == c for u in uids)
            if tp + fp + fn:
                per[c] = {"precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None, "n_true": tp + fn}
        out[f"labeller{li + 1}"] = {"n": len(uids), "accuracy": sum(det[u] == lab[u] for u in uids) / max(1, len(uids)),
                                     "per_class": per}
    if len(labs) >= 2:
        common = sorted(set(labs[0]) & set(labs[1]))
        out["kappa_between_labellers"] = cohen_kappa([labs[0][u] for u in common], [labs[1][u] for u in common])
        out["n_common"] = len(common)
    return out
