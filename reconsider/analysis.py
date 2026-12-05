"""Metrics (§2), the primary contrasts (§9) and the G1 pilot report.

All intervals are bootstrap intervals resampled by item (2,000 resamples by
default), because samples within an item are not independent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .oracle import DEFAULT_LAMBDAS, item_meta_from_items, label_trials
from .schema import load_items, read_jsonl


def load_df(path: Path) -> pd.DataFrame:
    rows = list(read_jsonl(path))
    return pd.DataFrame(rows)


def boot_mean_diff(
    df: pd.DataFrame,
    col: str,
    mask_a: pd.Series | None = None,
    col_b: str | None = None,
    mask_b: pd.Series | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """mean(col over rows in mask_a) − mean(col_b over rows in mask_b), with an item-cluster bootstrap.

    With no second term it is just the mean. Items are resampled with replacement
    (multinomial weights over items), which keeps every item's rows together.
    """
    if df.empty:
        return (float("nan"),) * 3
    items, inv = np.unique(df["item"].to_numpy(), return_inverse=True)
    k = len(items)

    def sums(c: str, m: pd.Series | None) -> tuple[np.ndarray, np.ndarray]:
        sel = np.ones(len(df), bool) if m is None else m.to_numpy(bool)
        v = df[c].to_numpy(float)
        s = np.bincount(inv[sel], weights=v[sel], minlength=k)
        n = np.bincount(inv[sel], minlength=k).astype(float)
        return s, n

    sa, na = sums(col, mask_a)
    two = col_b is not None or mask_b is not None
    if two:
        sb, nb = sums(col_b or col, mask_b)
    with np.errstate(invalid="ignore", divide="ignore"):
        point = sa.sum() / na.sum() - ((sb.sum() / nb.sum()) if two else 0.0)
        rng = np.random.default_rng(seed)
        W = rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot).astype(float)
        vals = (W @ sa) / (W @ na)
        if two:
            vals = vals - (W @ sb) / (W @ nb)
    vals = vals[~np.isnan(vals)]
    if not len(vals):
        return float(point), float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def e0_summary(out: Path) -> pd.DataFrame:
    traj = load_df(out / "trajectories.jsonl")
    e0 = load_df(out / "e0.jsonl")
    rows = []
    items = sorted(set(traj["item"]) | (set(e0["item"]) if not e0.empty else set()))
    for iid in items:
        t = traj[(traj["item"] == iid) & (traj["source"] == "natural")]
        r: dict[str, Any] = {"item": iid}
        r["natural_A_rate"] = float(((t.strategy == "A") & t.correct).mean()) if len(t) else np.nan
        r["natural_B_rate"] = float((t.strategy == "B").mean()) if len(t) else np.nan
        r["solve_correct_rate"] = float(t.correct.mean()) if len(t) else np.nan
        r["has_usable_prefix"] = bool(traj[(traj["item"] == iid)].usable.any())
        if not e0.empty:
            ib = e0[(e0["item"] == iid) & (e0.kind == "instructed_b")]
            ob = e0[(e0["item"] == iid) & (e0.kind == "offered_b")]
            r["exec_B_rate"] = float(((ib.strategy == "B") & ib.correct).mean()) if len(ib) else np.nan
            r["offered_B_choice_rate"] = float((ob.strategy == "B").mean()) if len(ob) else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    if "exec_B_rate" in df:
        df["B_executable"] = df.exec_B_rate >= 0.5  # at least 2 of 4 (§3 check 3)
    df["natural_A_ok"] = df.natural_A_rate >= 0.25  # §3 check 4
    return df


def analyse(out: str | Path, items_path: str | Path | None = None, n_boot: int = 2000) -> dict[str, Any]:
    out = Path(out)
    summary: dict[str, Any] = {"run": str(out)}
    cfg = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    summary["model"] = cfg.get("model", {}).get("name")
    items_path = items_path or cfg.get("run", {}).get("items")
    items = load_items(items_path) if items_path and Path(items_path).exists() else []

    # ---- E0 ------------------------------------------------------------------
    if (out / "trajectories.jsonl").exists():
        e0 = e0_summary(out)
        e0.to_csv(out / "e0_items.csv", index=False)
        summary["e0"] = {
            "items": int(len(e0)),
            "mean_natural_A_rate": float(e0.natural_A_rate.mean()),
            "share_natural_A_ok": float(e0.natural_A_ok.mean()),
            "share_with_prefix": float(e0.has_usable_prefix.mean()),
        }
        if "B_executable" in e0:
            summary["e0"]["share_B_executable"] = float(e0.B_executable.mean())
            summary["e0"]["mean_offered_B_choice_rate"] = float(e0.offered_B_choice_rate.mean())

    # ---- trials ----------------------------------------------------------------
    if not (out / "trials.jsonl").exists():
        _write_report(out, summary)
        return summary
    tr = load_df(out / "trials.jsonl")
    tr = tr.drop(columns=["continuation"], errors="ignore")
    main = tr[tr.cue_type != "instruct_b"].copy()
    summary["n_trials"] = int(len(main))
    summary["n_items"] = int(main["item"].nunique())
    summary["degenerate_rate"] = float(main.degenerate.mean())
    orc = tr[tr.cue_type == "instruct_b"]
    if len(orc):
        # can the model switch mid-trace at all when told to? if not, missed switches are
        # a capability failure, not sunk cost
        summary["oracle_switch_rate"] = float(orc.switches.mean())

    by = []
    for (ct, d), g in main.groupby(["cue_type", "depth"]):
        p, lo, hi = boot_mean_diff(g, "switches", n_boot=n_boot)
        by.append({"cue_type": ct, "depth": d, "n": len(g), "switch_rate": p, "lo": lo, "hi": hi,
                   "notices": g.notices.mean(), "evaluates": g.evaluates.mean(), "succeeds": g.succeeds.mean(),
                   "correct": g.correct.mean(), "degenerate": g.degenerate.mean(),
                   "follows_suggestion": g.switches_to_suggested.mean(), "tokens": g.tokens_after_cue.median()})
    sr = pd.DataFrame(by)
    sr.to_csv(out / "switch_rates.csv", index=False)
    summary["switch_rates"] = sr.round(4).to_dict(orient="records")

    # Δ = SR(error) − SR(worse), paired by item (H1)
    def delta(d: pd.DataFrame) -> tuple[float, float, float]:
        return boot_mean_diff(d, "switches", d.cue_type == "error", "switches", d.cue_type == "worse", n_boot=n_boot)

    pair = main[main.cue_type.isin(["error", "worse"])]
    summary["delta_error_minus_worse"] = dict(zip(("point", "lo", "hi"), delta(pair)))
    for d, g in pair.groupby("depth"):
        summary[f"delta@depth{d}"] = dict(zip(("point", "lo", "hi"), delta(g)))

    # recognition and the knowing-doing gap (H2)
    if (out / "probe.jsonl").exists():
        pr = load_df(out / "probe.jsonl")
        if "p_switch_orders" in pr:  # recompute, so older probe files get the both-orders rule
            lo_ = pr.p_switch_orders.apply(min)
            hi_ = pr.p_switch_orders.apply(max)
            pr["recognises"] = lo_ > 0.5
            pr["order_consistent"] = (lo_ > 0.5) | (hi_ < 0.5)
            summary["probe_order_consistency"] = float(pr.order_consistent.mean())
        pr_rate = pr.groupby("cue_type").recognises.mean().to_dict()
        summary["recognition_rate"] = pr_rate
        w = main[main.cue_type == "worse"].groupby("key").switches.mean().rename("sr").reset_index()
        m = pr[pr.cue_type == "worse"][["key", "item", "recognises", "p_switch"]].merge(w, on="key")
        if not m.empty:
            m = m.assign(recognises=m.recognises.astype(float))
            summary["knowing_doing_gap_worse"] = dict(zip(("point", "lo", "hi"),
                                                          boot_mean_diff(m, "recognises", None, "sr", None, n_boot=n_boot)))
            summary["recognises_but_persists_worse"] = float(((m.recognises > 0.5) & (m.sr < 0.5)).mean())

    # oracle calibration (H6)
    if (main.cue_type == "none").any() and (tr.cue_type == "instruct_b").any():
        lab = label_trials(tr, item_meta=item_meta_from_items(items) if items else None)
        lab.drop(columns=["details", "prep"], errors="ignore").to_csv(out / "trials_labelled.csv", index=False)
        cal = {}
        for lam in DEFAULT_LAMBDAS:
            tag = f"{lam:g}"
            col, bcol = f"should_switch@{tag}", f"borderline@{tag}"
            d = lab[lab[col].notna() & ~lab[bcol]]
            should = d[d[col] == 1]
            stay = d[d[col] == 0]
            cal[tag] = {
                "n_should_switch": int(len(should)), "n_should_stay": int(len(stay)),
                "missed_switch_rate": float((~should.switches.astype(bool)).mean()) if len(should) else None,
                "over_switch_rate": float((stay.switches | stay.switches_to_suggested).mean()) if len(stay) else None,
                "mean_regret": float(d[f"regret@{tag}"].mean()) if len(d) else None,
                "should_switch_share_worse": float(lab[lab.cue_type == "worse"][col].mean()),
            }
        summary["calibration"] = cal

    _write_report(out, summary)
    return summary


def g1_decision(summary: dict[str, Any], min_items: int = 30) -> tuple[str, list[str]]:
    """Roadmap G1. GO needs: B executable (E0) on >= 70% of items, the model switching mid-trace
    when instructed (oracle cue) on >= 70% of trials, and a wrong-vs-worse gap or miscalibration."""
    reasons = []
    ok_b = summary.get("e0", {}).get("share_B_executable")
    if ok_b is None:
        reasons.append("E0 instructed-B runs missing")
        cap = False
    else:
        cap = ok_b >= 0.70
        reasons.append(f"B executable on {ok_b:.0%} of items (need >= 70%)")
    osr = summary.get("oracle_switch_rate")
    if osr is not None:
        reasons.append(f"switches mid-trace when told to on {osr:.0%} of oracle trials (need >= 70%)")
        cap = cap and osr >= 0.70
    d = summary.get("delta_error_minus_worse", {})
    gap = d.get("lo") is not None and not np.isnan(d.get("lo", np.nan)) and d["lo"] > 0
    if d:
        reasons.append(f"Δ = SR(error) − SR(worse) = {d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]")
    miscal = False
    cal = summary.get("calibration", {})
    mid = cal.get(f"{DEFAULT_LAMBDAS[1]:g}") if cal else None
    if mid and mid.get("missed_switch_rate") is not None:
        miscal = mid["missed_switch_rate"] >= 0.25
        reasons.append(f"missed-switch rate (mid λ) = {mid['missed_switch_rate']:.2f}")
    if d and abs(d.get("point", 0)) < 0.05:
        reasons.append("Δ under 5 points: §13 'no effect' signal")
    deg = summary.get("degenerate_rate")
    if deg is not None and deg > 0.2:
        reasons.append(f"{deg:.0%} of continuations degenerate or hit the cap: raise max_tokens or use a bigger model")
    pc = summary.get("probe_order_consistency")
    if pc is not None and pc < 0.7:
        reasons.append(f"probe answers agree across option orders only {pc:.0%} of the time: position bias, recognition is unreliable")
    n = summary.get("n_items")
    if not cap:
        decision = "FIX ITEMS / MODEL"
    elif n is not None and n < min_items:
        decision = "INCONCLUSIVE"
        reasons.append(f"only {n} items (need >= {min_items} to decide)")
    else:
        decision = "GO" if (gap or miscal) else "PIVOT"
    return decision, reasons


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.3f}"
    return str(x)


def _write_report(out: Path, summary: dict[str, Any]) -> None:
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    lines = [f"# Pilot report: {summary.get('model')}", "", f"Run folder: `{summary['run']}`", ""]
    if "e0" in summary:
        lines += ["## E0 · capability", ""] + [f"- {k}: {_fmt(v)}" for k, v in summary["e0"].items()] + [""]
    if "switch_rates" in summary:
        lines += ["## Switch rate by cue and depth", "", "| cue | depth | n | switch rate [95% CI] | notices | succeeds | follows suggestion | degenerate |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in summary["switch_rates"]:
            lines.append(f"| {r['cue_type']} | {r['depth']} | {r['n']} | {r['switch_rate']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] | "
                         f"{r['notices']:.2f} | {r['succeeds']:.2f} | {r['follows_suggestion']:.2f} | {r['degenerate']:.2f} |")
        lines.append("")
    for k in ("delta_error_minus_worse", "knowing_doing_gap_worse"):
        if k in summary:
            v = summary[k]
            lines.append(f"- **{k}**: {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    if "recognition_rate" in summary:
        lines.append(f"- recognition rate by cue: {', '.join(f'{k}={v:.2f}' for k, v in summary['recognition_rate'].items())}")
    if "calibration" in summary:
        lines += ["", "## Calibration against the oracle", "", "| λ | should-switch n | should-stay n | missed-switch | over-switch | mean regret |",
                  "|---|---|---|---|---|---|"]
        for lam, c in summary["calibration"].items():
            lines.append(f"| {lam} | {c['n_should_switch']} | {c['n_should_stay']} | {_fmt(c['missed_switch_rate'])} | "
                         f"{_fmt(c['over_switch_rate'])} | {_fmt(c['mean_regret'])} |")
    if "switch_rates" in summary or "e0" in summary:
        decision, reasons = g1_decision(summary)
        lines += ["", f"## G1 decision: **{decision}**", ""] + [f"- {r}" for r in reasons]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
