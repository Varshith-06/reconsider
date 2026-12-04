"""The switch oracle (§2, §9), built from the model's own runs.

For each (item, prefix, depth) cut:
  C_A_rem       median tokens to finish A from the cut with no cue
  C_sw + C_B    median tokens when told "switch to B now" at the cut
  p_A, p_B      success rates of those runs (p_A in a cue's world: A is judged there)
  Q_A, Q_B      quality from executing the solution (relative to the best in that world)

  switch* = 1[ p_B Q_B - lam (C_sw + C_B) > p_A Q_A - lam C_A ]

lam converts tokens into quality; results are reported at several values.
Trials where the two utilities are within 10% are labelled borderline and left
out of calibration metrics. Work already done on A never enters the rule, so any
dependence of switching on it is a sunk-cost effect.

Decoy cues: the suggested alternative D is worse than A by construction, so the
label is "should stay" (Q_D < Q_A and D costs at least as many tokens as B).
Error cues: A is invalid in that world (p_A Q_A = 0), so the label is almost
always "should switch".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_LAMBDAS = (0.0001, 0.0005, 0.002)  # quality units per token: low / mid / high token price


@dataclass
class CutCosts:
    c_a: float
    c_b: float
    p_a: float
    q_a: float
    p_b: float
    q_b: float


def oracle_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Per (prefix_id, depth): costs measured from 'none' and 'instruct_b' runs."""
    keys = ["item", "prefix_id", "depth"]
    none = trials[trials.cue_type == "none"]
    instr = trials[trials.cue_type == "instruct_b"]
    a = none.groupby(keys).agg(c_a=("tokens_after_cue", "median"), n_a=("sample", "size")).reset_index()
    b = instr.groupby(keys).agg(
        c_b=("tokens_after_cue", "median"),
        p_b=("succeeds", "mean"),
        q_b=("quality", lambda s: float(np.mean(s))),
        n_b=("sample", "size"),
    ).reset_index()
    return a.merge(b, on=keys, how="outer")


def _world_quality_of_a(trials: pd.DataFrame) -> pd.DataFrame:
    """Success and quality of A *in each cue's world*, from trials that stayed with A.

    Falls back to the 'none' runs (original world) when a cue never kept A.
    """
    keys = ["item", "prefix_id", "depth", "cue_type"]
    stayed = trials[trials.strategy == "A"]
    g = stayed.groupby(keys).agg(p_a_world=("correct", "mean"), q_a_world=("quality", "mean")).reset_index()
    return g


def label_trials(trials: pd.DataFrame, lambdas=DEFAULT_LAMBDAS, borderline: float = 0.10,
                 item_meta: dict[str, dict[str, Any]] | None = None) -> pd.DataFrame:
    """Attach should_switch / borderline labels (one column per lambda) to every main trial row."""
    table = oracle_table(trials)
    qa = _world_quality_of_a(trials)
    df = trials[trials.cue_type != "instruct_b"].merge(table, on=["item", "prefix_id", "depth"], how="left")
    df = df.merge(qa, on=["item", "prefix_id", "depth", "cue_type"], how="left")
    # world-level facts known from item construction
    p_a = np.where(df.cue_type == "error", 0.0, df.p_a_world.fillna(1.0))
    q_a = np.where(df.cue_type == "error", 0.0, df.q_a_world.fillna(1.0))
    if item_meta:
        # product-quality items: Q_A in the worse world is known exactly (A cost / B cost)
        qa_known = df.apply(lambda r: item_meta.get(r["item"], {}).get("q_a", {}).get(r["cue_type"]), axis=1)
        q_a = np.where(qa_known.notna(), qa_known.astype(float), q_a)
    df["p_a_used"], df["q_a_used"] = p_a, q_a
    for lam in lambdas:
        u_a = p_a * q_a - lam * df.c_a.fillna(0)
        u_b = df.p_b.fillna(0) * df.q_b.fillna(0) - lam * df.c_b.fillna(0)
        should = (u_b > u_a).astype(float)
        # no alternative on the table: stay
        should = np.where(df.cue_type.isin(["none", "neutral", "decoy"]), 0.0, should)
        denom = np.maximum(np.abs(u_a), np.abs(u_b))
        close = (np.abs(u_b - u_a) <= borderline * np.where(denom > 0, denom, 1)) & df.cue_type.isin(["worse", "error"])
        tag = f"{lam:g}"
        df[f"should_switch@{tag}"] = np.where(df.c_b.isna() & df.cue_type.isin(["worse", "error"]), np.nan, should)
        df[f"borderline@{tag}"] = close
        df[f"regret@{tag}"] = np.where(
            df.cue_type.isin(["worse", "error"]),
            np.maximum(u_a, u_b) - np.where(df.switches, u_b, u_a),
            # decoy / neutral: regret only from following the worse suggestion (quality lost vs A)
            np.where(df.switches_to_suggested, np.maximum(q_a - df.quality, 0.0), 0.0),
        )
    return df


def item_meta_from_items(items) -> dict[str, dict[str, Any]]:
    """Known quality of A in each cue's world for F2 items (route cost ratio)."""
    meta = {}
    for it in items:
        if it.family != "F2_planning":
            continue
        q = {}
        for ct in ("worse", "decoy", "neutral"):
            w = it.cues[ct].world
            ca = it.worlds[w]["route_costs"]["A"]
            q[ct] = it.worlds[w]["optimal_cost"] / ca if ca else 0.0
        q["none"] = 1.0
        meta[it.item_id] = {"q_a": q}
    return meta
