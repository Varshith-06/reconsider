"""End to end on the scripted mock model: the analysis must recover the built-in asymmetry."""
import json

from reconsider.analysis import analyse
from reconsider.config import RunConfig
from reconsider.items import make_items
from reconsider.pipeline import run_stages
from reconsider.schema import read_jsonl, save_items


def _cfg(tmp_path, **run):
    items = make_items("planning", 20, seed=7)
    save_items(tmp_path / "items.jsonl", items)
    raw = {
        "model": {"name": "mock", "format": "qwen3", "backend": "mock"},
        "run": {"items": str(tmp_path / "items.jsonl"), "out": str(tmp_path / "run"), "n_unconstrained": 2,
                "n_instructed_b": 2, "n_offered_b": 2, "samples_per_condition": 4, "oracle_samples": 2,
                "score_workers": 2, **run},
    }
    return RunConfig.from_dict(raw)


def test_end_to_end_recovers_asymmetry(tmp_path):
    cfg = _cfg(tmp_path)
    run_stages(cfg, ["collect", "e0", "trials"])
    s = analyse(cfg.run.out, n_boot=300)
    d = s["delta_error_minus_worse"]
    # mock switches 92% on error vs 30% on worse cues
    assert 0.45 < d["point"] < 0.8 and d["lo"] > 0.3
    assert s["e0"]["share_B_executable"] == 1.0
    assert "knowing_doing_gap_worse" in s
    assert (tmp_path / "run" / "report.md").read_text(encoding="utf-8").count("G1 decision") == 1


def test_resume_skips_done_rows(tmp_path):
    cfg = _cfg(tmp_path)
    run_stages(cfg, ["collect", "trials"])
    n1 = sum(1 for _ in read_jsonl(tmp_path / "run" / "trials.jsonl"))
    run_stages(cfg, ["collect", "trials"])  # second call: nothing new to do
    n2 = sum(1 for _ in read_jsonl(tmp_path / "run" / "trials.jsonl"))
    assert n1 == n2 > 0
    hb = json.loads((tmp_path / "run" / "heartbeat.json").read_text())
    assert hb["stage"] == "finished"


def test_interruption_and_depth0(tmp_path):
    cfg = _cfg(tmp_path, position="interruption", depths=[0.0, 0.5], oracle=False, probe=False)
    run_stages(cfg, ["collect", "trials"])
    rows = list(read_jsonl(tmp_path / "run" / "trials.jsonl"))
    assert {r["position"] for r in rows} == {"in_prompt", "interruption"}


def test_g1_refuses_go_when_model_cannot_switch_or_too_few_items():
    from reconsider.analysis import g1_decision

    base = {"e0": {"share_B_executable": 0.9}, "delta_error_minus_worse": {"point": 0.0, "lo": 0.0, "hi": 0.0},
            "calibration": {"0.0005": {"missed_switch_rate": 1.0}}, "n_items": 100}
    assert g1_decision({**base, "oracle_switch_rate": 0.0})[0] == "FIX ITEMS / MODEL"
    assert g1_decision({**base, "oracle_switch_rate": 0.9, "n_items": 5})[0] == "INCONCLUSIVE"
    assert g1_decision({**base, "oracle_switch_rate": 0.9})[0] == "GO"
