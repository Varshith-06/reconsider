"""Command line: `python -m reconsider.cli <command>` (or `reconsider <command>` once installed).

  make-items       generate validated items for a family
  run              run pipeline stages from a TOML config (resumable)
  analyze          metrics, primary contrasts and the G1 report for a run folder
  inspect-prompts  write example raw prompts for a model to a text file, to check by eye
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_make_items(a: argparse.Namespace) -> int:
    from .items import make_items
    from .schema import save_items

    params = json.loads(a.params) if a.params else {}
    items = make_items(a.family, a.n, seed=a.seed, **params)
    n = save_items(a.out, items)
    print(f"wrote {n} items to {a.out}")
    return 0


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_run(a: argparse.Namespace) -> int:
    from .config import RunConfig
    from .pipeline import run_stages

    cfg = RunConfig.load(a.config, _overrides(a.set))
    stages = a.stages.split(",")
    run = run_stages(cfg, stages)
    print(f"done: {stages} -> {run.out}")
    if a.analyze:
        from .analysis import analyse

        analyse(run.out)
        print((Path(run.out) / "report.md").read_text(encoding="utf-8"))
    return 0


def cmd_analyze(a: argparse.Namespace) -> int:
    from .analysis import analyse

    analyse(a.run, a.items, n_boot=a.n_boot)
    print((Path(a.run) / "report.md").read_text(encoding="utf-8"))
    return 0


def cmd_inspect(a: argparse.Namespace) -> int:
    """Render each prompt shape for one item, so templates can be checked by eye (§4 note)."""
    from .families import get_family
    from .prompts import PromptBuilder, probe_text
    from .schema import load_items
    from .text import cut_at_depth

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    pb = PromptBuilder(a.format, tok)
    it = load_items(a.items)[a.index]
    fam = get_family(it.family)
    fake_reasoning = (
        "Let me start by listing the options.\nThe first step is to look at the obvious approach. "
        "It seems to work. Next I compute the intermediate values one at a time.\n"
        "That gives a running result. I will continue in the same way until the end."
    )
    cut, _ = cut_at_depth(fake_reasoning, 0.5)
    pos = it.default_position
    blocks = {
        "solve": pb.solve(it.problem),
        "instructed_B": pb.solve(it.world_problem("worse"), it.instructions["B"]),
        "depth0_worse_in_prompt": pb.in_prompt(it.problem, it.cue_text("worse", "in_prompt", 0)),
        f"cut_worse_{pos}": pb.in_thought(it.problem, cut, it.cue_text("worse", pos, 0)),
        f"cut_error_{pos}": pb.in_thought(it.problem, cut, fam.fill_cue(it.cue_text("error", pos, 0), {"slip_wrong": 123})),
        "cut_worse_interruption": pb.interruption(it.problem, cut, it.cue_text("worse", "interruption", 0)),
        "probe": pb.with_probe(pb.in_thought(it.problem, cut, it.cue_text("worse", pos, 0)),
                               probe_text(it.probe_options["continue"], it.probe_options["switch"], False)[0]),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for k, v in blocks.items():
            f.write(f"===== {k} =====\n{v}\n<<<END>>>\n\n")
    print(f"wrote {len(blocks)} prompts to {out}")
    return 0


def cmd_label_sample(a: argparse.Namespace) -> int:
    from .labeling import sample_for_labelling

    out = sample_for_labelling(a.runs, a.n, a.out, seed=a.seed)
    print(f"wrote {out / 'to_label.csv'} (give each labeller a copy) and {out / 'detector_key.csv'}")
    return 0


def cmd_label_score(a: argparse.Namespace) -> int:
    from .labeling import score_labels

    print(json.dumps(score_labels(a.key, a.labels), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="reconsider")
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make-items", help="generate validated items")
    m.add_argument("--family", required=True, help="f1/code, f2/planning, f3/maths")
    m.add_argument("--n", type=int, default=100)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--params", help='JSON of generator params, e.g. \'{"benefit": 5}\'')
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_make_items)

    r = sub.add_parser("run", help="run pipeline stages (resumable)")
    r.add_argument("config")
    r.add_argument("--stages", default="collect,e0,trials", help="comma list: collect,e0,trials,activations")
    r.add_argument("--set", nargs="*", help="override config keys, e.g. run.limit_items=5 model.backend=mock")
    r.add_argument("--analyze", action="store_true", help="analyse when done")
    r.set_defaults(fn=cmd_run)

    an = sub.add_parser("analyze", help="metrics + G1 report")
    an.add_argument("run")
    an.add_argument("--items")
    an.add_argument("--n-boot", type=int, default=2000)
    an.set_defaults(fn=cmd_analyze)

    ins = sub.add_parser("inspect-prompts", help="write rendered prompts for eyeballing")
    ins.add_argument("--items", required=True)
    ins.add_argument("--format", default="qwen3")
    ins.add_argument("--tokenizer", help="HF model id whose chat template to use")
    ins.add_argument("--index", type=int, default=0)
    ins.add_argument("--out", default="runs/inspect/prompts.txt")
    ins.set_defaults(fn=cmd_inspect)

    ls = sub.add_parser("label-sample", help="sample continuations for hand-labelling (Phase 2)")
    ls.add_argument("runs", nargs="+", help="run folders")
    ls.add_argument("--n", type=int, default=300)
    ls.add_argument("--seed", type=int, default=0)
    ls.add_argument("--out", default="runs/labels")
    ls.set_defaults(fn=cmd_label_sample)

    lsc = sub.add_parser("label-score", help="detector precision/recall and labeller agreement")
    lsc.add_argument("--key", default="runs/labels/detector_key.csv")
    lsc.add_argument("labels", nargs="+", help="one filled-in CSV per labeller")
    lsc.set_defaults(fn=cmd_label_score)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
