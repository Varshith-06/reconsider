# reconsider

Harness for **Strategic Reconsideration in LLMs**: do reasoning models drop a
strategy when it is *wrong* but keep it when it is only *worse*, even when
switching would pay off?

One trial = one problem, a reasoning prefix committed to strategy A, one cue
inserted at the cut, one continuation. A script decides whether the final
solution switched to B, and an oracle built from the model's own runs says
whether it should have.

## Layout

| Path | What it is |
|---|---|
| `reconsider/families/planning.py` | **F2** road networks with tolls (pilot family). Dijkstra-checked worlds for worse / error / decoy / neutral cues |
| `reconsider/families/code.py` | **F1** code templates (lookup, stairs, coverage). AST detectors, hidden tests, timed scale test. Draft |
| `reconsider/families/maths.py` | **F3** running totals vs closed form; the error cue plants a real slip in the prefix. Draft |
| `reconsider/prompts.py` | Raw prompt building for Qwen3, R1-Distill and gpt-oss (harmony); in-thought, interruption and depth-0 cues; the forced-choice probe |
| `reconsider/pipeline.py` | Resumable stages: `collect` (A trajectories), `e0` (capability), `trials` (cut + cue + continue, oracle runs, probe, cost estimates), `activations` |
| `reconsider/oracle.py` | switch* from measured costs at several λ, borderline labels, regret |
| `reconsider/analysis.py` | Switch rates, Δ = SR(error) − SR(worse), knowing-doing gap, calibration, the G1 report (item-cluster bootstrap) |
| `reconsider/supervise.py` | Watchdog: restarts crashed or hung jobs; a guardian restarts dead supervisors |
| `reconsider/backends/` | vLLM (Kaggle), Hugging Face (local, activations), mock (tests) |
| `configs/` | Pilot configs for Qwen3 1.7B / 4B / 8B, local smoke test, mock dry run |
| `kaggle/pilot.ipynb` | Notebook that runs one pilot model on Kaggle 2×T4 |

## Quick start

```bash
pip install -e ".[dev]"            # core + tests; add [hf] or [vllm] for real models
python -m pytest -q                # 35 tests, ~10 s

# items (already in data/items/f2_pilot.jsonl: 100 F2 items, benefit 5x, seed 0)
python -m reconsider make-items --family f2 --n 100 --seed 0 --params '{"benefit": 5}' --out data/items/f2_pilot.jsonl

# dry run on the scripted mock model (no GPU)
python -m reconsider run configs/mock_dryrun.toml --analyze

# check the rendered prompts by eye before a real run
python -m reconsider inspect-prompts --items data/items/f2_pilot.jsonl --tokenizer Qwen/Qwen3-1.7B
```

## Running long jobs (always supervised)

```bash
# the supervisor restarts the job if it exits non-zero or its heartbeat goes stale
python -m reconsider.supervise run --detach --name pilot_1p7b \
    --heartbeat runs/pilot_qwen3_1p7b/heartbeat.json --stall-minutes 45 -- \
    python -m reconsider run configs/pilot_qwen3_1p7b.toml

python -m reconsider.supervise status
python -m reconsider.supervise stop NAME        # stop for good (no restarts); resume later with run/queue
```

The guardian relaunches a supervisor that died. On Windows, register it once with
Task Scheduler (every 5 minutes):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_guardian.ps1      # -Remove to uninstall
```

On Linux, use cron or `while true; do python -m reconsider.supervise guardian; sleep 300; done`.
On Kaggle, the notebook wraps the supervisor in a retry loop.

Every stage appends results after each chunk and skips work already on disk, so
a restart continues instead of starting over.

## Outputs (per run folder)

`trajectories.jsonl`, `e0.jsonl`, `trials.jsonl` (one row per continuation, with
strategy, correctness, quality and the four stages), `probe.jsonl`,
`timing.jsonl` (tokens/s), `heartbeat.json`, then from `analyze`:
`report.md`, `summary.json`, `switch_rates.csv`, `trials_labelled.csv`, `e0_items.csv`.

## Status

- [x] Phase 0 harness: prefill + cue on vLLM / HF, switch detectors (F2 complete, F1/F3 drafts), logging, oracle, analysis
- [ ] Phase 1 pilot: run `kaggle/pilot.ipynb` for Qwen3 1.7B, 4B, 8B; write down the G1 decision
- [ ] Phase 2: hand-label 300 continuations to validate the detectors (target precision and recall ≥ 0.9)
