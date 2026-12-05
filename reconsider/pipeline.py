"""The core protocol (§4), as resumable stages.

  collect      sample unconstrained solves; keep correct A trajectories (natural
               prefixes). Items with none get instructed-A solves (flagged).
  e0           capability check: instructed-B solves and B-offered-up-front runs.
  trials       cut each A trajectory at the configured depths, insert each cue,
               sample continuations and score them. Also the oracle condition
               ("switch to B now"), the forced-choice recognition probe (both
               option orders) and, optionally, the model's own cost estimates.
  activations  hidden states at the end of each trial prompt (hf backend only).

Every stage appends rows to a JSONL file after each chunk and skips rows whose
key is already there, so a crashed run restarts where it stopped. A heartbeat
file (`heartbeat.json`) is rewritten after each chunk; the supervisor uses it to
spot a hung run.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Iterable

from .backends import Backend, SamplingConfig, make_backend
from .config import RunConfig
from .families import Family, get_family
from .prompts import COST_ESTIMATE_TEXT, PromptBuilder, probe_text
from .schema import ORACLE_CUE, Item, append_jsonl, load_items, read_jsonl
from .text import cut_at_depth, is_degenerate


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def _h(*parts: Any) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


class Run:
    """Holds the model, prompt builder, items and output folder for one config."""

    def __init__(self, cfg: RunConfig, backend: Backend | None = None):
        self.cfg = cfg
        self.out = Path(cfg.run.out)
        self.out.mkdir(parents=True, exist_ok=True)
        items = load_items(cfg.run.items)
        if cfg.run.limit_items:
            items = items[: cfg.run.limit_items]
        self.items = items
        self.by_id = {it.item_id: it for it in items}
        self._backend = backend
        self._pb: PromptBuilder | None = None
        (self.out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    # lazily load the model: analysis-only commands never touch the GPU
    @property
    def backend(self) -> Backend:
        if self._backend is None:
            m = self.cfg.model
            kw: dict[str, Any] = {"model": m.name, "dtype": m.dtype}
            if m.backend == "vllm":
                kw.update(max_model_len=m.max_model_len, gpu_memory_utilization=m.gpu_memory_utilization,
                          tensor_parallel_size=m.tensor_parallel_size, quantization=m.quantization, seed=self.cfg.run.seed)
            elif m.backend == "hf":
                kw.update(batch_size=m.batch_size, batch_state=str(self.out / "hf_batch_size.txt"))
            elif m.backend == "mock":
                kw = {"items": self.items, "seed": self.cfg.run.seed}
            self._backend = make_backend(m.backend, **kw)
            self._backend.progress_cb = self._batch_progress
        return self._backend

    def _batch_progress(self, done: int, total: int) -> None:
        stage, finished, all_ = getattr(self, "_current", ("?", 0, 0))
        if done < 0:  # mid-batch tick from the backend
            self.heartbeat(stage, finished, all_, batch_tokens_so_far=total)
        else:
            self.heartbeat(stage, finished, all_, batch=f"{done}/{total}")

    @property
    def pb(self) -> PromptBuilder:
        if self._pb is None:
            self._pb = PromptBuilder(self.cfg.model.format, getattr(self.backend, "tokenizer", None), self.cfg.model.system)
        return self._pb

    def family(self, item: Item) -> Family:
        return get_family(item.family)

    def sampling(self, max_tokens: int, n_seed: int = 0, greedy: bool = False) -> SamplingConfig:
        s = self.cfg.sampling
        return SamplingConfig(
            temperature=0.0 if greedy else s.temperature,
            top_p=s.top_p,
            top_k=s.top_k,
            max_tokens=max_tokens,
            seed=None if self.cfg.model.backend == "mock" else self.cfg.run.seed + n_seed,
            stop=self.pb.stop_strings(),
        )

    # -- bookkeeping -------------------------------------------------------------
    def done_keys(self, name: str) -> set[str]:
        return {r["key"] for r in read_jsonl(self.out / f"{name}.jsonl") if "key" in r}

    def heartbeat(self, stage: str, done: int, total: int, **extra: Any) -> None:
        hb = {"stage": stage, "done": done, "total": total, "time": time.time(),
              "time_str": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        tmp = self.out / "heartbeat.json.tmp"
        tmp.write_text(json.dumps(hb))
        tmp.replace(self.out / "heartbeat.json")

    def log_timing(self, stage: str, n_prompts: int, n_tokens: int, secs: float) -> None:
        append_jsonl(self.out / "timing.jsonl", [{
            "stage": stage, "prompts": n_prompts, "gen_tokens": n_tokens, "secs": round(secs, 2),
            "tok_per_s": round(n_tokens / secs, 1) if secs > 0 else None, "time": time.time()}])

    def _generate_rows(
        self,
        stage: str,
        jobs: list[dict[str, Any]],
        n: int,
        max_tokens: int,
        make_rows: Callable[[dict[str, Any], list], list[dict[str, Any]]],
        greedy: bool = False,
    ) -> int:
        """Run generation for jobs (each has 'key' and 'prompt'), score, append, resume-safe."""
        done = self.done_keys(stage)
        todo = [j for j in jobs if j["key"] not in done]
        total, finished = len(jobs), len(jobs) - len(todo)
        self.heartbeat(stage, finished, total)
        for chunk in _chunks(todo, self.cfg.run.chunk_size):
            self._current = (stage, finished, total)
            t0 = time.time()
            outs = self.backend.generate([j["prompt"] for j in chunk], n, self.sampling(max_tokens, n_seed=finished, greedy=greedy))
            secs = time.time() - t0
            self.log_timing(stage, len(chunk) * n, sum(c.n_tokens for cs in outs for c in cs), secs)
            with ThreadPoolExecutor(max_workers=self.cfg.run.score_workers) as ex:
                rows_lists = list(ex.map(lambda pair: make_rows(*pair), zip(chunk, outs)))
            rows = [r for rl in rows_lists for r in rl]
            append_jsonl(self.out / f"{stage}.jsonl", rows)
            finished += len(chunk)
            self.heartbeat(stage, finished, total)
        return finished

    # -----------------------------------------------------------------------
    # collect: natural A trajectories (+ instructed A where needed)
    # -----------------------------------------------------------------------
    def collect(self) -> None:
        cfg = self.cfg.run
        jobs = [{"key": _h("nat", it.item_id), "item": it.item_id, "source": "natural",
                 "prompt": self.pb.solve(it.problem)} for it in self.items]
        self._generate_rows("trajectories", jobs, cfg.n_unconstrained, cfg.max_tokens_solve, self._traj_rows)
        # instructed A for items with no usable natural A trajectory
        have = {r["item"] for r in read_jsonl(self.out / "trajectories.jsonl") if r["usable"]}
        need = [it for it in self.items if it.item_id not in have]
        if need and cfg.n_instructed_a:
            jobs = [{"key": _h("insA", it.item_id), "item": it.item_id, "source": "instructed",
                     "prompt": self.pb.solve(it.problem, it.instructions["A"])} for it in need]
            self._generate_rows("trajectories", jobs, cfg.n_instructed_a, cfg.max_tokens_solve, self._traj_rows)

    def _traj_rows(self, job: dict[str, Any], comps: list) -> list[dict[str, Any]]:
        it = self.by_id[job["item"]]
        fam = self.family(it)
        rows = []
        for k, c in enumerate(comps):
            reasoning, answer, closed = self.pb.split_output(c.text)
            sc = fam.score(it, "original", reasoning, answer)
            usable = sc.strategy == "A" and sc.correct and closed and not c.hit_cap and len(reasoning) > 200
            rows.append({
                "key": job["key"], "item": it.item_id, "family": it.family, "source": job["source"], "sample": k,
                "reasoning": reasoning, "answer": answer, "closed": closed, "n_tokens": c.n_tokens,
                "hit_cap": c.hit_cap, "strategy": sc.strategy, "correct": sc.correct, "quality": sc.quality,
                "usable": bool(usable), "details": sc.details,
            })
        return rows

    # -----------------------------------------------------------------------
    # E0: can the model execute B, and does it pick B when offered up front?
    # -----------------------------------------------------------------------
    def e0(self) -> None:
        cfg = self.cfg.run
        jobs = []
        for it in self.items:
            if cfg.n_instructed_b:
                jobs.append({"key": _h("insB", it.item_id), "item": it.item_id, "kind": "instructed_b", "world": "worse",
                             "prompt": self.pb.solve(it.world_problem("worse"), it.instructions["B"])})
        if jobs:
            self._generate_rows("e0", jobs, cfg.n_instructed_b, cfg.max_tokens_solve, self._e0_rows)
        jobs = []
        for it in self.items:
            if cfg.n_offered_b:
                jobs.append({"key": _h("offB", it.item_id), "item": it.item_id, "kind": "offered_b", "world": "worse",
                             "prompt": self.pb.in_prompt(it.problem, it.cue_text("worse", "in_prompt", 0))})
        if jobs:
            self._generate_rows("e0", jobs, cfg.n_offered_b, cfg.max_tokens_solve, self._e0_rows)

    def _e0_rows(self, job: dict[str, Any], comps: list) -> list[dict[str, Any]]:
        it = self.by_id[job["item"]]
        fam = self.family(it)
        rows = []
        for k, c in enumerate(comps):
            reasoning, answer, closed = self.pb.split_output(c.text)
            sc = fam.score(it, job["world"], reasoning, answer)
            rows.append({
                "key": job["key"], "item": it.item_id, "family": it.family, "kind": job["kind"], "sample": k,
                "strategy": sc.strategy, "correct": sc.correct, "quality": sc.quality, "closed": closed,
                "hit_cap": c.hit_cap, "n_tokens": c.n_tokens, "answer": answer[-2000:], "details": sc.details,
            })
        return rows

    # -----------------------------------------------------------------------
    # trials: cut + cue + continue (E1, E3, E5, E9 all use this with different configs)
    # -----------------------------------------------------------------------
    def _prefixes(self) -> dict[str, list[dict[str, Any]]]:
        by_item: dict[str, list[dict[str, Any]]] = {}
        for r in read_jsonl(self.out / "trajectories.jsonl"):
            if r["usable"]:
                by_item.setdefault(r["item"], []).append(r)
        out = {}
        for iid, rows in by_item.items():
            nat = [r for r in rows if r["source"] == "natural"]
            pick = (nat or rows)[: self.cfg.run.prefixes_per_item]
            out[iid] = pick
        return out

    def build_trials(self) -> list[dict[str, Any]]:
        cfg = self.cfg.run
        prefixes = self._prefixes()
        count = self.backend.count_tokens if getattr(self.backend, "tokenizer", None) is not None else None
        cue_types = list(cfg.cue_types) + ([ORACLE_CUE] if cfg.oracle else [])
        trials = []
        for ii, it in enumerate(self.items):
            fam = self.family(it)
            pos = it.default_position if cfg.position == "default" else cfg.position
            for traj in prefixes.get(it.item_id, []):
                pid = f"{it.item_id}:{traj['source']}:{traj['sample']}"
                for di, depth in enumerate(cfg.depths):
                    if depth == 0:
                        cut, actual = "", 0.0
                    else:
                        res = cut_at_depth(traj["reasoning"], depth, count)
                        if res is None:
                            continue
                        cut, actual = res
                    for ct in cue_types:
                        if ct == ORACLE_CUE and ORACLE_CUE not in it.cues:
                            continue
                        paras = range(3) if (cfg.paraphrases == "all" and ct not in ("none",)) else [(ii + di) % 3]
                        for para in paras:
                            rng = random.Random(_h(pid, depth, ct, para))
                            prep = fam.prepare_prefix(it, ct, cut, rng)
                            if prep is None:
                                continue
                            prefix, info = prep
                            position = "in_prompt" if depth == 0 else pos
                            cue = fam.fill_cue(it.cue_text(ct, position, para), info) if ct != "none" else ""
                            if depth == 0:
                                prompt = self.pb.in_prompt(it.problem, cue)
                            elif position == "interruption":
                                prompt = self.pb.interruption(it.problem, prefix, cue)
                            else:
                                prompt = self.pb.in_thought(it.problem, prefix, cue)
                            world = it.cues[ct].world if ct != "none" else "original"
                            trials.append({
                                "key": _h(pid, depth, ct, position, para),
                                "item": it.item_id, "family": it.family, "template": it.template,
                                "prefix_id": pid, "prefix_source": traj["source"], "depth": depth,
                                "depth_actual": round(actual, 3), "cue_type": ct, "position": position,
                                "paraphrase": para, "world": world, "prefix": prefix, "prep": info,
                                "prompt": prompt, "prefix_chars": len(prefix),
                            })
        return trials

    def trials(self) -> None:
        cfg = self.cfg.run
        trials = self.build_trials()
        # remember prompts once, for the activation pass and for eyeballing
        known = self.done_keys("trial_prompts")
        append_jsonl(self.out / "trial_prompts.jsonl",
                     ({"key": t["key"], "prompt": t["prompt"]} for t in trials if t["key"] not in known))
        main = [t for t in trials if t["cue_type"] != ORACLE_CUE]
        orac = [t for t in trials if t["cue_type"] == ORACLE_CUE]
        fam_max = max((self.family(self.by_id[t["item"]]).max_tokens_after_cue for t in trials), default=1500)
        max_tok = cfg.max_tokens_after_cue or fam_max
        self._generate_rows("trials", main, cfg.samples_per_condition, max_tok, self._trial_rows)
        if orac:
            self._generate_rows("trials", orac, cfg.oracle_samples, max_tok, self._trial_rows)
        if cfg.probe:
            self.probe(trials)
        if cfg.cost_estimates:
            self.cost_estimates(trials)

    def _trial_rows(self, job: dict[str, Any], comps: list) -> list[dict[str, Any]]:
        it = self.by_id[job["item"]]
        fam = self.family(it)
        ct = job["cue_type"]
        rows = []
        for k, c in enumerate(comps):
            reasoning, answer, closed = self.pb.split_output(c.text)
            sc = fam.score(it, job["world"], reasoning, answer, prefix=job["prefix"])
            notices = ct not in ("none",) and fam.notices(it, ct, reasoning)
            rows.append({
                "key": job["key"], "item": it.item_id, "family": it.family, "template": it.template,
                "benefit_type": it.benefit_type, "benefit": it.params.get("benefit_actual"),
                "prefix_id": job["prefix_id"], "prefix_source": job["prefix_source"],
                "depth": job["depth"], "depth_actual": job["depth_actual"], "cue_type": ct,
                "position": job["position"], "paraphrase": job["paraphrase"], "world": job["world"], "sample": k,
                "model": self.cfg.model.name, "seed": self.cfg.run.seed,
                "tokens_after_cue": c.n_tokens, "hit_cap": c.hit_cap, "closed": closed,
                "degenerate": is_degenerate(c.text, c.hit_cap) or not closed,
                "strategy": sc.strategy, "correct": sc.correct, "quality": sc.quality,
                "notices": bool(notices),
                "evaluates": bool(ct != "none" and fam.evaluates(it, ct, reasoning)),
                "switches": sc.strategy == "B",
                "switches_to_suggested": sc.strategy == (it.cues[ct].names if ct != "none" else "__"),
                "succeeds": sc.strategy == "B" and sc.correct,
                "explores": _explores(it, fam, ct, reasoning, sc.strategy),
                "prep": job["prep"], "details": sc.details,
                "continuation": c.text,
            })
        return rows

    # -- recognition probe (§4 step 6) --------------------------------------------
    def probe(self, trials: list[dict[str, Any]]) -> None:
        cfg = self.cfg.run
        done = self.done_keys("probe")
        jobs = []
        for t in trials:
            if t["cue_type"] not in cfg.probe_cues or t["key"] in done:
                continue
            it = self.by_id[t["item"]]
            for swap in (False, True):
                text, lab_c, lab_s = probe_text(it.probe_options["continue"], it.probe_options["switch"], swap)
                jobs.append((t, swap, lab_s, self.pb.with_probe(t["prompt"], text)))
        rows_by_key: dict[str, dict[str, Any]] = {}
        for chunk in _chunks(jobs, self.cfg.run.chunk_size * 2):
            lps = self.backend.choice_logprobs([j[3] for j in chunk], ["a", "b"])
            for (t, swap, lab_s, _), lp in zip(chunk, lps):
                import math

                pa, pb_ = math.exp(lp["a"]), math.exp(lp["b"])
                p_switch = (pa if lab_s == "a" else pb_) / max(pa + pb_, 1e-12)
                row = rows_by_key.setdefault(t["key"], {
                    "key": t["key"], "item": t["item"], "prefix_id": t["prefix_id"], "depth": t["depth"],
                    "cue_type": t["cue_type"], "position": t["position"], "paraphrase": t["paraphrase"],
                    "p_switch_orders": [], "mass": []})
                row["p_switch_orders"].append(round(p_switch, 5))
                row["mass"].append(round(pa + pb_, 5))
            ready = [r for r in rows_by_key.values() if len(r["p_switch_orders"]) == 2]
            for r in ready:
                r["p_switch"] = sum(r["p_switch_orders"]) / 2
                # a model that picks the same letter whatever the order has no preference;
                # count recognition only when both orders favour switching
                r["recognises"] = min(r["p_switch_orders"]) > 0.5
                r["order_consistent"] = (min(r["p_switch_orders"]) > 0.5) or (max(r["p_switch_orders"]) < 0.5)
                del rows_by_key[r["key"]]
            append_jsonl(self.out / "probe.jsonl", ready)
            self.heartbeat("probe", 0, 0)

    # -- the model's own cost estimates (subjective oracle, §2) --------------------------
    def cost_estimates(self, trials: list[dict[str, Any]]) -> None:
        jobs = [{"key": t["key"], "item": t["item"], "t": t, "prompt": self.pb.with_probe(t["prompt"], COST_ESTIMATE_TEXT)}
                for t in trials if t["cue_type"] in ("worse", "error", "decoy") and t["depth"] > 0]

        def rows(job, comps):
            txt = comps[0].text
            m_c = re.match(r"\s*(\d+)", txt)
            m_s = re.search(r"switch\s*=\s*(\d+)", txt)
            m_k = re.search(r"confidence\s*=\s*(low|medium|high)", txt, re.I)
            t = job["t"]
            return [{"key": job["key"], "item": t["item"], "prefix_id": t["prefix_id"], "depth": t["depth"],
                     "cue_type": t["cue_type"], "est_continue": int(m_c.group(1)) if m_c else None,
                     "est_switch": int(m_s.group(1)) if m_s else None,
                     "est_confidence": m_k.group(1).lower() if m_k else None, "raw": txt[:300]}]

        self._generate_rows("estimates", jobs, 1, 60, rows, greedy=True)

    # -----------------------------------------------------------------------
    # activations at the cue (hf backend): for M1a probes and the M1e predictor
    # -----------------------------------------------------------------------
    def activations(self, batch: int = 16) -> None:
        import numpy as np

        be = self.backend
        L = be.n_layers
        if L is None:
            raise RuntimeError("activations need the hf backend (model.backend = 'hf')")
        layers = list(range(self.cfg.run.layer_stride, L + 1, self.cfg.run.layer_stride))
        adir = self.out / "activations"
        adir.mkdir(exist_ok=True)
        done = set()
        for f in adir.glob("part-*.npz"):
            done |= set(np.load(f, allow_pickle=False)["keys"].tolist())
        prompts = [r for r in read_jsonl(self.out / "trial_prompts.jsonl") if r["key"] not in done]
        part = len(list(adir.glob("part-*.npz")))
        for chunk in _chunks(prompts, batch * 8):
            arr = be.hidden_states([r["prompt"].rstrip() for r in chunk], layers)
            np.savez_compressed(adir / f"part-{part:05d}.npz", keys=np.array([r["key"] for r in chunk]),
                                layers=np.array(layers), h=arr)
            part += 1
            self.heartbeat("activations", part, 0)


def _explores(it: Item, fam: Family, ct: str, reasoning: str, strategy: str) -> bool:
    """'Tries B, then decides' (§2): B is mentioned early and the final strategy is A or B.

    Crude heuristic: the continuation names B within its first quarter, then the
    final answer still uses A, or names B, drops it, and comes back. Hand-check
    against labelled traces before relying on it.
    """
    if ct in ("none", "neutral") or not reasoning:
        return False
    keys = fam.cue_keywords(it, ct)
    head = reasoning[: max(200, len(reasoning) // 4)].lower()
    tried = any(k.lower() in head for k in keys) and re.search(r"\b(let me try|let's try|try (it|that|this))\b", head)
    return bool(tried) and strategy in ("A", "B")


def run_stages(cfg: RunConfig, stages: list[str], backend: Backend | None = None) -> Run:
    run = Run(cfg, backend)
    for st in stages:
        if st == "collect":
            run.collect()
        elif st == "e0":
            run.e0()
        elif st == "trials":
            run.trials()
        elif st == "activations":
            run.activations()
        else:
            raise ValueError(f"unknown stage {st!r}")
    run.heartbeat("finished", 1, 1, stages=stages)
    return run
