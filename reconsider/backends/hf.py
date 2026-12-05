"""Hugging Face transformers backend.

Slower than vLLM but runs anywhere torch runs (including Windows), and it is the
backend for activations: hidden states at the cue's last token, every k-th
layer (§4 step 6), for the M1a probes and the M1e outcome predictor.
"""
from __future__ import annotations

from typing import Any, Sequence

from .base import Backend, Completion, SamplingConfig


class HFBackend(Backend):
    name = "hf"

    def __init__(self, model: str, dtype: str = "auto", device: str | None = None, batch_size: int = 8,
                 batch_state: str | None = None, **_: Any):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        torch_dtype = {"auto": "auto", "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch_dtype).to(self.device)
        self.model.eval()
        # a batch size learned from an earlier out-of-memory crash survives restarts
        self.batch_state = batch_state
        if batch_state:
            import os

            if os.path.exists(batch_state):
                try:
                    batch_size = min(batch_size, int(open(batch_state).read().strip()))
                except ValueError:
                    pass
        self.batch_size = batch_size

    @property
    def n_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    def _encode(self, prompts: Sequence[str]):
        enc = self.tokenizer(list(prompts), add_special_tokens=False, return_tensors="pt", padding=True)
        return {k: v.to(self.device) for k, v in enc.items()}

    def _is_oom(self, e: BaseException) -> bool:
        return isinstance(e, self.torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()

    def generate(self, prompts: Sequence[str], n: int, cfg: SamplingConfig) -> list[list[Completion]]:
        """Each of the n samples is its own sequence; `batch_size` sequences run at once.

        On a CUDA out-of-memory error the batch size is halved (and stays halved) and the
        batch is retried, so a long-running job adapts instead of crashing.
        """
        torch = self.torch
        stop = cfg.stop or []
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
        flat = [p for p in prompts for _ in range(n)]
        texts: list[Completion] = []
        i = 0
        while i < len(flat):
            bs = max(1, self.batch_size)
            chunk = flat[i : i + bs]
            try:
                texts.extend(self._generate_batch(chunk, cfg, stop))
                i += len(chunk)
                self._progress(i, len(flat))
            except Exception as e:  # noqa: BLE001
                if not self._is_oom(e) or bs == 1:
                    raise
                del e
                self.batch_size = bs // 2
                if self.batch_state:
                    with open(self.batch_state, "w") as f:
                        f.write(str(self.batch_size))
                print(f"[hf backend] CUDA out of memory at batch {bs}; retrying with {self.batch_size}", flush=True)
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001  the CUDA context can be unusable after an OOM;
                    raise SystemExit(75)  # exit so the supervisor restarts us with the smaller batch
        return [texts[j * n : (j + 1) * n] for j in range(len(prompts))]

    def _step_heartbeat(self):
        """A stopping criterion that never stops: it refreshes the heartbeat every 60 s mid-batch,
        so a long but healthy batch is not mistaken for a hang."""
        import time

        from transformers import StoppingCriteria

        backend = self

        class _Beat(StoppingCriteria):
            def __init__(self):
                self.last = time.time()
                self.steps = 0

            def __call__(self, input_ids, scores, **kw):
                self.steps += 1
                if time.time() - self.last > 60:
                    self.last = time.time()
                    backend._progress(-1, self.steps)  # -1: mid-batch, second value = tokens so far
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        torch = self.torch
        return _Beat()

    def _generate_batch(self, chunk: list[str], cfg: SamplingConfig, stop: list[str]) -> list[Completion]:
        torch = self.torch
        from transformers import StoppingCriteriaList

        enc = self._encode(chunk)
        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                do_sample=cfg.temperature > 0,
                temperature=cfg.temperature if cfg.temperature > 0 else None,
                top_p=cfg.top_p if cfg.temperature > 0 else None,
                top_k=cfg.top_k if cfg.temperature > 0 else None,
                max_new_tokens=cfg.max_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                stop_strings=stop or None,
                tokenizer=self.tokenizer if stop else None,
                stopping_criteria=StoppingCriteriaList([self._step_heartbeat()]),
            )
        plen = enc["input_ids"].shape[1]
        new = gen[:, plen:].tolist()
        del gen, enc
        eos = self.tokenizer.eos_token_id
        pad = self.tokenizer.pad_token_id
        out = []
        for ids in new:
            n_tok = len(ids)
            while n_tok and ids[n_tok - 1] == pad:
                n_tok -= 1
            ids = ids[:n_tok]
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            hit_eos = bool(ids) and (ids[-1] == eos or any(text.endswith(s) for s in stop))
            for s in stop:
                if s in text:
                    text = text[: text.index(s)]
            special = self.tokenizer.eos_token or ""
            if special and text.endswith(special):
                text = text[: -len(special)]
            finish = "stop" if hit_eos or n_tok < cfg.max_tokens else "length"
            out.append(Completion(text, n_tok, finish))
        return out

    def choice_logprobs(self, prompts: Sequence[str], options: Sequence[str]) -> list[dict[str, float]]:
        torch = self.torch
        opt_ids = {o: self.tokenizer(o, add_special_tokens=False)["input_ids"][0] for o in options}
        res = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self._encode(prompts[i : i + self.batch_size])
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            for row in lp:
                res.append({o: float(row[t]) for o, t in opt_ids.items()})
        return res

    def hidden_states(self, prompts: Sequence[str], layers: Sequence[int]):
        """Array [n_prompts, len(layers), hidden] at each prompt's last token (fp16 to save space)."""
        import numpy as np

        torch = self.torch
        outs = []
        for i in range(0, len(prompts), self.batch_size):
            enc = self._encode(prompts[i : i + self.batch_size])
            with torch.no_grad():
                hs = self.model(**enc, output_hidden_states=True).hidden_states
            # hidden_states[0] is the embedding layer; layer L output is index L
            stacked = torch.stack([hs[L][:, -1, :] for L in layers], dim=1)
            outs.append(stacked.to(torch.float16).cpu().numpy())
        return np.concatenate(outs, axis=0)
