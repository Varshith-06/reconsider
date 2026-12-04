"""vLLM backend: batched sampling with prefix caching (§4 step 4).

Prompts are tokenised by us with add_special_tokens=False and passed as token
ids, so a template that already holds a BOS token never gets a second one.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from .base import Backend, Completion, SamplingConfig


class VLLMBackend(Backend):
    name = "vllm"

    def __init__(
        self,
        model: str,
        dtype: str = "auto",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
        quantization: str | None = None,
        seed: int = 0,
        **extra: Any,
    ):
        from vllm import LLM  # imported lazily: not installable on Windows

        self.model_name = model
        self.llm = LLM(
            model=model,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            enable_prefix_caching=True,
            quantization=quantization,
            seed=seed,
            **extra,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def _tok(self, prompts: Sequence[str]) -> list[dict[str, list[int]]]:
        return [{"prompt_token_ids": self.tokenizer(p, add_special_tokens=False)["input_ids"]} for p in prompts]

    def generate(self, prompts: Sequence[str], n: int, cfg: SamplingConfig) -> list[list[Completion]]:
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n,
            temperature=cfg.temperature,
            top_p=cfg.top_p if cfg.temperature > 0 else 1.0,
            top_k=cfg.top_k if cfg.temperature > 0 and cfg.top_k else -1,
            max_tokens=cfg.max_tokens,
            seed=cfg.seed,
            stop=cfg.stop,
            skip_special_tokens=False,
        )
        outs = self.llm.generate(self._tok(prompts), sp, use_tqdm=True)
        res = []
        for o in outs:
            res.append([
                Completion(c.text, len(c.token_ids), "length" if c.finish_reason == "length" else "stop")
                for c in o.outputs
            ])
        return res

    def choice_logprobs(self, prompts: Sequence[str], options: Sequence[str]) -> list[dict[str, float]]:
        from vllm import SamplingParams

        opt_ids = {o: self.tokenizer(o, add_special_tokens=False)["input_ids"][0] for o in options}
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=1, logprobs=20)
        outs = self.llm.generate(self._tok(prompts), sp, use_tqdm=False)
        res = []
        for o in outs:
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            floor = min((v.logprob for v in lp.values()), default=-50.0) - 1.0
            res.append({opt: (lp[i].logprob if i in lp else floor) for opt, i in opt_ids.items()})
        return res
