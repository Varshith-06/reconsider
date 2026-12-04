"""Run configuration, loaded from a TOML file (see configs/)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-1.7B"
    format: str = "qwen3"  # qwen3 | r1 | gptoss | qwen3_nothink
    backend: str = "vllm"  # vllm | hf | mock
    dtype: str = "auto"  # T4 has no bfloat16: use "float16" on Kaggle
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1
    quantization: str | None = None
    batch_size: int = 8  # hf backend only
    system: str = ""  # system prompt (the "instruction" factor, §5)


@dataclass
class SamplingSection:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20


@dataclass
class RunSection:
    items: str = "data/items/f2_pilot.jsonl"
    out: str = "runs/pilot"
    seed: int = 0
    chunk_size: int = 256  # prompts per generate call; results are appended after each chunk
    # collect / E0
    n_unconstrained: int = 8
    n_instructed_a: int = 4  # used only when an item has no natural correct A trajectory
    n_instructed_b: int = 4
    n_offered_b: int = 4
    max_tokens_solve: int = 4096
    # cue trials (E1 and friends)
    prefixes_per_item: int = 1
    depths: list[float] = field(default_factory=lambda: [0.3, 0.6])
    cue_types: list[str] = field(default_factory=lambda: ["none", "neutral", "worse", "error", "decoy"])
    oracle: bool = True  # also run "switch to B now" at every cut (oracle costs)
    oracle_samples: int = 2
    position: str = "default"  # default = the family's default position
    paraphrases: str = "rotate"  # rotate | all
    samples_per_condition: int = 4
    max_tokens_after_cue: int | None = None  # None = family default (1500, 2500 for code)
    probe: bool = True
    probe_cues: list[str] = field(default_factory=lambda: ["none", "worse", "error", "decoy"])
    cost_estimates: bool = False
    score_workers: int = 8
    limit_items: int | None = None
    # activations (hf backend)
    layer_stride: int = 4


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingSection = field(default_factory=SamplingSection)
    run: RunSection = field(default_factory=RunSection)

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> "RunConfig":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        for k, v in (overrides or {}).items():
            sec, key = k.split(".", 1)
            raw.setdefault(sec, {})[key] = v
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunConfig":
        def build(dc, d):
            names = {f.name for f in fields(dc)}
            unknown = set(d) - names
            if unknown:
                raise ValueError(f"unknown keys in [{dc.__name__}]: {sorted(unknown)}")
            return dc(**d)

        return cls(
            model=build(ModelConfig, raw.get("model", {})),
            sampling=build(SamplingSection, raw.get("sampling", {})),
            run=build(RunSection, raw.get("run", {})),
        )
