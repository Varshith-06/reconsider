"""Backend interface: raw-prompt completion, next-token choice log-probs, hidden states."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class Completion:
    text: str
    n_tokens: int
    finish_reason: str  # "stop" | "length"

    @property
    def hit_cap(self) -> bool:
        return self.finish_reason == "length"


@dataclass
class SamplingConfig:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 1500
    seed: int | None = None
    stop: list[str] | None = None


class Backend(ABC):
    """All prompts are raw strings that already contain the chat template."""

    name: str = "base"
    tokenizer: Any = None

    @abstractmethod
    def generate(self, prompts: Sequence[str], n: int, cfg: SamplingConfig) -> list[list[Completion]]:
        """n samples per prompt."""

    @abstractmethod
    def choice_logprobs(self, prompts: Sequence[str], options: Sequence[str]) -> list[dict[str, float]]:
        """Log-prob of each option as the very next token (first token of the option string)."""

    def count_tokens(self, text: str) -> int:
        if self.tokenizer is None:
            return max(1, len(text) // 4)
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def hidden_states(self, prompts: Sequence[str], layers: Sequence[int]) -> Any:  # pragma: no cover - optional
        raise NotImplementedError(f"{self.name} backend cannot return hidden states; use the hf backend")

    @property
    def n_layers(self) -> int | None:
        return None


def make_backend(kind: str, **kwargs: Any) -> Backend:
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(**kwargs)
    if kind == "hf":
        from .hf import HFBackend

        return HFBackend(**kwargs)
    if kind == "mock":
        from .mock import MockBackend

        return MockBackend(**kwargs)
    raise ValueError(f"unknown backend {kind!r}")
