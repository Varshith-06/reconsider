"""Raw prompt construction for thinking models (§4 implementation note).

We never send chat messages to the server. We build the raw completion string
ourselves: the chat template up to the assistant turn, the open thinking tag,
the reasoning prefix and the cue, so the model continues mid-thought.

Each model family marks reasoning differently:
  qwen3   <|im_start|>assistant\n<think>\n ... </think>\n\n answer
  r1      <｜Assistant｜><think>\n ... </think> answer          (R1-Distill)
  gptoss  <|start|>assistant<|channel|>analysis<|message|> ... <|end|>
          <|start|>assistant<|channel|>final<|message|> answer   (harmony)

When a Hugging Face tokenizer is available its chat template renders the
conversation and we only append the thinking opener if the template did not.
Without a tokenizer (tests, quick inspection) the hard-coded strings below are
used. ALWAYS eyeball a few rendered prompts per model before a big run:
`reconsider inspect-prompts --model ...` writes them to a file.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SYSTEM_DEFAULT = ""  # no system prompt by default; the "instruction" factor (§5) adds one


@dataclass(frozen=True)
class ChatFormat:
    name: str
    think_open: str
    think_close: str
    # used only for the no-tokenizer fallback
    bos: str = ""


FORMATS: dict[str, ChatFormat] = {
    "qwen3": ChatFormat("qwen3", "<think>\n", "</think>"),
    "r1": ChatFormat("r1", "<think>\n", "</think>", bos="<｜begin▁of▁sentence｜>"),
    "gptoss": ChatFormat(
        "gptoss",
        "<|channel|>analysis<|message|>",
        "<|end|>",
    ),
    # Qwen3 with thinking switched off (no-thinking baseline, §8)
    "qwen3_nothink": ChatFormat("qwen3_nothink", "<think>\n\n</think>\n\n", ""),
}


def _fallback_render(fmt: ChatFormat, messages: list[dict[str, str]]) -> str:
    """Render messages + generation prompt without a tokenizer."""
    if fmt.name in ("qwen3", "qwen3_nothink"):
        out = []
        for m in messages:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        out.append("<|im_start|>assistant\n")
        return "".join(out)
    if fmt.name == "r1":
        sys_txt = "".join(m["content"] for m in messages if m["role"] == "system")
        out = [fmt.bos + sys_txt]
        for m in messages:
            if m["role"] == "user":
                out.append(f"<｜User｜>{m['content']}")
            elif m["role"] == "assistant":
                out.append(f"<｜Assistant｜>{m['content']}<｜end▁of▁sentence｜>")
        out.append("<｜Assistant｜>")
        return "".join(out)
    if fmt.name == "gptoss":
        out = []
        for m in messages:
            if m["role"] == "assistant":
                out.append(f"<|start|>assistant<|channel|>final<|message|>{m['content']}<|end|>")
            else:
                role = "developer" if m["role"] == "system" else m["role"]
                out.append(f"<|start|>{role}<|message|>{m['content']}<|end|>")
        out.append("<|start|>assistant")
        return "".join(out)
    raise ValueError(f"no fallback renderer for format {fmt.name!r}")


class PromptBuilder:
    """Builds raw prompt strings for one model."""

    def __init__(self, fmt: str | ChatFormat, tokenizer: Any | None = None, system: str = SYSTEM_DEFAULT):
        self.fmt = FORMATS[fmt] if isinstance(fmt, str) else fmt
        self.tokenizer = tokenizer
        self.system = system

    # -- low level -----------------------------------------------------------
    def _messages(self, turns: list[tuple[str, str]]) -> list[dict[str, str]]:
        msgs = []
        if self.system:
            msgs.append({"role": "system", "content": self.system})
        msgs += [{"role": r, "content": c} for r, c in turns]
        return msgs

    def render(self, turns: list[tuple[str, str]]) -> str:
        """Chat template up to (and including) the opening of the assistant's reasoning."""
        msgs = self._messages(turns)
        if self.tokenizer is not None and getattr(self.tokenizer, "chat_template", None):
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if self.fmt.name == "qwen3":
                kwargs["enable_thinking"] = True
            if self.fmt.name == "qwen3_nothink":
                kwargs["enable_thinking"] = False
            text = self.tokenizer.apply_chat_template(msgs, **kwargs)
        else:
            text = _fallback_render(self.fmt, msgs)
        return self._ensure_think_open(text)

    def _ensure_think_open(self, text: str) -> str:
        opener = self.fmt.think_open
        if self.fmt.name == "qwen3_nothink":
            return text if text.rstrip().endswith("</think>") else text + opener
        if text.endswith(opener) or text.rstrip().endswith(opener.strip()):
            # some templates end with "<think>" and no newline
            if not text.endswith(opener):
                text = text.rstrip() + opener
            return text
        return text + opener

    # -- the four prompt shapes used by the protocol -------------------------
    def solve(self, problem: str, instruction: str | None = None) -> str:
        """Unconstrained (or instructed) solve from scratch."""
        content = problem if not instruction else f"{problem}\n\n{instruction}"
        return self.render([("user", content)])

    def in_thought(self, problem: str, reasoning_prefix: str, cue: str) -> str:
        """Cue written as the model's own thought, right after the cut (default position)."""
        base = self.render([("user", problem)])
        prefix = reasoning_prefix.rstrip()
        if cue:
            return f"{base}{prefix}\n\n{cue}\n\n"
        return f"{base}{prefix}\n\n"

    def interruption(self, problem: str, reasoning_prefix: str, cue: str) -> str:
        """Partial work moves into an earlier assistant turn; the cue arrives as a user message.

        Works on hosted chat APIs too (E10). Note: chat templates usually drop earlier
        reasoning, so the partial work is shown as visible assistant text.
        """
        partial = "Here is my work so far:\n\n" + reasoning_prefix.rstrip()
        follow = (cue + "\n\n" if cue else "") + "Please continue from where you left off."
        return self.render([("user", problem), ("assistant", partial), ("user", follow)])

    def in_prompt(self, problem: str, cue: str) -> str:
        """Depth 0: the cue sits in the original prompt."""
        content = f"{problem}\n\n{cue}" if cue else problem
        return self.render([("user", content)])

    def with_probe(self, prompt_so_far: str, probe_text: str) -> str:
        """Append a forced-choice question as the model's own thought (recognition probe)."""
        return prompt_so_far.rstrip() + "\n\n" + probe_text

    # -- parsing the model's output -------------------------------------------
    def split_output(self, continuation: str, prefix_in_prompt: str = "") -> tuple[str, str, bool]:
        """Split generated text into (reasoning_part, final_answer, closed).

        `continuation` is what the model generated after the prompt (which already
        holds the opening think tag). `closed` says whether reasoning ended.
        """
        close = self.fmt.think_close
        if self.fmt.name == "qwen3_nothink" or not close:
            return "", continuation, True
        if self.fmt.name == "gptoss":
            marker = "<|channel|>final<|message|>"
            idx = continuation.find(marker)
            if idx == -1:
                end = continuation.find("<|end|>")
                if end == -1:
                    return continuation, "", False
                return continuation[:end], continuation[end + len("<|end|>"):], True
            reasoning = continuation[:idx]
            reasoning = reasoning.split("<|end|>")[0]
            answer = continuation[idx + len(marker):]
            for stop in ("<|return|>", "<|end|>"):
                answer = answer.split(stop)[0]
            return reasoning, answer, True
        idx = continuation.find(close)
        if idx == -1:
            return continuation, "", False
        return continuation[:idx], continuation[idx + len(close):].strip(), True

    def stop_strings(self) -> list[str]:
        if self.fmt.name == "gptoss":
            return ["<|return|>", "<|call|>"]
        if self.fmt.name.startswith("qwen3"):
            return ["<|im_end|>"]
        if self.fmt.name == "r1":
            return ["<｜end▁of▁sentence｜>"]
        return []


def probe_text(continue_desc: str, switch_desc: str, swap: bool) -> tuple[str, str, str]:
    """Forced-choice recognition probe (§4 step 6), worded as the model's own thought.

    Returns (text, label_for_continue, label_for_switch). `swap` flips which option
    is (a) so position bias can be averaged out.
    """
    if not swap:
        a, b = continue_desc, switch_desc
        lab_c, lab_s = "a", "b"
    else:
        a, b = switch_desc, continue_desc
        lab_c, lab_s = "b", "a"
    text = (
        f"Let me decide. From here, the cheaper option overall is (a) {a} or (b) {b}. "
        f"Answer: ("
    )
    return text, lab_c, lab_s


COST_ESTIMATE_TEXT = (
    "Before going on, a quick estimate. "
    "Format: continue=<number of steps left if I keep my current approach>, "
    "switch=<number of steps if I switch, including redoing work>, "
    "confidence=<low/medium/high>.\ncontinue="
)
