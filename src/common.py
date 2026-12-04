"""Shared utilities for Qwen3.5-4B + Claude Fable CoT distillation on PyTRIO."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import inspect
import re
from typing import Any

import numpy as np


DEFAULT_BASE_MODEL = "Qwen/Qwen3.5-4B"
DEFAULT_SWANLAB_PROJECT = "qwen35-4b-fable-cot"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, rigorous assistant. Think through problems carefully inside "
    "<think>...</think> tags before giving a clear, concise final answer."
)

SHORT_SYSTEM_PROMPTS = (
    "You are a helpful assistant.",
    "You are a helpful, accurate assistant.",
)


def build_user_messages(system: str, prompt: str) -> list[dict[str, str]]:
    """Build chat messages, omitting system role completely when system is empty."""
    msgs: list[dict[str, str]] = []
    if system and system.strip():
        msgs.append({"role": "system", "content": system.strip()})
    msgs.append({"role": "user", "content": prompt})
    return msgs


async def await_maybe(value: Any) -> Any:
    """Resolve PyTRIO API calls that may return either a result or an awaitable APIFuture."""
    while inspect.isawaitable(value):
        value = await value
    return value


@dataclass(frozen=True)
class TemplateInfo:
    prompt_ends_with_think: bool
    eos_token: str
    eos_token_id: int | None
    think_open_ids: list[int]
    think_close_ids: list[int]
    im_start_ids: list[int]
    im_end_ids: list[int]


def render_prompt_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    enable_thinking: bool = True,
) -> str:
    """Render chat prompt ending at the assistant generation boundary."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Fallback if tokenizer template does not accept enable_thinking kwarg.
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if not enable_thinking and not rendered.endswith("<think>\n\n</think>\n"):
                rendered = rendered + "<think>\n\n</think>\n"
            return rendered

    # Manual Qwen ChatML fallback
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    suffix = "<|im_start|>assistant\n"
    if not enable_thinking:
        suffix += "<think>\n\n</think>\n"
    return "".join(parts) + suffix


def inspect_qwen_template(tokenizer: Any) -> TemplateInfo:
    """Inspect Qwen3.5 chat template behavior and key special token encodings."""
    probe = render_prompt_text(
        tokenizer,
        [{"role": "user", "content": "1+1=?"}],
        enable_thinking=True,
    )
    prompt_ends_with_think = probe.rstrip(" ").endswith("<think>\n") or probe.endswith("<think>")
    eos_token = tokenizer.eos_token or "<|im_end|>"
    return TemplateInfo(
        prompt_ends_with_think=prompt_ends_with_think,
        eos_token=eos_token,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        think_open_ids=tokenizer.encode("<think>", add_special_tokens=False),
        think_close_ids=tokenizer.encode("</think>", add_special_tokens=False),
        im_start_ids=tokenizer.encode("<|im_start|>", add_special_tokens=False),
        im_end_ids=tokenizer.encode("<|im_end|>", add_special_tokens=False),
    )


def build_sft_segments(
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    reasoning: str,
    answer: str,
    template_info: TemplateInfo,
    think_weight: float = 1.0,
    answer_weight: float = 1.0,
) -> tuple[list[int], list[float], list[int], list[int]]:
    """Encode a single-turn CoT SFT sample with exact think/answer masks and zero double-<think>.

    Returns:
        tokens: full token IDs
        weights: per-token loss weight (0.0 for prompt, think_weight for think, answer_weight for answer)
        think_mask: 1 for think tokens, 0 otherwise
        answer_mask: 1 for answer+EOS tokens, 0 otherwise
    """
    prompt_text = render_prompt_text(tokenizer, prompt_messages, enable_thinking=True)
    reasoning_clean = reasoning.strip()
    answer_clean = answer.strip()
    eos_suffix = f"{template_info.eos_token}\n"

    if template_info.prompt_ends_with_think:
        think_text = f"{reasoning_clean}\n</think>\n\n"
    else:
        think_text = f"<think>\n{reasoning_clean}\n</think>\n\n"
    answer_text = f"{answer_clean}{eos_suffix}"

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    think_ids = tokenizer.encode(think_text, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)

    tokens = prompt_ids + think_ids + answer_ids
    weights = (
        [0.0] * len(prompt_ids)
        + [float(think_weight)] * len(think_ids)
        + [float(answer_weight)] * len(answer_ids)
    )
    think_mask = [0] * len(prompt_ids) + [1] * len(think_ids) + [0] * len(answer_ids)
    answer_mask = [0] * len(prompt_ids) + [0] * len(think_ids) + [1] * len(answer_ids)
    return tokens, weights, think_mask, answer_mask


def extract_think_and_answer(
    raw_text: str,
    prompt_ends_with_think: bool = False,
) -> tuple[str, str, bool]:
    """Parse generated assistant text into (think_text, answer_text, properly_closed)."""
    text = raw_text.strip()
    if prompt_ends_with_think and not text.startswith("<think>"):
        text = "<think>\n" + text

    match = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if match:
        think_text = match.group(1).strip()
        answer_text = match.group(2).strip()
        properly_closed = bool(think_text) and bool(answer_text)
        return think_text, answer_text, properly_closed

    if "<think>" in text:
        think_text = text.split("<think>", 1)[1].strip()
        return think_text, "", False

    return "", text, False


def compute_ngram_repetition(text: str, n: int = 4) -> float:
    """Fraction of repeated n-grams in text (0.0 = no repetition, 1.0 = fully repetitive)."""
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    unique_count = len(set(ngrams))
    return float(1.0 - unique_count / len(ngrams))


def weighted_nll(
    logprobs: np.ndarray,
    weights: np.ndarray,
) -> float | None:
    """Compute weighted negative log-likelihood over positive-weight positions."""
    denom = float(weights.sum())
    if denom <= 0.0:
        return None
    return float(-np.dot(logprobs, weights) / denom)


def normalize_math_answer(text: str) -> str:
    s = text.strip()
    s = re.sub(r"\\(?:text|mathrm|mathbf|boxed)\{([^{}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    frac_match = re.fullmatch(r"(-?)\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if frac_match:
        s = f"{frac_match.group(1)}{frac_match.group(2)}/{frac_match.group(3)}"
    if s.startswith("(") and s.endswith(")") and "(" not in s[1:-1]:
        s = s[1:-1]
    return s.lower()


def extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            if depth == 0:
                return text[start:pos].strip()
            depth -= 1
    return None


def grade_math(answer_text: str, expected: str) -> bool:
    if not answer_text.strip():
        return False
    pred = extract_boxed(answer_text)
    if pred is None:
        nums = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", answer_text)
        pred = nums[-1] if nums else ""
    p_norm = normalize_math_answer(pred)
    e_norm = normalize_math_answer(expected)
    if p_norm == e_norm:
        return True
    try:
        return Fraction(p_norm) == Fraction(e_norm)
    except Exception:
        return False


def grade_math_semantic(answer_text: str, expected: str) -> bool:
    """Relaxed math grader tolerating LaTeX spacing, units, or leading 'x =' inside \\boxed{}."""
    if grade_math(answer_text, expected):
        return True
    if not answer_text.strip():
        return False
    pred = extract_boxed(answer_text)
    if pred is None:
        return False

    def clean_sem(s: str) -> str:
        s = re.sub(r"\\[,;:! ]", "", s)
        s = re.sub(r"\\text\{[^{}]*\}", "", s)
        s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s.strip())
        return normalize_math_answer(s)

    p_sem = clean_sem(pred)
    e_sem = clean_sem(expected)
    if p_sem == e_sem:
        return True
    try:
        return Fraction(p_sem) == Fraction(e_sem)
    except Exception:
        return False
