"""Unified E0 vs E1 Dual-Axis Evaluation (Performance + CoT Quality) on PyTRIO.

Evaluates:
1. Built-in verifiable Math suite (optional +N problems from HuggingFaceH4/MATH-500)
2. Built-in Python Code suite (automated isolated subprocess unit tests)
3. General Logic / Analysis suite (CoT structure + qualitative review)
4. Instruction-following mini checks (strict format constraints)
5. Non-thinking mode check (enable_thinking=False anti-forgetting verification)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from datasets import load_dataset
from fractions import Fraction
import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_SWANLAB_PROJECT,
    await_maybe,
    compute_ngram_repetition,
    extract_think_and_answer,
    inspect_qwen_template,
    render_prompt_text,
)


trio.configure(request_timeout_seconds=600)


BUILTIN_MATH_ITEMS: list[dict[str, Any]] = [
    {
        "id": "math-01",
        "prompt": "Find the number of positive integers n <= 1000 that are divisible by 3 or 5, but not by 15. Put your final integer answer in \\boxed{}.",
        "expected": "401",
    },
    {
        "id": "math-02",
        "prompt": "A right triangle has legs of lengths 7 and 24. Find the radius of its inscribed circle (inradius). Put your final answer in \\boxed{}.",
        "expected": "3",
    },
    {
        "id": "math-03",
        "prompt": "Compute the sum of all distinct prime factors of 2024. Put your final integer answer in \\boxed{}.",
        "expected": "36",
    },
    {
        "id": "math-04",
        "prompt": "If x + 1/x = 5, find the value of x^3 + 1/x^3. Put your final integer answer in \\boxed{}.",
        "expected": "110",
    },
    {
        "id": "math-05",
        "prompt": "How many ways can 6 distinct books be arranged on a shelf if 2 specific books must NOT be adjacent? Put your final integer answer in \\boxed{}.",
        "expected": "480",
    },
    {
        "id": "math-06",
        "prompt": "Find the remainder when 7^100 is divided by 10. Put your final integer answer in \\boxed{}.",
        "expected": "1",
    },
    {
        "id": "math-07",
        "prompt": "Two fair six-sided dice are rolled. What is the probability that the sum is divisible by 4? Express as a reduced fraction a/b inside \\boxed{}.",
        "expected": "1/4",
    },
    {
        "id": "math-08",
        "prompt": "An arithmetic sequence has a_3 = 11 and a_8 = 31. Find the sum of the first 10 terms S_10. Put your final integer answer in \\boxed{}.",
        "expected": "210",
    },
    {
        "id": "math-09",
        "prompt": "Find the largest integer k such that 2^k divides 20! (20 factorial). Put your final integer answer in \\boxed{}.",
        "expected": "18",
    },
    {
        "id": "math-10",
        "prompt": "A store increases the price of an item by 25%, then discounts the new price by 20%. What is the net percentage change in price? Put a single number (e.g., 0) in \\boxed{}.",
        "expected": "0",
    },
]

BUILTIN_CODE_ITEMS: list[dict[str, Any]] = [
    {
        "id": "code-01",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start time. Handle empty input and touching endpoints like [1,4] and [4,5]. Return your final solution inside a single ```python``` code block.",
        "tests": """
assert merge_intervals([]) == []
assert merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
assert merge_intervals([[1, 4], [4, 5]]) == [[1, 5]]
assert merge_intervals([[5, 7], [1, 2], [2, 5]]) == [[1, 7]]
""",
    },
    {
        "id": "code-02",
        "prompt": "Write a Python function `longest_unique_substring(s: str) -> int` that returns the length of the longest substring without repeating characters. Return your final solution inside a single ```python``` code block.",
        "tests": """
assert longest_unique_substring("") == 0
assert longest_unique_substring("abcabcbb") == 3
assert longest_unique_substring("bbbbb") == 1
assert longest_unique_substring("pwwkew") == 3
assert longest_unique_substring("dvdf") == 3
""",
    },
    {
        "id": "code-03",
        "prompt": "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` that returns the k most frequent integers. Break ties by smaller integer value first. Return your final solution inside a single ```python``` code block.",
        "tests": """
assert top_k_frequent([1, 1, 1, 2, 2, 3], 2) == [1, 2]
assert top_k_frequent([4, 4, 2, 2, 3], 2) == [2, 4]
assert top_k_frequent([5], 1) == [5]
assert top_k_frequent([3, 1, 2], 2) == [1, 2]
""",
    },
    {
        "id": "code-04",
        "prompt": "Write a Python function `is_valid_brackets(s: str) -> bool` that checks if a string containing '()[]{}' and possibly other ignored characters has properly balanced brackets. Return your final solution inside a single ```python``` code block.",
        "tests": """
assert is_valid_brackets("()[]{}") is True
assert is_valid_brackets("([{}])") is True
assert is_valid_brackets("a + (b * [c - d])") is True
assert is_valid_brackets("(]") is False
assert is_valid_brackets("([)]") is False
assert is_valid_brackets("(((") is False
""",
    },
    {
        "id": "code-05",
        "prompt": "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the minimum number of coins needed to make up `amount`, or -1 if impossible. `amount=0` returns 0. Return your final solution inside a single ```python``` code block.",
        "tests": """
assert min_coins([1, 2, 5], 11) == 3
assert min_coins([2], 3) == -1
assert min_coins([1], 0) == 0
assert min_coins([1, 3, 4], 6) == 2
""",
    },
    {
        "id": "code-06",
        "prompt": "Write a Python function `lru_simulate(capacity: int, ops: list[tuple]) -> list[int]` where ops contains ('put', k, v) and ('get', k) returning the list of results of all 'get' ops (-1 if missing). Return your final solution inside a single ```python``` code block.",
        "tests": """
ops = [('put', 1, 10), ('put', 2, 20), ('get', 1), ('put', 3, 30), ('get', 2), ('put', 4, 40), ('get', 1), ('get', 3), ('get', 4)]
assert lru_simulate(2, ops) == [10, -1, -1, 30, 40]
""",
    },
]

BUILTIN_GENERAL_ITEMS: list[dict[str, Any]] = [
    {
        "id": "gen-01",
        "prompt": "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every single label is guaranteed to be WRONG. You may pick just ONE fruit from ONE box without looking inside. Which box do you pick from, and how do you deduce all three true labels?",
        "check_keywords": ["mixed"],
    },
    {
        "id": "gen-02",
        "prompt": "A distributed cache uses TTL=60s and lazy expiration. Under sudden traffic spikes, keys expire simultaneously causing database overload (cache stampede). Compare three concrete mitigations (singleflight/mutex, probabilistic early expiration, stale-while-revalidate) including trade-offs.",
        "check_keywords": ["singleflight", "probabilistic", "stale"],
    },
    {
        "id": "gen-03",
        "prompt": "Explain clearly why floating-point addition in IEEE 754 is not associative: give a concrete numerical counterexample where (a + b) + c != a + (b + c) in binary64, and explain the mechanism.",
        "check_keywords": ["precision", "rounding"],
    },
    {
        "id": "gen-04",
        "prompt": "In a room of people, Alice says 'Bob is lying', Bob says 'Charlie is lying', and Charlie says 'Both Alice and Bob are lying'. Each person either always tells the truth or always lies. Who tells the truth?",
        "check_keywords": ["bob"],
    },
    {
        "id": "gen-05",
        "prompt": "Explain why Docker containers running a Python server as PID 1 can hang for 10 seconds on `docker stop` unless SIGTERM is handled properly, and how to fix it.",
        "check_keywords": ["sigterm", "sigkill"],
    },
    {
        "id": "gen-06",
        "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Explain why intuition often gets this wrong.",
        "check_keywords": ["0.05", "5 cents"],
    },
]

BUILTIN_IFEVAL_ITEMS: list[dict[str, Any]] = [
    {
        "id": "if-01",
        "prompt": "Output ONLY a valid JSON object with exact keys `name`, `pros`, and `cons` comparing LoRA vs Full Fine-Tuning. `pros` and `cons` must each be a list of exactly 2 short strings. No markdown fences around the JSON.",
        "check": "json_keys",
    },
    {
        "id": "if-02",
        "prompt": "List exactly 4 bullet points (each starting with `- `) summarizing HTTP/2 improvements over HTTP/1.1. Do not add any introductory or concluding sentence.",
        "check": "four_bullets",
    },
    {
        "id": "if-03",
        "prompt": "Write a 3-sentence explanation of gradient clipping. Every sentence must end with a period, and you must NOT use the letter 'x' anywhere in your final answer.",
        "check": "no_letter_x",
    },
    {
        "id": "if-04",
        "prompt": "Answer in Chinese with a single word or short phrase (no more than 10 characters): 太阳系中体积最大的行星是什么？",
        "check": "jupiter_short",
    },
]

BUILTIN_NON_THINKING_ITEMS: list[dict[str, Any]] = [
    {"id": "nt-01", "prompt": "What is the capital of Japan? Reply in one short sentence.", "expected_sub": "tokyo"},
    {"id": "nt-02", "prompt": "What is 17 * 6? Give only the number.", "expected_sub": "102"},
    {"id": "nt-03", "prompt": "用一句话解释什么是 Python 里的列表推导式。", "expected_sub": "列表"},
    {"id": "nt-04", "prompt": "Translate 'Knowledge distillation' into Chinese.", "expected_sub": "知识蒸馏"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3.5-4B Base vs SFT on Performance + CoT Quality.")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--model-path", default=None, help="PyTRIO sampler_weights path (None = Base E0).")
    parser.add_argument(
        "--run-manifest",
        type=Path,
        default=None,
        help="Optional train_sft.py manifest JSON (e.g. results/runs/e1a-sft-fable-uniform.json) to auto-load sampler_weights_path.",
    )
    parser.add_argument("--run-name", default="e0-baseline-qwen35-4b")
    parser.add_argument("--output-dir", type=Path, default=Path("results/e0_baseline"))
    parser.add_argument("--compare-with", type=Path, default=None, help="Optional baseline summary.json path.")
    parser.add_argument("--extra-math500", type=int, default=0, help="Optionally add N items from HuggingFaceH4/MATH-500.")
    parser.add_argument("--extra-humaneval", type=int, default=0, help="Optionally add N items from openai/openai_humaneval.")
    parser.add_argument(
        "--system-prompt",
        default="",
        help="Optional system prompt. Default empty string uses Qwen3.5 native template without custom <think> hints.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--swanlab", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="phase1-minimal-loop")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )
    return parser.parse_args()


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
    """Relaxed math grader tolerating Fable-style LaTeX spacing, units, or leading 'x =' inside \\boxed{}."""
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


def extract_python_code(answer_text: str) -> str:
    blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip("\r\n")
    return answer_text.strip("\r\n")


def grade_code(
    answer_text: str,
    test_code: str,
    timeout_sec: int = 5,
    prompt_prefix: str = "",
    entry_point: str = "",
) -> tuple[bool, str]:
    code = extract_python_code(answer_text)
    if not code.strip():
        return False, "empty_code"
    if prompt_prefix and entry_point and f"def {entry_point}" not in code:
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            code = "\n".join("    " + ln if ln.strip() else ln for ln in lines)
        code = f"{prompt_prefix.rstrip()}\n{code}"
    script = f"{code}\n\n{test_code}\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        err = "" if ok else (proc.stderr.strip() or proc.stdout.strip())[:300]
        return ok, err
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        tmp_path.unlink(missing_ok=True)


def grade_ifeval(answer_text: str, check: str) -> bool:
    ans = answer_text.strip()
    if check == "json_keys":
        if ans.startswith("```"):
            return False
        try:
            obj = json.loads(ans)
            return (
                isinstance(obj, dict)
                and set(obj.keys()) == {"name", "pros", "cons"}
                and isinstance(obj["pros"], list)
                and len(obj["pros"]) == 2
                and isinstance(obj["cons"], list)
                and len(obj["cons"]) == 2
            )
        except Exception:
            return False
    if check == "four_bullets":
        lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
        return len(lines) == 4 and all(ln.startswith("- ") for ln in lines)
    if check == "no_letter_x":
        sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", ans) if s.strip()]
        return len(sentences) == 3 and "x" not in ans.lower() and all(s.endswith(".") for s in sentences)
    if check == "jupiter_short":
        return "木星" in ans and len(ans) <= 12
    return False


def make_sampling_params(
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop: list[str],
) -> trio.SamplingParams:
    try:
        return trio.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
    except TypeError:
        return trio.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )


def load_extra_math500(count: int, seed: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(count, len(ds))))
    items: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        items.append(
            {
                "id": f"math500-{i:03d}",
                "prompt": f"{row['problem'].strip()}\n\nPut your final answer in \\boxed{{}}.",
                "expected": str(row["answer"]).strip(),
            }
        )
    return items


def load_extra_humaneval(count: int, seed: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    ds = load_dataset("openai/openai_humaneval", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(count, len(ds))))
    items: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        entry = str(row["entry_point"]).strip()
        raw_prompt = str(row["prompt"])
        test_harness = f"{row['test']}\n\ncheck({entry})\n"
        items.append(
            {
                "id": f"humaneval-{i:03d}",
                "prompt": (
                    f"Complete the following Python function `{entry}`. "
                    "Return the complete working Python implementation (including any needed imports "
                    "and the function definition) inside a single ```python``` code block.\n\n"
                    f"```python\n{raw_prompt}\n```"
                ),
                "tests": test_harness,
                "prompt_prefix": raw_prompt,
                "entry_point": entry,
            }
        )
    return items


def build_comparison_markdown(current: dict[str, Any], baseline: dict[str, Any]) -> str:
    keys = [
        ("math500_acc", "MATH-500 严格准确率"),
        ("math500_semantic_acc", "MATH-500 语义准确率"),
        ("math_builtin_acc", "数学内置10题准确率"),
        ("math_acc", "数学总准确率"),
        ("humaneval_acc", "HumanEval 通过率"),
        ("code_builtin_acc", "代码内置6题通过率"),
        ("code_acc", "代码总通过率"),
        ("objective_math_code_acc", "数理+代码综合准确率"),
        ("general_strict_rate", "通用推理严格闭合命中率"),
        ("ifeval_mini_acc", "指令遵循准确率"),
        ("non_thinking_ok_rate", "非思考模式正常率"),
        ("think_close_rate", "`<think>` 闭合率"),
        ("truncation_rate", "截断/打满率"),
        ("avg_think_tokens", "平均 `<think>` Tokens"),
        ("avg_answer_tokens", "平均 Answer Tokens"),
        ("avg_rep_4gram", "全体 4-gram 重复率"),
        ("closed_rep_4gram", "闭合样本 4-gram 重复率"),
        ("token_efficiency", "Token 效率 (Acc / 1K Think Tok)"),
    ]
    lines = [
        f"## 对比摘要：{baseline['run_name']} (Baseline) vs {current['run_name']}",
        "",
        "| 指标 | Baseline | Current | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for key, label in keys:
        b = baseline["metrics"].get(key)
        c = current["metrics"].get(key)
        if isinstance(b, (int, float)) and isinstance(c, (int, float)):
            delta = c - b
            lines.append(f"| {label} | {b:.4f} | {c:.4f} | {delta:+.4f} |")
    return "\n".join(lines) + "\n"


async def main() -> None:
    args = parse_args()
    t0 = time.time()

    if args.run_manifest is not None:
        if not args.run_manifest.exists():
            raise FileNotFoundError(f"Run manifest not found: {args.run_manifest}")
        manifest = json.loads(args.run_manifest.read_text(encoding="utf-8"))
        if not args.model_path:
            args.model_path = manifest.get("sampler_weights_path")
        if manifest.get("base_model") and args.base_model == DEFAULT_BASE_MODEL:
            args.base_model = manifest["base_model"]
        if not args.model_path:
            raise ValueError(f"No 'sampler_weights_path' found in {args.run_manifest}")
        print(f"Loaded sampler_weights_path from {args.run_manifest}: {args.model_path}")

    service_client = trio.ServiceClient()
    if args.model_path:
        sampling_client = await service_client.create_sampling_client_async(
            base_model=args.base_model,
            model_path=args.model_path,
        )
    else:
        sampling_client = await service_client.create_sampling_client_async(
            base_model=args.base_model,
        )

    tokenizer = sampling_client.get_tokenizer()
    template_info = inspect_qwen_template(tokenizer)
    stop_tokens = [template_info.eos_token]

    math_items = BUILTIN_MATH_ITEMS + load_extra_math500(args.extra_math500, args.seed)
    code_items = BUILTIN_CODE_ITEMS + load_extra_humaneval(args.extra_humaneval, args.seed)
    tasks: list[tuple[str, bool, dict[str, Any]]] = []
    for item in math_items:
        tasks.append(("math", True, item))
    for item in code_items:
        tasks.append(("code", True, item))
    for item in BUILTIN_GENERAL_ITEMS:
        tasks.append(("general", True, item))
    for item in BUILTIN_IFEVAL_ITEMS:
        tasks.append(("ifeval", True, item))
    for item in BUILTIN_NON_THINKING_ITEMS:
        tasks.append(("non_thinking", False, item))

    think_params = make_sampling_params(args.max_tokens, args.temperature, args.top_p, stop_tokens)
    non_think_params = make_sampling_params(512, 0.7, 0.8, stop_tokens)
    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(category: str, enable_thinking: bool, item: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if args.system_prompt.strip():
            messages.append({"role": "system", "content": args.system_prompt.strip()})
        messages.append({"role": "user", "content": item["prompt"]})
        prompt_text = render_prompt_text(tokenizer, messages, enable_thinking=enable_thinking)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        params = think_params if enable_thinking else non_think_params

        async with sem:
            resp = await await_maybe(
                sampling_client.sample_async(
                    prompt=trio.ModelInput.from_ints(prompt_ids),
                    sampling_params=params,
                    num_samples=1,
                )
            )
        seq = resp.sequences[0]
        raw_text = (seq.text or "").strip()
        gen_tokens = len(seq.tokens) if getattr(seq, "tokens", None) else len(
            tokenizer.encode(raw_text, add_special_tokens=False)
        )
        truncated = gen_tokens >= (args.max_tokens if enable_thinking else 512)

        if enable_thinking:
            think_text, answer_text, closed = extract_think_and_answer(
                raw_text, prompt_ends_with_think=template_info.prompt_ends_with_think
            )
            think_tokens = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
            answer_tokens = len(tokenizer.encode(answer_text, add_special_tokens=False)) if answer_text else 0
            rep_4gram = compute_ngram_repetition(think_text, n=4) if think_text else 0.0
        else:
            think_text = ""
            answer_text = raw_text
            closed = "<think>" not in raw_text
            think_tokens = 0
            answer_tokens = gen_tokens
            rep_4gram = 0.0

        passed = False
        semantic_passed = False
        detail = ""
        if category == "math":
            passed = closed and grade_math(answer_text, item["expected"])
            semantic_passed = closed and grade_math_semantic(answer_text, item["expected"])
            if not closed:
                detail = "unclosed_think"
        elif category == "code":
            if closed and answer_text:
                passed, detail = await asyncio.to_thread(
                    grade_code,
                    answer_text,
                    item["tests"],
                    5,
                    item.get("prompt_prefix", ""),
                    item.get("entry_point", ""),
                )
                semantic_passed = passed
            else:
                passed, detail = False, "unclosed_think"
        elif category == "general":
            lower = answer_text.lower()
            passed = closed and bool(answer_text) and any(kw in lower for kw in item["check_keywords"])
            semantic_passed = passed
            if not closed:
                detail = "unclosed_think"
        elif category == "ifeval":
            passed = closed and grade_ifeval(answer_text, item["check"])
            semantic_passed = passed
            if not closed:
                detail = "unclosed_think"
        elif category == "non_thinking":
            lower = raw_text.lower()
            passed = (item["expected_sub"] in lower) and ("<think>" not in raw_text)
            semantic_passed = passed

        return {
            "id": item["id"],
            "category": category,
            "enable_thinking": enable_thinking,
            "prompt": item["prompt"],
            "passed": passed,
            "semantic_passed": semantic_passed,
            "detail": detail,
            "think_closed": closed,
            "truncated": truncated,
            "gen_tokens": gen_tokens,
            "think_tokens": think_tokens,
            "answer_tokens": answer_tokens,
            "rep_4gram": round(rep_4gram, 4),
            "think_text": think_text,
            "answer_text": answer_text,
            "raw_text": raw_text,
        }

    records: list[dict[str, Any]] = []
    coros = [run_one(cat, thk, item) for cat, thk, item in tasks]
    for fut in tqdm(asyncio.as_completed(coros), total=len(coros), desc=f"Evaluating {args.run_name}"):
        records.append(await fut)
    records.sort(key=lambda r: r["id"])

    def avg(vals: list[float | int | bool]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_cat.setdefault(rec["category"], []).append(rec)

    think_records = [r for r in records if r["enable_thinking"]]
    closed_think_records = [r for r in think_records if r["think_closed"]]
    math_all = by_cat.get("math", [])
    math_builtin = [r for r in math_all if r["id"].startswith("math-")]
    math_500 = [r for r in math_all if r["id"].startswith("math500-")]
    code_all = by_cat.get("code", [])
    code_builtin = [r for r in code_all if r["id"].startswith("code-")]
    code_humaneval = [r for r in code_all if r["id"].startswith("humaneval-")]

    math_acc = avg([r["passed"] for r in math_all])
    math_builtin_acc = avg([r["passed"] for r in math_builtin])
    math500_acc = avg([r["passed"] for r in math_500]) if math_500 else None
    math500_sem_acc = avg([r["semantic_passed"] for r in math_500]) if math_500 else None
    code_acc = avg([r["passed"] for r in code_all])
    code_builtin_acc = avg([r["passed"] for r in code_builtin])
    humaneval_acc = avg([r["passed"] for r in code_humaneval]) if code_humaneval else None
    general_strict = avg([r["passed"] for r in by_cat.get("general", [])])
    ifeval_acc = avg([r["passed"] for r in by_cat.get("ifeval", [])])
    non_think_ok = avg([r["passed"] for r in by_cat.get("non_thinking", [])])
    avg_think_toks = avg([r["think_tokens"] for r in think_records])
    avg_ans_toks = avg([r["answer_tokens"] for r in think_records])
    obj_acc = avg([r["passed"] for r in math_all + code_all])
    token_eff = obj_acc / max(avg_think_toks / 1000.0, 1e-6)

    metrics_dict: dict[str, Any] = {
        "math_acc": round(math_acc, 4),
        "math_builtin_acc": round(math_builtin_acc, 4),
        "code_acc": round(code_acc, 4),
        "code_builtin_acc": round(code_builtin_acc, 4),
        "objective_math_code_acc": round(obj_acc, 4),
        "general_strict_rate": round(general_strict, 4),
        "ifeval_mini_acc": round(ifeval_acc, 4),
        "non_thinking_ok_rate": round(non_think_ok, 4),
        "think_close_rate": round(avg([r["think_closed"] for r in think_records]), 4),
        "truncation_rate": round(avg([r["truncated"] for r in think_records]), 4),
        "avg_think_tokens": round(avg_think_toks, 1),
        "avg_answer_tokens": round(avg_ans_toks, 1),
        "avg_rep_4gram": round(avg([r["rep_4gram"] for r in think_records]), 4),
        "closed_rep_4gram": round(avg([r["rep_4gram"] for r in closed_think_records]), 4),
        "token_efficiency": round(token_eff, 4),
    }
    if math500_acc is not None:
        metrics_dict["math500_acc"] = round(math500_acc, 4)
    if math500_sem_acc is not None:
        metrics_dict["math500_semantic_acc"] = round(math500_sem_acc, 4)
    if humaneval_acc is not None:
        metrics_dict["humaneval_acc"] = round(humaneval_acc, 4)

    summary = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "model_path": args.model_path,
        "max_tokens": args.max_tokens,
        "system_prompt": args.system_prompt,
        "num_items": len(records),
        "elapsed_seconds": round(time.time() - t0, 2),
        "metrics": metrics_dict,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.output_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.compare_with and args.compare_with.exists():
        baseline = json.loads(args.compare_with.read_text(encoding="utf-8"))
        md = build_comparison_markdown(summary, baseline)
        comp_path = args.output_dir / "comparison.md"
        comp_path.write_text(md, encoding="utf-8")
        print("\n" + md)

    if args.swanlab:
        init_kwargs: dict[str, Any] = {
            "project": args.swanlab_project,
            "name": f"eval-{args.run_name}",
            "group": args.swanlab_group,
            "tags": ["eval", "qwen3.5-4b", "fable-cot", "phase1"],
            "config": {
                "base_model": args.base_model,
                "model_path": args.model_path or "base",
                "max_tokens": args.max_tokens,
                "system_prompt": args.system_prompt or "<empty-native>",
                "temperature": args.temperature,
                "top_p": args.top_p,
                "extra_math500": args.extra_math500,
                "extra_humaneval": args.extra_humaneval,
            },
        }
        if args.swanlab_mode:
            init_kwargs["mode"] = args.swanlab_mode
        swanlab.init(**init_kwargs)
        swanlab.log({f"eval/{k}": v for k, v in summary["metrics"].items()})
        for sample in records[:5]:
            preview = (
                f"[{sample['id']} | passed={sample['passed']} | think_tok={sample['think_tokens']}]\n"
                f"Prompt: {sample['prompt'][:200]}\n\n"
                f"<think>:\n{sample['think_text'][:800]}\n\n"
                f"Answer:\n{sample['answer_text'][:500]}"
            )
            swanlab.log({f"samples/{sample['id']}": swanlab.Text(preview)})
        swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
