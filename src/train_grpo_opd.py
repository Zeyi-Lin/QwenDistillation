"""Hybrid Stage 3/4/5: Async Multi-Domain GRPO + Cross-Size 27B OPD on PyTRIO.

Combines two complementary learning signals into a single per-token advantage:
1. GRPO outcome + shaping (trajectory-level, supports Math + Python Code RLVR):
     r_total  = r_acc (+1/0) + r_overlong_and_close + r_rep (global & tail window)
     adv_grpo = r_total - mean(group_r_total)
2. Cross-size Teacher OPD (per-token dense supervision from Qwen/Qwen3.8-27B):
     rev_kl   = student_lp - teacher27b_lp
     adv_opd  = -kl_coef(step) * clip(rev_kl, -kl_clip, kl_clip)
3. Hybrid per-token advantage:
     adv_t    = clip(adv_grpo + adv_opd, -adv_clip, adv_clip)

Even when a group is all-wrong or all-right (adv_grpo == 0), the 27B Teacher still provides
dense per-token guidance so zero rollouts are wasted.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

from datasets import Dataset, load_dataset
import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_SWANLAB_PROJECT,
    SHORT_SYSTEM_PROMPTS,
    await_maybe,
    build_user_messages,
    compute_ngram_repetition,
    extract_boxed,
    extract_think_and_answer,
    grade_math_semantic,
    inspect_qwen_template,
    render_prompt_text,
)


trio.configure(request_timeout_seconds=600)

DEEPMATH_SHARDS = 10
DEFAULT_TEACHER_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_TEACHER_MATH_SYS = (
    "You are a concise, rigorous math expert. Inside <think>, reason directly and efficiently "
    "in brief steps without self-doubt or repetition, then immediately give the exact final answer in \\boxed{}."
)
DEFAULT_TEACHER_CODE_SYS = (
    "You are a careful Python algorithms expert. Inside <think>, thoroughly verify edge cases "
    "(empty inputs, ties, negative values, helper functions, exact return types) without repetition, "
    "then write a complete, bug-free Python solution."
)


@dataclass(frozen=True)
class RLProblem:
    problem_id: str
    domain: str  # "math" or "code"
    user_content: str
    answer: str = ""
    test_code: str = ""
    difficulty: float | None = None


@dataclass
class HybridTrajectory:
    domain: str
    student_prompt_ids: list[int]
    teacher_prompt_ids: list[int]
    completion_ids: list[int]
    student_lps: np.ndarray
    teacher_lps: np.ndarray
    rev_kl: np.ndarray
    adv_opd: np.ndarray
    think_closed: bool
    has_format: bool
    correct: bool
    base_reward: float
    length_penalty: float
    rep_penalty: float
    total_reward: float
    rep_4gram: float
    tail_rep_4gram: float
    effective_rep: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid Multi-Domain GRPO + Cross-Size 27B OPD training on PyTRIO."
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--teacher-system-prompt", default=DEFAULT_TEACHER_MATH_SYS)
    parser.add_argument("--teacher-code-system-prompt", default=DEFAULT_TEACHER_CODE_SYS)
    parser.add_argument(
        "--init-manifest",
        type=Path,
        default=None,
        help="Optional prior run manifest JSON (e.g. results/runs/grpo-opd-v2.json) to warm-start Student.",
    )
    parser.add_argument("--init-state-path", default=None)
    parser.add_argument("--lora-rank", type=int, default=32)

    parser.add_argument("--run-name", default="grpo-opd-v3")
    parser.add_argument(
        "--description",
        default="grpo-opd-v3: Multi-domain Math+Code GRPO (TailAntiRep+UnclosedPen) + Qwen3.8-27B annealed OPD",
    )
    parser.add_argument("--swanlab-project", default=DEFAULT_SWANLAB_PROJECT)
    parser.add_argument("--swanlab-group", default="grpo-opd-v3")
    parser.add_argument(
        "--swanlab-mode",
        choices=["online", "local", "offline", "disabled"],
        default=None,
    )

    parser.add_argument("--dataset-repo", default="AI-ModelScope/DeepMath-103K")
    parser.add_argument("--dataset-revision", default="master")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/deepmath"))
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--difficulty-min", type=float, default=2.5)
    parser.add_argument("--difficulty-max", type=float, default=5.5)
    parser.add_argument("--max-answer-chars", type=int, default=32)

    parser.add_argument(
        "--code-ratio",
        type=float,
        default=0.0,
        help="Fraction of prompts drawn from MBPP sanitized Python unit-test tasks (0.0 disables code RLVR).",
    )
    parser.add_argument("--code-timeout-sec", type=int, default=5)
    parser.add_argument(
        "--mbpp-min-code-chars",
        type=int,
        default=0,
        help="Minimum reference code length (chars) to filter trivial 1-liner MBPP tasks.",
    )
    parser.add_argument(
        "--docstring-mbpp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Format MBPP tasks as Python function stub + docstring completion prompts (matching real code completion style).",
    )
    parser.add_argument(
        "--code-max-tokens",
        type=int,
        default=0,
        help="Optional tighter max_tokens specifically for code rollouts (0 uses --max-tokens).",
    )

    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=3584)
    parser.add_argument("--overlong-cache", type=int, default=1280)
    parser.add_argument("--overlong-penalty-max", type=float, default=0.50)
    parser.add_argument(
        "--unclosed-penalty",
        type=float,
        default=0.0,
        help="Extra penalty stacked on top of overlong-penalty-max when </think> never closes.",
    )
    parser.add_argument("--rep-threshold", type=float, default=0.35)
    parser.add_argument("--rep-penalty-max", type=float, default=0.45)
    parser.add_argument(
        "--tail-rep-words",
        type=int,
        default=0,
        help="If >0, also compute 4-gram repetition on the last N words of <think> and take max(global, tail).",
    )
    parser.add_argument(
        "--correct-len-bonus",
        type=float,
        default=0.0,
        help="Extra reward up to this value for concise, closed, CORRECT math rollouts (floored at 512t).",
    )
    parser.add_argument(
        "--missing-format-penalty",
        type=float,
        default=0.0,
        help="Penalty when </think> closes but final answer lacks \\boxed{} or ```python```.",
    )
    parser.add_argument(
        "--safe-opd-unclosed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Clamp adv_opd <= 0 on unclosed or high-repetition rollouts so OPD never reinforces loops.",
    )
    parser.add_argument(
        "--skip-all-unclosed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip groups where 0 rollouts closed </think> (Dynamic Sampling anti-loop filter).",
    )
    parser.add_argument(
        "--drgrpo-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Mildly scale per-trajectory advantages inversely with completion length (clamped [0.5, 1.4]).",
    )
    parser.add_argument("--drgrpo-ref-len", type=float, default=1024.0)
    parser.add_argument(
        "--lr-end",
        type=float,
        default=None,
        help="Optional final learning rate for cosine decay across steps.",
    )

    parser.add_argument("--kl-coef", type=float, default=0.25)
    parser.add_argument(
        "--kl-coef-end",
        type=float,
        default=None,
        help="Optional final kl_coef for linear annealing across training steps.",
    )
    parser.add_argument("--kl-clip", type=float, default=5.0)
    parser.add_argument(
        "--kl-correct-mult",
        type=float,
        default=1.0,
        help="Multiplier on kl_coef for closed CORRECT rollouts (<1.0 preserves concise student solutions).",
    )
    parser.add_argument(
        "--kl-wrong-mult",
        type=float,
        default=1.0,
        help="Multiplier on kl_coef for WRONG rollouts (>1.0 strengthens 27B teacher correction).",
    )
    parser.add_argument("--adv-clip", type=float, default=5.0)

    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=8e-6)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--system-prompt-dropout",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--max-len-growth-ratio", type=float, default=1.35)
    parser.add_argument(
        "--early-stop-on-len-drift",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument("--save-state", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest-dir", type=Path, default=Path("results/runs"))
    return parser.parse_args()


def shard_name(index: int) -> str:
    return f"data/train-{index:05d}-of-{DEEPMATH_SHARDS:05d}.parquet"


def modelscope_file_url(repo: str, revision: str, file_path: str) -> str:
    namespace, name = repo.split("/", 1)
    query = urllib.parse.urlencode(
        {"Source": "SDK", "Revision": revision, "FilePath": file_path, "View": "False"}
    )
    return f"https://www.modelscope.cn/api/v1/datasets/{namespace}/{name}/repo?{query}"


def download_if_needed(url: str, local_path: Path) -> None:
    if local_path.exists():
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    print(f"Downloading {url}\n  -> {local_path}")
    req = urllib.request.Request(url, headers={"User-Agent": "qwen-fable-grpo-opd"})
    with urllib.request.urlopen(req) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp_path.replace(local_path)


def load_deepmath_problems(args: argparse.Namespace) -> list[RLProblem]:
    ds: Dataset | None = None
    try:
        shard_paths: list[str] = []
        for idx in range(max(1, min(args.num_shards, DEEPMATH_SHARDS))):
            remote = shard_name(idx)
            local = args.dataset_dir / remote
            download_if_needed(
                modelscope_file_url(args.dataset_repo, args.dataset_revision, remote),
                local,
            )
            shard_paths.append(str(local))
        ds = load_dataset(
            "parquet",
            data_files=shard_paths,
            split="train",
            cache_dir=str(args.dataset_dir / ".datasets_cache"),
        )
    except Exception as exc:
        print(f"[WARNING] ModelScope load failed ({exc}); falling back to HF zwhe99/DeepMath-103K...")
        ds = load_dataset("zwhe99/DeepMath-103K", split="train")

    assert isinstance(ds, Dataset)
    problems: list[RLProblem] = []
    for i, row in enumerate(ds):
        q = str(row.get("question") or row.get("problem") or "").strip()
        ans = str(row.get("final_answer") or row.get("answer") or "").strip()
        if not q or not ans or len(ans) > args.max_answer_chars:
            continue
        if ans.lower() in {"yes", "no", "true", "false"}:
            continue
        diff_raw = row.get("difficulty")
        diff: float | None = None
        if diff_raw is not None:
            try:
                diff = float(diff_raw)
            except (TypeError, ValueError):
                diff = None
        if diff is not None and not (args.difficulty_min <= diff <= args.difficulty_max):
            continue
        user_content = f"{q}\n\nPut your final answer in \\boxed{{}}."
        problems.append(
            RLProblem(
                problem_id=f"dm-{i:06d}",
                domain="math",
                user_content=user_content,
                answer=ans,
                difficulty=diff,
            )
        )

    if not problems:
        raise ValueError("No DeepMath problems matched the difficulty/answer filters.")
    rng = random.Random(args.seed)
    rng.shuffle(problems)
    print(
        f"Filtered DeepMath problems: {len(problems)} "
        f"(difficulty in [{args.difficulty_min}, {args.difficulty_max}], seed={args.seed})"
    )
    return problems


def extract_mbpp_signature(code: str, first_test: str) -> str:
    """Extract the target Python function signature matching the first assert in MBPP."""
    try:
        tree = ast.parse(code)
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if defs:
            chosen = defs[-1]
            for fn in defs:
                if re.search(rf"\b{re.escape(fn.name)}\s*\(", first_test):
                    chosen = fn
                    break
            args_str = ast.unparse(chosen.args)
            return f"def {chosen.name}({args_str}):"
    except Exception:
        pass
    m = re.search(r"^\s*(def\s+[a-zA-Z_]\w*\s*\([^)]*\)\s*:)", code, flags=re.MULTILINE)
    return m.group(1).strip() if m else ""


def load_mbpp_problems(
    seed: int,
    min_code_chars: int = 0,
    docstring_format: bool = False,
) -> list[RLProblem]:
    """Load MBPP sanitized tasks (strictly disjoint from HumanEval) for executable code RLVR."""
    ds_dict = load_dataset("google-research-datasets/mbpp", "sanitized")
    problems: list[RLProblem] = []
    for split in ("train", "validation", "test"):
        if split not in ds_dict:
            continue
        for row in ds_dict[split]:
            prompt = str(row.get("prompt") or "").strip()
            code = str(row.get("code") or "")
            tests = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
            imports = [str(imp).strip() for imp in (row.get("test_imports") or []) if str(imp).strip()]
            if not prompt or not tests:
                continue
            if min_code_chars > 0 and len(code.strip()) < min_code_chars:
                continue
            sig = extract_mbpp_signature(code, tests[0])
            if docstring_format and sig:
                imp_prefix = ("\n".join(imports) + "\n\n") if imports else ""
                doc_prompt = prompt.replace('"""', "'''")
                stub = (
                    f"{imp_prefix}{sig}\n"
                    f'    """\n'
                    f"    {doc_prompt}\n"
                    f"    >>> {tests[0].removeprefix('assert ').strip()}\n"
                    f'    """\n'
                )
                fn_name = sig.split("def ", 1)[-1].split("(", 1)[0].strip()
                user_content = (
                    f"Complete the following Python function `{fn_name}`. "
                    "Return the complete working Python implementation (including any needed imports, "
                    "helper functions, and the function definition) inside a single ```python``` code block.\n\n"
                    f"```python\n{stub}```"
                )
            else:
                sig_line = f"Implement `{sig}`" if sig else "Implement the required Python function"
                user_content = (
                    f"{prompt}\n\n"
                    f"{sig_line} and return your complete working Python solution "
                    "inside a single ```python``` code block.\n\n"
                    f"Example test:\n```python\n{tests[0]}\n```"
                )
            test_code = "\n".join(imports + tests)
            task_id = row.get("task_id", len(problems))
            problems.append(
                RLProblem(
                    problem_id=f"mbpp-{task_id}",
                    domain="code",
                    user_content=user_content,
                    test_code=test_code,
                )
            )
    if not problems:
        raise ValueError("Failed to load any MBPP sanitized code problems.")
    rng = random.Random(seed + 77)
    rng.shuffle(problems)
    print(
        f"Loaded MBPP sanitized code RLVR problems: {len(problems)} "
        f"(min_chars={min_code_chars}, docstring={docstring_format}, seed={seed})"
    )
    return problems


def extract_python_code(answer_text: str) -> tuple[str, bool]:
    blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip("\r\n"), True
    return answer_text.strip("\r\n"), False


def grade_code_solution(answer_text: str, test_code: str, timeout_sec: int = 5) -> tuple[bool, bool]:
    code, has_block = extract_python_code(answer_text)
    if not code.strip():
        return False, has_block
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
        return ok, has_block
    except subprocess.TimeoutExpired:
        return False, has_block
    except Exception:
        return False, has_block
    finally:
        tmp_path.unlink(missing_ok=True)


def compute_tail_ngram_repetition(text: str, n: int = 4, tail_words: int = 350) -> float:
    if tail_words <= 0 or not text:
        return 0.0
    words = text.split()
    if len(words) < 80:
        return compute_ngram_repetition(text, n=n)
    tail_text = " ".join(words[-tail_words:])
    return compute_ngram_repetition(tail_text, n=n)


def compute_overlong_penalty(
    completion_len: int,
    think_closed: bool,
    max_tokens: int,
    overlong_cache: int,
    max_penalty: float,
    unclosed_penalty: float = 0.0,
) -> float:
    if not think_closed:
        return -float(max(0.0, max_penalty) + max(0.0, unclosed_penalty))
    if max_penalty <= 0.0:
        return 0.0
    if completion_len >= max_tokens:
        return -float(max_penalty)
    if overlong_cache <= 0:
        return 0.0
    safe_limit = max_tokens - overlong_cache
    if completion_len <= safe_limit:
        return 0.0
    frac = min(1.0, (completion_len - safe_limit) / float(overlong_cache))
    return -float(max_penalty * frac)


def compute_repetition_penalty(
    rep_4gram: float,
    threshold: float,
    max_penalty: float,
) -> float:
    if max_penalty <= 0.0 or rep_4gram <= threshold:
        return 0.0
    span = max(0.25, 1.0 - threshold)
    frac = min(1.0, (rep_4gram - threshold) / span)
    return -float(max_penalty * frac)


def scheduled_kl_coef(step: int, total_steps: int, kl_start: float, kl_end: float | None) -> float:
    if kl_end is None or total_steps <= 1:
        return float(kl_start)
    frac = min(1.0, max(0.0, (step - 1) / float(total_steps - 1)))
    return float(kl_start + frac * (kl_end - kl_start))


def scheduled_lr(step: int, total_steps: int, lr_start: float, lr_end: float | None) -> float:
    if lr_end is None or total_steps <= 1:
        return float(lr_start)
    frac = min(1.0, max(0.0, (step - 1) / float(total_steps - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(lr_end + cosine * (lr_start - lr_end))


def compute_correct_length_bonus(
    correct: bool,
    think_closed: bool,
    completion_len: int,
    max_tokens: int,
    overlong_cache: int,
    max_bonus: float,
    min_len_floor: int = 512,
) -> float:
    if not (correct and think_closed) or max_bonus <= 0.0:
        return 0.0
    safe_limit = max(min_len_floor + 256, max_tokens - max(0, overlong_cache))
    eff_len = max(min_len_floor, completion_len)
    frac = max(0.0, 1.0 - float(eff_len - min_len_floor) / float(safe_limit - min_len_floor))
    return float(max_bonus * frac)


def pick_system_prompt(use_dropout: bool, rng: random.Random) -> str:
    if not use_dropout:
        return ""
    r = rng.random()
    if r < 0.50:
        return ""
    if r < 0.80:
        return rng.choice(SHORT_SYSTEM_PROMPTS)
    return DEFAULT_SYSTEM_PROMPT


def combine_advantages(
    adv_grpo: float,
    adv_opd: np.ndarray,
    adv_clip: float,
    completion_len: int = 1024,
    drgrpo_norm: bool = False,
    drgrpo_ref_len: float = 1024.0,
) -> np.ndarray:
    combined = adv_opd + float(adv_grpo)
    if drgrpo_norm:
        scale = float(np.clip(drgrpo_ref_len / max(float(completion_len), 512.0), 0.50, 1.40))
        combined = combined * scale
    return np.clip(combined, -adv_clip, adv_clip).astype(np.float32)


def build_hybrid_datum(
    student_prompt_ids: list[int],
    completion_ids: list[int],
    student_lps: np.ndarray,
    advantages: np.ndarray,
) -> trio.Datum:
    """Right-shifted importance_sampling Datum with completion-only hybrid per-token advantages."""
    obs_len = len(student_prompt_ids) - 1
    input_ids = student_prompt_ids + completion_ids[:-1]
    target_ids = [0] * obs_len + completion_ids
    padded_lps = [0.0] * obs_len + student_lps.astype(np.float32).tolist()
    padded_adv = [0.0] * obs_len + advantages.astype(np.float32).tolist()

    if not (len(input_ids) == len(target_ids) == len(padded_lps) == len(padded_adv)):
        raise ValueError("Hybrid GRPO+OPD datum length mismatch")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_ids),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_ids, dtype=np.int64),
            "logprobs": np.asarray(padded_lps, dtype=np.float32),
            "advantages": np.asarray(padded_adv, dtype=np.float32),
        },
    )


async def rollout_and_score_group(
    problem: RLProblem,
    student_sys_prompt: str,
    teacher_sys_prompt: str,
    student_sampler: Any,
    teacher_client: Any,
    student_tokenizer: Any,
    teacher_tokenizer: Any,
    prompt_ends_with_think: bool,
    sampling_params: trio.SamplingParams,
    group_size: int,
    max_tokens: int,
    overlong_cache: int,
    overlong_penalty_max: float,
    unclosed_penalty: float,
    rep_threshold: float,
    rep_penalty_max: float,
    tail_rep_words: int,
    correct_len_bonus: float,
    missing_format_penalty: float,
    safe_opd_unclosed: bool,
    code_timeout_sec: int,
    kl_coef: float,
    kl_clip: float,
    kl_correct_mult: float,
    kl_wrong_mult: float,
    sem: asyncio.Semaphore,
) -> list[HybridTrajectory]:
    student_msgs = build_user_messages(student_sys_prompt, problem.user_content)
    student_prompt_text = render_prompt_text(student_tokenizer, student_msgs, enable_thinking=True)
    student_prompt_ids = student_tokenizer.encode(student_prompt_text, add_special_tokens=False)

    teacher_msgs = build_user_messages(teacher_sys_prompt, problem.user_content)
    teacher_prompt_text = render_prompt_text(teacher_tokenizer, teacher_msgs, enable_thinking=True)
    teacher_prompt_ids = teacher_tokenizer.encode(teacher_prompt_text, add_special_tokens=False)

    async with sem:
        resp = await await_maybe(
            student_sampler.sample_async(
                prompt=trio.ModelInput.from_ints(student_prompt_ids),
                sampling_params=sampling_params,
                num_samples=group_size,
                return_text=True,
            )
        )

    async def score_one_seq(seq: Any) -> HybridTrajectory | None:
        comp_ids = list(seq.tokens or [])
        raw_s_lps = list(seq.logprobs or [])
        if len(comp_ids) < 2 or len(raw_s_lps) != len(comp_ids) or any(v is None for v in raw_s_lps):
            return None

        all_teacher_ids = teacher_prompt_ids + comp_ids
        async with sem:
            all_t_lps = await await_maybe(
                teacher_client.compute_logprobs_async(trio.ModelInput.from_ints(all_teacher_ids))
            )
        t_lps_raw = all_t_lps[len(teacher_prompt_ids) :]
        if len(t_lps_raw) != len(comp_ids) or any(v is None for v in t_lps_raw):
            return None

        s_lp = np.asarray([float(v) for v in raw_s_lps], dtype=np.float32)
        t_lp = np.asarray([float(v) for v in t_lps_raw], dtype=np.float32)
        rev_kl = s_lp - t_lp
        clipped_kl = np.clip(rev_kl, -kl_clip, kl_clip)

        raw_text = (seq.text or "").strip()
        think_text, answer_text, closed = extract_think_and_answer(
            raw_text, prompt_ends_with_think=prompt_ends_with_think
        )

        if problem.domain == "code":
            if closed and answer_text:
                correct, has_fmt = await asyncio.to_thread(
                    grade_code_solution, answer_text, problem.test_code, code_timeout_sec
                )
            else:
                correct, has_fmt = False, False
        else:
            has_fmt = closed and (extract_boxed(answer_text) is not None)
            correct = closed and grade_math_semantic(answer_text, problem.answer)

        # Asymmetric Selective 27B OPD Gating: stronger teacher pull on wrong, lighter on correct closed
        eff_kl_coef = kl_coef * (kl_correct_mult if (correct and closed) else kl_wrong_mult)
        adv_opd = (-eff_kl_coef * clipped_kl).astype(np.float32)

        rep_4gram = compute_ngram_repetition(think_text, n=4) if think_text else 0.0
        tail_rep_4gram = (
            compute_tail_ngram_repetition(think_text, n=4, tail_words=tail_rep_words)
            if (think_text and tail_rep_words > 0)
            else rep_4gram
        )
        effective_rep = max(rep_4gram, tail_rep_4gram)
        if safe_opd_unclosed and ((not closed) or (effective_rep >= rep_threshold)):
            adv_opd = np.minimum(adv_opd, 0.0).astype(np.float32)

        base_reward = 1.0 if correct else 0.0
        len_bonus = (
            compute_correct_length_bonus(
                correct, closed, len(comp_ids), max_tokens, overlong_cache, correct_len_bonus
            )
            if problem.domain == "math"
            else 0.0
        )
        fmt_pen = -float(missing_format_penalty) if (closed and not has_fmt and missing_format_penalty > 0.0) else 0.0
        len_pen = compute_overlong_penalty(
            len(comp_ids),
            closed,
            max_tokens,
            overlong_cache,
            overlong_penalty_max,
            unclosed_penalty=unclosed_penalty,
        )
        rep_pen = compute_repetition_penalty(effective_rep, rep_threshold, rep_penalty_max)
        total_reward = base_reward + len_bonus + fmt_pen + len_pen + rep_pen

        return HybridTrajectory(
            domain=problem.domain,
            student_prompt_ids=student_prompt_ids,
            teacher_prompt_ids=teacher_prompt_ids,
            completion_ids=comp_ids,
            student_lps=s_lp,
            teacher_lps=t_lp,
            rev_kl=rev_kl,
            adv_opd=adv_opd,
            think_closed=closed,
            has_format=has_fmt,
            correct=correct,
            base_reward=base_reward,
            length_penalty=len_pen,
            rep_penalty=rep_pen,
            total_reward=total_reward,
            rep_4gram=rep_4gram,
            tail_rep_4gram=tail_rep_4gram,
            effective_rep=effective_rep,
        )

    scored = await asyncio.gather(*(score_one_seq(seq) for seq in resp.sequences))
    return [tr for tr in scored if tr is not None]


async def main() -> None:
    args = parse_args()
    start_time = time.time()

    init_state_path = args.init_state_path
    base_model = args.base_model
    if not init_state_path and args.init_manifest is not None:
        if not args.init_manifest.exists():
            raise FileNotFoundError(f"Init manifest not found: {args.init_manifest}")
        init_manifest = json.loads(args.init_manifest.read_text(encoding="utf-8"))
        init_state_path = init_manifest.get("training_state_path")
        if init_manifest.get("base_model") and base_model == DEFAULT_BASE_MODEL:
            base_model = init_manifest["base_model"]
        if not init_state_path:
            raise ValueError(f"No 'training_state_path' found in {args.init_manifest}")
        print(f"Loaded training_state_path from {args.init_manifest}: {init_state_path}")

    math_problems = load_deepmath_problems(args)
    code_problems: list[RLProblem] = []
    if args.code_ratio > 0.0:
        code_problems = load_mbpp_problems(
            args.seed,
            min_code_chars=args.mbpp_min_code_chars,
            docstring_format=args.docstring_mbpp,
        )

    service_client = trio.ServiceClient()
    if init_state_path:
        print(f"Warm-starting Student from state: {init_state_path}")
        training_client = await service_client.create_training_client_from_state_async(
            path=init_state_path
        )
    else:
        print(f"Creating fresh LoRA TrainingClient for {base_model} (rank={args.lora_rank})")
        training_client = await service_client.create_lora_training_client_async(
            base_model=base_model,
            rank=args.lora_rank,
            train_attn=True,
            train_mlp=True,
        )

    print(f"Creating frozen 27B Teacher SamplingClient: {args.teacher_model} ...")
    teacher_client = await service_client.create_sampling_client_async(
        base_model=args.teacher_model
    )

    student_tokenizer = training_client.get_tokenizer()
    teacher_tokenizer = teacher_client.get_tokenizer()
    if student_tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError(
            f"Tokenizer vocab mismatch between {base_model} and {args.teacher_model}!"
        )
    student_tpl = inspect_qwen_template(student_tokenizer)
    teacher_tpl = inspect_qwen_template(teacher_tokenizer)
    if student_tpl.prompt_ends_with_think != teacher_tpl.prompt_ends_with_think:
        raise ValueError(
            f"Chat template boundary mismatch: student={student_tpl}, teacher={teacher_tpl}"
        )
    print(f"Verified 100% vocab & <think> boundary match between {base_model} and {args.teacher_model}.")

    tags = ["qwen3.5-4b", "grpo", "opd-27b", "hybrid", "math"]
    if args.code_ratio > 0.0:
        tags.append("code")

    swanlab_kwargs: dict[str, Any] = {
        "project": args.swanlab_project,
        "name": args.run_name,
        "description": args.description,
        "group": args.swanlab_group,
        "tags": tags,
        "config": {
            "base_model": base_model,
            "teacher_model": args.teacher_model,
            "teacher_system_prompt": args.teacher_system_prompt,
            "teacher_code_system_prompt": args.teacher_code_system_prompt,
            "init_state_path": init_state_path or "fresh",
            "steps": args.steps,
            "batch_size": args.batch_size,
            "group_size": args.group_size,
            "code_ratio": args.code_ratio,
            "max_tokens": args.max_tokens,
            "overlong_cache": args.overlong_cache,
            "overlong_penalty_max": args.overlong_penalty_max,
            "unclosed_penalty": args.unclosed_penalty,
            "rep_threshold": args.rep_threshold,
            "rep_penalty_max": args.rep_penalty_max,
            "tail_rep_words": args.tail_rep_words,
            "correct_len_bonus": args.correct_len_bonus,
            "missing_format_penalty": args.missing_format_penalty,
            "safe_opd_unclosed": args.safe_opd_unclosed,
            "skip_all_unclosed": args.skip_all_unclosed,
            "drgrpo_norm": args.drgrpo_norm,
            "lr_end": args.lr_end,
            "kl_coef": args.kl_coef,
            "kl_coef_end": args.kl_coef_end,
            "kl_correct_mult": args.kl_correct_mult,
            "kl_wrong_mult": args.kl_wrong_mult,
            "kl_clip": args.kl_clip,
            "adv_clip": args.adv_clip,
            "difficulty_min": args.difficulty_min,
            "difficulty_max": args.difficulty_max,
            "learning_rate": args.learning_rate,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "system_prompt_dropout": args.system_prompt_dropout,
            "seed": args.seed,
        },
    }
    if args.swanlab_mode:
        swanlab_kwargs["mode"] = args.swanlab_mode
    run = swanlab.init(**swanlab_kwargs)

    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=[student_tpl.eos_token],
    )
    code_max_tokens = args.code_max_tokens if args.code_max_tokens > 0 else args.max_tokens
    code_sampling_params = trio.SamplingParams(
        max_tokens=code_max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=[student_tpl.eos_token],
    )
    adam_params = trio.AdamParams(
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
    )
    sem = asyncio.Semaphore(args.concurrency)
    rng = random.Random(args.seed)
    math_cursor = 0
    code_cursor = 0
    code_credit = 0.0

    progress = tqdm(range(1, args.steps + 1), desc=f"GRPO+27B-OPD ({args.run_name})", unit="step")
    step_history: list[dict[str, float]] = []
    skipped_steps = 0

    for step in progress:
        step_t0 = time.time()
        cur_kl_coef = scheduled_kl_coef(step, args.steps, args.kl_coef, args.kl_coef_end)
        cur_lr = scheduled_lr(step, args.steps, args.learning_rate, args.lr_end)
        step_adam_params = trio.AdamParams(
            learning_rate=cur_lr,
            beta1=args.beta1,
            beta2=args.beta2,
        )
        student_sampler = await await_maybe(
            training_client.save_weights_and_get_sampling_client_async()
        )

        # Deterministic balanced math/code split per step via fractional credit accumulator
        n_code = 0
        if code_problems and args.code_ratio > 0.0:
            code_credit += args.batch_size * args.code_ratio
            n_code = min(args.batch_size, int(math.floor(code_credit + 1e-9)))
            code_credit -= n_code
        n_math = args.batch_size - n_code

        batch_specs: list[tuple[RLProblem, str, str]] = []
        for _ in range(n_math):
            if math_cursor >= len(math_problems):
                rng.shuffle(math_problems)
                math_cursor = 0
            batch_specs.append(
                (
                    math_problems[math_cursor],
                    pick_system_prompt(args.system_prompt_dropout, rng),
                    args.teacher_system_prompt,
                )
            )
            math_cursor += 1
        for _ in range(n_code):
            if code_cursor >= len(code_problems):
                rng.shuffle(code_problems)
                code_cursor = 0
            batch_specs.append(
                (
                    code_problems[code_cursor],
                    pick_system_prompt(args.system_prompt_dropout, rng),
                    args.teacher_code_system_prompt,
                )
            )
            code_cursor += 1

        groups = await asyncio.gather(
            *(
                rollout_and_score_group(
                    problem=prob,
                    student_sys_prompt=sys_p,
                    teacher_sys_prompt=t_sys_p,
                    student_sampler=student_sampler,
                    teacher_client=teacher_client,
                    student_tokenizer=student_tokenizer,
                    teacher_tokenizer=teacher_tokenizer,
                    prompt_ends_with_think=student_tpl.prompt_ends_with_think,
                    sampling_params=code_sampling_params if prob.domain == "code" else sampling_params,
                    group_size=args.group_size,
                    max_tokens=code_max_tokens if prob.domain == "code" else args.max_tokens,
                    overlong_cache=min(args.overlong_cache, code_max_tokens // 3) if prob.domain == "code" else args.overlong_cache,
                    overlong_penalty_max=args.overlong_penalty_max,
                    unclosed_penalty=args.unclosed_penalty,
                    rep_threshold=args.rep_threshold,
                    rep_penalty_max=args.rep_penalty_max,
                    tail_rep_words=args.tail_rep_words,
                    correct_len_bonus=args.correct_len_bonus,
                    missing_format_penalty=args.missing_format_penalty,
                    safe_opd_unclosed=args.safe_opd_unclosed,
                    code_timeout_sec=args.code_timeout_sec,
                    kl_coef=cur_kl_coef,
                    kl_clip=args.kl_clip,
                    kl_correct_mult=args.kl_correct_mult,
                    kl_wrong_mult=args.kl_wrong_mult,
                    sem=sem,
                )
                for prob, sys_p, t_sys_p in batch_specs
            )
        )

        all_trajs: list[HybridTrajectory] = []
        datums: list[trio.Datum] = []
        all_adv_grpo: list[float] = []
        all_adv_total_list: list[np.ndarray] = []
        non_deg_groups = 0
        skipped_unclosed_groups = 0

        for grp in groups:
            if not grp:
                continue
            all_trajs.extend(grp)
            if args.skip_all_unclosed and not any(tr.think_closed for tr in grp):
                skipped_unclosed_groups += 1
                continue
            rewards = np.asarray([tr.total_reward for tr in grp], dtype=np.float64)
            mean_r = float(rewards.mean())
            if float(rewards.std()) > 1e-6:
                non_deg_groups += 1
            for tr in grp:
                adv_grpo = float(tr.total_reward - mean_r) if len(grp) > 1 else 0.0
                adv_total = combine_advantages(
                    adv_grpo,
                    tr.adv_opd,
                    args.adv_clip,
                    completion_len=len(tr.completion_ids),
                    drgrpo_norm=args.drgrpo_norm,
                    drgrpo_ref_len=args.drgrpo_ref_len,
                )
                all_adv_grpo.append(adv_grpo)
                all_adv_total_list.append(adv_total)
                datums.append(
                    build_hybrid_datum(
                        student_prompt_ids=tr.student_prompt_ids,
                        completion_ids=tr.completion_ids,
                        student_lps=tr.student_lps,
                        advantages=adv_total,
                    )
                )

        trainer_metrics: dict[str, float] = {}
        if datums:
            fb_future = await training_client.forward_backward_async(
                datums,
                loss_fn="importance_sampling",
            )
            opt_future = await training_client.optim_step_async(step_adam_params)
            fb_result = await fb_future
            await opt_future

            raw_metrics = getattr(fb_result, "metrics", None) or {}
            if isinstance(raw_metrics, dict):
                for k, v in raw_metrics.items():
                    if isinstance(v, (int, float)):
                        trainer_metrics[f"trainer/{k}"] = float(v)
        else:
            skipped_steps += 1
            print(f"\n[Step {step}] Warning: 0 valid trajectories; skipping update.")

        step_elapsed = time.time() - step_t0
        comp_lens = [len(tr.completion_ids) for tr in all_trajs]
        all_rev_kl = np.concatenate([tr.rev_kl for tr in all_trajs]) if all_trajs else np.zeros(1)
        all_adv_opd = np.concatenate([tr.adv_opd for tr in all_trajs]) if all_trajs else np.zeros(1)
        all_adv_tot = np.concatenate(all_adv_total_list) if all_adv_total_list else np.zeros(1)

        math_trajs = [tr for tr in all_trajs if tr.domain == "math"]
        code_trajs = [tr for tr in all_trajs if tr.domain == "code"]

        metrics_payload: dict[str, float] = {
            "grpo/non_degenerate_group_ratio": float(non_deg_groups / max(len(groups), 1)),
            "grpo/skipped_unclosed_groups": float(skipped_unclosed_groups),
            "grpo/adv_grpo_abs_mean": float(np.mean(np.abs(all_adv_grpo))) if all_adv_grpo else 0.0,
            "optim/learning_rate": float(cur_lr),
            "opd/kl_coef": float(cur_kl_coef),
            "opd/reverse_kl_mean": float(np.mean(all_rev_kl)),
            "opd/reverse_kl_std": float(np.std(all_rev_kl)),
            "opd/reverse_kl_clipped_frac": float(np.mean(np.abs(all_rev_kl) > args.kl_clip)),
            "opd/adv_opd_mean": float(np.mean(all_adv_opd)),
            "opd/adv_opd_abs_mean": float(np.mean(np.abs(all_adv_opd))),
            "hybrid/adv_total_mean": float(np.mean(all_adv_tot)),
            "hybrid/adv_total_std": float(np.std(all_adv_tot)),
            "hybrid/train_datums": float(len(datums)),
            "reward/accuracy": float(np.mean([tr.correct for tr in all_trajs])) if all_trajs else 0.0,
            "reward/format_rate": float(np.mean([tr.has_format for tr in all_trajs])) if all_trajs else 0.0,
            "reward/think_close_rate": float(np.mean([tr.think_closed for tr in all_trajs])) if all_trajs else 0.0,
            "reward/base_mean": float(np.mean([tr.base_reward for tr in all_trajs])) if all_trajs else 0.0,
            "reward/length_penalty_mean": float(np.mean([tr.length_penalty for tr in all_trajs])) if all_trajs else 0.0,
            "reward/rep_penalty_mean": float(np.mean([tr.rep_penalty for tr in all_trajs])) if all_trajs else 0.0,
            "reward/total_mean": float(np.mean([tr.total_reward for tr in all_trajs])) if all_trajs else 0.0,
            "rollout/mean_completion_tokens": float(np.mean(comp_lens)) if comp_lens else 0.0,
            "rollout/total_completion_tokens": float(sum(comp_lens)),
            "rollout/rep_4gram_mean": float(np.mean([tr.rep_4gram for tr in all_trajs])) if all_trajs else 0.0,
            "rollout/tail_rep_4gram_mean": float(np.mean([tr.tail_rep_4gram for tr in all_trajs])) if all_trajs else 0.0,
            "rollout/effective_rep_mean": float(np.mean([tr.effective_rep for tr in all_trajs])) if all_trajs else 0.0,
            "time/step_seconds": float(step_elapsed),
            **trainer_metrics,
        }
        if math_trajs:
            metrics_payload["reward/math_accuracy"] = float(np.mean([tr.correct for tr in math_trajs]))
            metrics_payload["reward/math_close_rate"] = float(np.mean([tr.think_closed for tr in math_trajs]))
        if code_trajs:
            metrics_payload["reward/code_accuracy"] = float(np.mean([tr.correct for tr in code_trajs]))
            metrics_payload["reward/code_close_rate"] = float(np.mean([tr.think_closed for tr in code_trajs]))

        swanlab.log(metrics_payload, step=step)
        step_history.append({"step": float(step), **metrics_payload})
        progress.set_postfix(
            acc=f"{metrics_payload['reward/accuracy']:.2%}",
            cls=f"{metrics_payload['reward/think_close_rate']:.2%}",
            kl=f"{metrics_payload['opd/reverse_kl_mean']:.3f}",
            rep=f"{metrics_payload['rollout/effective_rep_mean']:.2f}",
            tok=f"{metrics_payload['rollout/mean_completion_tokens']:.0f}",
        )

        if len(step_history) >= 15:
            init_len = float(np.mean([h["rollout/mean_completion_tokens"] for h in step_history[:5]]))
            recent_len = float(np.mean([h["rollout/mean_completion_tokens"] for h in step_history[-5:]]))
            ratio = recent_len / max(init_len, 1.0)
            swanlab.log({"data/len_growth_ratio": ratio}, step=step)
            if ratio > args.max_len_growth_ratio:
                print(
                    f"\n[Step {step}] Length growth notice: recent_5={recent_len:.1f} vs init_5={init_len:.1f} (ratio={ratio:.2f})"
                )
                if args.early_stop_on_len_drift:
                    print("Early-stopping due to --early-stop-on-len-drift.")
                    break

    print("Saving GRPO+27B-OPD sampler weights...")
    sampler_weights = await await_maybe(
        training_client.save_weights_for_sampler_async(name=args.run_name)
    )
    sampler_path = getattr(sampler_weights, "path", str(sampler_weights))

    state_path = None
    if args.save_state:
        print("Saving GRPO+27B-OPD resumable training state...")
        saved_state = await await_maybe(
            training_client.save_state_async(name=f"{args.run_name}-state", overwrite=True)
        )
        state_path = getattr(saved_state, "path", str(saved_state))

    elapsed_total = time.time() - start_time
    manifest = {
        "run_name": args.run_name,
        "method": "grpo-opd-27b-multidomain" if args.code_ratio > 0 else "grpo-opd-27b",
        "swanlab_project": args.swanlab_project,
        "swanlab_run_id": getattr(run, "id", None),
        "base_model": base_model,
        "teacher_model": args.teacher_model,
        "init_state_path": init_state_path,
        "sampler_weights_path": sampler_path,
        "training_state_path": state_path,
        "steps": args.steps,
        "skipped_steps": skipped_steps,
        "batch_size": args.batch_size,
        "group_size": args.group_size,
        "code_ratio": args.code_ratio,
        "difficulty_min": args.difficulty_min,
        "difficulty_max": args.difficulty_max,
        "max_tokens": args.max_tokens,
        "overlong_cache": args.overlong_cache,
        "overlong_penalty_max": args.overlong_penalty_max,
        "unclosed_penalty": args.unclosed_penalty,
        "tail_rep_words": args.tail_rep_words,
        "kl_coef": args.kl_coef,
        "kl_coef_end": args.kl_coef_end,
        "kl_clip": args.kl_clip,
        "learning_rate": args.learning_rate,
        "first_step_metrics": step_history[0] if step_history else None,
        "last_step_metrics": step_history[-1] if step_history else None,
        "elapsed_seconds": round(elapsed_total, 2),
    }
    args.manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest_dir / f"{args.run_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Hybrid GRPO + 27B-OPD Training Complete ===")
    print(f"Sampler weights path : {sampler_path}")
    print(f"Training state path  : {state_path}")
    print(f"Run manifest         : {manifest_path}")
    print(f"Total elapsed        : {elapsed_total:.1f}s (skipped steps: {skipped_steps})")

    swanlab.finish()


if __name__ == "__main__":
    asyncio.run(main())
