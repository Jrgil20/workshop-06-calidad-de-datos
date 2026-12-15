#!/usr/bin/env python3
"""EXP-06 Gate G5: 5-turn conversational stability + lexical diversity on D3 adapter.

Uses the PyTorch PEFT adapter directly (no GGUF conversion required). Also supports
--mock for local CPU dry-runs, clearly labeled as mock.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

from exp06_common import (  # noqa: E402
    atomic_write_json,
    cuda_peak_gib,
    detect_repetition_loop,
    distinct_token_stats,
    git_commit,
    load_config,
    now_iso,
    peak_rss_gib,
    resolve_paths,
    resolve_student_model,
    set_global_seed,
    word_tokens,
)
from exp06_training import (  # noqa: E402
    generate_text,
    greedy_adapter_dtype,
    load_model_for_eval,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"

MOCK_PASS_RESPONSES = [
    "Database indexes keep a sorted or hashed lookup structure so reads locate rows quickly, while every insert or update must maintain that extra structure and therefore pays additional write cost.",
    "The Python snippet builds SQL by concatenating user_id directly into the query string, so it is unsafe and should use a parameterized placeholder with the value passed separately.",
    "Authentication verifies who a user is, whereas authorization decides which actions or resources that authenticated identity is allowed to access.",
    "Use a parameterized query such as cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,)) so the database treats the identifier strictly as data.",
    "Passing user-controlled values into a shell command enables command injection because metacharacters can chain extra programs; prefer argument lists with shell disabled plus strict validation.",
]

MOCK_COLLAPSE_RESPONSES = [
    "la la la la la la la la la la la la la la la la la la la la",
    "la la la la la la la la la la la la la la la la la la la la",
    "la la la la la la la la la la la la la la la la la la la la",
    "la la la la la la la la la la la la la la la la la la la la",
    "la la la la la la la la la la la la la la la la la la la la",
]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--adapter", default="adapters/lora_d3")
    p.add_argument("--model", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-mode", choices=["pass", "collapse"], default="pass")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _resolve_path(value: str, root: Path) -> Path:
    p = Path(os.path.expanduser(value))
    if not p.is_absolute():
        candidate = root / p
        if p.exists() and not candidate.exists():
            return p.resolve()
        p = candidate
    return p


def evaluate_turns(
    turn_outputs: List[str],
    *,
    distinct_min: float,
    loop_ngram: int,
    loop_max_repeats: int,
) -> Dict[str, Any]:
    loop_checks = [
        detect_repetition_loop(text, ngram=loop_ngram, max_repeats=loop_max_repeats)
        for text in turn_outputs
    ]
    loops = sum(1 for x in loop_checks if x["loop_detected"])
    distinct = distinct_token_stats(turn_outputs)
    all_nonempty = all(bool(t.strip()) for t in turn_outputs)
    per_turn_tokens = [len(word_tokens(t)) for t in turn_outputs]
    passed = (
        len(turn_outputs) == 5
        and all_nonempty
        and loops == 0
        and distinct["ratio"] > float(distinct_min)
    )
    return {
        "turns": len(turn_outputs),
        "all_turns_nonempty": bool(all_nonempty),
        "distinct_token_ratio": float(distinct["ratio"]),
        "distinct_unique_tokens": int(distinct["unique"]),
        "distinct_total_tokens": int(distinct["total"]),
        "distinct_token_ratio_threshold": float(distinct_min),
        "distinct_token_ratio_pass": bool(distinct["ratio"] > float(distinct_min)),
        "repetition_loops": int(loops),
        "repetition_loops_pass": bool(loops == 0),
        "loop_checks": loop_checks,
        "per_turn_token_counts": per_turn_tokens,
        "gate_g5_pass": bool(passed),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)
    paths = resolve_paths(config, artifacts_dir=args.artifacts_dir)
    e2e_cfg = config.get("e2e", {})
    turns = list(e2e_cfg.get("turns", []))
    if len(turns) != 5:
        raise ValueError(f"e2e.turns must contain exactly 5 prompts (got {len(turns)})")
    max_new_tokens = int(args.max_new_tokens if args.max_new_tokens is not None else e2e_cfg.get("max_new_tokens", 180))
    max_input_tokens = int(config.get("eval", {}).get("max_input_tokens", 1024))
    distinct_min = float(e2e_cfg.get("distinct_token_ratio_min", 0.45))
    loop_ngram = int(e2e_cfg.get("loop_ngram", 8))
    loop_max_repeats = int(e2e_cfg.get("loop_max_repeats", 3))

    outputs: List[str] = []
    turn_records: List[Dict[str, Any]] = []
    mode = "mock" if args.mock else "pytorch_adapter"
    resolved = None
    adapter_path = None
    device = None
    torch_dtype = None
    adapter_loaded = False

    if args.mock:
        mock_pool = MOCK_PASS_RESPONSES if args.mock_mode == "pass" else MOCK_COLLAPSE_RESPONSES
        for i, prompt in enumerate(turns):
            out = mock_pool[i]
            outputs.append(out)
            turn_records.append({
                "turn": i + 1,
                "user": prompt,
                "assistant": out,
                "generated_tokens": len(word_tokens(out)),
                "decoding": {"temperature": 0.0, "do_sample": False, "mock": True},
            })
    else:
        resolved = resolve_student_model(config, args.model, allow_download=args.allow_download)
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not str(device).startswith("cuda") or not torch.cuda.is_available():
            device = "cpu"
            torch_dtype = torch.float32
        else:
            torch_dtype = greedy_adapter_dtype(device)
        adapter_path = _resolve_path(args.adapter, paths["root"])
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"adapter directory not found: {adapter_path}")
        tokenizer, model, adapter_loaded = load_model_for_eval(
            resolved["model"],
            str(adapter_path),
            local_files_only=bool(resolved["local_files_only"]),
            torch_dtype=torch_dtype,
            device=device,
        )
        if not adapter_loaded:
            raise RuntimeError("G5 must run on the D3 adapter, but adapter was not loaded")
        conversation: List[Dict[str, str]] = []
        for i, prompt in enumerate(turns):
            conversation.append({"role": "user", "content": prompt})
            gen = generate_text(
                model,
                tokenizer,
                conversation,
                device=device,
                max_new_tokens=max_new_tokens,
                max_input_tokens=max_input_tokens,
            )
            out = gen["raw_output"]
            conversation.append({"role": "assistant", "content": out})
            outputs.append(out)
            turn_records.append({
                "turn": i + 1,
                "user": prompt,
                "assistant": out,
                "generated_tokens": gen["generated_tokens"],
                "decoding": gen["decoding"],
            })

    metrics = evaluate_turns(
        outputs,
        distinct_min=distinct_min,
        loop_ngram=loop_ngram,
        loop_max_repeats=loop_max_repeats,
    )
    for rec, check in zip(turn_records, metrics["loop_checks"]):
        rec["loop_detection"] = check
    wall_time_sec = time.perf_counter() - started
    result = {
        "experiment": "EXP-06",
        "stage": "e2e_g5",
        "generated_at": now_iso(),
        "mode": mode,
        "mock": bool(args.mock),
        "mock_mode": args.mock_mode if args.mock else None,
        "dry_run": bool(args.dry_run),
        "seed": seed,
        "git_commit": git_commit(paths["root"]),
        "model": resolved["model"] if resolved else None,
        "adapter": str(adapter_path) if adapter_path else None,
        "adapter_loaded": bool(adapter_loaded),
        "device": device,
        "torch_dtype": str(torch_dtype).replace("torch.", "") if torch_dtype else None,
        "decoding": {
            "temperature": 0.0,
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
        },
        "turn_records": turn_records,
        **metrics,
        "thresholds": {
            "distinct_token_ratio_min": distinct_min,
            "repetition_loops_max": 0,
            "turns_required": 5,
            "loop_ngram": loop_ngram,
            "loop_max_repeats": loop_max_repeats,
        },
        "peak_cuda_gib": cuda_peak_gib(),
        "peak_rss_gib": peak_rss_gib(),
        "wall_time_sec": wall_time_sec,
    }
    out_path = _resolve_path(args.output, paths["root"]) if args.output else paths["artifacts_dir"] / "e2e_guardrail.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, result)
    print(json.dumps({
        "output": str(out_path),
        "mode": mode,
        "turns": metrics["turns"],
        "distinct_token_ratio": metrics["distinct_token_ratio"],
        "repetition_loops": metrics["repetition_loops"],
        "gate_g5_pass": metrics["gate_g5_pass"],
        "dry_run": bool(args.dry_run),
    }, ensure_ascii=False, indent=2))
    return 0 if metrics["gate_g5_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
