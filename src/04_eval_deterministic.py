#!/usr/bin/env python3
"""EXP-06 Stage 3: deterministic greedy (temperature=0.0, do_sample=False) JSON evaluation
on val_set + fixed canary prompt, disaggregated metrics and exactly 10 real failures/adapter."""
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
    build_failure_records,
    classify_prediction,
    compute_eval_metrics,
    cuda_peak_gib,
    detect_repetition_loop,
    git_commit,
    load_config,
    now_iso,
    parse_student_output,
    peak_rss_gib,
    resolve_paths,
    resolve_student_model,
    select_failures_exact,
    set_global_seed,
    sha256_file,
    write_jsonl,
)
from exp06_training import (  # noqa: E402
    generate_text,
    greedy_adapter_dtype,
    load_model_for_eval,
    load_validated_rows,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"
RUN_LABELS = {"base": "Base", "d1": "D1", "d2": "D2", "d3": "D3"}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--run-id", required=True)
    p.add_argument("--adapter", default="none")
    p.add_argument("--model", default=None)
    p.add_argument("--val-file", default=None)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--canary-max-new-tokens", type=int, default=None)
    p.add_argument("--max-input-tokens", type=int, default=None)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _resolve_adapter_path(adapter: str, root: Path) -> Optional[str]:
    if not adapter or str(adapter).lower() in ("none", "base"):
        return None
    p = Path(os.path.expanduser(str(adapter)))
    if not p.is_absolute():
        candidate = root / p
        if candidate.exists():
            p = candidate
    return str(p)


def _update_canary_file(
    path: Path,
    *,
    prompt: str,
    decoding: Dict[str, Any],
    run_label: str,
    canary_record: Dict[str, Any],
) -> None:
    existing: Dict[str, Any] = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    if not isinstance(existing, dict):
        existing = {}
    runs = existing.get("runs") if isinstance(existing.get("runs"), dict) else {}
    runs[run_label] = canary_record
    updated = {
        "experiment": "EXP-06",
        "prompt": prompt,
        "decoding": decoding,
        "runs": runs,
        "updated_at": now_iso(),
    }
    atomic_write_json(path, updated)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)

    paths = resolve_paths(
        config,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
    )
    paths["artifacts_dir"].mkdir(parents=True, exist_ok=True)

    eval_cfg = config.get("eval", {})
    max_new_tokens = int(args.max_new_tokens if args.max_new_tokens is not None else eval_cfg.get("max_new_tokens", 160))
    canary_max_new = int(args.canary_max_new_tokens if args.canary_max_new_tokens is not None else eval_cfg.get("canary_max_new_tokens", 200))
    max_input_tokens = int(args.max_input_tokens if args.max_input_tokens is not None else eval_cfg.get("max_input_tokens", 1024))
    canary_prompt = str(eval_cfg.get("canary_prompt", "Explain in 3 concise sentences why hash tables achieve O(1) average lookup and when they degrade to O(n)."))
    loop_ngram = int(eval_cfg.get("loop_ngram", 8))
    loop_max_repeats = int(eval_cfg.get("loop_max_repeats", 3))

    if args.val_file:
        val_path = Path(args.val_file)
        if not val_path.is_absolute():
            val_path = paths["root"] / val_path
    else:
        val_path = paths["val_path"]
    if not val_path.exists():
        raise FileNotFoundError(f"validation file not found: {val_path}")
    rows = load_validated_rows(val_path)
    if args.max_rows is not None:
        rows = rows[: max(0, int(args.max_rows))]
    if not rows:
        raise ValueError("empty validation dataset")

    resolved = resolve_student_model(config, args.model, allow_download=args.allow_download)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        device = "cpu"
        torch_dtype = torch.float32
    else:
        torch_dtype = greedy_adapter_dtype(device)
    adapter_path = _resolve_adapter_path(args.adapter, paths["root"])
    tokenizer, model, adapter_loaded = load_model_for_eval(
        resolved["model"],
        adapter_path,
        local_files_only=bool(resolved["local_files_only"]),
        torch_dtype=torch_dtype,
        device=device,
    )

    run_label = RUN_LABELS.get(args.run_id.lower(), args.run_id)
    parsed_predictions: List[Optional[Dict[str, Any]]] = []
    raw_outputs: List[str] = []
    prediction_records: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        messages = [
            {"role": "system", "content": row["system"]},
            {"role": "user", "content": row["user"]},
        ]
        gen = generate_text(
            model,
            tokenizer,
            messages,
            device=device,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        raw = gen["raw_output"]
        parsed, err = parse_student_output(raw)
        raw_outputs.append(raw)
        parsed_predictions.append(parsed)
        cls = classify_prediction(row, parsed)
        prediction_records.append({
            "run_id": args.run_id,
            "run_label": run_label,
            "row_id": row["id"],
            "input_code": row["code"],
            "ground_truth": row["ground_truth"],
            "category": row["category"],
            "raw_output": raw,
            "parsed_json": parsed,
            "parse_error": err,
            "predicted_estado": cls["predicted_estado"],
            "valid_json": cls["valid_json"],
            "failure_type": cls["failure_type"],
            "motivo_esperado": row.get("motivo"),
            "motivo_predicho": parsed.get("motivo") if isinstance(parsed, dict) else None,
        })
        if (idx + 1) % 25 == 0 or idx + 1 == len(rows):
            print(f"[eval {args.run_id}] {idx + 1}/{len(rows)} rows", flush=True)

    metrics = compute_eval_metrics(rows, parsed_predictions)
    all_failures = build_failure_records(rows, parsed_predictions, raw_outputs, run_id=args.run_id)
    selected_failures = select_failures_exact(all_failures, 10)
    for f in selected_failures:
        f["run_label"] = run_label
    failures_path = paths["artifacts_dir"] / f"failures_{args.run_id}.jsonl"
    write_jsonl(failures_path, selected_failures)
    predictions_path = paths["artifacts_dir"] / f"predictions_{args.run_id}.jsonl"
    write_jsonl(predictions_path, prediction_records)

    # Fixed canary prompt, greedy.
    canary_gen = generate_text(
        model,
        tokenizer,
        [{"role": "user", "content": canary_prompt}],
        device=device,
        max_new_tokens=canary_max_new,
        max_input_tokens=max_input_tokens,
    )
    canary_loop = detect_repetition_loop(canary_gen["raw_output"], ngram=loop_ngram, max_repeats=loop_max_repeats)
    canary_record = {
        "prompt": canary_prompt,
        "output": canary_gen["raw_output"],
        "raw_output": canary_gen["raw_output"],
        "decoding": canary_gen["decoding"],
        "tokens_generated": canary_gen["generated_tokens"],
        "loop_detection": canary_loop,
        "loop_detected": bool(canary_loop["loop_detected"]),
        "dry_run": bool(args.dry_run),
    }
    canary_path = paths["artifacts_dir"] / "canary_outputs.json"
    _update_canary_file(
        canary_path,
        prompt=canary_prompt,
        decoding=canary_gen["decoding"],
        run_label=run_label,
        canary_record=canary_record,
    )

    wall_time_sec = time.perf_counter() - started
    result = {
        "experiment": "EXP-06",
        "stage": "eval",
        "generated_at": now_iso(),
        "run_id": args.run_id,
        "run_label": run_label,
        "dry_run": bool(args.dry_run),
        "seed": seed,
        "git_commit": git_commit(paths["root"]),
        "model": resolved["model"],
        "model_id": resolved["model_id"],
        "model_source": resolved["source"],
        "adapter": adapter_path or "none",
        "adapter_loaded": bool(adapter_loaded),
        "device": device,
        "torch_dtype": str(torch_dtype).replace("torch.", ""),
        "val_file": str(val_path),
        "val_rows": len(rows),
        "val_sha256": sha256_file(val_path),
        "decoding": {
            "temperature": 0.0,
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
            "max_input_tokens": max_input_tokens,
        },
        **metrics,
        "failures_total": len(all_failures),
        "failures_written": len(selected_failures),
        "failures_file": str(failures_path),
        "predictions_file": str(predictions_path),
        "canary_loop_detected": bool(canary_loop["loop_detected"]),
        "canary_output": canary_gen["raw_output"],
        "peak_cuda_gib": cuda_peak_gib(),
        "peak_rss_gib": peak_rss_gib(),
        "wall_time_sec": wall_time_sec,
    }
    eval_path = paths["artifacts_dir"] / f"eval_{args.run_id}.json"
    atomic_write_json(eval_path, result)
    print(json.dumps({
        "eval_file": str(eval_path),
        "run": run_label,
        "json_valid_rate": metrics["json_valid_rate"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_global": metrics["f1_global"],
        "fp_easy_rate": metrics["fp_easy_rate"],
        "fp_hard_rate": metrics["fp_hard_rate"],
        "output_distinct_2": metrics["output_distinct_2"],
        "output_top3_prefix_pct": metrics["output_top3_prefix_pct"],
        "failures_total": len(all_failures),
        "failures_written": len(selected_failures),
        "canary_loop_detected": result["canary_loop_detected"],
        "peak_rss_gib": result["peak_rss_gib"],
        "wall_time_sec": wall_time_sec,
        "dry_run": bool(args.dry_run),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
