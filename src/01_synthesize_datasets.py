#!/usr/bin/env python3
"""EXP-06 Stage 1: synthesize D1/D2/D3 and frozen val_set via local OpenAI-compatible teacher.

Supports resumable/partial JSONL progress with per-row schema validation, deterministic
seed-42 prompt/shot selection, fixed-template D1, dynamic 3-shot D2/D3/val from disjoint
seed pools, and an optional managed llama-server (Popen terminate of own child PID only).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp06_common import (  # noqa: E402
    ALLOWED_ESTADOS,
    CATEGORY_TO_GT,
    SYNTHESIS_DYNAMIC_INSTRUCTIONS,
    SYNTHESIS_DYNAMIC_TEMPLATE,
    SYNTHESIS_FIXED_TEMPLATE,
    SYNTHESIS_SYSTEM_PROMPT,
    ManagedTeacherServer,
    TeacherConnectionError,
    TeacherHTTPError,
    assert_valid_dataset_row,
    atomic_write_json,
    atomic_write_text,
    build_teacher_launch_command,
    build_category_plan,
    deterministic_rng,
    load_config,
    load_seed_pool,
    make_dataset_row,
    normalize_counts,
    now_iso,
    openai_chat_completion,
    parse_student_output,
    parse_teacher_generation,
    probe_openai_endpoint,
    resolve_paths,
    select_teacher_candidate,
    sha256_file,
    teacher_candidate_validation,
    validate_dataset_row,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"
DATASET_ORDER = ("d1", "d2", "d3", "val")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--endpoint", default=None, help="OpenAI-compatible /v1 endpoint")
    p.add_argument("--smoke", action="store_true", help="use configured smoke row counts")
    p.add_argument("--only", default=None, help="comma list subset of d1,d2,d3,val")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--seeds-dir", default=None)
    p.add_argument("--max-rows-per-dataset", type=int, default=None)
    p.add_argument("--max-retries", type=int, default=None)
    p.add_argument("--teacher-model", default=None)
    p.add_argument("--preflight-teacher", action="store_true")
    p.add_argument("--launch-teacher", action="store_true")
    p.add_argument(
        "--force-refreeze",
        action="store_true",
        help="replace an existing frozen val_set (dangerous; never used on Spark full run)",
    )
    return p.parse_args(argv)


def _format_shots(shots: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, seed in enumerate(shots, 1):
        blocks.append(
            f"Ejemplo {i}:\nCódigo:\n```\n{seed['code']}\n```\n"
            f"Respuesta JSON:\n{seed['canonical_response']}"
        )
    return "\n\n".join(blocks)


def _select_target_seed(pool: List[Dict[str, Any]], category: str, seed_num: int, dataset_key: str, index: int, fixed_seed: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if fixed_seed is not None:
        return fixed_seed
    candidates = sorted([s for s in pool if s["category"] == category], key=lambda s: s["seed_id"])
    if not candidates:
        raise ValueError(f"seed pool has no seeds for category {category}")
    rng = deterministic_rng(seed_num, dataset_key, "target", index)
    return candidates[rng.randrange(len(candidates))]


def _select_shots(
    pool: List[Dict[str, Any]],
    k: int,
    seed_num: int,
    dataset_key: str,
    index: int,
    target_seed: Dict[str, Any],
    only_positive: bool = False,
) -> List[Dict[str, Any]]:
    if k <= 0:
        return []
    available = sorted(pool, key=lambda s: s["seed_id"])
    if only_positive:
        available = [s for s in available if s["category"] == "pos"]
    available = [s for s in available if s["seed_id"] != target_seed["seed_id"]]
    if len(available) < k:
        raise ValueError(f"not enough seed archetypes for {k}-shot (have {len(available)})")
    rng = deterministic_rng(seed_num, dataset_key, "shots", index)
    return rng.sample(available, k)


def build_synthesis_prompt(
    *,
    dataset_key: str,
    dataset_label: str,
    dataset_cfg: Dict[str, Any],
    seed_num: int,
    index: int,
    category: str,
    target_seed: Dict[str, Any],
    seed_pool: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    expected_estado = CATEGORY_TO_GT[category]
    if bool(dataset_cfg.get("fixed_template", False)):
        user_prompt = SYNTHESIS_FIXED_TEMPLATE
        meta = {
            "prompt_template": "fixed",
            "instruction_index": None,
            "shot_seed_ids": [],
        }
    else:
        k = int(dataset_cfg.get("few_shot_k", 3))
        only_positive = dataset_key == "d2"
        shots = _select_shots(seed_pool, k, seed_num, dataset_key, index, target_seed, only_positive=only_positive)
        rng = deterministic_rng(seed_num, dataset_key, "instruction", index)
        instr_idx = rng.randrange(len(SYNTHESIS_DYNAMIC_INSTRUCTIONS))
        instruction = SYNTHESIS_DYNAMIC_INSTRUCTIONS[instr_idx]
        user_prompt = SYNTHESIS_DYNAMIC_TEMPLATE.format(
            target_estado=expected_estado,
            language=target_seed["language"],
            seed_id=target_seed["seed_id"],
            vulnerability_type=target_seed["vulnerability_type"],
            instruction=instruction,
            shots=_format_shots(shots),
        )
        meta = {
            "prompt_template": "dynamic_3shot" if k == 3 else f"dynamic_{k}shot",
            "instruction_index": instr_idx,
            "shot_seed_ids": [s["seed_id"] for s in shots],
        }
    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return messages, meta


def _repair_partial_jsonl(path: Path, validator) -> List[Dict[str, Any]]:
    """Load a partial progress JSONL; drop only a truncated/corrupt trailing line."""
    if not path.exists():
        return []
    raw_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    rows: List[Dict[str, Any]] = []
    valid_chunks: List[str] = []
    for i, raw in enumerate(raw_lines):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            is_last = i == len(raw_lines) - 1
            if is_last:
                # Truncated crash line at the tail: drop it and rewrite clean progress.
                break
            raise ValueError(f"{path}: corrupt JSON at line {i + 1}: {exc}") from exc
        errors = validator(row)
        if errors:
            raise ValueError(f"{path}: line {i + 1} failed validation: {errors}")
        rows.append(row)
        valid_chunks.append(json.dumps(row, ensure_ascii=False) + "\n")
    if len(valid_chunks) != len([l for l in raw_lines if l.strip()]):
        atomic_write_text(path, "".join(valid_chunks))
    return rows


def _validate_existing_row(row: Dict[str, Any], *, dataset_label: str, index: int, plan_category: str, target_seed_id: str, dataset_key: str) -> None:
    errors = validate_dataset_row(row)
    if errors:
        raise ValueError(f"existing {dataset_key} row {index} invalid: {errors}")
    expected_id = f"{dataset_key}-{index:06d}"
    if row.get("id") != expected_id:
        raise ValueError(f"existing row id mismatch: {row.get('id')} != {expected_id}")
    if row.get("category") != plan_category:
        raise ValueError(
            f"existing row {expected_id} category {row.get('category')} != plan {plan_category}"
        )
    if row.get("seed_id") != target_seed_id:
        raise ValueError(
            f"existing row {expected_id} seed_id {row.get('seed_id')} != expected {target_seed_id}"
        )


def _generate_one_row(
    *,
    endpoint: str,
    model_name: str,
    messages: List[Dict[str, str]],
    prompt_meta: Dict[str, Any],
    dataset_key: str,
    dataset_label: str,
    dataset_cfg: Dict[str, Any],
    config: Dict[str, Any],
    seed_num: int,
    index: int,
    category: str,
    target_seed: Dict[str, Any],
    request_seed: int,
    max_retries: int,
) -> Dict[str, Any]:
    expected_estado = CATEGORY_TO_GT[category]
    teacher_cfg = config.get("teacher", {})
    temperature = float(dataset_cfg.get("temperature", 0.9))
    top_p = float(dataset_cfg.get("top_p", 0.95))
    max_tokens = int(teacher_cfg.get("max_tokens", 700))
    timeout = float(teacher_cfg.get("request_timeout_sec", 240))
    last_error: Optional[str] = None
    attempts = 0
    for attempt in range(1, max_retries + 1):
        attempts = attempt
        try:
            resp = openai_chat_completion(
                endpoint,
                messages,
                model=model_name,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                seed=request_seed,
                timeout=timeout,
            )
        except TeacherConnectionError:
            # Server unreachable: abort instead of silently poisoning the dataset.
            raise
        except TeacherHTTPError as exc:
            last_error = str(exc)
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 5.0))
                continue
            raise
        parsed, err = parse_teacher_generation(resp["content"], expected_estado)
        if parsed is not None:
            generation = {
                "source": "teacher",
                "teacher_endpoint": endpoint,
                "model": model_name,
                "temperature": temperature,
                "top_p": top_p,
                "request_seed": request_seed,
                "attempts": attempts,
                "prompt_template": prompt_meta["prompt_template"],
                "instruction_index": prompt_meta["instruction_index"],
                "shot_seed_ids": prompt_meta["shot_seed_ids"],
                "raw_teacher_output": resp["content"],
            }
            return make_dataset_row(
                dataset=dataset_label,
                index=index,
                category=category,
                seed=target_seed,
                codigo=parsed["codigo"],
                motivo=parsed["motivo"],
                generated_estado=parsed["estado"],
                generation=generation,
            )
        last_error = err
    # Teacher reachable but output invalid/mismatched after retries: validated seed fallback.
    generation = {
        "source": "seed_fallback",
        "teacher_endpoint": endpoint,
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "request_seed": request_seed,
        "attempts": attempts,
        "prompt_template": prompt_meta["prompt_template"],
        "instruction_index": prompt_meta["instruction_index"],
        "shot_seed_ids": prompt_meta["shot_seed_ids"],
        "last_error": last_error,
    }
    return make_dataset_row(
        dataset=dataset_label,
        index=index,
        category=category,
        seed=target_seed,
        codigo=target_seed["code"],
        motivo=target_seed["canonical_motivo"],
        generated_estado=expected_estado,
        generation=generation,
    )


def synthesize_dataset(
    *,
    dataset_key: str,
    config: Dict[str, Any],
    paths: Dict[str, Path],
    endpoint: str,
    model_name: str,
    seed_num: int,
    use_smoke: bool,
    max_rows: Optional[int],
    max_retries: int,
    seed_pools: Dict[str, List[Dict[str, Any]]],
    force_refreeze: bool = False,
) -> Dict[str, Any]:
    ds_cfg = config["datasets"][dataset_key]
    label = str(ds_cfg.get("label", dataset_key.upper() if dataset_key != "val" else "val_set"))
    counts = normalize_counts(ds_cfg["smoke" if use_smoke else "full"])
    plan = build_category_plan(counts, seed_num, dataset_key)
    if max_rows is not None:
        plan = plan[: max(0, int(max_rows))]
    target_total = len(plan)

    seed_pool = seed_pools[ds_cfg["seed_pool"]]
    is_val = dataset_key == "val"
    raw_path = paths["raw_dir"] / (f"{dataset_key}_raw.jsonl" if not is_val else "val_raw.jsonl")
    paths["raw_dir"].mkdir(parents=True, exist_ok=True)
    paths["data_dir"].mkdir(parents=True, exist_ok=True)

    frozen_path = paths["val_path"]
    frozen_sha_path = paths["val_sha_path"]
    if is_val and frozen_path.exists() and not force_refreeze:
        if not frozen_sha_path.exists():
            raise ValueError(f"frozen val_set exists without SHA-256 lock: {frozen_sha_path}")
        expected_lines = frozen_sha_path.read_text(encoding="utf-8").split()
        actual_sha = sha256_file(frozen_path)
        if not expected_lines or expected_lines[0] != actual_sha:
            raise ValueError(
                f"val_set SHA-256 mismatch: file={actual_sha} lock={expected_lines[:1]}"
            )
        existing_rows = [_ for _ in (json.loads(l) for l in frozen_path.read_text(encoding="utf-8").splitlines() if l.strip())]
        if len(existing_rows) != target_total:
            raise ValueError(
                f"frozen val_set has {len(existing_rows)} rows but current target is {target_total}; "
                "refusing to overwrite a frozen split"
            )
        return {
            "dataset": dataset_key,
            "label": label,
            "rows": len(existing_rows),
            "target": target_total,
            "skipped_existing_frozen": True,
            "path": str(frozen_path),
            "sha256": actual_sha,
            "source_counts": {"existing_frozen": len(existing_rows), "teacher": 0, "seed_fallback": 0},
        }

    existing_rows = _repair_partial_jsonl(raw_path, validate_dataset_row)
    if len(existing_rows) > target_total:
        raise ValueError(
            f"{raw_path} has {len(existing_rows)} rows but target is {target_total}; "
            "cannot resume to smaller target"
        )

    # Fixed seed for D1 fixed-template control; all rows share the same vulnerable Python archetype.
    fixed_seed = None
    if dataset_key == "d1":
        pos_seeds = sorted([s for s in seed_pool if s["category"] == "pos"], key=lambda s: s["seed_id"])
        if not pos_seeds:
            raise ValueError("no positive seeds for D1")
        fixed_seed = pos_seeds[0]
        # Prefer a Python SQLi seed if present for deterministic metadata.
        for s in pos_seeds:
            if s["language"] == "python" and s["vulnerability_type"] == "sqli":
                fixed_seed = s
                break

    # Validate existing rows against the deterministic plan before appending.
    for i, row in enumerate(existing_rows):
        cat = plan[i]
        target_seed = _select_target_seed(seed_pool, cat, seed_num, dataset_key, i, fixed_seed)
        _validate_existing_row(
            row,
            dataset_label=label,
            index=i,
            plan_category=cat,
            target_seed_id=target_seed["seed_id"],
            dataset_key=dataset_key,
        )

    resumed_rows = len(existing_rows)
    new_rows: List[Dict[str, Any]] = []
    source_counts = {"existing_frozen": 0, "resumed": resumed_rows, "teacher": 0, "seed_fallback": 0}

    if resumed_rows < target_total:
        with raw_path.open("a", encoding="utf-8") as fh:
            for index in range(resumed_rows, target_total):
                category = plan[index]
                target_seed = _select_target_seed(seed_pool, category, seed_num, dataset_key, index, fixed_seed)
                messages, prompt_meta = build_synthesis_prompt(
                    dataset_key=dataset_key,
                    dataset_label=label,
                    dataset_cfg=ds_cfg,
                    seed_num=seed_num,
                    index=index,
                    category=category,
                    target_seed=target_seed,
                    seed_pool=seed_pool,
                )
                req_rng = deterministic_rng(seed_num, dataset_key, "request_seed", index)
                request_seed = req_rng.randrange(0, 2**31 - 1)
                row = _generate_one_row(
                    endpoint=endpoint,
                    model_name=model_name,
                    messages=messages,
                    prompt_meta=prompt_meta,
                    dataset_key=dataset_key,
                    dataset_label=label,
                    dataset_cfg=ds_cfg,
                    config=config,
                    seed_num=seed_num,
                    index=index,
                    category=category,
                    target_seed=target_seed,
                    request_seed=request_seed,
                    max_retries=max_retries,
                )
                assert_valid_dataset_row(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
                new_rows.append(row)
                source_counts[row["generation"]["source"]] = source_counts.get(row["generation"]["source"], 0) + 1
                if (index + 1) % 50 == 0 or index + 1 == target_total:
                    print(
                        f"[{dataset_key}] {index + 1}/{target_total} rows "
                        f"(resumed={resumed_rows}, fallback={source_counts.get('seed_fallback', 0)})",
                        flush=True,
                    )
    all_rows = existing_rows + new_rows
    if len(all_rows) != target_total:
        raise AssertionError(f"{dataset_key}: expected {target_total} rows, got {len(all_rows)}")

    if is_val:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
        atomic_write_text(frozen_path, text)
        digest = sha256_file(frozen_path)
        atomic_write_text(frozen_sha_path, f"{digest}  val_set_frozen.jsonl\n")
        result_path = frozen_path
        return {
            "dataset": dataset_key,
            "label": label,
            "rows": len(all_rows),
            "target": target_total,
            "skipped_existing_frozen": False,
            "path": str(frozen_path),
            "sha256": digest,
            "source_counts": source_counts,
            "category_counts": _category_counts(all_rows),
        }

    digest = sha256_file(raw_path)
    return {
        "dataset": dataset_key,
        "label": label,
        "rows": len(all_rows),
        "target": target_total,
        "path": str(raw_path),
        "sha256": digest,
        "source_counts": source_counts,
        "category_counts": _category_counts(all_rows),
    }


def _category_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out = {"pos": 0, "easy_neg": 0, "hard_neg": 0}
    for row in rows:
        out[row["category"]] += 1
    return out


def preflight_teacher_cli(config: Dict[str, Any]) -> int:
    result = select_teacher_candidate(config)
    selected = result["selected"]
    cmd = build_teacher_launch_command(config, selected["path"])
    endpoint = config.get("teacher", {}).get("endpoint", "http://127.0.0.1:8106/v1")
    probe = probe_openai_endpoint(endpoint, timeout=2.0)
    out = {
        "selected": selected,
        "candidates": result["candidates"],
        "launch_command": cmd,
        "endpoint": endpoint,
        "endpoint_probe": probe,
        "note": (
            "Static preflight requires GGUF magic and plausible size; truncated Gemma4 file "
            "fails and Qwen3.5-9B is selected unless Gemma4 validates loadable."
        ),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    seed_num = int(config.get("seed", 42))

    if args.preflight_teacher:
        return preflight_teacher_cli(config)

    paths = resolve_paths(
        config,
        data_dir=args.data_dir,
        seeds_dir=args.seeds_dir,
    )
    paths["raw_dir"].mkdir(parents=True, exist_ok=True)
    paths["curated_dir"].mkdir(parents=True, exist_ok=True)

    only = list(DATASET_ORDER)
    if args.only:
        only = [x.strip().lower() for x in args.only.split(",") if x.strip()]
        invalid = [x for x in only if x not in DATASET_ORDER]
        if invalid:
            raise ValueError(f"--only contains invalid datasets: {invalid}")

    teacher_cfg = config.get("teacher", {})
    endpoint = args.endpoint or teacher_cfg.get("endpoint", "http://127.0.0.1:8106/v1")
    model_name = args.teacher_model or teacher_cfg.get("model_name", "local-teacher")
    max_retries = int(args.max_retries if args.max_retries is not None else teacher_cfg.get("max_retries", 3))
    if max_retries < 1:
        raise ValueError("--max-retries must be >= 1")

    train_seeds = load_seed_pool(paths["seeds_dir"] / "train_seeds.jsonl", expected_split="train")
    val_seeds = load_seed_pool(paths["seeds_dir"] / "val_seeds.jsonl", expected_split="val")
    train_ids = {s["seed_id"] for s in train_seeds}
    val_ids = {s["seed_id"] for s in val_seeds}
    train_codes = {" ".join(s["code"].split()) for s in train_seeds}
    val_codes = {" ".join(s["code"].split()) for s in val_seeds}
    if train_ids & val_ids or train_codes & val_codes:
        raise ValueError("training and validation seed pools are not disjoint")
    seed_pools = {
        "train_seeds.jsonl": train_seeds,
        "val_seeds.jsonl": val_seeds,
    }

    managed: Optional[ManagedTeacherServer] = None
    launch_info: Dict[str, Any] = {}
    run_info: Dict[str, Any] = {
        "experiment": "EXP-06",
        "generated_at": now_iso(),
        "endpoint": endpoint,
        "model": model_name,
        "seed": seed_num,
        "smoke": bool(args.smoke),
        "max_rows_per_dataset": args.max_rows_per_dataset,
        "datasets": {},
    }
    try:
        if args.launch_teacher:
            validations = teacher_candidate_validation(config)
            valid = [v for v in validations if v["valid"]]
            if not valid:
                raise RuntimeError(f"no static-valid teacher candidates: {validations}")
            launch_errors: List[Dict[str, Any]] = []
            for cand in valid:
                try:
                    managed = ManagedTeacherServer(
                        config,
                        cand["path"],
                        paths["raw_dir"] / "teacher_server.log",
                    )
                    managed.start()
                    launch_info = {
                        "selected_candidate": cand["name"],
                        "gguf_path": cand["path"],
                        "command": managed.command,
                        "pid": managed.proc.pid if managed.proc else None,
                        "rejected_or_failed_candidates": launch_errors,
                    }
                    break
                except Exception as exc:
                    launch_errors.append({"candidate": cand["name"], "error": f"{type(exc).__name__}: {exc}"})
                    if managed is not None:
                        try:
                            managed.stop()
                        except Exception:
                            pass
                        managed = None
            if managed is None:
                raise RuntimeError(f"failed to launch any teacher candidate: {launch_errors}")
            run_info["teacher_launch"] = launch_info
        else:
            run_info["endpoint_probe_before"] = probe_openai_endpoint(endpoint, timeout=3.0)

        for name in only:
            result = synthesize_dataset(
                dataset_key=name,
                config=config,
                paths=paths,
                endpoint=endpoint,
                model_name=model_name,
                seed_num=seed_num,
                use_smoke=bool(args.smoke),
                max_rows=args.max_rows_per_dataset,
                max_retries=max_retries,
                seed_pools=seed_pools,
                force_refreeze=bool(args.force_refreeze),
            )
            run_info["datasets"][name] = result
            manifest_path = paths["raw_dir"] / "synthesis_manifest.json"
            run_info["generated_at"] = now_iso()
            atomic_write_json(manifest_path, run_info)
        print(json.dumps(run_info, ensure_ascii=False, indent=2))
        return 0
    finally:
        if managed is not None:
            stop_info = managed.stop()
            run_info["teacher_stop"] = stop_info
            manifest_path = paths["raw_dir"] / "synthesis_manifest.json"
            if manifest_path.exists():
                try:
                    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                    existing["teacher_stop"] = stop_info
                    atomic_write_json(manifest_path, existing)
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
