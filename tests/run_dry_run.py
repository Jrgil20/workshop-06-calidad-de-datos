#!/usr/bin/env python3
"""Orchestrate the EXP-06 cold-staging CPU dry-run and write results/dry_run_report.json.

Everything is executed locally with the shared staging venv Python, a mock loopback
teacher, synthetic fixtures and a tiny randomly initialized Qwen3Config model.
NO Spark access, NO Qwen3-4B weights, NO fabricated final metrics.
"""
from __future__ import annotations

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from exp06_common import (  # noqa: E402
    atomic_write_json,
    load_seed_pool,
    now_iso,
    read_jsonl,
    sha256_file,
    validate_dataset_row,
)
from mock_teacher_server import MockTeacherServer  # noqa: E402

PY = sys.executable
DRY = ROOT / "results" / "dry_run"
CONFIG = "config/exp06_config.yaml"
CHECKS: List[Dict[str, Any]] = []


def run_cmd(name: str, cmd: List[str], *, marks: List[str], timeout: int = 240) -> Dict[str, Any]:
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    dur = time.perf_counter() - start
    rec = {
        "name": name,
        "cmd": cmd,
        "shell": shlex.join(cmd),
        "cwd": str(ROOT),
        "exit_code": int(proc.returncode),
        "duration_sec": round(dur, 3),
        "marks": marks,
        "stdout_tail": proc.stdout[-2500:],
        "stderr_tail": proc.stderr[-2500:],
    }
    CHECKS.append(rec)
    print(f"[dry-run] {name}: exit={proc.returncode} ({dur:.2f}s)", flush=True)
    return rec


def must(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    if DRY.exists():
        shutil.rmtree(DRY)
    DRY.mkdir(parents=True)
    # Remove any leftover unit-test temp dirs from previous runs inside results/.
    for p in (ROOT / "results").glob(".test_exp06_*"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)

    # 0) Python / environment probe.
    env_cmd = [
        PY, "-c",
        "import json,platform,sys;"
        "import torch,transformers,peft,sklearn,numpy;"
        "print(json.dumps({"
        "'python':sys.version.split()[0],"
        "'platform':platform.platform(),"
        "'torch':torch.__version__,"
        "'cuda_available':torch.cuda.is_available(),"
        "'transformers':transformers.__version__,"
        "'peft':peft.__version__,"
        "'sklearn':sklearn.__version__,"
        "'numpy':numpy.__version__"
        "}))",
    ]
    rec_env = run_cmd("environment_probe", env_cmd, marks=["dry_run", "environment"])
    env_info = json.loads(rec_env["stdout_tail"].strip().splitlines()[-1])
    rec_env["observed"] = env_info
    rec_env["passed"] = rec_env["exit_code"] == 0 and env_info["cuda_available"] is False
    must(rec_env["passed"], "environment probe failed or GPU unexpectedly present")

    # 1) Build deterministic synthetic audit fixture + tiny random Qwen3Config model.
    rec_fixture = run_cmd(
        "build_dry_run_fixture",
        [PY, "src/exp06_fixture.py", "--data-dir", "results/dry_run/fixture_data", "--model-dir", "results/dry_run/tiny_model"],
        marks=["dry_run", "synthetic_fixture", "mock"],
    )
    fixture_manifest = read_json(DRY / "fixture_data" / "fixture_manifest.json")
    tiny_manifest = read_json(DRY / "tiny_model" / "tiny_model_manifest.json")
    rec_fixture["observed"] = {"fixture": fixture_manifest["counts"], "tiny_params": tiny_manifest["params"], "tiny_vocab": tiny_manifest["vocab_size"]}
    rec_fixture["passed"] = (
        rec_fixture["exit_code"] == 0
        and fixture_manifest["counts"] == {"d1": 24, "d2": 24, "d3": 24, "val_set": 12}
        and fixture_manifest["kind"] == "dry_run_mock_fixture"
        and tiny_manifest["kind"] == "dry_run_tiny_random_qwen3"
    )
    must(rec_fixture["passed"], "fixture build failed")

    # 2) Unit tests.
    rec_tests = run_cmd(
        "unit_tests",
        [PY, "-m", "unittest", "discover", "-s", "tests", "-v"],
        marks=["dry_run", "unit_tests"],
        timeout=240,
    )
    combined_test_out = (rec_tests["stdout_tail"] or "") + "\n" + (rec_tests["stderr_tail"] or "")
    tests_ok = "OK" in combined_test_out and rec_tests["exit_code"] == 0
    ran_line = [l for l in combined_test_out.splitlines() if l.startswith("Ran ")]
    rec_tests["observed"] = {"tests_summary": ran_line[-1] if ran_line else None, "ok": tests_ok}
    rec_tests["passed"] = tests_ok
    must(rec_tests["passed"], "unit tests failed")

    # 3) Audit on synthetic fixture: explicit TF-IDF and auto fallback.
    rec_audit_tfidf = run_cmd(
        "audit_fixture_tfidf_explicit",
        [
            PY, "src/02_audit_datasets.py", "--config", CONFIG,
            "--data-dir", "results/dry_run/fixture_data",
            "--artifacts-dir", "results/dry_run/audit_tfidf_check",
            "--embedding-backend", "tfidf",
        ],
        marks=["dry_run", "synthetic_fixture", "embedding_backend_tfidf"],
    )
    audit_tfidf = read_json(DRY / "audit_tfidf_check" / "audit_report.json")
    rec_audit_tfidf["observed"] = {
        "backend": audit_tfidf["embedding"]["backend"],
        "gates": audit_tfidf["gates"],
        "datasets": {
            k: {
                "rows": v["rows"],
                "top3_prefix_pct": round(v["top3_prefix_pct"], 3),
                "distinct_2": round(v["distinct_2"], 4),
                "motivo_length_std": round(v["motivo_length_std"], 3),
                "cosine_gt_0_85_rate": round(v["cosine_gt_0_85_rate"], 4),
            }
            for k, v in audit_tfidf["datasets"].items()
        },
        "train_val_hygiene": audit_tfidf["train_val_hygiene"],
    }
    rec_audit_tfidf["passed"] = (
        rec_audit_tfidf["exit_code"] == 0
        and audit_tfidf["gates"]["overall_pass"] is True
        and audit_tfidf["gates"]["d1_expected_g1_failure_observed"] is True
        and audit_tfidf["embedding"]["backend"] == "tfidf-char_wb"
        and audit_tfidf["gates"]["split_hygiene_pass"] is True
    )
    must(rec_audit_tfidf["passed"], "audit tfidf dry-run failed")

    rec_audit_auto = run_cmd(
        "audit_fixture_auto_fallback",
        [
            PY, "src/02_audit_datasets.py", "--config", CONFIG,
            "--data-dir", "results/dry_run/fixture_data",
            "--artifacts-dir", "results/dry_run/artifacts",
            "--embedding-backend", "auto",
        ],
        marks=["dry_run", "synthetic_fixture", "embedding_auto_fallback"],
    )
    audit_auto = read_json(DRY / "artifacts" / "audit_report.json")
    rec_audit_auto["observed"] = {
        "backend": audit_auto["embedding"]["backend"],
        "requested_backend": audit_auto["embedding"]["requested_backend"],
        "fallback_used": audit_auto["embedding"]["fallback_used"],
        "fallback_reason_tail": (audit_auto["embedding"].get("fallback_reason") or "")[-300:],
        "gates": audit_auto["gates"],
        "train_val_max_cosine": round(audit_auto["train_val_hygiene"]["max_cosine"], 6),
        "train_val_exact_code_overlap": audit_auto["train_val_hygiene"]["exact_code_overlap_count"],
    }
    rec_audit_auto["passed"] = (
        rec_audit_auto["exit_code"] == 0
        and audit_auto["gates"]["overall_pass"] is True
        and audit_auto["embedding"]["backend"] == "tfidf-char_wb"
        and audit_auto["embedding"]["fallback_used"] is True
        and audit_auto["train_val_hygiene"]["passed"] is True
    )
    must(rec_audit_auto["passed"], "audit auto fallback dry-run failed")

    # 4) Synthesis (01) against loopback mock OpenAI-compatible server: schema + resume + retries/fallback.
    train_seed_ids = {s["seed_id"] for s in load_seed_pool(ROOT / "data" / "seeds" / "train_seeds.jsonl", expected_split="train")}
    val_seed_ids = {s["seed_id"] for s in load_seed_pool(ROOT / "data" / "seeds" / "val_seeds.jsonl", expected_split="val")}

    with MockTeacherServer() as srv:
        cmd = [
            PY, "src/01_synthesize_datasets.py", "--config", CONFIG,
            "--endpoint", srv.endpoint, "--smoke", "--only", "d1,d2,d3,val",
            "--max-rows-per-dataset", "6", "--data-dir", "results/dry_run/synth_mock",
            "--max-retries", "2",
        ]
        rec_synth = run_cmd("synthesize_mock_loopback_schema", cmd, marks=["dry_run", "mock_teacher_loopback"])
        requests_seen = srv.requests_seen
        captured_requests = list(srv.requests)

    synth_rows = {}
    for ds in ("d1", "d2", "d3"):
        rows = read_jsonl(DRY / "synth_mock" / "raw" / f"{ds}_raw.jsonl")
        synth_rows[ds] = rows
        must(all(not validate_dataset_row(r) for r in rows), f"{ds} schema invalid in mock synthesis")
    val_rows = read_jsonl(DRY / "synth_mock" / "val_set_frozen.jsonl")
    must(all(not validate_dataset_row(r) for r in val_rows), "val schema invalid in mock synthesis")
    val_sha_check = sha256_file(DRY / "synth_mock" / "val_set_frozen.jsonl")
    val_sha_lock = (DRY / "synth_mock" / "val_set_frozen.sha256").read_text(encoding="utf-8").split()[0]
    manifest_mock = read_json(DRY / "synth_mock" / "raw" / "synthesis_manifest.json")
    d1_prompts = [req["messages"][1]["content"] for req in captured_requests[:6]]
    d1_temps = [req.get("temperature") for req in captured_requests[:6]]
    d2_temps = [req.get("temperature") for req in captured_requests[6:12]]
    d2_top_p = [req.get("top_p") for req in captured_requests[6:12]]
    d2_prompt_has_3shot = all("Ejemplo 3:" in req["messages"][1]["content"] for req in captured_requests[6:12])
    d3_prompt_has_3shot = all("Ejemplo 3:" in req["messages"][1]["content"] for req in captured_requests[12:18])
    val_prompt_has_3shot = all("Ejemplo 3:" in req["messages"][1]["content"] for req in captured_requests[18:24])
    all_generation = all(
        r["generation"]["source"] == "teacher" and r["generation"]["attempts"] == 1
        for ds in ("d1", "d2", "d3")
        for r in synth_rows[ds]
    ) and all(r["generation"]["source"] == "teacher" and r["generation"]["attempts"] == 1 for r in val_rows)
    d1_shot_ids = set()
    d2_shot_ids = set()
    val_shot_ids = set()
    for r in synth_rows["d1"]:
        d1_shot_ids.update(r["generation"]["shot_seed_ids"])
    for r in synth_rows["d2"]:
        d2_shot_ids.update(r["generation"]["shot_seed_ids"])
    for r in synth_rows["d3"]:
        d2_shot_ids.update(r["generation"]["shot_seed_ids"])
    for r in val_rows:
        val_shot_ids.update(r["generation"]["shot_seed_ids"])
    rec_synth["observed"] = {
        "requests_to_mock_server": requests_seen,
        "rows_per_dataset": {ds: len(r) for ds, r in synth_rows.items()} | {"val": len(val_rows)},
        "val_sha_lock_matches": val_sha_check == val_sha_lock,
        "d1_fixed_prompt_identical": len(set(d1_prompts)) == 1 and all("Ejemplo 1:" not in p for p in d1_prompts),
        "d1_temperature": sorted(set(d1_temps)),
        "d2_temperature": sorted(set(d2_temps)),
        "d2_top_p": sorted(set(d2_top_p)),
        "d2_d3_val_prompt_3shot": bool(d2_prompt_has_3shot and d3_prompt_has_3shot and val_prompt_has_3shot),
        "all_teacher_source_attempts1": all_generation,
        "d2_d3_shots_subset_train_ids": bool(d2_shot_ids and d1_shot_ids.issubset(train_seed_ids) and d2_shot_ids.issubset(train_seed_ids)),
        "val_shots_subset_val_ids": bool(val_shot_ids and val_shot_ids.issubset(val_seed_ids) and not (val_shot_ids & train_seed_ids)),
        "manifest_datasets": sorted(manifest_mock["datasets"].keys()),
    }
    rec_synth["passed"] = (
        rec_synth["exit_code"] == 0
        and requests_seen == 24
        and val_sha_check == val_sha_lock
        and len(set(d1_prompts)) == 1
        and d1_temps and set(d1_temps) == {0.2}
        and set(d2_temps) == {0.9}
        and set(d2_top_p) == {0.92}
        and d2_prompt_has_3shot and d3_prompt_has_3shot and val_prompt_has_3shot
        and all_generation
        and d2_shot_ids.issubset(train_seed_ids)
        and not (val_shot_ids & train_seed_ids)
    )
    must(rec_synth["passed"], "mock synthesis schema/params check failed")

    # 4b) Resume + partial corrupt trailing line repair.
    with MockTeacherServer() as srv_resume:
        rec_resume1 = run_cmd(
            "synthesize_resume_part1",
            [
                PY, "src/01_synthesize_datasets.py", "--config", CONFIG,
                "--endpoint", srv_resume.endpoint, "--smoke", "--only", "d3",
                "--max-rows-per-dataset", "3", "--data-dir", "results/dry_run/synth_resume",
                "--max-retries", "2",
            ],
            marks=["dry_run", "mock_teacher_loopback", "resume_part1"],
        )
        raw_resume = DRY / "synth_resume" / "raw" / "d3_raw.jsonl"
        first_rows = read_jsonl(raw_resume)
        with raw_resume.open("a", encoding="utf-8") as fh:
            fh.write('{"id": "d3-000003", "broken":')
        rec_resume2 = run_cmd(
            "synthesize_resume_part2",
            [
                PY, "src/01_synthesize_datasets.py", "--config", CONFIG,
                "--endpoint", srv_resume.endpoint, "--smoke", "--only", "d3",
                "--max-rows-per-dataset", "7", "--data-dir", "results/dry_run/synth_resume",
                "--max-retries", "2",
            ],
            marks=["dry_run", "mock_teacher_loopback", "resume_part2_partial_line_repair"],
        )
        resumed_rows = read_jsonl(raw_resume)
        total_requests = srv_resume.requests_seen
    resume_manifest = read_json(DRY / "synth_resume" / "raw" / "synthesis_manifest.json")
    rec_resume2["observed"] = {
        "requests_part1": 3,
        "requests_total": total_requests,
        "rows_part1": len(first_rows),
        "rows_final": len(resumed_rows),
        "first_3_rows_unchanged": resumed_rows[:3] == first_rows,
        "ids_sequential": [r["id"] for r in resumed_rows] == [f"d3-{i:06d}" for i in range(7)],
        "all_rows_valid": all(not validate_dataset_row(r) for r in resumed_rows),
        "manifest_rows": resume_manifest["datasets"]["d3"]["rows"],
    }
    rec_resume1["passed"] = rec_resume1["exit_code"] == 0 and len(first_rows) == 3
    rec_resume2["passed"] = (
        rec_resume2["exit_code"] == 0
        and len(resumed_rows) == 7
        and resumed_rows[:3] == first_rows
        and total_requests == 7
        and rec_resume2["observed"]["ids_sequential"]
        and rec_resume2["observed"]["all_rows_valid"]
    )
    must(rec_resume1["passed"] and rec_resume2["passed"], "resume/partial-line repair check failed")

    # 4c) Retry after malformed teacher JSON, and seed fallback when malformed persists.
    with MockTeacherServer(malformed_first_n=1) as srv_retry:
        rec_retry = run_cmd(
            "synthesize_retry_malformed_teacher",
            [
                PY, "src/01_synthesize_datasets.py", "--config", CONFIG,
                "--endpoint", srv_retry.endpoint, "--smoke", "--only", "d1",
                "--max-rows-per-dataset", "2", "--max-retries", "2",
                "--data-dir", "results/dry_run/synth_retry",
            ],
            marks=["dry_run", "mock_teacher_loopback", "retry_parser"],
        )
        retry_requests = srv_retry.requests_seen
    retry_rows = read_jsonl(DRY / "synth_retry" / "raw" / "d1_raw.jsonl")
    rec_retry["observed"] = {
        "requests": retry_requests,
        "row0_source": retry_rows[0]["generation"]["source"],
        "row0_attempts": retry_rows[0]["generation"]["attempts"],
        "row1_source": retry_rows[1]["generation"]["source"],
        "row1_attempts": retry_rows[1]["generation"]["attempts"],
        "all_valid": all(not validate_dataset_row(r) for r in retry_rows),
    }
    rec_retry["passed"] = (
        rec_retry["exit_code"] == 0
        and retry_requests == 3
        and retry_rows[0]["generation"]["attempts"] == 2
        and retry_rows[0]["generation"]["source"] == "teacher"
        and retry_rows[1]["generation"]["attempts"] == 1
        and rec_retry["observed"]["all_valid"]
    )
    must(rec_retry["passed"], "teacher retry check failed")

    with MockTeacherServer(malformed_first_n=100) as srv_fallback:
        rec_fallback = run_cmd(
            "synthesize_seed_fallback_malformed_persistent",
            [
                PY, "src/01_synthesize_datasets.py", "--config", CONFIG,
                "--endpoint", srv_fallback.endpoint, "--smoke", "--only", "d1",
                "--max-rows-per-dataset", "1", "--max-retries", "1",
                "--data-dir", "results/dry_run/synth_fallback",
            ],
            marks=["dry_run", "mock_teacher_loopback", "fallback_validation"],
        )
    fallback_rows = read_jsonl(DRY / "synth_fallback" / "raw" / "d1_raw.jsonl")
    rec_fallback["observed"] = {
        "row0_source": fallback_rows[0]["generation"]["source"],
        "row0_attempts": fallback_rows[0]["generation"]["attempts"],
        "row0_last_error": fallback_rows[0]["generation"].get("last_error"),
        "valid": not validate_dataset_row(fallback_rows[0]),
    }
    rec_fallback["passed"] = (
        rec_fallback["exit_code"] == 0
        and fallback_rows[0]["generation"]["source"] == "seed_fallback"
        and rec_fallback["observed"]["valid"]
    )
    must(rec_fallback["passed"], "seed fallback check failed")

    # 5) Tiny random Qwen3Config CPU training (1 step each) with labels=-100 verification.
    for ds in ("d1", "d2", "d3"):
        out_dir = DRY / "adapters" / f"lora_{ds}"
        rec_train = run_cmd(
            f"train_tiny_cpu_{ds}",
            [
                PY, "src/03_train_lora.py", "--config", CONFIG, "--dataset", ds,
                "--data-dir", "results/dry_run/fixture_data",
                "--model", "results/dry_run/tiny_model",
                "--output", f"results/dry_run/adapters/lora_{ds}",
                "--smoke", "--max-rows", "16", "--max-steps", "1",
                "--eval-every-steps", "1", "--device", "cpu", "--dry-run",
            ],
            marks=["dry_run", "tiny_random_qwen3_cpu", "labels_minus_100_asserted"],
            timeout=240,
        )
        tm = read_json(out_dir / "training_metrics.json")
        mask = tm["masking_verification"]
        files = sorted(p.name for p in out_dir.iterdir())
        rec_train["observed"] = {
            "model_source": tm["model_source"],
            "tiny_params": tm["model_params"]["total"],
            "global_steps": tm["global_steps"],
            "train_loss": tm["train_loss"],
            "eval_loss": tm["eval_loss"],
            "early_stop_epoch": tm["early_stop_epoch"],
            "masking_verification": {
                "assistant_only_loss": mask["assistant_only_loss"],
                "checked_examples": mask["checked_examples"],
                "prompt_tokens_all_minus_100": mask["prompt_tokens_all_minus_100"],
                "assistant_tokens_all_labeled": mask["assistant_tokens_all_labeled"],
                "sample": mask["sample"],
            },
            "hyperparameters": {
                "r": tm["hyperparameters"]["lora_r"],
                "alpha": tm["hyperparameters"]["lora_alpha"],
                "lr": tm["hyperparameters"]["learning_rate"],
                "eff_batch": tm["hyperparameters"]["effective_batch_size"],
                "warmup_steps": tm["hyperparameters"]["warmup_steps"],
                "max_epochs": tm["hyperparameters"]["max_epochs"],
                "patience": tm["hyperparameters"]["patience"],
            },
            "precision": tm["precision"],
            "peak_rss_gib": tm["peak_rss_gib"],
            "wall_time_sec": tm["wall_time_sec"],
            "adapter_files": files,
            "dry_run": tm["dry_run"],
        }
        rec_train["passed"] = (
            rec_train["exit_code"] == 0
            and tm["dry_run"] is True
            and tm["model_source"] == "cli_local_path"
            and tm["global_steps"] == 1
            and mask["assistant_only_loss"] is True
            and mask["checked_examples"] == 16
            and mask["prompt_tokens_all_minus_100"] is True
            and mask["assistant_tokens_all_labeled"] is True
            and mask["sample"]["prompt_labels_all_minus_100"] is True
            and tm["hyperparameters"]["lora_r"] == 16
            and tm["hyperparameters"]["lora_alpha"] == 32
            and tm["hyperparameters"]["effective_batch_size"] == 16
            and tm["hyperparameters"]["warmup_steps"] == 15
            and tm["precision"]["bfloat16_requested"] is True
            and tm["precision"]["bfloat16_used"] is False
            and tm["precision"]["fallback_reason"] == "cpu_device_fp32_fallback"
            and tm["peak_rss_gib"] < 1.5
            and "adapter_config.json" in files
            and "adapter_model.safetensors" in files
            and "training_args.json" in files
            and "trainer_state.json" in files
        )
        must(rec_train["passed"], f"tiny CPU training check failed for {ds}")

    # 6) Deterministic greedy eval on tiny fixture for Base + D1/D2/D3 adapters.
    for rid in ("base", "d1", "d2", "d3"):
        adapter = "none" if rid == "base" else f"results/dry_run/adapters/lora_{rid}"
        rec_eval = run_cmd(
            f"eval_tiny_cpu_{rid}",
            [
                PY, "src/04_eval_deterministic.py", "--config", CONFIG,
                "--run-id", rid, "--adapter", adapter,
                "--data-dir", "results/dry_run/fixture_data",
                "--artifacts-dir", "results/dry_run/artifacts",
                "--model", "results/dry_run/tiny_model", "--device", "cpu",
                "--max-new-tokens", "16", "--canary-max-new-tokens", "16",
                "--dry-run",
            ],
            marks=["dry_run", "tiny_random_qwen3_cpu", "greedy_temp_0"],
            timeout=240,
        )
        ev = read_json(DRY / "artifacts" / f"eval_{rid}.json")
        failures = read_jsonl(DRY / "artifacts" / f"failures_{rid}.jsonl")
        predictions = read_jsonl(DRY / "artifacts" / f"predictions_{rid}.jsonl")
        failure_fields_ok = all(
            all(k in f for k in ("input_code", "ground_truth", "category", "raw_output", "parsed_json", "failure_type"))
            for f in failures
        )
        rec_eval["observed"] = {
            "json_valid_rate": ev["json_valid_rate"],
            "precision": ev["precision"],
            "recall": ev["recall"],
            "f1_global": ev["f1_global"],
            "fp_easy_rate": ev["fp_easy_rate"],
            "fp_hard_rate": ev["fp_hard_rate"],
            "output_distinct_2": ev["output_distinct_2"],
            "output_top3_prefix_pct": ev["output_top3_prefix_pct"],
            "decoding": ev["decoding"],
            "val_rows": ev["val_rows"],
            "failures_total": ev["failures_total"],
            "failures_written": ev["failures_written"],
            "predictions_rows": len(predictions),
            "canary_loop_detected": ev["canary_loop_detected"],
            "peak_rss_gib": ev["peak_rss_gib"],
            "wall_time_sec": ev["wall_time_sec"],
            "failure_types_sample": sorted({f["failure_type"] for f in failures}),
            "adv_g5_model": None,
        }
        rec_eval["passed"] = (
            rec_eval["exit_code"] == 0
            and ev["dry_run"] is True
            and ev["decoding"]["temperature"] == 0.0
            and ev["decoding"]["do_sample"] is False
            and ev["val_rows"] == 12
            and len(failures) == 10
            and failure_fields_ok
            and len(predictions) == 12
            and ev["peak_rss_gib"] < 1.5
        )
        must(rec_eval["passed"], f"tiny eval check failed for {rid}")

    canary = read_json(DRY / "artifacts" / "canary_outputs.json")
    canary_labels = sorted(canary["runs"].keys())
    # Check canary coverage on the report-builder step record; keep a dedicated assertion.
    canary_ok = canary_labels == ["Base", "D1", "D2", "D3"] and all(
        r.get("loop_detected") is False for r in canary["runs"].values()
    )
    must(canary_ok, f"canary coverage/loop check failed: {canary_labels}")

    # 7) Gate G5 e2e mock 5-turn check.
    rec_e2e = run_cmd(
        "e2e_g5_mock_5turn",
        [
            PY, "src/05_e2e_guardrail_check.py", "--config", CONFIG,
            "--mock", "--artifacts-dir", "results/dry_run/artifacts", "--dry-run",
        ],
        marks=["dry_run", "mock", "gate_g5"],
    )
    e2e = read_json(DRY / "artifacts" / "e2e_guardrail.json")
    rec_e2e["observed"] = {
        "mode": e2e["mode"],
        "mock": e2e["mock"],
        "turns": e2e["turns"],
        "distinct_token_ratio": e2e["distinct_token_ratio"],
        "repetition_loops": e2e["repetition_loops"],
        "gate_g5_pass": e2e["gate_g5_pass"],
        "dry_run": e2e["dry_run"],
    }
    rec_e2e["passed"] = (
        rec_e2e["exit_code"] == 0
        and e2e["dry_run"] is True
        and e2e["mode"] == "mock"
        and e2e["turns"] == 5
        and e2e["distinct_token_ratio"] > 0.45
        and e2e["repetition_loops"] == 0
        and e2e["gate_g5_pass"] is True
    )
    must(rec_e2e["passed"], "e2e mock G5 check failed")

    # 7b) Gate G5 real PyTorch adapter code path on the tiny D3 adapter (no GGUF).
    rec_e2e_real = run_cmd(
        "e2e_g5_pytorch_tiny_adapter_5turn",
        [
            PY, "src/05_e2e_guardrail_check.py", "--config", CONFIG,
            "--adapter", "results/dry_run/adapters/lora_d3",
            "--model", "results/dry_run/tiny_model",
            "--artifacts-dir", "results/dry_run/e2e_real_check",
            "--max-new-tokens", "12", "--device", "cpu", "--dry-run",
        ],
        marks=["dry_run", "tiny_random_qwen3_cpu", "gate_g5", "pytorch_adapter"],
        timeout=240,
    )
    e2e_real = read_json(DRY / "e2e_real_check" / "e2e_guardrail.json")
    rec_e2e_real["observed"] = {
        "mode": e2e_real["mode"],
        "adapter_loaded": e2e_real.get("adapter_loaded"),
        "turns": e2e_real["turns"],
        "distinct_token_ratio": e2e_real["distinct_token_ratio"],
        "repetition_loops": e2e_real["repetition_loops"],
        "gate_g5_pass": e2e_real["gate_g5_pass"],
        "dry_run": e2e_real["dry_run"],
    }
    rec_e2e_real["passed"] = (
        rec_e2e_real["exit_code"] == 0
        and e2e_real["dry_run"] is True
        and e2e_real["mode"] == "pytorch_adapter"
        and e2e_real.get("adapter_loaded") is True
        and e2e_real["turns"] == 5
        and e2e_real["distinct_token_ratio"] > 0.45
        and e2e_real["repetition_loops"] == 0
        and e2e_real["gate_g5_pass"] is True
    )
    must(rec_e2e_real["passed"], "e2e pytorch tiny adapter G5 check failed")

    # 8) Report builder on dry-run outputs.
    rec_report = run_cmd(
        "build_report_dry_run",
        [
            PY, "src/06_build_report.py", "--config", CONFIG,
            "--data-dir", "results/dry_run/fixture_data",
            "--artifacts-dir", "results/dry_run/artifacts",
            "--adapters-dir", "results/dry_run/adapters",
        ],
        marks=["dry_run", "tiny_random_qwen3_cpu", "mock_e2e"],
    )
    metrics = read_json(DRY / "artifacts" / "metrics.json")
    failures_master = read_jsonl(DRY / "artifacts" / "failures_10.jsonl")
    summary_md = (DRY / "artifacts" / "summary_table.md").read_text(encoding="utf-8")
    case_md = (DRY / "artifacts" / "case_studies_5.md").read_text(encoding="utf-8")
    required_keys = [
        "seed", "git_commit", "train_loss", "eval_loss",
        "train_loss_series", "eval_loss_series", "early_stop_epoch",
        "json_valid_rate", "precision", "recall", "f1_global",
        "fp_easy_rate", "fp_hard_rate", "output_distinct_2",
        "output_top3_prefix_pct", "peak_cuda_gib", "peak_rss_gib", "wall_time_sec",
    ]
    run_keys_ok = all(
        all(k in metrics["runs"][label] for k in required_keys)
        for label in ("Base", "D1", "D2", "D3")
    )
    per_adapter = metrics["failures_10"]["per_adapter_counts"]
    rec_report["observed"] = {
        "is_dry_run": metrics["is_dry_run"],
        "dry_run_note": metrics["dry_run_note"],
        "runs_present": sorted(metrics["runs"].keys()),
        "required_run_keys_present": run_keys_ok,
        "failures_10_total_lines": len(failures_master),
        "failures_10_per_adapter": per_adapter,
        "summary_has_dry_run_banner": "DRY-RUN OUTPUT" in summary_md,
        "summary_rows_D1_D2_D3": all(x in summary_md for x in ("D1 (4k Repetitivo)", "D2 (1.2k Curado)", "D3 (1.2k Balanceado)")),
        "case_studies_verified_count": metrics["case_studies_verified_count"],
        "case_studies_note": "0 verified in dry-run because tiny random model outputs invalid JSON; builder writes explicit non-fabrication note; unit test verifies 5-case rendering with synthetic predictions.",
        "case_studies_no_fabrication_note_present": "No se fabrican casos adicionales" in case_md,
        "e2e_g5": metrics["e2e_g5"],
        "hypothesis_checks": metrics["hypothesis_checks"],
        "warnings": metrics["warnings"],
        "canary_runs": canary_labels,
    }
    rec_report["passed"] = (
        rec_report["exit_code"] == 0
        and metrics["is_dry_run"] is True
        and metrics["runs"].keys() >= {"Base", "D1", "D2", "D3"}
        and run_keys_ok
        and len(failures_master) == 40
        and per_adapter == {"Base": 10, "D1": 10, "D2": 10, "D3": 10}
        and "DRY-RUN OUTPUT" in summary_md
        and metrics["e2e_g5"]["gate_g5_pass"] is True
        and metrics["case_studies_verified_count"] == 0
        and "No se fabrican casos adicionales" in case_md
        and canary_ok
    )
    must(rec_report["passed"], "report builder dry-run check failed")

    all_passed = all(c.get("passed", False) for c in CHECKS)
    report = {
        "experiment": "EXP-06",
        "kind": "cold_staging_dry_run_report",
        "generated_at": now_iso(),
        "workspace_root": str(ROOT),
        "python_executable": PY,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "uses_shared_staging_venv_without_modifying_it": PY.startswith("/tmp/opencode/staging-venv"),
        "no_ssh_no_spark": True,
        "note": (
            "All checks are dry_run/mock/tiny CPU validations using synthetic fixtures, a loopback "
            "mock teacher server and a tiny randomly initialized Qwen3Config model. NO final Spark "
            "metrics were produced and workspace artifacts/ (final Spark artifacts) were not generated."
        ),
        "final_artifacts_generated": False,
        "all_dry_run_checks_passed": bool(all_passed),
        "dry_run_outputs_root": str(DRY),
        "checks": CHECKS,
    }
    out_path = ROOT / "results" / "dry_run_report.json"
    atomic_write_json(out_path, report)
    print(json.dumps({
        "dry_run_report": str(out_path),
        "all_dry_run_checks_passed": all_passed,
        "checks": [{"name": c["name"], "exit_code": c["exit_code"], "passed": c.get("passed"), "marks": c["marks"]} for c in CHECKS],
    }, ensure_ascii=False, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
