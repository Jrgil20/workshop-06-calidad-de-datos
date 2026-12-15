#!/usr/bin/env python3
"""EXP-06 Stage 4: build master metrics.json, summary_table.md, failures_10.jsonl
(exactly 10 real failures per evaluated adapter) and case_studies_5.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp06_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    git_commit,
    load_config,
    now_iso,
    read_jsonl,
    resolve_paths,
    select_failures_exact,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"
CANONICAL_RUN_IDS = ("base", "d1", "d2", "d3")
RUN_LABELS = {"base": "Base", "d1": "D1", "d2": "D2", "d3": "D3"}
FAILURE_REQUIRED = (
    "input_code",
    "ground_truth",
    "category",
    "raw_output",
    "parsed_json",
    "failure_type",
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--data-dir", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--adapters-dir", default=None)
    p.add_argument("--strict", action="store_true", help="exit nonzero on missing runs/case studies")
    return p.parse_args(argv)


def _load_eval_files(artifacts_dir: Path) -> Dict[str, Dict[str, Any]]:
    evals: Dict[str, Dict[str, Any]] = {}
    for path in sorted(artifacts_dir.glob("eval_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid eval json {path}: {exc}") from exc
        run_id = str(data.get("run_id") or path.stem.removeprefix("eval_"))
        evals[run_id] = data
    return evals


def _load_training_metrics(adapters_dir: Path, run_id: str) -> Optional[Dict[str, Any]]:
    if run_id == "base":
        return None
    candidate = adapters_dir / f"lora_{run_id}" / "training_metrics.json"
    if not candidate.exists():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def _build_run_record(
    run_id: str,
    eval_data: Optional[Dict[str, Any]],
    train_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    label = RUN_LABELS.get(run_id.lower(), eval_data.get("run_label") if eval_data else run_id)
    record: Dict[str, Any] = {
        "run_id": run_id,
        "run_label": label,
        "seed": (eval_data or train_data or {}).get("seed"),
        "git_commit": (eval_data or train_data or {}).get("git_commit"),
        "dry_run": bool((eval_data or {}).get("dry_run") or (train_data or {}).get("dry_run")),
        "training_metrics_available": bool(train_data),
    }
    if train_data:
        record.update({
            "model": train_data.get("model"),
            "model_source": train_data.get("model_source"),
            "device": train_data.get("device"),
            "precision": train_data.get("precision"),
            "train_loss": train_data.get("train_loss"),
            "eval_loss": train_data.get("eval_loss"),
            "train_loss_series": train_data.get("train_loss_series", []),
            "eval_loss_series": train_data.get("eval_loss_series", []),
            "early_stop_epoch": train_data.get("early_stop_epoch"),
            "early_stopped": train_data.get("early_stopped"),
            "best_eval_loss": train_data.get("best_eval_loss"),
            "masking_verification": train_data.get("masking_verification"),
            "train_wall_time_sec": train_data.get("wall_time_sec"),
            "train_peak_cuda_gib": train_data.get("peak_cuda_gib"),
            "train_peak_rss_gib": train_data.get("peak_rss_gib"),
        })
    else:
        record.update({
            "train_loss": None,
            "eval_loss": None,
            "train_loss_series": None,
            "eval_loss_series": None,
            "early_stop_epoch": None,
        })
    if eval_data:
        eval_fields = [
            "json_valid_rate",
            "precision",
            "recall",
            "f1_global",
            "fp_easy_rate",
            "fp_hard_rate",
            "output_distinct_2",
            "output_top3_prefix_pct",
            "output_top3_prefix_most_common",
            "output_motivo_length_mean",
            "output_motivo_length_std",
            "output_motivo_count",
            "val_rows",
            "val_sha256",
            "adapter",
            "adapter_loaded",
            "model",
            "device",
            "decoding",
            "tp",
            "fp",
            "fn",
            "tn",
            "fp_easy_count",
            "fp_hard_count",
            "pos_total",
            "easy_neg_total",
            "hard_neg_total",
            "failures_total",
            "failures_written",
            "canary_loop_detected",
            "canary_output",
            "eval_wall_time_sec",
        ]
        for field in eval_fields:
            if field in eval_data:
                if field == "eval_wall_time_sec":
                    continue
                record[field] = eval_data[field]
        record["eval_wall_time_sec"] = eval_data.get("wall_time_sec", eval_data.get("eval_wall_time_sec"))
        # Top-level aliases required by plan.
        record["peak_cuda_gib"] = max(
            float(eval_data.get("peak_cuda_gib") or 0.0),
            float((train_data or {}).get("peak_cuda_gib") or 0.0),
        )
        record["peak_rss_gib"] = max(
            float(eval_data.get("peak_rss_gib") or 0.0),
            float((train_data or {}).get("peak_rss_gib") or 0.0),
        )
        record["wall_time_sec"] = float((train_data or {}).get("wall_time_sec") or 0.0) + float(
            eval_data.get("wall_time_sec") or 0.0
        )
    else:
        record["peak_cuda_gib"] = (train_data or {}).get("peak_cuda_gib")
        record["peak_rss_gib"] = (train_data or {}).get("peak_rss_gib")
        record["wall_time_sec"] = (train_data or {}).get("wall_time_sec")
    return record


def _extract_case_studies(artifacts_dir: Path) -> tuple[List[Dict[str, Any]], List[str]]:
    warnings: List[str] = []
    pred_files = {rid: artifacts_dir / f"predictions_{rid}.jsonl" for rid in ("d1", "d2", "d3")}
    missing = [rid for rid, p in pred_files.items() if not p.exists()]
    if missing:
        warnings.append(f"predictions missing for case studies: {missing}")
        return [], warnings
    preds = {rid: {r["row_id"]: r for r in read_jsonl(p)} for rid, p in pred_files.items()}

    def first_pred(rec: Optional[Dict[str, Any]]) -> Optional[str]:
        if not rec:
            return None
        pj = rec.get("parsed_json")
        return pj.get("estado") if isinstance(pj, dict) else None

    def motivo(rec: Optional[Dict[str, Any]]) -> Optional[str]:
        if not rec:
            return None
        pj = rec.get("parsed_json")
        return pj.get("motivo") if isinstance(pj, dict) else None

    studies: List[Dict[str, Any]] = []
    # Preserve deterministic d1 prediction file order.
    for row_id, d1 in preds["d1"].items():
        if d1.get("category") != "hard_neg" or d1.get("ground_truth") != "SEGURO":
            continue
        d2 = preds["d2"].get(row_id)
        d3 = preds["d3"].get(row_id)
        if first_pred(d1) == "VULNERABLE" and first_pred(d2) == "VULNERABLE" and first_pred(d3) == "SEGURO":
            studies.append({
                "row_id": row_id,
                "input_code": d1.get("input_code"),
                "ground_truth": "SEGURO",
                "d1_motivo": motivo(d1),
                "d2_motivo": motivo(d2),
                "d3_motivo": motivo(d3),
                "d1_raw_output": d1.get("raw_output"),
                "d2_raw_output": d2.get("raw_output"),
                "d3_raw_output": d3.get("raw_output"),
            })
        if len(studies) >= 5:
            break
    return studies, warnings


def _render_case_studies(
    studies: List[Dict[str, Any]],
    *,
    is_dry_run: bool,
) -> str:
    lines: List[str] = [
        "# EXP-06 — Casos de Estudio: Falsos Positivos en Hard Negatives (D1 y D2 vs D3)",
        "",
        f"Generated at: {now_iso()}",
    ]
    if is_dry_run:
        lines.append("")
        lines.append("> **DRY-RUN OUTPUT — NOT FINAL SPARK RESULTS.**")
    lines.append("")
    if len(studies) < 5:
        lines.append(
            f"> **Verified case studies found: {len(studies)}/5.** "
            "No se fabrican casos adicionales; se requieren al menos 5 Hard Negatives reales "
            "donde D1 y D2 predigan VULNERABLE y D3 prediga SEGURO."
        )
        lines.append("")
    for i, st in enumerate(studies, 1):
        lines.extend([
            f"#### Caso de Estudio {i}",
            "",
            "- **Fragmento Evaluado:**",
            "",
            "```",
            str(st["input_code"]).rstrip(),
            "```",
            "",
            "- **Etiqueta Real (Ground Truth):** SEGURO",
            "",
            f"- **Predicción D1:** VULNERABLE — Motivo alucinado: {st['d1_motivo']}",
            "",
            f"- **Predicción D2:** VULNERABLE — Motivo alucinado: {st['d2_motivo']}",
            "",
            f"- **Predicción D3:** SEGURO — Diagnóstico correcto: {st['d3_motivo']}",
            "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def _fmt_pct(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "N/D"
    return f"{float(value) * 100.0:.{digits}f}%"


def _fmt_num(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "N/D"
    return f"{float(value):.{digits}f}"


def _render_summary_table(
    *,
    audit: Dict[str, Any],
    runs: Dict[str, Dict[str, Any]],
    is_dry_run: bool,
    warnings: List[str],
) -> str:
    lines = ["# EXP-06 — Resultados Comparativos", ""]
    lines.append(f"Generated at: {now_iso()}")
    if is_dry_run:
        lines.append("")
        lines.append(
            "> **DRY-RUN OUTPUT — NOT FINAL SPARK RESULTS.** Datos generados con modelo "
            "aleatorio diminuto / mock local para validar el pipeline."
        )
    lines.extend([
        "",
        "| Dataset | Filas Totales | % Negativos | Similitud Interna (>0.85) | Recall Positivos (%) | FP Fáciles (%) | FP Hard Negatives (%) | F1 Global | Diversidad Salidas (Distinct-2) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    dataset_meta = {
        "D1": ("D1 (4k Repetitivo)", "d1"),
        "D2": ("D2 (1.2k Curado)", "d2"),
        "D3": ("D3 (1.2k Balanceado)", "d3"),
    }
    audit_ds = audit.get("datasets", {}) if isinstance(audit, dict) else {}
    for key, (row_name, run_id) in dataset_meta.items():
        a = audit_ds.get(key, {})
        m = runs.get(RUN_LABELS[run_id], {})
        lines.append(
            "| {name} | {rows} | {neg} | {cos} | {rec} | {fpe} | {fph} | {f1} | {d2} |".format(
                name=row_name,
                rows=a.get("rows", "N/D"),
                neg=_fmt_pct(a.get("negatives_pct") / 100.0 if a.get("negatives_pct") is not None else None),
                cos=_fmt_pct(a.get("cosine_gt_0_85_rate")),
                rec=_fmt_pct(m.get("recall")),
                fpe=_fmt_pct(m.get("fp_easy_rate")),
                fph=_fmt_pct(m.get("fp_hard_rate")),
                f1=_fmt_num(m.get("f1_global")),
                d2=_fmt_num(m.get("output_distinct_2")),
            )
        )
    lines.extend([
        "",
        "## Métricas Adicionales y Gates",
        "",
        "| Run | JSON válido (%) | Top-3 prefix (%) | Recall | FP fácil (%) | FP hard (%) | F1 global | Distinct-2 salida | Early stop epoch | Peak CUDA GiB | Peak RSS GiB | Wall time (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for label in ("Base", "D1", "D2", "D3"):
        m = runs.get(label)
        if not m:
            lines.append(f"| {label} | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D | N/D |")
            continue
        lines.append(
            "| {label} | {jv} | {p3} | {rec} | {fpe} | {fph} | {f1} | {d2} | {es} | {cuda} | {rss} | {wall} |".format(
                label=label,
                jv=_fmt_pct(m.get("json_valid_rate")),
                p3=f"{float(m.get('output_top3_prefix_pct')):.2f}%" if m.get("output_top3_prefix_pct") is not None else "N/D",
                rec=_fmt_pct(m.get("recall")),
                fpe=_fmt_pct(m.get("fp_easy_rate")),
                fph=_fmt_pct(m.get("fp_hard_rate")),
                f1=_fmt_num(m.get("f1_global")),
                d2=_fmt_num(m.get("output_distinct_2")),
                es=m.get("early_stop_epoch", "N/D"),
                cuda=_fmt_num(m.get("peak_cuda_gib"), 3),
                rss=_fmt_num(m.get("peak_rss_gib"), 3),
                wall=_fmt_num(m.get("wall_time_sec"), 2),
            )
        )
    gates = audit.get("gates", {}) if isinstance(audit, dict) else {}
    lines.extend([
        "",
        "## Audit Gates (G1 / Split Hygiene)",
        "",
    ])
    for gate_name, gate_val in gates.items():
        lines.append(f"- `{gate_name}`: **{gate_val}**")
    if not gates:
        lines.append("- audit_report.json not found; gates pending.")
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings:
            lines.append(f"- {w}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    paths = resolve_paths(
        config,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        adapters_dir=args.adapters_dir,
    )
    artifacts_dir = paths["artifacts_dir"]
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    warnings: List[str] = []

    audit_path = artifacts_dir / "audit_report.json"
    audit: Dict[str, Any] = {}
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        warnings.append("audit_report.json not found")

    evals = _load_eval_files(artifacts_dir)
    if not evals:
        raise FileNotFoundError(f"no eval_*.json found in {artifacts_dir}")
    eval_order = [rid for rid in CANONICAL_RUN_IDS if rid in evals] + sorted(
        rid for rid in evals if rid not in CANONICAL_RUN_IDS
    )
    missing_canonical = [rid for rid in CANONICAL_RUN_IDS if rid not in evals]
    if missing_canonical:
        warnings.append(f"missing eval runs: {missing_canonical}")

    # Exactly 10 real failures per evaluated adapter, combined into failures_10.jsonl.
    failures_by_run: Dict[str, List[Dict[str, Any]]] = {}
    failure_counts: Dict[str, int] = {}
    combined_failures: List[Dict[str, Any]] = []
    for rid in eval_order:
        fpath = artifacts_dir / f"failures_{rid}.jsonl"
        if not fpath.exists():
            raise FileNotFoundError(f"missing failures file for evaluated adapter {rid}: {fpath}")
        rows = read_jsonl(fpath)
        if len(rows) != 10:
            raise ValueError(f"{fpath} has {len(rows)} failures; exactly 10 ({rid}) required")
        for i, rec in enumerate(rows):
            for field in FAILURE_REQUIRED:
                if field not in rec:
                    raise ValueError(f"{fpath} line {i + 1} missing field {field}")
            if rec.get("failure_type") not in ("FP_hard", "FP_easy", "FN", "invalid_json"):
                raise ValueError(f"{fpath} line {i + 1} invalid failure_type {rec.get('failure_type')}")
            if "run_id" not in rec:
                rec["run_id"] = rid
            if "run_label" not in rec:
                rec["run_label"] = RUN_LABELS.get(rid, rid)
        failures_by_run[rid] = rows
        failure_counts[rid] = len(rows)
        combined_failures.extend(rows)
    failures_path = artifacts_dir / "failures_10.jsonl"
    atomic_write_text(
        failures_path,
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in combined_failures),
    )

    runs: Dict[str, Dict[str, Any]] = {}
    for rid in eval_order:
        train_data = _load_training_metrics(paths["adapters_dir"], rid)
        if rid != "base" and train_data is None:
            warnings.append(f"training_metrics.json not found for adapter {rid}")
        rec = _build_run_record(rid, evals.get(rid), train_data)
        label = rec["run_label"]
        runs[label] = rec

    # Case studies (5 verified hard negatives where D1/D2 halllucinate and D3 says SEGURO).
    studies, study_warnings = _extract_case_studies(artifacts_dir)
    warnings.extend(study_warnings)
    if len(studies) < 5:
        warnings.append(f"verified hard-negative case studies: {len(studies)}/5")
    is_dry_run = bool(
        any(r.get("dry_run") for r in runs.values())
        or any(evals[rid].get("dry_run") for rid in eval_order)
    )
    case_studies_md = _render_case_studies(studies, is_dry_run=is_dry_run)
    case_studies_path = artifacts_dir / "case_studies_5.md"
    atomic_write_text(case_studies_path, case_studies_md)

    canary_path = artifacts_dir / "canary_outputs.json"
    canary = json.loads(canary_path.read_text(encoding="utf-8")) if canary_path.exists() else None
    if canary is None:
        warnings.append("canary_outputs.json not found")
    e2e_path = artifacts_dir / "e2e_guardrail.json"
    e2e = json.loads(e2e_path.read_text(encoding="utf-8")) if e2e_path.exists() else None
    if e2e is None:
        warnings.append("e2e_guardrail.json not found")

    # Hypotheses H1-H5 operational checks (None when data is unavailable).
    def get_metric(label: str, key: str) -> Optional[float]:
        r = runs.get(label)
        if not r or r.get(key) is None:
            return None
        return float(r[key])

    d1_audit = audit.get("datasets", {}).get("D1", {}) if audit else {}
    d2_audit = audit.get("datasets", {}).get("D2", {}) if audit else {}
    d3_audit = audit.get("datasets", {}).get("D3", {}) if audit else {}
    hygiene_ok = (audit.get("train_val_hygiene", {}) or {}).get("passed")

    def hyp(cond_builder):
        try:
            val = cond_builder()
            return None if val is None else bool(val)
        except Exception:
            return None

    hypothesis_checks = {
        "H1_latent_duplication_and_mode_collapse_D1": hyp(
            lambda: (
                float(d1_audit.get("cosine_gt_0_85_rate", 0.0)) >= 0.30
                and float(d1_audit.get("top3_prefix_pct", 0.0)) > 10.0
                and (
                    get_metric("D1", "output_distinct_2") is not None
                    and get_metric("D2", "output_distinct_2") is not None
                    and (
                        get_metric("D1", "output_distinct_2") <= get_metric("D2", "output_distinct_2") - 0.10
                        or get_metric("D1", "output_distinct_2") < 0.25
                    )
                )
            )
            if runs.get("D1") and runs.get("D2") and d1_audit
            else None
        ),
        "H2_bayesian_false_positive_bias": hyp(
            lambda: (
                get_metric("D1", "fp_hard_rate") >= 0.80
                and get_metric("D2", "fp_hard_rate") >= 0.55
            )
            if runs.get("D1") and runs.get("D2")
            else None
        ),
        "H3_entropy_beats_volume": hyp(
            lambda: (
                float(d2_audit.get("top3_prefix_pct", 999.0)) <= 10.0
                and get_metric("D2", "output_distinct_2") > get_metric("D1", "output_distinct_2") + 0.10
                and get_metric("D2", "json_valid_rate") >= 0.95
            )
            if runs.get("D1") and runs.get("D2") and d2_audit
            else None
        ),
        "H4_hard_negatives_sharpen_boundary": hyp(
            lambda: (
                float(d3_audit.get("top3_prefix_pct", 999.0)) <= 10.0
                and get_metric("D3", "fp_hard_rate") <= get_metric("D2", "fp_hard_rate") - 0.40
                and get_metric("D3", "fp_hard_rate") <= 0.25
                and get_metric("D3", "fp_easy_rate") <= 0.10
                and get_metric("D3", "f1_global") > get_metric("D2", "f1_global") > get_metric("D1", "f1_global")
                and len(studies) >= 5
            )
            if runs.get("D1") and runs.get("D2") and runs.get("D3") and d3_audit
            else None
        ),
        "H5_loss_decoupling_split_hygiene_canary": hyp(
            lambda: (
                bool(hygiene_ok)
                and (runs.get("D3") or {}).get("masking_verification", {}).get("assistant_only_loss") is True
                and get_metric("D1", "train_loss") is not None
                and get_metric("D3", "train_loss") is not None
                and get_metric("D1", "train_loss") <= get_metric("D3", "train_loss")
                and get_metric("D1", "f1_global") < get_metric("D3", "f1_global")
                and bool(e2e and e2e.get("gate_g5_pass"))
                and bool(canary and all(
                    not (rec or {}).get("loop_detected", False)
                    for rec in (canary.get("runs") or {}).values()
                ))
            )
            if runs.get("D1") and runs.get("D3") and audit
            else None
        ),
    }

    master_metrics = {
        "experiment": "EXP-06",
        "stage": "report",
        "generated_at": now_iso(),
        "seed": int(config.get("seed", 42)),
        "git_commit": git_commit(paths["root"]),
        "is_dry_run": bool(is_dry_run),
        "dry_run_note": (
            "DRY-RUN OUTPUT — NOT FINAL SPARK RESULTS (tiny/mock CPU artifacts)"
            if is_dry_run
            else "Real Spark evaluation artifacts"
        ),
        "schema": {
            "units": {
                "rates_and_scores": "fraction 0..1 (json_valid_rate, precision, recall, f1_global, fp_easy_rate, fp_hard_rate, output_distinct_2)",
                "output_top3_prefix_pct": "percent 0..100",
                "audit_pct_fields": "percent 0..100 (negatives_pct, hard_negatives_pct, top3_prefix_pct)",
                "audit_cosine_rate": "fraction 0..1",
            },
            "required_run_fields": [
                "seed",
                "git_commit",
                "train_loss",
                "eval_loss",
                "train_loss_series",
                "eval_loss_series",
                "early_stop_epoch",
                "json_valid_rate",
                "precision",
                "recall",
                "f1_global",
                "fp_easy_rate",
                "fp_hard_rate",
                "output_distinct_2",
                "output_top3_prefix_pct",
                "peak_cuda_gib",
                "peak_rss_gib",
                "wall_time_sec",
            ],
        },
        "sources": {
            "audit_report": str(audit_path) if audit_path.exists() else None,
            "eval_files": {rid: str(artifacts_dir / f"eval_{rid}.json") for rid in eval_order},
            "adapters_dir": str(paths["adapters_dir"]),
            "failures_10": str(failures_path),
            "summary_table": str(artifacts_dir / "summary_table.md"),
            "case_studies": str(case_studies_path),
            "canary_outputs": str(canary_path) if canary_path.exists() else None,
            "e2e_guardrail": str(e2e_path) if e2e_path.exists() else None,
        },
        "runs": runs,
        "missing_canonical_runs": missing_canonical,
        "evaluated_adapters": [RUN_LABELS.get(rid, rid) for rid in eval_order],
        "failures_10": {
            "path": str(failures_path),
            "exactly_10_per_evaluated_adapter": True,
            "per_adapter_counts": {
                RUN_LABELS.get(rid, rid): failure_counts[rid] for rid in eval_order
            },
            "total_lines": len(combined_failures),
        },
        "case_studies_verified_count": len(studies),
        "case_studies_required": 5,
        "case_studies_file": str(case_studies_path),
        "canary_loop_detected_any": (
            any((rec or {}).get("loop_detected", False) for rec in (canary.get("runs") or {}).values())
            if canary
            else None
        ),
        "e2e_g5": {
            "present": e2e is not None,
            "gate_g5_pass": e2e.get("gate_g5_pass") if e2e else None,
            "distinct_token_ratio": e2e.get("distinct_token_ratio") if e2e else None,
            "repetition_loops": e2e.get("repetition_loops") if e2e else None,
            "mode": e2e.get("mode") if e2e else None,
        },
        "hypothesis_checks": hypothesis_checks,
        "warnings": warnings,
    }
    metrics_path = artifacts_dir / "metrics.json"
    atomic_write_json(metrics_path, master_metrics)

    summary_md = _render_summary_table(
        audit=audit,
        runs=runs,
        is_dry_run=is_dry_run,
        warnings=warnings,
    )
    summary_path = artifacts_dir / "summary_table.md"
    atomic_write_text(summary_path, summary_md)

    print(json.dumps({
        "metrics": str(metrics_path),
        "summary_table": str(summary_path),
        "failures_10": str(failures_path),
        "failures_total_lines": len(combined_failures),
        "failures_per_adapter": master_metrics["failures_10"]["per_adapter_counts"],
        "case_studies": str(case_studies_path),
        "case_studies_verified_count": len(studies),
        "is_dry_run": is_dry_run,
        "warnings": warnings,
        "hypothesis_checks": hypothesis_checks,
    }, ensure_ascii=False, indent=2))

    if args.strict:
        if len(studies) < 5 or missing_canonical:
            print("STRICT REPORT CHECK FAILED", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
