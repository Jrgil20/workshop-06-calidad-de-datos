#!/usr/bin/env python3
"""EXP-06 Stage 1 audit: G1 prefix, Distinct-2, motivo length variance, cosine duplication,
train/val hygiene (exact + cosine < 0.80), val_set SHA-256 lock and curated copies."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp06_common import (  # noqa: E402
    CATEGORIES,
    atomic_write_json,
    compute_distinct_2,
    distinct_n_stats,
    load_config,
    motivo_length_stats,
    normalize_counts,
    now_iso,
    read_jsonl,
    resolve_paths,
    sha256_file,
    top3_prefix_stats,
    validate_dataset_row,
    write_jsonl,
)
from exp06_embeddings import (  # noqa: E402
    create_embedder,
    cross_cosine_stats,
    pairwise_cosine_upper_stats,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"
TRAIN_DATASETS = ("D1", "D2", "D3")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--max-prefix-pct", type=float, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--embedding-backend", default=None)
    p.add_argument("--allow-embedding-download", action="store_true")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def _load_dataset_file(
    name: str,
    data_dir: Path,
) -> tuple[Path, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return path, rows, validation errors."""
    key = name.lower()
    if name == "val_set":
        candidates = [data_dir / "val_set_frozen.jsonl"]
    else:
        candidates = [
            data_dir / "raw" / f"{key}_raw.jsonl",
            data_dir / "curated" / f"{key}.jsonl",
        ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"no dataset file found for {name}; looked in {[str(c) for c in candidates]}")
    rows = read_jsonl(path)
    all_errors: List[Dict[str, Any]] = []
    for i, row in enumerate(rows):
        errs = validate_dataset_row(row)
        if errs:
            all_errors.append({"index": i, "id": row.get("id"), "errors": errs})
    return path, rows, all_errors


def _dataset_metrics(
    rows: List[Dict[str, Any]],
    *,
    motivo_emb,
    code_motivo_emb,
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    total = len(rows)
    counts = Counter(r["category"] for r in rows)
    category_counts = {c: int(counts.get(c, 0)) for c in CATEGORIES}
    negatives = category_counts["easy_neg"] + category_counts["hard_neg"]
    negatives_pct = 100.0 * negatives / total if total else 0.0
    hard_neg_pct = 100.0 * category_counts["hard_neg"] / total if total else 0.0
    motivos = [r["motivo"] for r in rows]
    cosine_motivo = pairwise_cosine_upper_stats(
        motivo_emb, threshold=float(thresholds["cosine_threshold"])
    )
    cosine_cm = pairwise_cosine_upper_stats(
        code_motivo_emb, threshold=float(thresholds["cosine_threshold"])
    )
    d2 = distinct_n_stats(motivos, 2)
    p3 = top3_prefix_stats(motivos)
    len_stats = motivo_length_stats(
        motivos,
        min_tokens=int(thresholds["motivo_length_min_tokens"]),
        max_tokens=int(thresholds["motivo_length_max_tokens"]),
    )
    g1_pass = p3["pct"] <= float(thresholds["max_prefix_pct"]) + 1e-9
    len_pass = len_stats["std"] >= float(thresholds["motivo_length_std_min"]) - 1e-9
    return {
        "rows": total,
        "category_counts": category_counts,
        "negatives_count": int(negatives),
        "negatives_pct": negatives_pct,
        "hard_negatives_count": int(category_counts["hard_neg"]),
        "hard_negatives_pct": hard_neg_pct,
        "schema_error_count": 0,
        "cosine_gt_0_85_rate": float(cosine_motivo["rate_gt_threshold"]),
        "cosine_gt_0_85_pairs": int(cosine_motivo["pairs_gt_threshold"]),
        "cosine_pairs_total": int(cosine_motivo["pairs_total"]),
        "cosine_mean": float(cosine_motivo["mean_cosine"]),
        "cosine_gt_0_85_rate_code_motivo": float(cosine_cm["rate_gt_threshold"]),
        "cosine_gt_0_85_pairs_code_motivo": int(cosine_cm["pairs_gt_threshold"]),
        "cosine_mean_code_motivo": float(cosine_cm["mean_cosine"]),
        "distinct_2": float(d2["ratio"]),
        "distinct_2_unique": int(d2["unique"]),
        "distinct_2_total": int(d2["total"]),
        "motivo_length_mean": len_stats["mean"],
        "motivo_length_std": len_stats["std"],
        "motivo_length_min": len_stats["min"],
        "motivo_length_max": len_stats["max"],
        "motivo_within_20_120_pct": len_stats["within_range_pct"],
        "top3_prefix_pct": float(p3["pct"]),
        "top3_prefix_count": int(p3["count"]),
        "top3_prefix_total": int(p3["total"]),
        "top3_prefix_most_common": p3["most_common_prefix"],
        "g1_pass": bool(g1_pass),
        "length_std_ge_min": bool(len_pass),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    paths = resolve_paths(
        config,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
    )
    paths["artifacts_dir"].mkdir(parents=True, exist_ok=True)
    paths["curated_dir"].mkdir(parents=True, exist_ok=True)

    audit_cfg = config.get("audit", {})
    thresholds = {
        "cosine_threshold": float(audit_cfg.get("cosine_threshold", 0.85)),
        "max_prefix_pct": float(
            args.max_prefix_pct if args.max_prefix_pct is not None else audit_cfg.get("max_prefix_pct", 10.0)
        ),
        "motivo_length_min_tokens": int(audit_cfg.get("motivo_length_min_tokens", 20)),
        "motivo_length_max_tokens": int(audit_cfg.get("motivo_length_max_tokens", 120)),
        "motivo_length_std_min": float(audit_cfg.get("motivo_length_std_min", 12.0)),
        "train_val_cosine_max": float(audit_cfg.get("train_val_cosine_max", 0.80)),
    }

    dataset_rows: Dict[str, List[Dict[str, Any]]] = {}
    dataset_paths: Dict[str, str] = {}
    failures: List[Dict[str, Any]] = []
    for name in ("D1", "D2", "D3", "val_set"):
        path, rows, errors = _load_dataset_file(name, paths["data_dir"])
        dataset_paths[name] = str(path)
        dataset_rows[name] = rows
        if errors:
            failures.append({"dataset": name, "type": "schema_validation", "count": len(errors), "details": errors[:10]})
        print(f"[audit] loaded {name}: {len(rows)} rows from {path}", flush=True)

    if not dataset_rows["val_set"]:
        raise ValueError("val_set is empty")
    val_sha = sha256_file(paths["val_path"])
    val_lock_info: Dict[str, Any] = {
        "path": str(paths["val_path"]),
        "sha256": val_sha,
        "lock_path": str(paths["val_sha_path"]),
        "lock_present": paths["val_sha_path"].exists(),
        "lock_matches": False,
    }
    if paths["val_sha_path"].exists():
        lock_tokens = paths["val_sha_path"].read_text(encoding="utf-8").split()
        expected_sha = lock_tokens[0] if lock_tokens else None
        val_lock_info["expected_sha256"] = expected_sha
        val_lock_info["lock_matches"] = expected_sha == val_sha
    if not val_lock_info["lock_matches"]:
        failures.append({"dataset": "val_set", "type": "val_sha256_lock", "details": val_lock_info})

    # Create embedding backend once and embed all texts in one call per field so
    # TF-IDF has a shared vocabulary and E5 processes all texts consistently.
    embedder, embed_info = create_embedder(
        config,
        backend=args.embedding_backend,
        allow_download=bool(args.allow_embedding_download),
        device=args.device,
    )
    all_names = ["D1", "D2", "D3", "val_set"]
    offsets: Dict[str, tuple[int, int]] = {}
    motivo_texts: List[str] = []
    cm_texts: List[str] = []
    for name in all_names:
        start_m = len(motivo_texts)
        start_cm = len(cm_texts)
        for row in dataset_rows[name]:
            motivo_texts.append(row["motivo"])
            cm_texts.append(row["code"].rstrip() + "\n" + row["motivo"])
        offsets[name] = (start_m, start_cm, len(dataset_rows[name]))
    motivo_emb_all = embedder.encode(motivo_texts) if motivo_texts else None
    cm_emb_all = embedder.encode(cm_texts) if cm_texts else None

    # Sanity: our boundary bookkeeping indexes both arrays identically.
    metrics_by_name: Dict[str, Dict[str, Any]] = {}
    motivo_slices = {}
    cm_slices = {}
    for name in all_names:
        start_m, start_cm, n = offsets[name]
        motivo_slices[name] = motivo_emb_all[start_m : start_m + n]
        cm_slices[name] = cm_emb_all[start_cm : start_cm + n]
        metrics_by_name[name] = _dataset_metrics(
            dataset_rows[name],
            motivo_emb=motivo_slices[name],
            code_motivo_emb=cm_slices[name],
            thresholds=thresholds,
        )
        metrics_by_name[name]["path"] = dataset_paths[name]

    # Train/val hygiene: exact duplicates on code and example, plus cross cosine < 0.80.
    train_codes = set()
    train_examples = set()
    train_rows: List[Dict[str, Any]] = []
    for name in TRAIN_DATASETS:
        for row in dataset_rows[name]:
            train_rows.append(row)
            train_codes.add(" ".join(row["code"].split()))
            train_examples.add(" ".join((row["code"] + "\n" + row["motivo"]).split()))
    exact_code_overlap = 0
    exact_example_overlap = 0
    for row in dataset_rows["val_set"]:
        if " ".join(row["code"].split()) in train_codes:
            exact_code_overlap += 1
        if " ".join((row["code"] + "\n" + row["motivo"]).split()) in train_examples:
            exact_example_overlap += 1
    train_cm = None
    train_motivo = None
    if train_rows:
        train_cm = __import__("numpy").concatenate([cm_slices[n] for n in TRAIN_DATASETS], axis=0)
        train_motivo = __import__("numpy").concatenate([motivo_slices[n] for n in TRAIN_DATASETS], axis=0)
    else:
        raise ValueError("no training rows found for train/val hygiene")
    cross_cm = cross_cosine_stats(
        train_cm, cm_slices["val_set"], threshold=thresholds["train_val_cosine_max"]
    )
    cross_motivo = cross_cosine_stats(
        train_motivo, motivo_slices["val_set"], threshold=thresholds["train_val_cosine_max"]
    )
    hygiene_pass = (
        exact_code_overlap == 0
        and exact_example_overlap == 0
        and cross_cm["pairs_ge_threshold"] == 0
        and cross_cm["max_cosine"] < thresholds["train_val_cosine_max"]
    )
    train_val_hygiene = {
        "train_rows_total": len(train_rows),
        "val_rows_total": len(dataset_rows["val_set"]),
        "exact_code_overlap_count": int(exact_code_overlap),
        "exact_example_overlap_count": int(exact_example_overlap),
        "cosine_field": "code+motivo",
        "cosine_threshold": thresholds["train_val_cosine_max"],
        "pairs_ge_threshold": int(cross_cm["pairs_ge_threshold"]),
        "pairs_total": int(cross_cm["pairs_total"]),
        "max_cosine": float(cross_cm["max_cosine"]),
        "cosine_motivo_max": float(cross_motivo["max_cosine"]),
        "cosine_motivo_pairs_ge_threshold": int(cross_motivo["pairs_ge_threshold"]),
        "passed": bool(hygiene_pass),
    }

    # Category distribution / schema gates.
    schema_valid = len(failures) == 0 or all(f["type"] != "schema_validation" for f in failures)
    distribution_issues: List[str] = []
    for name in ("D1", "D2"):
        if metrics_by_name[name]["negatives_count"] != 0:
            distribution_issues.append(f"{name} has negatives ({metrics_by_name[name]['negatives_count']})")
    for name in ("D3", "val_set"):
        for cat in CATEGORIES:
            if metrics_by_name[name]["category_counts"].get(cat, 0) <= 0:
                distribution_issues.append(f"{name} missing category {cat}")
    if not dataset_rows["D1"] or not dataset_rows["D2"] or not dataset_rows["D3"]:
        distribution_issues.append("one or more training datasets are empty")

    d1 = metrics_by_name["D1"]
    d2m = metrics_by_name["D2"]
    d3 = metrics_by_name["D3"]
    d1_expected_fail = bool(audit_cfg.get("d1_expected_prefix_fail", True))
    # D1 is an intentional negative control: expected to fail G1 (> max prefix pct).
    d1_expected_failure_observed = (not d1["g1_pass"]) if d1_expected_fail else True
    gates = {
        "schema_valid": bool(schema_valid),
        "val_sha256_locked": bool(val_lock_info["lock_matches"]),
        "category_distribution_ok": len(distribution_issues) == 0,
        "d2_g1_pass": bool(d2m["g1_pass"]),
        "d3_g1_pass": bool(d3["g1_pass"]),
        "d1_expected_g1_failure_observed": bool(d1_expected_failure_observed),
        "d2_motivo_length_std_pass": bool(d2m["length_std_ge_min"]),
        "d3_motivo_length_std_pass": bool(d3["length_std_ge_min"]),
        "split_hygiene_pass": bool(hygiene_pass),
    }
    warnings: List[str] = []
    if d1_expected_fail and not d1_expected_failure_observed:
        warnings.append("D1 unexpectedly passed G1 top-3 prefix <= threshold")
    required_for_overall = [
        "schema_valid",
        "val_sha256_locked",
        "category_distribution_ok",
        "d2_g1_pass",
        "d3_g1_pass",
        "d2_motivo_length_std_pass",
        "d3_motivo_length_std_pass",
        "split_hygiene_pass",
    ]
    overall_pass = all(gates[k] for k in required_for_overall)
    gates["overall_pass"] = bool(overall_pass)

    # Write curated copies for the three training datasets after validation.
    curated_paths: Dict[str, str] = {}
    for name in TRAIN_DATASETS:
        key = name.lower()
        out_path = paths["curated_dir"] / f"{key}.jsonl"
        write_jsonl(out_path, dataset_rows[name])
        curated_paths[name] = str(out_path)

    embed_meta = dict(embed_info)
    embed_meta.update({
        "cosine_threshold": thresholds["cosine_threshold"],
        "train_val_cosine_threshold": thresholds["train_val_cosine_max"],
        "cosine_primary_field": "motivo",
        "cosine_secondary_field": "code+motivo",
    })
    report = {
        "experiment": "EXP-06",
        "stage": "audit",
        "generated_at": now_iso(),
        "seed": int(config.get("seed", 42)),
        "config_path": config.get("_config_path"),
        "embedding": embed_meta,
        "thresholds": thresholds,
        "val_set": {
            "path": str(paths["val_path"]),
            "rows": len(dataset_rows["val_set"]),
            "sha256": val_sha,
            **{k: v for k, v in val_lock_info.items() if k not in ("sha256",)},
        },
        "datasets": metrics_by_name,
        "curated_paths": curated_paths,
        "train_val_hygiene": train_val_hygiene,
        "distribution_issues": distribution_issues,
        "gates": gates,
        "warnings": warnings,
        "failures": failures,
    }
    out_path = paths["artifacts_dir"] / "audit_report.json"
    atomic_write_json(out_path, report)

    summary = {
        "audit_report": str(out_path),
        "embedding_backend": embed_info["backend"],
        "embedding_fallback_used": embed_info["fallback_used"],
        "gates": gates,
        "datasets": {
            k: {
                "rows": metrics_by_name[k]["rows"],
                "cosine_gt_0_85_rate": round(metrics_by_name[k]["cosine_gt_0_85_rate"], 6),
                "distinct_2": round(metrics_by_name[k]["distinct_2"], 6),
                "motivo_length_std": round(metrics_by_name[k]["motivo_length_std"], 3),
                "top3_prefix_pct": round(metrics_by_name[k]["top3_prefix_pct"], 3),
            }
            for k in all_names
        },
        "train_val_hygiene": {
            "exact_code_overlap_count": train_val_hygiene["exact_code_overlap_count"],
            "exact_example_overlap_count": train_val_hygiene["exact_example_overlap_count"],
            "max_cosine": round(train_val_hygiene["max_cosine"], 6),
            "pairs_ge_threshold": train_val_hygiene["pairs_ge_threshold"],
            "passed": train_val_hygiene["passed"],
        },
        "warnings": warnings,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not overall_pass:
        print("AUDIT GATE FAILURE: required gates did not pass", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
