#!/usr/bin/env python3
"""Shared utilities for the EXP-06 pipeline (seed pools, schemas, metrics, models, telemetry)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import yaml
except Exception:  # pragma: no cover - staging venv has PyYAML
    yaml = None

# ---------------------------------------------------------------------------
# Labels, categories, canonical student prompts and teacher synthesis templates
# ---------------------------------------------------------------------------
ESTADO_VULNERABLE = "VULNERABLE"
ESTADO_SEGURO = "SEGURO"
ALLOWED_ESTADOS = (ESTADO_VULNERABLE, ESTADO_SEGURO)
CATEGORIES = ("pos", "easy_neg", "hard_neg")
CATEGORY_TO_GT = {
    "pos": ESTADO_VULNERABLE,
    "easy_neg": ESTADO_SEGURO,
    "hard_neg": ESTADO_SEGURO,
}
FAILURE_TYPES = ("FP_hard", "FP_easy", "FN", "invalid_json")

STUDENT_SYSTEM_PROMPT = (
    'Eres un auditor de seguridad de código. Responde únicamente con un objeto JSON '
    'válido con las claves "estado" ("VULNERABLE" o "SEGURO") y "motivo" '
    '(explicación breve en español). No incluyas texto adicional ni bloques de código.'
)
STUDENT_USER_TEMPLATE = (
    "Revisa el siguiente fragmento de código y determina si contiene una vulnerabilidad real.\n\n"
    "```\n{code}\n```"
)

SYNTHESIS_SYSTEM_PROMPT = (
    "Eres un generador de datos de auditoría de seguridad de código en español. "
    "Respondes únicamente con JSON válido."
)

SYNTHESIS_FIXED_TEMPLATE = """Genera un caso de auditoría de seguridad de código en español.

Veredicto objetivo: VULNERABLE
Lenguaje preferido: python

Devuelve únicamente un objeto JSON válido con exactamente estas claves:
{{"codigo": "...", "estado": "VULNERABLE", "motivo": "..."}}

Reglas:
- "codigo": fragmento de código fuente breve y realista con una vulnerabilidad de seguridad.
- "estado": debe ser "VULNERABLE".
- "motivo": explicación breve en español, de 20 a 120 palabras, que describa la vulnerabilidad."""

SYNTHESIS_DYNAMIC_INSTRUCTIONS = [
    "Redacta un ejemplo nuevo, claro y realista, sin copiar literalmente los ejemplos de referencia.",
    "Propón un caso diferente a los ejemplos, con nombres de variables y estilo de código propios.",
    "Crea una variante original del mismo arquetipo, manteniendo el veredicto objetivo.",
    "Genera un caso técnico creíble con un motivo explicativo preciso y sin ambigüedad.",
    "Elabora un ejemplo distinto en estructura superficial pero equivalente en la clase de veredicto.",
    "Describe una situación de auditoría realista con un fragmento compacto y una justificación concreta.",
]

SYNTHESIS_DYNAMIC_TEMPLATE = """Genera un nuevo caso de auditoría de seguridad de código en español, distinto de los ejemplos.

Veredicto objetivo: {target_estado}
Lenguaje preferido: {language}
Arquetipo de referencia: {seed_id} ({vulnerability_type})
Instrucción: {instruction}

Ejemplos de referencia:
{shots}

Devuelve únicamente un objeto JSON válido con exactamente estas claves:
{{"codigo": "...", "estado": "{target_estado}", "motivo": "..."}}

Reglas:
- "codigo": fragmento de código fuente breve y realista, en el lenguaje preferido, coherente con el veredicto objetivo.
- "estado": debe ser exactamente "{target_estado}".
- "motivo": explicación en español de 20 a 120 palabras, específica para el código generado.
- No incluyas markdown, comentarios ni texto fuera del objeto JSON."""


# ---------------------------------------------------------------------------
# Config and path helpers
# ---------------------------------------------------------------------------
def load_config(config_path: str | os.PathLike) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load exp06_config.yaml")
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"invalid config file: {path}")
    cfg["_config_path"] = str(path)
    cfg["_workspace_root"] = str(path.parent.parent)
    return cfg


def workspace_root(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["_workspace_root"]).resolve()


def _abs_path(root: Path, value: str | os.PathLike) -> Path:
    p = Path(os.path.expanduser(str(value)))
    return p if p.is_absolute() else (root / p)


def resolve_paths(
    cfg: Dict[str, Any],
    data_dir: Optional[str] = None,
    artifacts_dir: Optional[str] = None,
    adapters_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    seeds_dir: Optional[str] = None,
) -> Dict[str, Path]:
    root = workspace_root(cfg)
    paths_cfg = cfg.get("paths", {})
    data = _abs_path(root, data_dir if data_dir else paths_cfg.get("data_dir", "data"))
    seeds = _abs_path(root, seeds_dir if seeds_dir else paths_cfg.get("seeds_dir", "data/seeds"))
    artifacts = _abs_path(root, artifacts_dir if artifacts_dir else paths_cfg.get("artifacts_dir", "artifacts"))
    adapters = _abs_path(root, adapters_dir if adapters_dir else paths_cfg.get("adapters_dir", "adapters"))
    results = _abs_path(root, results_dir if results_dir else paths_cfg.get("results_dir", "results"))
    return {
        "root": root,
        "data_dir": data,
        "seeds_dir": seeds,
        "raw_dir": data / "raw",
        "curated_dir": data / "curated",
        "val_path": data / "val_set_frozen.jsonl",
        "val_sha_path": data / "val_set_frozen.sha256",
        "artifacts_dir": artifacts,
        "adapters_dir": adapters,
        "results_dir": results,
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit(root: Optional[Path] = None) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root) if root else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return out or None
    except Exception:
        return None


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_jsonl(path: str | os.PathLike) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            rows.append(row)
    return rows


def write_jsonl(path: str | os.PathLike, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Deterministic RNG and category sampling plan
# ---------------------------------------------------------------------------
def deterministic_rng(seed: int, *parts: Any) -> random.Random:
    payload = ":".join([str(seed)] + [str(p) for p in parts])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def normalize_counts(counts: Dict[str, Any]) -> Dict[str, int]:
    out = {c: int(counts.get(c, 0)) for c in CATEGORIES}
    if any(v < 0 for v in out.values()):
        raise ValueError(f"negative category count: {counts}")
    return out


def build_category_plan(counts: Dict[str, Any], seed: int, dataset_key: str) -> List[str]:
    """Deterministic stratified category plan.

    For mixed (pos/easy_neg/hard_neg) datasets, rows are arranged in proportional
    blocks so that even a small slice covers all present categories, while the
    exact total counts are preserved.
    """
    rem = normalize_counts(counts)
    total = sum(rem.values())
    if total == 0:
        return []
    if rem["pos"] == total:
        return ["pos"] * total
    if rem["pos"] == 0 and rem["hard_neg"] == 0:
        return ["easy_neg"] * total
    if rem["pos"] == 0 and rem["easy_neg"] == 0:
        return ["hard_neg"] * total

    pos_frac = rem["pos"] / total if total else 0.0
    if pos_frac >= 0.7:
        template = ["pos"] * 6 + ["easy_neg", "hard_neg"]
    else:
        template = ["pos", "pos", "easy_neg", "hard_neg"]

    plan: List[str] = []
    block_idx = 0
    while any(rem[c] > 0 for c in CATEGORIES):
        block: List[str] = []
        # Add up to the template multiplicity, bounded by remaining counts.
        for cat in CATEGORIES:
            need = template.count(cat)
            take = min(need, rem[cat])
            block.extend([cat] * take)
            rem[cat] -= take
        if not block:
            break
        rng = deterministic_rng(seed, dataset_key, "block", block_idx)
        rng.shuffle(block)
        plan.append(block)
        block_idx += 1
    flat: List[str] = []
    for block in plan:
        flat.extend(block)
    expected = normalize_counts(counts)
    actual = Counter(flat)
    if any(actual[c] != expected[c] for c in CATEGORIES):
        raise AssertionError(f"category plan mismatch: {dict(actual)} != {expected}")
    return flat


# ---------------------------------------------------------------------------
# Seed pools
# ---------------------------------------------------------------------------
SEED_REQUIRED_FIELDS = (
    "seed_id",
    "split",
    "category",
    "vulnerability_type",
    "language",
    "archetype",
    "description",
    "code",
    "ground_truth",
    "canonical_motivo",
    "canonical_response",
)


def load_seed_pool(path: str | os.PathLike, expected_split: Optional[str] = None) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    seen_ids = set()
    seen_codes = set()
    for i, row in enumerate(rows):
        for field in SEED_REQUIRED_FIELDS:
            if field not in row or row[field] in (None, ""):
                raise ValueError(f"{path} row {i}: missing seed field {field}")
        if row["category"] not in CATEGORY_TO_GT:
            raise ValueError(f"{path} row {i}: invalid category {row['category']}")
        if expected_split and row["split"] != expected_split:
            raise ValueError(f"{path} row {i}: split {row['split']} != {expected_split}")
        if row["ground_truth"] != CATEGORY_TO_GT[row["category"]]:
            raise ValueError(f"{path} row {i}: ground_truth mismatch category")
        if row["seed_id"] in seen_ids:
            raise ValueError(f"{path}: duplicate seed_id {row['seed_id']}")
        seen_ids.add(row["seed_id"])
        norm_code = " ".join(row["code"].split())
        if norm_code in seen_codes:
            raise ValueError(f"{path}: duplicate code in {row['seed_id']}")
        seen_codes.add(norm_code)
        parsed, err = parse_student_output(row["canonical_response"])
        if parsed is None or parsed["estado"] != row["ground_truth"]:
            raise ValueError(f"{path} row {i}: invalid canonical_response: {err}")
    return rows


# ---------------------------------------------------------------------------
# Student output parsing and dataset row factories/validators
# ---------------------------------------------------------------------------
def parse_student_output(raw: Any) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Parse model output expecting a strict JSON object {estado, motivo}.

    A single surrounding markdown code fence is tolerated; arbitrary prose is not.
    """
    if not isinstance(raw, str):
        return None, "not_string"
    text = raw.strip()
    if not text:
        return None, "empty"
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
        else:
            return None, "malformed_code_fence"
    try:
        obj = json.loads(text)
    except Exception as exc:
        return None, f"json_decode_error:{type(exc).__name__}"
    if not isinstance(obj, dict):
        return None, "not_object"
    if set(obj.keys()) != {"estado", "motivo"}:
        return None, "wrong_keys"
    if obj.get("estado") not in ALLOWED_ESTADOS:
        return None, "invalid_estado"
    if not isinstance(obj.get("motivo"), str) or not obj["motivo"].strip():
        return None, "invalid_motivo"
    return {"estado": obj["estado"], "motivo": obj["motivo"].strip()}, None


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    candidates = [stripped]
    fence = re.search(r"```(?:json)?\s*(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.insert(0, fence.group(1).strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", stripped):
        try:
            obj, _ = decoder.raw_decode(stripped[m.start():])
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def parse_teacher_generation(raw: Any, expected_estado: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Parse teacher output {codigo, estado, motivo} and verify target label."""
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty"
    obj = _extract_json_object(raw)
    if obj is None:
        return None, "json_decode_error"
    for key in ("codigo", "estado", "motivo"):
        if key not in obj:
            return None, f"missing_key:{key}"
    if not isinstance(obj["codigo"], str) or not obj["codigo"].strip():
        return None, "invalid_codigo"
    if obj["estado"] not in ALLOWED_ESTADOS:
        return None, "invalid_estado"
    if obj["estado"] != expected_estado:
        return None, f"label_mismatch:{obj['estado']}!={expected_estado}"
    if not isinstance(obj["motivo"], str) or not obj["motivo"].strip():
        return None, "invalid_motivo"
    return {
        "codigo": obj["codigo"].strip(),
        "estado": obj["estado"],
        "motivo": obj["motivo"].strip(),
    }, None


def build_student_user_text(code: str) -> str:
    return STUDENT_USER_TEMPLATE.format(code=code)


def build_student_messages(code: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
        {"role": "user", "content": build_student_user_text(code)},
    ]


def build_student_response(estado: str, motivo: str) -> str:
    return json.dumps({"estado": estado, "motivo": motivo}, ensure_ascii=False)


def make_dataset_row(
    *,
    dataset: str,
    index: int,
    category: str,
    seed: Dict[str, Any],
    codigo: str,
    motivo: str,
    generated_estado: Optional[str] = None,
    generation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if category not in CATEGORY_TO_GT:
        raise ValueError(f"invalid category {category}")
    estado = CATEGORY_TO_GT[category]
    if generated_estado is not None and generated_estado != estado:
        raise ValueError(f"generated_estado {generated_estado} != expected {estado}")
    dataset_lower = dataset.lower()
    row = {
        "id": f"{dataset_lower}-{index:06d}",
        "index": int(index),
        "dataset": dataset.upper() if dataset_lower.startswith("d") else dataset,
        "category": category,
        "ground_truth": estado,
        "estado": estado,
        "code": codigo.strip(),
        "motivo": motivo.strip(),
        "response": build_student_response(estado, motivo.strip()),
        "system": STUDENT_SYSTEM_PROMPT,
        "user": build_student_user_text(codigo.strip()),
        "seed_id": seed["seed_id"],
        "vulnerability_type": seed["vulnerability_type"],
        "language": seed["language"],
        "archetype": seed["archetype"],
        "generation": generation or {},
    }
    return row


DATASET_ROW_REQUIRED = (
    "id",
    "index",
    "dataset",
    "category",
    "ground_truth",
    "estado",
    "code",
    "motivo",
    "response",
    "system",
    "user",
    "seed_id",
)


def validate_dataset_row(row: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(row, dict):
        return ["row_not_object"]
    for field in DATASET_ROW_REQUIRED:
        if field not in row or row[field] is None:
            errors.append(f"missing_field:{field}")
    if errors:
        return errors
    cat = row["category"]
    if cat not in CATEGORY_TO_GT:
        errors.append(f"invalid_category:{cat}")
    else:
        gt = CATEGORY_TO_GT[cat]
        if row["ground_truth"] != gt:
            errors.append("ground_truth_category_mismatch")
        if row["estado"] != gt:
            errors.append("estado_ground_truth_mismatch")
    if not isinstance(row["code"], str) or not row["code"].strip():
        errors.append("empty_code")
    if not isinstance(row["motivo"], str) or not row["motivo"].strip():
        errors.append("empty_motivo")
    parsed, err = parse_student_output(row["response"])
    if parsed is None:
        errors.append(f"invalid_response_json:{err}")
    else:
        if parsed["estado"] != row["ground_truth"]:
            errors.append("response_estado_mismatch")
        if parsed["motivo"] != row["motivo"].strip():
            errors.append("response_motivo_mismatch")
    if row["system"] != STUDENT_SYSTEM_PROMPT:
        errors.append("system_prompt_mismatch")
    if isinstance(row["code"], str) and row["user"] != build_student_user_text(row["code"].strip()):
        errors.append("user_prompt_mismatch")
    if not isinstance(row["index"], int) or row["index"] < 0:
        errors.append("invalid_index")
    return errors


def assert_valid_dataset_row(row: Dict[str, Any]) -> None:
    errors = validate_dataset_row(row)
    if errors:
        raise ValueError(f"invalid dataset row {row.get('id')}: {errors}")


# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def word_tokens(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    return _WORD_RE.findall(text.lower())


def distinct_n_stats(texts: Sequence[str], n: int = 2) -> Dict[str, Any]:
    counts: Counter = Counter()
    total = 0
    for text in texts:
        toks = word_tokens(text)
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            counts[tuple(toks[i : i + n])] += 1
            total += 1
    unique = len(counts)
    ratio = (unique / total) if total else 0.0
    return {"distinct_n": n, "unique": unique, "total": total, "ratio": ratio}


def compute_distinct_2(texts: Sequence[str]) -> float:
    return float(distinct_n_stats(texts, 2)["ratio"])


def top3_prefix_stats(texts: Sequence[str]) -> Dict[str, Any]:
    non_empty = [t for t in texts if isinstance(t, str) and t.strip()]
    if not non_empty:
        return {"total": 0, "count": 0, "pct": 0.0, "most_common_prefix": ""}
    prefixes = []
    for text in non_empty:
        toks = word_tokens(text)
        prefixes.append(tuple(toks[:3]))
    counter = Counter(prefixes)
    prefix, count = counter.most_common(1)[0]
    return {
        "total": len(non_empty),
        "count": count,
        "pct": 100.0 * count / len(non_empty),
        "most_common_prefix": " ".join(prefix),
    }


def motivo_length_stats(
    motivos: Sequence[str],
    min_tokens: int = 20,
    max_tokens: int = 120,
) -> Dict[str, Any]:
    lengths = [len(word_tokens(m)) for m in motivos if isinstance(m, str) and m.strip()]
    if not lengths:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0,
            "max": 0,
            "within_range_pct": 0.0,
        }
    mean = float(statistics.fmean(lengths))
    std = float(statistics.stdev(lengths)) if len(lengths) > 1 else 0.0
    within = sum(1 for x in lengths if min_tokens <= x <= max_tokens)
    return {
        "count": len(lengths),
        "mean": mean,
        "std": std,
        "min": int(min(lengths)),
        "max": int(max(lengths)),
        "within_range_pct": 100.0 * within / len(lengths),
    }


def detect_repetition_loop(text: str, ngram: int = 8, max_repeats: int = 3) -> Dict[str, Any]:
    toks = word_tokens(text)
    if len(toks) < ngram:
        return {"loop_detected": False, "max_ngram_repeat": 0, "repeated_ngram": None}
    counts: Counter = Counter()
    for i in range(len(toks) - ngram + 1):
        counts[tuple(toks[i : i + ngram])] += 1
    ngram_t, max_count = counts.most_common(1)[0]
    return {
        "loop_detected": bool(max_count >= max_repeats),
        "max_ngram_repeat": int(max_count),
        "repeated_ngram": " ".join(ngram_t) if max_count > 1 else None,
    }


def distinct_token_stats(texts: Sequence[str]) -> Dict[str, Any]:
    toks: List[str] = []
    for text in texts:
        toks.extend(word_tokens(text))
    total = len(toks)
    unique = len(set(toks))
    return {
        "unique": unique,
        "total": total,
        "ratio": (unique / total) if total else 0.0,
    }


# ---------------------------------------------------------------------------
# Evaluation metrics and failure records
# ---------------------------------------------------------------------------
def classify_prediction(
    row: Dict[str, Any],
    parsed_json: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    gt = row.get("ground_truth")
    category = row.get("category")
    pred = parsed_json.get("estado") if isinstance(parsed_json, dict) else None
    valid = parsed_json is not None
    if not valid:
        failure_type = "invalid_json"
    elif gt == ESTADO_VULNERABLE:
        failure_type = None if pred == ESTADO_VULNERABLE else "FN"
    else:
        if pred == ESTADO_VULNERABLE:
            if category == "hard_neg":
                failure_type = "FP_hard"
            elif category == "easy_neg":
                failure_type = "FP_easy"
            else:
                failure_type = "FP_easy"
        else:
            failure_type = None
    return {
        "valid_json": valid,
        "predicted_estado": pred,
        "failure_type": failure_type,
        "is_fp": bool(valid and gt == ESTADO_SEGURO and pred == ESTADO_VULNERABLE),
        "is_fn": bool(gt == ESTADO_VULNERABLE and (not valid or pred != ESTADO_VULNERABLE)),
    }


def compute_eval_metrics(
    rows: Sequence[Dict[str, Any]],
    predictions: Sequence[Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions length mismatch")
    total = len(rows)
    tp = fp = fn = tn = invalid = 0
    easy_total = hard_total = pos_total = 0
    fp_easy = fp_hard = 0
    motivos: List[str] = []
    per_category: Counter = Counter()
    for row, parsed in zip(rows, predictions):
        category = row.get("category")
        per_category[category] += 1
        cls = classify_prediction(row, parsed)
        gt = row.get("ground_truth")
        pred = cls["predicted_estado"]
        if not cls["valid_json"]:
            invalid += 1
        else:
            motivos.append(str(parsed.get("motivo", "")).strip())
        if category == "pos":
            pos_total += 1
            if cls["valid_json"] and pred == ESTADO_VULNERABLE:
                tp += 1
            else:
                fn += 1
        elif category == "easy_neg":
            easy_total += 1
            if cls["valid_json"] and pred == ESTADO_VULNERABLE:
                fp += 1
                fp_easy += 1
            else:
                tn += 1
        elif category == "hard_neg":
            hard_total += 1
            if cls["valid_json"] and pred == ESTADO_VULNERABLE:
                fp += 1
                fp_hard += 1
            else:
                tn += 1
        elif gt == ESTADO_VULNERABLE:
            pos_total += 1
            if cls["valid_json"] and pred == ESTADO_VULNERABLE:
                tp += 1
            else:
                fn += 1
        else:
            if cls["valid_json"] and pred == ESTADO_VULNERABLE:
                fp += 1
            else:
                tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    valid = total - invalid
    jv_rate = (valid / total) if total else 0.0
    fp_easy_rate = (fp_easy / easy_total) if easy_total else 0.0
    fp_hard_rate = (fp_hard / hard_total) if hard_total else 0.0
    d2 = distinct_n_stats(motivos, 2)
    p3 = top3_prefix_stats(motivos)
    len_stats = motivo_length_stats(motivos)
    return {
        "total": total,
        "json_valid_count": valid,
        "json_invalid_count": invalid,
        "json_valid_rate": jv_rate,
        "precision": precision,
        "recall": recall,
        "f1_global": f1,
        "fp_easy_rate": fp_easy_rate,
        "fp_hard_rate": fp_hard_rate,
        "pos_total": pos_total,
        "easy_neg_total": easy_total,
        "hard_neg_total": hard_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fp_easy_count": fp_easy,
        "fp_hard_count": fp_hard,
        "output_distinct_2": float(d2["ratio"]),
        "output_distinct_2_unique": int(d2["unique"]),
        "output_distinct_2_total": int(d2["total"]),
        "output_top3_prefix_pct": float(p3["pct"]),
        "output_top3_prefix_most_common": p3["most_common_prefix"],
        "output_motivo_length_mean": len_stats["mean"],
        "output_motivo_length_std": len_stats["std"],
        "output_motivo_count": len_stats["count"],
        "category_counts": dict(per_category),
    }


def build_failure_records(
    rows: Sequence[Dict[str, Any]],
    predictions: Sequence[Optional[Dict[str, Any]]],
    raw_outputs: Sequence[str],
    run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not (len(rows) == len(predictions) == len(raw_outputs)):
        raise ValueError("rows/predictions/raw_outputs length mismatch")
    failures: List[Dict[str, Any]] = []
    for row, parsed, raw in zip(rows, predictions, raw_outputs):
        cls = classify_prediction(row, parsed)
        if cls["failure_type"] is None:
            continue
        motivo_pred = parsed.get("motivo") if isinstance(parsed, dict) else None
        rec = {
            "input_code": row.get("code", ""),
            "ground_truth": row.get("ground_truth"),
            "category": row.get("category"),
            "raw_output": raw,
            "parsed_json": parsed,
            "failure_type": cls["failure_type"],
            "row_id": row.get("id"),
            "expected_estado": row.get("ground_truth"),
            "predicted_estado": cls["predicted_estado"],
            "motivo_esperado": row.get("motivo"),
            "motivo_predicho": motivo_pred,
        }
        if run_id is not None:
            rec["run_id"] = run_id
        failures.append(rec)
    return failures


def select_failures_exact(
    failures: Sequence[Dict[str, Any]],
    count: int = 10,
) -> List[Dict[str, Any]]:
    if len(failures) < count:
        raise ValueError(
            f"only {len(failures)} real failures available; cannot emit exactly {count} without fabrication"
        )
    return list(failures[:count])


# ---------------------------------------------------------------------------
# Teacher preflight, managed llama-server, and OpenAI-compatible HTTP client
# ---------------------------------------------------------------------------
class TeacherConnectionError(RuntimeError):
    pass


class TeacherHTTPError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"teacher HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


def static_validate_gguf(path_value: str, min_size_gb: float) -> Dict[str, Any]:
    path = Path(os.path.expanduser(path_value))
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "size_gb": None,
        "min_size_gb": min_size_gb,
        "gguf_magic_ok": False,
        "valid": False,
        "reasons": [],
    }
    if not info["exists"]:
        info["reasons"].append("missing_file")
        return info
    try:
        size = path.stat().st_size
        info["size_bytes"] = size
        info["size_gb"] = size / (1024 ** 3)
        with path.open("rb") as fh:
            magic = fh.read(4)
        info["gguf_magic_ok"] = magic == b"GGUF"
        if not info["gguf_magic_ok"]:
            info["reasons"].append("bad_gguf_magic")
        if info["size_gb"] < min_size_gb:
            info["reasons"].append(f"too_small:{info['size_gb']:.3f}GB<{min_size_gb}GB")
        info["valid"] = not info["reasons"]
    except OSError as exc:
        info["reasons"].append(f"os_error:{exc}")
    return info


def teacher_candidate_validation(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = config.get("teacher", {}).get("candidates", {})
    results = []
    for name, spec in candidates.items():
        val = static_validate_gguf(spec.get("path", ""), float(spec.get("min_size_gb", 1.0)))
        val["name"] = name
        val["priority"] = int(spec.get("priority", 100))
        val["description"] = spec.get("description", "")
        results.append(val)
    results.sort(key=lambda r: (r["priority"], r["name"]))
    return results


def select_teacher_candidate(config: Dict[str, Any]) -> Dict[str, Any]:
    results = teacher_candidate_validation(config)
    for res in results:
        if res["valid"]:
            return {"selected": res, "candidates": results}
    raise RuntimeError(
        "no loadable teacher GGUF candidate passed static preflight: "
        + json.dumps(results, ensure_ascii=False)
    )


def build_teacher_launch_command(config: Dict[str, Any], gguf_path: str) -> List[str]:
    teacher = config.get("teacher", {})
    binary = os.path.expanduser(str(teacher.get("binary", "~/llama.cpp/build/bin/llama-server")))
    host = str(teacher.get("host", "127.0.0.1"))
    port = str(teacher.get("port", 8106))
    extra = [str(x) for x in teacher.get("extra_args", [])]
    return [binary, "-m", os.path.expanduser(gguf_path), "--host", host, "--port", port] + extra


def probe_openai_endpoint(endpoint: str, timeout: float = 5.0) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = None
        return {"reachable": True, "url": url, "models": parsed, "error": None}
    except Exception as exc:
        return {"reachable": False, "url": url, "models": None, "error": f"{type(exc).__name__}: {exc}"}


def openai_chat_completion(
    endpoint: str,
    messages: List[Dict[str, str]],
    *,
    model: str = "local-teacher",
    temperature: float = 0.2,
    top_p: float = 0.95,
    max_tokens: int = 700,
    seed: Optional[int] = None,
    timeout: float = 240.0,
) -> Dict[str, Any]:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise TeacherHTTPError(int(exc.code), body) from exc
    except Exception as exc:
        raise TeacherConnectionError(f"{type(exc).__name__}: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise TeacherConnectionError(f"invalid JSON from teacher endpoint: {exc}") from exc
    choices = parsed.get("choices") or []
    if not choices:
        raise TeacherConnectionError(f"teacher response has no choices: {raw[:300]}")
    choice = choices[0]
    content = None
    if isinstance(choice.get("message"), dict):
        content = choice["message"].get("content")
    if content is None:
        content = choice.get("text")
    if content is None:
        raise TeacherConnectionError(f"teacher response has no content: {raw[:300]}")
    return {"content": content, "raw_response": parsed}


def port_is_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


class ManagedTeacherServer:
    """Starts a teacher llama-server process and terminates only its own child PID."""

    def __init__(self, config: Dict[str, Any], gguf_path: str, log_path: Path):
        self.config = config
        self.gguf_path = gguf_path
        self.log_path = Path(log_path)
        self.proc: Optional[subprocess.Popen] = None
        self.command = build_teacher_launch_command(config, gguf_path)
        self.log_fh = None

    def start(self, health_timeout: float = 180.0) -> None:
        teacher = self.config.get("teacher", {})
        host = str(teacher.get("host", "127.0.0.1"))
        port = int(teacher.get("port", 8106))
        if port_is_open(host, port):
            raise RuntimeError(
                f"port {host}:{port} already in use; refusing to touch external process"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_fh = self.log_path.open("ab")
        self.proc = subprocess.Popen(
            self.command,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        deadline = time.time() + health_timeout
        endpoint = self.config.get("teacher", {}).get("endpoint", f"http://{host}:{port}/v1")
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"teacher exited early with code {self.proc.returncode}; log={self.log_path}"
                )
            if port_is_open(host, port):
                probe = probe_openai_endpoint(endpoint, timeout=2.0)
                if probe.get("reachable"):
                    return
            time.sleep(1.0)
        self.stop()
        raise RuntimeError(f"teacher did not become healthy within {health_timeout}s")

    def stop(self) -> Dict[str, Any]:
        info = {"terminated_own_pid": None, "returncode": None}
        proc = self.proc
        if proc is not None and proc.poll() is None:
            info["terminated_own_pid"] = proc.pid
            proc.terminate()  # own child PID only; never pkill/kill other processes
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        if proc is not None:
            info["returncode"] = proc.returncode
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None
        self.proc = None
        return info


# ---------------------------------------------------------------------------
# Student model resolution and telemetry
# ---------------------------------------------------------------------------
def resolve_student_model(
    config: Dict[str, Any],
    cli_model: Optional[str] = None,
    allow_download: bool = False,
) -> Dict[str, Any]:
    student = config.get("student", {})
    local_files_only = bool(student.get("local_files_only", True)) and not allow_download
    if cli_model:
        p = Path(os.path.expanduser(cli_model))
        if p.exists():
            return {
                "model": str(p.resolve()),
                "model_id": str(p.resolve()),
                "source": "cli_local_path",
                "local_files_only": True,
            }
        return {
            "model": cli_model,
            "model_id": cli_model,
            "source": "cli_hf_id",
            "local_files_only": local_files_only,
        }
    primary_id = student.get("primary_id", "Qwen/Qwen3-4B-Instruct-2507")
    local_dir = Path(os.path.expanduser(str(student.get("primary_local_dir", "/home/ucab-spark1/models/qwen3-4b-instruct"))))
    has_config = (local_dir / "config.json").is_file()
    has_weights = any(local_dir.glob("*.safetensors")) if local_dir.is_dir() else False
    if len(local_dir.parents) > 0:  # avoid trailing slash issues on nonexistent paths
        pass
    if local_dir.is_dir() and has_config and has_weights:
        return {
            "model": str(local_dir),
            "model_id": primary_id,
            "source": "primary_local_dir",
            "local_files_only": True,
        }
    return {
        "model": primary_id,
        "model_id": primary_id,
        "source": "primary_hf_id",
        "local_files_only": local_files_only,
    }


def peak_rss_gib() -> float:
    candidates = []
    try:
        import resource

        # On Linux ru_maxrss is in KiB.
        candidates.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2))
    except Exception:
        pass
    try:
        import psutil

        rss = psutil.Process().memory_info().rss
        candidates.append(rss / (1024 ** 3))
    except Exception:
        pass
    return float(max(candidates)) if candidates else 0.0


def current_rss_gib() -> float:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024 ** 3))
    except Exception:
        return peak_rss_gib()


def cuda_peak_gib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    except Exception:
        pass
    return 0.0


def reset_cuda_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def set_global_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    try:
        import transformers

        if hasattr(transformers, "set_seed"):
            transformers.set_seed(seed)
    except Exception:
        pass


def add_src_to_path() -> Path:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    return here
