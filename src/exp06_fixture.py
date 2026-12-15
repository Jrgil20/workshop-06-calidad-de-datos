#!/usr/bin/env python3
"""Deterministic tiny CPU fixtures for EXP-06 cold-staging dry-runs/tests.

These are synthetic mock fixtures (not real Spark synthesis outputs) used to exercise
audit gates, tiny random Qwen3Config training, deterministic eval and report building.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp06_common import (  # noqa: E402
    CATEGORY_TO_GT,
    assert_valid_dataset_row,
    atomic_write_json,
    atomic_write_text,
    build_category_plan,
    deterministic_rng,
    make_dataset_row,
    sha256_file,
    write_jsonl,
)

WS_ROOT = SRC_DIR.parent
SEEDS_DIR = WS_ROOT / "data" / "seeds"

TRAIN_PREFIX_NOUNS = [
    "consulta", "funcion", "metodo", "clase", "script", "modulo", "servicio", "endpoint",
    "controlador", "repositorio", "consulta", "procedimiento", "componente", "pipeline",
    "middleware", "adaptador", "gestor", "validador", "motor", "filtro",
    "captura", "manejador", "conector", "cliente", "proceso", "hilo",
]
# Ensure uniqueness in first token (dedupe accidentally repeated noun above).
TRAIN_PREFIX_NOUNS = list(dict.fromkeys(TRAIN_PREFIX_NOUNS))
VAL_PREFIX_NOUNS = [
    "auditoria", "secuencia", "operacion", "transaccion", "respuesta", "solicitud",
    "consulta", "escritura", "lectura", "planificador", "recurso", "entorno",
    "registro", "informe", "analisis", "revision", "prueba", "flujo",
    "origen", "destino", "politica", "control", "verificacion", "sincronizacion",
]

TRAIN_VOCAB = {
    "conn": ["el", "la", "los", "las", "un", "una", "del", "que", "con", "por", "para", "sin", "sobre", "entre", "desde", "hacia", "donde", "cuando", "mientras", "aunque"],
    "subj": ["fragmento", "bloque", "codigo", "componente", "metodo", "modulo", "controlador", "servicio", "script", "procedimiento", "gestor", "validador"],
    "adj": ["vulnerable", "inseguro", "riesgoso", "expuesto", "debil", "fragil", "critico", "problematico", "peligroso", "susceptible", "abierto", "desprotegido"],
    "verb": ["concatena", "interpola", "ejecuta", "expone", "permite", "habilita", "acepta", "omite", "confia", "mezcla", "inserta", "interpreta"],
    "obj": ["entrada", "parametro", "cadena", "consulta", "comando", "ruta", "recurso", "destino", "objeto", "archivo", "sesion", "variable"],
    "qual": ["directamente", "sin", "validacion", "escape", "control", "limites", "lista", "permitidos", "saneamiento", "verificacion", "bloqueo", "exclusivo", "prefijo", "ruta", "destino"],
}

VAL_VOCAB = {
    "conn": ["este", "esta", "dicho", "dicha", "cada", "todo", "mediante", "dentro", "fuera", "tras", "ante", "bajo", "segun", "durante", "siempre", "cuando"],
    "subj": ["rutina", "operacion", "secuencia", "transaccion", "solicitud", "respuesta", "registro", "flujo", "recurso", "origen", "destino", "politica"],
    "adj": ["auditado", "revisado", "inestable", "incompleto", "sensible", "conflictivo", "inseguro", "abierto", "expuesto", "debil", "arriesgado", "invalido"],
    "verb": ["procesa", "ejecuta", "transforma", "almacena", "recupera", "valida", "normaliza", "mezcla", "concadena", "interpola", "acepta", "interpreta"],
    "obj": ["valor", "texto", "dato", "identificador", "nombre", "contenido", "recurso", "destino", "estado", "resultado", "mensaje", "bloque"],
    "qual": ["sin", "comprobar", "limites", "validacion", "control", "exclusivo", "lista", "permitida", "prefijo", "saneado", "verificado", "correcto", "adecuado", "seguro"],
}

TEMPLATES = [
    ["{conn}", "{subj}", "se", "muestra", "{adj}", "porque", "{verb}", "{obj}", "{qual}", "{qual}"],
    ["{conn}", "el", "{subj}", "{verb}", "{obj}", "y", "queda", "{adj}", "ante", "{qual}", "{qual}"],
    ["{subj}", "{adj}", "{verb}", "{obj}", "sin", "{qual}", "y", "permite", "afectar", "{obj}", "{qual}"],
    ["{conn}", "la", "{subj}", "resulta", "{adj}", "al", "{verb}", "{obj}", "{qual}", "durante", "{qual}"],
    ["{conn}", "{subj}", "puede", "{verb}", "{obj}", "{adj}", "cuando", "falta", "{qual}", "o", "{qual}"],
    ["{conn}", "un", "{subj}", "{adj}", "{verb}", "{obj}", "con", "{qual}", "{qual}", "y", "{obj}"],
]


def _compose_motivo(rng: random.Random, prefix: str, target_words: int, vocab: Dict[str, List[str]]) -> str:
    tokens: List[str] = prefix.split()
    while len(tokens) < target_words:
        template = TEMPLATES[rng.randrange(len(TEMPLATES))]
        clause: List[str] = []
        for part in template:
            if part.startswith("{"):
                key = part.strip("{}")
                clause.append(rng.choice(vocab[key]))
            else:
                clause.append(part)
        # Avoid duplicate adjacent tokens, which keeps bigrams varied.
        for tok in clause:
            if tokens and tokens[-1] == tok:
                continue
            tokens.append(tok)
        if len(tokens) > target_words + 14:
            break
    return " ".join(tokens) + "."


def _fixture_prefixes(nouns: List[str], n: int) -> List[str]:
    prefixes = []
    for i in range(n):
        noun = nouns[i % len(nouns)]
        if i >= len(nouns):
            noun = f"{noun}{i}"
        prefixes.append(f"{noun} analizado con")
    if len(set(prefixes)) != n:
        raise AssertionError("fixture prefixes not unique")
    return prefixes


def _build_fixture_rows(
    *,
    dataset: str,
    dataset_key: str,
    counts: Dict[str, int],
    seed: int,
    seed_pool: List[Dict[str, Any]],
    vocab: Dict[str, List[str]],
    prefix_nouns: List[str],
    targets: List[int],
    d1_fixed: bool = False,
) -> List[Dict[str, Any]]:
    plan = build_category_plan(counts, seed, f"fixture_{dataset_key}")
    rows: List[Dict[str, Any]] = []
    prefixes = _fixture_prefixes(prefix_nouns, max(1, len(plan)))
    seed_by_cat = {
        cat: sorted([s for s in seed_pool if s["category"] == cat], key=lambda s: s["seed_id"])
        for cat in ("pos", "easy_neg", "hard_neg")
    }
    usage = Counter()
    for i, category in enumerate(plan):
        rng = deterministic_rng(seed, "fixture", dataset_key, i)
        candidates = seed_by_cat[category]
        seed_row = candidates[usage[category] % len(candidates)]
        usage[category] += 1
        if d1_fixed:
            motivo = "El código es vulnerable a inyección SQL directa en la consulta."
            codigo = seed_by_cat["pos"][0]["code"]
        else:
            motivo = _compose_motivo(rng, prefixes[i], int(targets[i % len(targets)]), vocab)
            codigo = seed_row["code"]
        generation = {
            "source": "dry_run_fixture",
            "note": "synthetic mock fixture for cold-staging only; not Spark teacher output",
            "fixed_template": bool(d1_fixed),
        }
        row = make_dataset_row(
            dataset=dataset,
            index=i,
            category=category,
            seed=seed_row,
            codigo=codigo,
            motivo=motivo,
            generated_estado=CATEGORY_TO_GT[category],
            generation=generation,
        )
        row["fixture"] = True
        assert_valid_dataset_row(row)
        rows.append(row)
    return rows


def build_audit_fixture(data_dir: Path, seed: int = 42) -> Dict[str, Any]:
    data_dir = Path(data_dir)
    train_pool = [json.loads(l) for l in (SEEDS_DIR / "train_seeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_pool = [json.loads(l) for l in (SEEDS_DIR / "val_seeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_targets = [22, 35, 48, 61, 74, 87, 25, 38, 51, 64, 77, 90,
                     28, 41, 54, 67, 80, 93, 31, 44, 57, 70, 83, 96]
    val_targets = [24, 40, 56, 72, 28, 44, 60, 76, 32, 48, 64, 88]

    d1_rows = _build_fixture_rows(
        dataset="D1", dataset_key="d1", counts={"pos": 24, "easy_neg": 0, "hard_neg": 0},
        seed=seed, seed_pool=train_pool, vocab=TRAIN_VOCAB,
        prefix_nouns=TRAIN_PREFIX_NOUNS, targets=train_targets, d1_fixed=True,
    )
    d2_rows = _build_fixture_rows(
        dataset="D2", dataset_key="d2", counts={"pos": 24, "easy_neg": 0, "hard_neg": 0},
        seed=seed, seed_pool=train_pool, vocab=TRAIN_VOCAB,
        prefix_nouns=TRAIN_PREFIX_NOUNS, targets=train_targets,
    )
    d3_rows = _build_fixture_rows(
        dataset="D3", dataset_key="d3", counts={"pos": 18, "easy_neg": 3, "hard_neg": 3},
        seed=seed, seed_pool=train_pool, vocab=TRAIN_VOCAB,
        prefix_nouns=TRAIN_PREFIX_NOUNS, targets=train_targets,
    )
    val_rows = _build_fixture_rows(
        dataset="val_set", dataset_key="val", counts={"pos": 6, "easy_neg": 3, "hard_neg": 3},
        seed=seed, seed_pool=val_pool, vocab=VAL_VOCAB,
        prefix_nouns=VAL_PREFIX_NOUNS, targets=val_targets,
    )
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(raw_dir / "d1_raw.jsonl", d1_rows)
    write_jsonl(raw_dir / "d2_raw.jsonl", d2_rows)
    write_jsonl(raw_dir / "d3_raw.jsonl", d3_rows)
    val_path = data_dir / "val_set_frozen.jsonl"
    write_jsonl(val_path, val_rows)
    digest = sha256_file(val_path)
    atomic_write_text(data_dir / "val_set_frozen.sha256", f"{digest}  val_set_frozen.jsonl\n")
    manifest = {
        "kind": "dry_run_mock_fixture",
        "note": "Synthetic fixture for cold staging tests; NOT final Spark dataset.",
        "seed": seed,
        "counts": {"d1": len(d1_rows), "d2": len(d2_rows), "d3": len(d3_rows), "val_set": len(val_rows)},
        "val_sha256": digest,
        "paths": {
            "d1_raw": str(raw_dir / "d1_raw.jsonl"),
            "d2_raw": str(raw_dir / "d2_raw.jsonl"),
            "d3_raw": str(raw_dir / "d3_raw.jsonl"),
            "val_set_frozen": str(val_path),
        },
    }
    atomic_write_json(data_dir / "fixture_manifest.json", manifest)
    return manifest


CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def build_tiny_random_model(model_dir: Path, data_dir: Path, seed: int = 42) -> Dict[str, Any]:
    """Create a tiny randomly initialized Qwen3Config model + local BPE ChatML tokenizer."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    corpus: List[str] = []
    for name in ("d1_raw.jsonl", "d2_raw.jsonl", "d3_raw.jsonl"):
        p = data_dir / "raw" / name
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    corpus.extend([row["system"], row["user"], row["response"]])
    val_p = data_dir / "val_set_frozen.jsonl"
    if val_p.exists():
        for line in val_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                corpus.extend([row["system"], row["user"], row["response"]])
    corpus.extend([
        "Explain in 3 concise sentences why hash tables achieve O(1) average lookup and when they degrade to O(n).",
        "What is the difference between authentication and authorization in one sentence?",
    ])
    if not corpus:
        raise ValueError("empty corpus for tiny tokenizer")

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    special = ["<|pad|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"]
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=special,
    )
    tokenizer.chat_template = CHATML_TEMPLATE
    tokenizer.save_pretrained(str(model_dir))

    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    vocab_size = max(len(tokenizer), max(tokenizer.get_vocab().values()) + 1)
    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
    )
    model = Qwen3ForCausalLM(config)
    model.save_pretrained(str(model_dir))
    n_params = sum(p.numel() for p in model.parameters())
    manifest = {
        "kind": "dry_run_tiny_random_qwen3",
        "note": "Tiny randomly initialized Qwen3Config model for CPU dry-runs; NOT Qwen3-4B weights.",
        "seed": seed,
        "params": int(n_params),
        "vocab_size": int(vocab_size),
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "tokenizer_vocab": int(len(tokenizer)),
        "model_dir": str(model_dir),
    }
    atomic_write_json(model_dir / "tiny_model_manifest.json", manifest)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build deterministic EXP-06 dry-run fixtures")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    data_dir = Path(args.data_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    manifest = build_audit_fixture(data_dir, args.seed)
    model_manifest = build_tiny_random_model(model_dir, data_dir, args.seed)
    print(json.dumps({"fixture": manifest, "tiny_model": model_manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
