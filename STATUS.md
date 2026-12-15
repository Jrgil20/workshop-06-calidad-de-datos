# STATUS — EXP-06 (`workshop-06-calidad-de-datos`)

Fecha: 2026-12-15. Estado: **pausado en Cold Staging parcial; NO ejecutado en DGX Spark; sin dry-run final.**

## Objetivo
Calidad de datos, hard negatives y mode collapse en datasets sintéticos: D1 (4,000, plantilla fija), D2 (1,200 diverso), D3 (1,200 con 25% negativos/hard-negatives), val_set congelado 300 y evaluaciones de 3 adaptadores canónicos **D1, D2, D3** (sin `D3-MT`).

## Contenido preservado en este repo
- `README.md`, `spark-implementation-plan.md`, `config/exp06_config.yaml`
- `data/seeds/build_seed_pools.py`, `data/seeds/train_seeds.jsonl`, `data/seeds/val_seeds.jsonl`
- `src/exp06_common.py`, `src/exp06_training.py`, `src/exp06_embeddings.py`, `src/01_synthesize_datasets.py`, `src/mock_teacher_server.py`
- Pendientes: scripts 02–06 (auditoría, eval determinística, E2E G5, report builder), fixtures/dry-run CPU, `requirements.lock`, síntesis real en Spark.

## Decisiones pre-aprobadas
- Embeddings `intfloat/multilingual-e5-small` (fallback TF-IDF/char-n-gram si no hay descarga; Spark sin Internet, así que pre-cachear o usar fallback).
- Correr solo adaptadores **D1, D2, D3**; sin `D3-MT`.
- D1 es control negativo (debe fallar Gate G1 ≤10% prefijo top-3); D2/D3 deben pasar G1.

## Hallazgos críticos del entorno (Spark)
- Teacher `gemma-4-26B-A4B-it-Q8_0.gguf` está truncado (394 MB); usar fallback cacheado `~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` en `127.0.0.1:8106` (`-ngl 99 -np 1 -c 16384`). Nunca correr teacher y PyTorch LoRA a la vez.
- Pesos BF16 de Qwen3-4B en `/home/ucab-spark1/models/qwen3-4b-instruct`; Qwen2.5-Coder-1.5B cacheado.
- Spark sin Internet; wheelhouse offline en `~/lab-ia-local/wheelhouse` (sin sentence-transformers; usar transformers AutoModel o TF-IDF fallback).
- No se levantó servidor; puerto 8106 cerrado.

## Próximos pasos
1. Completar scripts 02–06 y dry-run CPU con teacher mock + modelo diminuto (masking `-100`, parser JSON, métricas, failures_10).
2. Pre-cachear e5-small o dejar fallback TF-IDF verificado.
3. Fijar `requirements.lock`; sintetizar datasets en Spark Session 1 (teacher 9B) y auditar antes de entrenar.

## Actualización (cierre Cold Staging)

Cold Staging completado: scripts, datasets auditados, `requirements.lock` y `results/dry_run_report.json` presentes. Dry-run CPU/mock ejecutado; NO hubo ejecución real en Spark. Próximo paso: Hot Burst en `dgx-spark` cuando se retome.
