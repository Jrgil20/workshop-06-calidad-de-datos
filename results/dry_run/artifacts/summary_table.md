# EXP-06 — Resultados Comparativos

Generated at: 2026-12-15T15:12:11Z

> **DRY-RUN OUTPUT — NOT FINAL SPARK RESULTS.** Datos generados con modelo aleatorio diminuto / mock local para validar el pipeline.

| Dataset | Filas Totales | % Negativos | Similitud Interna (>0.85) | Recall Positivos (%) | FP Fáciles (%) | FP Hard Negatives (%) | F1 Global | Diversidad Salidas (Distinct-2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 (4k Repetitivo) | 24 | 0.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 |
| D2 (1.2k Curado) | 24 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 |
| D3 (1.2k Balanceado) | 24 | 25.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 |

## Métricas Adicionales y Gates

| Run | JSON válido (%) | Top-3 prefix (%) | Recall | FP fácil (%) | FP hard (%) | F1 global | Distinct-2 salida | Early stop epoch | Peak CUDA GiB | Peak RSS GiB | Wall time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 | None | 0.000 | 0.500 | 5.74 |
| D1 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 | 1 | 0.000 | 0.539 | 13.62 |
| D2 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 | 1 | 0.000 | 0.549 | 13.42 |
| D3 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.0000 | 0.0000 | 1 | 0.000 | 0.548 | 11.83 |

## Audit Gates (G1 / Split Hygiene)

- `schema_valid`: **True**
- `val_sha256_locked`: **True**
- `category_distribution_ok`: **True**
- `d2_g1_pass`: **True**
- `d3_g1_pass`: **True**
- `d1_expected_g1_failure_observed`: **True**
- `d2_motivo_length_std_pass`: **True**
- `d3_motivo_length_std_pass`: **True**
- `split_hygiene_pass`: **True**
- `overall_pass`: **True**

## Warnings

- verified hard-negative case studies: 0/5
