# Roadmap de Ejecución — EXP-06 — Calidad de Datos, Hard Negatives y Mode Collapse

> **Prioridad sugerida en la serie:** Media-alta  
> **Estado actual:** Cold Staging completado (`results/dry_run_report.json` presente). Pendiente de ejecución real en GPU (DGX Spark) y cierre de portafolio.  
> **Referencias:** [`STATUS.md`](STATUS.md) · [`spark-implementation-plan.md`](spark-implementation-plan.md)

## Checklist para salir de Cold Staging

- [ ] Sintetizar datasets D1/D2/D3 en Spark (Sesión 1 con teacher 9B) y auditar distribución/entropía antes de entrenar.
- [ ] Confirmar `e5-small` pre-cacheado o dejar explícito el fallback TF-IDF verificado.
- [ ] Entrenar y evaluar D1 vs D2 vs D3 midiendo falsos positivos, diversidad léxica y `failures_10` en `results/`.
- [ ] Actualizar `STATUS.md` y `README.md` con resultados empíricos finales.
- [ ] Añadir archivo `LICENSE` en la raíz.
