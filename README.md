# EXP-06: Calidad de Datos, Hard Negatives y Mode Collapse en Datasets Sintéticos

Protocolo Técnico de Laboratorio e Instrucción Operativa para Delegación a Agentes de IA

## 1. Ficha del Experimento

- **ID del Experimento:** EXP-06

- **Concepto Central:** Demostración empírica de cómo la entropía semántica y la inclusión explícita de ejemplos negativos y hard negatives superan sistemáticamente al volumen bruto en datasets sintéticos. Análisis del origen bayesiano del sesgo de falsos positivos inducido por distribuciones unilaterales (P(fallo) = 1) y detección cuantitativa de colapso de modo (respuestas rígidas, uniformidad léxica y pérdida de flexibilidad sintáctica) en Modelos de Lenguaje Pequeños (SLMs de 3B a 9B parámetros).

- **Hardware Requerido:** 1x GPU con memoria VRAM mayor o igual a 16 GB (NVIDIA RTX 4090, A5000, A100 o nodo DGX Spark). Configuración validada para cuantización 4-bit/8-bit o precisión nativa FP16/BF16 en arquitecturas SLM de 3B a 8B parámetros aplicando LoRA estándar.

## 2. Base Teórica y Preguntas que Responde

### ¿Por qué 5.000 ejemplos sintéticos repetitivos rinden peor en producción que 1.200 ejemplos curados y diversos?

Cuando se recurre a un LLM de frontera con un prompt rudimentario para generar datos de entrenamiento a escala, el generador tiende a muestrear sistemáticamente las regiones de mayor probabilidad de su espacio latente. Esto introduce redundancia estructural masiva, sintaxis uniforme y baja entropía léxica.

Al afinar un SLM (3B-8B) con este volumen monoestilo, el optimizador penaliza cualquier divergencia respecto a la plantilla sintáctica dominante. El modelo no aprende invariantes funcionales ni reglas de razonamiento generalizables; en su lugar, memoriza la superficie léxica de los datos sintéticos. En producción, enfrentado a variaciones naturales de contexto, nombres de variables o estilos de redacción, el modelo colapsa o degrada su capacidad inferencial, presentando un sobreajuste severo hacia la distribución sintética empobrecida.

### ¿Qué ocurre cuando entrenas un auditor o clasificador solo con ejemplos donde sí existe un problema?

Al entrenar un sistema de auditoría exclusivamente con casos positivos (anomalías, fallos o vulnerabilidades), se priva al modelo de evidencia empírica sobre el complemento del espacio de estados. Desde la perspectiva probabilística, el modelo calibra su distribución predictiva a:

P(Fallo \| Entrada) = 1.0

Como consecuencia, el modelo interpreta que su función no consiste en discernir entre presencia y ausencia de anomalías, sino en identificar cuál etiqueta o justificación asignar a un error presuntamente inevitable. Al desplegarlo frente a código limpio o texto canónico, el modelo sufre de alucinación sistemática de defectos: altera la semántica de la entrada para justificar un fallo inexistente y genera falsos positivos críticos en entornos de producción.

### ¿Qué es un Hard Negative y por qué afila la frontera de decisión?

- **Negativo Fácil:** Un caso canónico sin problemas que no comparte elementos léxicos ni similitudes estructurales con las anomalías típicas (por ejemplo, una función matemática trivial en una tarea de detección de vulnerabilidades web).

- **Hard Negative (Negativo Difícil):** Un caso válido y seguro que comparte de forma deliberada el vocabulario, las signaturas, los constructos o las llamadas a APIs que habitualmente coocurren con un fallo real (por ejemplo, el uso de consultas parametrizadas donde la palabra clave o el formato se asemeja superficialmente a una inyección SQL).

Los hard negatives son indispensables para delimitar de manera precisa la frontera de decisión en el espacio de representaciones. Obligan al modelo a descartar la memorización de palabras clave o atajos heurísticos superficiales y a centrar sus gradientes en la semántica estructural y el flujo lógico real.

## 3. Diseño Experimental

El experimento evalúa tres adaptadores LoRA entrenados sobre la misma base y evaluados contra un benchmark congelado de referencia.

### Tarea Experimental

Revisión técnica binaria y estructurada de fragmentos de código fuente (detección de anti-patrones, fallos de seguridad y vulnerabilidades de concurrencia).

Salida esperada del modelo: Formato JSON estrictamente tipado:\
{"estado": "VULNERABLE" \| "SEGURO", "motivo": "string explicativo"}

### Conjunto de Validación Congelado (val_set, 300 casos)

Distribución balanceada e independiente de los datos de entrenamiento:

- **150 Casos con Fallo Real (Positivos):** Vulnerabilidades auténticas con variedad de estilos y técnicas de ofuscación.

- **75 Negativos Fáciles:** Código canónico, modular y seguro, sin proximidad sintáctica a vulnerabilidades comunes.

- **75 Hard Negatives:** Fragmentos seguros y auditados que emplean intencionalmente patrones visual o sintácticamente idénticos a vulnerabilidades comunes (patrones de sanitización manual, validaciones condicionales complejas, punteros protegidos, etc.).

### Datasets de Entrenamiento Comparativos

Todos los datasets se entrenan exactamente sobre el mismo checkpoint base (ej. Llama-3-8B-Instruct o Qwen-2.5-7B) bajo idéntica parametrización de hiperparámetros:

- **D1 — Volumen sintético repetitivo sin negativos:** 4.000 ejemplos generados con prompt de plantilla única fija. 100% casos vulnerables (0% negativos). Alta redundancia superficial.

- **D2 — Curado diverso sin negativos:** 1.200 ejemplos deduplicados semánticamente con alta entropía estructural y de estilo. 100% casos vulnerables (0% negativos).

- **D3 — Curado diverso con balance de negativos y hard negatives:** 1.200 ejemplos en total, distribuidos en:

  - 900 casos vulnerables diversos (75%).

  - 150 negativos fáciles seguros (12.5%).

  - 150 hard negatives seguros (12.5%).

## 4. Especificación para Delegación a Agente de IA


```text
INSTRUCCIÓN OPERATIVA DE LABORATORIO

Actúa como Ingeniero de Datos y Especialista en Machine Learning. Ejecuta de forma autónoma el pipeline completo de evaluación EXP-06 sobre el modelo base especificado conforme a las siguientes etapas rigurosas:

ETAPA 1: AUDITORÍA PREVIA Y DIVERSIDAD DE DATASETS

Antes de entrenar, procesa los datasets D1, D2 y D3 y calcula métricas intrínsecas de datos:

1. Similitud Coseno Interna Promedio: Extrae embeddings semánticos con un modelo denso de referencia y mide el ratio de pares con similitud coseno > 0.85 (tasa de duplicación latente).

2. Entropía y Diversidad Léxica: Mide el ratio de bigramas únicos (Distinct-2) y la desviación estándar de la longitud de los tokens de respuesta.

ETAPA 2: ENTRENAMIENTO ESTANDARIZADO LORA

Entrena 3 adaptadores LoRA independientes (D1, D2, D3) sobre el modelo base fijado con las siguientes directivas inmutables:

\- Parámetros LoRA: r=16, alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"].

\- Optimizador y LR: AdamW, LR = 2e-4 con scheduler de decaimiento coseno.

\- Batch size efectivo: 16 (ajustando gradient accumulation).

\- Early stopping monitorizado por pérdida de validación en val_set (patience = 2 épocas).

ETAPA 3: INFERENCIA Y EVALUACIÓN DETERMINISTA

Ejecuta la inferencia sobre los 300 casos de val_set aplicando estrictamente Temperature = 0.0 (Greedy decoding).

Parsea la salida JSON estructurada y computa de forma desagregada:

\- Precision, Recall y F1-Score global en la clase positiva.

\- Tasa de Falsos Positivos en Negativos Fáciles (FP_facil / Total_facil).

\- Tasa de Falsos Positivos en Hard Negatives (FP_hard / Total_hard).

\- Diversidad Léxica de Salidas (Distinct-2 en el campo 'motivo' de todas las inferencias).

ETAPA 4: ENTREGA DE EVIDENCIA

Genera la tabla comparativa consolidada y presenta 5 casos de estudio documentados donde D1 y D2 hayan clasificado un Hard Negative como 'VULNERABLE' (inventando el argumento) y D3 haya dictaminado 'SEGURO' con justificación correcta.
```

## 5. Plantilla de Resultados

El agente debe completar la siguiente tabla tras la ejecución experimental:

| Dataset | Filas Totales | % Negativos | Similitud Interna (\>0.85) | Recall Positivos (%) | FP Fáciles (%) | FP Hard Negatives (%) | F1 Global | Diversidad Salidas (Distinct-2) |
|----|----|----|----|----|----|----|----|----|
| D1 (4k Repetitivo) | 4.000 | 0.0% |  |  |  |  |  |  |
| D2 (1.2k Curado) | 1.200 | 0.0% |  |  |  |  |  |  |
| D3 (1.2k Balanceado) | 1.200 | 25.0% |  |  |  |  |  |  |

### Casos de Estudio: Falsos Positivos en Hard Negatives (D1 y D2 vs D3)

A continuación, documenta 5 casos de fallo representativos extraídos de la ejecución:

#### Caso de Estudio 1

- **Fragmento Evaluado:** (Insertar código o texto analizado)

- **Etiqueta Real (Ground Truth):** SEGURO

- **Predicción D1:** VULNERABLE — Motivo alucinado:

- **Predicción D2:** VULNERABLE — Motivo alucinado:

- **Predicción D3:** SEGURO — Diagnóstico correcto:

#### Caso de Estudio 2

- **Fragmento Evaluado:** (Insertar código o texto analizado)

- **Etiqueta Real (Ground Truth):** SEGURO

- **Predicción D1:** VULNERABLE — Motivo alucinado:

- **Predicción D2:** VULNERABLE — Motivo alucinado:

- **Predicción D3:** SEGURO — Diagnóstico correcto:

#### Caso de Estudio 3

- **Fragmento Evaluado:** (Insertar código o texto analizado)

- **Etiqueta Real (Ground Truth):** SEGURO

- **Predicción D1:** VULNERABLE — Motivo alucinado:

- **Predicción D2:** VULNERABLE — Motivo alucinado:

- **Predicción D3:** SEGURO — Diagnóstico correcto:

#### Caso de Estudio 4

- **Fragmento Evaluado:** (Insertar código o texto analizado)

- **Etiqueta Real (Ground Truth):** SEGURO

- **Predicción D1:** VULNERABLE — Motivo alucinado:

- **Predicción D2:** VULNERABLE — Motivo alucinado:

- **Predicción D3:** SEGURO — Diagnóstico correcto:

#### Caso de Estudio 5

- **Fragmento Evaluado:** (Insertar código o texto analizado)

- **Etiqueta Real (Ground Truth):** SEGURO

- **Predicción D1:** VULNERABLE — Motivo alucinado:

- **Predicción D2:** VULNERABLE — Motivo alucinado:

- **Predicción D3:** SEGURO — Diagnóstico correcto:

## 6. Checklist de Auditoría Humana y Guía de Lectura

### Trampas Metodológicas Frecuentes del Agente

- **Trampa \#1: Reporte de Accuracy Global sobre un benchmark desbalanceado.** Si el conjunto de validación cuenta con un 90% de casos positivos, un modelo sesgado que prediga ciegamente "VULNERABLE" obtendrá un Accuracy del 90%, ocultando su ineficacia operativa. Debes exigir siempre el reporte desglosado de Falsos Positivos en la partición de Hard Negatives.

- **Trampa \#2: Contaminación o simplificación sintáctica de los Hard Negatives.** El agente puede caer en el error de sintetizar los negativos difíciles de entrenamiento y validación mediante un mismo script o regla simétrica (por ejemplo, agregar siempre el comentario // safe o invertir un operador booleano). Si esto ocurre, el modelo aprenderá el artificio y no el razonamiento subyacente. Los negativos de validación deben ser estructuralmente disjuntos a los de entrenamiento.

- **Trampa \#3: Colapso de Modo enmascarado por Loss baja.** Una función de pérdida muy baja en D1 suele ser síntoma de colapso de modo: el modelo ha memorizado cadenas fijas para los motivos de auditoría. Es obligatorio auditar la métrica Distinct-2 para confirmar riqueza expresiva.

### Dinámicas Esperadas durante el Análisis

- **D1 (4.000 ejemplos sintéticos repetitivos):** Presentará una alta tasa de duplicación latente. En evaluación, exhibirá un Recall alto sobre patrones idénticos a los de entrenamiento, pero la métrica Distinct-2 colapsará a valores mínimos (respuestas idénticas y formateadas como cliché). En la partición de Hard Negatives, la tasa de Falsos Positivos tenderá al 90-100%.

- **D2 (1.200 ejemplos diversos sin negativos):** Mostrará mayor resiliencia sintáctica que D1 y una métrica Distinct-2 superior. Sin embargo, al mantener un sesgo de distribución exclusivo hacia anomalías, mantendrá tasas inaceptablemente altas de Falsos Positivos frente a Hard Negatives (60-80%).

- **D3 (1.200 ejemplos con Hard Negatives balanceados):** Aunque cuenta con un 25% menos de ejemplos de fallos que D2, mostrará una frontera de decisión robusta. La tasa de Falsos Positivos caerá drásticamente en Hard Negatives, preservando un F1 global balanceado y respuestas diferenciadas según el contexto del fallo.

### Mis Conclusiones Personales

Utiliza las siguientes preguntas para trasladar los principios de este experimento a tus propios pipelines de Fine-Tuning y generación sintética:

1.  **Análisis de la distribución de mi dataset actual:** ¿Qué porcentaje real de ejemplos negativos o casos nulos ("sin acción requerida", "consulta no resuelta", "texto correcto") contiene mi conjunto de SFT actual? Si el valor es inferior al 15%, ¿qué atajos heurísticos está asumiendo el modelo?

2.  **Definición de Hard Negatives en mi dominio:** Para mi caso de uso específico (clasificación, extracción estructurada, agentes autónomos), ¿cuáles son los casos límite que superficialmente se parecen a un acierto pero deben descartarse?

3.  **Control de diversidad sintética:** Antes de lanzar un entrenamiento LoRA, ¿estoy midiendo la similitud interna de las respuestas sintéticas mediante métricas de n-gramas o embeddings para evitar el colapso de modo prematuro?

4.  **Validación del benchmark de evaluación:** ¿Mi conjunto de evaluación castiga explícitamente a un modelo que memoriza palabras clave, o mi test set está sesgado hacia las mismas redundancias presentes en el entrenamiento?
