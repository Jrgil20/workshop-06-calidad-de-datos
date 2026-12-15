# EXP-06 — DGX Spark Implementation Plan

**Experiment:** EXP-06 — Data Quality, Hard Negatives, and Mode Collapse in Synthetic Datasets  
**Target Host:** `dgx-spark` (`spark-0fbc`, NVIDIA GB10, 121 GiB unified RAM, CUDA 13.0, `aarch64`)  
**Assigned Port:** `127.0.0.1:8106` (only if local `llama-server` teacher/eval is launched; ports `8080`, `8084`, `8085`, `8086`, `8090` are strictly off-limits)  
**Workspace Root:** `~/lab-ia-local/exp-06/`

---

## 1. Summary & Feasibility Verdict

| Field | Value |
| :--- | :--- |
| **Feasibility Verdict** | **FEASIBLE (with model & session adjustments)** |
| **Measured Available RAM** | `67 GiB` (`53 GiB` currently used by shared tenant `lora_venv`) |
| **Safe Working Ceiling** | **`<= 60 GiB`** peak unified memory (target `<= 35 GiB` with sequential stages) |
| **Student Checkpoint** | `Qwen/Qwen3-4B-Instruct-2507` (already cached in `~/.cache/huggingface/hub/`; BF16 LoRA peak `~15 GiB`) |
| **Optional Fast Fallback** | `Qwen/Qwen2.5-Coder-1.5B-Instruct` (already cached; BF16 LoRA peak `~8 GiB`) |
| **Local Teacher (Optional)** | `~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf` (`~32 GiB` via `llama-server` on `127.0.0.1:8106`) or `~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` (`~9 GiB`) |
| **Peak Memory Envelope** | `~32 GiB` during isolated teacher synthesis; `~15 GiB` during BF16 LoRA training (`<= 60 GiB` ceiling respected at all stages) |
| **Runtime Environment** | Native `python3 -m venv` at `~/lab-ia-local/exp-06/.venv` + `~/llama.cpp/build/bin/` (Docker unavailable due to `docker.sock` permissions) |
| **Session Budget** | **2-stage split recommended:** Session 1 (Data Synthesis & Audit: `~1.5–2.5 h`) + Session 2 (Train 3 LoRAs + Eval + Canary: `~1.2–1.5 h`) |

**Key Feasibility Condition:** Never run the local teacher `llama-server` (`~32 GiB`) concurrently with PyTorch training (`~15 GiB`) or embedding extraction. Execute synthesis, audit, training, and evaluation strictly sequentially so total tenant + EXP-06 memory never approaches the `67 GiB` ceiling.

---

## 2. Scale Adjustments vs. Spec

| Dimension | Original Spec (`README.md`) | Spark Plan Adjustment | Technical Rationale |
| :--- | :--- | :--- | :--- |
| **Base Student Model** | `Llama-3-8B-Instruct` or `Qwen-2.5-7B` (3B–8B SLM) | **`Qwen/Qwen3-4B-Instruct-2507`** (primary); `Qwen/Qwen2.5-Coder-1.5B-Instruct` (fast fallback) | Already cached in `~/.cache/huggingface/hub/` (zero download wait); fits within the 3B–8B SLM regime; BF16 LoRA peaks at `~15 GiB` vs. `~24–28 GiB` for 8B, maximizing headroom on a shared host. |
| **Synthetic Teacher** | Unspecified frontier LLM | Local cached **`gemma-4-26B-A4B-it-Q8_0.gguf`** (MoE 26B/4B active) via `llama-server` (`127.0.0.1:8106`), or **`Qwen3.5-9B-Q4_K_M.gguf`** for lower RAM | Cross-family teacher (Gemma -> Qwen) avoids same-tokenizer lexical leakage; MoE 4B active maintains fast decode on GB10 (`273 GB/s` bandwidth). |
| **Dataset Sizes** | `D1=4,000` (0% neg), `D2=1,200` (0% neg), `D3=1,200` (75% pos / 12.5% easy / 12.5% hard), `val_set=300` (150/75/75) | **Preserved verbatim** for canonical runs; add optional `--smoke` scale (`D1=200`, `D2=60`, `D3=60`, `val=30`) for CPU/GPU dry-run | Exact counts are required to prove that 1,200 curated rows beat 4,000 repetitive rows. Splitting synthesis from training keeps the Spark Hot Burst under 2 hours. |
| **LoRA Hyperparameters** | `r=16`, `alpha=32`, all-linear (`q,k,v,o,gate,up,down`), AdamW, `LR=2e-4`, cosine, eff. batch `16`, patience `2` | **Preserved verbatim** + `warmup_steps=15`, `max_epochs=3`, `bf16=True`, `gradient_checkpointing=True`, **assistant-only loss masking (`labels=-100`)** | Complies with **Gate G3** (`alpha/r = 2.0 <= 2.0`, `lr=2e-4`, `warmup=15`, `epochs <= 3`) and Master Guide §5 (loss masking). |
| **Guardrail G1 (Entropy)** | Distinct-2 + cosine `> 0.85` rate | Add **`top-3-word prefix <= 10.0%`** automated gate on `motivo` | **D1 is an intentional negative control** (expected to fail G1, demonstrating *disco rayado*). **D2 and D3 must pass G1 (`<= 10.0%`)** before training starts. |
| **Guardrail G2 (Pacing / Multi-turn)** | Single-turn JSON audit (`{"estado": ..., "motivo": ...}`) | Enforce **`motivo` length variance** (20–120 tokens, std-dev `>= 12` tokens) in D2/D3 + optional **D3-MT ablation** (35% multi-turn follow-up audit) | Preserves the spec's strict JSON schema for D1/D2/D3 while honoring G2's anti-monologue principle; D3-MT is optional if time allows. |
| **Guardrail G4 (Context Sizing)** | Not specified | Enforce **`-np 1 -c 16384`** on any `llama-server` instance (`127.0.0.1:8106`) | Guarantees `16,384 >= 8,192` tokens/slot, preventing silent KV-cache truncation during teacher synthesis or GGUF evaluation. |
| **Guardrail G5 (E2E & Canary)** | 5 Hard-Negative case studies | Combine **5 Hard-Negative case studies** + **10 real failures** (Master Guide) + **fixed canary prompt** + **5-turn E2E chat check** on D3 | Verifies that fine-tuning did not induce base-model amnesia or repetition loops outside the JSON task. |
| **Dense Embedding Audit** | Reference dense encoder (cosine `> 0.85`) | `BAAI/bge-small-en-v1.5` (or `intfloat/multilingual-e5-small` for Spanish `motivo` text; `~0.5 GiB` RAM) | Lightweight, fast on CPU/GPU, accurately measures Spanish semantic duplication in `motivo` and code+motivo pairs. |

---

## 3. Environment Setup

- **Isolation:** Dedicated `venv` at `~/lab-ia-local/exp-06/.venv`. Never touch `~/lora_venv` or system Python.
- **CUDA Toolkit:** Prepend `/usr/local/cuda-13.0/bin` to `PATH` only if compiling extensions (`LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64`).
- **PyTorch Wheel:** Install `aarch64` CUDA-enabled PyTorch (`cu128` / `cu130` index compatible with Driver `580.173.02` & GB10).
- **Determinism:** Pin `SEED=42` globally across `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `transformers.set_seed(42)`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Reproducibility Lock:** Freeze exact versions into `~/lab-ia-local/exp-06/requirements.lock` immediately after verification.

### Core Package Set (Pinned at Install Time)

| Package | Role | Notes |
| :--- | :--- | :--- |
| `torch` (CUDA `aarch64`) | Training & greedy inference | Verify `torch.cuda.is_available()` and `torch.cuda.get_device_name(0)` (`GB10`) |
| `transformers`, `accelerate`, `peft`, `datasets`, `trl` | LoRA SFT pipeline & chat template | Use `DataCollatorForCompletionOnlyLM` or explicit `labels=-100` masking |
| `sentence-transformers`, `scikit-learn`, `numpy` | Stage 1 cosine similarity `> 0.85` & F1/FP metrics | Run on GPU or 20-core CPU (`~0.5 GiB` RAM) |
| `openai` or `httpx` | Local OpenAI-compatible client for `127.0.0.1:8106` | Used only during local teacher synthesis / G5 E2E check |
| `psutil`, `pynvml` | Unified RAM + GPU memory telemetry | Samples RSS + `torch.cuda.max_memory_allocated()` |

---

## 4. Directory Layout & Scripts

All experiment code, data, adapters, and artifacts live under `~/lab-ia-local/exp-06/`:

```text
~/lab-ia-local/exp-06/
├── .venv/                         # Isolated Python 3.12 virtualenv
├── requirements.lock              # Exact pip freeze exported before Run 0
├── config/
│   └── exp06_config.yaml          # Single source of truth: model ID, LoRA params, seeds, paths
├── data/
│   ├── raw/                       # Teacher outputs before audit (d1_raw.jsonl, d2_raw.jsonl, d3_raw.jsonl)
│   ├── curated/                   # Audited training splits (d1.jsonl, d2.jsonl, d3.jsonl)
│   └── val_set_frozen.jsonl       # 300 frozen cases (150 pos, 75 easy neg, 75 hard neg), SHA-256 locked
├── scripts/
│   ├── 01_synthesize_datasets.py  # Calls 127.0.0.1:8106 to generate D1 (fixed template), D2/D3 (dynamic few-shot), and disjoint val_set
│   ├── 02_audit_datasets.py       # Stage 1: cosine > 0.85 rate, Distinct-2, length std-dev, G1 prefix <= 10%, train ∩ val = ∅ check
│   ├── 03_train_lora.py           # Stage 2: deterministic BF16 LoRA SFT with assistant-only loss masking & early stopping (patience=2)
│   ├── 04_eval_deterministic.py   # Stage 3: temp=0.0 greedy JSON eval on val_set (Recall, FP_easy, FP_hard, F1, Distinct-2) + canary prompt
│   ├── 05_e2e_guardrail_check.py  # Gate G5: 5-turn conversational stability check + lexical diversity (>0.45) on D3
│   └── 06_build_report.py         # Stage 4: consolidates metrics.json, results table, 5 Hard-Neg case studies, and 10 real failures
├── adapters/
│   ├── lora_d1/                   # Saved PEFT adapter + training_args + trainer_state.json
│   ├── lora_d2/
│   └── lora_d3/
└── artifacts/
    ├── audit_report.json          # Stage 1 intrinsic dataset metrics + G1 pass/fail flags
    ├── metrics.json               # Master telemetry & per-run evaluation time series
    ├── failures_10.jsonl          # Uncensored sample of 10 real failures per evaluated adapter
    ├── case_studies_5.md          # 5 Hard-Negative cases where D1 & D2 hallucinate and D3 succeeds
    ├── canary_outputs.json        # Fixed canary prompt outputs (Base, D1, D2, D3)
    └── summary_table.md           # Completed EXP-06 Section 5 results table
```

---

## 5. Run Matrix

All runs execute **sequentially** (never concurrently). Peak unified memory estimates include model weights, optimizer/KV cache, activations, and allocator overhead.

| Run ID | Stage | Model / Adapter | Dataset / Input | Key Config | Est. Peak Unified RAM | Est. Wall Time | Gate / Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **R0-DRY** | Smoke Test | `Qwen2.5-Coder-1.5B-Instruct` | `--smoke` (60 rows, 30 val) | BF16 LoRA, 1 epoch, greedy eval | `~7 GiB` | `~4 min` | Pipeline & loss-masking verification |
| **R0-SYN** | Synthesis (Session 1) | `gemma-4-26B-A4B-it-Q8_0.gguf` (`127.0.0.1:8106`) | Prompts for `D1`, `D2`, `D3`, `val_set` | `-np 1 -c 16384`; D1 `temp=0.2` fixed; D2/D3 `temp=0.9, top_p=0.92` dynamic 3-shot | **`~32 GiB`** (`~9 GiB` if `Qwen3.5-9B`) | `~90–150 min` | Stop server cleanly before R1 |
| **R1-AUD** | Stage 1 Audit | `intfloat/multilingual-e5-small` | `D1`, `D2`, `D3`, `val_set` | Cosine `> 0.85`, Distinct-2, G1 prefix `<= 10%`, `train ∩ val = ∅` | `~2 GiB` | `~3 min` | **G1 gate** (D2/D3 must pass; D1 expected fail) |
| **R2-BASE** | Zero-Shot Baseline | `Qwen3-4B-Instruct-2507` (no adapter) | `val_set` (300) + Canary | Greedy `temp=0.0`, `do_sample=False` | `~10 GiB` | `~5 min` | Pre-FT reference & canary baseline |
| **R3-D1** | Stage 2 Train | `Qwen3-4B-Instruct-2507` + LoRA | `D1` (4,000 repetitive, 0% neg) | `r=16, α=32`, all-linear, `lr=2e-4`, eff. batch 16, max 3 ep, patience 2 | **`~15 GiB`** | `~22 min` | **G3**; intentional mode-collapse control |
| **R4-D2** | Stage 2 Train | `Qwen3-4B-Instruct-2507` + LoRA | `D2` (1,200 diverse, 0% neg) | Identical to R3-D1 | **`~15 GiB`** | `~8 min` | **G3**; entropy-without-negatives control |
| **R5-D3** | Stage 2 Train | `Qwen3-4B-Instruct-2507` + LoRA | `D3` (1,200 diverse, 25% neg/HN) | Identical to R3-D1 | **`~15 GiB`** | `~8 min` | **G3**; primary balanced treatment |
| **R6-EVAL** | Stage 3 Eval | `D1`, `D2`, `D3` adapters (sequential) | `val_set` (300) + Canary × 3 | Greedy `temp=0.0`, strict JSON parser, Distinct-2 | `~10 GiB` | `~15 min` | Disaggregated Recall, `FP_easy`, `FP_hard`, F1 |
| **R7-E2E** | Gate G5 Check | `D3` adapter (PyTorch or GGUF on `8106`) | 5-turn simulated dialogue | `-np 1 -c 16384` (if GGUF), distinct token ratio `> 0.45` | `~10 GiB` | `~3 min` | **G5** anti-amnesia & anti-looping check |

**Total Hot Burst (R1-AUD through R7-E2E on pre-staged datasets):** `~65–75 min` (fits comfortably inside a single `<= 2 h` Spark session).  
**Maximum Peak Unified Memory Across Entire Matrix:** `~32 GiB` (`<= 60 GiB` safe ceiling; `~35 GiB` buffer below `67 GiB` measured available).

---

## 6. Execution Order (Cold Staging, Hot Burst)

### Phase 0 — Offline Laptop Cold Staging (Zero Spark Compute)
1. Write `exp06_config.yaml` and scripts `01`–`06` locally in the repo / staging folder.
2. Curate the **seed pool** (>= 30 heterogeneous vulnerability & safe-code archetypes across SQLi, SSRF, path traversal, race conditions, command injection, and their parameterized/sanitized Hard-Negative counterparts).
3. Author a **disjoint seed pool** exclusively for `val_set_frozen.jsonl` (different variable naming, APIs, and code idioms from training seeds to prevent Trap #2).
4. Run unit tests on the JSON parser, `Distinct-2` calculator, G1 top-3-word prefix auditor, and loss-masking collator on CPU (`--smoke`).

### Phase 1 — Spark Session 1: Dataset Synthesis & Audit (`~1.5–2.5 h`)
1. Create `~/lab-ia-local/exp-06/.venv`, install dependencies, verify CUDA/GB10, and export `requirements.lock`.
2. Check live memory (`free -h`) to confirm `>= 40 GiB` available before starting `llama-server`.
3. Launch `llama-server` with `gemma-4-26B-A4B-it-Q8_0.gguf` on `127.0.0.1:8106` (`-np 1 -c 16384`) in a dedicated foreground terminal/tmux pane.
4. Run `01_synthesize_datasets.py` to generate `D1`, `D2`, `D3`, and `val_set_frozen.jsonl`.
5. **Cleanly stop `llama-server`** (`Ctrl+C` in its foreground pane) and verify port `8106` is closed and RAM is reclaimed (`free -h`).
6. Run `02_audit_datasets.py` (R1-AUD): verify `train ∩ val = ∅` (exact + cosine `< 0.80`), confirm **D2 & D3 pass G1 (`prefix <= 10%`)**, and log D1's intentional G1 failure. Lock `val_set_frozen.jsonl` SHA-256 hash.

### Phase 2 — Spark Session 2: Training & Evaluation Hot Burst (`~1.2 h`)
1. Run **R0-DRY** (`--smoke` on `Qwen2.5-Coder-1.5B-Instruct`, `~4 min`) to verify zero OOM, `labels=-100` masking, and valid JSON eval output.
2. Run **R2-BASE** (`Qwen3-4B-Instruct-2507` zero-shot baseline on `val_set` + canary, `~5 min`).
3. Run **R3-D1 -> R4-D2 -> R5-D3** sequentially (`~38 min` total), calling `torch.cuda.empty_cache()` and exiting each Python process between runs to guarantee clean memory release.
4. Run **R6-EVAL** on `lora_d1`, `lora_d2`, `lora_d3` (`~15 min`) at `temperature=0.0` (greedy).
5. Run **R7-E2E** (`~3 min`) for Gate G5 verification on `lora_d3`.
6. Run `06_build_report.py` (`~1 min`) to generate `metrics.json`, `summary_table.md`, `case_studies_5.md`, and `failures_10.jsonl`.

### Phase 3 — Post-Lab Offline Analysis (Laptop)
1. Copy `artifacts/` (`metrics.json`, `audit_report.json`, `case_studies_5.md`, `failures_10.jsonl`, `canary_outputs.json`, `summary_table.md`, `requirements.lock`) back to the local workspace.
2. Perform the 5-minute human audit checklist (Master Guide §6 + EXP-06 §6 traps) before accepting conclusions.

---

## 7. Telemetry & Artifacts (Delegation Contract)

Every artifact below is mandatory per Master Guide §6 and EXP-06 §4–§5:

| Artifact | Path | Required Contents |
| :--- | :--- | :--- |
| **Environment Lock** | `requirements.lock` | Full `pip freeze` + Python/CUDA/Driver versions + `git rev-parse HEAD` commit hash |
| **Dataset Audit** | `artifacts/audit_report.json` | Per-dataset (`D1`, `D2`, `D3`, `val_set`): row count, `% negatives`, `% hard negatives`, cosine `> 0.85` pair rate, `Distinct-2`, `motivo` token length mean/std, **G1 top-3-word prefix %**, `train ∩ val` overlap count (`0`), `val_set` SHA-256 |
| **Master Metrics** | `artifacts/metrics.json` | Per-run (`Base`, `D1`, `D2`, `D3`): `seed`, `git_commit`, `train_loss` & `eval_loss` series (every 20 steps), `early_stop_epoch`, `json_valid_rate`, `precision`, `recall`, `f1_global`, `fp_easy_rate`, `fp_hard_rate`, `output_distinct_2`, `output_top3_prefix_pct`, `peak_cuda_gib`, `peak_rss_gib`, `wall_time_sec` |
| **Canary Prompt Log** | `artifacts/canary_outputs.json` | Exact greedy (`temp=0.0`) output for a fixed non-security general reasoning prompt (e.g., *"Explain in 3 concise sentences why hash tables achieve O(1) average lookup and when they degrade to O(n)."*) across `Base`, `D1`, `D2`, `D3` + loop detection flag |
| **10 Real Failures** | `artifacts/failures_10.jsonl` | Uncensored dump of **exactly 10 real failure cases** per adapter (`input_code`, `ground_truth`, `category` [pos/easy_neg/hard_neg], `raw_output`, `parsed_json`, `failure_type` [FP_hard, FP_easy, FN, invalid_json]) |
| **5 Hard-Neg Case Studies** | `artifacts/case_studies_5.md` | 5 verified Hard-Negative fragments where `D1` and `D2` predict `"VULNERABLE"` with hallucinated rationale and `D3` predicts `"SEGURO"` with accurate justification |
| **Results Table** | `artifacts/summary_table.md` | Populated EXP-06 §5 comparative markdown table |

---

## 8. Acceptance Checks Mapped to Hypotheses

| Hypothesis | Operational Definition | Exact Pass / Fail Threshold | Evidence Source |
| :--- | :--- | :--- | :--- |
| **H1 — Latent Duplication & Mode Collapse in D1** | Single-template bulk synthesis (`D1`) creates high semantic redundancy and causes *disco rayado* mode collapse after LoRA SFT. | **PASS if:** `D1` cosine `> 0.85` pair rate `>= 30%` AND `D1` G1 top-3-word prefix `> 10.0%` (fails G1) AND `output_distinct_2(D1) <= output_distinct_2(D2) - 0.10` (or `< 0.25` absolute). | `audit_report.json`, `metrics.json` |
| **H2 — Bayesian False-Positive Bias (0% Negatives)** | Training solely on vulnerable code (`P(VULNERABLE)=1`) induces systematic defect hallucination on safe Hard Negatives. | **PASS if:** `fp_hard_rate(D1) >= 80.0%` AND `fp_hard_rate(D2) >= 55.0%` (confirming severe FP bias despite high positive recall). | `metrics.json` |
| **H3 — Entropy Beats Volume (D2 vs. D1)** | 1,200 curated diverse rows (`D2`) outperform 4,000 repetitive rows (`D1`) in expressive diversity and generalization. | **PASS if:** `D2` passes G1 (`prefix <= 10.0%`) AND `output_distinct_2(D2) > output_distinct_2(D1)` by `>= +0.10` AND `json_valid_rate(D2) >= 95.0%`. | `audit_report.json`, `metrics.json` |
| **H4 — Hard Negatives Sharpen Decision Boundary (D3 vs. D1/D2)** | Including 12.5% easy + 12.5% hard negatives (`D3`) collapses Hard-Negative FP rate and maximizes global F1. | **PASS if:** `D3` passes G1 (`prefix <= 10.0%`) AND `fp_hard_rate(D3) <= fp_hard_rate(D2) - 40.0 pp` (target `fp_hard_rate(D3) <= 25.0%`, `fp_easy_rate(D3) <= 10.0%`) AND `f1_global(D3) > f1_global(D2) > f1_global(D1)` AND `>= 5` verified Hard-Negative case studies documented. | `metrics.json`, `case_studies_5.md` |
| **H5 — Loss Decoupling, Split Hygiene & Canary Stability** | Low `train_loss` in `D1` masks collapse; `D3` preserves general reasoning without leakage. | **PASS if:** `train ∩ val = 0` (exact + cosine `>= 0.80`), `labels=-100` verified on prompt tokens, `train_loss(D1) <= train_loss(D3)` while `f1_global(D1) < f1_global(D3)`, AND `D3` passes Canary + Gate G5 (5 turns, `0` repetition loops, distinct token ratio `> 0.45`). | `audit_report.json`, `metrics.json`, `canary_outputs.json` |

---

## 9. Risks & Mitigations

| Risk | Likelihood | Impact | Concrete Mitigation |
| :--- | :--- | :--- | :--- |
| **Shared-tenant memory spike (>67 GiB)** | Medium | High (OOM crash of our run or host instability) | Run `free -h` before every stage; keep training at `~15 GiB` (`Qwen3-4B` BF16 + grad checkpointing); never run `llama-server` concurrently with PyTorch; switch to `Qwen3.5-9B-Q4_K_M` (`~9 GiB`) as teacher if available RAM drops below `45 GiB`. |
| **Teacher-student / train-val contamination (Trap #2)** | High | Critical (invalidates H4) | Generate `val_set_frozen.jsonl` from a **disjoint seed archetype list** (never by flipping a boolean or appending `// safe` to training snippets). Enforce programmatic deduplication (`exact match = 0` and embedding cosine `< 0.80` across `train × val`). |
| **Mode collapse / *disco rayado* in D2 or D3 (Gate G1)** | Medium | High (invalidates H3/H4) | Use dynamic 3-shot sampling from `>= 30` diverse seeds at `temperature >= 0.85, top_p >= 0.90`. Block training via `02_audit_datasets.py` if D2 or D3 top-3-word prefix exceeds `10.0%`. |
| **Loss masking bug (training on prompt tokens)** | Medium | High (degrades JSON & canary fluency) | Assert in `03_train_lora.py` during R0-DRY that `100%` of user/system tokens have `label == -100` and only assistant JSON tokens have `label != -100`. |
| **Chat template mismatch (train vs. eval)** | Low | High (corrupts JSON formatting) | Use `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=...)` identically in `03_train_lora.py` and `04_eval_deterministic.py`. |
| **KV-cache truncation in `llama-server` (Gate G4)** | Low | Medium (looping teacher outputs) | Always pass `-np 1 -c 16384` to `llama-server` on `127.0.0.1:8106`. |
| **Early stopping triggered too late / overfitting (Gate G3)** | Medium | Medium (inflated FP rate) | Evaluate `eval_loss` every `20` steps; halt automatically on `patience=2` consecutive non-improving checkpoints; cap at `3` epochs. |

---

## 10. Commands Cheat-Sheet

> [!IMPORTANT]
> **Cluster Safety Rules:** Never run `sudo`, process-termination commands against other tenants, or bind to off-limits ports (`8080`, `8084`, `8085`, `8086`, `8090`). Use only `127.0.0.1:8106` with `-np 1` and stop your foreground server cleanly via `Ctrl+C`.

### 10.1 Pre-Flight Health & Workspace Init
```bash
# Check available unified memory (require >= 40 GiB for teacher, >= 25 GiB for training)
free -h
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv

# Create isolated workspace & virtualenv (no Docker, never touch ~/lora_venv)
mkdir -p ~/lab-ia-local/exp-06/{config,data/{raw,curated},scripts,adapters,artifacts}
python3 -m venv ~/lab-ia-local/exp-06/.venv
source ~/lab-ia-local/exp-06/.venv/bin/activate

# Install CUDA-enabled PyTorch (aarch64) & experiment stack, then lock
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate peft datasets trl sentence-transformers scikit-learn httpx psutil pynvml pyyaml
pip freeze > ~/lab-ia-local/exp-06/requirements.lock

# Verify GPU visibility & cached models
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ls -1 ~/.cache/huggingface/hub/ | grep -E "Qwen3-4B|Qwen2.5-Coder-1.5B"
```

### 10.2 Session 1 — Local Teacher Server (`127.0.0.1:8106`, Foreground)
```bash
# Pane A: Launch cached MoE teacher (Gate G4: -np 1 -c 16384; stop cleanly with Ctrl+C when done)
~/llama.cpp/build/bin/llama-server \
  -m ~/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q8_0.gguf \
  --host 127.0.0.1 \
  --port 8106 \
  -ngl 99 \
  -c 16384 \
  -np 1

# Lightweight fallback teacher (~9 GiB RAM) if shared-tenant RAM is tight:
# ~/llama.cpp/build/bin/llama-server \
#   -m ~/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
#   --host 127.0.0.1 --port 8106 -ngl 99 -c 16384 -np 1
```

```bash
# Pane B: Synthesize datasets, then stop Pane A with Ctrl+C before auditing
source ~/lab-ia-local/exp-06/.venv/bin/activate
cd ~/lab-ia-local/exp-06
python3 scripts/01_synthesize_datasets.py --config config/exp06_config.yaml --endpoint http://127.0.0.1:8106/v1

# After stopping llama-server in Pane A and verifying free RAM:
free -h
python3 scripts/02_audit_datasets.py --config config/exp06_config.yaml --max-prefix-pct 10.0
```

### 10.3 Session 2 — Training & Deterministic Evaluation Hot Burst
```bash
source ~/lab-ia-local/exp-06/.venv/bin/activate
cd ~/lab-ia-local/exp-06
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1

# R0-DRY: Fast smoke test on cached 1.5B model
python3 scripts/03_train_lora.py --config config/exp06_config.yaml --dataset d3 --model Qwen/Qwen2.5-Coder-1.5B-Instruct --smoke

# R2-BASE: Zero-shot baseline on frozen 300-case val_set + canary
python3 scripts/04_eval_deterministic.py --config config/exp06_config.yaml --run-id base --adapter none

# R3-D1, R4-D2, R5-D3: Sequential BF16 LoRA runs on cached Qwen/Qwen3-4B-Instruct-2507
python3 scripts/03_train_lora.py --config config/exp06_config.yaml --dataset d1 --output adapters/lora_d1
python3 scripts/03_train_lora.py --config config/exp06_config.yaml --dataset d2 --output adapters/lora_d2
python3 scripts/03_train_lora.py --config config/exp06_config.yaml --dataset d3 --output adapters/lora_d3

# R6-EVAL: Deterministic greedy (temp=0.0) evaluation + canary across all 3 adapters
python3 scripts/04_eval_deterministic.py --config config/exp06_config.yaml --run-id d1 --adapter adapters/lora_d1
python3 scripts/04_eval_deterministic.py --config config/exp06_config.yaml --run-id d2 --adapter adapters/lora_d2
python3 scripts/04_eval_deterministic.py --config config/exp06_config.yaml --run-id d3 --adapter adapters/lora_d3

# R7-E2E: Gate G5 5-turn stability & diversity check on D3 + final report build
python3 scripts/05_e2e_guardrail_check.py --config config/exp06_config.yaml --adapter adapters/lora_d3
python3 scripts/06_build_report.py --config config/exp06_config.yaml
```
