#!/usr/bin/env python3
"""Unit tests for EXP-06 shared components (stdlib unittest, CPU only)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

WS_ROOT = Path(__file__).resolve().parent.parent
SRC = WS_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch  # noqa: E402

from exp06_common import (  # noqa: E402
    CATEGORY_TO_GT,
    STUDENT_SYSTEM_PROMPT,
    STUDENT_USER_TEMPLATE,
    assert_valid_dataset_row,
    build_category_plan,
    build_failure_records,
    build_student_user_text,
    classify_prediction,
    compute_distinct_2,
    compute_eval_metrics,
    detect_repetition_loop,
    distinct_token_stats,
    load_config,
    load_seed_pool,
    make_dataset_row,
    motivo_length_stats,
    parse_student_output,
    parse_teacher_generation,
    resolve_student_model,
    select_failures_exact,
    select_teacher_candidate,
    static_validate_gguf,
    top3_prefix_stats,
    validate_dataset_row,
    build_teacher_launch_command,
)
from exp06_embeddings import (  # noqa: E402
    E5TransformersEmbedder,
    TfidfCharEmbedder,
    cross_cosine_stats,
    mean_pool_normalize,
    pairwise_cosine_upper_stats,
)
from exp06_fixture import build_audit_fixture, build_tiny_random_model  # noqa: E402
from exp06_training import (  # noqa: E402
    PadCollator,
    build_collator,
    build_tokenized_dataset,
    encode_chat_example,
    verify_assistant_only_masking,
)

CFG_PATH = WS_ROOT / "config" / "exp06_config.yaml"
SEEDS = WS_ROOT / "data" / "seeds"


def load_script_module(filename: str, name: str):
    path = SRC / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestParsingAndSchemas(unittest.TestCase):
    def test_parse_student_output_strict(self):
        valid = '{"estado": "VULNERABLE", "motivo": "Inyección SQL directa."}'
        parsed, err = parse_student_output(valid)
        self.assertIsNone(err)
        self.assertEqual(parsed["estado"], "VULNERABLE")
        fenced = "```json\n" + valid + "\n```"
        parsed2, err2 = parse_student_output(fenced)
        self.assertIsNone(err2)
        self.assertEqual(parsed2["estado"], "VULNERABLE")
        for bad in (
            "Aquí está el resultado: " + valid,
            '{"estado": "VULNERABLE"}',
            '{"estado": "MALO", "motivo": "x"}',
            '{"estado": "SEGURO", "motivo": ""}',
            '["VULNERABLE"]',
            "",
        ):
            parsed_bad, err_bad = parse_student_output(bad)
            self.assertIsNone(parsed_bad, bad)
            self.assertIsNotNone(err_bad)

    def test_parse_teacher_generation(self):
        content = json.dumps({"codigo": "x = 1", "estado": "SEGURO", "motivo": "Código seguro."})
        parsed, err = parse_teacher_generation(content, "SEGURO")
        self.assertIsNone(err)
        self.assertEqual(parsed["codigo"], "x = 1")
        parsed_wrong, err_wrong = parse_teacher_generation(content, "VULNERABLE")
        self.assertIsNone(parsed_wrong)
        self.assertIn("label_mismatch", err_wrong)
        prefixed = "Resultado:\n```json\n" + content + "\n```"
        parsed2, err2 = parse_teacher_generation(prefixed, "SEGURO")
        self.assertIsNone(err2)
        self.assertEqual(parsed2["motivo"], "Código seguro.")
        parsed3, err3 = parse_teacher_generation("no es json", "SEGURO")
        self.assertIsNone(parsed3)
        self.assertIsNotNone(err3)

    def test_dataset_row_factory_and_validation(self):
        seed = {
            "seed_id": "s1", "category": "pos", "vulnerability_type": "sqli",
            "language": "python", "archetype": "a", "code": "cursor.execute(f'{x}')",
            "ground_truth": "VULNERABLE", "canonical_motivo": "motivo seguro de prueba",
            "canonical_response": json.dumps({"estado": "VULNERABLE", "motivo": "motivo seguro de prueba"}),
        }
        row = make_dataset_row(
            dataset="D1", index=0, category="pos", seed=seed,
            codigo="cursor.execute(f'{x}')", motivo="Inyección SQL directa.",
        )
        self.assertEqual(validate_dataset_row(row), [])
        assert_valid_dataset_row(row)
        row["system"] = "otro"
        self.assertIn("system_prompt_mismatch", validate_dataset_row(row))

    def test_category_plan_counts_and_stratification(self):
        counts = {"pos": 45, "easy_neg": 8, "hard_neg": 7}
        p1 = build_category_plan(counts, 42, "d3")
        p2 = build_category_plan(counts, 42, "d3")
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 60)
        from collections import Counter

        self.assertEqual(Counter(p1), Counter(counts))
        first_block = Counter(p1[:8])
        self.assertGreater(first_block["pos"], 0)
        self.assertGreater(first_block["easy_neg"], 0)
        self.assertGreater(first_block["hard_neg"], 0)
        val_plan = build_category_plan({"pos": 15, "easy_neg": 8, "hard_neg": 7}, 42, "val")
        self.assertEqual(Counter(val_plan), Counter({"pos": 15, "easy_neg": 8, "hard_neg": 7}))
        full_val = build_category_plan({"pos": 150, "easy_neg": 75, "hard_neg": 75}, 42, "val")
        self.assertEqual(len(full_val), 300)
        self.assertEqual(Counter(full_val)["pos"], 150)

    def test_seed_pools_disjoint_and_required_families(self):
        train = load_seed_pool(SEEDS / "train_seeds.jsonl", expected_split="train")
        val = load_seed_pool(SEEDS / "val_seeds.jsonl", expected_split="val")
        self.assertGreaterEqual(len(train), 30)
        pos_train = [s for s in train if s["category"] == "pos"]
        self.assertGreaterEqual(len(pos_train), 30)
        train_ids = {s["seed_id"] for s in train}
        val_ids = {s["seed_id"] for s in val}
        self.assertFalse(train_ids & val_ids)
        train_codes = {" ".join(s["code"].split()) for s in train}
        val_codes = {" ".join(s["code"].split()) for s in val}
        self.assertFalse(train_codes & val_codes)
        for family in ("sqli", "ssrf", "path_traversal", "race_condition", "command_injection"):
            self.assertTrue(any(s["category"] == "pos" and s["vulnerability_type"] == family for s in train))
            self.assertTrue(any(s["category"] == "hard_neg" and s["vulnerability_type"] == family for s in train))
        for pool in (train, val):
            cats = {s["category"] for s in pool}
            self.assertEqual(cats, {"pos", "easy_neg", "hard_neg"})


class TestTextMetrics(unittest.TestCase):
    def test_distinct_2_and_prefix(self):
        repetitive = ["el código es vulnerable a sql"] * 10
        diverse = [
            "la función valida entradas antes de construir consultas",
            "el módulo escapa caracteres html en la respuesta",
            "esta rutina usa bloqueo mutuo para actualizar saldos",
            "un adaptador restringe destinos permitidos por lista",
        ]
        self.assertLess(compute_distinct_2(repetitive), compute_distinct_2(diverse))
        p_rep = top3_prefix_stats(repetitive)
        self.assertEqual(p_rep["count"], 10)
        self.assertAlmostEqual(p_rep["pct"], 100.0)
        p_div = top3_prefix_stats(diverse)
        self.assertAlmostEqual(p_div["pct"], 25.0)
        stats = motivo_length_stats(diverse)
        self.assertEqual(stats["count"], 4)
        self.assertGreaterEqual(stats["std"], 0.0)

    def test_loop_detection_and_distinct_token_ratio(self):
        loop = " ".join(["la consulta repite el mismo bloque peligroso"] * 3)
        det = detect_repetition_loop(loop, ngram=5, max_repeats=3)
        self.assertTrue(det["loop_detected"])
        self.assertGreaterEqual(det["max_ngram_repeat"], 3)
        normal = "Hash tables map keys to buckets using a hash function and handle collisions by chaining or probing."
        self.assertFalse(detect_repetition_loop(normal, ngram=8, max_repeats=3)["loop_detected"])
        ratio = distinct_token_stats([normal, "Indexes accelerate reads but increase write maintenance cost."])
        self.assertGreater(ratio["ratio"], 0.45)


class TestEvalMetricsAndFailures(unittest.TestCase):
    def _row(self, rid, cat):
        return {
            "id": rid, "category": cat, "ground_truth": CATEGORY_TO_GT[cat],
            "code": "code", "motivo": "motivo",
        }

    def test_metrics_confusion_rates(self):
        rows = [
            self._row("p1", "pos"), self._row("p2", "pos"),
            self._row("e1", "easy_neg"), self._row("e2", "easy_neg"),
            self._row("h1", "hard_neg"), self._row("h2", "hard_neg"),
        ]
        preds = [
            {"estado": "VULNERABLE", "motivo": "consulta sql inyectable directa"},
            {"estado": "SEGURO", "motivo": "falso negativo con motivo distinto"},
            {"estado": "SEGURO", "motivo": "entrada validada correctamente sin riesgo"},
            {"estado": "VULNERABLE", "motivo": "falso positivo facil por exceso"},
            {"estado": "SEGURO", "motivo": "parametrizado con marcadores seguros"},
            {"estado": "VULNERABLE", "motivo": "falso positivo dificil alucinado"},
        ]
        m = compute_eval_metrics(rows, preds)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertEqual(m["fp_easy_count"], 1)
        self.assertEqual(m["fp_hard_count"], 1)
        self.assertEqual(m["json_valid_rate"], 1.0)
        self.assertAlmostEqual(m["precision"], 1 / 3)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["fp_easy_rate"], 0.5)
        self.assertAlmostEqual(m["fp_hard_rate"], 0.5)
        self.assertGreater(m["output_distinct_2"], 0.0)
        failures = build_failure_records(rows, preds, ["raw"] * 6, run_id="D3")
        types = [f["failure_type"] for f in failures]
        self.assertIn("FN", types)
        self.assertIn("FP_easy", types)
        self.assertIn("FP_hard", types)
        with self.assertRaises(ValueError):
            select_failures_exact(failures, 10)
        exact = select_failures_exact(failures * 4, 10)
        self.assertEqual(len(exact), 10)

    def test_invalid_json_is_failure(self):
        rows = [self._row("p1", "pos"), self._row("h1", "hard_neg")]
        preds = [None, None]
        m = compute_eval_metrics(rows, preds)
        self.assertEqual(m["json_valid_rate"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        failures = build_failure_records(rows, preds, ["raw1", "raw2"], run_id="Base")
        self.assertEqual([f["failure_type"] for f in failures], ["invalid_json", "invalid_json"])
        for f in failures:
            for key in ("input_code", "ground_truth", "category", "raw_output", "parsed_json", "failure_type"):
                self.assertIn(key, f)


class TestReportCaseStudies(unittest.TestCase):
    def test_five_hard_negative_case_studies_selection(self):
        mod = load_script_module("06_build_report.py", "exp06_report_mod")
        with tempfile.TemporaryDirectory(dir=str(WS_ROOT / "results"), prefix=".test_exp06_report_") as td:
            art = Path(td)
            for rid in ("d1", "d2", "d3"):
                lines = []
                for i in range(7):
                    pred = {
                        "run_id": rid,
                        "row_id": f"val-{i:06d}",
                        "input_code": f"# hard negative {i}\nquery = 'SELECT * FROM t WHERE id = ?'",
                        "ground_truth": "SEGURO",
                        "category": "hard_neg",
                        "raw_output": '{"estado": "SEGURO", "motivo": "parametrizado seguro"}',
                        "parsed_json": (
                            {"estado": "VULNERABLE", "motivo": f"alucinación {rid} {i}"}
                            if rid in ("d1", "d2")
                            else {"estado": "SEGURO", "motivo": f"justificación correcta {i}"}
                        ),
                    }
                    lines.append(json.dumps(pred, ensure_ascii=False))
                (art / f"predictions_{rid}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            studies, warnings = mod._extract_case_studies(art)
            self.assertEqual(warnings, [])
            self.assertEqual(len(studies), 5)
            md = mod._render_case_studies(studies, is_dry_run=False)
            for i in range(1, 6):
                self.assertIn(f"#### Caso de Estudio {i}", md)
            self.assertIn("Diagnóstico correcto", md)


class TestEmbeddings(unittest.TestCase):
    def test_pairwise_and_cross_cosine(self):
        import numpy as np

        vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        stats = pairwise_cosine_upper_stats(vecs, threshold=0.85)
        self.assertEqual(stats["pairs_total"], 3)
        self.assertEqual(stats["pairs_gt_threshold"], 1)
        self.assertAlmostEqual(stats["rate_gt_threshold"], 1 / 3, places=6)
        cross = cross_cosine_stats(
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            np.array([[1.0, 0.0], [0.7, 0.7]], dtype=np.float32),
            threshold=0.8,
        )
        self.assertAlmostEqual(cross["max_cosine"], 1.0, places=6)
        self.assertGreaterEqual(cross["pairs_ge_threshold"], 1)

    def test_tfidf_and_e5_math_paths(self):
        emb = TfidfCharEmbedder(ngram_range=(3, 5), max_features=500)
        vecs = emb.encode(["consulta sql vulnerable", "consulta parametrizada segura", "consulta sql vulnerable"])
        self.assertEqual(vecs.shape[0], 3)
        stats = pairwise_cosine_upper_stats(vecs, threshold=0.85)
        self.assertGreaterEqual(stats["pairs_gt_threshold"], 1)

        h = torch.tensor([[[1.0, 0.0], [3.0, 4.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        pooled = mean_pool_normalize(h, mask)
        self.assertAlmostEqual(float(pooled.norm().item()), 1.0, places=5)
        self.assertTrue(torch.allclose(pooled, torch.tensor([[2 ** -0.5, 2 ** -0.5]]), atol=1e-5))

        # Exercise the E5TransformersEmbedder.mean-pooling encode path with a fake model/tokenizer.
        class FakeTokenizer:
            def __call__(self, batch, padding=True, truncation=True, max_length=512, return_tensors="pt"):
                n = len(batch)
                return {
                    "input_ids": torch.ones((n, 3), dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 0]] * n),
                }

        class FakeOutput:
            last_hidden_state = torch.tensor(
                [[[1.0, 0.0], [3.0, 4.0], [99.0, 99.0]]],
                dtype=torch.float32,
            )

        class FakeModel:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, **kwargs):
                return FakeOutput()

        e5 = E5TransformersEmbedder(model_name="fake-e5", device="cpu", local_files_only=True, batch_size=4, prefix="query: ")
        e5._tokenizer = FakeTokenizer()
        e5._model = FakeModel()
        out = e5.encode(["texto"])
        self.assertEqual(out.shape, (1, 2))
        self.assertAlmostEqual(float((out ** 2).sum()), 1.0, places=5)


class TestTrainingMasking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=str(WS_ROOT / "results"), prefix=".test_exp06_")
        root = Path(cls.tmp.name)
        build_audit_fixture(root / "data", seed=42)
        build_tiny_random_model(root / "tiny_model", root / "data", seed=42)
        cls.model_dir = root / "tiny_model"
        rows = [json.loads(l) for l in (root / "data" / "raw" / "d3_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        cls.rows = rows[:4]
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(str(cls.model_dir), local_files_only=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_encode_and_collate_assistant_only_masking(self):
        features, verification = build_tokenized_dataset(self.tokenizer, self.rows, max_seq_len=1024)
        self.assertTrue(verification["assistant_only_loss"])
        self.assertEqual(verification["checked_examples"], 4)
        self.assertTrue(verification["prompt_tokens_all_minus_100"])
        for feat in features:
            plen = feat["prompt_len"]
            self.assertTrue(all(lbl == -100 for lbl in feat["labels"][:plen]))
            self.assertTrue(any(lbl != -100 for lbl in feat["labels"][plen:]))
        collator = build_collator(self.tokenizer, assert_masking=True)
        batch = collator(features[:2])
        self.assertEqual(batch["input_ids"].shape[0], 2)
        self.assertTrue(torch.all(batch["labels"] == -100).logical_not().any())
        # Padding labels must be -100.
        pad_mask = batch["attention_mask"] == 0
        if pad_mask.any():
            self.assertTrue(torch.all(batch["labels"][pad_mask] == -100))

    def test_masking_assertion_catches_corruption(self):
        features, _ = build_tokenized_dataset(self.tokenizer, self.rows[:1], max_seq_len=1024)
        bad = dict(features[0])
        labels = list(bad["labels"])
        labels[0] = 5
        bad["labels"] = labels
        with self.assertRaises(AssertionError):
            verify_assistant_only_masking([bad])
        collator = PadCollator(int(self.tokenizer.pad_token_id), assert_masking=True)
        with self.assertRaises(AssertionError):
            collator([bad])

    def test_teacher_prompt_construction_dynamic_and_fixed(self):
        mod = load_script_module("01_synthesize_datasets.py", "exp06_synth_mod")
        config = load_config(str(CFG_PATH))
        train = load_seed_pool(SEEDS / "train_seeds.jsonl", expected_split="train")
        val = load_seed_pool(SEEDS / "val_seeds.jsonl", expected_split="val")
        # D1 fixed template is byte-identical across indexes.
        m1, meta1 = mod.build_synthesis_prompt(
            dataset_key="d1", dataset_label="D1", dataset_cfg=config["datasets"]["d1"],
            seed_num=42, index=0, category="pos", target_seed=train[0], seed_pool=train,
        )
        m2, meta2 = mod.build_synthesis_prompt(
            dataset_key="d1", dataset_label="D1", dataset_cfg=config["datasets"]["d1"],
            seed_num=42, index=17, category="pos", target_seed=train[5], seed_pool=train,
        )
        self.assertEqual(m1, m2)
        self.assertEqual(meta1["prompt_template"], "fixed")
        # D2 dynamic 3-shot from training pool.
        md2, metad2 = mod.build_synthesis_prompt(
            dataset_key="d2", dataset_label="D2", dataset_cfg=config["datasets"]["d2"],
            seed_num=42, index=3, category="pos", target_seed=train[0], seed_pool=train,
        )
        self.assertEqual(metad2["prompt_template"], "dynamic_3shot")
        self.assertEqual(len(metad2["shot_seed_ids"]), 3)
        self.assertEqual(len(set(metad2["shot_seed_ids"])), 3)
        train_ids = {s["seed_id"] for s in train}
        self.assertTrue(set(metad2["shot_seed_ids"]).issubset(train_ids))
        self.assertIn("Ejemplo 3:", md2[1]["content"])
        # Val synthesis uses disjoint val pool only.
        mv, metav = mod.build_synthesis_prompt(
            dataset_key="val", dataset_label="val_set", dataset_cfg=config["datasets"]["val"],
            seed_num=42, index=0, category="pos", target_seed=val[0], seed_pool=val,
        )
        val_ids = {s["seed_id"] for s in val}
        self.assertTrue(set(metav["shot_seed_ids"]).issubset(val_ids))
        self.assertFalse(set(metav["shot_seed_ids"]) & train_ids)

    def test_partial_jsonl_repair_drops_trailing_crash_line(self):
        mod = load_script_module("01_synthesize_datasets.py", "exp06_synth_mod2")
        row = self.rows[0]
        with tempfile.TemporaryDirectory(dir=str(WS_ROOT / "results"), prefix=".test_exp06_partial_") as td:
            path = Path(td) / "partial.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n" + '{"id": "d3-0000', encoding="utf-8")
            repaired = mod._repair_partial_jsonl(path, validate_dataset_row)
            self.assertEqual(len(repaired), 1)
            self.assertEqual(repaired[0]["id"], row["id"])
            self.assertEqual(path.read_text(encoding="utf-8").count("\n"), 1)


class TestPreflightAndModels(unittest.TestCase):
    def test_teacher_static_preflight_fallback_and_launch_args(self):
        config = load_config(str(CFG_PATH))
        cmd = build_teacher_launch_command(config, "/tmp/fake.gguf")
        self.assertIn("-np", cmd)
        self.assertIn("1", cmd)
        self.assertIn("-c", cmd)
        self.assertIn("16384", cmd)
        self.assertIn("--host", cmd)
        self.assertIn("127.0.0.1", cmd)
        with tempfile.TemporaryDirectory(dir=str(WS_ROOT / "results"), prefix=".test_exp06_preflight_") as td:
            td_path = Path(td)
            gemma = td_path / "gemma.gguf"
            gemma.write_bytes(b"GGUF" + b"\0" * 100)  # tiny/truncated
            qwen = td_path / "qwen.gguf"
            qwen.write_bytes(b"GGUF" + b"\0" * 200000)
            cfg = {
                "teacher": {
                    "candidates": {
                        "gemma4": {"path": str(gemma), "min_size_gb": 0.0001, "priority": 1},
                        "qwen35": {"path": str(qwen), "min_size_gb": 0.0001, "priority": 2},
                    }
                }
            }
            # Gemma is too small -> qwen selected.
            sel = select_teacher_candidate(cfg)
            self.assertEqual(sel["selected"]["name"], "qwen35")
            gemma.write_bytes(b"XXXX" + b"\0" * 200000)
            self.assertFalse(static_validate_gguf(str(gemma), 0.0001)["valid"])
            gemma.write_bytes(b"GGUF" + b"\0" * 200000)
            sel2 = select_teacher_candidate(cfg)
            self.assertEqual(sel2["selected"]["name"], "gemma4")

    def test_student_model_resolution(self):
        config = load_config(str(CFG_PATH))
        # Laptop path absent -> primary HF id.
        res = resolve_student_model(config, None)
        self.assertIn(res["source"], ("primary_hf_id", "primary_local_dir"))
        with tempfile.TemporaryDirectory(dir=str(WS_ROOT / "results"), prefix=".test_exp06_model_") as td:
            mdir = Path(td) / "local-model"
            mdir.mkdir()
            (mdir / "config.json").write_text("{}", encoding="utf-8")
            (mdir / "model.safetensors").write_bytes(b"")
            cfg2 = json.loads(json.dumps(config))
            cfg2["student"]["primary_local_dir"] = str(mdir)
            res2 = resolve_student_model(cfg2, None)
            self.assertEqual(res2["source"], "primary_local_dir")
            self.assertEqual(Path(res2["model"]), mdir.resolve())
            res3 = resolve_student_model(cfg2, str(mdir))
            self.assertEqual(res3["source"], "cli_local_path")
            res4 = resolve_student_model(cfg2, "Qwen/Qwen2.5-Coder-1.5B-Instruct")
            self.assertEqual(res4["source"], "cli_hf_id")

    def test_e2e_gate(self):
        mod = load_script_module("05_e2e_guardrail_check.py", "exp06_e2e_mod")
        passing = [
            "Database indexes accelerate lookup queries because a balanced tree or hash table narrows the search path.",
            "The concatenated SQL expression is unsafe because user input alters query grammar without parameter binding.",
            "Authentication confirms identity while authorization decides which resources an identity may use.",
            "Replace string concatenation with bound parameters so the database driver escapes the identifier value safely.",
            "Shell concatenation allows metacharacter injection that chains unexpected commands, so pass argument arrays and disable shell.",
        ]
        ok = mod.evaluate_turns(passing, distinct_min=0.45, loop_ngram=8, loop_max_repeats=3)
        self.assertTrue(ok["gate_g5_pass"])
        self.assertEqual(ok["repetition_loops"], 0)
        self.assertGreater(ok["distinct_token_ratio"], 0.45)
        collapse = ["la la la la la la la la la la"] * 5
        bad = mod.evaluate_turns(collapse, distinct_min=0.45, loop_ngram=5, loop_max_repeats=3)
        self.assertFalse(bad["gate_g5_pass"])
        self.assertGreater(bad["repetition_loops"], 0)
        short = mod.evaluate_turns(passing[:4], distinct_min=0.45, loop_ngram=8, loop_max_repeats=3)
        self.assertFalse(short["gate_g5_pass"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
