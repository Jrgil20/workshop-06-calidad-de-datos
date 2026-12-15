#!/usr/bin/env python3
"""Embedding backends and cosine audits for EXP-06.

Primary backend: intfloat/multilingual-e5-small via transformers AutoModel +
AutoTokenizer mean pooling (or sentence-transformers if explicitly selected).
Fallback backend: TF-IDF char n-grams (offline, zero download).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def mean_pool_normalize(last_hidden_state, attention_mask):
    """Mean-pool token embeddings with the attention mask and L2-normalize.

    Works with torch tensors (used by the E5 transformers backend).
    """
    import torch.nn.functional as F

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    pooled = summed / counts
    return F.normalize(pooled, p=2, dim=1)


class TfidfCharEmbedder:
    backend = "tfidf-char_wb"
    backend_detail = "sklearn TfidfVectorizer(char_wb n-grams)"

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (3, 5),
        max_features: int = 20000,
        model_name: str = "tfidf-char-ngram-fallback",
    ):
        self.ngram_range = tuple(int(x) for x in ngram_range)
        self.max_features = int(max_features)
        self.model_name = model_name
        self._vectorizer = None

    def _fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.ngram_range,
                max_features=self.max_features,
                lowercase=True,
                norm="l2",
            )
            mat = vectorizer.fit_transform(texts)
            self._vectorizer = vectorizer
            arr = mat.toarray().astype(np.float32)
            return _l2_normalize(arr)
        except Exception:
            # Pure numpy hashed char n-gram fallback (no sklearn dependency).
            ngrams: Dict[str, int] = {}
            docs: List[List[int]] = []
            for text in texts:
                s = f" {text.lower()} "
                feats: List[str] = []
                lo, hi = self.ngram_range
                for n in range(lo, hi + 1):
                    if len(s) >= n:
                        for i in range(len(s) - n + 1):
                            feats.append(s[i : i + n])
                doc_ids: List[int] = []
                for feat in feats:
                    if feat not in ngrams:
                        if len(ngrams) >= self.max_features:
                            continue
                        ngrams[feat] = len(ngrams)
                    doc_ids.append(ngrams[feat])
                docs.append(doc_ids)
            mat = np.zeros((len(texts), max(1, len(ngrams))), dtype=np.float32)
            for r, ids in enumerate(docs):
                for c in ids:
                    mat[r, c] += 1.0
            return _l2_normalize(mat)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._fit_transform(texts)


class E5TransformersEmbedder:
    backend = "transformers-e5-mean-pooling"

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        *,
        device: str = "cpu",
        local_files_only: bool = True,
        batch_size: int = 32,
        prefix: str = "query: ",
    ):
        self.model_name = model_name
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.batch_size = int(batch_size)
        self.prefix = prefix or ""
        self.backend_detail = (
            f"transformers AutoTokenizer+AutoModel mean pooling ({model_name}, "
            f"prefix={self.prefix!r}, local_files_only={self.local_files_only})"
        )
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._model = AutoModel.from_pretrained(
            self.model_name, local_files_only=self.local_files_only
        )
        self._model.to(self.device)
        self._model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._load()
        import torch

        texts = [t if isinstance(t, str) else "" for t in texts]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        prefixed = [(self.prefix + t) for t in texts]
        all_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(prefixed), self.batch_size):
                batch = prefixed[start : start + self.batch_size]
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                outputs = self._model(**enc)
                hidden = outputs.last_hidden_state
                pooled = mean_pool_normalize(hidden, enc["attention_mask"])
                all_vecs.append(pooled.detach().cpu().numpy().astype(np.float32))
        mat = np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, 1), dtype=np.float32)
        return _l2_normalize(mat)


class E5SentenceTransformerEmbedder:
    backend = "sentence-transformers-e5"

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        *,
        device: Optional[str] = None,
        local_files_only: bool = True,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.local_files_only = bool(local_files_only)
        self.batch_size = int(batch_size)
        self.backend_detail = f"sentence-transformers SentenceTransformer({model_name})"
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        kwargs: Dict[str, Any] = {"local_files_only": self.local_files_only}
        if self.device and self.device != "auto":
            kwargs["device"] = self.device
        self._model = SentenceTransformer(self.model_name, **kwargs)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._load()
        texts = [t if isinstance(t, str) else "" for t in texts]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))


def create_embedder(
    config: Dict[str, Any],
    backend: Optional[str] = None,
    *,
    allow_download: bool = False,
    device: str = "auto",
) -> Tuple[Any, Dict[str, Any]]:
    """Create the requested embedding backend, with TF-IDF fallback in auto mode."""
    audit_cfg = config.get("audit", {})
    requested = (backend or audit_cfg.get("embedding_backend") or "auto").lower().strip()
    model_name = audit_cfg.get("embedding_model", "intfloat/multilingual-e5-small")
    local_only_cfg = bool(audit_cfg.get("embedding_local_files_only", True))
    local_files_only = local_only_cfg and not allow_download
    batch_size = int(audit_cfg.get("embedding_batch_size", 32))
    prefix = str(audit_cfg.get("e5_prefix", "query: "))
    ngram = tuple(audit_cfg.get("tfidf_char_ngram_range", [3, 5]))
    max_features = int(audit_cfg.get("tfidf_max_features", 20000))

    def make_tfidf(reason: Optional[str] = None):
        emb = TfidfCharEmbedder(ngram_range=ngram, max_features=max_features)
        info = {
            "backend": emb.backend,
            "backend_detail": emb.backend_detail,
            "model_name": emb.model_name,
            "fallback_used": reason is not None,
            "fallback_reason": reason,
            "requested_backend": requested,
        }
        return emb, info

    if requested in ("tfidf", "tfidf-char", "tfidf_char"):
        return make_tfidf(None)

    errors: List[str] = []
    if requested in ("auto", "e5_transformers", "e5-transfomers", "transformers", "e5"):
        try:
            emb = E5TransformersEmbedder(
                model_name,
                device=device,
                local_files_only=local_files_only,
                batch_size=batch_size,
                prefix=prefix,
            )
            emb._load()  # validate availability before returning
            info = {
                "backend": emb.backend,
                "backend_detail": emb.backend_detail,
                "model_name": model_name,
                "fallback_used": False,
                "fallback_reason": None,
                "requested_backend": requested,
            }
            return emb, info
        except Exception as exc:
            errors.append(f"e5_transformers: {type(exc).__name__}: {exc}")

    if requested in ("auto", "sentence_transformers", "sentence-transformers", "st"):
        try:
            emb = E5SentenceTransformerEmbedder(
                model_name,
                device=device,
                local_files_only=local_files_only,
                batch_size=batch_size,
            )
            emb._load()
            info = {
                "backend": emb.backend,
                "backend_detail": emb.backend_detail,
                "model_name": model_name,
                "fallback_used": False,
                "fallback_reason": None,
                "requested_backend": requested,
            }
            return emb, info
        except Exception as exc:
            errors.append(f"sentence_transformers: {type(exc).__name__}: {exc}")

    if requested in ("auto", "tfidf", "tfidf-char", "tfidf_char"):
        reason = None if requested != "auto" else "; ".join(errors) or "e5 unavailable"
        if requested == "tfidf":
            reason = None
        return make_tfidf(reason)

    if errors:
        raise RuntimeError(
            f"embedding backend {requested!r} unavailable and no fallback requested: {errors}"
        )
    raise ValueError(f"unknown embedding backend: {requested}")


def pairwise_cosine_upper_stats(
    embeddings: np.ndarray,
    threshold: float = 0.85,
    chunk_size: int = 256,
) -> Dict[str, Any]:
    """Fraction of unordered pairs (i < j) with cosine similarity > threshold."""
    mat = _l2_normalize(embeddings)
    n = int(mat.shape[0])
    total_pairs = n * (n - 1) // 2
    if n < 2:
        return {
            "n": n,
            "pairs_total": total_pairs,
            "pairs_gt_threshold": 0,
            "rate_gt_threshold": 0.0,
            "mean_cosine": 0.0,
            "threshold": float(threshold),
        }
    gt_count = 0
    sum_cos = 0.0
    counted = 0
    for i in range(0, n, chunk_size):
        rows = mat[i : i + chunk_size]
        sims = rows @ mat[i:].T
        c = rows.shape[0]
        mask = np.triu(np.ones((c, n - i), dtype=bool), k=1)
        vals = sims[mask]
        if vals.size:
            gt_count += int((vals > float(threshold)).sum())
            sum_cos += float(vals.sum())
            counted += int(vals.size)
    return {
        "n": n,
        "pairs_total": int(total_pairs),
        "pairs_gt_threshold": int(gt_count),
        "rate_gt_threshold": (gt_count / total_pairs) if total_pairs else 0.0,
        "mean_cosine": (sum_cos / counted) if counted else 0.0,
        "threshold": float(threshold),
    }


def cross_cosine_stats(
    train_embeddings: np.ndarray,
    val_embeddings: np.ndarray,
    threshold: float = 0.80,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    """Compute max cosine and count of train-val pairs >= threshold."""
    a = _l2_normalize(train_embeddings)
    b = _l2_normalize(val_embeddings)
    m, n = int(a.shape[0]), int(b.shape[0])
    if m == 0 or n == 0:
        return {
            "train_n": m,
            "val_n": n,
            "pairs_total": m * n,
            "pairs_ge_threshold": 0,
            "max_cosine": 0.0,
            "threshold": float(threshold),
            "max_pair": None,
        }
    max_cos = -2.0
    max_pair = None
    ge_count = 0
    for i in range(0, m, chunk_size):
        sims = a[i : i + chunk_size] @ b.T
        block_ge = int((sims >= float(threshold)).sum())
        ge_count += block_ge
        row = int(np.argmax(np.max(sims, axis=1)))
        col = int(np.argmax(sims[row]))
        local_max = float(sims[row, col])
        if local_max > max_cos:
            max_cos = local_max
            max_pair = [int(i + row), int(col)]
    return {
        "train_n": m,
        "val_n": n,
        "pairs_total": m * n,
        "pairs_ge_threshold": int(ge_count),
        "max_cosine": float(max_cos),
        "threshold": float(threshold),
        "max_pair": max_pair,
    }
