#!/usr/bin/env python3
"""Tokenization, assistant-only loss masking, LoRA loading and greedy generation helpers."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from exp06_common import (
    assert_valid_dataset_row,
    parse_student_output,
    read_jsonl,
)


def load_validated_rows(path: str | os.PathLike) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    for row in rows:
        assert_valid_dataset_row(row)
    return rows


def _template_text(tokenizer, messages: List[Dict[str, str]], *, add_generation_prompt: bool) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("tokenizer has no chat_template; canonical chat template is required")
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) must return a string")
    return text


def encode_chat_example(
    tokenizer,
    *,
    system: str,
    user: str,
    response: str,
    max_seq_len: int,
) -> Dict[str, Any]:
    """Tokenize one chat example and mask every prompt token with label -100.

    Prompt tokens are identified via the exact same chat template as training/eval;
    the assistant response tokens (including closing assistant turn markers) keep labels.
    """
    messages_full = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": response},
    ]
    messages_prompt = messages_full[:-1]
    full_text = _template_text(tokenizer, messages_full, add_generation_prompt=False)
    prompt_text = _template_text(tokenizer, messages_prompt, add_generation_prompt=True)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template full text does not start with generation prompt text")

    enc_full = tokenizer(full_text, add_special_tokens=False)
    ids = list(enc_full["input_ids"])
    enc_prompt = tokenizer(prompt_text, add_special_tokens=False)
    prompt_ids = list(enc_prompt["input_ids"])
    if ids[: len(prompt_ids)] == prompt_ids:
        prompt_len = len(prompt_ids)
        boundary_mode = "token_prefix"
    else:
        try:
            enc_off = tokenizer(
                full_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = enc_off.get("offset_mapping")
        except Exception:
            offsets = None
        if not offsets:
            raise ValueError("tokenization prefix mismatch and no offset mapping available")
        boundary = len(prompt_text)
        prompt_len = sum(1 for start, end in offsets if end <= boundary)
        boundary_mode = "offset_mapping"

    if prompt_len <= 0 or prompt_len >= len(ids):
        raise ValueError(
            f"invalid prompt boundary prompt_len={prompt_len} total_len={len(ids)}"
        )
    labels = list(ids)
    for i in range(prompt_len):
        labels[i] = -100
    if all(lbl == -100 for lbl in labels[prompt_len:]):
        raise ValueError("no assistant labels remain after masking")

    if len(ids) > max_seq_len:
        ids = ids[:max_seq_len]
        labels = labels[:max_seq_len]
        if all(lbl == -100 for lbl in labels[prompt_len:]):
            raise ValueError(
                f"assistant response truncated away by max_seq_len={max_seq_len} "
                f"(prompt_len={prompt_len})"
            )
    attention_mask = [1] * len(ids)
    return {
        "input_ids": ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_len": int(prompt_len),
        "assistant_labeled_tokens": int(sum(1 for lbl in labels if lbl != -100)),
        "boundary_mode": boundary_mode,
    }


def build_tokenized_dataset(
    tokenizer,
    rows: Sequence[Dict[str, Any]],
    max_seq_len: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    features: List[Dict[str, Any]] = []
    total_prompt_tokens = 0
    total_assistant_tokens = 0
    boundary_modes = set()
    for row in rows:
        feat = encode_chat_example(
            tokenizer,
            system=row["system"],
            user=row["user"],
            response=row["response"],
            max_seq_len=max_seq_len,
        )
        features.append(feat)
        total_prompt_tokens += feat["prompt_len"]
        total_assistant_tokens += feat["assistant_labeled_tokens"]
        boundary_modes.add(feat["boundary_mode"])
    verification = verify_assistant_only_masking(features, total_prompt_tokens, total_assistant_tokens)
    verification["boundary_modes"] = sorted(boundary_modes)
    return features, verification


def verify_assistant_only_masking(
    features: Sequence[Dict[str, Any]],
    total_prompt_tokens: Optional[int] = None,
    total_assistant_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    if not features:
        raise ValueError("cannot verify masking on empty features")
    checked = 0
    prompt_total = 0
    assistant_total = 0
    for feat in features:
        ids = feat["input_ids"]
        labels = feat["labels"]
        plen = int(feat["prompt_len"])
        if len(ids) != len(labels) or len(ids) != len(feat["attention_mask"]):
            raise AssertionError("input_ids/labels/attention_mask length mismatch")
        if plen <= 0 or plen >= len(ids):
            raise AssertionError(f"invalid prompt_len {plen} for length {len(ids)}")
        if any(lbl != -100 for lbl in labels[:plen]):
            raise AssertionError("prompt token is not masked with -100")
        if any(lbl == -100 for lbl in labels[plen:]):
            raise AssertionError("assistant token was masked with -100")
        if any(int(lbl) < 0 for lbl in labels[plen:]):
            raise AssertionError("assistant label must be a valid token id")
        prompt_total += plen
        assistant_total += len(ids) - plen
        checked += 1
    sample = features[0]
    return {
        "checked_examples": checked,
        "prompt_tokens_all_minus_100": True,
        "assistant_tokens_all_labeled": True,
        "assistant_only_loss": True,
        "prompt_tokens_total": int(prompt_total),
        "assistant_tokens_total": int(assistant_total),
        "label_ignore_index": -100,
        "sample": {
            "prompt_len": int(sample["prompt_len"]),
            "total_len": len(sample["input_ids"]),
            "prompt_labels_all_minus_100": all(
                lbl == -100 for lbl in sample["labels"][: sample["prompt_len"]]
            ),
            "first_assistant_label": int(sample["labels"][sample["prompt_len"]]),
            "last_label": int(sample["labels"][-1]),
        },
    }


class PadCollator:
    """Right-pads a batch; labels padding is -100. Asserts masking invariants."""

    def __init__(self, pad_token_id: int, assert_masking: bool = True):
        self.pad_token_id = int(pad_token_id)
        self.assert_masking = bool(assert_masking)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            ids = list(item["input_ids"])
            lbl = list(item["labels"])
            mask = list(item["attention_mask"])
            if self.assert_masking:
                plen = int(item["prompt_len"])
                if any(x != -100 for x in lbl[:plen]) or any(x == -100 for x in lbl[plen:]):
                    raise AssertionError("assistant-only loss masking invariant failed in batch")
            pad_n = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_n)
            attention_mask.append(mask + [0] * pad_n)
            labels.append(lbl + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def build_collator(tokenizer, assert_masking: bool = True) -> PadCollator:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
        pad_id = tokenizer.pad_token_id
    return PadCollator(int(pad_id), assert_masking=assert_masking)


def _call_on_model_or_base(model, attr: str, *args, **kwargs):
    fn = getattr(model, attr, None)
    if callable(fn):
        return fn(*args, **kwargs)
    base = getattr(model, "base_model", None)
    base_model = getattr(base, "model", None)
    if base_model is not None:
        fn = getattr(base_model, attr, None)
        if callable(fn):
            return fn(*args, **kwargs)
    raise AttributeError(f"model has no callable {attr}")


def load_tokenizer_and_base_model(
    model_ref: str,
    *,
    local_files_only: bool = True,
    torch_dtype: torch.dtype = torch.float32,
    device: str = "cpu",
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_ref,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError("tokenizer has no pad or eos token")
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        local_files_only=local_files_only,
        trust_remote_code=False,
        torch_dtype=torch_dtype,
    )
    model.to(device)
    return tokenizer, model


def apply_lora_and_freeze(
    model,
    lora_cfg: Dict[str, Any],
    *,
    gradient_checkpointing: bool = True,
    alpha_r_max: float = 2.0,
) -> Dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    r = int(lora_cfg["r"])
    alpha = int(lora_cfg["alpha"])
    if r <= 0:
        raise ValueError("LoRA r must be positive")
    if alpha / r > float(alpha_r_max) + 1e-9:
        raise ValueError(f"G3 gate violated: alpha/r={alpha / r} > {alpha_r_max}")
    target_modules = list(lora_cfg["target_modules"])
    # Verify target modules exist in base model parameter names before wrapping.
    param_names = [n for n, _ in model.named_parameters()]
    missing = []
    for module in target_modules:
        if not any(module in name for name in param_names):
            missing.append(module)
    if missing:
        raise ValueError(f"LoRA target_modules not found in base model: {missing}")

    peft_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type=str(lora_cfg.get("task_type", "CAUSAL_LM")),
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, peft_cfg)
    if hasattr(peft_model, "config") and hasattr(peft_model.config, "use_cache"):
        peft_model.config.use_cache = False

    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    non_lora_trainable = [n for n, _ in trainable if "lora_" not in n]
    if non_lora_trainable:
        raise AssertionError(f"non-LoRA parameters require grad: {non_lora_trainable[:5]}")
    if not trainable:
        raise AssertionError("no trainable LoRA parameters found")

    if gradient_checkpointing:
        try:
            _call_on_model_or_base(
                peft_model,
                "gradient_checkpointing_enable",
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        except TypeError:
            _call_on_model_or_base(peft_model, "gradient_checkpointing_enable")
        try:
            _call_on_model_or_base(peft_model, "enable_input_require_grads")
        except Exception:
            # Input embeddings already produce grad-enabled activations in some versions.
            pass

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for _, p in trainable)
    return {
        "model": peft_model,
        "lora_r": r,
        "lora_alpha": alpha,
        "alpha_r_ratio": alpha / r,
        "target_modules": target_modules,
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_pct": 100.0 * trainable_params / total_params if total_params else 0.0,
        "gradient_checkpointing_enabled": bool(gradient_checkpointing),
    }


def load_model_for_eval(
    model_ref: str,
    adapter_path: Optional[str],
    *,
    local_files_only: bool = True,
    torch_dtype: torch.dtype = torch.float32,
    device: str = "cpu",
):
    tokenizer, model = load_tokenizer_and_base_model(
        model_ref,
        local_files_only=local_files_only,
        torch_dtype=torch_dtype,
        device=device,
    )
    adapter_loaded = False
    if adapter_path and str(adapter_path).lower() not in ("none", "base", ""):
        from peft import PeftModel

        ap = Path(os.path.expanduser(str(adapter_path)))
        if not ap.is_dir():
            raise FileNotFoundError(f"adapter directory not found: {ap}")
        model = PeftModel.from_pretrained(model, str(ap), is_trainable=False)
        model.to(device)
        adapter_loaded = True
    model.eval()
    if hasattr(model, "generation_config"):
        try:
            model.generation_config.do_sample = False
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None
        except Exception:
            pass
    return tokenizer, model, adapter_loaded


def evaluate_val_loss(
    model,
    features: Sequence[Dict[str, Any]],
    collator: PadCollator,
    *,
    device: str,
    batch_size: int = 2,
    use_autocast_bf16: bool = False,
) -> float:
    if not features:
        raise ValueError("empty validation features")
    loader = DataLoader(list(features), batch_size=batch_size, shuffle=False, collate_fn=collator)
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_examples = 0
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            n = int(batch["input_ids"].shape[0])
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_autocast_bf16):
                outputs = model(**batch)
                loss = outputs.loss
            total_loss += float(loss.detach().float().cpu().item()) * n
            total_examples += n
    if was_training:
        model.train()
    return total_loss / max(1, total_examples)


def generate_text(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    *,
    device: str,
    max_new_tokens: int = 160,
    max_input_tokens: int = 1024,
) -> Dict[str, Any]:
    """Greedy (temperature=0.0, do_sample=False) single-prompt generation."""
    prompt_text = _template_text(tokenizer, messages, add_generation_prompt=True)
    enc = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=int(max_input_tokens),
    )
    input_ids = list(enc["input_ids"])
    if not input_ids:
        raise ValueError("empty prompt ids after tokenization")
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_tensor)
    model.eval()
    with torch.no_grad():
        gen = model.generate(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=int(max_new_tokens),
            pad_token_id=int(tokenizer.pad_token_id),
            eos_token_id=int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None,
            use_cache=True,
        )
    new_tokens = gen[0, input_tensor.shape[1] :].detach().cpu().tolist()
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {
        "raw_output": text,
        "prompt_tokens": len(input_ids),
        "generated_tokens": len(new_tokens),
        "decoding": {
            "temperature": 0.0,
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": int(max_new_tokens),
        },
    }


def greedy_adapter_dtype(device: str) -> torch.dtype:
    if str(device).startswith("cuda"):
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32
