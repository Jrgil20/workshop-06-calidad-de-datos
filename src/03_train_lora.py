#!/usr/bin/env python3
"""EXP-06 Stage 2: deterministic BF16 LoRA SFT with assistant-only masking (labels=-100),
cosine schedule, warmup 15, effective batch 16, eval every 20 steps, patience 2, max 3 epochs."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from exp06_common import (  # noqa: E402
    atomic_write_json,
    cuda_peak_gib,
    git_commit,
    load_config,
    now_iso,
    peak_rss_gib,
    reset_cuda_peak,
    resolve_paths,
    resolve_student_model,
    set_global_seed,
)
from exp06_training import (  # noqa: E402
    apply_lora_and_freeze,
    build_collator,
    build_tokenized_dataset,
    evaluate_val_loss,
    load_tokenizer_and_base_model,
    load_validated_rows,
)

DEFAULT_CONFIG = SRC_DIR.parent / "config" / "exp06_config.yaml"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--dataset", required=True, choices=["d1", "d2", "d3"])
    p.add_argument("--output", default=None)
    p.add_argument("--adapter-dir", default=None, help="override adapters root directory")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--train-file", default=None)
    p.add_argument("--val-file", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--val-max-rows", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-every-steps", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _resolve_output_path(output: Optional[str], dataset: str, config: Dict[str, Any], paths: Dict[str, Path]) -> Path:
    if output:
        p = Path(os.path.expanduser(output))
        if not p.is_absolute():
            p = paths["root"] / p
        return p
    return paths["adapters_dir"] / f"lora_{dataset}"


def _get_cosine_scheduler(optimizer, warmup_steps: int, total_steps: int):
    try:
        from transformers import get_cosine_schedule_with_warmup

        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(warmup_steps),
            num_training_steps=max(1, int(total_steps)),
        )
    except Exception:
        import torch.optim.lr_scheduler as lr_scheduler

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        return lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)

    paths = resolve_paths(config, data_dir=args.data_dir, adapters_dir=args.adapter_dir)
    out_dir = _resolve_output_path(args.output, args.dataset, config, paths)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    lora_cfg = train_cfg.get("lora", {})
    max_epochs = int(args.max_epochs if args.max_epochs is not None else (train_cfg.get("smoke_max_epochs", 1) if args.smoke else train_cfg.get("max_epochs", 3)))
    if max_epochs < 1 or max_epochs > int(train_cfg.get("max_epochs", 3)):
        raise ValueError(f"max_epochs={max_epochs} violates max 3 epochs gate")
    eval_every = int(args.eval_every_steps if args.eval_every_steps is not None else train_cfg.get("eval_every_steps", 20))
    patience = int(train_cfg.get("patience", 2))
    warmup_steps = int(train_cfg.get("warmup_steps", 15))
    lr = float(train_cfg.get("learning_rate", 2e-4))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    bs = int(train_cfg.get("per_device_train_batch_size", 2))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 8))
    eff_batch = int(train_cfg.get("effective_batch_size", 16))
    if bs * grad_accum != eff_batch:
        raise ValueError(
            f"effective batch mismatch: {bs} * {grad_accum} != {eff_batch}"
        )
    max_seq_len = int(train_cfg.get("max_seq_len", config.get("student", {}).get("max_seq_len", 1024)))
    val_batch_size = int(train_cfg.get("val_loss_batch_size", 2))
    bf16_requested = bool(train_cfg.get("bf16", True))
    gradient_checkpointing = bool(train_cfg.get("gradient_checkpointing", True))
    alpha_r_max = float(train_cfg.get("alpha_r_max", 2.0))

    # Resolve dataset files.
    if args.train_file:
        train_path = Path(args.train_file)
        if not train_path.is_absolute():
            train_path = paths["root"] / train_path
    else:
        curated = paths["curated_dir"] / f"{args.dataset}.jsonl"
        raw = paths["raw_dir"] / f"{args.dataset}_raw.jsonl"
        train_path = curated if curated.exists() else raw
    if not train_path.exists():
        raise FileNotFoundError(f"training dataset not found: {train_path}")
    train_rows = load_validated_rows(train_path)
    if args.smoke:
        smoke_rows = int(train_cfg.get("smoke_max_rows", 60))
        limit = args.max_rows if args.max_rows is not None else smoke_rows
    else:
        limit = args.max_rows
    if limit is not None:
        train_rows = train_rows[: max(0, int(limit))]
    if not train_rows:
        raise ValueError("empty training dataset after row limit")

    if args.val_file:
        val_path = Path(args.val_file)
        if not val_path.is_absolute():
            val_path = paths["root"] / val_path
    else:
        val_path = paths["val_path"]
    if not val_path.exists():
        raise FileNotFoundError(f"validation dataset not found: {val_path}")
    val_rows = load_validated_rows(val_path)
    if args.val_max_rows is not None:
        val_rows = val_rows[: max(0, int(args.val_max_rows))]
    if not val_rows:
        raise ValueError("empty validation dataset")

    # Resolve model path and precision/device.
    resolved = resolve_student_model(config, args.model, allow_download=args.allow_download)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    bf16_used = False
    precision_fallback_reason = None
    if device.startswith("cuda") and cuda_available:
        if bf16_requested and torch.cuda.is_bf16_supported():
            torch_dtype = torch.bfloat16
            bf16_used = True
        elif bf16_requested:
            torch_dtype = torch.float32
            precision_fallback_reason = "cuda_bf16_unsupported"
        else:
            torch_dtype = torch.float16
    else:
        device = "cpu"
        torch_dtype = torch.float32
        if bf16_requested:
            precision_fallback_reason = "cpu_device_fp32_fallback"

    tokenizer, base_model = load_tokenizer_and_base_model(
        resolved["model"],
        local_files_only=bool(resolved["local_files_only"]),
        torch_dtype=torch_dtype,
        device=device,
    )

    # Tokenize and verify assistant-only masking on all training examples.
    train_features, mask_verification = build_tokenized_dataset(tokenizer, train_rows, max_seq_len)
    val_features, _val_mask_verification = build_tokenized_dataset(tokenizer, val_rows, max_seq_len)
    collator = build_collator(tokenizer, assert_masking=True)

    lora_info = apply_lora_and_freeze(
        base_model,
        lora_cfg,
        gradient_checkpointing=gradient_checkpointing,
        alpha_r_max=alpha_r_max,
    )
    model = lora_info["model"]
    model.to(device)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    steps_per_epoch = math.ceil(math.ceil(len(train_features) / bs) / grad_accum)
    planned_total_steps = max(1, steps_per_epoch * max_epochs)
    scheduler = _get_cosine_scheduler(optimizer, warmup_steps, planned_total_steps)
    if args.max_steps is not None:
        max_steps = max(1, int(args.max_steps))
    else:
        max_steps = planned_total_steps

    reset_cuda_peak()
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    loader = DataLoader(
        train_features,
        batch_size=bs,
        shuffle=True,
        generator=train_generator,
        collate_fn=collator,
        drop_last=False,
    )
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    best_eval_loss: Optional[float] = None
    best_step: Optional[int] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    evals_without_improvement = 0
    early_stopped = False
    early_stop_epoch: Optional[int] = None
    early_stop_step: Optional[int] = None
    global_step = 0
    train_loss_series: List[Dict[str, Any]] = []
    eval_loss_series: List[Dict[str, Any]] = []
    window_loss_sum = 0.0
    window_micro_count = 0
    last_logged_step = 0

    stop_training = False
    for epoch_idx in range(1, max_epochs + 1):
        if stop_training:
            break
        n_batches = len(loader)
        accum_count = 0
        epoch_loss_sum = 0.0
        epoch_loss_count = 0
        for batch_idx, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=bf16_used):
                outputs = model(**batch)
                loss = outputs.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {global_step + 1}: {loss.item()}")
            raw_loss = float(loss.detach().float().cpu().item())
            (loss / grad_accum).backward()
            accum_count += 1
            window_loss_sum += raw_loss
            window_micro_count += 1
            epoch_loss_sum += raw_loss
            epoch_loss_count += 1
            is_last_batch = batch_idx == n_batches
            if accum_count >= grad_accum or is_last_batch:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1
                epoch_progress = epoch_idx - 1 + batch_idx / max(1, n_batches)
                should_eval = (
                    global_step % eval_every == 0
                    or is_last_batch
                    or global_step >= max_steps
                )
                if should_eval:
                    val_loss = evaluate_val_loss(
                        model,
                        val_features,
                        collator,
                        device=device,
                        batch_size=val_batch_size,
                        use_autocast_bf16=bf16_used,
                    )
                    avg_window_loss = window_loss_sum / max(1, window_micro_count)
                    current_lr = float(scheduler.get_last_lr()[0]) if hasattr(scheduler, "get_last_lr") else float(lr)
                    train_loss_series.append({
                        "step": int(global_step),
                        "epoch": round(epoch_progress, 4),
                        "loss": avg_window_loss,
                        "lr": current_lr,
                    })
                    eval_loss_series.append({
                        "step": int(global_step),
                        "epoch": round(epoch_progress, 4),
                        "eval_loss": float(val_loss),
                    })
                    window_loss_sum = 0.0
                    window_micro_count = 0
                    improved = best_eval_loss is None or val_loss < best_eval_loss - 1e-9
                    if improved:
                        best_eval_loss = float(val_loss)
                        best_step = int(global_step)
                        evals_without_improvement = 0
                        best_state = {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                            if "lora_" in k
                        }
                    else:
                        evals_without_improvement += 1
                    print(
                        f"[train {args.dataset}] step={global_step} epoch={epoch_progress:.2f} "
                        f"train_loss={avg_window_loss:.4f} eval_loss={val_loss:.4f} "
                        f"best_eval_loss={best_eval_loss:.4f} bad_evals={evals_without_improvement}",
                        flush=True,
                    )
                    if evals_without_improvement >= patience:
                        early_stopped = True
                        early_stop_epoch = int(epoch_idx)
                        early_stop_step = int(global_step)
                        stop_training = True
                        break
                if global_step >= max_steps:
                    stop_training = True
                    break
        if stop_training:
            break
        if global_step == last_logged_step:
            break
        last_logged_step = global_step

    # Restore best adapter state if we captured one.
    restored_best = False
    if best_state is not None:
        model.load_state_dict(
            {k: v.to(device) for k, v in best_state.items()},
            strict=False,
        )
        restored_best = True

    wall_time_sec = time.perf_counter() - started
    peak_rss = peak_rss_gib()
    peak_cuda = cuda_peak_gib()

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))

    final_step = global_step
    if early_stopped:
        final_epoch = early_stop_epoch
    else:
        final_epoch = min(max_epochs, math.ceil(final_step / max(1, steps_per_epoch))) if final_step else max_epochs
    train_loss_scalar = train_loss_series[-1]["loss"] if train_loss_series else None
    eval_loss_scalar = eval_loss_series[-1]["eval_loss"] if eval_loss_series else None
    metrics = {
        "experiment": "EXP-06",
        "stage": "train",
        "generated_at": now_iso(),
        "run_id": args.dataset,
        "dataset": args.dataset,
        "seed": seed,
        "git_commit": git_commit(paths["root"]),
        "dry_run": bool(args.dry_run),
        "smoke": bool(args.smoke),
        "model": resolved["model"],
        "model_id": resolved["model_id"],
        "model_source": resolved["source"],
        "model_local_files_only": bool(resolved["local_files_only"]),
        "device": device,
        "gpu_name": gpu_name,
        "precision": {
            "bfloat16_requested": bf16_requested,
            "bfloat16_used": bool(bf16_used),
            "torch_dtype": str(torch_dtype).replace("torch.", ""),
            "autocast_enabled": bool(bf16_used),
            "fallback_reason": precision_fallback_reason,
        },
        "hyperparameters": {
            "lora_r": int(lora_cfg.get("r", 16)),
            "lora_alpha": int(lora_cfg.get("alpha", 32)),
            "lora_dropout": float(lora_cfg.get("dropout", 0.05)),
            "target_modules": list(lora_cfg.get("target_modules", [])),
            "alpha_r_ratio": float(lora_info["alpha_r_ratio"]),
            "optimizer": str(train_cfg.get("optimizer", "AdamW")),
            "learning_rate": lr,
            "lr_scheduler": str(train_cfg.get("lr_scheduler", "cosine")),
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "per_device_train_batch_size": bs,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": eff_batch,
            "max_epochs": max_epochs,
            "max_seq_len": max_seq_len,
            "eval_every_steps": eval_every,
            "patience": patience,
            "gradient_checkpointing": gradient_checkpointing,
            "planned_total_steps": planned_total_steps,
            "max_steps_override": args.max_steps,
        },
        "model_params": {
            "trainable": lora_info["trainable_params"],
            "total": lora_info["total_params"],
            "trainable_pct": lora_info["trainable_pct"],
        },
        "dataset_rows": len(train_rows),
        "train_file": str(train_path),
        "val_rows_used": len(val_rows),
        "val_file": str(val_path),
        "global_steps": final_step,
        "train_loss": train_loss_scalar,
        "eval_loss": eval_loss_scalar,
        "train_loss_series": train_loss_series,
        "eval_loss_series": eval_loss_series,
        "best_eval_loss": best_eval_loss,
        "best_step": best_step,
        "restored_best_checkpoint": restored_best,
        "early_stopped": bool(early_stopped),
        "early_stop_epoch": early_stop_epoch if early_stopped else final_epoch,
        "early_stop_step": early_stop_step,
        "evals_without_improvement": evals_without_improvement,
        "masking_verification": mask_verification,
        "peak_cuda_gib": peak_cuda,
        "peak_rss_gib": peak_rss,
        "wall_time_sec": wall_time_sec,
        "adapter_output_dir": str(out_dir),
    }
    training_args = {
        "config_path": config.get("_config_path"),
        "dataset": args.dataset,
        "model": resolved["model"],
        "output_dir": str(out_dir),
        "hyperparameters": metrics["hyperparameters"],
        "precision": metrics["precision"],
        "seed": seed,
        "smoke": bool(args.smoke),
        "dry_run": bool(args.dry_run),
    }
    trainer_state = {
        "global_step": final_step,
        "epoch": final_epoch,
        "best_eval_loss": best_eval_loss,
        "best_step": best_step,
        "early_stopped": bool(early_stopped),
        "early_stop_epoch": early_stop_epoch,
        "train_loss_series": train_loss_series,
        "eval_loss_series": eval_loss_series,
        "log_history": [
            {"step": a["step"], "train_loss": a["loss"], "eval_loss": b["eval_loss"], "lr": a["lr"]}
            for a, b in zip(train_loss_series, eval_loss_series)
        ],
    }
    atomic_write_json(out_dir / "training_args.json", training_args)
    atomic_write_json(out_dir / "trainer_state.json", trainer_state)
    atomic_write_json(out_dir / "training_metrics.json", metrics)
    print(json.dumps({
        "training_metrics": str(out_dir / "training_metrics.json"),
        "steps": final_step,
        "masking_verification": {
            "assistant_only_loss": mask_verification["assistant_only_loss"],
            "checked_examples": mask_verification["checked_examples"],
        },
        "early_stopped": early_stopped,
        "early_stop_epoch": metrics["early_stop_epoch"],
        "train_loss": train_loss_scalar,
        "eval_loss": eval_loss_scalar,
        "peak_rss_gib": peak_rss,
        "wall_time_sec": wall_time_sec,
        "dry_run": bool(args.dry_run),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
