"""
04_pretrain.py — Next-token pretraining loop for Astrasphosio.

Usage:
    python scripts/04_pretrain.py [--device cpu]

Trains the model from scratch on tokenized .bin files. Supports CPU fallback,
mixed precision, gradient accumulation, cosine LR schedule, early stopping.
"""

import os
import sys
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# Add parent to path so we can import config and model
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from config import ModelConfig, TrainConfig
from model.gpt import GPT, _get_device


class DataLoader:
    """Lightweight data loader with pre-opened memmap and pinned memory."""

    def __init__(
        self, split: str, config: TrainConfig, model_config: ModelConfig, device: torch.device
    ):
        self.config = config
        self.model_config = model_config
        self.device = device
        self.data = np.memmap(
            str(BASE / "data" / "processed" / f"{split}.bin"),
            dtype=np.uint16, mode="r",
        )
        self.n_tokens = len(self.data)

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        bs = self.config.batch_size
        T = self.model_config.block_size
        ix = torch.randint(self.n_tokens - T, (bs,))
        x = torch.stack([
            torch.from_numpy(self.data[i:i + T].astype(np.int64)) for i in ix
        ])
        y = torch.stack([
            torch.from_numpy(self.data[i + 1:i + 1 + T].astype(np.int64)) for i in ix
        ])
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        return x, y


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    config: TrainConfig,
    loaders: dict[str, DataLoader],
) -> dict[str, float]:
    """Compute average loss over eval_iters batches for train and val."""
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(config.eval_iters)
        loader = loaders[split]
        for k in range(config.eval_iters):
            X, Y = loader.get_batch()
            with torch.amp.autocast("cuda", enabled=config.mixed_precision and loader.device.type == "cuda"):
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def configure_optimizer(
    model: nn.Module, config: TrainConfig,
) -> torch.optim.AdamW:
    """AdamW with per-parameter-group weight decay (decay on weights, not biases/norms)."""
    decay_params = []
    no_decay_params = []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in pname or "norm" in pname or "ln" in pname:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=config.betas)


def get_lr(it: int, config: TrainConfig) -> float:
    """Cosine LR schedule with linear warmup."""
    if it < config.warmup_steps:
        return config.learning_rate * it / max(1, config.warmup_steps)
    if it > config.max_steps:
        return config.min_lr
    progress = (it - config.warmup_steps) / max(
        1, config.max_steps - config.warmup_steps
    )
    return config.min_lr + 0.5 * (config.learning_rate - config.min_lr) * (
        1 + math.cos(math.pi * progress)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto")
    parser.add_argument("--compile", action="store_true", help="torch.compile model (CUDA only, may fail on some configs)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint")
    # --- Model size / architecture ---
    parser.add_argument("--model_size", type=str, default=None,
                        help="Model size preset, e.g. '100m', '1b', '2b'. Overrides n_embd/n_layer/n_head/vocab_size.")
    parser.add_argument("--block_size", type=int, default=None,
                        help="Context window size in tokens (e.g. 512, 1024, 2048, 4096).")
    # --- Thinking / generation limits ---
    parser.add_argument("--can_it_think", action="store_true",
                        help="Enable thinking/reasoning mode (<thinking>...</thinking> tokens).")
    parser.add_argument("--max_thinking_tokens", type=int, default=128,
                        help="Max tokens for the thinking phase.")
    parser.add_argument("--max_output_tokens", type=int, default=256,
                        help="Max tokens the model can generate per response.")
    args = parser.parse_args()

    # Build model config from CLI args.
    model_config = ModelConfig(
        model_size=args.model_size,
        block_size=args.block_size if args.block_size is not None else 256,
        can_it_think=args.can_it_think,
        max_thinking_tokens=args.max_thinking_tokens,
        max_output_tokens=args.max_output_tokens,
    )
    train_config = TrainConfig()

    if args.device != "auto":
        device_str = args.device
    else:
        device_str = _get_device()

    device = torch.device(device_str)
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(train_config.seed)

    # Validate that tokenized data exists
    for split in ("train", "val"):
        bin_path = BASE / "data" / "processed" / f"{split}.bin"
        if not bin_path.exists():
            print(f"Missing {bin_path}. Run 03_tokenize_dataset.py first.",
                  file=sys.stderr)
            sys.exit(1)

    model = GPT(model_config).to(device)
    if args.compile and device.type == "cuda":
        print("Compiling model with torch.compile ...")
        model = torch.compile(model)

    optimizer = configure_optimizer(model, train_config)

    # Use fused AdamW on CUDA (much faster optimizer step)
    if device.type == "cuda":
        for pg in optimizer.param_groups:
            pg["fused"] = True

    scaler = torch.amp.GradScaler("cuda", enabled=(train_config.mixed_precision and device.type == "cuda"))

    os.makedirs(BASE / "checkpoints", exist_ok=True)

    start_step = 0
    best_val_loss = float("inf")
    steps_no_improve = 0

    latest_ckpt = BASE / "checkpoints" / "pretrain_latest.pt"

    if args.resume:
        ckpt_path = latest_ckpt if latest_ckpt.exists() else BASE / train_config.pretrain_checkpoint
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = ckpt["step"] + 1
            best_val_loss = ckpt.get("val_loss", float("inf"))
            steps_no_improve = ckpt.get("steps_no_improve", 0)
            print(f"Resumed from step {ckpt['step']} ({ckpt_path.name})")
        else:
            print(f"No checkpoint found; starting from scratch")

    # Data loaders (open memmap once, reuse)
    train_loader = DataLoader("train", train_config, model_config, device)
    val_loader = DataLoader("val", train_config, model_config, device)
    loaders = {"train": train_loader, "val": val_loader}

    # Progress bar
    pbar = tqdm(range(start_step, train_config.max_steps), desc="Pretrain", initial=start_step, total=train_config.max_steps)
    for step in pbar:
        lr = get_lr(step, train_config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation loop
        optimizer.zero_grad()
        total_loss = 0.0
        for micro_step in range(train_config.gradient_accumulation_steps):
            X, Y = train_loader.get_batch()
            with torch.amp.autocast("cuda", enabled=train_config.mixed_precision and device.type == "cuda"):
                _, loss = model(X, Y)
            loss = loss / train_config.gradient_accumulation_steps
            scaler.scale(loss).backward()
            total_loss += loss.item()

        # Gradient clipping
        if train_config.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        # Logging
        if step % train_config.log_interval == 0:
            pbar.set_postfix({
                "loss": f"{total_loss:.4f}",
                "lr": f"{lr:.2e}",
            })

        # Evaluation
        if step > 0 and step % train_config.eval_interval == 0:
            losses = estimate_loss(model, train_config, loaders)
            val_loss = losses["val"]
            train_loss = losses["train"]
            tqdm.write(
                f"Step {step:>6d} | train loss {train_loss:.4f} | "
                f"val loss {val_loss:.4f} | lr {lr:.2e}"
            )

            # Always save latest checkpoint (for resume)
            latest_ckpt_data = {
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "steps_no_improve": steps_no_improve,
                "model_config": model_config,
                "train_config": train_config,
            }
            torch.save(latest_ckpt_data, latest_ckpt)

            # Save best checkpoint only on improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                steps_no_improve = 0
                torch.save(latest_ckpt_data, BASE / train_config.pretrain_checkpoint)
                tqdm.write(f"  → Saved best checkpoint (val loss {val_loss:.4f})")
            else:
                steps_no_improve += 1
                if steps_no_improve >= train_config.early_stop_patience:
                    tqdm.write(
                        f"Early stopping after {steps_no_improve} evals without "
                        f"improvement."
                    )
                    break

    pbar.close()
    print("Pretraining complete.")


if __name__ == "__main__":
    main()
