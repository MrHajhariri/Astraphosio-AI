"""
06_sft_train.py — Lightweight supervised fine-tuning on chat data.

Usage:
    python scripts/06_sft_train.py [--device cpu]

Loads the pretrained checkpoint from 04_pretrain.py and fine-tunes on
the prepared SFT data with loss masking (only assistant tokens count
toward the loss).
"""

import os
import sys
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from config import ModelConfig, TrainConfig
from model.gpt import GPT, _get_device

IGNORE_INDEX = -100


class SFTDataLoader:
    """Lightweight SFT data loader with pre-opened memmap and pinned memory."""

    def __init__(
        self, config: TrainConfig, model_config: ModelConfig, device: torch.device,
    ):
        self.config = config
        self.model_config = model_config
        self.device = device
        self.tokens_data = np.memmap(
            str(BASE / "data" / "processed" / "sft_tokens.bin"),
            dtype=np.uint16, mode="r",
        )
        self.masks_data = np.memmap(
            str(BASE / "data" / "processed" / "sft_masks.bin"),
            dtype=np.int16, mode="r",
        )
        self.block_size = model_config.block_size
        self.n_blocks = len(self.tokens_data) // self.block_size

    def get_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        bs = self.config.sft_batch_size
        T = self.block_size
        ix = torch.randint(0, self.n_blocks, (bs,))
        x = torch.stack([
            torch.from_numpy(
                self.tokens_data[i.item() * T:(i.item() + 1) * T].astype(np.int64)
            ) for i in ix
        ])
        y = torch.stack([
            torch.from_numpy(
                self.masks_data[i.item() * T:(i.item() + 1) * T].astype(np.int64)
            ) for i in ix
        ])
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        return x, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model_config = ModelConfig()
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

    latest_ckpt = BASE / "checkpoints" / "pretrain_latest.pt"
    best_ckpt = BASE / train_config.pretrain_checkpoint
    ckpt_path = latest_ckpt if latest_ckpt.exists() else best_ckpt

    if not ckpt_path.exists():
        print(f"Pretrained checkpoint not found. Run 04_pretrain.py first.", file=sys.stderr)
        sys.exit(1)

    model = GPT(model_config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded pretrained checkpoint from step {ckpt['step']}")

    # Optimizer (lower LR for fine-tuning)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.sft_learning_rate,
        betas=train_config.betas,
        weight_decay=train_config.weight_decay,
        fused=(device.type == "cuda"),
    )
    scaler = GradScaler(enabled=(train_config.mixed_precision and device.type == "cuda"))

    os.makedirs(BASE / "checkpoints", exist_ok=True)

    # Data loader
    sft_loader = SFTDataLoader(train_config, model_config, device)
    total_steps = train_config.sft_epochs * max(
        1, sft_loader.n_blocks // (train_config.sft_batch_size * train_config.sft_gradient_accumulation_steps)
    )

    best_loss = float("inf")
    step = 0

    pbar = tqdm(range(total_steps), desc="SFT")
    for step in pbar:
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0

        for micro_step in range(train_config.sft_gradient_accumulation_steps):
            X, Y = sft_loader.get_batch()
            with autocast(enabled=train_config.mixed_precision and device.type == "cuda"):
                _, loss = model(X, Y)
            loss = loss / train_config.sft_gradient_accumulation_steps
            scaler.scale(loss).backward()
            total_loss += loss.item()

        if train_config.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        pbar.set_postfix({"loss": f"{total_loss:.4f}"})

    # Save final SFT checkpoint
    ckpt = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_config": model_config,
        "train_config": train_config,
    }
    torch.save(ckpt, BASE / train_config.sft_checkpoint)
    print(f"SFT complete. Checkpoint saved to {train_config.sft_checkpoint}")


if __name__ == "__main__":
    main()
