"""
03_tokenize_dataset.py — Tokenize train.txt and val.txt into uint16 memmap arrays.

Usage:
    python scripts/03_tokenize_dataset.py

Reads text files from data/processed/, tokenizes with SentencePiece,
and writes uint16 memmap .bin files to data/processed/. These can be
loaded efficiently during training without holding everything in RAM.
"""

import os
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm

BASE = Path(__file__).resolve().parent.parent
PROC_DIR = BASE / "data" / "processed"
TOKENIZER_DIR = BASE / "tokenizer"

MODEL_PATH = TOKENIZER_DIR / "spm.model"
BLOCK_SIZE = 256  # must match ModelConfig.block_size


def load_tokenizer() -> spm.SentencePieceProcessor:
    if not MODEL_PATH.exists():
        print(f"Tokenizer not found at {MODEL_PATH}. Run 02_train_tokenizer.py first.",
              file=sys.stderr)
        sys.exit(1)
    sp = spm.SentencePieceProcessor()
    sp.load(str(MODEL_PATH))
    return sp


def tokenize_file(sp: spm.SentencePieceProcessor, txt_path: Path) -> np.ndarray:
    """Tokenize a text file and return uint16 array."""
    text = txt_path.read_text(encoding="utf-8")
    ids = sp.encode(text, out_type=int)
    arr = np.array(ids, dtype=np.uint16)
    print(f"  {txt_path.name}: {len(text):,} chars → {len(arr):,} tokens")
    return arr


def save_memmap(arr: np.ndarray, path: Path) -> None:
    """Save as a uint16 memmap .bin file with a companion .npy header for shape."""
    fp = np.memmap(str(path), dtype=np.uint16, mode="w+", shape=arr.shape)
    fp[:] = arr
    fp.flush()
    del fp
    # Save shape metadata so we can reconstruct on load
    np.save(str(path.with_suffix(".npy")), arr.shape)
    print(f"  Saved {path}")


def main():
    sp = load_tokenizer()
    os.makedirs(PROC_DIR, exist_ok=True)

    for split in ("train", "val"):
        txt_path = PROC_DIR / f"{split}.txt"
        if not txt_path.exists():
            print(f"  Skipping {split}: {txt_path} not found")
            continue
        arr = tokenize_file(sp, txt_path)
        save_memmap(arr, PROC_DIR / f"{split}.bin")

    print("Tokenization complete.")


if __name__ == "__main__":
    main()
