"""
01_prepare_data.py — Clean, concatenate raw .md files, create train/val split.

Usage:
    python scripts/01_prepare_data.py

Reads all .md files from the categorized Astraphosio Dataset folder
(/mnt/d/Projects/Astraphos family/Astraphosio Dataset/), concatenates them,
splits into train (90%) and validation (10%) sets, and writes to data/processed/.
"""

import os
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PROC_DIR = BASE / "data" / "processed"
# Dataset folder — points to the categorized Astraphosio Dataset
RAW_DIR = Path("/mnt/d/Projects/Astraphos family/Astraphosio Dataset")

SPLIT_SEED = 42
TRAIN_FRAC = 0.9

random.seed(SPLIT_SEED)


def gather_text(raw_dir: Path) -> str:
    """Read all .md files, concatenate with newlines."""
    md_files = sorted(raw_dir.rglob("*.md"))
    if not md_files:
        raise FileNotFoundError(
            f"No .md files found in {raw_dir}. "
            "Place some markdown files there first."
        )
    chunks = []
    for fp in md_files:
        text = fp.read_text(encoding="utf-8").strip()
        if text:
            chunks.append(text)
    return "\n\n".join(chunks)


def split_and_save(text: str, train_frac: float) -> None:
    """Split text into train/val and write to processed directory."""
    # Save full corpus (needed for tokenizer training)
    (PROC_DIR / "corpus.txt").write_text(text, encoding="utf-8")

    # Split into sentences, then shuffle at sentence level to preserve word order
    import re
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    random.shuffle(sentences)
    split_idx = max(1, int(len(sentences) * train_frac))

    train_text = " ".join(sentences[:split_idx])
    val_text = " ".join(sentences[split_idx:])

    (PROC_DIR / "train.txt").write_text(train_text, encoding="utf-8")
    (PROC_DIR / "val.txt").write_text(val_text, encoding="utf-8")

    print(f"Corpus: {len(text):,} chars / {len(sentences):,} sentences")
    print(f"Train:  {len(train_text):,} chars / {split_idx:,} sentences")
    print(f"Val:    {len(val_text):,} chars / {len(sentences) - split_idx:,} sentences")


def main():
    os.makedirs(PROC_DIR, exist_ok=True)
    text = gather_text(RAW_DIR)
    split_and_save(text, TRAIN_FRAC)
    print("Data preparation complete.")


if __name__ == "__main__":
    main()
