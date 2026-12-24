"""
02_train_tokenizer.py — Train a SentencePiece BPE tokenizer on the corpus.

Usage:
    python scripts/02_train_tokenizer.py

Trains on data/processed/corpus.txt and saves model/vocab to tokenizer/.
The tokenizer is trained with special tokens reserved for chat templating.
Vocab size is a tradeoff: smaller = fewer embedding parameters but more
aggressive compression of rare words. 8000 is a good default for small
English corpora (a few MB).
"""

import os
import sys
from pathlib import Path

import sentencepiece as spm

BASE = Path(__file__).resolve().parent.parent
CORPUS = BASE / "data" / "processed" / "corpus.txt"
TOKENIZER_DIR = BASE / "tokenizer"

# Special tokens — must match what the model and chat scripts expect
SPECIAL_TOKENS = [
    "<|user|>",     # user turn marker
    "<|assistant|>",# assistant turn marker
    "<|end|>",      # end-of-turn marker (also used as stop token)
    "<thinking>",   # start of model reasoning/thinking phase
    "</thinking>",  # end of model reasoning/thinking phase
]

SPECIAL_TOKEN_STR = ",".join(SPECIAL_TOKENS)

VOCAB_SIZE = 8000  # see README for tradeoff discussion


def main():
    if not CORPUS.exists():
        print(
            f"Corpus not found at {CORPUS}. Run 01_prepare_data.py first.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(TOKENIZER_DIR, exist_ok=True)

    model_prefix = str(TOKENIZER_DIR / "spm")
    spm.SentencePieceTrainer.train(
        input=str(CORPUS),
        model_prefix=model_prefix,
        vocab_size=VOCAB_SIZE,
        character_coverage=1.0,
        model_type="bpe",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        user_defined_symbols=SPECIAL_TOKEN_STR,
    )

    print(f"Tokenizer trained: {TOKENIZER_DIR / 'spm.model'}")
    print(f"  Vocab size: {VOCAB_SIZE}")
    print(f"  Special tokens: {SPECIAL_TOKENS}")


if __name__ == "__main__":
    main()
