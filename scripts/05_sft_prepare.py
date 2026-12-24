"""
05_sft_prepare.py — Build chat-formatted SFT examples with loss masking.

Usage:
    python scripts/05_sft_prepare.py

Reads sft_data/chat_examples.jsonl, renders each example using the chat
template, tokenizes, masks assistant tokens for loss computation, and
saves packed sequences to data/processed/ as uint16 arrays.

Loss masking: only assistant-response tokens contribute to the loss,
enabling the model to learn to follow instructions.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm

BASE = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = BASE / "tokenizer"
SFT_DATA_DIR = BASE / "sft_data"
PROC_DIR = BASE / "data" / "processed"

MODEL_PATH = TOKENIZER_DIR / "spm.model"
BLOCK_SIZE = 256  # must match ModelConfig.block_size

IGNORE_INDEX = -100


def load_tokenizer() -> spm.SentencePieceProcessor:
    if not MODEL_PATH.exists():
        print(f"Tokenizer not found at {MODEL_PATH}.", file=sys.stderr)
        sys.exit(1)
    sp = spm.SentencePieceProcessor()
    sp.load(str(MODEL_PATH))
    return sp


def build_example(
    sp: spm.SentencePieceProcessor,
    instruction: str,
    output: str,
    user_input: str = "",
) -> tuple[list[int], list[int]]:
    """
    Build a chat-formatted example with loss masking.

    Template:
      <|user|>{instruction}\n{input}<|end|>
      <|assistant|>{output}<|end|>

    Returns (token_ids, loss_mask) where loss_mask tokens are IGNORE_INDEX
    for user/prompt tokens and the actual token id for assistant tokens.
    """
    user_part = f"<|user|>{instruction}"
    if user_input.strip():
        user_part += f"\n{user_input}"
    user_part += "<|end|>\n"

    assistant_part = f"<|assistant|>{output}<|end|>"

    full_text = user_part + assistant_part
    tokens = sp.encode(full_text, out_type=int)

    # Mask: everything up to and including the first <|assistant|> token is ignored
    assistant_token_id = sp.piece_to_id("<|assistant|>")
    mask = [IGNORE_INDEX] * len(tokens)

    # Find the assistant marker position
    try:
        # Find first occurrence of assistant token
        assist_idx = tokens.index(assistant_token_id)
        # Everything from assistant token onward is trained
        for i in range(assist_idx, len(tokens)):
            mask[i] = tokens[i]
    except ValueError:
        # Should not happen if the template is correct
        mask = tokens[:]

    return tokens, mask


def pack_sequences(
    token_ids: list[int],
    loss_mask: list[int],
    block_size: int,
) -> tuple[list[int], list[int]]:
    """
    Pack token sequences into fixed-length blocks. Shorter sequences are
    padded with <pad> (id=0) and masked with IGNORE_INDEX.
    """
    n_pad = (block_size - len(token_ids) % block_size) % block_size
    token_ids = token_ids + [0] * n_pad
    loss_mask = loss_mask + [IGNORE_INDEX] * n_pad

    return token_ids, loss_mask


def main():
    sp = load_tokenizer()
    jsonl_path = SFT_DATA_DIR / "chat_examples.jsonl"

    if not jsonl_path.exists():
        print(f"SFT data not found at {jsonl_path}", file=sys.stderr)
        sys.exit(1)

    all_tokens = []
    all_masks = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            example = json.loads(line)
            instruction = example.get("instruction", "")
            user_input = example.get("input", "")
            output = example.get("output", "")

            tokens, mask = build_example(sp, instruction, output, user_input)
            tokens, mask = pack_sequences(tokens, mask, BLOCK_SIZE)
            all_tokens.extend(tokens)
            all_masks.extend(mask)

    # Save as uint16 arrays
    os.makedirs(PROC_DIR, exist_ok=True)

    arr_tokens = np.array(all_tokens, dtype=np.uint16)
    arr_masks = np.array(all_masks, dtype=np.int16)

    fp_tokens = np.memmap(
        str(PROC_DIR / "sft_tokens.bin"),
        dtype=np.uint16, mode="w+", shape=arr_tokens.shape,
    )
    fp_tokens[:] = arr_tokens
    fp_tokens.flush()
    del fp_tokens

    fp_masks = np.memmap(
        str(PROC_DIR / "sft_masks.bin"),
        dtype=np.int16, mode="w+", shape=arr_masks.shape,
    )
    fp_masks[:] = arr_masks
    fp_masks.flush()
    del fp_masks

    np.save(str(PROC_DIR / "sft_tokens.npy"), arr_tokens.shape)
    np.save(str(PROC_DIR / "sft_masks.npy"), arr_masks.shape)

    n_examples = sum(1 for _ in open(jsonl_path, "r") if _.strip())
    print(f"SFT data prepared: {n_examples} examples -> {len(all_tokens)} tokens")


if __name__ == "__main__":
    main()
