# Astraphosio — Tiny GPT-Style Language Model

A minimal decoder-only transformer (10–30M parameters) written from scratch in
PyTorch, trained on plain-English markdown data. Designed to run on a single
consumer laptop GPU with 2GB VRAM (NVIDIA MX450).

**Default config:** `vocab_size=8000, n_embd=384, n_layer=8, n_head=6, block_size=256`
→ **~17.2M parameters** (weight-tied). See `config.py` for the full arithmetic.

## Requirements

- Python 3.10+
- PyTorch (>=2.0.0), SentencePiece, NumPy, tqdm
- NVIDIA GPU with 2GB+ VRAM recommended; CPU works but is slower

## Setup

```bash
pip install -r requirements.txt
```

## Execution (in order)

**Step 1 — Prepare data:** Concatenate `.md` files from `data/raw/`, split into train/val.

```bash
python scripts/01_prepare_data.py
```

Drop more `.md` files into `data/raw/` and rerun to expand the corpus.

**Step 2 — Train tokenizer:** Train a SentencePiece BPE tokenizer (vocab size 8000).

```bash
python scripts/02_train_tokenizer.py
```

**Step 3 — Tokenize dataset:** Convert text to uint16 memmap arrays.

```bash
python scripts/03_tokenize_dataset.py
```

**Step 4 — Pretrain:** Train the GPT model from scratch on next-token prediction.

```bash
python scripts/04_pretrain.py
```

**Step 5 — Prepare SFT data:** Build chat-formatted examples with loss masking.

```bash
python scripts/05_sft_prepare.py
```

**Step 6 — SFT train:** Fine-tune on the chat data.

```bash
python scripts/06_sft_train.py
```

**Step 7 — Chat:** Interactive CLI REPL.

```bash
python scripts/07_chat.py
python scripts/07_chat.py --json          # encourage JSON responses
python scripts/07_chat.py --device cpu    # force CPU inference
```

## Hardware Notes (MX450 2GB)

- **Batch size:** 8 with 8 gradient accumulation steps → effective batch 64.
- **Mixed precision:** Enabled by default (`torch.cuda.amp`), reduces VRAM ~30-40%.
- **If you hit CUDA OOM:** Lower `batch_size` to 4, increase `gradient_accumulation_steps`
  to 16, or set `--device cpu`.
- **Expected runtime:** ~1–2 hours for 10K pretrain steps on MX450; SFT takes ~5–10
  minutes. CPU training will be ~5-10x slower but still feasible for the tiny model.

## Overfitting Mitigation

Since the dataset is small (a few hundred KB to a few MB), these measures are in place:

- **Dropout (0.1):** Applied in attention, MLP, and after embedding.
- **Weight decay (0.1):** Regularizes large weights.
- **Early stopping:** Patience of 10 eval checks without val loss improvement.
- **Small model:** 17M params is modest relative to typical datasets; further reduce
  `n_embd` or `n_layer` if overfitting persists.
- **Data shuffling:** Character-level shuffle during train/val split (01_prepare_data.py).
  For a more natural token-level shuffle, the `get_batch` function already samples
  random contiguous chunks.

## Adding More Data

Place additional `.md` files in `data/raw/` and re-run steps 1–4. The pipeline
handles arbitrary numbers of files. For best results, use clean English prose
without excessive special characters.

## Tokenizer Vocab Size Tradeoff

- **8000 tokens:** Good default for small English corpora (a few MB). Embedding
  table = 8000 × 384 = 3.07M parameters. Leaves room for coverage of common words.
- **Smaller (4000):** Fewer embedding params, more aggressive compression, may
  fragment rare words too much.
- **Larger (16000):** Better tokenization quality but adds ~3M more embedding
  parameters. Can be tight on 2GB VRAM.

## Project Structure

```
astrasphosio/
├── config.py              # ModelConfig + TrainConfig dataclasses
├── model/gpt.py           # Full GPT implementation
├── data/raw/              # Drop .md files here
├── data/processed/        # Generated: corpus, tokenized .bin files
├── tokenizer/             # Generated: spm.model, spm.vocab
├── scripts/               # All pipeline scripts (01-07)
├── sft_data/              # Chat examples for fine-tuning
└── checkpoints/           # Generated model weights
```
