# Astraphosio — GPT-Style Language Model (10M–2B Parameters)

A minimal decoder-only transformer written from scratch in PyTorch, trained on categorized markdown data. Supports model sizes from 10M to 2B parameters, thinking/reasoning mode, hybrid AI toggle, and Colab training with Google Drive checkpoint saving.

**Repos:**
- **AI code:** https://github.com/MrHajhariri/Astraphosio-AI.git
- **Dataset:** https://github.com/MrHajhariri/Astraphosio-Dataset.git

---

## Features

| Feature | Description |
|---------|-------------|
| **Model sizes** | `10m`, `50m`, `100m`, `300m`, `500m`, `1b`, `2b` via `--model_size` flag (m = million, b = billion) |
| **Configurable context** | `--block_size 512` / `1024` / `2048` / `4096` tokens |
| **Thinking mode** | `--can_it_think` — model emits `<thinking>...</thinking>` before answering |
| **Max output tokens** | `--max_output_tokens` — limits generation length |
| **Max thinking tokens** | `--max_thinking_tokens` — limits reasoning phase length |
| **Hybrid AI** | Toggle thinking on/off at runtime with `/think on\|off` in chat |
| **Colab notebook** | `astraphosio_colab.ipynb` — full training pipeline with Drive checkpoint saving |
| **Checkpoint persistence** | Auto-saves to Google Drive so models survive Colab disconnects |

---

## Model Size Presets

| Size | n_embd | n_layer | n_head | vocab_size | Approx Params |
|------|--------|---------|--------|------------|---------------|
| `10m` | 256 | 6 | 4 | 8,000 | ~6.8M |
| `50m` | 512 | 12 | 4 | 16,000 | ~46M |
| `100m` | 768 | 12 | 6 | 16,000 | ~97M |
| `300m` | 1,024 | 20 | 8 | 32,000 | ~284M |
| `500m` | 1,280 | 24 | 10 | 32,000 | ~513M |
| `1b` | 1,792 | 24 | 12 | 50,000 | ~1.01B |
| `2b` | 2,304 | 32 | 16 | 50,000 | ~2.15B |

---

## Requirements

- Python 3.10+
- PyTorch (>=2.0.0), SentencePiece, NumPy, tqdm
- NVIDIA GPU recommended (T4 or better); CPU works but is slower

```bash
pip install -r requirements.txt
```

---

## Local Execution (in order)

### Step 1 — Prepare data

Concatenates all `.md` files from the categorized dataset folder, splits into train/val.

```bash
python scripts/01_prepare_data.py
```

### Step 2 — Train tokenizer

Trains a SentencePiece BPE tokenizer including `<thinking>` and `</thinking>` special tokens.

```bash
python scripts/02_train_tokenizer.py
```

### Step 3 — Tokenize dataset

Converts text to uint16 binary memmap arrays for efficient training.

```bash
python scripts/03_tokenize_dataset.py
```

### Step 4 — Pretrain

Train the GPT model from scratch on next-token prediction.

```bash
# 100M parameter model with thinking enabled (recommended for Colab T4)
python scripts/04_pretrain.py \
    --device cuda \
    --model_size 100m \
    --block_size 512 \
    --can_it_think \
    --max_thinking_tokens 128 \
    --max_output_tokens 256

# Resume from latest checkpoint
python scripts/04_pretrain.py --resume
```

### Step 5 — Prepare SFT data

Build chat-formatted examples for supervised fine-tuning.

```bash
python scripts/05_sft_prepare.py
```

### Step 6 — SFT train

Fine-tune on the chat data.

```bash
python scripts/06_sft_train.py --device cuda
```

### Step 7 — Chat

Interactive CLI REPL with hybrid AI thinking toggle.

```bash
# Basic chat
python scripts/07_chat.py

# With 100M model, thinking enabled
python scripts/07_chat.py \
    --device cuda \
    --model_size 100m \
    --block_size 512 \
    --can_it_think \
    --max_thinking_tokens 128 \
    --max_output_tokens 256

# Force CPU
python scripts/07_chat.py --device cpu
```

**Chat commands:**

| Command | Description |
|---------|-------------|
| `/help` | Show all commands |
| `/temp <n>` | Set temperature (0.0–2.0) |
| `/topk <n>` | Set top-k sampling |
| `/topp <n>` | Set top-p (nucleus) sampling |
| `/max <n>` | Set max output tokens |
| `/think on\|off` | Toggle thinking mode (hybrid AI) |
| `/maxt <n>` | Set max thinking tokens |
| `/json` | Toggle JSON output mode |
| `/reset` | Reset all settings |
| `/settings` | Show current settings |
| `/clear` | Clear screen |
| `/quit` | Exit |

When thinking is ON, responses include a `<thinking>...</thinking>` reasoning block before the answer.

---

## Google Colab

Open `astraphosio_colab.ipynb` in Google Colab. It walks through:

1. Mounting Google Drive
2. Cloning both GitHub repos
3. Linking the dataset
4. Installing dependencies
5. Preparing data, tokenizer, and tokenized files
6. Configuring model size and thinking options
7. Pretraining
8. **Auto-saving checkpoints to Google Drive** (`/content/drive/MyDrive/Astraphosio-checkpoints/`)
9. Restoring checkpoints from Drive after reconnect
10. Chatting with the trained model

**Important:** Select **Runtime → Change runtime type → T4 GPU** before running.

---

## Dataset Structure (`Astraphosio-Dataset.git`)

1,000 categorized `.md` files across 6 folders:

| Folder | Files | Theme |
|--------|-------|-------|
| `cplusplus/` | 62 | C++ programming |
| `rust/` | 63 | Rust programming |
| `python/` | 62 | Python programming |
| `greetings/` | 63 | Greetings & casual conversation |
| `jarvis/` | 500 | JARVIS AI assistant (Iron Man theme, by MrHajhariri / MatinHajhariri) |
| `passkeeper/` | 250 | Secrets, security, anti-manipulation |

All files are non-empty, valid UTF-8, and 150–400 words each.

---

## Project Structure

```
astraphosio/
├── astraphosio_colab.ipynb   # Google Colab training notebook
├── config.py                 # ModelConfig + TrainConfig (with model_size presets)
├── model/gpt.py              # Full GPT implementation with generate_with_thinking()
├── data/raw/                 # Symlinked to categorized dataset folder
├── data/processed/           # Generated: corpus, tokenized .bin files
├── tokenizer/                # Generated: spm.model, spm.vocab
├── scripts/
│   ├── 01_prepare_data.py    # Data concatenation + train/val split
│   ├── 02_train_tokenizer.py # SentencePiece BPE training
│   ├── 03_tokenize_dataset.py # Text → uint16 bin files
│   ├── 04_pretrain.py        # Pretraining loop (supports model_size, thinking)
│   ├── 05_sft_prepare.py     # SFT data preparation
│   ├── 06_sft_train.py       # Supervised fine-tuning
│   └── 07_chat.py            # Interactive chat with hybrid AI toggle
├── sft_data/                 # Chat examples for fine-tuning
└── checkpoints/              # Generated model weights (also synced to Google Drive)
```

---

## Hardware Notes

| Model | VRAM Needed | Recommendation |
|-------|-------------|----------------|
| `10m` | ~1GB | Quick tests |
| `50m` | ~2GB | Small experiments |
| `100m` | ~4GB | **Good for Colab T4** |
| `300m` | ~6GB | Medium model |
| `500m` | ~8GB | Large model (may be tight on T4) |
| `1b` | ~12GB | Likely OOM on T4 |
| `2b` | ~16GB+ | Not recommended for T4 |

If you hit CUDA OOM:
- Lower `batch_size` in `config.py`
- Increase `gradient_accumulation_steps`
- Reduce `--block_size`
- Use `--device cpu`

---

## Overfitting Mitigation

- **Dropout (0.2):** Applied in attention, MLP, and after embedding
- **Weight decay (0.1):** Regularizes large weights
- **Early stopping:** Patience of 10 eval checks without val loss improvement
- **Data shuffling:** Sentence-level shuffle during train/val split

---

## License

MIT License

---

**Created by MrHajhariri (MatinHajhariri)**
