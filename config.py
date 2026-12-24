from dataclasses import dataclass, field
from typing import Tuple, Optional


# Preset model configurations keyed by size suffix.
# Each entry: (n_embd, n_layer, n_head, vocab_size)
# These are reference architectures tuned so that the total parameter count
# roughly matches the advertised size (million/billion) given the vocab size.
# Parameter estimate formula: emb + n_layer * (12*n_embd^2 + 4*n_embd) + 2*n_embd
MODEL_SIZE_PRESETS = {
    # --- Million-scale models ---
    "10m":  (256,   6,  4,  8000),   # ~6.8M params
    "50m":  (512,  12,  4, 16000),   # ~46M params
    "100m": (768,  12,  6, 16000),   # ~97M params
    "300m": (1024, 20,  8, 32000),   # ~285M params
    "500m": (1280, 24, 10, 32000),   # ~513M params
    # --- Billion-scale models ---
    "1b":   (1792, 24, 16, 50000),   # ~1.0B params
    "2b":   (2304, 32, 16, 50000),   # ~2.1B params
}


def parse_model_size(size_str: str) -> Tuple[int, int, int, int]:
    """Parse a model size string like ``"100m"`` or ``"2b"``.

    Returns ``(n_embd, n_layer, n_head, vocab_size)`` from the preset table.
    Raises ``ValueError`` if the suffix is unknown.
    """
    key = size_str.strip().lower()
    if key not in MODEL_SIZE_PRESETS:
        raise ValueError(
            f"Unknown model size '{size_str}'. "
            f"Valid sizes: {', '.join(sorted(MODEL_SIZE_PRESETS))}"
        )
    return MODEL_SIZE_PRESETS[key]


def estimated_param_count(vocab_size: int, n_embd: int, n_layer: int,
                          n_head: int, tied_head: bool = True) -> int:
    """Rough parameter estimate for a GPT config (embedding + blocks + final LN)."""
    emb = vocab_size * n_embd
    per_block = (
        n_embd * 3 * n_embd   # QKV
        + n_embd * n_embd     # attn out
        + n_embd * 4 * n_embd # MLP in
        + 4 * n_embd * n_embd # MLP out
        + 4 * n_embd          # 2 layer norms (weight+bias each)
    )
    blocks = per_block * n_layer
    final_ln = 2 * n_embd
    total = emb + blocks + final_ln
    if not tied_head:
        total += n_embd * vocab_size  # separate lm_head
    return total


@dataclass
class ModelConfig:
    """
    Model configuration for Astrasphosio.

    You can either set the architecture fields directly (n_embd, n_layer, …)
    or use ``model_size`` (e.g. ``"100m"``, ``"2b"``) to auto-configure them
    from a preset table.

    Thinking-related fields control whether the model uses special
    ``<thinking>`` / ``</thinking>`` tokens during generation.
    """
    # --- Architecture ---
    vocab_size: int = 8000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.2
    bias: bool = False

    # --- Model size shortcut ---
    # If set (e.g. "100m", "1b"), overrides n_embd/n_layer/n_head/vocab_size
    # from the preset table at construction time.
    model_size: Optional[str] = None

    # --- Thinking / reasoning ---
    can_it_think: bool = False          # whether the model has a thinking mode
    max_thinking_tokens: int = 128      # max tokens for the thinking phase

    # --- Generation limits ---
    max_output_tokens: int = 256        # max tokens the model can generate per response

    # Thinking special tokens (reserved IDs are assigned by the tokenizer)
    think_start_token: Optional[int] = None   # <thinking>
    think_end_token: Optional[int] = None     # </thinking>

    def __post_init__(self):
        # Auto-configure architecture from model_size preset if requested.
        if self.model_size is not None:
            n_embd, n_layer, n_head, vocab_size = parse_model_size(self.model_size)
            self.n_embd = n_embd
            self.n_layer = n_layer
            self.n_head = n_head
            self.vocab_size = vocab_size

        assert self.n_embd % self.n_head == 0, (
            f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        )


@dataclass
class TrainConfig:
    batch_size: int = 16
    gradient_accumulation_steps: int = 4
    max_steps: int = 10000
    learning_rate: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_iters: int = 20
    log_interval: int = 10
    mixed_precision: bool = True
    early_stop_patience: int = 10
    sft_learning_rate: float = 1e-5
    sft_epochs: int = 5
    sft_batch_size: int = 8
    sft_gradient_accumulation_steps: int = 4
    pretrain_checkpoint: str = "checkpoints/pretrain_best.pt"
    sft_checkpoint: str = "checkpoints/sft_best.pt"
    device: str = "auto"
    seed: int = 42
