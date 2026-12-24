import math
import re
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig

# Special thinking tokens used by the model's reasoning mode.
THINK_START = "<thinking>"
THINK_END = "</thinking>"


def _get_device() -> str:
    """Return 'cuda' if GPU is available and has enough memory, else 'cpu'."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        props = torch.cuda.get_device_properties(0)
        # Guard against very small VRAM (<1GB) — even mixed precision likely OOM
        if props.total_memory < 1_000_000_000:
            print("[WARN] CUDA device has <1GB VRAM; falling back to CPU.")
            return "cpu"
    except RuntimeError:
        return "cpu"
    return "cuda"


class LayerNorm(nn.Module):
    """Pre-LayerNorm with optional bias."""

    def __init__(self, n_embd: int, bias: bool = False, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.bias = nn.Parameter(torch.zeros(n_embd)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with fused QKV projection."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_drop = nn.Dropout(config.dropout)
        self.proj_drop = nn.Dropout(config.dropout)

        # Causal mask: (1, 1, block_size, block_size) — registered as buffer
        mask = torch.tril(torch.ones(config.block_size, config.block_size)).view(
            1, 1, config.block_size, config.block_size
        )
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.training * self.attn_drop.p,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.proj_drop(self.proj(y))
        return y


class MLP(nn.Module):
    """Two-layer feed-forward with GELU activation."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.fc_in = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.fc_out = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x)
        x = F.gelu(x)
        x = self.fc_out(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """One decoder block: pre-LN → attn → residual → pre-LN → MLP → residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    """Minimal decoder-only GPT model with weight-tied token embeddings."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, config.block_size, config.n_embd)
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_final = LayerNorm(config.n_embd, bias=config.bias)
        # lm_head weight-tied to token_embedding
        self.lm_head = nn.Linear(
            config.n_embd, config.vocab_size, bias=False
        )
        self.lm_head.weight = self.token_embedding.weight

        # Thinking token IDs (resolved at generation time from the tokenizer)
        self.think_start_token = config.think_start_token
        self.think_end_token = config.think_end_token

        self._init_weights()
        self._print_param_count()

    def _init_weights(self):
        """Apply GPT-2 style initialization."""
        for pname, p in self.named_parameters():
            if pname.endswith("proj.weight") or "fc_out" in pname:
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.config.n_layer))
            elif "qkv" in pname or "fc_in" in pname:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "embedding" in pname or "pos_embedding" in pname:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "weight" in pname and p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def _print_param_count(self):
        total = sum(p.numel() for p in self.parameters())
        tied = sum(p.numel() for p in self.lm_head.parameters())
        print(
            f"[Model] Astrasphosio GPT — {total:,} total parameters "
            f"({total - tied:,} untied, {tied:,} tied in head)"
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass. Returns (logits, loss) or (logits, None)."""
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.config.block_size}"
        )

        tok_emb = self.token_embedding(idx)
        pos_emb = self.pos_embedding[:, :T, :]
        x = self.drop(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with optional temperature, top-k, top-p sampling.

        Args:
            idx: (B, T) prompt token indices.
            max_new_tokens: How many new tokens to generate.
            temperature: >0. Lower = more deterministic.
            top_k: Keep only top-k logits before sampling.
            top_p: Nucleus (cumulative prob) threshold.
            stop_token_id: If generated, stop early.

        Returns:
            (B, T + generated) token sequence.
        """
        for _ in range(max_new_tokens):
            crop = idx[:, -self.config.block_size :]
            logits, _ = self(crop)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, -1:]] = float("-inf")

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[mask] = float("-inf")
                logits = sorted_logits.scatter(1, sorted_indices, sorted_logits.clone())

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=-1)

            if stop_token_id is not None and (next_token == stop_token_id).any():
                break

        return idx

    @torch.no_grad()
    def generate_with_thinking(
        self,
        idx: torch.Tensor,
        tokenizer,
        max_thinking_tokens: int,
        max_output_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop_token_id: Optional[int] = None,
        think_start_token: Optional[int] = None,
        think_end_token: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate with an explicit thinking/reasoning phase.

        The model is prompted to emit a ``<thinking>`` token, then generate up to
        ``max_thinking_tokens`` reasoning tokens, then a ``</thinking>`` token,
        then finally the answer (up to ``max_output_tokens`` tokens).

        Args:
            idx: (B, T) prompt token indices.
            tokenizer: SentencePiece processor (used to resolve thinking token IDs
                if not passed explicitly).
            max_thinking_tokens: Max tokens to generate during the thinking phase.
            max_output_tokens: Max tokens to generate for the final answer.
            temperature, top_k, top_p: Sampling controls (shared across both phases).
            stop_token_id: Token that ends generation early.
            think_start_token / think_end_token: Override thinking token IDs.

        Returns:
            (B, T + generated) token sequence including the thinking tags.
        """
        # Resolve thinking token IDs
        ts = think_start_token if think_start_token is not None else self.think_start_token
        te = think_end_token if think_end_token is not None else self.think_end_token

        # Fall back to deriving IDs from the tokenizer's vocabulary
        if ts is None and hasattr(tokenizer, "piece_to_id"):
            ts = tokenizer.piece_to_id(THINK_START)
        if te is None and hasattr(tokenizer, "piece_to_id"):
            te = tokenizer.piece_to_id(THINK_END)

        generated = idx.clone()
        B = generated.size(0)

        # --- Phase 1: thinking ---
        # Append the <thinking> marker so the model begins reasoning.
        if ts is not None:
            marker = torch.full((B, 1), ts, dtype=generated.dtype, device=generated.device)
            generated = torch.cat([generated, marker], dim=-1)

        for _ in range(max_thinking_tokens):
            crop = generated[:, -self.config.block_size:]
            logits, _ = self(crop)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, -1:]] = float("-inf")
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[mask] = float("-inf")
                logits = sorted_logits.scatter(1, sorted_indices, sorted_logits.clone())

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)

            if stop_token_id is not None and (next_token == stop_token_id).any():
                break

        # Append the </thinking> marker to close the reasoning phase.
        if te is not None:
            marker = torch.full((B, 1), te, dtype=generated.dtype, device=generated.device)
            generated = torch.cat([generated, marker], dim=-1)

        # --- Phase 2: answer ---
        for _ in range(max_output_tokens):
            crop = generated[:, -self.config.block_size:]
            logits, _ = self(crop)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < vals[:, -1:]] = float("-inf")
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[mask] = float("-inf")
                logits = sorted_logits.scatter(1, sorted_indices, sorted_logits.clone())

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=-1)

            if stop_token_id is not None and (next_token == stop_token_id).any():
                break

        return generated
