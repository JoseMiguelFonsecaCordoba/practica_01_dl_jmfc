from __future__ import annotations

import torch
from torch import nn


class MiniTransformer(nn.Module):
    """Small causal Transformer for next-token teaching examples."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 8,
        num_heads: int = 1,
        max_length: int = 16,
    ) -> None:
        super().__init__()
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        if d_model < 1 or num_heads < 1 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if max_length < 1:
            raise ValueError("max_length must be positive")

        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.ReLU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.output = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        need_weights: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape (batch, sequence_length)")
        _, length = tokens.shape
        if not 1 <= length <= self.max_length:
            raise ValueError(f"sequence length must be between 1 and {self.max_length}")

        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        attended, weights = self.attention(
            hidden,
            hidden,
            hidden,
            attn_mask=causal_mask,
            need_weights=need_weights,
        )
        hidden = self.norm1(hidden + attended)
        hidden = self.norm2(hidden + self.feed_forward(hidden))
        return self.output(hidden), weights if need_weights else None
