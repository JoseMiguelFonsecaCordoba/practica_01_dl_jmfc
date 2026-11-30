from __future__ import annotations

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return attention outputs and weights for sequence-first Q, K, and V."""
    if query.ndim != 2 or key.ndim != 2 or value.ndim != 2:
        raise ValueError("query, key, and value must be two-dimensional")
    if query.shape[1] != key.shape[1]:
        raise ValueError("query and key feature dimensions must match")
    if key.shape[0] != value.shape[0]:
        raise ValueError("key and value sequence lengths must match")

    scores = query @ key.T / (key.shape[1] ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


def project_and_attend(
    inputs: torch.Tensor,
    weight_query: torch.Tensor,
    weight_key: torch.Tensor,
    weight_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project input embeddings into Q, K, V and compute self-attention."""
    if inputs.ndim != 2:
        raise ValueError("inputs must have shape (sequence_length, features)")
    for name, weight in (
        ("weight_query", weight_query),
        ("weight_key", weight_key),
        ("weight_value", weight_value),
    ):
        if weight.ndim != 2 or weight.shape[0] != inputs.shape[1]:
            raise ValueError(f"{name} must have {inputs.shape[1]} input features")

    query = inputs @ weight_query
    key = inputs @ weight_key
    value = inputs @ weight_value
    return scaled_dot_product_attention(query, key, value)
