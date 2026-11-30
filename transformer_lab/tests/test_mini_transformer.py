import pytest
import torch

from transformer_lab.mini_transformer import MiniTransformer


def test_mini_transformer_output_and_attention_shapes():
    model = MiniTransformer(vocab_size=10, d_model=8, num_heads=2)
    tokens = torch.randint(0, 10, (2, 5))

    logits, weights = model(tokens)

    assert logits.shape == (2, 5, 10)
    assert weights.shape == (2, 5, 5)


def test_causal_attention_does_not_assign_weight_to_future_tokens():
    model = MiniTransformer(vocab_size=10, d_model=8)
    tokens = torch.randint(0, 10, (1, 4))

    _, weights = model(tokens)

    assert torch.count_nonzero(torch.triu(weights[0], diagonal=1)) == 0


def test_mini_transformer_rejects_too_long_sequence():
    model = MiniTransformer(vocab_size=10, max_length=3)
    tokens = torch.randint(0, 10, (1, 4))

    with pytest.raises(ValueError, match="sequence length"):
        model(tokens)
