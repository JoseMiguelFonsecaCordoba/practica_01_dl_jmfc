import pytest
import torch

from transformer_lab.attention import project_and_attend, scaled_dot_product_attention


def test_scaled_attention_weights_sum_to_one():
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    key = query.clone()
    value = torch.tensor([[2.0, 0.0], [0.0, 3.0]])

    output, weights = scaled_dot_product_attention(query, key, value)

    assert output.shape == (2, 2)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2))


def test_attention_rejects_mismatched_sequence_lengths():
    query = torch.ones(2, 3)
    key = torch.ones(4, 3)
    value = torch.ones(3, 2)

    with pytest.raises(ValueError, match="sequence lengths"):
        scaled_dot_product_attention(query, key, value)


def test_projected_attention_shape():
    inputs = torch.randn(5, 4)
    weights = torch.eye(4)

    output, attention = project_and_attend(inputs, weights, weights, weights)

    assert output.shape == (5, 4)
    assert attention.shape == (5, 5)
