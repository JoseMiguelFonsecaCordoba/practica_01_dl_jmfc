from __future__ import annotations

import torch

from transformer_lab.attention import project_and_attend


def main() -> None:
    tokens = [
        "El",
        "perro",
        "no",
        "cruzó",
        "la",
        "calle",
        "porque",
        "estaba",
        "muy",
        "cansado",
    ]
    embeddings = torch.tensor(
        [
            [0.1, 0.2],
            [0.9, 0.1],
            [0.3, 0.5],
            [0.2, 0.8],
            [0.0, 0.1],
            [0.8, 0.3],
            [0.2, 0.4],
            [0.3, 0.7],
            [0.4, 0.1],
            [0.9, 0.2],
        ]
    )
    weight_query = torch.eye(2)
    weight_key = torch.eye(2)
    weight_value = torch.tensor([[2.0, 0.0], [0.0, 1.0]])

    output, weights = project_and_attend(
        embeddings,
        weight_query,
        weight_key,
        weight_value,
    )
    print("Tokens:", tokens)
    print("Attention weights:\n", weights)
    print("Attention output:\n", output)


if __name__ == "__main__":
    main()
