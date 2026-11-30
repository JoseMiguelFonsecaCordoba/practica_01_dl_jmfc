from __future__ import annotations

import torch
from torch import nn

from transformer_lab.mini_transformer import MiniTransformer


def main() -> None:
    torch.manual_seed(42)
    words = ["el", "gato", "come", "pescado"]
    word_to_id = {word: index for index, word in enumerate(words)}
    inputs = torch.tensor([[word_to_id[word] for word in words[:-1]]])
    targets = torch.tensor([[word_to_id[word] for word in words[1:]]])

    model = MiniTransformer(vocab_size=len(words))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(201):
        model.train()
        logits, _ = model(inputs, need_weights=False)
        loss = criterion(logits.reshape(-1, len(words)), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Época {epoch:03d} | pérdida: {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        logits, weights = model(inputs)
        next_token_id = logits[0, -1].argmax().item()
        print("Entrada:", " ".join(words[:-1]))
        print("Siguiente token:", words[next_token_id])
        print("Forma de logits:", tuple(logits.shape))
        print("Forma de pesos de atención:", tuple(weights.shape))
        print("Atención de la última posición:", weights[0, -1].round(decimals=2))


if __name__ == "__main__":
    main()
