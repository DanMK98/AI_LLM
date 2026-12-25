"""Run the original single-head attention demonstration."""

import torch

from llm.attention import CausalSelfAttention


# Run this demonstration only when executing attention.py directly.
if __name__ == "__main__":
    torch.manual_seed(42)

    attention = CausalSelfAttention(
        embedding_size=16,
        head_size=8,
    )

    # One sequence containing four example character vectors.
    x = torch.randn(1, 4, 16)

    with torch.no_grad():
        output, weights = attention(x)

    torch.set_printoptions(precision=3, sci_mode=False)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print("Attention weights:")
    print(weights[0])
