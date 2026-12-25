import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()

        self.query = nn.Linear(embedding_size, head_size, bias=False)
        self.key = nn.Linear(embedding_size, head_size, bias=False)
        self.value = nn.Linear(embedding_size, head_size, bias=False)

        self.head_size = head_size

    def forward(self, x):
        # x shape: (batch, characters, embedding_size)
        sequence_length = x.shape[1]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Compare every position's query with every position's key.
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_size ** 0.5)

        # Allow each position to see itself and earlier positions only.
        allowed = torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                device=x.device,
                dtype=torch.bool,
            )
        )

        scores = scores.masked_fill(~allowed, float("-inf"))

        # Each row becomes a probability distribution over positions.
        weights = torch.softmax(scores, dim=-1)

        # Mix the value vectors using those weights.
        output = weights @ v

        return output, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_size, num_heads):
        super().__init__()

        assert embedding_size % num_heads == 0

        self.num_heads = num_heads
        self.head_size = embedding_size // num_heads

        # Produce all queries, then all keys, then all values.
        self.qkv = nn.Linear(
            embedding_size,
            3 * embedding_size,
            bias=False,
        )

        self.projection = nn.Linear(embedding_size, embedding_size)

    def forward(self, x):
        batch, positions, embedding_size = x.shape

        # [batch, positions, 3 * embedding_size]
        qkv = self.qkv(x)

        # Each becomes [batch, positions, embedding_size].
        q, k, v = qkv.chunk(3, dim=-1)

        # Each becomes [batch, heads, positions, head_size].
        q = q.reshape(
            batch, positions, self.num_heads, self.head_size
        ).transpose(1, 2)

        k = k.reshape(
            batch, positions, self.num_heads, self.head_size
        ).transpose(1, 2)

        v = v.reshape(
            batch, positions, self.num_heads, self.head_size
        ).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p = 0.1 if self.training else 0.0
        )

        combined = output.transpose(1, 2).reshape(
            batch, positions, embedding_size
        )

        return self.projection(combined), None
