import torch
import torch.nn as nn
import torch.nn.functional as F


class WordHead(nn.Module):
    def __init__(self, embedding_dim, head_size, block_size):
        super().__init__()

        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):
        B, T, C = x.shape

        key = self.key(x)
        query = self.query(x)

        weights = query @ key.transpose(-2, -1)
        weights = weights * (key.shape[-1] ** -0.5)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)

        value = self.value(x)

        return weights @ value


class WordAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList([
            WordHead(embedding_dim, head_size, block_size)
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.projection(output)


class WordFeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)


class WordTransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()

        self.attention = WordAttention(
            embedding_dim,
            num_heads,
            block_size
        )

        self.feed_forward = WordFeedForward(embedding_dim)

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))

        return x


class SivaWordGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_heads=4,
        num_layers=4,
        block_size=64
    ):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.block_size = block_size

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding_table = nn.Embedding(
            block_size,
            embedding_dim
        )

        self.blocks = nn.Sequential(
            *[
                WordTransformerBlock(
                    embedding_dim,
                    num_heads,
                    block_size
                )
                for _ in range(num_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape

        if T > self.block_size:
            raise ValueError("Input exceeds block size")

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = self.position_embedding_table(positions)

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T),
                ignore_index=-100
            )

        return logits, loss