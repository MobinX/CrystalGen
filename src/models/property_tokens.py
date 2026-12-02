"""MatterGen-style property TOKEN embeddings for Crystalite v2 (FLUX.2-style).

Crystalite v1 conditions through a single property vector added to the
timestep embedding (:class:`src.models.property_embedding.PropertyEmbedder`).
v2 adds a token path: each property becomes its own token that participates in
joint attention with the crystal tokens, so individual atoms can attend to
individual properties (the FLUX.2 text/image joint-attention pattern).

Per the v2 spec:
  - Each scalar property is embedded with its OWN Fourier+MLP (weights are not
    shared across properties): 8 fixed log-spaced frequencies
    [1, 2, 4, ..., 128] -> [sin(2*pi*f*x), cos(2*pi*f*x)] (16-dim) ->
    Linear(16, 512) -> SiLU -> Linear(512, 512) -> SiLU, bias=True.
  - A learned TYPE embedding distinguishes e.g. the band-gap token from the
    bulk-modulus token; a separate learned NULL embedding replaces missing
    values (missing == NaN or the -999 sentinel).
  - During training, each PRESENT property is randomly dropped (replaced by
    its null token) with probability ``dropout_prob`` (default 0.15) so the
    model can condition on any subset at sampling time.
  - A per-sample ``unconditional`` mask (classifier-free guidance) replaces
    every token of that sample with its null token and the AdaLN property
    vector with a learned null vector.
  - The AdaLN property vector (secondary, global conditioning path) is the
    SUM of the present properties' value embeddings WITHOUT type embeddings.
"""

from __future__ import annotations

import math

import torch
from torch import nn

MISSING_SENTINEL = -999.0


class ScalarPropertyEmbedding(nn.Module):
    """Fourier features + MLP for one scalar property (MatterGen-exact)."""

    def __init__(self, d_model: int, num_freqs: int = 8) -> None:
        super().__init__()
        self.num_freqs = int(num_freqs)
        # Fixed (not learned) log-spaced frequencies [1, 2, 4, ..., 2^(F-1)].
        self.register_buffer(
            "frequencies",
            2.0 ** torch.arange(self.num_freqs, dtype=torch.float32),
            persistent=False,
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.num_freqs, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,) normalized scalar values -> (B, d_model) value embedding."""
        angles = x.reshape(-1).to(dtype=torch.float32)[:, None] * self.frequencies[None, :]
        fourier = torch.cat(
            [torch.sin(2.0 * math.pi * angles), torch.cos(2.0 * math.pi * angles)], dim=-1
        )
        return self.mlp(fourier)


class PropertyTokenEmbedder(nn.Module):
    """Map (B, P) property values to (B, P, d) tokens and a (B, d) AdaLN vector.

    Input values are assumed already normalized upstream (mean/std on the
    training split; log-transform applied to log-scale properties before
    normalization). Missing values are marked with NaN or MISSING_SENTINEL.
    """

    def __init__(
        self,
        prop_dim: int,
        d_model: int,
        num_freqs: int = 8,
        dropout_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.prop_dim = int(prop_dim)
        self.d_model = int(d_model)
        self.dropout_prob = float(dropout_prob)
        self.value_embeddings = nn.ModuleList(
            [ScalarPropertyEmbedding(d_model, num_freqs) for _ in range(self.prop_dim)]
        )
        self.type_embedding = nn.Embedding(self.prop_dim, d_model)
        self.null_embedding = nn.Embedding(self.prop_dim, d_model)
        nn.init.normal_(self.type_embedding.weight, std=0.02)
        nn.init.normal_(self.null_embedding.weight, std=0.02)
        # Null vector for the AdaLN path under classifier-free guidance.
        self.vector_null = nn.Parameter(torch.zeros(d_model))

    def forward(
        self,
        props: torch.Tensor,
        unconditional: torch.Tensor | None = None,
        fourier: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            props: (B, P) normalized values; NaN or MISSING_SENTINEL = missing.
            unconditional: optional (B,) or (B, 1) bool; True -> all-null
                conditioning for that sample (CFG).
            fourier: optional (B, P, 2*num_freqs) precomputed Fourier
                features (e.g. cached by the Phase 1 Kaggle notebook).
                When given, each property's Fourier+sin/cos computation is
                skipped and the cached features go straight through the same
                trainable MLP; ``props`` is then only used for the
                present/missing mask.

        Returns:
            tokens: (B, P, d) property tokens (prepend to the crystal tokens).
            vector: (B, d) sum of present value embeddings for AdaLN.
        """
        if props.dim() != 2 or props.shape[-1] != self.prop_dim:
            raise ValueError(
                f"Expected props of shape (B, {self.prop_dim}), got {tuple(props.shape)}."
            )
        batch = props.shape[0]
        present = torch.isfinite(props) & (props != MISSING_SENTINEL)
        safe = torch.where(present, props, torch.zeros_like(props)).to(dtype=torch.float32)

        if fourier is not None:
            if tuple(fourier.shape) != (
                batch,
                self.prop_dim,
                2 * self.value_embeddings[0].num_freqs,
            ):
                raise ValueError(
                    "Expected fourier of shape "
                    f"({batch}, {self.prop_dim}, "
                    f"{2 * self.value_embeddings[0].num_freqs}), "
                    f"got {tuple(fourier.shape)}."
                )
            value = torch.stack(
                [emb.mlp(fourier[:, i].to(torch.float32)) for i, emb in enumerate(self.value_embeddings)],
                dim=1,
            )  # (B, P, d)
        else:
            value = torch.stack(
                [emb(safe[:, i]) for i, emb in enumerate(self.value_embeddings)], dim=1
            )  # (B, P, d)
        type_emb = self.type_embedding.weight[None, :, :]  # (1, P, d)
        null_emb = self.null_embedding.weight[None, :, :]  # (1, P, d)

        use_token = present
        if self.training and self.dropout_prob > 0.0:
            drop = torch.rand_like(props) < self.dropout_prob
            use_token = present & ~drop
        tokens = torch.where(
            use_token[:, :, None], value + type_emb, null_emb.expand(batch, -1, -1) + type_emb
        )

        if unconditional is not None:
            u = unconditional.reshape(-1).to(dtype=torch.bool)[:batch][:, None, None]
            tokens = torch.where(u, null_emb.expand(batch, -1, -1) + type_emb, tokens)

        vector = (value * present.unsqueeze(-1).to(value.dtype)).sum(dim=1)
        if unconditional is not None:
            u_flat = unconditional.reshape(-1).to(dtype=torch.bool)[:batch]
            vector = torch.where(
                u_flat[:, None], self.vector_null[None, :].expand(batch, -1), vector
            )
        return tokens, vector
