"""MatterGen-style scalar property conditioning for Crystalite.

Each property is normalized (mean/std computed on the training split) and
embedded with sinusoidal Fourier features, mirroring MatterGen's
``NoiseLevelEncoding``.  A learned null embedding is used for unconditional
samples, which is what makes classifier-free guidance (CFG) possible.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PropertyEmbedder(nn.Module):
    """Map normalized property values to per-sample conditioning vectors.

    Args:
        prop_dim: number of conditioned properties (e.g. 3).
        d_model: model hidden size.
        freq_dim: number of Fourier frequencies per property.

    ``forward`` accepts an optional ``unconditional`` boolean mask of shape
    ``(B,)``; where True the learned null embedding is substituted.  The final
    linear layer is zero-initialized so adding conditioning to a pretrained
    checkpoint initially leaves the denoiser output unchanged.
    """

    def __init__(self, prop_dim: int, d_model: int, freq_dim: int = 64) -> None:
        super().__init__()
        self.prop_dim = int(prop_dim)
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.prop_dim * self.freq_dim, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )
        # Zero-init: adding this module must not change the pretrained score.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.null_embedding = nn.Parameter(torch.zeros(d_model))

    def _fourier(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P), assumed already normalized
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=x.device)
            / half
        )
        args = 2.0 * math.pi * x[:, :, None].float() * freqs[None, None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :, :1])], dim=-1)
        return emb.reshape(x.shape[0], -1)

    def forward(
        self, props: torch.Tensor, unconditional: torch.Tensor | None = None
    ) -> torch.Tensor:
        if props.shape[-1] != self.prop_dim:
            raise ValueError(
                f"Expected {self.prop_dim} properties, got {props.shape[-1]}."
            )
        emb = self.mlp(self._fourier(props))
        if unconditional is not None:
            mask = unconditional.reshape(-1, 1).to(dtype=torch.bool)
            emb = torch.where(mask, self.null_embedding.reshape(1, -1).expand_as(emb), emb)
        return emb


class ElementSetEmbedder(nn.Module):
    """Map a fractional composition vector to a per-sample conditioning vector.

    ``comp`` is ``(B, num_elements)`` where entry ``z - 1`` holds the fraction
    of atoms with atomic number ``z`` (element space, independent of the atom
    type encoding).  The composition is embedded as a learned-element weighted
    sum followed by an MLP whose final layer is zero-initialized, so adding
    this module to a pretrained checkpoint initially leaves the score
    unchanged.  The same learned null embedding semantics as
    :class:`PropertyEmbedder` make classifier-free guidance possible.
    """

    def __init__(self, num_elements: int, d_model: int) -> None:
        super().__init__()
        self.num_elements = int(num_elements)
        self.element_embed = nn.Embedding(self.num_elements + 1, d_model, padding_idx=0)
        nn.init.normal_(self.element_embed.weight, std=0.02)
        with torch.no_grad():
            self.element_embed.weight[0].zero_()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model, bias=True),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=True),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.null_embedding = nn.Parameter(torch.zeros(d_model))

    def forward(
        self, comp: torch.Tensor, unconditional: torch.Tensor | None = None
    ) -> torch.Tensor:
        if comp.shape[-1] != self.num_elements:
            raise ValueError(
                f"Expected {self.num_elements} element fractions, got {comp.shape[-1]}."
            )
        x = comp.to(torch.float32) @ self.element_embed.weight[1:].to(torch.float32)
        emb = self.mlp(x)
        if unconditional is not None:
            mask = unconditional.reshape(-1, 1).to(dtype=torch.bool)
            emb = torch.where(mask, self.null_embedding.reshape(1, -1).expand_as(emb), emb)
        return emb


def comp_from_A0(
    A0: torch.Tensor, pad_mask: torch.Tensor, num_elements: int
) -> torch.Tensor:
    """Fractional composition (B, num_elements) from atomic-number tokens.

    ``A0`` holds atomic numbers 1..num_elements (0 = padding).  Entry ``z - 1``
    of the result holds the fraction of real sites with atomic number ``z``.
    """
    z = A0.to(torch.long).clamp(min=1) - 1
    valid = (~pad_mask.bool()).to(z.device)
    onehot = torch.nn.functional.one_hot(z, num_elements).to(torch.float32)
    counts = (onehot * valid.unsqueeze(-1)).sum(dim=1)
    return counts / counts.sum(dim=1, keepdim=True).clamp_min(1.0)


def normalize_props(
    props: torch.Tensor, mean: torch.Tensor, std: torch.Tensor
) -> torch.Tensor:
    """Normalize raw property values; NaN/missing values become zeros."""
    out = (props - mean.to(props.device)) / std.clamp_min(1e-8).to(props.device)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
