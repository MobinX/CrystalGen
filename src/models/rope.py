"""1D rotary position embedding (RoPE) for the Crystalite v2 joint sequence.

Crystalite v2 attends over a single flat sequence
[property tokens, atom tokens, lattice token]: property tokens occupy
positions 0..P-1, atom tokens P..P+N-1 and the lattice token the final
position. Crystal geometry is already supplied to attention as a GEM pairwise
bias, so no multi-axis spatial RoPE is added for the crystal tokens; the 1D
RoPE exists to give the joint sequence an order and to separate the property
modality (early positions) from the crystal modality (later positions), the
role FLUX.2 gives to its modality axis.

RoPE is applied to Q and K only, never to V or to the block input, after the
QKV projection and before attention.
"""

from __future__ import annotations

import torch


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    theta: float = 2000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D RoPE to queries and keys.

    Args:
        q: (B, H, L, D) queries.
        k: (B, H, L, D) keys.
        pos_ids: (B, L) or (L,) integer positions.
        theta: RoPE base. FLUX.2 uses 2000 for its 32-wide axes; the default
            here matches that choice for a full-width (D) rotation.

    Returns:
        (q_rot, k_rot) with the same shapes and dtypes as the inputs.
    """
    if q.dim() != 4 or k.dim() != 4:
        raise RuntimeError(f"q and k must be (B, H, L, D), got {tuple(q.shape)} / {tuple(k.shape)}")
    if q.shape != k.shape:
        raise RuntimeError(f"q shape {tuple(q.shape)} does not match k shape {tuple(k.shape)}")
    head_dim = q.shape[-1]
    if head_dim % 2 != 0:
        raise RuntimeError(f"head_dim must be even for RoPE, got {head_dim}")

    if pos_ids.dim() == 1:
        pos_ids = pos_ids.unsqueeze(0).expand(q.shape[0], -1)
    if pos_ids.shape[0] != q.shape[0] or pos_ids.shape[1] != q.shape[2]:
        raise RuntimeError(
            f"pos_ids shape {tuple(pos_ids.shape)} incompatible with q {tuple(q.shape)}"
        )

    # (half,) inverse frequencies, one per rotated pair.
    half = head_dim // 2
    inv_freq = theta ** (-torch.arange(half, dtype=torch.float32, device=q.device) / half)
    # (B, L, half) angles, broadcast over heads.
    angles = pos_ids.to(dtype=torch.float32)[:, :, None] * inv_freq[None, None, :]
    cos = angles.cos()[:, None, :, :]  # (B, 1, L, half)
    sin = angles.sin()[:, None, :, :]

    out_dtype = q.dtype
    q_f = q.to(dtype=torch.float32)
    k_f = k.to(dtype=torch.float32)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)

    return _rotate(q_f).to(dtype=out_dtype), _rotate(k_f).to(dtype=out_dtype)
