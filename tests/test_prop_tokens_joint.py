"""Crystalite v2 property-token + joint-attention smoke tests.

Scenarios:
  A. RoPE is a relative rotation: <R(q,p), R(k,r)> depends only on p - r.
  B. PropertyTokenEmbedder: missing (NaN / -999) -> null token; unconditional
     -> all-null tokens and null vector; random dropout only drops present
     entries; AdaLN vector is the sum of present value embeddings.
  C. CrystaliteModel(use_prop_tokens=True): joint sequence shapes, output
     heads only see crystal tokens, backward pass produces finite grads.
  D. Joint attention with GEM distance/edge bias enabled works and the atom
     bias lands in the atom block (props/lattice rows stay zero).
  E. Legacy path (use_prop_tokens=False) still builds and runs.
"""
import sys

import torch

sys.path.insert(0, "/home/ubuntu/crystal-gen/crystalite")
from src.crystalite.crystalite import CrystaliteModel
from src.models.property_tokens import MISSING_SENTINEL, PropertyTokenEmbedder
from src.models.rope import apply_rope


def test_rope_relative():
    torch.manual_seed(0)
    b, h, d = 2, 3, 16
    q = torch.randn(b, h, 5, d)
    k = torch.randn(b, h, 5, d)
    # logit(p, r) = <R(q,p)q, R(k,r)k> must equal logit(0, r-p)
    pos_p = torch.tensor([[0, 1, 2, 3, 4]]).expand(b, -1)
    pos_r = torch.tensor([[10, 11, 12, 13, 14]]).expand(b, -1)
    qp, kp = apply_rope(q, k, pos_p)
    qr, kr = apply_rope(q, k, pos_r)
    # Per query/key pair: <R(q,p), R(k,r)> == <R(q,0), R(k, r-p)>
    pos_shift = pos_r - pos_p
    _, k_shift = apply_rope(q, k, pos_shift)
    logit_a = (qp * kr).sum(-1)
    logit_b = (q * k_shift).sum(-1)  # R(x, 0) == x
    assert torch.allclose(logit_a, logit_b, atol=1e-4), (logit_a - logit_b).abs().max()
    # Norm preserved
    n_in = q.norm(dim=-1)
    n_out = qp.norm(dim=-1)
    assert torch.allclose(n_in, n_out, atol=1e-4)
    print("A. RoPE relative + norm-preserving: OK")


def test_property_token_embedder():
    torch.manual_seed(0)
    emb = PropertyTokenEmbedder(prop_dim=3, d_model=32, dropout_prob=0.0)
    props = torch.tensor([[0.5, float("nan"), MISSING_SENTINEL]])
    tokens, vector = emb(props)
    assert tokens.shape == (1, 3, 32) and vector.shape == (1, 32)
    # Missing entries (1, 2) use null + type; present (0) uses value + type.
    null0 = emb.null_embedding.weight[1] + emb.type_embedding.weight[1]
    null1 = emb.null_embedding.weight[2] + emb.type_embedding.weight[2]
    assert torch.allclose(tokens[0, 1], null0)
    assert torch.allclose(tokens[0, 2], null1)
    val0 = emb.value_embeddings[0](props[:, :1].reshape(-1)) + emb.type_embedding.weight[0]
    assert torch.allclose(tokens[0, 0], val0, atol=1e-6)
    # Vector = sum of present value embeddings (no type)
    expected_vec = emb.value_embeddings[0](props[:, :1].reshape(-1))
    assert torch.allclose(vector, expected_vec, atol=1e-6)
    # Unconditional -> all null tokens, null vector
    tokens_u, vector_u = emb(props, unconditional=torch.tensor([True]))
    for i in range(3):
        null_i = emb.null_embedding.weight[i] + emb.type_embedding.weight[i]
        assert torch.allclose(tokens_u[0, i], null_i)
    assert torch.allclose(vector_u, emb.vector_null[None, :], atol=1e-6)
    # Random dropout (training): dropped entries == null token
    emb.train()
    emb.dropout_prob = 0.9
    torch.manual_seed(1)
    props_full = torch.randn(64, 3)
    tokens_d, _ = emb(props_full)
    null_all = emb.null_embedding.weight[None] + emb.type_embedding.weight[None]
    dropped_per = (tokens_d - null_all.expand_as(tokens_d)).abs().sum(-1) < 1e-6
    frac_dropped = dropped_per.float().mean().item()
    assert 0.5 < frac_dropped <= 1.0, frac_dropped
    # Eval mode: no dropout
    emb.eval()
    tokens_e, _ = emb(props_full)
    eval_dropped = ((tokens_e - null_all.expand_as(tokens_e)).abs().sum(-1) < 1e-6)
    assert not eval_dropped.all()
    print("B. PropertyTokenEmbedder missing/null/uncond/dropout: OK")


def _tiny_model_kwargs(**over):
    kw = dict(
        d_model=64,
        n_heads=4,
        n_layers=2,
        vz=12,
        type_dim=13,
        n_freqs=8,
        coord_embed_mode="fourier",
        lattice_embed_mode="mlp",
        mlp_ratio=2.0,
        prop_dim=3,
        prop_freq_dim=16,
        use_distance_bias=True,
        use_edge_bias=True,
        edge_bias_n_freqs=4,
        edge_bias_hidden_dim=32,
        edge_bias_n_rbf=8,
    )
    kw.update(over)
    return kw


def _fake_batch(b=2, nmax=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    num_atoms = torch.randint(2, nmax + 1, (b,), generator=g)
    type_feats = torch.zeros(b, nmax, 13)
    pad_mask = torch.ones(b, nmax, dtype=torch.bool)
    frac = torch.rand(b, nmax, 3, generator=g)
    for i, n in enumerate(num_atoms.tolist()):
        idx = torch.randperm(12, generator=g)[:n]
        type_feats[i, :n].scatter_(1, idx[:, None], 1.0)
        pad_mask[i, :n] = False
    type_feats = type_feats / type_feats.sum(-1, keepdim=True).clamp_min(1.0)
    lattice = torch.randn(b, 6, generator=g) * 0.1
    return type_feats, frac, lattice, pad_mask, num_atoms


def test_model_joint_forward_backward():
    for gem_per_layer in (False, True):
        model = CrystaliteModel(**_tiny_model_kwargs(gem_per_layer=gem_per_layer, use_prop_tokens=True))
        model.train()
        type_feats, frac, lattice, pad_mask, num_atoms = _fake_batch()
        props = torch.tensor([[0.3, float("nan"), 1.2], [MISSING_SENTINEL, 0.7, 0.0]])
        t_sigma = torch.tensor([0.1, 0.5])
        out = model(type_feats, frac, lattice, pad_mask, t_sigma, props=props)
        b, nmax = type_feats.shape[:2]
        assert out["type_logits"].shape == (b, nmax, 13)
        assert out["coord_vel"].shape == (b, nmax, 3)
        assert out["lattice_vel"].shape == (b, 6)
        loss = sum(v.sum() for v in out.values())
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
        # AdaLN-Zero: with zero-init modulation gates the model is an identity
        # map at init, so property-embedding grads are exactly zero on step 0.
        # After one optimizer step the gates open and conditioning gradients
        # must flow through both the joint-attention and AdaLN paths.
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        opt.step()
        model.zero_grad(set_to_none=True)
        out = model(type_feats, frac, lattice, pad_mask, t_sigma, props=props)
        sum(v.sum() for v in out.values()).backward()
        grad0 = model.prop_token_embed.value_embeddings[0].mlp[0].weight.grad
        assert grad0 is not None and grad0.abs().sum() > 0
        # Padded atom outputs are zeroed
        n0 = int(num_atoms[0])
        if n0 < nmax:
            assert out["type_logits"][0, n0:].abs().max() == 0.0
    print("C. Joint model forward/backward (shared + per-layer GEM): OK")


def test_gem_bias_layout():
    model = CrystaliteModel(**_tiny_model_kwargs(use_prop_tokens=True))
    model.eval()
    trunk = model.trunk
    bias_atoms = torch.randn(2, trunk.n_heads, 6, 6)
    full = trunk.gem._expand_atom_head_bias(bias_atoms, seq_len=6 + 3 + 1)
    # atoms occupy rows 3..8 (3 property tokens, then 6 atoms, then lattice)
    assert torch.allclose(full[:, :, 3:9, 3:9], bias_atoms)
    assert full[:, :, :3, :].abs().max() == 0.0
    assert full[:, :, 9, :].abs().max() == 0.0
    # Legacy layout unchanged: seq_len = n + 1
    full_legacy = trunk.gem._expand_atom_head_bias(bias_atoms, seq_len=7)
    assert torch.allclose(full_legacy[:, :, :6, :6], bias_atoms)
    print("D. GEM bias expansion in joint layout: OK")


def test_legacy_path():
    model = CrystaliteModel(**_tiny_model_kwargs(use_prop_tokens=False))
    model.eval()
    type_feats, frac, lattice, pad_mask, _ = _fake_batch()
    props = torch.randn(2, 3)
    out = model(type_feats, frac, lattice, pad_mask, torch.tensor([0.2, 0.3]), props=props)
    assert out["type_logits"].shape == (2, 6, 13)
    assert model.prop_token_embed is None and model.prop_embed is not None
    print("E. Legacy vector-only path: OK")


if __name__ == "__main__":
    test_rope_relative()
    test_property_token_embedder()
    test_model_joint_forward_backward()
    test_gem_bias_layout()
    test_legacy_path()
    print("All v2 smoke tests passed.")
