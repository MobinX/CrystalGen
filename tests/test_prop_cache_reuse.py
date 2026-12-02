"""Verify MP20Tokens caches are reusable across property-list changes.

Scenarios:
  A. Canonical untagged raw cache reused for two different prop_lists
     (second list adds a property that only exists in the CSV -> attached, no preprocess).
  B. Legacy tagged raw cache (..._props<hash>.pt) picked up via glob.
  C. Legacy tagged proc cache (..._props<hash>.pt) loaded as-is for the exact list.
  D. Requesting a property absent from CSV and cache raises a clear error.
  E. collate_mp20_tokens builds batch["props"] in requested order.
"""
import hashlib
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/crystal-gen/crystalite")
from src.data.mp20_tokens import MP20Tokens, collate_mp20_tokens


def fake_entry(mp_id, species, gap, ehull, density):
    n = len(species)
    return {
        "mp_id": mp_id,
        "cif": "data_id: " + mp_id,
        "spacegroup": 1,
        "graph_arrays": {
            "atom_types": np.array(species, dtype=np.int64),
            "frac_coords": np.full((n, 3), 0.25, dtype=np.float32),
            "lengths": np.array([3.0, 3.0, 3.0], dtype=np.float32),
            "angles": np.array([90.0, 90.0, 90.0], dtype=np.float32),
            "num_atoms": n,
        },
        "dft_band_gap": gap,
        "energy_above_hull": ehull,
    }


def make_root():
    root = tempfile.mkdtemp(prefix="mp20tok_")
    os.makedirs(os.path.join(root, "raw"), exist_ok=True)
    os.makedirs(os.path.join(root, "processed"), exist_ok=True)
    entries = [
        fake_entry("mp-1", [11, 17], 0.5, 0.01, 2.1),
        fake_entry("mp-2", [22, 8], 1.5, 0.02, 4.4),
        fake_entry("mp-3", [26, 16], 0.0, 0.0, 5.0),
    ]
    # CSV carries a *third* property (dft_mag_density) not present in the raw cache.
    import csv

    with open(os.path.join(root, "raw", "train.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["material_id", "dft_band_gap", "energy_above_hull", "dft_mag_density"])
        w.writerow(["mp-1", 0.5, 0.01, 0.11])
        w.writerow(["mp-2", 1.5, 0.02, 0.22])
        w.writerow(["mp-3", 0.0, 0.0, 0.33])
    return root, entries


def item_props(ds):
    return {it["mp_id"]: {k: it[k] for k in ds.prop_list} for it in ds.items}


def forbid_preprocess():
    """Make any accidental call to the expensive preprocess fail loudly."""
    import types

    fake = types.ModuleType("src.data.preprocessing_utils")

    def _boom(*a, **k):
        raise AssertionError("preprocess must not run when a raw cache exists")

    fake.preprocess = _boom
    sys.modules["src.data.preprocessing_utils"] = fake


def scenario_a():
    forbid_preprocess()
    root, entries = make_root()
    torch.save(entries, os.path.join(root, "raw", "train_tokens.pt"))

    ds1 = MP20Tokens(root=root, split="train", prop_list=["dft_band_gap"])
    assert ds1.proc_pt.endswith("mp20_tokens_train.pt"), ds1.proc_pt
    p1 = item_props(ds1)
    assert p1["mp-1"]["dft_band_gap"] == 0.5

    # Second list adds energy_above_hull (in raw cache) and dft_mag_density (only in CSV).
    ds2 = MP20Tokens(
        root=root,
        split="train",
        prop_list=["dft_band_gap", "energy_above_hull", "dft_mag_density"],
    )
    assert ds1.proc_pt == ds2.proc_pt, "proc cache should be shared across prop lists"
    # Backfill may rewrite the raw cache (to complete its property columns),
    # but it must still hold the same structures.
    raw_now = torch.load(os.path.join(root, "raw", "train_tokens.pt"), weights_only=False)
    assert [d["mp_id"] for d in raw_now] == ["mp-1", "mp-2", "mp-3"]
    assert raw_now[0]["dft_mag_density"] == 0.11, "raw cache should be property-complete"
    p2 = item_props(ds2)
    assert p2["mp-2"] == {"dft_band_gap": 1.5, "energy_above_hull": 0.02, "dft_mag_density": 0.22}
    # Both datasets order batch["props"] by their own prop_list.
    b1 = collate_mp20_tokens([ds1[0], ds1[2]])
    assert b1["props"].shape == (2, 1) and b1["props"][0, 0] == 0.5
    b2 = collate_mp20_tokens([ds2[0], ds2[2]])
    assert b2["props"].shape == (2, 3)
    assert torch.allclose(b2["props"][1], torch.tensor([0.0, 0.0, 0.33]), atol=1e-6)
    shutil.rmtree(root)
    print("A ok: canonical raw cache reused across property changes; props selected per list")


def scenario_b():
    root, entries = make_root()
    tag = hashlib.sha1("|".join(["dft_band_gap"]).encode()).hexdigest()[:8]
    torch.save(entries, os.path.join(root, "raw", f"train_tokens_props{tag}.pt"))
    ds = MP20Tokens(root=root, split="train", prop_list=["dft_band_gap", "dft_mag_density"])
    p = item_props(ds)
    assert p["mp-3"]["dft_mag_density"] == 0.33, "missing prop must be attached from CSV"
    shutil.rmtree(root)
    print("B ok: legacy tagged raw cache reused, new prop attached from CSV")


def scenario_c():
    root, entries = make_root()
    props = ["dft_band_gap", "energy_above_hull"]
    tag = hashlib.sha1("|".join(props).encode()).hexdigest()[:8]
    legacy_items = []
    for d in entries:
        legacy_items.append(
            {
                "mp_id": d["mp_id"],
                "A0": torch.zeros(20, dtype=torch.int64),
                "F1": torch.zeros(20, 3),
                "Y1": torch.zeros(6),
                "pad_mask": torch.ones(20, dtype=torch.bool),
                "num_atoms": 2,
                "_prop_keys": list(props),
                "dft_band_gap": d["dft_band_gap"],
                "energy_above_hull": d["energy_above_hull"],
            }
        )
    torch.save(
        legacy_items, os.path.join(root, "processed", f"mp20_tokens_train_props{tag}.pt")
    )
    ds = MP20Tokens(root=root, split="train", prop_list=props)
    assert ds.proc_pt.endswith(f"props{tag}.pt"), ds.proc_pt
    assert ds.items[0]["_prop_keys"] == props
    b = collate_mp20_tokens([ds[0], ds[1]])
    assert b["props"][1, 1] == 0.02
    shutil.rmtree(root)
    print("C ok: legacy tagged proc cache loaded as-is for the exact prop list")


def scenario_d():
    root, entries = make_root()
    torch.save(entries, os.path.join(root, "raw", "train_tokens.pt"))
    try:
        MP20Tokens(root=root, split="train", prop_list=["nonexistent_prop"])
    except ValueError as e:
        assert "nonexistent_prop" in str(e)
        shutil.rmtree(root)
        print("D ok: absent property raises a clear error")
        return
    raise AssertionError("expected ValueError for absent property")


if __name__ == "__main__":
    scenario_a()
    scenario_b()
    scenario_c()
    scenario_d()
    print("ALL SCENARIOS PASS")
