"""Phase 2 checkpoint tests: parallel save, resume, and trigger logic.

Run on CPU (no GPU required):
    python -m pytest tests/test_checkpoint_resume.py -q
"""

import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Import by file path: src/utils/__init__ pulls in lightning_utilities, which
# is a training-stack dependency not needed for (or installed with) this test.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "kaggle_checkpoint", ROOT / "src" / "utils" / "kaggle_checkpoint.py"
)
_kc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kc)

CKPT_TEMPLATE = _kc.CKPT_TEMPLATE
KaggleCheckpointer = _kc.KaggleCheckpointer
load_latest_checkpoint = _kc.load_latest_checkpoint
save_checkpoint_parallel = _kc.save_checkpoint_parallel
upload_to_kaggle_dataset = _kc.upload_to_kaggle_dataset


def _make_model() -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(4, 4)


def _train_steps(model, opt, steps: int) -> None:
    for _ in range(steps):
        x = torch.randn(8, 4)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_save_and_resume_weights_match():
    """Save at step 1000, load, resume at 1001: weights must match exactly."""
    with tempfile.TemporaryDirectory() as tmp:
        model = _make_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        _train_steps(model, opt, 5)

        ckpt = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "step": 1000,
            "epoch": 0,
            "loss": 0.25,
        }
        out_dir = Path(tmp) / "checkpoints"
        save_checkpoint_parallel(out_dir, ckpt, 1000, wait=True)
        assert (out_dir / CKPT_TEMPLATE.format(step=1000)).exists()
        assert (out_dir / "latest.json").exists()

        # Training continues in the meantime (step 1001+), which would corrupt
        # a non-deep-copied payload; our copy is already detached on disk.
        loaded, meta = load_latest_checkpoint(out_dir)
        assert loaded is not None and meta["step"] == 1000
        assert meta["file"] == CKPT_TEMPLATE.format(step=1000)
        assert isinstance(meta["loss"], float)
        for k, v in loaded["model_state_dict"].items():
            assert torch.equal(v, model.state_dict()[k]), f"weight mismatch: {k}"
        assert "optimizer_state_dict" in loaded

        # Resume: next save lands at step 1001 and becomes latest.
        _train_steps(model, opt, 1)
        save_checkpoint_parallel(out_dir, {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "step": 1001,
        }, 1001, wait=True)
        loaded2, meta2 = load_latest_checkpoint(out_dir)
        assert meta2["step"] == 1001
        for k, v in loaded2["model_state_dict"].items():
            assert torch.equal(v, model.state_dict()[k])


def test_parallel_save_does_not_block_and_copies():
    """Background save returns immediately; payload is immune to later updates."""
    with tempfile.TemporaryDirectory() as tmp:
        model = _make_model()
        out_dir = Path(tmp) / "ckpts"
        path = save_checkpoint_parallel(
            out_dir, {"model_state_dict": model.state_dict()}, 42, wait=False
        )
        # Mutate the model after the save call: the saved copy must not change.
        with torch.no_grad():
            model.weight.add_(1.0)
        # Force a synchronous re-save of the mutated state to compare against.
        save_checkpoint_parallel(
            out_dir, {"model_state_dict": model.state_dict()}, 43, wait=True
        )
        saved42 = torch.load(path, map_location="cpu", weights_only=False)
        saved43 = torch.load(
            out_dir / CKPT_TEMPLATE.format(step=43), map_location="cpu", weights_only=False
        )
        assert not torch.allclose(saved42["model_state_dict"]["weight"], saved43["model_state_dict"]["weight"])
        _, meta = load_latest_checkpoint(out_dir)
        assert meta["step"] == 43


def test_upload_failure_is_not_fatal():
    """Missing kaggle credentials must log, not raise."""
    with tempfile.TemporaryDirectory() as tmp:
        ok = upload_to_kaggle_dataset(tmp, "nobody/definitely-not-a-dataset")
        # False on local env without the kaggle package / creds; never raises.
        assert ok in (True, False)


def test_checkpointer_triggers():
    """every_steps OR every_secs trigger; force saves regardless; busy skips."""
    with tempfile.TemporaryDirectory() as tmp:
        model = _make_model()
        calls = []
        ckpter = KaggleCheckpointer(
            tmp,
            build_ckpt=lambda step: {"model_state_dict": model.state_dict(), "step": step},
            every_secs=0.0,  # time trigger always fires
            every_steps=1000,
            logger=calls.append,
        )
        assert ckpter.should_save(10)  # first save
        p = ckpter.maybe_save(10, wait=True)
        assert p is not None and p.exists()
        # Force a second save: allowed even right after the first.
        p2 = ckpter.maybe_save(11, force=True, wait=True)
        assert p2 is not None

        ckpter2 = KaggleCheckpointer(
            tmp,
            build_ckpt=lambda step: {"step": step},
            every_secs=3600.0,
            every_steps=100,
            logger=calls.append,
        )
        ckpter2.maybe_save(0, wait=True)
        assert not ckpter2.should_save(50)   # neither 100 steps nor 1h elapsed
        assert ckpter2.should_save(100)      # step trigger
        assert ckpter2.maybe_save(50) is None  # no trigger -> no save
        # While a background save runs, triggers are suppressed.
        ckpter2._busy.set()
        assert not ckpter2.should_save(200)
        ckpter2._busy.clear()

        # finalize always saves synchronously and becomes latest.
        ckpter3 = KaggleCheckpointer(
            tmp,
            build_ckpt=lambda step: {"step": step},
            every_secs=3600.0,
            every_steps=1000,
            logger=calls.append,
        )
        ckpter3.finalize(500)
        _, meta = load_latest_checkpoint(tmp)
        assert meta["step"] == 500


def test_resume_from_scanned_files_when_latest_missing():
    """Without latest.json, resume picks the highest checkpoint_step file."""
    with tempfile.TemporaryDirectory() as tmp:
        model = _make_model()
        for step in (100, 250):
            save_checkpoint_parallel(
                Path(tmp),
                {"model_state_dict": model.state_dict(), "step": step},
                step,
                wait=True,
            )
        (Path(tmp) / "latest.json").unlink()
        ckpt, meta = load_latest_checkpoint(tmp)
        assert meta["step"] == 250
        assert torch.equal(ckpt["model_state_dict"]["weight"], model.state_dict()["weight"])


if __name__ == "__main__":
    test_save_and_resume_weights_match()
    test_parallel_save_does_not_block_and_copies()
    test_upload_failure_is_not_fatal()
    test_checkpointer_triggers()
    test_resume_from_scanned_files_when_latest_missing()
    print("all checkpoint tests passed")
