"""Kaggle-friendly checkpointing for Crystalite v2 (Phase 2).

Training on Kaggle T4 notebooks loses /kaggle/working when the 12h session
ends, so every checkpoint MUST also reach a Kaggle Dataset. This module
implements the Phase 2 checkpoint rules:

  - Trigger: every ``every_secs`` seconds OR every ``every_steps`` steps,
    whichever comes first (plus explicit force/finalize saves).
  - Parallel: the state dict is deep-copied to CPU on the training thread
    (no race with the optimizer), then ``torch.save`` + ``latest.json`` +
    Kaggle Dataset upload all run in a background thread. Training does not
    stop while the upload runs.
  - Resume: :func:`load_latest_checkpoint` reads ``latest.json`` (or falls
    back to scanning ``checkpoint_step_*.pt``) so a restarted notebook
    resumes at step+1 instead of restarting from 0.

The Kaggle upload is best-effort: if the ``kaggle`` package or credentials
are unavailable (e.g. local dev), the checkpoint still lands in
``/kaggle/working`` (or any local ``output_dir``) and the failure is logged
without raising. Upload failures must never kill a training run.
"""

from __future__ import annotations

import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch

CKPT_TEMPLATE = "checkpoint_step_{step:06d}.pt"
CKPT_PATTERN = re.compile(r"^checkpoint_step_(\d+)\.pt$")
LATEST_NAME = "latest.json"
DATASET_METADATA_NAME = "dataset-metadata.json"


def _ensure_dataset_metadata(folder: Path, handle: str, title: Optional[str]) -> None:
    """Write ``dataset-metadata.json`` into ``folder`` unless it already exists.

    ``KaggleApi.dataset_create_version`` refuses to run without it, which is
    how the first Phase 2 kernel run failed to upload checkpoints.
    """
    meta_path = folder / DATASET_METADATA_NAME
    if meta_path.exists():
        return
    owner, slug = handle.split("/", 1)
    meta = {
        "title": title or slug,
        "id": handle,
        "licenses": [{"name": "CC0-1.0"}],
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def _stage_snapshot(
    out_dir: Path, files: Sequence[str], handle: str, title: Optional[str]
) -> Path:
    """Build a tiny staging dir (hardlinks, falling back to copies) holding
    only ``files``. Kaggle dataset versions are snapshots, so pushing the
    whole checkpoint directory would re-upload every past checkpoint on each
    save (terabytes over a 100k-step run); pushing just the newest file keeps
    every upload bounded. Older checkpoints stay reachable through previous
    dataset versions (the version notes record the step)."""
    staging = Path(tempfile.mkdtemp(prefix="kaggle_ckpt_upload_"))
    for name in files:
        src = out_dir / name
        dst = staging / name
        if not src.exists():
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    _ensure_dataset_metadata(staging, handle, title)
    return staging


def _cli_create_version(folder: Path, notes: str, timeout_secs: float = 900.0) -> None:
    """Push one dataset version via the kaggle CLI in a hard-timed subprocess.

    The in-process ``api.dataset_create_version`` call has no timeout and
    hung forever on two Phase 1 runs and one Phase 2 run (kernel stuck
    RUNNING, no versions pushed, ``_busy`` blocked every later save). A
    fresh process per attempt cannot wedge the caller, and
    ``subprocess.run(timeout=...)`` kills a stalled HTTP call.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "version",
         "-p", str(folder), "-m", notes],
        capture_output=True, text=True, timeout=timeout_secs,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"kaggle CLI exited {proc.returncode}\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )


def _to_cpu(obj: Any) -> Any:
    """Deep-copy a checkpoint payload with every tensor moved to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        converted = [_to_cpu(v) for v in obj]
        return type(obj)(converted) if isinstance(obj, list) else tuple(converted)
    return copy.deepcopy(obj)


def upload_to_kaggle_dataset(
    local_dir: str | os.PathLike,
    dataset_handle: str,
    title: Optional[str] = None,
    logger: Callable[[str], None] = print,
    snapshot_files: Optional[Sequence[str]] = None,
    version_notes: Optional[str] = None,
) -> bool:
    """Upload a new version of a Kaggle Dataset from ``local_dir``.

    Args:
        local_dir: directory whose files make up the dataset version.
        dataset_handle: "<owner>/<dataset-slug>" of the target dataset.
        title: dataset title used only when creating the dataset fresh.
        snapshot_files: if given, stage (hardlink) only these files from
            ``local_dir`` and upload that snapshot instead of the whole
            directory. Missing files are skipped silently.
        version_notes: free-form notes recorded on the dataset version.

    Returns True on success, False on any failure (logged, never raised).
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as exc:  # pragma: no cover - depends on env
        logger(f"[kaggle-upload] kaggle package unavailable ({exc}); keeping local copy only.")
        return False
    staging: Optional[Path] = None
    try:
        api = KaggleApi()
        api.authenticate()
        owner, slug = dataset_handle.split("/", 1)
        existing_title: Optional[str] = None
        existing = set()
        for d in api.dataset_list(mine=True):
            existing.add(f"{d.ref}")
            if f"{d.ref}" == dataset_handle:
                existing_title = getattr(d, "title", None)
        if snapshot_files is not None:
            staging = _stage_snapshot(
                Path(local_dir), snapshot_files, dataset_handle, existing_title or title
            )
            target = str(staging)
        else:
            _ensure_dataset_metadata(Path(local_dir), dataset_handle, existing_title or title)
            target = str(local_dir)
        notes = version_notes or f"auto update {time.strftime('%Y-%m-%d %H:%M:%S')}"
        if dataset_handle in existing:
            # Hard-bounded CLI push; a second attempt covers transient
            # failures. No in-process fallback after a timeout: that call
            # hangs the same way.
            last_err: Optional[Exception] = None
            for attempt in range(2):
                try:
                    _cli_create_version(Path(target), notes)
                    break
                except subprocess.TimeoutExpired as exc:
                    last_err = exc
                    logger(f"[kaggle-upload] CLI TIMEOUT (attempt {attempt + 1}/2) "
                           f"for {dataset_handle}")
                except Exception as exc:
                    msg = str(exc)
                    if "version" in msg.lower() and "exist" in msg.lower():
                        last_err = None
                        break
                    last_err = exc
                    logger(f"[kaggle-upload] CLI attempt {attempt + 1}/2 failed: {msg}")
            if last_err is not None:
                raise last_err
        else:
            api.dataset_create_new(
                folder=target,
                owner_slug=owner,
                dataset_title=title or slug,
            )
        logger(f"[kaggle-upload] uploaded {target} -> {dataset_handle} ({notes})")
        return True
    except Exception:
        logger(
            "[kaggle-upload] FAILED for "
            f"{local_dir} -> {dataset_handle}:\n{traceback.format_exc()}"
        )
        return False
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def save_checkpoint_parallel(
    output_dir: str | os.PathLike,
    ckpt: dict,
    step: int,
    dataset_handle: Optional[str] = None,
    wait: bool = False,
    logger: Callable[[str], None] = print,
    done: Optional[threading.Event] = None,
) -> Path:
    """Save ``ckpt`` for ``step`` without blocking training.

    The payload is deep-copied to CPU on the calling thread (safe against
    later in-place optimizer/model updates), then a background thread writes
    ``checkpoint_step_XXXXXX.pt`` + ``latest.json`` and, if
    ``dataset_handle`` is given, pushes the newest checkpoint +
    ``latest.json`` to the Kaggle Dataset (snapshot upload, so the transfer
    stays bounded no matter how many checkpoints exist).

    Args:
        wait: if True, block until the background save (including upload)
            finishes. Used by tests and final saves.
        done: optional event set when the background save completes.

    Returns the local checkpoint path (file may still be writing unless
    ``wait=True``).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CKPT_TEMPLATE.format(step=int(step))
    payload = _to_cpu(ckpt)
    meta = {
        "step": int(step),
        "file": path.name,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if "epoch" in ckpt:
        meta["epoch"] = ckpt["epoch"]
    if "loss" in ckpt and isinstance(ckpt["loss"], (int, float)):
        meta["loss"] = float(ckpt["loss"])
    done_event = done if done is not None else threading.Event()

    def _worker() -> None:
        try:
            tmp = path.with_suffix(".tmp")
            torch.save(payload, tmp)
            os.replace(tmp, path)
            latest_tmp = out_dir / (LATEST_NAME + ".tmp")
            latest_tmp.write_text(json.dumps(meta, indent=2))
            os.replace(latest_tmp, out_dir / LATEST_NAME)
            logger(f"[ckpt] saved {path.name} (step {step})")
            if dataset_handle:
                upload_to_kaggle_dataset(
                    out_dir,
                    dataset_handle,
                    logger=logger,
                    snapshot_files=[LATEST_NAME, path.name],
                    version_notes=f"checkpoint step {step}",
                )
        except Exception:
            logger(f"[ckpt] save FAILED for step {step}:\n{traceback.format_exc()}")
        finally:
            done_event.set()

    threading.Thread(target=_worker, name=f"ckpt-save-{step}", daemon=True).start()
    if wait:
        done_event.wait()
    return path


def load_latest_checkpoint(
    output_dir: str | os.PathLike,
    map_location: str = "cpu",
    logger: Callable[[str], None] = print,
) -> tuple[Optional[dict], Optional[dict]]:
    """Find and load the newest checkpoint in ``output_dir``.

    Prefers the step recorded in ``latest.json``; falls back to the highest
    numbered ``checkpoint_step_*.pt`` on disk. Returns ``(ckpt, meta)``
    where meta contains at least ``{"step", "file"}``, or ``(None, None)``
    when nothing exists yet.
    """
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return None, None

    meta: Optional[dict] = None
    latest_path = out_dir / LATEST_NAME
    if latest_path.exists():
        try:
            meta = json.loads(latest_path.read_text())
        except Exception as exc:
            logger(f"[ckpt-resume] unreadable {latest_path} ({exc}); scanning files.")

    candidate: Optional[Path] = None
    if meta and meta.get("file"):
        maybe = out_dir / str(meta["file"])
        if maybe.exists():
            candidate = maybe
    if candidate is None:
        best_step = -1
        for fname in glob.glob(str(out_dir / "checkpoint_step_*.pt")):
            match = CKPT_PATTERN.match(os.path.basename(fname))
            if match and int(match.group(1)) > best_step:
                best_step = int(match.group(1))
                candidate = Path(fname)
        if candidate is not None:
            meta = {"step": best_step, "file": candidate.name}

    if candidate is None:
        return None, None
    try:
        ckpt = torch.load(candidate, map_location=map_location, weights_only=False)
        logger(f"[ckpt-resume] loaded {candidate.name} (step {meta.get('step')})")
        return ckpt, meta
    except Exception:
        logger(f"[ckpt-resume] FAILED loading {candidate}:\n{traceback.format_exc()}")
        return None, meta


class KaggleCheckpointer:
    """Trigger-aware wrapper used inside the Notebook 2 training loop.

    Holds the "every 600 s OR every 1000 steps" state so the loop body is a
    single ``checkpointer.maybe_save(step, extra={...})`` call.
    """

    def __init__(
        self,
        output_dir: str | os.PathLike,
        build_ckpt: Callable[[int], dict],
        dataset_handle: Optional[str] = None,
        every_secs: float = 600.0,
        every_steps: int = 1000,
        logger: Callable[[str], None] = print,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.build_ckpt = build_ckpt
        self.dataset_handle = dataset_handle
        self.every_secs = float(every_secs)
        self.every_steps = int(every_steps)
        self.logger = logger
        self._last_save_time: Optional[float] = None
        self._last_save_step = 0
        self._busy = threading.Event()

    def should_save(self, step: int) -> bool:
        if self._busy.is_set():
            return False
        if self._last_save_time is None:
            return True
        if int(step) - self._last_save_step >= self.every_steps > 0:
            return True
        return (time.time() - self._last_save_time) >= self.every_secs > 0

    def maybe_save(
        self,
        step: int,
        force: bool = False,
        wait: bool = False,
        extra: Optional[dict] = None,
    ) -> Optional[Path]:
        """Save if a trigger fired (or ``force``); returns the path or None."""
        if not force and not self.should_save(step):
            return None
        ckpt = self.build_ckpt(int(step))
        if extra:
            ckpt.update(extra)
        return self.save_now(step, ckpt=ckpt, wait=wait)

    def save_now(
        self,
        step: int,
        ckpt: Optional[dict] = None,
        wait: bool = False,
    ) -> Path:
        ckpt = self.build_ckpt(int(step)) if ckpt is None else ckpt
        if wait:
            # Synchronous path: still go through the CPU copy for parity.
            path = save_checkpoint_parallel(
                self.output_dir,
                ckpt,
                step,
                dataset_handle=self.dataset_handle,
                wait=True,
                logger=self.logger,
            )
        else:
            self._busy.set()
            done = threading.Event()

            def _clear() -> None:
                self._busy.clear()

            # Wrap the completion event so the guard clears afterwards.
            path = save_checkpoint_parallel(
                self.output_dir,
                ckpt,
                step,
                dataset_handle=self.dataset_handle,
                wait=False,
                logger=self.logger,
                done=done,
            )
            threading.Thread(
                target=lambda: (done.wait(), _clear()), daemon=True
            ).start()
        self._last_save_time = time.time()
        self._last_save_step = int(step)
        return path

    def finalize(self, step: int) -> Path:
        """Block until the final checkpoint (and its upload) is complete."""
        return self.save_now(step, wait=True)
