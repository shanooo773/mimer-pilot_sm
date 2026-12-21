"""Progress, verified configuration checkpoints and atomic result publishing only."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import uuid

import psutil

from src.kaggle_baseline import export_compact, write_json


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        write_json(temporary, value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ProgressMonitor:
    """External heartbeat; does not wrap or change individual inference timings."""
    def __init__(self, stage, destination, *, worker_log=None, interval=15):
        self.stage = stage
        self.destination = Path(destination)
        self.worker_log = Path(worker_log) if worker_log else None
        self.interval = interval
        self.stop = threading.Event()
        self.started = time.perf_counter()
        self.thread = None

    def sample(self):
        parent = psutil.Process()
        rss = parent.memory_info().rss
        children_rss = 0
        for child in parent.children(recursive=True):
            try:
                children_rss += child.memory_info().rss
            except psutil.Error:
                pass
        elapsed = time.perf_counter() - self.started
        row = dict(stage=self.stage, elapsed_seconds=round(elapsed, 2),
                   parent_rss_bytes=rss, children_rss_bytes=children_rss,
                   available_memory_bytes=psutil.virtual_memory().available)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        with self.destination.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        detail = ""
        if self.worker_log and self.worker_log.is_file():
            with self.worker_log.open("rb") as stream:
                stream.seek(max(0, self.worker_log.stat().st_size - 2048))
                lines = stream.read().decode("utf-8", errors="replace").splitlines()
            if lines:
                detail = " | " + lines[-1][:180]
        print(f"[{self.stage}] {elapsed:.0f}s elapsed | parent RSS {rss / 2**20:.0f} MiB | "
              f"workers RSS {children_rss / 2**20:.0f} MiB | "
              f"available {row['available_memory_bytes'] / 2**30:.1f} GiB{detail}", flush=True)

    def _watch(self):
        while not self.stop.wait(self.interval):
            try:
                self.sample()
            except (OSError, psutil.Error) as exc:
                print(f"Progress sampling unavailable: {exc}", flush=True)

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2)
        self.sample()


def checkpoint_valid(directory, context_key, experiment, configuration):
    """A completed model is never loaded merely to determine whether to skip it."""
    directory = Path(directory)
    try:
        record = json.loads((directory / "completed.json").read_text(encoding="utf-8"))
        if (record["context_key"], record["experiment"], record["configuration"]) != (
            context_key, experiment, configuration
        ):
            return False
        if not record["artifacts"]:
            return False
        for name, digest in record["artifacts"].items():
            path = directory / name
            if not path.resolve().is_relative_to(directory.resolve()) or file_digest(path) != digest:
                return False
        required = {"replay_svm.joblib", "metrics_detailed.csv", "metrics_summary.csv", "trial_decisions.csv",
                    "resources.json", "calibration.json", "confusion_matrices.csv", "configuration.json"}
        return required <= set(record["artifacts"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_checkpoint(directory, context_key, experiment, configuration):
    directory = Path(directory)
    required = {"replay_svm.joblib", "metrics_detailed.csv", "metrics_summary.csv", "trial_decisions.csv",
                "resources.json", "calibration.json", "confusion_matrices.csv", "configuration.json"}
    if not all((directory / name).is_file() for name in required):
        raise ValueError("Worker did not finish required result artifacts; configuration cannot be checkpointed")
    artifacts = {p.relative_to(directory).as_posix(): file_digest(p)
                 for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "completed.json"}
    atomic_json(directory / "completed.json", dict(context_key=context_key,
        experiment=experiment, configuration=configuration, artifacts=artifacts))


def publish_results(run, destination):
    """Publish a complete ZIP atomically, preserving the previous ZIP on failure."""
    run, destination = Path(run).resolve(), Path(destination).resolve()
    if destination.suffix.lower() != ".zip" or destination.is_relative_to(Path("/kaggle/input").resolve()):
        raise ValueError("Results destination must be a writable output ZIP")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = f".ipa_export_{uuid.uuid4().hex}.zip"
    temporary = run / temporary_name
    try:
        export_compact(run, archive_name=temporary_name)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Results saved: {destination}", flush=True)
    return destination
