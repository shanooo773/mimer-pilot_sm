"""Reuse validated image-audit evidence and matching training runs."""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import cv2
import pandas as pd

from src.kaggle_baseline import EXTENSIONS, PACKAGES, audit_dataset, inside, new_run, write_json
from src.training_runtime import atomic_json

# Exact audit-code hashes shipped in the preceding notebook. Removing the licensing
# gate does not change its audit_dataset, classify_duplicates, ID_PATTERN or _file_state.
# Accept that known signature while retaining artifact hashes and current file-state checks.
LEGACY_AUDIT_CODE = {
    "kaggle_baseline.py": "e871344440b300e90f1d5e5a33856424000383421bf9f281c4cf4ea4fdd7bb97",
    "dataset_audit.py": "fa9ad9005c4a878be3b9917a755e7c3f13cd4322994badc4826dcc13d4090241",
    "notebook_state.py": "3e00d02f301b95622c7c112e447dd318b5eb5c15c225deeec026dd1530c39858",
    "prepare_lcc_fasd.py": "5fdbc23193d0b74f0e8eb51cb6465222ed0bc8503834b9f2e7c530b33c827096",
}


def _audit_code():
    """Bind caches to audit behavior, so unrelated runner edits do not force decoding."""
    result = {}
    for filename, names in {
        "kaggle_baseline.py": {"audit_dataset"},
        "dataset_audit.py": {"classify_duplicates"},
        "notebook_state.py": {"_file_state"},
        "prepare_lcc_fasd.py": {"ID_PATTERN"},
    }.items():
        tree = ast.parse(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        nodes = [n for n in tree.body if getattr(n, "name", None) in names or (
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
        result[filename] = hashlib.sha256("\n".join(ast.dump(n) for n in nodes).encode()).hexdigest()
    return result


def select_training_run(workspace, dataset_root, project_root, source_hashes, *,
                        run_a, run_b, cpu_threads, resume=True):
    """Resume only identical source, dataset mount, requested protocols and environment."""
    work, data, project = (Path(p).resolve() for p in (workspace, dataset_root, project_root))
    signature = dict(schema_version=1, dataset_root=str(data), source_hashes=source_hashes,
                     experiments=dict(A=run_a, B=run_b), cpu_threads=cpu_threads,
                     python=sys.version, opencv=cv2.__version__,
                     packages={name: importlib.metadata.version(name) for name in (*PACKAGES, "psutil")})
    pointer = work / "active_run.json"
    if resume and pointer.is_file():
        saved = json.loads(pointer.read_text(encoding="utf-8"))
        run = Path(saved["run_dir"]).resolve()
        if not run.is_relative_to(work / "runs"):
            raise ValueError("Saved run pointer escapes workspace/runs")
        if saved.get("signature") == signature and run.is_dir():
            metadata = json.loads((run / "resume_signature.json").read_text(encoding="utf-8"))
            if metadata != signature:
                raise ValueError("Saved run signature changed")
            print("Resuming matching run:", run)
            return run
    run = new_run(work / "runs", data, project)
    atomic_json(run / "resume_signature.json", signature)
    atomic_json(pointer, dict(run_dir=str(run), signature=signature))
    print("Created run:", run)
    return run


def _file_state(root, expected):
    """Cheap path/size/mtime checks; no image bytes or pixels read."""
    rows = []
    for split, classes in expected.items():
        for label, count in classes.items():
            folder = root / f"LCC_FASD_{split}" / label
            entries = sorted(folder.iterdir())
            files = [p for p in entries if p.is_file() and p.suffix.lower() in EXTENSIONS]
            if len(files) != count or any(
                p.is_dir() or (p.suffix.lower() not in EXTENSIONS and p.name not in {".DS_Store", "Thumbs.db"})
                for p in entries
            ):
                raise ValueError(f"Dataset layout/count changed: {split}/{label}")
            for path in files:
                stat = path.stat()
                rows.append([path.relative_to(root).as_posix(), stat.st_size, stat.st_mtime_ns])
    return rows


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_with_cache(dataset_root, output_dir, cache_dir, *, force=False, expected=None):
    """Reuse only a successful full audit bound to this root, files, and audit code.

    Stat checks do not detect deliberately preserved size/mtime changes. Selected source
    bytes are independently rehashed by run_paired_baselines immediately before use.
    Force a full audit for content assurance beyond this local unchanged-file cache.
    """
    root, out, cache = (Path(p).resolve() for p in (dataset_root, output_dir, cache_dir))
    if inside(cache, root) or inside(root, cache) or inside(out, cache) or inside(cache, out):
        raise ValueError("Audit cache must be separate from dataset and run directory")
    if expected is None:
        from src.kaggle_baseline import EXPECTED
        expected = EXPECTED
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(schema_version=2, dataset_root=str(root), expected=expected,
                     opencv=cv2.__version__, audit_code=_audit_code())
    legacy_signature = dict(signature, schema_version=1, audit_code=LEGACY_AUDIT_CODE)
    reason = "forced full audit" if force else "no matching verified cache"
    if not force:
        try:
            manifest = json.loads((cache / "audit_cache.json").read_text(encoding="utf-8"))
            if manifest["signature"] not in (signature, legacy_signature):
                raise ValueError("dataset root, audit code, or environment changed")
            if manifest["files"] != _file_state(root, expected):
                raise ValueError("dataset file state changed")
            for name, digest in manifest["artifacts"].items():
                if name not in ("dataset_inventory.csv", "integrity_report.json") or _digest(cache / name) != digest:
                    raise ValueError("cached audit artifact changed")
            if set(manifest["artifacts"]) != {"dataset_inventory.csv", "integrity_report.json"}:
                raise ValueError("missing cache artifacts")
            index = pd.read_csv(cache / "dataset_inventory.csv", keep_default_na=False)
            report = json.loads((cache / "integrity_report.json").read_text(encoding="utf-8"))
            if report["errors"] or report["readable_images"] != len(index) or len(index) != len(manifest["files"]):
                raise ValueError("cached audit is incomplete or unsuccessful")
            for name in manifest["artifacts"]:
                shutil.copyfile(cache / name, out / name)
            write_json(out / "audit_cache.json", manifest)
            write_json(out / "audit_reuse.json", dict(reused=True, cache_dir=str(cache),
                validation="artifact checksums and current path/size/mtime; selected sources rehashed before preparation"))
            print(f"Technical status: reused successful {len(index):,}-image audit (file state unchanged).")
            return index, report
        except (OSError, ValueError, KeyError, TypeError) as exc:
            reason = str(exc)
    print(f"Technical status: full decode/hash audit needed ({reason}).")
    before = _file_state(root, expected)
    index, report = audit_dataset(root, out, expected=expected)
    after = _file_state(root, expected)
    if before != after:
        raise ValueError("Dataset changed during full audit; cache not saved")
    write_json(out / "audit_reuse.json", dict(reused=False, reason=reason))
    if not report["errors"] and report["readable_images"] == len(index):
        manifest = dict(signature=signature, files=after, artifacts={
            name: _digest(out / name) for name in ("dataset_inventory.csv", "integrity_report.json")})
        write_json(out / "audit_cache.json", manifest)
        try:
            cache.mkdir(parents=True, exist_ok=True)
            for name in manifest["artifacts"]:
                shutil.copyfile(out / name, cache / name)
            write_json(cache / "audit_cache.json", manifest)
        except OSError as exc:
            print(f"Audit succeeded; cache destination is not writable: {exc}. Reuse the audit files in this run instead.")
    return index, report
