"""Build the offline CPU-only notebook for the frozen paired A/B protocols."""
from pathlib import Path
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(kind, source, hidden=False):
    value = dict(cell_type=kind, id=f"cell-{len(cells):02d}",
                 metadata={"jupyter": {"source_hidden": True}} if hidden else {},
                 source=textwrap.dedent(source).strip().splitlines(keepends=True))
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    cells.append(value)


cell("markdown", """
# IPA paired baselines: historical A and corrected B

Self-contained code and frozen metadata. CPU only; no clone, dataset download or GPU needed.
Keep **faber24/lcc-fasd** attached. The notebook omits `metadata.kaggle.dataSources` so it does not
explicitly clear existing attachments. Read-only inputs stay untouched; outputs use `/kaggle/working`.

**Training defaults: A and B ON, CPU threads 2, official evaluation OFF.**
Technical status: the user reports all 18,827 images decoded successfully on Kaggle, with zero failures.
Licensing status: the publication identifies scientific research as an intended use; the mirror license
is **Unknown**, retained as an informational research limitation. This notebook does not claim an
open license. No authorization file, confirmation flag or licensing check is required for execution.
[Dataset](https://www.kaggle.com/datasets/faber24/lcc-fasd) Â·
[Publication](https://doi.org/10.1109/CSITechnol.2019.8895208).

| Experiment | Selected sources train/validation | Paired trials train/validation | C-search groups |
|---|---:|---:|---|
| A: historical | 788/582 | 1182/873 | Original filename IDs |
| B: corrected | 800/570 | 1200/855 | Connected components of filename IDs and exact duplicates |

Both preserve the same 1,370 paths and original image preparation, LBP, scaler, SVM and retake logic.
B moves only `[linked-ID-B]` alongside `[linked-ID-A]` into training. **Different validation samples mean differences
cannot be attributed solely to leakage correction.** Filename grouping does not prove real subject
independence. Official evaluation is integrity-audited only; no evaluation scoring branch is provided.
""")
cell("code", '''
from pathlib import Path
import os
import sys
ON_KAGGLE = Path("/kaggle/input").is_dir()
LOCAL_PROJECT = Path.cwd()
DATASET_ROOT = (Path("/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD") if ON_KAGGLE
                else LOCAL_PROJECT / "LCC-FASD" / "LCC_FASD")
WORKSPACE = Path("/kaggle/working/ipa_baseline") if ON_KAGGLE else LOCAL_PROJECT / "kaggle_runs"
RUN_EXPERIMENT_A = True
RUN_EXPERIMENT_B = True
AUDIT_CACHE_DIR = WORKSPACE / "audit_cache"  # May point to an attached prior cache (read-only on hits).
FORCE_FULL_AUDIT = False
RESUME_COMPLETED = True  # Same source/environment/settings: skip verified completed configurations.
RESULTS_ZIP = Path("/kaggle/working/IPA_Results.zip") if ON_KAGGLE else WORKSPACE / "IPA_Results.zip"
FINAL_EVALUATION = False  # Locked out of this workflow; leave False.
CPU_THREADS = 2
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = str(CPU_THREADS)
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
if FINAL_EVALUATION:
    raise ValueError("Official evaluation scoring is excluded")
print("Dataset:", DATASET_ROOT)
print("Workspace:", WORKSPACE)
print("Training flags A/B:", RUN_EXPERIMENT_A, RUN_EXPERIMENT_B)
print("Official evaluation scoring: disabled")
''')
cell("markdown", """
## Dependencies

No automatic upgrades. If an import is missing, install only the printed packages in a separate cell,
restart if needed, then rerun. Internet can stay OFF when dependencies are present. `psutil` supplies
Windows peak working-set/current RSS; Linux peak RSS uses getrusage. Fresh CPU workers isolate each
configuration's memory measurement. Original model sklearn metadata (1.10.0) differs from the exported
Kaggle audit (1.6.1); numerical reproduction is checked, not promised across environments.
""")
cell("code", '''
import importlib
required = {"cv2": "opencv-python-headless", "numpy": "numpy", "pandas": "pandas",
            "scipy": "scipy", "sklearn": "scikit-learn", "skimage": "scikit-image",
            "matplotlib": "matplotlib", "joblib": "joblib", "psutil": "psutil"}
missing = []
for module, package in required.items():
    try:
        importlib.import_module(module)
    except ImportError:
        missing.append(package)
if missing:
    raise RuntimeError("Missing dependencies. In a separate cell: %pip install " + " ".join(missing))
import cv2
cv2.setNumThreads(CPU_THREADS)
print("CPU dependencies available. OpenCV:", cv2.__version__)
''')
cell("markdown", """
## Restore code and frozen metadata

The collapsed cell contains source text, reference metric CSVs, approved source metadata and
historical trial keys. Hashes check internal consistency, not official provenance. No images or
historical model pickles are bundled. Matching interrupted runs resume; incompatible source/environment
or settings create a fresh run. Historical outputs and original source files remain untouched.
""")
paths = [ROOT / "main.py", ROOT / "requirements.txt", ROOT / "KAGGLE_BASELINE_README.md",
         *sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "protocols").glob("lcc_baseline_v1*"))]
payload = {p.relative_to(ROOT).as_posix(): p.read_bytes().decode("utf-8") for p in paths}
for name in ("lcc_fasd", "lcc_fasd_clean_train", "lcc_fasd_image"):
    payload[f"reference_metrics/{name}.csv"] = (ROOT / "outputs" / name / "metrics_summary.csv").read_bytes().decode("utf-8")
hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in payload.items()}
restore = '''
import hashlib
import json
import tempfile
import shutil
from IPython.display import display, FileLink
if not DATASET_ROOT.is_dir():
    raise FileNotFoundError(f"Attach faber24/lcc-fasd or correct DATASET_ROOT: {DATASET_ROOT}")
WORKSPACE, DATASET_ROOT = WORKSPACE.resolve(), DATASET_ROOT.resolve()
if WORKSPACE.is_relative_to(DATASET_ROOT) or DATASET_ROOT.is_relative_to(WORKSPACE):
    raise ValueError("Workspace and dataset paths must not overlap")
if ON_KAGGLE and not WORKSPACE.is_relative_to(Path("/kaggle/working")):
    raise ValueError("Kaggle outputs must stay under /kaggle/working")
for protected in (LOCAL_PROJECT / "outputs", LOCAL_PROJECT / "data", LOCAL_PROJECT / "data_lcc", LOCAL_PROJECT / "src", LOCAL_PROJECT / "protocols"):
    if WORKSPACE.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(WORKSPACE):
        raise ValueError(f"Workspace overlaps protected project location: {protected}")
WORKSPACE.mkdir(parents=True, exist_ok=True)
PROJECT_ROOT = Path(tempfile.mkdtemp(prefix="source_", dir=WORKSPACE))
for name, content in BUNDLED_SOURCE.items():
    path = PROJECT_ROOT / name
    if not path.resolve().is_relative_to(PROJECT_ROOT):
        raise ValueError("Invalid bundled path")
    raw = content.encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f"Bundled checksum mismatch: {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
for name in list(sys.modules):
    if name == "src" or name.startswith("src."):
        del sys.modules[name]
sys.path.insert(0, str(PROJECT_ROOT))
from src.kaggle_baseline import write_json
from src.notebook_state import audit_with_cache, select_training_run
from src.paired_baseline import validate_frozen_protocol, run_paired_baselines
from src.training_runtime import ProgressMonitor, publish_results
if Path(AUDIT_CACHE_DIR).resolve().is_relative_to(DATASET_ROOT):
    raise ValueError("Audit cache must not be written inside the dataset")
licensing_limitation = dict(mirror_license="Unknown", dataset_ref="faber24/lcc-fasd",
    note="Scientific research is an intended use in the publication. Applicable mirror licensing remains unresolved; no open license is asserted. Informational limitation only.")
print("Research limitation: Kaggle mirror license is Unknown (informational only).")
RUN_DIR = select_training_run(WORKSPACE, DATASET_ROOT, PROJECT_ROOT, SOURCE_HASHES,
    run_a=RUN_EXPERIMENT_A, run_b=RUN_EXPERIMENT_B, cpu_threads=CPU_THREADS, resume=RESUME_COMPLETED)
write_json(RUN_DIR / "licensing_limitation.json", licensing_limitation)
for name in BUNDLED_SOURCE:
    path = RUN_DIR / "source" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROJECT_ROOT / name, path)
write_json(RUN_DIR / "bundled_source_sha256.json", SOURCE_HASHES)
write_json(RUN_DIR / "requested_config.json", dict(dataset_root=str(DATASET_ROOT),
    experiment_A=RUN_EXPERIMENT_A, experiment_B=RUN_EXPERIMENT_B,
    audit_cache_dir=str(AUDIT_CACHE_DIR),
    force_full_audit=FORCE_FULL_AUDIT,
    resume_completed=RESUME_COMPLETED, results_zip=str(RESULTS_ZIP),
    final_evaluation=False, cpu_threads=CPU_THREADS, seed=42, trials_per_condition=3))
print("Run:", RUN_DIR)
'''
cell("code", "BUNDLED_SOURCE = " + repr(payload) + "\nSOURCE_HASHES = " + repr(hashes) + "\n" + textwrap.dedent(restore), hidden=True)
cell("markdown", """
## Integrity and compatibility

Reuse a successful cached full audit when its artifact hashes, audit code/environment, dataset root,
paths, sizes and modification times match. Otherwise decode/hash once and save the audit cache.
`FORCE_FULL_AUDIT=True` requests a fresh audit. A user-reported total alone is not an inventory cache.
Stat checks do not detect deliberately preserved size/mtime changes; selected source bytes are always
rehashed immediately before preparation. Evaluation never enters either experiment's sources,
components, fitting, calibration or model selection. Duplicate flags distinguish label conflict,
known-ID disagreement and missing IDs. The approved inventory contains 0 label conflicts, 4 groups
linking IDs 039/057, and 73 groups involving evaluation copies with missing IDs. Forty-two selected
sources have evaluation copies, so official evaluation cannot be described as duplicate-free.

Before training, the training/development inventory fingerprint, selected hashes and both partitions
must match the approved frozen version. A mismatch stops execution rather than resampling. The
historical A protocol explicitly retains its documented ID-boundary issue. Licensing is informational.
""")
cell("code", '''
with ProgressMonitor("integrity cache/check", RUN_DIR / "execution_progress.csv"):
    inventory, integrity = audit_with_cache(DATASET_ROOT, RUN_DIR, AUDIT_CACHE_DIR, force=FORCE_FULL_AUDIT)
print("Technical accessibility:", integrity["readable_images"], "readable /", integrity["total_images"], "images")
try:
    frozen_sources, protocol_spec = validate_frozen_protocol(inventory, PROJECT_ROOT / "protocols")
    COMPATIBLE = not integrity["errors"]
    compatibility = dict(compatible=COMPATIBLE, selected_sources=len(frozen_sources),
                         historical_sources="788/582", corrected_sources="800/570")
except (ValueError, KeyError) as exc:
    COMPATIBLE = False
    compatibility = dict(compatible=False, error=str(exc))
write_json(RUN_DIR / "protocol_compatibility.json", compatibility)
print(json.dumps(compatibility, indent=2))
display(FileLink(str(RUN_DIR / "integrity_report.json")))
''')
cell("markdown", """
## Train all six baseline configurations

Both experiment flags are enabled by default. Run All executes all six configurations after the
existing technical integrity and protocol checks. Licensing is documented as an informational limitation.
Original preparation runs once (seed 42, three trials); both protocols share its temporary JPEGs.
Workers run sequentially. Only the current images and a small float64 feature matrix are held in RAM;
feature arrays are released after fitting and the worker exits after saving its results. Heartbeats show
elapsed time, parent/worker RSS and available memory every 15 seconds; feature progress appears in logs.
Completed configurations are checksummed before being marked complete. Rerun Run All after a crash:
matching completed configurations are skipped; interrupted attempts are retained and restarted.

| Configuration | LBP | Fitting conditions | C selection |
|---|---|---|---|
| block_all | block, 531 features | all | Original grid, training-only GroupKFold |
| block_normal | block, 531 features | normal only | Original grid, training-only GroupKFold |
| image_all | image, 59 features | all | Fixed historical default C=1; no C selection |

The unchanged fit_cv method receives filename IDs for A and connected-component IDs for B. B binds
039/057 together in every inner fold. Original quality-threshold calibration reads only outer-training
initial frames (all training conditions, even for normal-only classifier fitting). No evaluation scores
or validation outcomes select C or thresholds.

Fresh CPU workers report APCER/BPCER/ACER, balanced/ordinary accuracy, overall and class-specific
retake rates, condition-specific before/after-retake confusion matrices and plots, original per-trial
latencies (mean/median/p95), training duration, model bytes and OS peak worker RSS. A exports
historical metric differences. Changes are not treated as proof of an improvement.

Training duration includes C-search plus final fit; calibration/features are separate. Peak worker
RSS includes imports/native libraries and plotting, excluding shared preparation (reported separately).
Inference is CPU wall time excluding file reads, without warmup, baseline before retake. Hardware and
library versions affect timings. Reused frames and simulated 90%-improved retakes are correlated trials,
not measured real-user behavior. A/B holdouts differ and are not pristine final tests.
""")
cell("code", '''
if RUN_EXPERIMENT_A or RUN_EXPERIMENT_B:
    if not COMPATIBLE:
        raise ValueError("Frozen protocol compatibility failed; inspect reports before training")
    run_paired_baselines(DATASET_ROOT, RUN_DIR, PROJECT_ROOT, inventory, integrity,
                         run_a=RUN_EXPERIMENT_A, run_b=RUN_EXPERIMENT_B,
                         cpu_threads=CPU_THREADS,
                         checkpoint_callback=lambda run: publish_results(run, RESULTS_ZIP))
else:
    print("Both experiments disabled by configuration. No training or evaluation scoring performed.")
''')
cell("markdown", """
## Compact results

Download **IPA_Results.zip** only. It includes audit/protocol reports, exact source/metadata snapshots,
tables, models, graphs and logs. It excludes raw input and temporary paired images. Paired JPEGs are
deleted on handled success or failure. The ZIP is atomically updated after each configuration and on
handled training errors. It remains available after a later kernel crash. Completed run directories also
remain on disk; rerun Run All to resume. Abrupt kernel termination may leave scratch directories, which
are excluded from exports. No results are fabricated in the shipped notebook.
""")
cell("code", '''
ARTIFACT_ZIP = publish_results(RUN_DIR, RESULTS_ZIP)
display(FileLink(str(ARTIFACT_ZIP)))
print("Download:", ARTIFACT_ZIP)
''')
cell("markdown", """
## Run on Kaggle

1. Import this notebook, keep **faber24/lcc-fasd** attached, and choose **Accelerator: None**.
2. Confirm `/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD` matches the dataset mount.
3. Reuse `audit_cache/` from the previous session if available. Set AUDIT_CACHE_DIR to its location.
   A valid cache avoids another full decode/hash audit, including caches from the preceding notebook.
4. Run All. Both experiments default to True (six configurations). Leave FINAL_EVALUATION=False.
   With both flags False, Run All only verifies/exports. Reruns resume matching verified checkpoints;
   set RESUME_COMPLETED=False only to deliberately start a fresh run.
5. Review experiments_comparison.csv, A's historical_comparison.csv files, resources_comparison.csv,
   confusion matrices, models, graphs and EXPERIMENT_REPORT.md.
6. Save the notebook version with outputs; download IPA_Results.zip from the link or output panel.
   Final and intermediate ZIP location: `/kaggle/working/IPA_Results.zip`.
   Also retain `audit_cache/` in Kaggle outputs for the next session. The ZIP contains its audit files.
   To reuse its cache, extract the two audit artifacts plus audit_cache.json
   into a separate directory and point AUDIT_CACHE_DIR there. Changed mounts invalidate the cache.

Windows: launch from the project root, set DATASET_ROOT to an already available dataset, and retain
the default kaggle_runs workspace. No dataset is downloaded by this notebook. Detailed instructions
and measurement definitions are bundled in KAGGLE_BASELINE_README.md.

Planning estimate (not a measured Kaggle benchmark): budget **10â€“30 minutes** for a complete CPU
run with a valid audit cache. A first full audit may add **5â€“20 minutes** depending on storage and
image resolution. Actual elapsed/phase times and memory are recorded; completed-worker times give
a rough remaining-time estimate. No neural-network training or algorithm improvements are introduced.
""")
notebook = dict(cells=cells, metadata=dict(
    kernelspec=dict(display_name="Python 3", language="python", name="python3"),
    language_info=dict(name="python", version="3.11"),
    kaggle=dict(isInternetEnabled=False, isGpuEnabled=False, accelerator="none")),
    nbformat=4, nbformat_minor=5)
destination = ROOT / "IPA_Kaggle_Baseline.ipynb"
destination.write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+"\n", encoding="utf-8")
print(f"Built {destination} ({destination.stat().st_size:,} bytes)")
