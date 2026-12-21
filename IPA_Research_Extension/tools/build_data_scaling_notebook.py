"""Build Phase 2 only; never rebuild or overwrite the frozen Phase 1 notebook."""
from pathlib import Path
import hashlib
import json
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]


def cell(kind,text,hidden=False):
    item=dict(cell_type=kind,id=f"scaling-{len(cells):02d}",metadata={"jupyter":{"source_hidden":True}} if hidden else {},
              source=textwrap.dedent(text).strip().splitlines(keepends=True))
    if kind=="code": item.update(execution_count=None,outputs=[])
    cells.append(item)


cell("markdown", """
# IPA Phase 2 — training-data scaling, frozen Experiment B holdout

**Run All: B0 → B1 → B2 → B3, CPU / 2 threads.** Attach `faber24/lcc-fasd`.
Original baseline files/results are preserved. No licensing gate or official evaluation scoring.
The mirror license remains **Unknown**, an informational research limitation.

| Level | Source paths | Genuine / spoof | Training components |
|---|---:|---:|---:|
| B0 | 800 | 452 / 348 | 78 |
| B1 | 1,600 | 800 / 800 | 78 |
| B2 | 3,200 | 972 / 2,228 | 78 |
| B3 | 6,625 | 972 / 5,653 | 78 |

Exclude 4,622 validation-connected pool images. **The same 570 validation sources / 855 trials**
are used for every model. No biometric subject independence is asserted. B3 has 6,610 distinct
decoded images: 15 natural within-training repeats remain component-grouped.

Per user confirmation, preserve completed B preprocessing: `pre_cropped=True` **bypasses Haar**
for these existing crops. The original grayscale normalization, 3x3 Block LBP (531 dimensions),
StandardScaler, linear SVM, component-aware C search, normal-only fitting and retake logic remain.
This expands within-component frame counts; it does not add new training identities.
""")
cell("code", '''
from pathlib import Path
import os
import sys
ON_KAGGLE=Path("/kaggle/input").is_dir()
LOCAL_PROJECT=Path.cwd()
DATASET_ROOT=(Path("/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD") if ON_KAGGLE
              else LOCAL_PROJECT / "LCC-FASD/LCC_FASD")
WORKSPACE=Path("/kaggle/working/ipa_data_scaling") if ON_KAGGLE else LOCAL_PROJECT / "phase2_runs"
CACHE_DIR=WORKSPACE / "cache"
PRIOR_AUDIT_DIR=(Path("/kaggle/working/ipa_baseline/audit_cache") if ON_KAGGLE
                 else LOCAL_PROJECT / "kaggle_runs/audit_cache")
RESULTS_ZIP=Path("/kaggle/working/IPA_Data_Scaling_Results.zip") if ON_KAGGLE else WORKSPACE / "IPA_Data_Scaling_Results.zip"
CPU_THREADS=2
FINAL_EVALUATION=False
if FINAL_EVALUATION:
    raise ValueError("Official evaluation scoring is excluded from Phase 2")
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="2"
os.environ["MPLBACKEND"]="Agg"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
sys.dont_write_bytecode=True
print("Dataset:",DATASET_ROOT)
print("Workspace:",WORKSPACE)
print("Run: B0, B1, B2, B3; CPU threads: 2; evaluation scoring: disabled")
''')
cell("markdown", """
## Dependencies and execution
No automatic upgrades. Internet may stay off when imports are present. Each size runs in a fresh
CPU worker. A matching saved audit/receipt avoids whole-pool rehashing. Otherwise only training/
development bytes are verified against the recorded inventory; evaluation images are never decoded.
""")
cell("code", '''
import importlib
missing=[]
for module,package in {"cv2":"opencv-python-headless","numpy":"numpy","pandas":"pandas",
                       "scipy":"scipy","sklearn":"scikit-learn","skimage":"scikit-image",
                       "matplotlib":"matplotlib","joblib":"joblib","psutil":"psutil"}.items():
    try: importlib.import_module(module)
    except ImportError: missing.append(package)
if missing:
    raise RuntimeError("Install missing dependencies in a separate cell, then restart: %pip install "+" ".join(missing))
import cv2
cv2.setNumThreads(2)
print("CPU dependencies ready; OpenCV",cv2.__version__)
''')
cell("markdown", """
## Restore frozen source and metadata
The collapsed cell contains the complete source and precomputed eligibility/partition manifests.
Checksums establish internal consistency, not official provenance. No raw images or trained models
are embedded. The Phase 1 notebook, its outputs and historical code are never overwritten.
""")
paths=[ROOT/"main.py",ROOT/"requirements.txt",ROOT/"DATA_SCALING_README.md",
       ROOT/"phase2/BASELINE_FREEZE_SHA256.json",*sorted((ROOT/"src").glob("*.py")),
       *sorted((ROOT/"protocols").glob("lcc_baseline_v1*")),*sorted((ROOT/"phase2/manifests").glob("*"))]
if (ROOT/"phase2/SOFTWARE_VALIDATION.json").is_file():
    paths.append(ROOT/"phase2/SOFTWARE_VALIDATION.json")
payload={p.relative_to(ROOT).as_posix():p.read_bytes().decode("utf-8") for p in paths if p.is_file()}
hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
restore='''
import hashlib
import json
import tempfile
from IPython.display import display,FileLink
if not DATASET_ROOT.is_dir():
    raise FileNotFoundError(f"Attach the existing dataset or correct DATASET_ROOT: {DATASET_ROOT}")
WORKSPACE,DATASET_ROOT=WORKSPACE.resolve(),DATASET_ROOT.resolve()
if WORKSPACE.is_relative_to(DATASET_ROOT) or DATASET_ROOT.is_relative_to(WORKSPACE):
    raise ValueError("Dataset and scaling workspace overlap")
for protected in (LOCAL_PROJECT/"outputs",LOCAL_PROJECT/"src",LOCAL_PROJECT/"protocols",LOCAL_PROJECT/"phase2"):
    if WORKSPACE.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(WORKSPACE):
        raise ValueError("Scaling workspace overlaps frozen project artifacts")
WORKSPACE.mkdir(parents=True,exist_ok=True)
PROJECT_ROOT=Path(tempfile.mkdtemp(prefix="scaling_source_",dir=WORKSPACE))
for name,source in BUNDLED_SOURCE.items():
    target=PROJECT_ROOT/name
    if not target.resolve().is_relative_to(PROJECT_ROOT):
        raise ValueError("Invalid bundled path")
    raw=source.encode("utf-8")
    if hashlib.sha256(raw).hexdigest()!=SOURCE_HASHES[name]:
        raise ValueError(f"Bundled source checksum mismatch: {name}")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(raw)
for name in list(sys.modules):
    if name=="src" or name.startswith("src."): del sys.modules[name]
sys.path.insert(0,str(PROJECT_ROOT))
import pandas as pd
from src.scaling_runtime import run_scaling
display(pd.read_csv(PROJECT_ROOT/"phase2/manifests/scaling_source_counts.csv"))
print("Research limitation: mirror licensing Unknown; no authorization gate.")
'''
cell("code","BUNDLED_SOURCE = "+repr(payload)+"\nSOURCE_HASHES = "+repr(hashes)+"\n"+textwrap.dedent(restore),hidden=True)
cell("markdown", """
## Run all four sizes with checkpoints

B0 and the holdout use the original shared seed-42 preparation stream and cap 3. Expanded
levels retain all B0 trials and add trials from extra sources with the original distinct-pair
sampler, uncapped `ceil(n/2)` pairs per identity/class/condition. Odd additions reuse a distinct
same-ID/class endpoint, not an artificial source file. Only normal initial frames fit the SVM;
all training initial conditions calibrate the original quality thresholds.

Validation images, transformations and order are frozen before any expansion and unchanged
for all sizes. No C, threshold or size is selected from validation performance. Simulated retakes
remain correlated trials. Expanded training pair composition/class balance can change alongside
count; the learning curves are exploratory development results, not an isolated causal estimate.

Source verification, preparation and features are incremental. Feature matrices are memory mapped;
B0 features are reused. The original image-based inference methods retain their full preprocessing/
LBP latency scope. Heartbeats report elapsed time and memory. Every finished level saves a model,
metrics, plots, checksums and a new ZIP. Rerun Run All to skip verified completed levels where
the workspace remains available. An interrupted individual solver/CV fit restarts.
""")
cell("code", '''
RUN_DIR=run_scaling(DATASET_ROOT,PROJECT_ROOT,WORKSPACE,CACHE_DIR,PRIOR_AUDIT_DIR,SOURCE_HASHES,RESULTS_ZIP)
print("Run:",RUN_DIR)
display(pd.read_csv(RUN_DIR/"data_scaling_comparison.csv"))
display(FileLink(str(RESULTS_ZIP)))
''')
cell("markdown", """
## Save and interpret results
Download **`/kaggle/working/IPA_Data_Scaling_Results.zip`**. It contains manifests, eligibility,
frozen holdout JPEG hashes, all models/metrics/confusions, learning curves against both actual
source and fitted-sample counts, resources, logs and paired component-bootstrap comparisons.
Raw/paired images and feature-array caches are excluded. Preserve Kaggle outputs for recovery.

Uncertainty: 1,000 paired cluster-bootstrap draws of the same 52 validation components, seed42.
Intervals are conditional on the fitted models, not training-seed or biometric-population guarantees.
Undefined class-denominator draws are omitted with their valid count recorded.

First-run planning estimate: **30–90 minutes** on two CPU threads; not a measured Kaggle benchmark.
Actual image sizes, cache availability, storage and SVM convergence determine duration. B0 has
400 normal classifier samples; expanded sample counts are shown in the source-count table and
checked against actual feature construction. No Phase 2 results are prefilled or fabricated.
Detailed implementation and limitations are bundled in `DATA_SCALING_README.md`.
""")
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
    language_info=dict(name="python",version="3.11"),kaggle=dict(isInternetEnabled=False,isGpuEnabled=False,accelerator="none")),
    nbformat=4,nbformat_minor=5)
destination=ROOT/"IPA_Kaggle_Data_Scaling.ipynb"
destination.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
print(f"Built {destination} ({destination.stat().st_size:,} bytes)")
