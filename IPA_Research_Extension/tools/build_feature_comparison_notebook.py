"""Build only the standalone Phase 3 notebook. Never regenerate Phase 1/2 artifacts."""
from pathlib import Path
import base64
import gzip
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[1]
cells = []


def cell(kind, text, hidden=False):
    item = dict(cell_type=kind,id=f"features-{len(cells):02d}",
                metadata={"jupyter":{"source_hidden":True}} if hidden else {},
                source=textwrap.dedent(text).strip().splitlines(keepends=True))
    if kind=="code": item.update(execution_count=None,outputs=[])
    cells.append(item)


cell("markdown", """
# IPA Phase 3: feature comparison on frozen Phase 2 B2

**Attach the existing LCC-FASD dataset, select CPU, then Run All: F0 → F1 → F2 → F3.**
Two CPU threads. Original Phase 1/2 files remain frozen. No official evaluation scoring.
Mirror licensing remains **Unknown**, informational only; no authorization gate.

Training: **3,200 source paths / 1,616 normal classifier samples**. Same **570 validation
source paths / 855 trials**, seed42, pre_cropped=True, quality thresholds and retake policy.
No detector changes. F0: original LBP531; F1: YCbCr LBP1593; F2: HOG8100;
F3: normalized LBP+HOG8631. Same training-only component CV and C grid for all.

The supplied B2 rates are user-reported: the local project has no completed Phase 2
result export. Attach/extract that export to verify F0 against saved B2. Missing evidence
is explicitly labelled; supplied values are never represented as verified historical data.
""")
cell("code", '''
from pathlib import Path
import os
import sys
ON_KAGGLE=Path("/kaggle/input").is_dir()
LOCAL_PROJECT=Path.cwd()
DATASET_ROOT=(Path("/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD") if ON_KAGGLE
              else LOCAL_PROJECT/"LCC-FASD/LCC_FASD")
if ON_KAGGLE and not DATASET_ROOT.is_dir():
    candidates=[p.parent for p in Path("/kaggle/input").glob("**/LCC_FASD_training") if p.is_dir()]
    if len(candidates)==1: DATASET_ROOT=candidates[0]
WORKSPACE=Path("/kaggle/working/ipa_feature_comparison") if ON_KAGGLE else LOCAL_PROJECT/"phase3_runs"
CACHE_DIR=WORKSPACE/"cache"
PRIOR_AUDIT_DIR=Path("/kaggle/working/ipa_baseline/audit_cache") if ON_KAGGLE else LOCAL_PROJECT/"kaggle_runs/audit_cache"
# Optional: extracted Phase 2 run folder containing B2/, or directly B2/.
# A unique extracted saved B2 under /kaggle/input or the Phase 2 working directory is discovered.
PHASE2_RESULTS_DIR=None
RESULTS_ZIP=Path("/kaggle/working/IPA_Feature_Comparison_Results.zip") if ON_KAGGLE else WORKSPACE/"IPA_Feature_Comparison_Results.zip"
CPU_THREADS=2
FINAL_EVALUATION=False
if FINAL_EVALUATION: raise ValueError("Official evaluation scoring is excluded from Phase 3")
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="2"
os.environ["MPLBACKEND"]="Agg"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
sys.dont_write_bytecode=True
print("CPU / two threads; sequential F0-F3; official evaluation disabled")
print("Dataset:",DATASET_ROOT)
''')
cell("code", '''
import importlib
missing=[]
for module,package in {"cv2":"opencv-python-headless","numpy":"numpy","pandas":"pandas",
                       "scipy":"scipy","sklearn":"scikit-learn","skimage":"scikit-image",
                       "matplotlib":"matplotlib","joblib":"joblib","psutil":"psutil"}.items():
    try: importlib.import_module(module)
    except ImportError: missing.append(package)
if missing:
    raise RuntimeError("Install missing dependencies, restart, then Run All: %pip install "+" ".join(missing))
import cv2
cv2.setNumThreads(2)
print("Dependencies ready; OpenCV",cv2.__version__)
''')
cell("markdown", """
The next collapsed cell restores all source and frozen protocol metadata into an isolated
temporary folder. No raw images or trained models are embedded. Checksum validation verifies
internal consistency, not official provenance. The original project is never overwritten.
""")
paths = [ROOT/"main.py",ROOT/"requirements.txt",ROOT/"FEATURE_COMPARISON_README.md",
         *sorted((ROOT/"src").glob("*.py")),*sorted((ROOT/"protocols").glob("lcc_baseline_v1*")),
         *sorted((ROOT/"phase2/manifests").glob("*")),*sorted((ROOT/"phase3").glob("*.json"))]
payload = {p.relative_to(ROOT).as_posix():p.read_text(encoding="utf-8") for p in paths if p.is_file()}
hashes = {name:hashlib.sha256(value.encode()).hexdigest() for name,value in payload.items()}
# Source bytes are preserved, including CRLF, for bundle parity with the frozen originals.
payload = {p.relative_to(ROOT).as_posix():p.read_bytes().decode("utf-8") for p in paths if p.is_file()}
hashes = {name:hashlib.sha256(value.encode()).hexdigest() for name,value in payload.items()}
encoded = base64.b64encode(gzip.compress(json.dumps(payload).encode(),mtime=0)).decode()
cell("code", "BUNDLE_GZIP_BASE64 = "+repr(encoded)+"\nSOURCE_HASHES = "+repr(hashes)+"\n"+textwrap.dedent('''
import base64
import gzip
import hashlib
import json
import tempfile
from IPython.display import display,FileLink
if not DATASET_ROOT.is_dir(): raise FileNotFoundError(f"Attach dataset or correct DATASET_ROOT: {DATASET_ROOT}")
WORKSPACE,DATASET_ROOT=WORKSPACE.resolve(),DATASET_ROOT.resolve()
if WORKSPACE.is_relative_to(DATASET_ROOT) or DATASET_ROOT.is_relative_to(WORKSPACE):
    raise ValueError("Dataset and output workspace overlap")
for name in ("src","outputs","protocols","phase2","phase3","kaggle_runs"):
    protected=(LOCAL_PROJECT/name).resolve()
    if WORKSPACE.is_relative_to(protected) or protected.is_relative_to(WORKSPACE):
        raise ValueError("Workspace overlaps frozen project artifacts")
WORKSPACE.mkdir(parents=True,exist_ok=True)
PROJECT_ROOT=Path(tempfile.mkdtemp(prefix="feature_source_",dir=WORKSPACE))
BUNDLED_SOURCE=json.loads(gzip.decompress(base64.b64decode(BUNDLE_GZIP_BASE64)))
for name,source in BUNDLED_SOURCE.items():
    target=PROJECT_ROOT/name
    if not target.resolve().is_relative_to(PROJECT_ROOT): raise ValueError("Invalid bundled path")
    raw=source.encode("utf-8")
    if hashlib.sha256(raw).hexdigest()!=SOURCE_HASHES[name]: raise ValueError("Bundled checksum mismatch: "+name)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(raw)
for name in list(sys.modules):
    if name=="src" or name.startswith("src."): del sys.modules[name]
sys.path.insert(0,str(PROJECT_ROOT))
import pandas as pd
from src.feature_runtime import run_features
display(pd.DataFrame(json.loads((PROJECT_ROOT/"phase3/FEATURE_CONFIGURATIONS.json").read_text())["configurations"]).T)
print("Mirror license Unknown (informational); no authorization gate")
'''), hidden=True)
cell("markdown", """
F0 runs first. A discrepancy against supplied rounded rates or available saved B2 evidence
exports a reproduction report before F1-F3. If saved evidence is absent and rounded rates
match, comparisons run with provisional status. No parameters are selected using validation.

Feature matrices use memory maps, images stream incrementally, and verified features and
completed configurations are reused. Fresh CPU processes release memory between models.
Heartbeats report elapsed time/RAM; each completion updates the ZIP. Keep Kaggle output
files for recovery. No raw images or feature-array caches are included in the ZIP.
""")
cell("code", '''
RUN_DIR=run_features(DATASET_ROOT,PROJECT_ROOT,WORKSPACE,CACHE_DIR,PRIOR_AUDIT_DIR,
                     SOURCE_HASHES,RESULTS_ZIP,phase2_dir=PHASE2_RESULTS_DIR)
display(pd.read_csv(RUN_DIR/"feature_metrics_comparison.csv"))
display(pd.read_csv(RUN_DIR/"feature_resources_comparison.csv"))
print((RUN_DIR/"EXPERIMENT_REPORT.md").read_text())
display(FileLink(str(RESULTS_ZIP)))
''')
cell("markdown", """
Download **`/kaggle/working/IPA_Feature_Comparison_Results.zip`**. It contains models,
metrics, resources, full-precision scores, ROC/AUC/trade-offs, paired component intervals,
comparison graphs, manifests, source, reports and checksums. Threshold trade-offs are
descriptive research analyses: the decision threshold stays zero.

Compare APCER and BPCER jointly with ACER and resource costs; no automatic winner is
declared. This remains a development comparison because B2 was chosen from development
results. No verified biometric subject independence or independent final-test claim.

Unmeasured planning estimate: **45–150 minutes**, possibly longer for slow solver
convergence. Actual times and fresh-worker OS peak RAM are exported. Feature latency,
scaler/SVM latency and complete processing exclude disk I/O and physical recapture delay;
no warmup is applied. See bundled `FEATURE_COMPARISON_README.md` for full definitions.
""")
notebook = dict(cells=cells,metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
    language_info=dict(name="python",version="3.11"),kaggle=dict(isInternetEnabled=False,isGpuEnabled=False,accelerator="none")),
    nbformat=4,nbformat_minor=5)
destination = ROOT/"IPA_Kaggle_Feature_Comparison.ipynb"
destination.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+"\n",encoding="utf-8")
print(f"Built {destination} ({destination.stat().st_size:,} bytes)")
