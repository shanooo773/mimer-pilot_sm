"""Build only the combined Phase 5/6 CPU notebook; preserve every earlier artifact."""
from pathlib import Path
import base64,gzip,hashlib,json,textwrap
ROOT=Path(__file__).resolve().parents[1];cells=[]
def cell(kind,text,hidden=False):
    item=dict(cell_type=kind,id=f'retake-{len(cells):02d}',metadata={'jupyter':{'source_hidden':True}} if hidden else {},source=textwrap.dedent(text).strip().splitlines(keepends=True))
    if kind=='code':item.update(execution_count=None,outputs=[])
    cells.append(item)
cell('markdown','''
# IPA Phases 5–6: improved quality and intelligent retakes

**Attach the existing LCC-FASD dataset, select CPU, Run All. Two threads; no GPU/PyTorch needed.**
Reuse the fixed Phase 3 F1 / Phase 4 D1 Color LBP classifier; reproduce it once only if no
compatible verified model is available. No CNN training or changes to prior notebooks/files.

Frozen B2: **3,200 training sources / 1,616 normal classifier rows**; **570 validation sources /
855 trials**. Original pairing, transformations, seed42 and pre_cropped=True are preserved.
Unknown mirror licensing remains informational; no authorization gate or official evaluation scoring.

Six measurements: brightness, Laplacian variance, contrast, under/overexposure and Tenengrad.
Policies R0–R5 include five budget targets for R3/R4/R5. All thresholds use nested component-held-out
training scores and are frozen before development scoring. R5 manual-review outcomes remain in
full-cohort conservative error accounting; conditional rates never replace the primary results.
''')
cell('code','''
from pathlib import Path
import os,sys
ON_KAGGLE=Path('/kaggle/input').is_dir();LOCAL_PROJECT=Path.cwd()
DATASET_ROOT=Path('/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD') if ON_KAGGLE else LOCAL_PROJECT/'LCC-FASD/LCC_FASD'
if ON_KAGGLE and not DATASET_ROOT.is_dir():
    candidates=[p.parent for p in Path('/kaggle/input').glob('**/LCC_FASD_training') if p.is_dir()]
    if len(candidates)==1:DATASET_ROOT=candidates[0]
WORKSPACE=Path('/kaggle/working/ipa_retake_optimization') if ON_KAGGLE else LOCAL_PROJECT/'phase56_runs'
CACHE_DIR=WORKSPACE/'cache'
PRIOR_AUDIT_DIR=Path('/kaggle/working/ipa_baseline/audit_cache') if ON_KAGGLE else LOCAL_PROJECT/'kaggle_runs/audit_cache'
RESULTS_ZIP=Path('/kaggle/working/IPA_Retake_Optimization_Results.zip') if ON_KAGGLE else WORKSPACE/'IPA_Retake_Optimization_Results.zip'
# Optional extracted Phase 3/4 run folders, e.g. [Path('/kaggle/input/my-results/run_folder')].
# None auto-discovers saved F1/D1 runs, tries verified compatibility, and never selects by performance.
REFERENCE_RUNS=None
CPU_THREADS=2
FINAL_EVALUATION=False
if FINAL_EVALUATION:raise ValueError('Official evaluation scoring is disabled in this study')
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
print('CPU / two threads; fixed Color LBP model; no CNN work')
print('Dataset:',DATASET_ROOT)
''')
cell('code','''
import importlib
missing=[]
for module,package in {'cv2':'opencv-python-headless','numpy':'numpy','pandas':'pandas','scipy':'scipy',
    'sklearn':'scikit-learn','skimage':'scikit-image','matplotlib':'matplotlib','joblib':'joblib',
    'psutil':'psutil','threadpoolctl':'threadpoolctl'}.items():
    try:importlib.import_module(module)
    except ImportError:missing.append(package)
if missing:raise RuntimeError('Install missing dependencies, restart, Run All: %pip install '+' '.join(missing))
import cv2
cv2.setNumThreads(2)
print('CPU dependencies ready; no Torch/GPU import required')
''')
cell('markdown','''
The collapsed cell restores checksum-verified source and frozen manifests to an isolated folder.
No images, trained models or fabricated performance results are embedded. Historical licensing
records are preserved but are not execution requirements. Attach your own extracted F1/D1 results
to reuse verified models; missing evidence is reported and a reproducible reference path is available.
''')
paths=[ROOT/'main.py',ROOT/'requirements.txt',ROOT/'RETAKE_OPTIMIZATION_README.md',
    *sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'protocols').glob('lcc_baseline_v1*')),
    *sorted((ROOT/'phase2/manifests').glob('*')),*sorted((ROOT/'phase56').glob('*.json'))]
payload={p.relative_to(ROOT).as_posix():p.read_bytes().decode('utf-8') for p in paths if p.is_file()}
hashes={name:hashlib.sha256(source.encode()).hexdigest() for name,source in payload.items()}
encoded=base64.b64encode(gzip.compress(json.dumps(payload).encode(),mtime=0)).decode()
cell('code','BUNDLE_GZIP_BASE64 = '+repr(encoded)+'\nSOURCE_HASHES = '+repr(hashes)+'\n'+textwrap.dedent('''
import base64,gzip,hashlib,json,tempfile
from IPython.display import display,FileLink
if not DATASET_ROOT.is_dir():raise FileNotFoundError(f'Attach dataset or correct DATASET_ROOT: {DATASET_ROOT}')
WORKSPACE,DATASET_ROOT=WORKSPACE.resolve(),DATASET_ROOT.resolve()
if WORKSPACE.is_relative_to(DATASET_ROOT) or DATASET_ROOT.is_relative_to(WORKSPACE):raise ValueError('Input/output overlap')
for name in ('src','outputs','protocols','kaggle_runs','phase2','phase3','phase4','phase56'):
    protected=(LOCAL_PROJECT/name).resolve()
    if WORKSPACE.is_relative_to(protected) or protected.is_relative_to(WORKSPACE):raise ValueError('Workspace overlaps preserved artifacts')
WORKSPACE.mkdir(parents=True,exist_ok=True)
PROJECT_ROOT=Path(tempfile.mkdtemp(prefix='retake_source_',dir=WORKSPACE))
BUNDLED_SOURCE=json.loads(gzip.decompress(base64.b64decode(BUNDLE_GZIP_BASE64)))
for name,source in BUNDLED_SOURCE.items():
    target=PROJECT_ROOT/name;raw=source.encode('utf-8')
    if not target.resolve().is_relative_to(PROJECT_ROOT):raise ValueError('Invalid bundled path')
    if hashlib.sha256(raw).hexdigest()!=SOURCE_HASHES[name]:raise ValueError('Bundled checksum mismatch: '+name)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
for name in list(sys.modules):
    if name=='src' or name.startswith('src.'):del sys.modules[name]
sys.path.insert(0,str(PROJECT_ROOT))
import pandas as pd
from src.retake_runtime import run_retake
print('Fixed search:',json.loads((PROJECT_ROOT/'phase56/PREDEFINED_SEARCH.json').read_text()))
print('Mirror license Unknown: informational only; no permission gate')
'''),hidden=True)
cell('markdown','''
## One classifier, once-extracted captures, frozen policy evaluation

Nested training-only component OOF scores calibrate confidence; quality normalization and all
thresholds use training data. The 165 small candidates produce 18 frozen policies. Budget targets
20/30/40/50/70% are not development guarantees. Training APCER guard failures are explicit.

R5 verifies second-image reliability, can retain a reliable initial image, and returns manual
review if neither qualifies. Every inconclusive remains an error in primary conservative metrics;
coverage, class-wise review counts and conditional errors are also reported.

Quality and LBP features are computed once per unique prepared image; development scores once
per unique image. Policies reuse cached values. Latency is explicitly a component-sum path estimate
plus measured cached-policy dispatch, **not a fresh end-to-end timing experiment**. R4/R5 pay for
initial confidence scoring and any second-image work. No disk/camera/human delays are included.
''')
cell('code','''
RUN_DIR=run_retake(DATASET_ROOT,PROJECT_ROOT,WORKSPACE,CACHE_DIR,PRIOR_AUDIT_DIR,SOURCE_HASHES,
    RESULTS_ZIP,reference_runs=REFERENCE_RUNS)
display(pd.read_csv(RUN_DIR/'policy_comparison_metrics.csv'))
display(pd.read_csv(RUN_DIR/'development_operating_points.csv'))
print((RUN_DIR/'EXPERIMENT_REPORT.md').read_text())
display(FileLink(str(RESULTS_ZIP)))
''')
cell('markdown','''
Download **`/kaggle/working/IPA_Retake_Optimization_Results.zip`**. It contains the fixed model,
frozen thresholds/normalization, training-side candidate evidence, all per-trial decisions, metrics,
resource/storage costs, 2x3 confusion counts, trade-off graphs and paired component CIs versus R2.
Raw images and feature-array caches are excluded. Preserve workspace outputs for recovery.

Non-dominated points describe frozen development outcomes, not independent final-test performance.
Do not select a new threshold from these plots or claim security improvement solely from ACER.
Shared-process peak RAM is not an independently isolated per-policy peak. Supplied historical
values remain unverified until compatible saved artifacts are available.

Unmeasured planning estimate: **10–40 minutes cold**, **1–5 minutes with useful caches**;
a verified completed run skips capture passes, model fits, scores and policy calibration.
See bundled `RETAKE_OPTIMIZATION_README.md` for full definitions and limitations.
''')
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.11'),kaggle=dict(isInternetEnabled=False,isGpuEnabled=False,accelerator='none')),nbformat=4,nbformat_minor=5)
destination=ROOT/'IPA_Kaggle_Retake_Optimization.ipynb';destination.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print('Built',destination,'bytes:',destination.stat().st_size)
