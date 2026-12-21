"""Generate only the Phase 4 self-contained notebook; preserve all earlier notebooks."""
from pathlib import Path
import base64,gzip,hashlib,json,textwrap
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def cell(kind,text,hidden=False):
    item=dict(cell_type=kind,id=f'cnn-{len(cells):02d}',metadata={'jupyter':{'source_hidden':True}} if hidden else {},source=textwrap.dedent(text).strip().splitlines(keepends=True))
    if kind=='code':item.update(execution_count=None,outputs=[])
    cells.append(item)

cell('markdown','''
# IPA Phase 4: lightweight CNN versus frozen LBP-SVM references

**Attach the existing LCC-FASD dataset, select an available T4 GPU, then Run All.**
GPU accelerates CNN training only. Every classifier is benchmarked on the same CPU,
two threads, batch one, with warm-up. CUDA-unavailable sessions fall back to CPU.

D0: original grayscale LBP531 + SVM. D1: Phase 3 YCbCr LBP1593 + SVM.
D2: custom depthwise-separable CNN, **15,114 parameters / 3.01M Conv/linear MACs**.
No pretrained weights, external data or augmentation. This is not official MiniFASNet.

All models use exactly **1,616 normal B2 training samples from 3,200 source paths**,
and the same **570 frozen validation sources / 855 trials**. Original degradation,
pre_cropped=True and quality retake policy remain. No official evaluation scoring.
Unknown mirror licensing is informational; no authorization gate.
''')
cell('code','''
from pathlib import Path
import os,sys
ON_KAGGLE=Path('/kaggle/input').is_dir()
LOCAL_PROJECT=Path.cwd()
DATASET_ROOT=Path('/kaggle/input/datasets/faber24/lcc-fasd/LCC_FASD') if ON_KAGGLE else LOCAL_PROJECT/'LCC-FASD/LCC_FASD'
if ON_KAGGLE and not DATASET_ROOT.is_dir():
    candidates=[p.parent for p in Path('/kaggle/input').glob('**/LCC_FASD_training') if p.is_dir()]
    if len(candidates)==1:DATASET_ROOT=candidates[0]
WORKSPACE=Path('/kaggle/working/ipa_cnn_comparison') if ON_KAGGLE else LOCAL_PROJECT/'phase4_runs'
CACHE_DIR=WORKSPACE/'cache'
PRIOR_AUDIT_DIR=Path('/kaggle/working/ipa_baseline/audit_cache') if ON_KAGGLE else LOCAL_PROJECT/'kaggle_runs/audit_cache'
RESULTS_ZIP=Path('/kaggle/working/IPA_CNN_Comparison_Results.zip') if ON_KAGGLE else WORKSPACE/'IPA_CNN_Comparison_Results.zip'
# Optional extracted Phase 3 run containing F0/ and F1/. A unique saved run is auto-discovered.
PHASE3_RESULTS_DIR=None
ALLOW_CUDA=True
# None => [42,43,44] on CUDA, [42] on CPU. [42] runs primary only.
CNN_SEEDS=None
CPU_THREADS=2
FINAL_EVALUATION=False
if FINAL_EVALUATION:raise ValueError('Official evaluation scoring is disabled in Phase 4')
TRAINING_SETTINGS=dict(learning_rate=.001,weight_decay=.0001,batch_size=32,maximum_epochs=50,patience=8)
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['MPLBACKEND']='Agg';os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
print('Dataset:',DATASET_ROOT)
print('CPU inference: two threads, batch one; GPU allowed for training:',ALLOW_CUDA)
''')
cell('code','''
import importlib
missing=[]
for module,package in {'torch':'torch>=2.6','cv2':'opencv-python-headless','numpy':'numpy','pandas':'pandas',
    'scipy':'scipy','sklearn':'scikit-learn','skimage':'scikit-image','matplotlib':'matplotlib',
    'joblib':'joblib','psutil':'psutil','threadpoolctl':'threadpoolctl'}.items():
    try:importlib.import_module(module)
    except ImportError:missing.append(package)
if missing:raise RuntimeError('Install missing dependencies, restart, then Run All: %pip install '+ ' '.join(missing))
import torch,cv2
if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])<(2,6):raise RuntimeError('PyTorch >=2.6 required; use a current Kaggle PyTorch environment')
torch.set_num_threads(2);cv2.setNumThreads(2)
print('PyTorch',torch.__version__,'CUDA available:',torch.cuda.is_available())
if torch.cuda.is_available():print('Training GPU:',torch.cuda.get_device_name(0))
''')
cell('markdown','''
The collapsed cell restores checksum-verified source and frozen manifests into an isolated
workspace. It includes no dataset images or trained models. Prior files are never overwritten.
Attach an extracted Phase 3 export to reuse verified F0/F1 models. Otherwise an exact,
reproducible SVM refit runs. Supplied F1 metrics remain labelled as supplied until evidence
is verified; historical latency is not compared directly with this warmed benchmark.
''')
paths=[ROOT/'main.py',ROOT/'requirements.txt',ROOT/'CNN_COMPARISON_README.md',
    *sorted((ROOT/'src').glob('*.py')),*sorted((ROOT/'protocols').glob('lcc_baseline_v1*')),
    *sorted((ROOT/'phase2/manifests').glob('*')),*sorted((ROOT/'phase4').glob('*.json'))]
payload={p.relative_to(ROOT).as_posix():p.read_bytes().decode('utf-8') for p in paths if p.is_file()}
hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
encoded=base64.b64encode(gzip.compress(json.dumps(payload).encode(),mtime=0)).decode()
cell('code','BUNDLE_GZIP_BASE64 = '+repr(encoded)+'\nSOURCE_HASHES = '+repr(hashes)+'\n'+textwrap.dedent('''
import base64,gzip,hashlib,json,tempfile
from IPython.display import display,FileLink
if not DATASET_ROOT.is_dir():raise FileNotFoundError(f'Attach dataset or correct DATASET_ROOT: {DATASET_ROOT}')
WORKSPACE,DATASET_ROOT=WORKSPACE.resolve(),DATASET_ROOT.resolve()
if WORKSPACE.is_relative_to(DATASET_ROOT) or DATASET_ROOT.is_relative_to(WORKSPACE):raise ValueError('Input/output overlap')
for name in ('src','outputs','protocols','kaggle_runs','phase2','phase3','phase4'):
    protected=(LOCAL_PROJECT/name).resolve()
    if WORKSPACE.is_relative_to(protected) or protected.is_relative_to(WORKSPACE):raise ValueError('Workspace overlaps frozen project files')
WORKSPACE.mkdir(parents=True,exist_ok=True)
PROJECT_ROOT=Path(tempfile.mkdtemp(prefix='cnn_source_',dir=WORKSPACE))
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
from src.cnn_runtime import run_cnn
display(pd.DataFrame(json.loads((PROJECT_ROOT/'phase4/CNN_ARCHITECTURE.json').read_text())['layers']))
print('Mirror license Unknown: informational; no authorization gate')
'''),hidden=True)
cell('markdown','''
## Train and benchmark

Each CNN seed uses three component OOF folds. Inside each, a separate component split selects
epochs by early stopping; a fresh fold refit then predicts the completely held-out calibration
components. The training-only OOF threshold and median selected epoch count are transferred to
a fresh full-training refit. **The frozen 855 trials are never used for selection/calibration.**

No new retake policy. CNN output alone replaces classifier scores. Primary seed42 is reported
alongside predefined43/44 variability when enabled; no best seed is selected from development.
Epoch checkpoints recover model, optimizer and RNG states. Intermediate ZIPs publish every5
epochs and after each configuration. Preserve output files for recovery after restarting.
''')
cell('code','''
RUN_DIR=run_cnn(DATASET_ROOT,PROJECT_ROOT,WORKSPACE,CACHE_DIR,PRIOR_AUDIT_DIR,SOURCE_HASHES,
    RESULTS_ZIP,phase3_dir=PHASE3_RESULTS_DIR,seeds=CNN_SEEDS,allow_cuda=ALLOW_CUDA,settings=TRAINING_SETTINGS)
display(pd.read_csv(RUN_DIR/'cnn_metrics_comparison.csv'))
display(pd.read_csv(RUN_DIR/'cnn_resources_comparison.csv'))
print((RUN_DIR/'EXPERIMENT_REPORT.md').read_text())
display(FileLink(str(RESULTS_ZIP)))
''')
cell('markdown','''
Download **`/kaggle/working/IPA_CNN_Comparison_Results.zip`**. It contains final models,
small epoch checkpoint states, histories, calibration/selection records, classification and
resource CSVs, ROC/DET/training/comparison graphs, paired D1-bootstrap results, source and
reports. Raw images and data/feature tensor caches are excluded.

Interpret APCER and BPCER jointly with ACER and efficiency. CNN superiority is not assumed.
ROC/DET analyses never select deployment thresholds. Development and component-bootstrap
limitations are documented in `CNN_COMPARISON_README.md` and the experimental report.

Unmeasured planning estimates: primary GPU **30–120 minutes**; all three seeds **1.5–5 hours**;
CPU-only primary **2–10 hours**. Actual early stopping, hardware/storage and solver behavior
determine runtime. GPU training is optional; all inference comparisons are warmed CPU only.
''')
notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
    language_info=dict(name='python',version='3.11'),kaggle=dict(isInternetEnabled=False,isGpuEnabled=True,accelerator='gpu')),nbformat=4,nbformat_minor=5)
destination=ROOT/'IPA_Kaggle_CNN_Comparison.ipynb'
destination.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print('Built',destination,'bytes:',destination.stat().st_size)
