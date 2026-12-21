"""Run full regression tests in a separate PyTorch environment and report actual outcomes."""
from pathlib import Path
import hashlib,json,os,sys,time,unittest
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
started=time.perf_counter()
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
with (ROOT/'phase4/full_test_output.txt').open('w',encoding='utf-8') as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
freeze=json.loads((ROOT/'phase4/PREEXISTING_FREEZE_SHA256.json').read_text())
changed=[name for name,digest in freeze.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
report=dict(success=result.wasSuccessful() and not changed,tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    skipped=len(result.skipped),elapsed_seconds=round(time.perf_counter()-started,3),
    preserved_preexisting_files=len(freeze),changed_preexisting_files=changed,
    real_dataset_training_local=False,torch=str(torch.__version__),cuda_available_locally=torch.cuda.is_available(),python=sys.version,
    validation_scope='Full regression suite; metadata, synthetic image fixtures and tiny CPU CNN/SVM fits only',
    cnn_trainable_parameters=15114,cnn_conv_linear_macs=3010752,
    checks=['Input/output dimensions and analytical layer/parameter/MAC accounting',
        'Exact Phase 3 grayscale/color feature parity and fixed RGB preprocessing',
        'Normal-only fitting; component-disjoint nested early-stop/OOF calibration/refits',
        'Training-only class weights, thresholds and median-epoch full-data refit',
        'Exact epoch interruption/resumption including optimizer and RNG state; completed-stage skipping',
        'Common warmed CPU batch-one timing and original retake-policy/prediction consistency',
        'Verified Phase 3 artifact reuse and incompatible-artifact fallback',
        'End-to-end synthetic CNN worker: training, serialization, CPU inference and metrics',
        'Incomplete CNN configuration retained; completed configurations recovered',
        'ZIP checksum integrity and image/data-array exclusion',
        'Self-contained notebook schema, bundle parity and synthetic Run All',
        'All previous files byte-identical'],
    limitations=['CUDA execution unavailable locally: GPU training path remains unmeasured',
        'No real-data training or measured Phase 4 accuracy/latency claims locally',
        'Supplied Phase 3 F1 metrics unverified locally; no compatible saved result export present',
        'GPU/CPU Kaggle runtime ranges are unmeasured planning estimates'])
(ROOT/'phase4/SOFTWARE_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2));sys.exit(0 if report['success'] else 1)
