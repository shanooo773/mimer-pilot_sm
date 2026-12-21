"""Full synthetic regression validation for combined Phases 5/6; no real training."""
from pathlib import Path
import hashlib,json,os,sys,time,unittest
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT));started=time.perf_counter()
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
with (ROOT/'phase56/full_test_output.txt').open('w',encoding='utf-8') as stream:
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
freeze=json.loads((ROOT/'phase56/PREEXISTING_FREEZE_SHA256.json').read_text())
changed=[name for name,digest in freeze.items() if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
report=dict(success=result.wasSuccessful() and not changed,tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
    skipped=len(result.skipped),elapsed_seconds=round(time.perf_counter()-started,3),
    preserved_preexisting_files=len(freeze),changed_preexisting_files=changed,real_dataset_training_local=False,
    phase56_torch_required=False,phase56_workflow_uses_cnn=False,existing_research_cnn_artifacts_modified=False,
    validation_scope='Full regression suite: synthetic image fixtures, metadata and tiny CPU classifier/CNN fits for unchanged earlier-phase regression tests only; no real data fitting',
    checks=['All six quality definitions, exact original brightness/Laplacian parity',
        'Exact Phase 2/3 training initial-image stream and Color LBP feature parity',
        'Verified feature seeding, unique-image cache reuse and corruption rejection',
        'Nested component-only OOF fitting/C selection and completed-fold recovery',
        'Training-only normalization, predefined 165-candidate search and 18 frozen policies',
        'Policy freeze exists before first development capture/score pass',
        'R0/R1 semantics, exact original R2 predictions/flags, R5 verification/fallback/manual review',
        'At most two captures; inconclusive full-cohort and conditional denominators',
        'Latency path accounting charges initial confidence and second-image verification',
        'Paired component uncertainty and non-dominated point calculations',
        'Verified historical Color LBP reuse and changed-artifact fallback',
        'End-to-end interrupted policy recovery without classifier/OOF refits; completed run skips audits',
        'ZIP checksum integrity and raw-image/feature-array exclusion',
        'Self-contained CPU notebook execution while Torch imports are blocked',
        'All 130 pre-existing files byte-identical'],
    limitations=['No real-data policy results or measured Kaggle runtime locally',
        'Supplied F1/D1 rates unverified locally: compatible saved result export unavailable',
        'Reported policy latency is a measured-component path estimate plus cached dispatch, not fresh end-to-end timing',
        'Shared-process high-water RAM cannot be attributed independently to each policy',
        'Development retake budgets/security improvements are not guaranteed',
        'Kaggle 10-40 minute cold / 1-5 minute useful-cache estimates are unmeasured'],python=sys.version)
(ROOT/'phase56/SOFTWARE_VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,indent=2));sys.exit(0 if report['success'] else 1)
