"""Phase 3 validation: synthetic image fixtures; no real dataset fitting."""
import ast
import base64
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from src.feature_comparison import CONFIGURATIONS, C_GRID, FeatureClassifier, descriptor
from src.feature_runtime import (feature_cache, worker, reference_check, roc_analysis,
                                 run_features, fairness_check, import_pool_receipt)
from src.features import detect_and_normalize_face, extract_lbp_features
from src.model import ReplayClassifier
from src.paired_baseline import detailed_metrics, cv_membership
from src.scaling_runtime import cache_features, calibrate_cached, read_quality, verified_cache, absolute_trials
import test_data_scaling as fixtures

ROOT = Path(__file__).resolve().parents[1]


class DescriptorTests(unittest.TestCase):
    def test_dimensions_determinism_and_original_f0(self):
        image = np.random.default_rng(42).integers(0,256,(163,145,3),dtype=np.uint8)
        gray,_,_ = detect_and_normalize_face(image,pre_cropped=True)
        for name, spec in CONFIGURATIONS.items():
            a,b = descriptor(image,name), descriptor(image,name)
            self.assertEqual(a.shape,(spec['dimensions'],))
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(descriptor(image,'F0'),extract_lbp_features(gray,mode='block'))
        self.assertAlmostEqual(np.linalg.norm(descriptor(image,'F1')),1.)
        self.assertAlmostEqual(np.linalg.norm(descriptor(image,'F3')),1.)
        self.assertEqual(CONFIGURATIONS['F2']['dimensions'],15*15*2*2*9)

    def test_color_is_preserved_and_quality_is_grayscale(self):
        image = np.zeros((128,128,3),dtype=np.uint8)
        image[::2,:,0]=255; image[:,::2,2]=200; image[:,:,1]=100
        gray,_,_ = detect_and_normalize_face(image,pre_cropped=True)
        mono = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        self.assertFalse(np.array_equal(descriptor(image,'F1'),descriptor(mono,'F1')))
        classifier=FeatureClassifier('F1')
        classifier.predict_features=lambda x:('live',-1.,0.)
        result=classifier.predict_image(image)
        from src.features import compute_quality_metrics
        self.assertEqual(result['quality'],compute_quality_metrics(gray))

    def test_f0_predictions_scores_and_retake_match_original(self):
        rng=np.random.default_rng(12)
        images=[rng.integers(0,256,(132,140,3),dtype=np.uint8) for _ in range(8)]
        X=np.vstack([descriptor(i,'F0') for i in images]);y=np.array([0,1]*4)
        old=ReplayClassifier(pre_cropped=True,brightness_threshold=80,sharpness_threshold=80).fit(X,y)
        new=FeatureClassifier('F0',brightness_threshold=80,sharpness_threshold=80).fit(X,y)
        for initial in (images[0],np.zeros_like(images[0])):
            a,b=old.predict_image(initial),new.predict_image(initial)
            for key in ('decision','score','quality','bbox','cascade_detected'): self.assertEqual(a[key],b[key])
            a=old.predict_with_optional_retake(initial,images[1])
            b=new.predict_with_optional_retake(initial,images[1])
            for key in ('decision','score','retake_triggered','retake_reasons','initial_quality','final_quality','bbox'):
                self.assertEqual(a[key],b[key])
        self.assertTrue(all(r['complete_ms']>=r['feature_ms']+r['classifier_ms'] for r in new.timings))

    def test_scaler_and_cv_use_training_only(self):
        rng=np.random.default_rng(42)
        X=rng.normal(size=(24,531)); y=np.array([0,1]*12);groups=np.repeat(np.arange(6),4)
        calls=[]
        from sklearn.preprocessing import StandardScaler
        original=StandardScaler.fit
        def fit(scaler,features,*args,**kwargs):
            calls.append(np.asarray(features).copy())
            return original(scaler,features,*args,**kwargs)
        model=FeatureClassifier('F0')
        with patch.object(StandardScaler,'fit',fit): model.fit_cv(X,y,groups,c_grid=C_GRID)
        self.assertEqual(len(calls),5*3+1)
        splits=list(GroupKFold(3).split(X,y,groups))
        for i,array in enumerate(calls[:-1]):
            np.testing.assert_array_equal(array,X[splits[i%3][0]])
        np.testing.assert_array_equal(calls[-1],X)
        np.testing.assert_allclose(model.pipeline['scaler'].mean_,X.mean(axis=0))


class ImageFixtureTests(unittest.TestCase):
    setUp = fixtures.ScalingImageFixtureTests.setUp
    tearDown = fixtures.ScalingImageFixtureTests.tearDown

    def test_phase2_expanded_feature_pair_and_calibration_parity(self):
        old=self.base/'phase2';old_base=self.base/'old_base'
        cache_features(old_base,self.train,self.base_sources,self.base_sources,self.raw,'base')
        cache_features(old,self.train,self.full_sources,self.base_sources,self.raw,'expanded',base_cache=old_base)
        new=self.base/'phase3'
        feature_cache(new,'F0',self.train,self.full_sources,self.base_sources,self.raw,'new',expected_rows=16)
        np.testing.assert_array_equal(np.load(old/'features.npy'),np.load(new/'features.npy'))
        self.assertEqual(pd.read_csv(old/'fit_rows.csv').to_dict('records'),pd.read_csv(new/'fit_rows.csv').to_dict('records'))
        self.assertEqual(pd.read_csv(old/'training_pair_sources.csv').to_dict('records'),pd.read_csv(new/'training_pair_sources.csv').to_dict('records'))
        self.assertEqual(read_quality(old).to_dict('records'),read_quality(new).to_dict('records'))
        self.assertEqual(calibrate_cached(read_quality(old)),calibrate_cached(read_quality(new)))
        with patch('src.feature_runtime.training_images',side_effect=AssertionError('recomputed cache')):
            feature_cache(new,'F0',self.train,self.full_sources,self.base_sources,self.raw,'new',expected_rows=16)
        (new/'features.npy').write_bytes(b'corrupt')
        self.assertFalse(verified_cache(new,'new'))

    def test_all_four_cache_rows_folds_and_thresholds_identical(self):
        reference=None
        for name,spec in CONFIGURATIONS.items():
            folder=self.base/name
            feature_cache(folder,name,self.train,self.full_sources,self.base_sources,self.raw,name,expected_rows=16)
            fit=pd.read_csv(folder/'fit_rows.csv')
            self.assertEqual(np.load(folder/'features.npy').shape,(16,spec['dimensions']))
            self.assertEqual(set(fit.condition),{'normal_light'})
            self.assertFalse(set(fit.component_id)&{'component_lcc_003'})
            fold,group=cv_membership(fit,'B')
            current=(fit.to_dict('records'),fold.to_dict('records'),calibrate_cached(read_quality(folder)))
            if reference is None: reference=current
            self.assertEqual(reference,current)

    def test_worker_full_synthetic_dispatch_and_exports(self):
        plan=self.base/'plan';plan.mkdir()
        self.full_sources.to_csv(plan/'B2_training_sources.csv',index=False)
        self.base_sources.to_csv(plan/'B0_training_sources.csv',index=False)
        out=self.base/'worker';out.mkdir()
        config=dict(configuration='F2',context='fixture',output_dir=str(out),plan_dir=str(plan),
            dataset_root=str(self.raw),cache_dir=str(self.base/'worker_cache'),frozen_pairs=str(self.frozen),final_evaluation=False)
        path=self.base/'worker.json';path.write_text(json.dumps(config))
        calls=[]
        def fit(model,X,y,groups,c_grid):
            calls.append((X.shape,y.copy(),groups.copy(),c_grid))
            # Tiny synthetic fit only; training-only orchestration remains real.
            return model.fit(X,y)
        with patch.object(FeatureClassifier,'fit_cv',fit),contextlib.redirect_stdout(io.StringIO()):
            resources=worker(path,expected_counts=(32,16,18))
        self.assertEqual(calls[0][0],(16,8100));self.assertEqual(calls[0][3],C_GRID)
        self.assertEqual(set(calls[0][2]),{'component_lcc_001','component_lcc_002'})
        self.assertEqual(resources['dimensions'],8100)
        trials=pd.read_csv(out/'trial_decisions.csv')
        self.assertEqual(len(trials),18)
        self.assertIn('baseline_score_full_precision',trials)
        self.assertEqual(len(pd.read_csv(out/'latency_summary.csv')),24)
        self.assertTrue((out/'roc_tradeoffs.csv').is_file())
        self.assertFalse(json.loads((out/'calibration.json').read_text())['validation_used'])

    def test_controller_recovers_pending_configs_and_excludes_images(self):
        validation=absolute_trials(self.frozen,'holdout')
        trials=validation[['subject_id','condition','trial_id','component_id']].copy()
        trials['ground_truth']=validation.label.to_numpy()
        trials['baseline_pred']='live';trials['retake_pred']='live';trials['retake_triggered']=True
        trials['baseline_time_ms']=1.;trials['retake_time_ms']=2.
        metrics=detailed_metrics(trials)
        calls=[];fail=[True]
        def fake_worker(command,**kwargs):
            config=json.loads(Path(command[-1]).read_text()); name=config['configuration']; calls.append(name)
            if name=='F1' and fail[0]:
                fail[0]=False; raise subprocess.CalledProcessError(1,command)
            out=Path(config['output_dir'])
            for artifact in ('replay_svm.joblib','metrics_summary.csv','confusion_matrices.csv','inner_cv_membership.csv','training_pair_sources.csv'):
                (out/artifact).write_text('SYNTHETIC FIXTURE ONLY')
            (out/'calibration.json').write_text('{}')
            metrics.to_csv(out/'metrics_detailed.csv',index=False)
            trials.to_csv(out/'trial_decisions.csv',index=False)
            pd.DataFrame([dict(condition='overall',method=m,scope=s,mean_ms=1.,median_ms=1.,p95_ms=1.)
                          for m in ('Baseline (No Retake)','One Optional Retake') for s in ('feature_ms','classifier_ms','complete_ms')]).to_csv(out/'latency_summary.csv',index=False)
            pd.DataFrame([dict(condition='overall',method='One Optional Retake',auc=.5)]).to_csv(out/'auc.csv',index=False)
            (out/'resources.json').write_text(json.dumps(dict(configuration=name,dimensions=531,
                model_size_bytes=1,training_duration_seconds=0.,memory=dict(peak_rss_bytes=1))))
            (out/'raw.png').write_bytes(b'RAW IMAGE MUST NOT BE EXPORTED')
            (out/'features.npy').write_bytes(b'FEATURE ARRAY MUST NOT BE EXPORTED')
        workspace=self.base/'controller';output=self.base/'results.zip'
        hashes={'main.py':hashlib.sha256((ROOT/'main.py').read_bytes()).hexdigest()}
        with patch('src.feature_runtime.validate_frozen_protocol',return_value=(self.sources,{})), \
             patch('src.feature_runtime.verify_pool'),patch('src.feature_runtime.frozen_pairs',return_value=self.frozen), \
             patch('src.feature_runtime.subprocess.run',side_effect=fake_worker), \
             patch('src.feature_runtime.reference_check',return_value=dict(status='saved_results_unavailable',matches_supplied_rounded_metrics=True)), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                run_features(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
            run=run_features(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
            again=run_features(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
        self.assertEqual(run,again)
        self.assertEqual(calls,['F0','F1','F1','F2','F3'])
        self.assertEqual(len(list(run.glob('F*/completed.json'))),4)
        with zipfile.ZipFile(output) as bundle:
            self.assertFalse(any(n.endswith(('raw.png','.npy')) for n in bundle.namelist()))
            self.assertIn('feature_metrics_comparison.csv',bundle.namelist())
            self.assertIn('EXPERIMENT_REPORT.md',bundle.namelist())
        with patch('src.feature_runtime.reference_check',return_value=dict(status='mismatch',matches_supplied_rounded_metrics=True)), \
             patch('src.feature_runtime.subprocess.run',side_effect=AssertionError('ran later configurations')), \
             patch('src.feature_runtime.validate_frozen_protocol',return_value=(self.sources,{})), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'reproduction discrepancy'):
                run_features(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
        self.assertTrue((run/'reproduction_discrepancy.json').is_file())

    def test_prior_pool_receipt_reuses_verified_state_without_hashing(self):
        from src.scaling_runtime import verify_pool
        prior=self.base/'prior_receipt';cache=self.base/'new_receipt'
        for split in ('training','development'):
            for label in ('real','spoof'):
                (self.raw/f'LCC_FASD_{split}'/label).mkdir(parents=True,exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            verify_pool(self.raw,self.index,prior)
            before=(prior/'verified_pool.json').read_bytes()
            import_pool_receipt(cache,[prior])
            with patch('src.scaling_runtime.file_digest',side_effect=AssertionError('rehashed verified sources')):
                verify_pool(self.raw,self.index,cache)
        self.assertEqual(before,(prior/'verified_pool.json').read_bytes())


class ReportingTests(unittest.TestCase):
    def test_reference_missing_matching_and_mismatch_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);(run/'F0').mkdir();saved=run/'saved';saved.mkdir()
            metrics=pd.DataFrame([dict(condition='overall',method=m,n_trials=4,tn_live_correct=2,
                fp_live_rejected=0,fn_spoof_accepted=0,tp_spoof_rejected=2,acer_pct=a,
                apcer_pct=p,bpcer_pct=b,balanced_accuracy_pct=100-a)
                for m,a,p,b in [('Baseline (No Retake)',31.66,40.,23.32),('One Optional Retake',23.76,34.59,12.94)]])
            metrics.to_csv(run/'F0/metrics_detailed.csv',index=False)
            result=reference_check(run)
            self.assertEqual(result['status'],'saved_results_unavailable')
            self.assertFalse(result['saved_phase2_verified'])
            self.assertTrue(result['matches_supplied_rounded_metrics'])
            metrics.to_csv(saved/'metrics_detailed.csv',index=False)
            self.assertTrue(reference_check(run,saved)['saved_phase2_verified'])
            metrics.loc[0,'tn_live_correct']=1;metrics.to_csv(saved/'metrics_detailed.csv',index=False)
            self.assertEqual(reference_check(run,saved)['status'],'mismatch')

    def test_roc_orientation_and_no_selected_thresholds(self):
        records=[]
        for condition in ('normal_light','dim_light','mild_blur'):
            for label,score in [('live',-2.),('replay',2.)]:
                records.append(dict(condition=condition,ground_truth=label,
                    baseline_score_full_precision=score,retake_score_full_precision=score))
        with tempfile.TemporaryDirectory() as directory:
            roc_analysis(pd.DataFrame(records),directory)
            self.assertTrue((pd.read_csv(Path(directory)/'auc.csv').auc==1.).all())
            self.assertFalse(pd.read_csv(Path(directory)/'roc_tradeoffs.csv').threshold_selected.any())

    def test_fairness_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            a,b=Path(directory)/'a',Path(directory)/'b';a.mkdir();b.mkdir()
            for name in ('training_pair_sources.csv','inner_cv_membership.csv','calibration.json'):
                (a/name).write_text('identical');(b/name).write_text('identical')
            fairness_check(a,b)
            (b/'calibration.json').write_text('changed')
            with self.assertRaisesRegex(ValueError,'calibration'):fairness_check(a,b)


class PreservationNotebookTests(unittest.TestCase):
    def test_frozen_files_and_metadata(self):
        freeze=json.loads((ROOT/'phase3/PREEXISTING_FREEZE_SHA256.json').read_text())
        self.assertEqual(len(freeze),100)
        for name,digest in freeze.items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
        selected=pd.read_csv(ROOT/'phase2/manifests/B2_training_sources.csv')
        validation=pd.read_csv(ROOT/'phase2/manifests/frozen_validation_sources.csv')
        self.assertEqual(len(selected),3200);self.assertEqual(len(validation),570)
        self.assertFalse(set(selected.component_id)&set(validation.component_id))
        self.assertEqual(len(pd.read_csv(ROOT/'phase2/manifests/frozen_validation_trials.csv')),855)

    def test_notebook_schema_bundle_and_configuration(self):
        import nbformat
        notebook=json.loads((ROOT/'IPA_Kaggle_Feature_Comparison.ipynb').read_text(encoding='utf-8'))
        nbformat.validate(nbformat.from_dict(notebook))
        code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for source in code: compile(source,'feature_cell','exec')
        config={};exec(code[0],config)
        self.assertEqual(config['CPU_THREADS'],2);self.assertFalse(config['FINAL_EVALUATION'])
        self.assertIsNone(config['PHASE2_RESULTS_DIR'])
        tree=ast.parse(code[2]); scope={}
        exec(compile(ast.Module(body=tree.body[:2],type_ignores=[]),'bundle','exec'),scope)
        payload=json.loads(gzip.decompress(base64.b64decode(scope['BUNDLE_GZIP_BASE64'])))
        for name,value in payload.items():
            self.assertEqual(value.encode(),(ROOT/name).read_bytes(),name)
            self.assertEqual(hashlib.sha256(value.encode()).hexdigest(),scope['SOURCE_HASHES'][name])
        self.assertNotIn('protocols/lcc_fasd_authorization.json',payload)
        for name in ('src/feature_runtime.py','src/feature_comparison.py'):
            self.assertNotIn('require_training_permission',payload[name])
        self.assertFalse(notebook['metadata']['kaggle']['isGpuEnabled'])

    def test_complete_notebook_execution_with_synthetic_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);(base/'raw').mkdir()
            script=f'''
import json
from pathlib import Path
notebook=json.loads(Path({str(ROOT/'IPA_Kaggle_Feature_Comparison.ipynb')!r}).read_text(encoding='utf-8'))
code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
scope={{}};exec(code[0],scope)
base=Path({str(base)!r})
scope.update(DATASET_ROOT=base/'raw',WORKSPACE=base/'work',CACHE_DIR=base/'cache',RESULTS_ZIP=base/'results.zip',ON_KAGGLE=False)
calls=[]
def dispatch(root,project,workspace,cache,prior,hashes,zip_path,phase2_dir=None):
    import pandas as pd
    from src.training_runtime import publish_results
    assert scope['CPU_THREADS']==2 and scope['FINAL_EVALUATION'] is False
    run=workspace/'fixture';run.mkdir()
    for name in ('feature_metrics_comparison.csv','feature_resources_comparison.csv'):
        pd.DataFrame([dict(synthetic_fixture_only=True)]).to_csv(run/name,index=False)
    (run/'EXPERIMENT_REPORT.md').write_text('Synthetic fixture, no real training')
    publish_results(run,zip_path);calls.append(True);return run
for i,source in enumerate(code[1:],1):
    if i==3:scope['run_features']=dispatch
    exec(compile(source,f'cell_{{i}}','exec'),scope)
assert calls==[True] and scope['RESULTS_ZIP'].is_file()
'''
            result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,
                                  encoding='utf-8',errors='replace',timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
