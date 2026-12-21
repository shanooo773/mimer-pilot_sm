"""Phase 2 tests: metadata and synthetic images only; all classifier fits are doubles."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from src.evaluate import calibrate_quality_thresholds
from src.historical_trace import trace_historical_selection
from src.scaling_protocol import connected_pool, eligibility, nested_subsets
from src.scaling_runtime import (absolute_trials, bootstrap_comparison, cache_features, calibrate_cached,
    frozen_pairs, jpeg_roundtrip, read_quality, run_scaling, run_scaling_worker, verified_cache, verify_pool)
from src.paired_baseline import detailed_metrics

ROOT=Path(__file__).resolve().parents[1]


class ScalingMetadataTests(unittest.TestCase):
    def test_complete_notebook_execution_with_synthetic_dispatch(self):
        with tempfile.TemporaryDirectory(prefix='ipa_scaling_notebook_fixture_') as directory:
            base=Path(directory)
            (base/'raw').mkdir()
            script=f'''
import json
from pathlib import Path
notebook=json.loads(Path({str(ROOT/'IPA_Kaggle_Data_Scaling.ipynb')!r}).read_text(encoding="utf-8"))
code=["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"]
scope={{}}
exec(code[0],scope)
base=Path({str(base)!r})
scope.update(DATASET_ROOT=base/"raw",WORKSPACE=base/"work",CACHE_DIR=base/"cache",RESULTS_ZIP=base/"IPA_Data_Scaling_Results.zip",ON_KAGGLE=False)
calls=[]
def fake_dispatch(root,project,workspace,cache,prior,hashes,zip_path):
    import pandas as pd
    from src.training_runtime import publish_results
    assert "src/scaling_runtime.py" in hashes
    assert scope["CPU_THREADS"]==2 and scope["FINAL_EVALUATION"] is False
    run=workspace/"fixture_run";run.mkdir()
    pd.DataFrame([dict(level="B0",synthetic_fixture_only=True)]).to_csv(run/"data_scaling_comparison.csv",index=False)
    publish_results(run,zip_path)
    calls.append(True)
    return run
for number,source in enumerate(code[1:],1):
    if number==3: scope["run_scaling"]=fake_dispatch
    exec(compile(source,f"fixture_cell_{{number}}","exec"),scope)
assert calls==[True]
assert scope["RESULTS_ZIP"].is_file()
assert not list(scope["RUN_DIR"].rglob("*.joblib"))
'''
            result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,
                                  encoding='utf-8',errors='replace',timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_real_metadata_counts_nesting_and_untouched_baselines(self):
        plan=ROOT/"phase2/manifests"
        report=json.loads((plan/"eligibility_report.json").read_text())
        self.assertEqual((report['eligible_genuine'],report['eligible_spoof']),(972,5653))
        self.assertEqual(report['eligible_training_images'],6625)
        self.assertEqual(report['validation_source_images'],570)
        self.assertEqual(len(pd.read_csv(plan/'frozen_validation_trials.csv')),855)
        previous=set()
        validation=pd.read_csv(plan/'frozen_validation_sources.csv')
        for level,size in [('B0',800),('B1',1600),('B2',3200),('B3',6625)]:
            frame=pd.read_csv(plan/f'{level}_training_sources.csv')
            self.assertEqual(len(frame),size)
            self.assertTrue(previous<=set(frame.relative_path))
            self.assertFalse(set(frame.component_id)&set(validation.component_id))
            self.assertFalse(set(frame.pixels_sha256)&set(validation.pixels_sha256))
            self.assertNotIn('evaluation',set(frame.split))
            previous=set(frame.relative_path)
        freeze=json.loads((ROOT/'phase2/BASELINE_FREEZE_SHA256.json').read_text())
        for name,digest in freeze.items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)

    def test_transitive_duplicate_identity_exclusion_ignores_evaluation(self):
        rows=[dict(relative_path=f'{i}.png',subject_id=s,pixels_sha256=h,label=c,split=sp)
              for i,(s,h,c,sp) in enumerate([
                ('val','a','real','training'),('alias','a','real','development'),
                ('alias','b','spoof','training'),('','b','spoof','development'),
                ('train','c','real','training'),('train','d','real','training'),
                ('eval','c','real','evaluation'),('eval','a','real','evaluation')])]
        index=pd.DataFrame(rows)
        pool=connected_pool(index)
        by=pool.set_index('relative_path')
        self.assertEqual(by.loc['0.png','component_id'],by.loc['3.png','component_id'])
        self.assertNotEqual(by.loc['0.png','component_id'],by.loc['4.png','component_id'])
        frozen=pool[pool.relative_path.isin(['0.png','4.png','5.png'])].copy()
        frozen['corrected_partition']=np.where(frozen.subject_id=='train','training','holdout')
        _,eligible,_,_,report=eligibility(index,frozen)
        self.assertEqual(set(eligible.relative_path),{'4.png','5.png'})
        self.assertEqual(report['eligible_training_images'],2)

    def test_nested_selection_is_order_invariant_and_reports_unavailable_sizes(self):
        eligible=pd.read_csv(ROOT/'phase2/manifests/B3_training_sources.csv')
        base=pd.read_csv(ROOT/'phase2/manifests/B0_training_sources.csv')
        one=nested_subsets(eligible,base,targets=(1600,3200))
        two=nested_subsets(eligible.sample(frac=1,random_state=8),base.sample(frac=1,random_state=9),targets=(1600,3200))
        for name in one:
            self.assertEqual(one[name].relative_path.tolist(),two[name].relative_path.tolist())
        limited=nested_subsets(base,base,targets=(1600,3200))
        self.assertTrue(all(len(frame)==800 for frame in limited.values()))

    def test_notebook_is_self_contained_and_cpu_only(self):
        notebook=json.loads((ROOT/'IPA_Kaggle_Data_Scaling.ipynb').read_text(encoding='utf-8'))
        import nbformat
        nbformat.validate(nbformat.from_dict(notebook))
        code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for source in code:
            compile(source,'scaling_cell','exec')
        config={}
        exec(code[0],config)
        self.assertEqual(config['CPU_THREADS'],2)
        self.assertFalse(config['FINAL_EVALUATION'])
        self.assertNotIn('PERMISSION_CONFIRMED',config)
        self.assertFalse(notebook['metadata']['kaggle']['isGpuEnabled'])
        payload=ast.literal_eval(ast.parse(code[2]).body[0].value)
        hashes=ast.literal_eval(ast.parse(code[2]).body[1].value)
        for name,text in payload.items():
            self.assertEqual(text.encode(),(ROOT/name).read_bytes(),name)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),hashes[name])


class ScalingImageFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='ipa_scaling_fixture_')
        self.base=Path(self.temp.name)
        self.raw=self.base/'raw'
        rng=np.random.default_rng(42)
        records=[]
        for subject in (1,2,3):
            split='training' if subject<3 else 'development'
            for label in ('real','spoof'):
                for number in range(8):
                    path=self.raw/f'LCC_FASD_{split}'/label/f'fixture_id{subject}_{number}.png'
                    path.parent.mkdir(parents=True,exist_ok=True)
                    image=rng.integers(0,256,(18+number,21+number,3),dtype=np.uint8)
                    self.assertTrue(cv2.imwrite(str(path),image))
                    records.append(dict(relative_path=path.relative_to(self.raw).as_posix(),subject_id=f'lcc_{subject:03d}',
                        label=label,split=split,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        pixels_sha256=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest(),
                        bytes=path.stat().st_size,height=image.shape[0],width=image.shape[1],readable=True))
        self.index=pd.DataFrame(records)
        self.index['component_id']='component_'+self.index.subject_id
        self.trace,selected,_=trace_historical_selection(self.index)
        selected['component_id']='component_'+selected.subject_id
        selected['corrected_partition']=np.where(selected.subject_id=='lcc_003','holdout','training')
        self.sources=selected
        self.base_sources=selected[selected.corrected_partition=='training'].copy()
        self.full_sources=self.index[self.index.subject_id!='lcc_003'].copy()
        self.frozen=frozen_pairs(self.raw,self.base/'cache',self.index,self.sources,self.trace,'fixture',expected_counts=(36,18))
        self.train=absolute_trials(self.frozen,'training')

    def tearDown(self):
        self.temp.cleanup()

    def test_original_frozen_trial_pixels_order_and_cache_reuse(self):
        from src.prepare_lcc_fasd import prepare_lcc_fasd
        other=self.base/'original'
        reference=prepare_lcc_fasd(str(self.raw),str(other),seed=42,max_trials_per_condition=3)
        actual=pd.read_csv(self.frozen/'trials.csv')
        keys=['subject_id','label','condition','trial_id']
        self.assertEqual(reference[keys].to_dict('records'),actual[keys].to_dict('records'))
        for ref,got in zip(reference.itertuples(index=False),actual.itertuples(index=False)):
            self.assertEqual((other/ref.initial_path).read_bytes(),(self.frozen/got.initial_path).read_bytes())
            self.assertEqual((other/ref.retake_path).read_bytes(),(self.frozen/got.retake_path).read_bytes())
        with patch('src.scaling_runtime.prepare_lcc_fasd',side_effect=AssertionError('repeated preparation')):
            reused=frozen_pairs(self.raw,self.base/'cache',self.index,self.sources,self.trace,'fixture',expected_counts=(36,18))
        self.assertEqual(reused,self.frozen)

    def test_source_receipt_reuse_and_changed_source_detection(self):
        for split in ('training','development'):
            for label in ('real','spoof'):
                (self.raw/f'LCC_FASD_{split}'/label).mkdir(parents=True,exist_ok=True)
        cache=self.base/'source_receipt'
        with contextlib.redirect_stdout(io.StringIO()):
            verify_pool(self.raw,self.index,cache)
            with patch('src.scaling_runtime.file_digest',side_effect=AssertionError('repeated source hashing')):
                verify_pool(self.raw,self.index,cache)
        path=self.raw/self.index.relative_path.iloc[0]
        path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'differs from frozen inventory'),contextlib.redirect_stdout(io.StringIO()):
            verify_pool(self.raw,self.index,cache)

    def test_controller_checkpoints_and_recovers_only_pending_levels(self):
        validation=absolute_trials(self.frozen,'holdout')
        trials=validation[['subject_id','condition','trial_id','component_id']].copy()
        trials['ground_truth']=validation.label.to_numpy()
        trials['baseline_pred']='live';trials['retake_pred']='live'
        trials['retake_triggered']=True
        trials['baseline_time_ms']=1.;trials['retake_time_ms']=2.
        metrics=detailed_metrics(trials)
        calls=[]
        fail=[True]
        def worker(command,**kwargs):
            config=json.loads(Path(command[-1]).read_text())
            level=config['level'];calls.append(level)
            if level=='B1' and fail[0]:
                fail[0]=False
                raise subprocess.CalledProcessError(1,command)
            out=Path(config['output_dir'])
            for name in ('replay_svm.joblib','metrics_summary.csv','calibration.json','confusion_matrices.csv'):
                (out/name).write_bytes(b'SYNTHETIC FIXTURE DOUBLE ONLY')
            metrics.to_csv(out/'metrics_detailed.csv',index=False)
            trials.to_csv(out/'trial_decisions.csv',index=False)
            (out/'resources.json').write_text(json.dumps(dict(source_images=24,unique_sources_used=24,
                classifier_training_samples=12,identity_components=2,model_size_bytes=1,training_duration_seconds=0.,
                inference_wall_seconds=0.,memory=dict(peak_rss_bytes=1))))
        workspace=self.base/'controller'
        output=self.base/'controller_results.zip'
        hashes={'main.py':hashlib.sha256((ROOT/'main.py').read_bytes()).hexdigest()}
        with patch('src.scaling_runtime.validate_frozen_protocol',return_value=(self.sources,{})), \
             patch('src.scaling_runtime.verify_pool'),patch('src.scaling_runtime.frozen_pairs',return_value=self.frozen), \
             patch('src.scaling_runtime.subprocess.run',side_effect=worker),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                run_scaling(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
            run=run_scaling(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
            again=run_scaling(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output)
        self.assertEqual(run,again)
        self.assertEqual(calls,['B0','B1','B1','B2','B3'])
        self.assertEqual(len(list(run.glob('B*/completed.json'))),4)
        self.assertTrue(output.is_file())
        self.assertTrue((run/'data_scaling_comparison.csv').is_file())
        self.assertTrue((run/'paired_component_uncertainty_vs_B0.csv').is_file())

    def test_jpeg_roundtrip_matches_original_disk_encoding(self):
        image=cv2.imread(str(self.raw/self.index.relative_path.iloc[0]))
        path=self.base/'roundtrip.jpg'
        cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,95])
        np.testing.assert_array_equal(jpeg_roundtrip(image),cv2.imread(str(path)))

    def test_original_features_and_threshold_calibration_cache_parity(self):
        from src.features import detect_and_normalize_face,extract_lbp_features
        folder=self.base/'features'
        cache_features(folder,self.train,self.base_sources,self.base_sources,self.raw,'base')
        X=np.load(folder/'features.npy',allow_pickle=False)
        wanted=[]
        for row in self.train[self.train.condition=='normal_light'].itertuples(index=False):
            face,_,_=detect_and_normalize_face(cv2.imread(row.initial_path),pre_cropped=True)
            wanted.append(extract_lbp_features(face,mode='block'))
        np.testing.assert_array_equal(X,np.vstack(wanted))
        actual=calibrate_cached(read_quality(folder))
        self.assertEqual(actual,calibrate_quality_thresholds(self.train,pre_cropped=True))
        with patch('src.scaling_runtime.extract_lbp_features',side_effect=AssertionError('recomputed verified features')):
            cache_features(folder,self.train,self.base_sources,self.base_sources,self.raw,'base')
        self.assertTrue(verified_cache(folder,'base'))
        (folder/'features.npy').write_bytes(b'corrupt')
        self.assertFalse(verified_cache(folder,'base'))

    def test_expansion_preserves_prefix_and_uses_all_selected_sources(self):
        base_cache=self.base/'base_features'
        cache_features(base_cache,self.train,self.base_sources,self.base_sources,self.raw,'base')
        folder=self.base/'expanded'
        cache_features(folder,self.train,self.full_sources,self.base_sources,self.raw,'extra',base_cache=base_cache)
        initial=np.load(base_cache/'features.npy',allow_pickle=False)
        expanded=np.load(folder/'features.npy',allow_pickle=False)
        np.testing.assert_array_equal(expanded[:len(initial)],initial)
        self.assertEqual(len(initial),12)
        self.assertEqual(len(expanded),16)
        pairs=pd.read_csv(folder/'training_pair_sources.csv')
        used=set(pairs.initial_source_path)|set(pairs.retake_source_path)
        self.assertEqual(used,set(self.full_sources.relative_path))
        self.assertTrue((pairs.initial_source_path!=pairs.retake_source_path).all())
        self.assertFalse(set(pairs.component_id)&{'component_lcc_003'})

    def test_worker_uses_normal_training_components_and_original_inference(self):
        plan=self.base/'plan';plan.mkdir()
        self.base_sources.to_csv(plan/'B0_training_sources.csv',index=False)
        self.full_sources.to_csv(plan/'B1_training_sources.csv',index=False)
        out=self.base/'worker';out.mkdir()
        config=dict(level='B1',context='fixture',output_dir=str(out),plan_dir=str(plan),
                    frozen_pairs=str(self.frozen),cache_dir=str(self.base/'worker_cache'),dataset_root=str(self.raw),final_evaluation=False)
        path=self.base/'worker.json';path.write_text(json.dumps(config))
        calls=[]
        class Fake:
            def __init__(self,**kwargs):
                self.c_value=.005
                assert kwargs['pre_cropped'] is True and kwargs['lbp_mode']=='block'
            def fit_cv(self,X,y,groups):
                calls.append((X.copy(),y.copy(),groups.copy()))
            def save(self,path): Path(path).write_bytes(b'FIXTURE MODEL DOUBLE; NO FITTING')
            def predict_image(self,image):
                return dict(decision='live',score=-1.,time_ms=1.,quality=dict(brightness=100.,sharpness=100.))
            def predict_with_optional_retake(self,image,**kwargs):
                return dict(decision='live',score=-1.,time_ms=2.,retake_triggered=True,retake_reasons=['fixture'])
        with patch('src.scaling_runtime.ReplayClassifier',Fake),patch('src.scaling_runtime.plot_confusions'), \
             patch('src.evaluate.plot_comparison'),contextlib.redirect_stdout(io.StringIO()):
            resources=run_scaling_worker(path)
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][0].shape,(16,531))
        self.assertEqual(set(calls[0][2]),{'component_lcc_001','component_lcc_002'})
        self.assertEqual(resources['classifier_training_samples'],16)
        self.assertEqual(resources['unique_sources_used'],32)
        self.assertEqual(len(pd.read_csv(out/'trial_decisions.csv')),18)
        metrics=pd.read_csv(out/'metrics_detailed.csv')
        self.assertTrue((metrics.acer_pct==50.).all())
        self.assertEqual(set(metrics.latency_mean_ms),{1.,2.})
        self.assertFalse(resources['haar_detection_used'])


class ScalingUncertaintyTests(unittest.TestCase):
    def test_identical_predictions_have_zero_paired_uncertainty(self):
        rows=[]
        for component in range(4):
            for label in ('live','replay'):
                for condition in ('normal_light','dim_light','mild_blur'):
                    rows.append(dict(subject_id=f'id{component}',component_id=f'c{component}',condition=condition,
                        trial_id=1,ground_truth=label,baseline_pred='live' if component%2 else label,retake_pred=label))
        frame=pd.DataFrame(rows)
        intervals,deltas=bootstrap_comparison({'B0':frame,'B1':frame.copy()},repeats=100,seed=42)
        self.assertTrue((deltas.low==0).all() and (deltas.high==0).all())
        self.assertTrue((intervals.valid_replicates==100).all())
        with self.assertRaises(ValueError):
            bootstrap_comparison({'B0':frame,'B1':frame.iloc[::-1]},repeats=10)


if __name__=='__main__': unittest.main()
