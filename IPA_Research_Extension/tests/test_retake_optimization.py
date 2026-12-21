"""Combined Phase 5/6 synthetic validation; no real dataset fitting."""
import ast,base64,contextlib,gzip,hashlib,io,json
from pathlib import Path
import shutil,subprocess,sys,tempfile,unittest,zipfile
from unittest.mock import patch
import cv2
import numpy as np
import pandas as pd
from src.retake_quality import NAMES,measurements,fit_normalization,quality_risk,fit_quality_calibration
from src.retake_policy import (BUDGETS,KEYS,calibrate_policies,decide,enrich,evaluate_frame,metrics,
    bootstrap_policies,nondominated,threshold_for_budget)
from src.retake_runtime import (FIT_COLUMNS,attach_quality,capture_cache,development_scores,estimate_latency,
    evaluate_policy,feature_seed,image_records,load_saved_color,oof_scores,publish,run_complete,run_retake,
    training_pairs,validation_pairs)
from src.feature_comparison import FeatureClassifier
from src.feature_runtime import feature_cache,training_images
from src.features import compute_quality_metrics,detect_and_normalize_face
from src.historical_trace import trace_historical_selection
from src.scaling_runtime import absolute_trials,calibrate_cached,frozen_pairs,verified_cache,versions
from src.paired_baseline import cv_membership
from src.training_runtime import save_checkpoint
import test_data_scaling as fixtures
ROOT=Path(__file__).resolve().parents[1]


def policy_fixture():
    rows=[];rng=np.random.default_rng(42)
    for component in range(8):
        for label in ('live','replay'):
            for condition in ('normal_light','dim_light','mild_blur'):
                row=dict(subject_id=f'id{component}',component_id=f'c{component}',label=label,
                    condition=condition,trial_id=f'{component}_{label}_{condition}',score_origin='training_component_oof')
                for role in ('initial','retake'):
                    bad=role=='initial' and condition!='normal_light'
                    sign=-1 if label=='live' else 1
                    score=sign*(.15 if bad else .8)+float(rng.normal(0,.2))
                    row[role+'_score']=score;row[role+'_pred']='replay' if score>0 else 'live'
                    q=dict(brightness=30. if bad and condition=='dim_light' else 120.,
                        sharpness=2. if bad and condition=='mild_blur' else 300.,contrast=5. if bad else 50.,
                        underexposed_pct=40. if bad else 1.,overexposed_pct=2.,tenengrad=10. if bad else 500.)
                    for name,value in q.items():row[role+'_'+name]=value+float(rng.uniform(0,.01))
                    row[role+'_gray_ms']=1.;row[role+'_feature_ms']=10.;row[role+'_classifier_ms']=2.
                    for name in NAMES:row[role+'_'+name+'_ms']=1.
                rows.append(row)
    return pd.DataFrame(rows)


class QualityPolicyTests(unittest.TestCase):
    def test_quality_measurements_exact_original_and_fixed_definitions(self):
        gray=np.random.default_rng(42).integers(0,256,(128,128),dtype=np.uint8)
        q,t=measurements(gray);old=compute_quality_metrics(gray)
        self.assertEqual(q['brightness'],old['brightness']);self.assertEqual(q['sharpness'],old['sharpness'])
        self.assertEqual(q['contrast'],float(np.std(gray)))
        self.assertEqual(q['underexposed_pct'],100*float(np.mean(gray<=20)))
        self.assertEqual(q['overexposed_pct'],100*float(np.mean(gray>=235)))
        self.assertTrue(all(value>=0 for value in t.values()))
        q,_=measurements(np.zeros((128,128),np.uint8));self.assertEqual(q['tenengrad'],0.);self.assertEqual(q['underexposed_pct'],100.)

    def test_normalization_constant_features_finite_and_training_only(self):
        values=np.ones((12,6))*10;normalization=fit_normalization(values)
        np.testing.assert_array_equal(quality_risk(values,normalization),np.zeros(12))
        self.assertFalse(normalization['development_used']);self.assertEqual(normalization['fit_rows'],12)
        with self.assertRaises(ValueError):fit_normalization(np.zeros((0,6)))

    def test_predefined_search_and_calibration_no_development_argument(self):
        frame=policy_fixture();frozen,candidates=calibrate_policies(frame,(frame.condition=='normal_light').to_numpy(),70.,80.)
        self.assertEqual(len(candidates),165);self.assertEqual(len(frozen['policies']),18)
        self.assertEqual(int(candidates.selected.sum()),15)
        self.assertFalse(frozen['development_used']);self.assertFalse(frozen['calibration']['development_used'])
        self.assertEqual(frozen['calibration']['normalization']['fit_rows'],16)
        for kind in ('R3','R4','R5'):
            self.assertEqual({p['target_budget'] for p in frozen['policies'] if p['kind']==kind},set(BUDGETS))
        broken=frame.copy();broken['score_origin']='development'
        with self.assertRaisesRegex(ValueError,'component-held-out'):calibrate_policies(broken,np.ones(len(frame),bool),70.,80.)

    def test_never_always_original_and_one_retake_enforcement(self):
        frame=policy_fixture();frozen,_=calibrate_policies(frame,(frame.condition=='normal_light').to_numpy(),70.,80.)
        enriched=enrich(frame,frozen['calibration'])
        for policy in frozen['policies']:
            decisions,_=evaluate_frame(enriched,policy)
            self.assertTrue(set(decisions.captures_used)<={1,2})
            if policy['kind']=='R0':self.assertFalse(decisions.retake_triggered.any());self.assertEqual(decisions.prediction.tolist(),frame.initial_pred.tolist())
            if policy['kind']=='R1':self.assertTrue(decisions.retake_triggered.all());self.assertEqual(decisions.prediction.tolist(),frame.retake_pred.tolist())
            if policy['kind']=='R2':
                trigger=(frame.initial_brightness<70)|(frame.initial_sharpness<80)
                self.assertEqual(decisions.retake_triggered.tolist(),trigger.tolist())
                expected=np.where(trigger,frame.retake_pred,frame.initial_pred)
                self.assertEqual(decisions.prediction.tolist(),expected.tolist())

    def test_r5_second_verification_fallback_and_manual_review(self):
        frame=policy_fixture().iloc[:3].copy()
        frame['initial_quality_rank']=.9;frame['initial_uncertainty']=.9
        frame['initial_quality_risk']=[.1,2.,2.];frame['initial_margin']=[1.,.01,.01]
        frame['retake_quality_risk']=[2.,.1,2.];frame['retake_margin']=[.01,1.,.01]
        frame['initial_pred']='live';frame['retake_pred']='replay'
        policy=dict(kind='R5',quality_weight=.5,risk_threshold=.1,reliable_quality_max=1.,reliable_margin_min=.1)
        trigger,chosen,prediction=decide(frame,policy)
        self.assertEqual(trigger.tolist(),[True,True,True]);self.assertEqual(chosen.tolist(),[0,1,-1])
        self.assertEqual(prediction.tolist(),['live','replay','inconclusive'])

    def test_inconclusive_conservative_full_cohort_and_undefined_conditional(self):
        result=metrics(['live','live','replay','replay'],['live','inconclusive','live','inconclusive'],[False,True,True,True])
        self.assertEqual(result['apcer_pct'],100.);self.assertEqual(result['bpcer_pct'],50.)
        self.assertEqual(result['acer_pct'],75.);self.assertEqual(result['balanced_accuracy_pct'],25.)
        self.assertEqual(result['decision_coverage_pct'],50.);self.assertEqual(result['conditional_bpcer_pct'],0.)
        self.assertEqual(result['genuine_inconclusive'],1);self.assertEqual(result['spoof_inconclusive'],1)
        empty=metrics(['live','replay'],['inconclusive','inconclusive'],[True,True])
        self.assertEqual(empty['acer_pct'],100.);self.assertTrue(np.isnan(empty['conditional_acer_pct']))
        self.assertEqual(empty['automated_attack_acceptance_pct'],0.)

    def test_budget_ties_and_reliability_floor_not_fabricated(self):
        self.assertIsNone(threshold_for_budget(np.ones(5),.2,np.ones(5,bool)))
        threshold=threshold_for_budget(np.ones(10),.3)
        self.assertEqual(int((np.ones(10)>threshold).sum()),0)

    def test_component_paired_uncertainty_and_pareto_flags(self):
        frame=policy_fixture();frame['prediction']=frame.initial_pred;frame['retake_triggered']=False
        intervals,differences=bootstrap_policies({'R2':frame,'same':frame.copy()},repeats=40)
        finite=differences.dropna(subset=['low','high'])
        self.assertTrue((finite.low==0).all() and (finite.high==0).all())
        with self.assertRaises(ValueError):bootstrap_policies({'R2':frame,'bad':frame.iloc[::-1]},repeats=2)
        flags=nondominated(pd.DataFrame(dict(apcer=[1,2,0],bpcer=[1,2,3])),('apcer','bpcer'))
        self.assertEqual(flags.tolist(),[True,False,True])

    def test_latency_paths_charge_initial_confidence_and_second_verification(self):
        frame=policy_fixture().iloc[:2].copy();decisions=pd.DataFrame(dict(retake_triggered=[False,True]))
        zeros=np.zeros(2)
        costs={}
        for kind in ('R0','R1','R2','R3','R4','R5'):costs[kind]=estimate_latency(frame,dict(kind=kind),decisions,zeros)[0]
        np.testing.assert_array_equal(costs['R0'],[12,12]);np.testing.assert_array_equal(costs['R2'],[15,15])
        np.testing.assert_array_equal(costs['R3'],[19,19]);np.testing.assert_array_equal(costs['R4'],[19,31])
        np.testing.assert_array_equal(costs['R5'],[19,38])


class RetakeImageFixtureTests(unittest.TestCase):
    setUp=fixtures.ScalingImageFixtureTests.setUp
    tearDown=fixtures.ScalingImageFixtureTests.tearDown

    def test_training_stream_features_quality_and_cache_parity(self):
        pairs=list(training_pairs(self.train,self.full_sources,self.base_sources,self.raw))
        original=list(training_images(self.train,self.full_sources,self.base_sources,self.raw))
        self.assertEqual(len(pairs),48)
        for (row,image,retake),(old,first) in zip(pairs,original):
            self.assertEqual(row['trial_id'],old['trial_id']);np.testing.assert_array_equal(image,first)
        folder=capture_cache(self.base/'captures',iter(pairs),'fixture',48)
        expected=self.base/'phase3';feature_cache(expected,'F1',self.train,self.full_sources,self.base_sources,self.raw,'phase3',expected_rows=16)
        trials=pd.read_csv(folder/'trials.csv');normal=trials[trials.condition=='normal_light']
        np.testing.assert_array_equal(np.load(folder/'features.npy')[normal.initial_uid],np.load(expected/'features.npy'))
        record=json.loads((folder/'capture_report.json').read_text());self.assertLess(record['unique_images'],96)
        self.assertEqual(len(image_records(folder)),record['unique_images'])
        with patch('src.retake_runtime.measurements',side_effect=AssertionError('recomputed verified quality')):
            capture_cache(folder,iter(()),'fixture',48)
        (folder/'features.npy').write_bytes(b'corrupt');self.assertFalse(verified_cache(folder,'fixture'))

    def test_verified_normal_feature_seed_reduces_recomputation(self):
        prior=self.base/'prior';feature_cache(prior,'F1',self.train,self.full_sources,self.base_sources,self.raw,'prior',expected_rows=16)
        fit=pd.read_csv(prior/'fit_rows.csv');X=np.load(prior/'features.npy')
        seed={(str(r.subject_id),str(r.trial_id),str(r.initial_source_path)):X[i] for i,r in enumerate(fit.itertuples(index=False))}
        folder=capture_cache(self.base/'seeded',training_pairs(self.train,self.full_sources,self.base_sources,self.raw),'seeded',48,feature_seed=seed)
        self.assertGreater(json.loads((folder/'capture_report.json').read_text())['reused_normal_features'],0)
        actual=pd.read_csv(folder/'trials.csv');normal=actual[actual.condition=='normal_light']
        np.testing.assert_array_equal(np.load(folder/'features.npy')[normal.initial_uid],X)

    def test_r2_matches_original_classifier_before_and_after(self):
        train=capture_cache(self.base/'train',training_pairs(self.train,self.full_sources,self.base_sources,self.raw),'train',48)
        tr=pd.read_csv(train/'trials.csv');fit=tr[tr.condition=='normal_light'];q=image_records(train).set_index('uid')
        quality=pd.DataFrame({name:q.loc[tr.initial_uid,name].to_numpy() for name in NAMES});quality['condition']=tr.condition.to_numpy()
        b,s=calibrate_cached(quality)
        model=FeatureClassifier('F1',brightness_threshold=b,sharpness_threshold=s).fit(np.load(train/'features.npy')[fit.initial_uid],(fit.label=='replay').to_numpy(dtype=int))
        val=absolute_trials(self.frozen,'holdout');dev=capture_cache(self.base/'dev',validation_pairs(val),'dev',18)
        scored=development_scores(dev,self.base/'dev_scores',model,'scored')
        from src.evaluate import evaluate_paired
        expected,_=evaluate_paired(model,val,brightness_threshold=b,sharpness_threshold=s)
        decisions,_=evaluate_frame(scored,dict(kind='R2',brightness=b,sharpness=s))
        self.assertEqual(decisions.prediction.tolist(),expected.retake_pred.tolist())
        self.assertEqual(decisions.retake_triggered.tolist(),expected.retake_triggered.tolist())
        self.assertEqual(scored.initial_pred.tolist(),expected.baseline_pred.tolist())
        with patch('src.retake_runtime.score_unique',side_effect=AssertionError('repeated classifier scores')):
            development_scores(dev,self.base/'dev_scores',model,'scored')

    def test_verified_phase4_color_model_reuse_and_corruption_fallback(self):
        cache=capture_cache(self.base/'reuse_train',training_pairs(self.train,self.full_sources,self.base_sources,self.raw),'reuse',48)
        tr=pd.read_csv(cache/'trials.csv');fit=pd.read_csv(cache/'fit_rows.csv');images=image_records(cache).set_index('uid')
        q=pd.DataFrame({name:images.loc[tr.initial_uid,name].to_numpy() for name in NAMES});q['condition']=tr.condition.to_numpy()
        b,s=calibrate_cached(q);old=self.base/'old_phase4';folder=old/'D1';folder.mkdir(parents=True)
        (old/'manifests').mkdir()
        for name in ('B2_training_sources.csv','frozen_validation_sources.csv'):shutil.copyfile(ROOT/'phase2/manifests'/name,old/'manifests'/name)
        fit.to_csv(old/'manifests/classifier_training_samples.csv',index=False);tr.to_csv(old/'manifests/training_pair_sources.csv',index=False)
        for name in ('features.py','model.py','feature_comparison.py','prepare_lcc_fasd.py','scaling_runtime.py','feature_runtime.py'):
            target=old/'source/src'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'src'/name,target)
        (old/'run_context.json').write_text(json.dumps(dict(context='fixture',environment=dict(versions=versions()))))
        validation=absolute_trials(self.frozen,'holdout')
        for role in ('initial','retake'):validation[role+'_path_sha256']=validation[role+'_path'].map(lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest())
        validation.to_csv(old/'frozen_validation_image_hashes.csv',index=False)
        model=FeatureClassifier('F1',brightness_threshold=b,sharpness_threshold=s).fit(np.load(cache/'features.npy')[tr[tr.condition=='normal_light'].initial_uid],(fit.label=='replay').to_numpy(dtype=int))
        path=folder/'replay_svm.joblib';model.save(str(path))
        (folder/'completed.json').write_text(json.dumps(dict(context='fixture',name='D1',artifacts={'replay_svm.joblib':hashlib.sha256(path.read_bytes()).hexdigest()})))
        reused,report=load_saved_color([old],ROOT,cache,validation,b,s)
        self.assertIsNotNone(reused);self.assertTrue(report['reused'])
        path.write_bytes(b'corrupt')
        with patch('src.retake_runtime.joblib.load',side_effect=AssertionError('deserialized changed artifact')):
            reused,report=load_saved_color([old],ROOT,cache,validation,b,s)
        self.assertIsNone(reused);self.assertFalse(report['reused'])


class SyntheticRunTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='ipa_retake_fixture_');self.base=Path(self.temp.name);self.raw=self.base/'raw'
        rng=np.random.default_rng(42);records=[]
        for subject in range(1,6):
            split='training' if subject<5 else 'development'
            for label in ('real','spoof'):
                for number in range(8):
                    path=self.raw/f'LCC_FASD_{split}'/label/f'fixture_id{subject}_{number}.png';path.parent.mkdir(parents=True,exist_ok=True)
                    image=rng.integers(0,256,(18+number,21+number,3),dtype=np.uint8);cv2.imwrite(str(path),image)
                    records.append(dict(relative_path=path.relative_to(self.raw).as_posix(),subject_id=f'lcc_{subject:03d}',label=label,split=split,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixels_sha256=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest(),
                        bytes=path.stat().st_size,height=image.shape[0],width=image.shape[1],readable=True))
        self.index=pd.DataFrame(records);self.index['component_id']='component_'+self.index.subject_id
        trace,sources,_=trace_historical_selection(self.index);sources['component_id']='component_'+sources.subject_id
        sources['corrected_partition']=np.where(sources.subject_id=='lcc_005','holdout','training');self.sources=sources
        self.base_sources=sources[sources.corrected_partition=='training'].copy();self.selected=self.index[self.index.subject_id!='lcc_005'].copy()
        self.frozen=frozen_pairs(self.raw,self.base/'paircache',self.index,sources,trace,'fixture',expected_counts=(72,18))
        self.project=self.base/'project';(self.project/'src').mkdir(parents=True);(self.project/'protocols').mkdir()
        for name in ('main.py','requirements.txt'):shutil.copyfile(ROOT/name,self.project/name)
        for p in (ROOT/'src').glob('*.py'):shutil.copyfile(p,self.project/'src'/p.name)
        for p in (ROOT/'protocols').glob('lcc_baseline_v1*'):shutil.copyfile(p,self.project/'protocols'/p.name)
        plan=self.project/'phase2/manifests';plan.mkdir(parents=True)
        self.index.to_csv(plan/'pool_eligibility.csv',index=False);self.selected.to_csv(plan/'B2_training_sources.csv',index=False)
        self.base_sources.to_csv(plan/'B0_training_sources.csv',index=False);trace.to_csv(plan/'historical_pair_trace.csv',index=False)
        sources[sources.corrected_partition=='holdout'].to_csv(plan/'frozen_validation_sources.csv',index=False)
        trace[trace.subject_id=='lcc_005'].to_csv(plan/'frozen_validation_trials.csv',index=False)

    def tearDown(self):self.temp.cleanup()

    def test_nested_oof_excludes_components_and_recovers_fold_checkpoints(self):
        cache=capture_cache(self.base/'captures',training_pairs(absolute_trials(self.frozen,'training'),self.selected,self.base_sources,self.raw),'train',96)
        frame=oof_scores(cache,self.base/'oof','fixture',70,80)
        self.assertEqual(len(frame),96);self.assertEqual(set(frame.score_origin),{'training_component_oof'})
        for path in (self.base/'oof').glob('fold_*/fit_record.json'):
            record=json.loads(path.read_text());self.assertFalse(set(record['fit_components'])&set(record['held_components']))
        with patch.object(FeatureClassifier,'fit_cv',side_effect=AssertionError('refit completed OOF')):
            again=oof_scores(cache,self.base/'oof','fixture',70,80)
        self.assertEqual(frame.initial_score.tolist(),again.initial_score.tolist())

    def test_end_to_end_freeze_before_development_resume_and_exports(self):
        workspace=self.base/'work';output=self.base/'results.zip';hashes={'main.py':hashlib.sha256((self.project/'main.py').read_bytes()).hexdigest()}
        fail=[True];sequence=[]
        from src import retake_runtime as runtime
        actual_capture=runtime.capture_cache;actual_evaluate=runtime.evaluate_policy
        def capture(folder,pairs,signature,expected_trials,**kwargs):
            if expected_trials==18:
                pointer=json.loads((workspace/'active_retake_run.json').read_text());run=Path(pointer['run'])
                self.assertTrue((run/'policy_freeze_record.json').is_file())
                self.assertEqual(json.loads((run/'policy_freeze_record.json').read_text())['policies'],18)
                sequence.append('development_after_freeze')
            return actual_capture(folder,pairs,signature,expected_trials,**kwargs)
        def evaluate(frame,policy,*args,**kwargs):
            if policy['id']=='R3_B20' and fail[0]:fail[0]=False;raise RuntimeError('synthetic policy interruption')
            return actual_evaluate(frame,policy,*args,**kwargs)
        with patch('src.retake_runtime.validate_frozen_protocol',return_value=(self.sources,{})),patch('src.retake_runtime.verify_pool'), \
             patch('src.retake_runtime.frozen_pairs',return_value=self.frozen),patch('src.retake_runtime.capture_cache',side_effect=capture), \
             patch('src.retake_runtime.evaluate_policy',side_effect=evaluate),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'synthetic policy interruption'):
                run_retake(self.raw,self.project,workspace,self.base/'cache',None,hashes,output,reference_runs=[],expected_counts=(64,32,96,18))
            with patch.object(FeatureClassifier,'fit_cv',side_effect=AssertionError('retrained model during policy recovery')):
                run=run_retake(self.raw,self.project,workspace,self.base/'cache',None,hashes,output,reference_runs=[],expected_counts=(64,32,96,18))
            with patch('src.retake_runtime.verify_pool',side_effect=AssertionError('repeated completed audit')),patch('src.retake_runtime.capture_cache',side_effect=AssertionError('repeated completed captures')):
                again=run_retake(self.raw,self.project,workspace,self.base/'cache',None,hashes,output,reference_runs=[],expected_counts=(64,32,96,18))
        self.assertEqual(run,again);self.assertTrue(sequence)
        table=pd.read_csv(run/'policy_comparison_metrics.csv');self.assertEqual(table.policy.nunique(),18)
        decisions=pd.read_csv(run/'per_trial_decisions.csv');self.assertEqual(len(decisions),18*18)
        self.assertTrue((decisions.captures_used<=2).all())
        inc=decisions[decisions.prediction=='inconclusive'];self.assertTrue(inc.retake_triggered.all())
        self.assertTrue((run/'paired_uncertainty_vs_R2.csv').is_file());self.assertTrue((run/'EXPERIMENT_REPORT.md').is_file())
        self.assertFalse(json.loads((run/'reference_reproduction.json').read_text())['saved_model_verified'])
        with zipfile.ZipFile(output) as archive:
            self.assertFalse(any(n.endswith(('.jpg','.npy')) for n in archive.namelist()))
            digests=json.loads(archive.read('artifact_sha256.json'))
            for name,digest in digests.items():self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),digest)


class NotebookPreservationTests(unittest.TestCase):
    def test_prior_files_preserved_and_real_protocol_counts(self):
        freeze=json.loads((ROOT/'phase56/PREEXISTING_FREEZE_SHA256.json').read_text());self.assertEqual(len(freeze),130)
        for name,digest in freeze.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
        selected=pd.read_csv(ROOT/'phase2/manifests/B2_training_sources.csv');val=pd.read_csv(ROOT/'phase2/manifests/frozen_validation_sources.csv')
        self.assertEqual(len(selected),3200);self.assertEqual(len(val),570);self.assertFalse(set(selected.component_id)&set(val.component_id))
        self.assertEqual(len(pd.read_csv(ROOT/'phase2/manifests/frozen_validation_trials.csv')),855)

    def test_notebook_bundle_schema_cpu_and_no_torch_dependency(self):
        import nbformat
        notebook=json.loads((ROOT/'IPA_Kaggle_Retake_Optimization.ipynb').read_text(encoding='utf-8'));nbformat.validate(nbformat.from_dict(notebook))
        code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for source in code:compile(source,'retake_cell','exec')
        scope={};exec(code[0],scope);self.assertEqual(scope['CPU_THREADS'],2);self.assertFalse(scope['FINAL_EVALUATION'])
        tree=ast.parse(code[2]);bundle={};exec(compile(ast.Module(body=tree.body[:2],type_ignores=[]),'bundle','exec'),bundle)
        payload=json.loads(gzip.decompress(base64.b64decode(bundle['BUNDLE_GZIP_BASE64'])))
        for name,source in payload.items():
            self.assertEqual(source.encode(),(ROOT/name).read_bytes(),name)
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),bundle['SOURCE_HASHES'][name])
        self.assertNotIn('protocols/lcc_fasd_authorization.json',payload)
        self.assertNotIn('import torch',code[1]);self.assertFalse(notebook['metadata']['kaggle']['isGpuEnabled'])

    def test_synthetic_notebook_run_all_without_torch_import(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);(base/'raw').mkdir()
            script=f'''
import sys,json,builtins
from pathlib import Path
original_import=builtins.__import__
def without_torch(name,*args,**kwargs):
    if name=='torch' or name.startswith('torch.'):raise ModuleNotFoundError('Synthetic no-Torch environment',name='torch')
    return original_import(name,*args,**kwargs)
builtins.__import__=without_torch
notebook=json.loads(Path({str(ROOT/'IPA_Kaggle_Retake_Optimization.ipynb')!r}).read_text(encoding='utf-8'))
code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code'];scope={{}};exec(code[0],scope)
base=Path({str(base)!r});scope.update(DATASET_ROOT=base/'raw',WORKSPACE=base/'work',CACHE_DIR=base/'cache',RESULTS_ZIP=base/'results.zip')
calls=[]
def dispatch(root,project,workspace,cache,prior,hashes,zip_path,**kwargs):
    import pandas as pd
    from src.retake_runtime import publish
    run=workspace/'fixture';run.mkdir()
    for name in ('policy_comparison_metrics.csv','development_operating_points.csv'):pd.DataFrame([dict(synthetic=True)]).to_csv(run/name,index=False)
    (run/'EXPERIMENT_REPORT.md').write_text('Synthetic fixture only; no real training')
    publish(run,zip_path);calls.append(True);return run
for i,source in enumerate(code[1:],1):
    if i==3:scope['run_retake']=dispatch
    exec(compile(source,f'cell_{{i}}','exec'),scope)
assert calls==[True] and scope['RESULTS_ZIP'].is_file()
assert 'torch' not in sys.modules
'''
            result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,encoding='utf-8',errors='replace',timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
