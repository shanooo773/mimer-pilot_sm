"""Phase 4 synthetic-fixture tests. No local real dataset training."""
import ast,base64,contextlib,gzip,hashlib,io,json
from pathlib import Path
import shutil,subprocess,sys,tempfile,unittest,zipfile
from unittest.mock import patch
try:import torch
except ImportError:raise unittest.SkipTest('Phase 4 requires a separate PyTorch >=2.6 test environment')
import cv2
import numpy as np
import pandas as pd
from src.cnn_model import CompactPAD,architecture_spec,configure,rgb_image,rgb_tensor
from src.cnn_training import (TRAINING_DEFAULTS,calibrate_threshold,class_weights,component_plan,
    read_training_state,train_job,train_protocol)
from src.cnn_runtime import (CPUClassifier,aggregate,benchmark,complete,mark_complete,prepare_cache,
    publish,run_cnn,run_worker,verify_reference)
from src.feature_comparison import FeatureClassifier
from src.feature_runtime import feature_cache,training_images
from src.scaling_runtime import absolute_trials,calibrate_cached,read_quality,versions,verified_cache
from src.paired_baseline import cv_membership,detailed_metrics
from src.training_runtime import save_checkpoint
import test_data_scaling as fixtures
ROOT=Path(__file__).resolve().parents[1]


def synthetic_rgb(folder,n=48):
    folder=Path(folder);path=folder/'rgb.npy'
    np.save(path,np.random.default_rng(42).integers(0,256,(n,128,128,3),dtype=np.uint8))
    fit=pd.DataFrame([dict(component_id=f'c{i//4}',subject_id=f'id{i//4}',label='live' if i%2==0 else 'replay',
        condition='normal_light',trial_id=str(i),initial_source_path=f'initial_{i}',retake_source_path=f'retake_{i}') for i in range(n)])
    return path,fit


class CNNArchitectureTrainingTests(unittest.TestCase):
    def test_architecture_dimensions_parameters_and_macs(self):
        configure(42);model=CompactPAD().eval()
        with torch.inference_mode():output=model(torch.zeros(2,3,128,128))
        self.assertEqual(tuple(output.shape),(2,2))
        spec=architecture_spec()
        self.assertEqual(spec['trainable_parameters'],15114);self.assertLess(spec['trainable_parameters'],500000)
        self.assertEqual(spec['multiply_accumulates'],3010752)
        self.assertEqual(spec['approximate_flops'],6021504)
        self.assertFalse(spec['pretrained']);self.assertFalse(spec['official_minifasnet'])

    def test_rgb_tensor_preprocessing_is_fixed_without_augmentation(self):
        image=np.zeros((140,150,3),dtype=np.uint8);image[:,:,0]=255;image[:,:,1]=128
        expected=cv2.cvtColor(cv2.resize(image,(128,128),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(rgb_image(image),expected)
        tensor=rgb_tensor(expected)
        self.assertEqual(tuple(tensor.shape),(3,128,128));self.assertEqual(tensor.dtype,torch.float32)
        self.assertTrue(torch.all(tensor[0]==0));self.assertTrue(torch.all(tensor[2]==1))

    def test_component_plan_excludes_oof_from_early_stopping_and_refit(self):
        with tempfile.TemporaryDirectory() as directory:
            _,fit=synthetic_rgb(directory);folds=component_plan(fit)
        visited=[]
        for fold in folds:
            groups={role:set(fit.iloc[fold[role]].component_id) for role in ('fit','early_stop','refit','oof_calibration')}
            self.assertFalse(groups['fit']&groups['early_stop'])
            self.assertFalse(groups['oof_calibration']&groups['refit'])
            self.assertEqual(groups['refit'],groups['fit']|groups['early_stop'])
            visited.extend(fold['oof_calibration'])
        self.assertEqual(sorted(visited),list(range(48)))

    def test_training_only_weights_and_threshold(self):
        np.testing.assert_allclose(class_weights([0,0,0,1]).numpy(),[2/3,2])
        threshold,curve=calibrate_threshold([0,0,1,1],[.1,.2,.7,.9])
        self.assertEqual(float(curve.acer_pct.min()),0.)
        self.assertTrue(.2<threshold<=.7)
        with self.assertRaises(ValueError):class_weights([0,0])

    def test_epoch_checkpoint_recovery_is_exact_and_completed_stage_skips(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            path,fit=synthetic_rgb(directory,n=16);labels=(fit.label=='replay').to_numpy(dtype=int)
            settings=dict(TRAINING_DEFAULTS,maximum_epochs=3,batch_size=4,patience=8)
            a,full=train_job(path,labels,np.arange(12),np.arange(12,16),Path(directory)/'full',42,torch.device('cpu'),settings,'fixture')
            def interrupt(folder,epoch):
                if epoch==1:raise RuntimeError('synthetic interruption')
            with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):
                train_job(path,labels,np.arange(12),np.arange(12,16),Path(directory)/'resume',42,torch.device('cpu'),settings,'fixture',on_epoch=interrupt)
            b,resumed=train_job(path,labels,np.arange(12),np.arange(12,16),Path(directory)/'resume',42,torch.device('cpu'),settings,'fixture')
            for key in a.state_dict():self.assertTrue(torch.equal(a.state_dict()[key],b.state_dict()[key]),key)
            for first,second in zip(full['history'],resumed['history']):
                self.assertEqual(first['training_loss'],second['training_loss'])
                self.assertEqual(first['inner_validation_loss'],second['inner_validation_loss'])
            self.assertEqual(full['best_epoch'],resumed['best_epoch'])
            with patch('src.cnn_training.run_epoch',side_effect=AssertionError('repeated completed epoch')):
                train_job(path,labels,np.arange(12),np.arange(12,16),Path(directory)/'resume',42,torch.device('cpu'),settings,'fixture')
            self.assertIsNone(read_training_state(Path(directory)/'resume','wrong-context'))

    def test_nested_protocol_trains_only_supplied_normal_rows(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            path,fit=synthetic_rgb(directory)
            settings=dict(TRAINING_DEFAULTS,maximum_epochs=1,batch_size=16,patience=1)
            model,selection=train_protocol(path,fit,Path(directory)/'training',42,torch.device('cpu'),settings,'fixture')
            self.assertEqual(selection['final_epochs'],1)
            oof=pd.read_csv(Path(directory)/'training/training_oof_predictions.csv')
            self.assertEqual(len(oof),48);self.assertFalse(oof.replay_probability.isna().any())
            calibration=json.loads((Path(directory)/'training/decision_calibration.json').read_text())
            self.assertFalse(calibration['development_used'])
            self.assertEqual(len(list((Path(directory)/'training').glob('*/training_state.json'))),7)
            self.assertEqual(sum(p.numel() for p in model.parameters()),15114)


class CNNImageFixtureTests(unittest.TestCase):
    setUp=fixtures.ScalingImageFixtureTests.setUp
    tearDown=fixtures.ScalingImageFixtureTests.tearDown

    def make_cache(self):
        cache=self.base/'cnn_cache'
        prepare_cache(cache,self.train,self.full_sources,self.base_sources,self.raw,'fixture',expected_rows=16)
        return cache

    def test_prepared_rgb_and_exact_phase3_features_quality_and_cache(self):
        cache=self.make_cache()
        for name,phase3 in (('D0','F0'),('D1','F1')):
            prior=self.base/phase3
            feature_cache(prior,phase3,self.train,self.full_sources,self.base_sources,self.raw,phase3,expected_rows=16)
            np.testing.assert_array_equal(np.load(cache/f'{name}_features.npy'),np.load(prior/'features.npy'))
            self.assertEqual(read_quality(cache).to_dict('records'),read_quality(prior).to_dict('records'))
        expected=np.stack([rgb_image(image) for row,image in training_images(self.train,self.full_sources,self.base_sources,self.raw) if row['condition']=='normal_light'])
        np.testing.assert_array_equal(np.load(cache/'rgb.npy'),expected)
        with patch('src.cnn_runtime.training_images',side_effect=AssertionError('repeated cache preparation')):
            prepare_cache(cache,self.train,self.full_sources,self.base_sources,self.raw,'fixture',expected_rows=16)
        (cache/'rgb.npy').write_bytes(b'corrupt')
        self.assertFalse(verified_cache(cache,'fixture'))

    def test_original_retake_predictions_and_common_cpu_benchmark(self):
        cache=self.make_cache();fit=pd.read_csv(cache/'fit_rows.csv')
        b,s=calibrate_cached(read_quality(cache))
        model=FeatureClassifier('F0',brightness_threshold=b,sharpness_threshold=s).fit(np.load(cache/'D0_features.npy'),(fit.label=='replay').to_numpy(dtype=int))
        validation=absolute_trials(self.frozen,'holdout')
        from src.evaluate import evaluate_paired
        expected,_=evaluate_paired(model,validation,brightness_threshold=b,sharpness_threshold=s)
        wrapper=CPUClassifier('D0',model,b,s)
        actual=benchmark(wrapper,validation,self.base/'benchmark',warmup=3)
        columns=['subject_id','condition','trial_id','baseline_pred','retake_pred','retake_triggered','retake_reasons','baseline_score','retake_score']
        self.assertEqual(expected[columns].to_dict('records'),actual[columns].to_dict('records'))
        timing=pd.read_csv(self.base/'benchmark/latency_summary.csv')
        self.assertEqual(set(timing.device),{'cpu'});self.assertEqual(set(timing.threads),{2})
        self.assertEqual(set(timing.warmup_per_method),{3});self.assertEqual(set(timing.batch_size),{1})
        self.assertTrue((self.base/'benchmark/det_curves.csv').is_file())

    def test_cnn_cpu_batch_one_inference_and_unchanged_retake_flags(self):
        cache=self.make_cache();b,s=calibrate_cached(read_quality(cache));validation=absolute_trials(self.frozen,'holdout')
        model=CompactPAD().eval();calls=[]
        handle=model.register_forward_pre_hook(lambda module,args:calls.append((args[0].device.type,tuple(args[0].shape))))
        wrapper=CPUClassifier('D2_seed42',model,b,s,.5)
        trials=benchmark(wrapper,validation,self.base/'cnn_benchmark',warmup=2);handle.remove()
        self.assertTrue(all(device=='cpu' and shape==(1,3,128,128) for device,shape in calls))
        from src.features import compute_quality_metrics,detect_and_normalize_face,needs_retake
        expected=[]
        for row in validation.itertuples():
            gray,_,_=detect_and_normalize_face(cv2.imread(row.initial_path),pre_cropped=True)
            expected.append(needs_retake(compute_quality_metrics(gray),b,s)[0])
        self.assertEqual(trials.retake_triggered.tolist(),expected)

    def test_verified_phase3_reuse_then_changed_manifest_fallback(self):
        cache=self.make_cache();fit=pd.read_csv(cache/'fit_rows.csv');validation=absolute_trials(self.frozen,'holdout')
        run=self.base/'phase3';folder=run/'F0';folder.mkdir(parents=True)
        (run/'manifests').mkdir()
        for filename in ('B2_training_sources.csv','frozen_validation_sources.csv'):
            shutil.copyfile(ROOT/'phase2/manifests'/filename,run/'manifests'/filename)
        for filename in ('features.py','model.py','feature_comparison.py','prepare_lcc_fasd.py','scaling_runtime.py','feature_runtime.py'):
            target=run/'source/src'/filename;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/'src'/filename,target)
        (run/'run_context.json').write_text(json.dumps(dict(context='fixture',versions=versions())))
        hashes=validation.copy()
        for column in ('initial_path','retake_path'):hashes[column+'_sha256']=hashes[column].map(lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest())
        hashes.to_csv(run/'frozen_validation_image_hashes.csv',index=False)
        folds,_=cv_membership(fit,'B');folds.to_csv(folder/'inner_cv_membership.csv',index=False)
        shutil.copyfile(cache/'training_pair_sources.csv',folder/'training_pair_sources.csv')
        b,s=calibrate_cached(read_quality(cache));(folder/'calibration.json').write_text(json.dumps(dict(brightness=b,sharpness=s)))
        model=FeatureClassifier('F0',brightness_threshold=b,sharpness_threshold=s).fit(np.load(cache/'D0_features.npy'),(fit.label=='replay').to_numpy(dtype=int))
        model.save(str(folder/'replay_svm.joblib'))
        for name in ('metrics_summary.csv','trial_decisions.csv','confusion_matrices.csv','configuration.json','resources.json'):(folder/name).write_text('{}')
        pd.DataFrame([dict(synthetic=True)]).to_csv(folder/'metrics_detailed.csv',index=False)
        save_checkpoint(folder,'fixture','features','F0')
        loaded,report=verify_reference(run,'D0',cache,validation,ROOT)
        self.assertIsNotNone(loaded);self.assertTrue(report['reused'])
        with (run/'manifests/B2_training_sources.csv').open('a') as stream:stream.write('\n')
        loaded,report=verify_reference(run,'D0',cache,validation,ROOT)
        self.assertIsNone(loaded);self.assertIn('manifest',report['reasons'][0])

    def test_complete_cnn_worker_synthetic_training_to_cpu_metrics(self):
        cache=self.make_cache()
        _,fit=synthetic_rgb(cache,n=48);fit.to_csv(cache/'fit_rows.csv',index=False)
        out=self.base/'worker';out.mkdir()
        config=dict(name='D2_seed42',seed=42,context='synthetic-worker',output_dir=str(out),data_cache=str(cache),
            frozen_pairs=str(self.frozen),settings=dict(TRAINING_DEFAULTS,maximum_epochs=1,patience=1,batch_size=16,export_every_epochs=100),
            allow_cuda=False,run_dir=str(out),zip_path=str(self.base/'worker_results.zip'),warmup=2,
            project=str(ROOT),phase3_dir=None,final_evaluation=False)
        path=out/'configuration.json';path.write_text(json.dumps(config))
        with contextlib.redirect_stdout(io.StringIO()):resources=run_worker(path,expected_counts=(48,18))
        self.assertEqual(resources['benchmark_device'],'cpu');self.assertEqual(resources['trainable_parameters'],15114)
        self.assertEqual(resources['training_samples'],48);self.assertIsNone(resources['gpu_peak_training_memory'])
        payload=torch.load(out/'cnn_final.pt',map_location='cpu',weights_only=True)
        self.assertEqual(payload['selection']['final_epochs'],1)
        self.assertTrue((out/'training/epoch_history.csv').is_file())
        self.assertEqual(len(pd.read_csv(out/'trial_decisions.csv')),18)

    def test_controller_recovery_preserves_incomplete_cnn_and_completed_references(self):
        cache=self.make_cache();validation=absolute_trials(self.frozen,'holdout')
        trials=validation[['subject_id','condition','trial_id','component_id']].copy()
        trials['ground_truth']=validation.label.to_numpy();trials['baseline_pred']='live';trials['retake_pred']='live'
        trials['retake_triggered']=True;trials['baseline_time_ms']=1.;trials['retake_time_ms']=2.
        metrics=detailed_metrics(trials);calls=[];fail=[True]
        def fake_worker(command,**kwargs):
            config=json.loads(Path(command[-1]).read_text());name=config['name'];calls.append(name);out=Path(config['output_dir'])
            if name=='D2_seed42' and fail[0]:
                fail[0]=False;(out/'epoch_recovery_marker.json').write_text('{}');raise subprocess.CalledProcessError(1,command)
            if name=='D2_seed42':self.assertTrue((out/'epoch_recovery_marker.json').exists())
            (out/('cnn_final.pt' if name.startswith('D2') else 'replay_svm.joblib')).write_bytes(b'SYNTHETIC MODEL DOUBLE')
            metrics.to_csv(out/'metrics_detailed.csv',index=False);trials.to_csv(out/'trial_decisions.csv',index=False)
            (out/'calibration.json').write_text('{}');(out/'reference_provenance.json').write_text(json.dumps(dict(reused=False)))
            (out/'resources.json').write_text(json.dumps(dict(name=name,memory=dict(peak_rss_bytes=1),model_size_bytes=1,
                training_duration_seconds=0.,gpu_peak_training_memory=None)))
            pd.DataFrame([dict(condition='overall',method=m,scope='complete_ms',mean_ms=1.) for m in ('Baseline (No Retake)','One Optional Retake')]).to_csv(out/'latency_summary.csv',index=False)
            pd.DataFrame([dict(condition='overall',method='One Optional Retake',auc=.5)]).to_csv(out/'auc.csv',index=False)
        workspace=self.base/'controller';output=self.base/'results.zip';hashes={'main.py':hashlib.sha256((ROOT/'main.py').read_bytes()).hexdigest()}
        with patch('src.cnn_runtime.validate_frozen_protocol',return_value=(self.sources,{})),patch('src.cnn_runtime.verify_pool'), \
             patch('src.cnn_runtime.frozen_pairs',return_value=self.frozen),patch('src.cnn_runtime.prepare_cache',return_value=cache), \
             patch('src.cnn_runtime.subprocess.run',side_effect=fake_worker),patch('src.cnn_runtime.aggregate'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):run_cnn(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output,allow_cuda=False)
            run=run_cnn(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output,allow_cuda=False)
            again=run_cnn(self.raw,ROOT,workspace,self.base/'cache',None,hashes,output,allow_cuda=False)
        self.assertEqual(run,again);self.assertEqual(calls,['D0','D1','D2_seed42','D2_seed42'])
        self.assertTrue(all(complete(run/name,json.loads((run/'run_context.json').read_text())['context'],name) for name in ('D0','D1','D2_seed42')))
        aggregate(run)
        self.assertTrue((run/'paired_prediction_comparison.csv').is_file())
        self.assertTrue((run/'paired_component_uncertainty_vs_D1.csv').is_file())


class CNNExportNotebookTests(unittest.TestCase):
    def test_export_checksum_integrity_excludes_images_and_data_arrays(self):
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory);run=root/'run';run.mkdir()
            for name in ('raw.jpg','raw.png','rgb.npy','features.npy'):(run/name).write_bytes(b'EXCLUDE')
            (run/'metrics.csv').write_text('synthetic\n1\n');(run/'cnn_final.pt').write_bytes(b'SMALL SYNTHETIC MODEL')
            output=publish(run,root/'results.zip')
            with zipfile.ZipFile(output) as archive:
                self.assertNotIn('raw.jpg',archive.namelist());self.assertNotIn('rgb.npy',archive.namelist())
                self.assertIn('cnn_final.pt',archive.namelist())
                hashes=json.loads(archive.read('artifact_sha256.json'))
                for name,digest in hashes.items():self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(),digest)

    def test_completed_checksum_tampering_restarts(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name in ('trial_decisions.csv','metrics_detailed.csv','resources.json','calibration.json','configuration.json','cnn_final.pt'):(folder/name).write_text('fixture')
            mark_complete(folder,'context','D2_seed42');self.assertTrue(complete(folder,'context','D2_seed42'))
            (folder/'cnn_final.pt').write_text('changed');self.assertFalse(complete(folder,'context','D2_seed42'))

    def test_all_previous_files_preserved(self):
        freeze=json.loads((ROOT/'phase4/PREEXISTING_FREEZE_SHA256.json').read_text())
        self.assertEqual(len(freeze),114)
        for name,digest in freeze.items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)

    def test_notebook_schema_bundle_defaults_and_no_evaluation(self):
        import nbformat
        notebook=json.loads((ROOT/'IPA_Kaggle_CNN_Comparison.ipynb').read_text(encoding='utf-8'))
        nbformat.validate(nbformat.from_dict(notebook));code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
        for source in code:compile(source,'cnn_cell','exec')
        config={};exec(code[0],config)
        self.assertEqual(config['CPU_THREADS'],2);self.assertFalse(config['FINAL_EVALUATION']);self.assertIsNone(config['CNN_SEEDS'])
        tree=ast.parse(code[2]);scope={};exec(compile(ast.Module(body=tree.body[:2],type_ignores=[]),'bundle','exec'),scope)
        payload=json.loads(gzip.decompress(base64.b64decode(scope['BUNDLE_GZIP_BASE64'])))
        for name,source in payload.items():
            self.assertEqual(source.encode(),(ROOT/name).read_bytes(),name)
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),scope['SOURCE_HASHES'][name])
        self.assertNotIn('protocols/lcc_fasd_authorization.json',payload)

    def test_complete_notebook_synthetic_run_all(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);(base/'raw').mkdir()
            script=f'''
import json
from pathlib import Path
notebook=json.loads(Path({str(ROOT/'IPA_Kaggle_CNN_Comparison.ipynb')!r}).read_text(encoding='utf-8'))
code=[''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
scope={{}};exec(code[0],scope);base=Path({str(base)!r})
scope.update(DATASET_ROOT=base/'raw',WORKSPACE=base/'work',CACHE_DIR=base/'cache',RESULTS_ZIP=base/'results.zip',ALLOW_CUDA=False,CNN_SEEDS=[42])
calls=[]
def dispatch(root,project,workspace,cache,prior,hashes,zip_path,**kwargs):
    import pandas as pd
    from src.cnn_runtime import publish
    assert kwargs['allow_cuda'] is False and kwargs['seeds']==[42]
    run=workspace/'fixture';run.mkdir()
    for filename in ('cnn_metrics_comparison.csv','cnn_resources_comparison.csv'):
        pd.DataFrame([dict(synthetic_fixture_only=True)]).to_csv(run/filename,index=False)
    (run/'EXPERIMENT_REPORT.md').write_text('Synthetic fixture; no real training')
    publish(run,zip_path);calls.append(True);return run
for index,source in enumerate(code[1:],1):
    if index==3:scope['run_cnn']=dispatch
    exec(compile(source,f'cell_{{index}}','exec'),scope)
assert calls==[True] and scope['RESULTS_ZIP'].is_file()
'''
            result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,encoding='utf-8',errors='replace',timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
