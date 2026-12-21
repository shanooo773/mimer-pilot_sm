"""A/B protocol tests. Test doubles replace every classifier fitting call."""
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import contextlib
import io
import zipfile

import cv2
import numpy as np
import pandas as pd

from src.evaluate import subject_disjoint_split
from src.kaggle_baseline import export_compact
from src.paired_baseline import (cv_membership, detailed_metrics, make_partition,
    run_paired_baselines, run_worker, validate_frozen_protocol, peak_memory)

ROOT = Path(__file__).resolve().parents[1]


class ProtocolMetadataTests(unittest.TestCase):
    def setUp(self):
        self.sources = pd.read_csv(ROOT / "protocols/lcc_baseline_v1_sources.csv")
        records = []
        for (subject, cls), sources in self.sources.groupby(["subject_id", "label"], sort=True):
            for condition in ("normal_light", "dim_light", "mild_blur"):
                for trial in range(1, len(sources)//2+1):
                    records.append(dict(subject_id=subject, label="live" if cls=="real" else "replay",
                        condition=condition, trial_id=trial, initial_path=f"{subject}/{condition}_{cls}_{trial}_initial.jpg",
                        retake_path=f"{subject}/{condition}_{cls}_{trial}_retake.jpg"))
        self.manifest = pd.DataFrame(records)

    def test_approved_partitions_preserve_same_1370_sources(self):
        self.assertEqual(len(self.sources), 1370)
        self.assertEqual(self.sources.pixels_sha256.nunique(), 1370)
        for experiment, expected in (("A", (1182,873)), ("B", (1200,855))):
            frame = make_partition(self.manifest, self.sources, experiment, ROOT / "kaggle_runs/test_scratch")
            self.assertEqual(tuple(int((frame.partition==r).sum()) for r in ("training","holdout")), expected)
        linked = self.sources[self.sources.subject_id.isin(["fixture_A","fixture_B"])]
        self.assertEqual(linked.component_id.nunique(), 1)
        self.assertEqual(set(linked.corrected_partition), {"training"})
        self.assertEqual(set(linked.historical_partition), {"training","holdout"})

    def test_inner_component_groups_never_separate_039_057(self):
        frame = make_partition(self.manifest, self.sources, "B", ROOT / "kaggle_runs/test_scratch")
        fit = frame[frame.partition=="training"]
        memberships, groups = cv_membership(fit, "B")
        self.assertEqual(len(set(groups)), 78)
        for fold, part in memberships.groupby("fold"):
            a = part[part.role=="fit"]
            b = part[part.role=="validation"]
            self.assertFalse(set(a.component_id)&set(b.component_id))
            self.assertEqual(part[part.subject_id.isin(["fixture_A","fixture_B"])].role.nunique(),1)

    def test_historical_cv_keeps_original_filename_groups(self):
        frame = make_partition(self.manifest, self.sources, "A", ROOT / "kaggle_runs/test_scratch")
        fit = frame[frame.partition=="training"]
        memberships, groups = cv_membership(fit, "A")
        self.assertEqual(groups.tolist(),fit.subject_id.tolist())
        self.assertEqual(len(set(groups)),78)

    def test_selection_checksum_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for path in (ROOT / "protocols").glob("lcc_baseline_v1*"):
                (directory / path.name).write_bytes(path.read_bytes())
            path=directory / "lcc_baseline_v1_sources.csv"
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"checksum"):
                validate_frozen_protocol(None,directory)

    def test_os_memory_measurement_is_positive(self):
        memory=peak_memory()
        self.assertGreater(memory["rss_bytes"],0)
        self.assertGreaterEqual(memory["peak_rss_bytes"],memory["rss_bytes"])

    def test_six_worker_orchestration_prepares_once_and_cleans_scratch(self):
        # Only metadata, empty source-file stubs and synthetic worker reports; no model fits.
        with tempfile.TemporaryDirectory(prefix='ipa_orchestration_fixture_') as directory:
            base=Path(directory)
            data=base/'input';run=base/'run';run.mkdir()
            sources=self.sources.copy()
            sources['sha256']=hashlib.sha256(b'').hexdigest()
            for name in sources.relative_path:
                path=data/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
            commands=[]
            def fake_worker(command,**kwargs):
                commands.append(command)
                config=json.loads(Path(command[-1]).read_text(encoding='utf-8'))
                self.assertNotIn('permission_confirmed',config)
                self.assertNotIn('permission_evidence',config)
                part=pd.read_csv(config['paired_partition_csv'])
                self.assertFalse(any('evaluation' in path for path in part.initial_path))
                self.assertEqual(len(part[part.partition=='holdout']),873 if config['experiment']=='A' else 855)
                out=Path(config['output_dir'])
                rows=[]
                for condition in ('normal_light','dim_light','mild_blur','overall'):
                    for method in ('Baseline (No Retake)','One Optional Retake'):
                        rows.append(dict(condition=condition,method=method,acer_pct=50.,balanced_accuracy_pct=50.))
                pd.DataFrame(rows).to_csv(out/'metrics_detailed.csv',index=False)
                for name in ('replay_svm.joblib','metrics_summary.csv','trial_decisions.csv','calibration.json','confusion_matrices.csv'):
                    (out/name).write_bytes(b'NONBIOMETRIC TEST DOUBLE ONLY')
                (out/'resources.json').write_text(json.dumps(dict(training_duration_seconds=0.,
                    model_size_bytes=0,memory=dict(peak_rss_bytes=1))),encoding='utf-8')
            with patch('src.paired_baseline.validate_frozen_protocol',return_value=(sources,{})), \
                 patch('src.prepare_lcc_fasd.prepare_lcc_fasd',return_value=self.manifest) as prepare, \
                 patch('src.paired_baseline.subprocess.run',side_effect=fake_worker),contextlib.redirect_stdout(io.StringIO()):
                run_paired_baselines(data,run,ROOT,None,dict(errors=[]),run_a=True,run_b=True)
            prepare.assert_called_once()
            self.assertEqual(len(commands),6)
            self.assertEqual(len(list(run.glob('experiment_*/*/completed.json'))),6)
            # The second invocation verifies checkpoints and does not prepare or dispatch workers.
            with patch('src.paired_baseline.validate_frozen_protocol',return_value=(sources,{})), \
                 patch('src.prepare_lcc_fasd.prepare_lcc_fasd') as prepare_again, \
                 patch('src.paired_baseline.subprocess.run') as workers_again,contextlib.redirect_stdout(io.StringIO()):
                run_paired_baselines(data,run,ROOT,None,dict(errors=[]),run_a=True,run_b=True)
            prepare_again.assert_not_called()
            workers_again.assert_not_called()
            self.assertFalse(list(run.glob('ipa_paired_*')))
            self.assertTrue((run/'experiments_comparison.csv').is_file())
            self.assertTrue((run/'resource_comparison_plot.png').is_file())
            self.assertEqual(len(pd.read_csv(run/'resources_comparison.csv')),6)
            self.assertIn('different samples',(run/'EXPERIMENT_REPORT.md').read_text())
            # A damaged configuration is not reused; a subsequent worker crash preserves the other five.
            (run/'experiment_B/image_all/replay_svm.joblib').write_bytes(b'corrupted test double')
            import subprocess
            with patch('src.paired_baseline.validate_frozen_protocol',return_value=(sources,{})), \
                 patch('src.prepare_lcc_fasd.prepare_lcc_fasd',return_value=self.manifest), \
                 patch('src.paired_baseline.subprocess.run',side_effect=subprocess.CalledProcessError(1,['fixture'])), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_paired_baselines(data,run,ROOT,None,dict(errors=[]),run_a=True,run_b=True)
            self.assertEqual(len(list(run.glob('experiment_*/*/completed.json'))),5)
            status=json.loads((run/'run_status.json').read_text())
            self.assertEqual(status['completed_count'],5)
            with patch('src.paired_baseline.validate_frozen_protocol',return_value=(sources,{})), \
                 patch('src.prepare_lcc_fasd.prepare_lcc_fasd',return_value=self.manifest), \
                 patch('src.paired_baseline.subprocess.run',side_effect=fake_worker),contextlib.redirect_stdout(io.StringIO()):
                run_paired_baselines(data,run,ROOT,None,dict(errors=[]),run_a=True,run_b=True)
            self.assertEqual(len(commands),7)
            self.assertEqual(len(list(run.glob('experiment_*/*/completed.json'))),6)
            self.assertFalse(list(run.glob('ipa_paired_*')))

    def test_worker_failure_still_removes_temporary_pairs(self):
        import subprocess
        with tempfile.TemporaryDirectory(prefix='ipa_failure_fixture_') as directory:
            base=Path(directory)
            data=base/'input';run=base/'run';run.mkdir()
            sources=self.sources.copy();sources['sha256']=hashlib.sha256(b'').hexdigest()
            for name in sources.relative_path:
                path=data/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
            with patch('src.paired_baseline.validate_frozen_protocol',return_value=(sources,{})), \
                 patch('src.prepare_lcc_fasd.prepare_lcc_fasd',return_value=self.manifest), \
                 patch('src.paired_baseline.subprocess.run',side_effect=subprocess.CalledProcessError(1,['fixture'])), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_paired_baselines(data,run,ROOT,None,dict(errors=[]),run_a=True)
            self.assertFalse(list(run.glob('ipa_paired_*')))


class MetricTests(unittest.TestCase):
    def test_confusion_rates_and_retake_denominators(self):
        frame=pd.DataFrame(dict(condition=["normal_light"]*4, ground_truth=["live","live","replay","replay"],
            baseline_pred=["live","replay","live","replay"],retake_pred=["live","live","replay","replay"],
            retake_triggered=[False,True,True,False],baseline_time_ms=[1,2,3,4],retake_time_ms=[2,3,4,5]))
        metrics=detailed_metrics(frame)
        before,after=metrics.iloc[0],metrics.iloc[1]
        self.assertEqual(before.acer_pct,50)
        self.assertEqual(before.balanced_accuracy_pct,50)
        self.assertEqual(before.retake_rate_pct,0)
        self.assertEqual(after.acer_pct,0)
        self.assertEqual(after.balanced_accuracy_pct,100)
        self.assertEqual(after.retake_rate_pct,50)
        self.assertEqual(after.live_retry_rate_pct,50)
        self.assertEqual(after.spoof_retake_rate_pct,50)
        self.assertEqual(after.tn_live_correct,2)
        self.assertEqual(after.tp_spoof_rejected,2)

    def test_ipa_zip_excludes_paired_images(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            (run/'metrics.csv').write_text('test fixture',encoding='utf-8')
            scratch=run/'ipa_paired_fixture'
            scratch.mkdir()
            (scratch/'initial.jpg').write_bytes(b'not an actual image')
            (run/'confusion_matrices_plot.png').write_bytes(b'test plot fixture')
            with contextlib.redirect_stdout(io.StringIO()):
                archive=export_compact(run,archive_name='IPA_Results.zip')
            self.assertEqual(archive.name,'IPA_Results.zip')
            with zipfile.ZipFile(archive) as z:
                self.assertIn('metrics.csv',z.namelist())
                self.assertIn('confusion_matrices_plot.png',z.namelist())
                self.assertFalse(any(name.endswith('.jpg') for name in z.namelist()))
                self.assertFalse(any(name.endswith('.zip') for name in z.namelist()))


class WorkerParityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='ipa_worker_fixture_')
        self.base=Path(self.temp.name)
        self.paired=self.base/'paired'
        records=[]
        rng=np.random.default_rng(42)
        for number in range(1,11):
            for label in ('live','replay'):
                for condition in ('normal_light','dim_light','mild_blur'):
                    paths=[]
                    for role in ('initial','retake'):
                        path=self.paired/f'lcc_{number:03d}'/label/f'{condition}_01_{role}.png'
                        path.parent.mkdir(parents=True,exist_ok=True)
                        self.assertTrue(cv2.imwrite(str(path),rng.integers(0,256,(20,21,3),dtype=np.uint8)))
                        paths.append(path.relative_to(self.paired).as_posix())
                    records.append(dict(subject_id=f'lcc_{number:03d}',label=label,condition=condition,trial_id=1,
                                        initial_path=paths[0],retake_path=paths[1]))
        self.manifest=pd.DataFrame(records)
        self.manifest.to_csv(self.paired/'manifest.csv',index=False)
        a,b=subject_disjoint_split(self.manifest)
        train_ids=set(a.subject_id)
        self.frame=self.manifest.copy()
        self.frame['partition']=np.where(self.frame.subject_id.isin(train_ids),'training','holdout')
        self.frame['component_id']='component_'+self.frame.subject_id
        alias=sorted(train_ids)[:2]
        self.frame.loc[self.frame.subject_id.isin(alias),'component_id']='component_'+alias[0]
        for col in ('initial_path','retake_path'):
            self.frame[col]=self.frame[col].map(lambda p:str(self.paired/p))
        self.csv=self.base/'partition.csv'
        self.frame.to_csv(self.csv,index=False)

    def tearDown(self):
        self.temp.cleanup()

    def configuration(self,experiment,configuration='block_all'):
        out=self.base/f'{experiment}_{configuration}'
        out.mkdir()
        config=dict(experiment=experiment,configuration=configuration,paired_root=str(self.paired),
                    paired_partition_csv=str(self.csv),paired_partition_sha256=hashlib.sha256(self.csv.read_bytes()).hexdigest(),
                    output_dir=str(out),cpu_threads=1,
                    historical_metrics_csv=str(ROOT/'outputs/lcc_fasd/metrics_summary.csv'))
        path=self.base/f'{experiment}_{configuration}.json'
        path.write_text(json.dumps(config),encoding='utf-8')
        return path,out

    @staticmethod
    def fake_classifier(calls):
        class FakeClassifier:
            """No fitting is performed; predictions are deterministic test doubles."""
            def __init__(self,**kwargs):
                self.c_value=1.0
            def fit(self,X,y):
                calls.append((X.copy(),y.copy(),None))
                return self
            def fit_cv(self,X,y,groups):
                calls.append((X.copy(),y.copy(),np.asarray(groups).copy()))
                self.c_value=.005
                return self
            def save(self,path):
                Path(path).write_bytes(b'TEST DOUBLE: NOT A TRAINED MODEL')
            def predict_image(self,image):
                return dict(decision='live',score=-1.0,time_ms=1.0,quality=dict(brightness=100.,sharpness=100.))
            def predict_with_optional_retake(self,image,**kwargs):
                return dict(decision='live',score=-1.0,time_ms=2.0,retake_triggered=True,retake_reasons=['fixture'])
        return FakeClassifier

    def test_a_training_inputs_and_predictions_match_original_main(self):
        original=importlib.import_module('main')
        calls=[]
        fake=self.fake_classifier(calls)
        historical_out=self.base/'original_main'
        calibration=[]
        def calibrate(frame,**kwargs):
            calibration.append(set(frame.subject_id))
            return 80.,90.
        with patch.object(original,'ReplayClassifier',fake),patch.object(original,'calibrate_quality_thresholds',side_effect=calibrate), \
             patch.object(original,'plot_comparison'),patch('sys.argv',['main.py','--data-dir',str(self.paired),
                '--output-dir',str(historical_out),'--pre-cropped','--tune-c']),contextlib.redirect_stdout(io.StringIO()):
            original.main()
        config,out=self.configuration('A')
        with patch('src.model.ReplayClassifier',fake),patch('src.evaluate.calibrate_quality_thresholds',side_effect=calibrate), \
             patch('src.evaluate.plot_comparison'),patch('src.paired_baseline.plot_confusions'):
            run_worker(config)
        self.assertEqual(len(calls),2)
        for a,b in zip(calls[0],calls[1]):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(calibration[0],calibration[1])
        self.assertFalse(calibration[1]&set(self.frame.loc[self.frame.partition=='holdout','subject_id']))
        old=pd.read_csv(historical_out/'trial_decisions.csv')
        new=pd.read_csv(out/'trial_decisions.csv')
        pd.testing.assert_frame_equal(old,new)
        self.assertTrue((out/'historical_comparison.csv').is_file())
        resource=json.loads((out/'resources.json').read_text())
        self.assertGreaterEqual(resource['training_duration_seconds'],0)
        self.assertGreater(resource['memory']['peak_rss_bytes'],0)
        self.assertEqual(resource['model_size_bytes'],(out/'replay_svm.joblib').stat().st_size)

    def test_b_passes_component_ids_and_calibrates_only_training(self):
        calls=[]
        config,out=self.configuration('B')
        subjects=[]
        def calibrate(frame,**kwargs):
            subjects.extend(frame.subject_id.unique())
            return 80.,90.
        with patch('src.model.ReplayClassifier',self.fake_classifier(calls)), \
             patch('src.evaluate.calibrate_quality_thresholds',side_effect=calibrate), \
             patch('src.evaluate.plot_comparison'),patch('src.paired_baseline.plot_confusions'):
            run_worker(config)
        train=self.frame[self.frame.partition=='training']
        np.testing.assert_array_equal(calls[0][2],train.component_id.to_numpy())
        self.assertEqual(set(subjects),set(train.subject_id))
        self.assertFalse((out/'historical_comparison.csv').exists())
        membership=pd.read_csv(out/'inner_cv_membership.csv')
        for _,fold in membership.groupby('fold'):
            self.assertFalse(set(fold.loc[fold.role=='fit','component_id'])&set(fold.loc[fold.role=='validation','component_id']))

    def test_fixed_c_configuration_does_not_call_cv(self):
        calls=[]
        config,out=self.configuration('B','image_all')
        with patch('src.model.ReplayClassifier',self.fake_classifier(calls)), \
             patch('src.evaluate.plot_comparison'),patch('src.paired_baseline.plot_confusions'):
            run_worker(config)
        self.assertIsNone(calls[0][2])
        self.assertTrue((out/'inner_cv_not_used.json').is_file())


if __name__=='__main__':
    unittest.main()
