"""Phase 4 orchestration, preserved data preparation, verified reuse and common CPU timing."""
from __future__ import annotations
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
import cv2
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits
from src.cnn_model import CompactPAD,architecture_spec,configure,rgb_image,rgb_tensor
from src.cnn_training import TRAINING_DEFAULTS,atomic_torch,train_protocol
from src.feature_comparison import FeatureClassifier,descriptor,C_GRID
from src.feature_runtime import training_images,roc_analysis,import_pool_receipt
from src.features import detect_and_normalize_face,compute_quality_metrics,needs_retake
from src.evaluate import evaluate_paired,plot_comparison
from src.model import LABEL_TO_INT,ReplayClassifier
from src.kaggle_baseline import new_run,write_json
from src.paired_baseline import cv_membership,detailed_metrics,peak_memory,plot_confusions,validate_frozen_protocol
from src.scaling_runtime import (absolute_trials,bootstrap_comparison,calibrate_cached,digest_value,
    finish_cache,frozen_pairs,read_quality,verified_cache,verify_pool,versions)
from src.training_runtime import ProgressMonitor,atomic_json,checkpoint_valid,file_digest

SUPPLIED_F1=dict(after_balanced_accuracy_pct=83.44,after_apcer_pct=17.54,after_bpcer_pct=15.57,
    before_acer_pct=29.87,after_acer_pct=16.56,approximate_complete_latency_ms=22.69,
    approximate_model_kb=52.43)
METHODS=("Baseline (No Retake)","One Optional Retake")


def environment():
    cpu=platform.processor()
    if Path('/proc/cpuinfo').is_file():
        cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),cpu)
    return dict(versions=versions(),torch=str(torch.__version__),cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        cpu=cpu,cpu_logical=psutil.cpu_count(),cpu_physical=psutil.cpu_count(logical=False),
        platform=platform.platform(),cpu_threads=2)


def prepare_cache(folder,base_frame,selected,base,root,signature,expected_rows=1616):
    """One streaming pass; exact original SVM features and separately preserved RGB tensors."""
    folder=Path(folder)
    if verified_cache(folder,signature):return folder
    folder.mkdir(parents=True,exist_ok=True)
    rgb=np.lib.format.open_memmap(folder/'rgb.npy',mode='w+',dtype=np.uint8,shape=(expected_rows,128,128,3))
    arrays={name:np.lib.format.open_memmap(folder/f'{name}_features.npy',mode='w+',dtype=np.float64,
        shape=(expected_rows,531 if name=='D0' else 1593)) for name in ('D0','D1')}
    fit,quality,pairs=[],[],[]
    for number,(row,image) in enumerate(training_images(base_frame,selected,base,root),1):
        gray,_,_=detect_and_normalize_face(image,pre_cropped=True)
        quality.append(dict(condition=row['condition'],**compute_quality_metrics(gray)))
        if row['condition']=='normal_light':
            index=len(fit)
            if index>=expected_rows:raise ValueError('Too many normal training rows')
            rgb[index]=rgb_image(image)
            for name in arrays:arrays[name][index]=descriptor(image,'F0' if name=='D0' else 'F1',gray)
            fit.append(dict(row))
        pairs.append({k:v for k,v in row.items() if not k.endswith('_path') or 'source' in k})
        if number%200==0:print(f'Prepared {number} B2 trials; {len(fit)} normal rows',flush=True)
    if len(fit)!=expected_rows:raise ValueError('Frozen normal training count differs')
    rgb.flush()
    for array in arrays.values():array.flush()
    del rgb,arrays
    columns=['subject_id','label','condition','trial_id','component_id','initial_source_path','retake_source_path']
    pd.DataFrame(fit)[columns].to_csv(folder/'fit_rows.csv',index=False)
    pd.DataFrame(pairs).to_csv(folder/'training_pair_sources.csv',index=False)
    write_json(folder/'quality.json',quality)
    finish_cache(folder,signature)
    return folder


class CPUClassifier:
    """Same quality policy and timing boundaries for every classifier, batch size one."""
    def __init__(self,name,model,brightness,sharpness,threshold=None):
        self.name,self.model=name,model
        self.brightness_threshold,self.sharpness_threshold=brightness,sharpness
        self.threshold=threshold;self.timings=[]
        if name.startswith('D2'):self.model.to('cpu').eval()

    def classify(self,image,gray):
        started=time.perf_counter()
        vector=rgb_tensor(rgb_image(image)).unsqueeze(0) if self.name.startswith('D2') else descriptor(image,'F0' if self.name=='D0' else 'F1',gray)
        prepare_ms=1000*(time.perf_counter()-started)
        started=time.perf_counter()
        if self.name.startswith('D2'):
            with torch.inference_mode():score=float(self.model(vector).softmax(1)[0,1].item())
            decision='replay' if score>=self.threshold else 'live'
        else:decision,score,_=self.model.predict_features(vector)
        infer_ms=1000*(time.perf_counter()-started)
        return decision,score,prepare_ms,infer_ms

    def predict_image(self,image):
        start=time.perf_counter();gray,bbox,detected=detect_and_normalize_face(image,pre_cropped=True)
        quality=compute_quality_metrics(gray)
        decision,score,prep,infer=self.classify(image,gray)
        elapsed=1000*(time.perf_counter()-start)
        self.timings.append(dict(method=METHODS[0],score=score,preparation_ms=prep,inference_ms=infer,complete_ms=elapsed))
        return dict(decision=decision,score=score,quality=quality,bbox=bbox,cascade_detected=detected,time_ms=elapsed)

    def predict_with_optional_retake(self,initial_bgr,retake_bgr=None,brightness_threshold=None,sharpness_threshold=None):
        start=time.perf_counter();gray,bbox,detected=detect_and_normalize_face(initial_bgr,pre_cropped=True)
        quality=compute_quality_metrics(gray)
        b=self.brightness_threshold if brightness_threshold is None else brightness_threshold
        s=self.sharpness_threshold if sharpness_threshold is None else sharpness_threshold
        should,reasons=needs_retake(quality,b,s);triggered=bool(should and retake_bgr is not None)
        image=initial_bgr;final_quality=quality
        if triggered:
            image=retake_bgr;gray,bbox,detected=detect_and_normalize_face(image,pre_cropped=True)
            final_quality=compute_quality_metrics(gray)
        decision,score,prep,infer=self.classify(image,gray)
        elapsed=1000*(time.perf_counter()-start)
        self.timings.append(dict(method=METHODS[1],score=score,preparation_ms=prep,inference_ms=infer,complete_ms=elapsed))
        return dict(decision=decision,score=score,time_ms=elapsed,retake_triggered=triggered,
                    retake_reasons=reasons,initial_quality=quality,final_quality=final_quality,bbox=bbox,cascade_detected=detected)


def benchmark(model,validation,out,warmup=20):
    """All methods CPU, threads=2, no timed disk reads, warmup then same original trial loop."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    configure(42);cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        for index in range(warmup):
            row=validation.iloc[index%len(validation)]
            first,retake=cv2.imread(row.initial_path),cv2.imread(row.retake_path)
            if first is None or retake is None:raise ValueError('Warmup image unreadable')
            model.predict_image(first);model.predict_with_optional_retake(first,retake)
        model.timings.clear()
        trials,summary=evaluate_paired(model,validation,brightness_threshold=model.brightness_threshold,
                                       sharpness_threshold=model.sharpness_threshold)
    if len(trials)!=len(validation) or len(model.timings)!=2*len(validation):raise ValueError('Evaluation trial count differs')
    trials['component_id']=validation.component_id.to_numpy()
    trials['baseline_score_full_precision']=[r['score'] for r in model.timings[::2]]
    trials['retake_score_full_precision']=[r['score'] for r in model.timings[1::2]]
    trials.to_csv(out/'trial_decisions.csv',index=False);summary.to_csv(out/'metrics_summary.csv',index=False)
    metrics=detailed_metrics(trials);metrics.to_csv(out/'metrics_detailed.csv',index=False)
    metrics[['condition','method','tn_live_correct','fp_live_rejected','fn_spoof_accepted','tp_spoof_rejected']].to_csv(out/'confusion_matrices.csv',index=False)
    plot_confusions(metrics,out/'confusion_matrices_plot.png');plot_comparison(summary,str(out/'comparison_plot.png'))
    timing=pd.DataFrame(model.timings);timing['condition']=np.repeat(validation.condition.to_numpy(),2)
    timing.to_csv(out/'latency_trials.csv',index=False)
    rows=[]
    for condition in ('normal_light','dim_light','mild_blur','overall'):
        part=timing if condition=='overall' else timing[timing.condition==condition]
        for method,group in part.groupby('method',sort=False):
            for scope in ('preparation_ms','inference_ms','complete_ms'):
                rows.append(dict(condition=condition,method=method,scope=scope,mean_ms=group[scope].mean(),
                    median_ms=group[scope].median(),p95_ms=group[scope].quantile(.95),warmup_per_method=warmup,batch_size=1,device='cpu',threads=2))
    pd.DataFrame(rows).to_csv(out/'latency_summary.csv',index=False)
    roc_analysis(trials,out);det_plot(out)
    return trials


def det_plot(out):
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    out=Path(out);curve=pd.read_csv(out/'roc_tradeoffs.csv')
    curve['normal_deviate_bpcer']=norm.ppf(np.clip(curve.bpcer_pct/100,1e-5,1-1e-5))
    curve['normal_deviate_apcer']=norm.ppf(np.clip(curve.apcer_pct/100,1e-5,1-1e-5))
    curve.to_csv(out/'det_curves.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,5))
    for method,part in curve[curve.condition=='overall'].groupby('method'):
        ax.plot(part.normal_deviate_bpcer,part.normal_deviate_apcer,label=method)
    rates=np.array([.001,.01,.05,.2,.5,.8,.95,.99,.999]);ticks=norm.ppf(rates)
    ax.set(xticks=ticks,yticks=ticks,xticklabels=[f'{x*100:g}' for x in rates],yticklabels=[f'{x*100:g}' for x in rates],
        xlabel='BPCER (%) — normal-deviate scale',ylabel='APCER (%) — normal-deviate scale',title='DET — descriptive validation analysis')
    ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'det_plot.png',dpi=125);plt.close(fig)


def verify_reference(phase3,name,cache,validation,project):
    """Only internally verified same-protocol Phase 3 artifacts qualify for model reuse."""
    report=dict(reused=False,reasons=[],saved_artifacts_available=bool(phase3))
    if not phase3:return None,report
    run=Path(phase3);configuration='F0' if name=='D0' else 'F1';folder=run/configuration
    try:
        old=json.loads((run/'run_context.json').read_text())
        if not checkpoint_valid(folder,old['context'],'features',configuration):raise ValueError('Incomplete or changed Phase 3 checkpoint')
        if old['versions']!=versions():raise ValueError('Phase 3 numerical library environment differs; use reproducible refit')
        for filename in ('B2_training_sources.csv','frozen_validation_sources.csv'):
            if file_digest(run/'manifests'/filename)!=file_digest(Path(project)/'phase2/manifests'/filename):
                raise ValueError('Frozen source manifest differs: '+filename)
        for filename in ('features.py','model.py','feature_comparison.py','prepare_lcc_fasd.py','scaling_runtime.py','feature_runtime.py'):
            if file_digest(run/'source/src'/filename)!=file_digest(Path(project)/'src'/filename):
                raise ValueError('Historical source differs: '+filename)
        for filename in ('training_pair_sources.csv',):
            if pd.read_csv(folder/filename).to_dict('records')!=pd.read_csv(Path(cache)/filename).to_dict('records'):
                raise ValueError('B2 training pairing differs')
        current=pd.read_csv(Path(cache)/'fit_rows.csv');folds,_=cv_membership(current,'B')
        if pd.read_csv(folder/'inner_cv_membership.csv').to_dict('records')!=folds.to_dict('records'):
            raise ValueError('Training-only CV memberships differ')
        b,s=calibrate_cached(read_quality(cache));calibration=json.loads((folder/'calibration.json').read_text())
        if (b,s)!=(calibration['brightness'],calibration['sharpness']):raise ValueError('Quality calibration differs')
        saved=pd.read_csv(run/'frozen_validation_image_hashes.csv')
        columns=['subject_id','label','condition','trial_id','component_id','initial_path_sha256','retake_path_sha256']
        current=validation.copy()
        for column in ('initial_path','retake_path'):current[column+'_sha256']=current[column].map(file_digest)
        if saved[columns].to_dict('records')!=current[columns].to_dict('records'):
            raise ValueError('Frozen validation image hashes or ordering differ')
        # User requested reuse of their own saved models; checksum-verified snapshot only.
        model=joblib.load(folder/'replay_svm.joblib')
        if not isinstance(model,FeatureClassifier) or model.configuration!=configuration or not model.pre_cropped:
            raise ValueError('Unexpected saved classifier type/protocol')
        report.update(reused=True,checkpoint=str(folder),model_sha256=file_digest(folder/'replay_svm.joblib'),
                      saved_metrics=pd.read_csv(folder/'metrics_detailed.csv').to_dict('records'))
        return model,report
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:
        report['reasons'].append(str(error));return None,report


def plot_training(folder):
    import matplotlib.pyplot as plt
    folder=Path(folder);histories=[]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for path in sorted(folder.glob('*/training_history.csv')):
        frame=pd.read_csv(path);frame.insert(0,'stage',path.parent.name);histories.append(frame)
        axes[0].plot(frame.epoch,frame.training_loss,label=path.parent.name)
        if frame.inner_validation_acer_pct.notna().any():axes[1].plot(frame.epoch,frame.inner_validation_acer_pct,label=path.parent.name)
    if histories:pd.concat(histories,ignore_index=True).to_csv(folder/'epoch_history.csv',index=False)
    axes[0].set(xlabel='Epoch',ylabel='Training weighted CE');axes[1].set(xlabel='Epoch',ylabel='Inner early-stop ACER @ p=.5 (%)')
    for ax in axes:ax.grid(alpha=.3);ax.legend(fontsize=6)
    fig.tight_layout();fig.savefig(folder/'training_curves_plot.png',dpi=125);plt.close(fig)


def run_worker(config_path,expected_counts=(1616,855)):
    config=json.loads(Path(config_path).read_text());name=config['name']
    if name not in ('D0','D1','D2_seed42','D2_seed43','D2_seed44') or config.get('final_evaluation',False):
        raise ValueError('Only internal Phase 4 configurations supported')
    configure(config.get('seed',42));cv2.setNumThreads(2)
    out=Path(config['output_dir']);cache=Path(config['data_cache']);started=time.perf_counter()
    fit=pd.read_csv(cache/'fit_rows.csv');validation=absolute_trials(config['frozen_pairs'],'holdout')
    if len(fit)!=expected_counts[0] or len(validation)!=expected_counts[1]:raise ValueError('B2 classifier / validation counts differ')
    if set(fit.component_id)&set(validation.component_id):raise ValueError('Development component entered training')
    brightness,sharpness=calibrate_cached(read_quality(cache))
    write_json(out/'calibration.json',dict(brightness=brightness,sharpness=sharpness,development_used=False))
    training_s=0.;parameters=None;gpu_memory=None;model_file=None
    if name.startswith('D2'):
        device=torch.device('cuda' if torch.cuda.is_available() and config.get('allow_cuda',True) else 'cpu')
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        def on_epoch(folder,epoch):
            if epoch%config['settings']['export_every_epochs']==0:publish(Path(config['run_dir']),config['zip_path'])
        with ProgressMonitor(name+' nested training',out/'execution_progress.csv'):
            model,selection=train_protocol(cache/'rgb.npy',fit,out/'training',config['seed'],device,
                config['settings'],config['context'],on_epoch=on_epoch)
        training_s=selection['training_duration_seconds']
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
        if parameters>=500000:raise ValueError('CNN parameter target exceeded')
        model_file=out/'cnn_final.pt'
        atomic_torch(model_file,dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
            architecture=architecture_spec(),selection=selection,brightness=brightness,sharpness=sharpness))
        if device.type=='cuda':
            gpu_memory=dict(max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
        model.to('cpu').eval()
        if torch.cuda.is_available():torch.cuda.empty_cache()
        predictor=CPUClassifier(name,model,brightness,sharpness,selection['threshold'])
        write_json(out/'model_selection.json',selection);plot_training(out/'training')
        provenance=dict(training_device=str(device),pretrained=False,augmentation=False,final_training_samples=len(fit))
    else:
        model,provenance=verify_reference(config.get('phase3_dir'),name,cache,validation,config['project'])
        if model is None:
            print(name,'verified saved model unavailable; exact Phase 3 refit',flush=True)
            X=np.load(cache/f'{name}_features.npy',mmap_mode='r',allow_pickle=False)
            y=fit.label.map(LABEL_TO_INT).to_numpy();folds,groups=cv_membership(fit,'B')
            folds.to_csv(out/'inner_cv_membership.csv',index=False)
            model=FeatureClassifier('F0' if name=='D0' else 'F1',brightness_threshold=brightness,sharpness_threshold=sharpness)
            begin=time.perf_counter()
            with threadpool_limits(2):model.fit_cv(X,y,groups,c_grid=C_GRID)
            training_s=time.perf_counter()-begin;del X,y,groups;gc.collect()
        model_file=out/'replay_svm.joblib';model.timings=[];model.save(str(model_file))
        predictor=CPUClassifier(name,model,brightness,sharpness)
    write_json(out/'reference_provenance.json',provenance)
    with ProgressMonitor(name+' common CPU benchmark',out/'execution_progress.csv'):
        trials=benchmark(predictor,validation,out,warmup=config.get('warmup',20))
    if provenance.get('reused'):
        saved=pd.read_csv(Path(provenance['checkpoint'])/'trial_decisions.csv')
        keys=['subject_id','condition','trial_id','ground_truth','component_id','baseline_pred','retake_pred','retake_triggered']
        write_json(out/'saved_prediction_comparison.json',dict(matches=saved[keys].to_dict('records')==trials[keys].to_dict('records'),
            note='Fresh common CPU benchmark replaces historical latency; reused classification predictions are checked'))
        shutil.copyfile(Path(provenance['checkpoint'])/'trial_decisions.csv',out/'saved_phase3_predictions.csv')
    resources=dict(name=name,training_duration_seconds=training_s,reused_model=provenance.get('reused',False),
        reused_historical_training_seconds=None if not provenance.get('reused') else json.loads((Path(provenance['checkpoint'])/'resources.json').read_text()).get('training_duration_seconds'),
        model_size_bytes=model_file.stat().st_size,trainable_parameters=parameters,
        gpu_peak_training_memory=gpu_memory,memory=peak_memory(),worker_elapsed_seconds=time.perf_counter()-started,
        training_samples=len(fit),training_components=fit.component_id.nunique(),validation_trials=len(validation),
        benchmark_device='cpu',benchmark_threads=2,benchmark_batch_size=1,warmup_per_method=config.get('warmup',20),
        timing_scope='perf_counter; batch one; 20 warmups/method by default; disk/camera/human delay excluded; no GPU inference timing used')
    write_json(out/'resources.json',resources)
    return resources


def complete(folder,context,name):
    try:
        folder=Path(folder);record=json.loads((folder/'completed.json').read_text())
        return record['context']==context and record['name']==name and bool(record['artifacts']) and all(
            (folder/path).resolve().is_relative_to(folder.resolve()) and file_digest(folder/path)==digest for path,digest in record['artifacts'].items())
    except (OSError,ValueError,KeyError,TypeError):return False


def mark_complete(folder,context,name):
    folder=Path(folder)
    required=['trial_decisions.csv','metrics_detailed.csv','resources.json','calibration.json','configuration.json']
    required+=['cnn_final.pt'] if name.startswith('D2') else ['replay_svm.joblib']
    if not all((folder/f).is_file() for f in required):raise ValueError('Incomplete Phase 4 worker')
    atomic_json(folder/'completed.json',dict(context=context,name=name,artifacts={p.relative_to(folder).as_posix():file_digest(p)
        for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='completed.json'}))


def publish(run,destination):
    """Atomic compact export includes small Torch states; excludes all dataset/cache arrays."""
    run=Path(run).resolve();destination=Path(destination).resolve()
    if destination.suffix!='.zip' or destination.is_relative_to(Path('/kaggle/input').resolve()):raise ValueError('Invalid results ZIP path')
    destination.parent.mkdir(parents=True,exist_ok=True)
    members=[p for p in sorted(run.rglob('*')) if p.is_file() and p.name!='artifact_sha256.json' and
        (p.suffix in {'.json','.csv','.txt','.md','.log','.joblib','.py','.pt'} or p.name.endswith('_plot.png'))]
    checksums={}
    temporary=destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for p in members:
                name=p.relative_to(run).as_posix();digest=hashlib.sha256()
                # Heartbeats may append logs while exporting. Hash the exact archived bytes.
                with p.open('rb') as source,archive.open(name,'w') as target:
                    for chunk in iter(lambda:source.read(1024*1024),b''):
                        target.write(chunk);digest.update(chunk)
                checksums[name]=digest.hexdigest()
            archive.writestr('artifact_sha256.json',json.dumps(checksums,indent=2).encode())
        atomic_json(run/'artifact_sha256.json',checksums)
        os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
    print('Intermediate results:',destination,flush=True)
    return destination


def aggregate(run):
    import matplotlib.pyplot as plt
    run=Path(run);context=json.loads((run/'run_context.json').read_text())['context']
    metrics=[];resources=[];latencies=[];aucs=[];predictions={}
    for folder in sorted(run.glob('D*')):
        if not folder.is_dir() or not complete(folder,context,folder.name):continue
        name=folder.name
        for collection,filename in ((metrics,'metrics_detailed.csv'),(latencies,'latency_summary.csv'),(aucs,'auc.csv')):
            frame=pd.read_csv(folder/filename);frame.insert(0,'configuration',name);collection.append(frame)
        resource=json.loads((folder/'resources.json').read_text())
        resource['peak_cpu_ram_bytes']=resource.pop('memory')['peak_rss_bytes']
        gpu=resource.pop('gpu_peak_training_memory',None) or {}
        resource.update(gpu_peak_allocated_bytes=gpu.get('max_allocated_bytes'),gpu_peak_reserved_bytes=gpu.get('max_reserved_bytes'))
        resources.append(resource);predictions[name]=pd.read_csv(folder/'trial_decisions.csv')
    if not metrics:return
    combined=pd.concat(metrics,ignore_index=True);combined.to_csv(run/'cnn_metrics_comparison.csv',index=False)
    resource_frame=pd.DataFrame(resources);resource_frame.to_csv(run/'cnn_resources_comparison.csv',index=False)
    latency=pd.concat(latencies,ignore_index=True);latency.to_csv(run/'cnn_latency_comparison.csv',index=False)
    pd.concat(aucs,ignore_index=True).to_csv(run/'cnn_auc_comparison.csv',index=False)
    if 'D1' in predictions:
        mapping={'B0':predictions['D1'],**{k:v for k,v in predictions.items() if k!='D1'}}
        intervals,differences=bootstrap_comparison(mapping)
        for frame,filename in ((intervals,'component_bootstrap.csv'),(differences,'paired_component_uncertainty_vs_D1.csv')):
            frame.replace({'B0':'D1'}).rename(columns={'level':'configuration'}).to_csv(run/filename,index=False)
        keys=['subject_id','condition','trial_id','ground_truth','component_id']
        paired=predictions['D1'][keys+['baseline_pred','retake_pred']].rename(columns={c:'D1_'+c for c in ('baseline_pred','retake_pred')})
        for name,frame in predictions.items():
            if name=='D1':continue
            if paired[keys].to_dict('records')!=frame[keys].to_dict('records'):raise ValueError('Paired comparison trial mismatch')
            for column in ('baseline_pred','retake_pred'):paired[name+'_'+column]=frame[column].to_numpy()
        paired.to_csv(run/'paired_prediction_comparison.csv',index=False)
    primary=combined[combined.configuration.isin(['D0','D1','D2_seed42'])]
    fig,axes=plt.subplots(2,4,figsize=(17,7))
    for col,condition in enumerate(('normal_light','dim_light','mild_blur','overall')):
        for row,method in enumerate(METHODS):
            part=primary[(primary.condition==condition)&(primary.method==method)]
            for metric in ('apcer_pct','bpcer_pct','acer_pct','balanced_accuracy_pct'):
                axes[row,col].plot(part.configuration,part[metric],marker='o',label=metric)
            axes[row,col].set(title=condition+' / '+('before' if row==0 else 'after'),ylabel='%');axes[row,col].legend(fontsize=6)
    fig.tight_layout();fig.savefig(run/'performance_security_plot.png',dpi=125);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for method,part in latency[(latency.condition=='overall')&(latency.scope=='complete_ms')&latency.configuration.isin(['D0','D1','D2_seed42'])].groupby('method'):
        axes[0].plot(part.configuration,part.mean_ms,marker='o',label=method)
    axes[0].set(ylabel='Warm CPU complete latency (ms)');axes[0].legend(fontsize=7)
    axes[1].bar(resource_frame.name,resource_frame.model_size_bytes/1024);axes[1].set(ylabel='Final artifact size (KiB)')
    axes[2].bar(resource_frame.name,resource_frame.peak_cpu_ram_bytes/2**20);axes[2].set(ylabel='Fresh worker peak CPU RAM (MiB)')
    for ax in axes:ax.tick_params(axis='x',rotation=20)
    fig.tight_layout();fig.savefig(run/'resources_plot.png',dpi=125);plt.close(fig)
    seeds=combined[combined.configuration.str.startswith('D2_seed')]
    variability=seeds.groupby(['condition','method'])[['apcer_pct','bpcer_pct','acer_pct','balanced_accuracy_pct']].agg(['mean','std','min','max','count'])
    variability.to_csv(run/'cnn_seed_variability.csv')
    if 'D1' in predictions:
        d1=combined[(combined.configuration=='D1')&(combined.condition=='overall')]
        observed={}
        for method,prefix in zip(METHODS,('before','after')):
            row=d1[d1.method==method].iloc[0]
            for metric in ('apcer_pct','bpcer_pct','acer_pct','balanced_accuracy_pct'):observed[prefix+'_'+metric]=float(row[metric])
        provenance=json.loads((run/'D1/reference_provenance.json').read_text())
        write_json(run/'F1_reference_verification.json',dict(supplied=SUPPLIED_F1,observed_phase4_D1=observed,
            saved_phase3_artifact_verified=provenance.get('reused',False),provenance=provenance,
            supplied_classification_rates_match=all(abs(observed[k]-v)<=.011 for k,v in SUPPLIED_F1.items() if k in observed),
            historical_latency_comparable=False,note='Historical approximately 22.69 ms lacks current warmup/timing equivalence. Compare newly benchmarked D0/D1/D2 CPU results only. Historical KB units unspecified.'))
    report='# Phase 4 lightweight CNN comparison\n\n'
    report+='Primary CNN seed is 42; additional predefined seeds 43/44 are variability checks, never selected by development performance. No winner is automatically declared. Compare APCER and BPCER jointly with ACER, paired intervals, CPU latency, memory and size.\n\n'
    report+='Data: same 3,200 B2 source paths, 1,616 normal classifier rows; 570 frozen validation sources / 855 trials. No augmentation, external pretraining, new sources, detector or retake policy changes. No official evaluation scoring or verified biometric independence. Prior development-based B2/F1 selection makes this exploratory development analysis.\n\n'
    report+='CNN selection: three component OOF folds, each with a separate component early-stop subset; best epochs selected by inner weighted CE. Fresh refit on each OOF fitting pool generates held-out calibration scores. Final epochs are median fold best epochs; final model is freshly refitted on all normal training rows. The training-only OOF ACER threshold transfers to that model; this transfer can shift score calibration.\n\n'
    report+='Benchmark: CPU for all models, two threads, batch one, identical trial order and warmup procedures. No disk reads, camera or human recapture delays in timing. GPU is used for training only. Classifier core and complete processing are reported separately. CPU high-water RAM includes training, plotting and evaluation; GPU memory records allocator peaks.\n\n'
    report+='Uncertainty: 1,000 paired component resamples, seed42, same resamples across models. Conditional on fitted models, not training-seed or population uncertainty. Separate seed variability is reported without choosing a best seed. ROC/DET curves are descriptive and never calibrate deployment thresholds.\n\n'
    report+='## Measured overall classification results\n\n```csv\n'+combined[combined.condition=='overall'].to_csv(index=False)+'```\n\n'
    report+='## Measured resources\n\n```csv\n'+resource_frame.to_csv(index=False)+'```\n\n'
    report+='## Measured CPU latency\n\n```csv\n'+latency[latency.condition=='overall'].to_csv(index=False)+'```\n\n'
    report+='See per-model confusion/ROC/DET curves, training histories, calibration records, paired prediction CSV and bootstrap intervals. Supplied F1 values are not treated as saved evidence. Mirror license remains Unknown, informational only.\n'
    (run/'EXPERIMENT_REPORT.md').write_text(report,encoding='utf-8')


def find_phase3(explicit=None):
    if explicit:return Path(explicit).resolve()
    candidates=list(Path('/kaggle/working/ipa_feature_comparison/runs').glob('*/F1/completed.json'))
    if Path('/kaggle/input').is_dir():candidates+=list(Path('/kaggle/input').glob('**/F1/completed.json'))
    return candidates[0].parent.parent if len(candidates)==1 else None


def run_cnn(root,project,workspace,cache,prior_audit,bundle_hashes,zip_path,phase3_dir=None,seeds=None,allow_cuda=True,settings=None):
    root,project,workspace,cache=(Path(p).resolve() for p in (root,project,workspace,cache))
    for protected in (root,Path('/kaggle/input').resolve()):
        if workspace.is_relative_to(protected) or protected.is_relative_to(workspace):raise ValueError('Output workspace overlaps protected inputs')
    if cache.is_relative_to(root) or root.is_relative_to(cache):raise ValueError('Cache overlaps raw dataset')
    if Path('/kaggle/input').is_dir() and not workspace.is_relative_to(Path('/kaggle/working')):raise ValueError('Kaggle outputs must be under /kaggle/working')
    cuda=allow_cuda and torch.cuda.is_available()
    seeds=list(seeds) if seeds is not None else ([42,43,44] if cuda else [42])
    if not seeds or seeds[0]!=42 or len(set(seeds))!=len(seeds) or not set(seeds)<={42,43,44}:raise ValueError('Primary seed42; optional predefined seeds43/44 only')
    settings=dict(TRAINING_DEFAULTS,**(settings or {}));phase3_dir=find_phase3(phase3_dir)
    evidence={}
    if phase3_dir:
        for relative in ('run_context.json','F0/completed.json','F1/completed.json','manifests/B2_training_sources.csv','frozen_validation_image_hashes.csv'):
            p=Path(phase3_dir)/relative
            if p.is_file():evidence[relative]=file_digest(p)
    env=environment();context=digest_value(dict(sources=bundle_hashes,environment=env,seeds=seeds,settings=settings,
        reference=evidence,root=str(root),allow_cuda=allow_cuda))
    workspace.mkdir(parents=True,exist_ok=True);pointer=workspace/'active_cnn_run.json'
    saved=json.loads(pointer.read_text()) if pointer.exists() else {}
    if saved.get('context')==context:
        run=Path(saved['run'])
        if not run.resolve().is_relative_to(workspace/'runs') or not run.is_dir():raise ValueError('Invalid CNN run pointer')
    else:
        run=new_run(workspace/'runs',root,project);atomic_json(pointer,dict(context=context,run=str(run)))
    for name in bundle_hashes:
        target=run/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/name,target)
    plan=project/'phase2/manifests';pool=pd.read_csv(plan/'pool_eligibility.csv',keep_default_na=False)
    sources,_=validate_frozen_protocol(pool,project/'protocols')
    (run/'manifests').mkdir(exist_ok=True)
    for filename in ('B2_training_sources.csv','frozen_validation_sources.csv','frozen_validation_trials.csv'):
        shutil.copyfile(plan/filename,run/'manifests'/filename)
    write_json(run/'run_context.json',dict(context=context,environment=env,phase3_reference=str(phase3_dir) if phase3_dir else None,
        reference_evidence=evidence,seeds=seeds,settings=settings,allow_cuda=allow_cuda,official_evaluation=False,
        licensing='Kaggle mirror license Unknown; informational only; no authorization gate'))
    write_json(run/'CNN_ARCHITECTURE.json',architecture_spec())
    write_json(run/'training_configuration.json',dict(settings=settings,seeds=seeds,primary_seed=42,
        omitted_optional_seeds=[s for s in (43,44) if s not in seeds],augmentation=False,pretrained=False,development_used=False))
    names=['D0','D1',*[f'D2_seed{s}' for s in seeds]]
    try:
        pending=[name for name in names if not complete(run/name,context,name)]
        if pending:
            with ProgressMonitor('verified data cache',run/'execution_progress.csv'):
                import_pool_receipt(cache,[prior_audit,Path('/kaggle/working/ipa_feature_comparison/cache'),Path('/kaggle/working/ipa_data_scaling/cache')])
                verify_pool(root,pool,cache,prior_audit)
                pair_key=digest_value(dict(protocol=file_digest(project/'protocols/lcc_baseline_v1_sources.csv'),
                    trace=file_digest(plan/'historical_pair_trace.csv'),preparation=file_digest(project/'src/prepare_lcc_fasd.py'),versions=versions(),root=str(root)))
                frozen=frozen_pairs(root,cache,pool,sources,pd.read_csv(plan/'historical_pair_trace.csv'),pair_key)
                validation=absolute_trials(frozen,'holdout')
                for column in ('initial_path','retake_path'):
                    validation[column+'_sha256']=validation[column].map(file_digest)
                    validation[column]=validation[column].map(lambda p:Path(p).relative_to(frozen).as_posix())
                validation.to_csv(run/'frozen_validation_image_hashes.csv',index=False)
                selected=pd.read_csv(plan/'B2_training_sources.csv',keep_default_na=False)
                base=pd.read_csv(plan/'B0_training_sources.csv',keep_default_na=False)
                if len(selected)!=3200:raise ValueError('Frozen B2 source count differs')
                key=digest_value(dict(context=context,manifest=file_digest(plan/'B2_training_sources.csv')))
                data_cache=prepare_cache(cache/key,absolute_trials(frozen,'training'),selected,base,root,key)
                shutil.copyfile(data_cache/'fit_rows.csv',run/'manifests/classifier_training_samples.csv')
                shutil.copyfile(data_cache/'training_pair_sources.csv',run/'manifests/training_pair_sources.csv')
        finished=[]
        for name in names:
            out=run/name
            if complete(out,context,name):print('Reused completed',name,flush=True)
            else:
                out.mkdir(exist_ok=True)
                config=dict(name=name,seed=int(name.split('seed')[1]) if name.startswith('D2') else 42,
                    context=context,output_dir=str(out),project=str(project),data_cache=str(data_cache),
                    frozen_pairs=str(frozen),settings=settings,phase3_dir=str(phase3_dir) if phase3_dir else None,
                    allow_cuda=allow_cuda,run_dir=str(run),zip_path=str(zip_path),warmup=20,final_evaluation=False)
                write_json(out/'configuration.json',config)
                worker_env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',MPLBACKEND='Agg',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):worker_env[variable]='2'
                with (out/'worker.log').open('a',encoding='utf-8') as log,ProgressMonitor(name,run/'execution_progress.csv',worker_log=out/'worker.log'):
                    subprocess.run([sys.executable,'-B','-m','src.cnn_runtime','--worker-config',str(out/'configuration.json')],
                        cwd=project,env=worker_env,stdout=log,stderr=subprocess.STDOUT,check=True)
                mark_complete(out,context,name)
            finished.append(name);atomic_json(run/'progress.json',dict(completed=finished,total=len(names)))
            aggregate(run);publish(run,zip_path)
    finally:
        aggregate(run);publish(run,zip_path)
    return run


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--worker-config',required=True)
    run_worker(parser.parse_args().worker_config)
