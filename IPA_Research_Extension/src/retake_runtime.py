"""CPU-only Phase 5/6: one fixed Color LBP model, cached captures and frozen training-only policies."""
from __future__ import annotations
import gc
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import time
import uuid
import zipfile
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from src.feature_comparison import FeatureClassifier,descriptor,C_GRID
from src.feature_runtime import import_pool_receipt
from src.features import detect_and_normalize_face
from src.kaggle_baseline import new_run,write_json
from src.paired_baseline import cv_membership,peak_memory,validate_frozen_protocol
from src.prepare_lcc_fasd import _degrade_image
from src.scaling_runtime import (absolute_trials,calibrate_cached,checked_image,digest_value,extra_pairs,
    finish_cache,frozen_pairs,jpeg_roundtrip,verified_cache,verify_pool,versions)
from src.training_runtime import ProgressMonitor,atomic_json,checkpoint_valid,file_digest
from src.retake_quality import NAMES,SPEC,measurements
from src.retake_policy import (KEYS,SEARCH,calibrate_policies,enrich,evaluate_frame,decide,
    bootstrap_policies,nondominated)

SUPPLIED=dict(before_acer_pct=29.87,after_acer_pct=16.56,after_apcer_pct=17.54,
    after_bpcer_pct=15.57,after_balanced_accuracy_pct=83.44,after_retake_rate_pct=70.88,approximate_model_kb=52.43)
FIT_COLUMNS=['subject_id','label','condition','trial_id','component_id','initial_source_path','retake_source_path']


def training_pairs(base_frame,selected,base,root):
    """Exact Phase 2/3 RNG stream, now retaining both prepared image roles."""
    for row in base_frame.to_dict('records'):
        first,second=cv2.imread(row['initial_path']),cv2.imread(row['retake_path'])
        if first is None or second is None:raise ValueError('Frozen training image unreadable')
        yield row,first,second
    lookup=selected.set_index('relative_path').to_dict('index')
    for path,row in base.set_index('relative_path').to_dict('index').items():lookup.setdefault(path,row)
    for row,rng in extra_pairs(selected,base):
        first=checked_image(root,dict(lookup[row['initial_source_path']],relative_path=row['initial_source_path']))
        second=checked_image(root,dict(lookup[row['retake_source_path']],relative_path=row['retake_source_path']))
        first=_degrade_image(first,row['condition'],rng)
        condition='normal_light' if row['condition']=='normal_light' or rng.random()<.90 else row['condition']
        second=_degrade_image(second,condition,rng)
        yield dict(row,retake_condition=condition),jpeg_roundtrip(first),jpeg_roundtrip(second)


def validation_pairs(frame):
    for row in frame.to_dict('records'):
        first,second=cv2.imread(row['initial_path']),cv2.imread(row['retake_path'])
        if first is None or second is None:raise ValueError('Frozen validation image unreadable')
        yield row,first,second


def capture_cache(folder,pairs,signature,expected_trials,feature_seed=None):
    """Decoded-image dedup: compute each image's six quality values and LBP vector once."""
    folder=Path(folder)
    if verified_cache(folder,signature):return folder
    folder.mkdir(parents=True,exist_ok=True)
    # Warm library code on a fixed synthetic image; no extra real-data feature passes.
    warm=np.arange(128*128*3,dtype=np.uint8).reshape(128,128,3)
    gray,_,_=detect_and_normalize_face(warm,pre_cropped=True)
    for _ in range(3):measurements(gray);descriptor(warm,'F1',gray)
    matrix=np.lib.format.open_memmap(folder/'features.npy',mode='w+',dtype=np.float64,shape=(2*expected_trials,1593))
    lookup={};images=[];trials=[];reused=0
    for number,(row,first,second) in enumerate(pairs,1):
        trial={name:row[name] for name in FIT_COLUMNS}
        if 'retake_condition' in row:trial['retake_condition']=row['retake_condition']
        for role,image in (('initial',first),('retake',second)):
            key=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
            if key not in lookup:
                uid=len(images)
                if uid>=2*expected_trials:raise ValueError('Capture capacity exceeded')
                start=time.perf_counter();gray,_,_=detect_and_normalize_face(image,pre_cropped=True)
                gray_ms=1000*(time.perf_counter()-start);quality,times=measurements(gray)
                seed_key=(str(row['subject_id']),str(row['trial_id']),str(row['initial_source_path']))
                seeded=feature_seed is not None and role=='initial' and row['condition']=='normal_light' and seed_key in feature_seed
                if seeded:
                    vector=feature_seed[seed_key];feature_ms=None;reused+=1
                else:
                    start=time.perf_counter();vector=descriptor(image,'F1',gray);feature_ms=1000*(time.perf_counter()-start)
                if vector.shape!=(1593,) or not np.isfinite(vector).all():raise ValueError('Color LBP feature contract differs')
                matrix[uid]=vector
                images.append(dict(uid=uid,image_sha256=key,gray_ms=gray_ms,feature_ms=feature_ms,reused_feature=bool(seeded),**quality,**times))
                lookup[key]=uid
            trial[role+'_uid']=lookup[key]
        trials.append(trial)
        if number%300==0:print(f'Captures {number}/{expected_trials}; unique images {len(images)}; RSS {peak_memory()["rss_bytes"]/2**20:.0f} MiB',flush=True)
    if len(trials)!=expected_trials:raise ValueError('Frozen trial count differs')
    matrix.flush();del matrix
    frame=pd.DataFrame(trials);frame.to_csv(folder/'trials.csv',index=False)
    frame[frame.condition=='normal_light'][FIT_COLUMNS].to_csv(folder/'fit_rows.csv',index=False)
    write_json(folder/'images.json',images)
    write_json(folder/'capture_report.json',dict(trials=len(trials),unique_images=len(images),
        decoded_deduplication=True,reused_normal_features=reused,capacity_rows=2*expected_trials))
    finish_cache(folder,signature)
    return folder


def image_records(cache):return pd.DataFrame(json.loads((Path(cache)/'images.json').read_text()))


def source_compatible(run,project):
    run,project=Path(run),Path(project)
    record=json.loads((run/'run_context.json').read_text())
    env=record.get('versions') or record.get('environment',{}).get('versions')
    if env!=versions():raise ValueError('Numerical environment differs')
    for name in ('B2_training_sources.csv','frozen_validation_sources.csv'):
        if file_digest(run/'manifests'/name)!=file_digest(project/'phase2/manifests'/name):raise ValueError('Frozen manifest differs')
    for name in ('features.py','model.py','feature_comparison.py','prepare_lcc_fasd.py','scaling_runtime.py','feature_runtime.py'):
        if file_digest(run/'source/src'/name)!=file_digest(project/'src'/name):raise ValueError('Historical source differs')
    return record


def discover_references(explicit=None):
    if explicit:return [Path(p).resolve() for p in explicit]
    candidates=[]
    for base,configuration in ((Path('/kaggle/working/ipa_cnn_comparison/runs'),'D1'),(Path('/kaggle/working/ipa_feature_comparison/runs'),'F1')):
        candidates.extend(path.parent.parent for path in sorted(base.glob(f'*/{configuration}/completed.json')))
    if Path('/kaggle/input').is_dir():
        for configuration in ('D1','F1'):
            candidates.extend(path.parent.parent for path in sorted(Path('/kaggle/input').glob(f'**/{configuration}/completed.json')))
    return list(dict.fromkeys(candidates))


def feature_seed(references,project):
    """Reuse compatible normal-only Phase 3/4 feature matrices if their cache still exists."""
    for run in references:
        try:
            source_compatible(run,project)
            phase='F1' if (run/'F1/configuration.json').exists() else 'D1'
            config=json.loads((run/phase/'configuration.json').read_text())
            if phase=='F1':
                key=digest_value(dict(context=config['context'],configuration='F1',manifest=file_digest(Path(project)/'phase2/manifests/B2_training_sources.csv')))
                folder=Path(config['cache_dir'])/'features'/key;filename='features.npy'
            else:folder=Path(config['data_cache']);filename='D1_features.npy'
            receipt=json.loads((folder/'cache_complete.json').read_text())
            if not verified_cache(folder,receipt['signature']):continue
            fit=pd.read_csv(folder/'fit_rows.csv');X=np.load(folder/filename,mmap_mode='r',allow_pickle=False)
            if len(fit)!=1616 or X.shape!=(1616,1593) or set(fit.condition)!={'normal_light'}:continue
            print('Reusing verified normal Color LBP features:',folder,flush=True)
            return {(str(row.subject_id),str(row.trial_id),str(row.initial_source_path)):np.array(X[i],copy=True) for i,row in enumerate(fit.itertuples(index=False))}
        except (OSError,ValueError,KeyError,TypeError):continue
    return None


def load_saved_color(references,project,cache,validation_hashes,brightness,sharpness):
    reasons=[];fit=pd.read_csv(Path(cache)/'fit_rows.csv')
    trials=pd.read_csv(Path(cache)/'trials.csv')
    for run in references:
        try:
            record=source_compatible(run,project)
            phase='F1' if (run/'F1').is_dir() else 'D1';folder=run/phase
            if phase=='F1':
                if not checkpoint_valid(folder,record['context'],'features','F1'):raise ValueError('Changed Phase 3 model checkpoint')
                prior_fit=pd.read_csv(folder/'inner_cv_membership.csv');expected,_=cv_membership(fit,'B')
                if prior_fit.to_dict('records')!=expected.to_dict('records'):raise ValueError('CV memberships differ')
                pairfile=folder/'training_pair_sources.csv'
            else:
                completed=json.loads((folder/'completed.json').read_text())
                if completed['context']!=record['context'] or completed['name']!='D1':raise ValueError('Phase 4 model context differs')
                if 'replay_svm.joblib' not in completed['artifacts']:raise ValueError('Phase 4 classifier hash is missing')
                for name,digest in completed['artifacts'].items():
                    if not (folder/name).resolve().is_relative_to(folder.resolve()) or file_digest(folder/name)!=digest:raise ValueError('Changed Phase 4 artifact')
                oldfit=pd.read_csv(run/'manifests/classifier_training_samples.csv')
                if oldfit[FIT_COLUMNS].to_dict('records')!=fit[FIT_COLUMNS].to_dict('records'):raise ValueError('Normal training sample membership differs')
                pairfile=run/'manifests/training_pair_sources.csv'
            oldpairs=pd.read_csv(pairfile)
            if oldpairs[FIT_COLUMNS].to_dict('records')!=trials[FIT_COLUMNS].to_dict('records'):raise ValueError('Training pair order differs')
            oldhash=pd.read_csv(run/'frozen_validation_image_hashes.csv')
            columns=KEYS+['initial_path_sha256','retake_path_sha256']
            if oldhash[columns].to_dict('records')!=validation_hashes[columns].to_dict('records'):raise ValueError('Frozen validation image hashes/order differ')
            model=joblib.load(folder/'replay_svm.joblib')
            if not isinstance(model,FeatureClassifier) or model.configuration!='F1' or not model.pre_cropped:raise ValueError('Unexpected classifier')
            if (model.brightness_threshold,model.sharpness_threshold)!=(brightness,sharpness):raise ValueError('Original quality calibration differs')
            if int(model.pipeline['scaler'].n_samples_seen_)!=len(fit) or model.pipeline['scaler'].n_features_in_!=1593:raise ValueError('Classifier sample/features contract differs')
            return model,dict(reused=True,source=str(folder),sha256=file_digest(folder/'replay_svm.joblib'),prior_failures=reasons)
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as error:reasons.append(dict(run=str(run),reason=str(error)))
    return None,dict(reused=False,prior_failures=reasons,note='No compatible saved F1/D1 model; reproduce original Color LBP classifier once')


def attach_quality(cache,scores):
    trials=pd.read_csv(Path(cache)/'trials.csv');images=image_records(cache)
    frame=trials.copy()
    for column in scores:frame[column]=scores[column].to_numpy()
    for role in ('initial','retake'):
        for name in (*NAMES,'gray_ms','feature_ms',*[name+'_ms' for name in NAMES]):
            frame[role+'_'+name]=images.set_index('uid').loc[frame[role+'_uid'],name].to_numpy()
    return frame


def score_unique(model,X,uids):
    uids=sorted(set(int(uid) for uid in uids));result={}
    for _ in range(20):model.predict_features(X[uids[0]])
    for uid in uids:
        prediction,score,elapsed=model.predict_features(X[uid])
        result[uid]=dict(pred=prediction,score=score,classifier_ms=elapsed)
    return result


def oof_scores(cache,folder,context,brightness,sharpness):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    trials=pd.read_csv(Path(cache)/'trials.csv');normal=trials[trials.condition=='normal_light'].reset_index(drop=True)
    X=np.load(Path(cache)/'features.npy',mmap_mode='r',allow_pickle=False)
    groups=normal.component_id.to_numpy();y=(normal.label=='replay').to_numpy(dtype=int)
    if len(set(groups))<3:raise ValueError('Three components required for nested policy OOF calibration')
    result=[None]*len(trials);memberships=[]
    for fold,(fit,hold) in enumerate(GroupKFold(3).split(np.zeros(len(normal)),y,groups),1):
        held=set(groups[hold]);train=set(groups[fit])
        if train&held:raise ValueError('OOF component overlap')
        indices=np.flatnonzero(trials.component_id.isin(held).to_numpy());out=folder/f'fold_{fold}'
        signature=digest_value(dict(context=context,fold=fold,fit_components=sorted(train),held_components=sorted(held)))
        if verified_cache(out,signature):
            rows=json.loads((out/'scores.json').read_text())
            print('Reused completed OOF fold',fold,flush=True)
        else:
            out.mkdir(parents=True,exist_ok=True)
            model=FeatureClassifier('F1',brightness_threshold=brightness,sharpness_threshold=sharpness)
            inner,_=cv_membership(normal.iloc[fit].reset_index(drop=True),'B');inner.to_csv(out/'inner_cv_membership.csv',index=False)
            print('Nested training-only OOF fold',fold,'normal fitting rows',len(fit),flush=True)
            with threadpool_limits(2):model.fit_cv(X[normal.initial_uid.to_numpy()[fit]],y[fit],groups[fit],c_grid=C_GRID)
            model.save(str(out/'oof_color_svm.joblib'))
            subset=trials.iloc[indices]
            with threadpool_limits(2):lookup=score_unique(model,X,np.r_[subset.initial_uid.to_numpy(),subset.retake_uid.to_numpy()])
            rows=[]
            for index in indices:
                row=dict(trial_index=int(index),fold=fold,score_origin='training_component_oof')
                for role in ('initial','retake'):
                    for name,value in lookup[int(trials.iloc[index][role+'_uid'])].items():row[role+'_'+name]=value
                rows.append(row)
            write_json(out/'scores.json',rows);write_json(out/'fit_record.json',dict(selected_c=model.c_value,
                fit_components=sorted(train),held_components=sorted(held),fit_rows=fit.tolist(),held_normal_rows=hold.tolist(),development_used=False))
            finish_cache(out,signature);del model;gc.collect()
        for row in rows:result[row['trial_index']]=row
        for index in fit:memberships.append(dict(fold=fold,role='fit',normal_row=int(index),component_id=groups[index]))
        for index in hold:memberships.append(dict(fold=fold,role='oof',normal_row=int(index),component_id=groups[index]))
    if any(row is None for row in result):raise ValueError('Incomplete component-held-out scores')
    pd.DataFrame(memberships).to_csv(folder/'outer_component_membership.csv',index=False)
    frame=attach_quality(cache,pd.DataFrame(result).drop(columns='trial_index'))
    write_json(folder/'training_oof_capture_scores.json',frame.to_dict('records'))
    return frame


def development_scores(cache,folder,model,signature):
    """One batch-one prediction per unique prepared image, shared by every frozen policy."""
    folder=Path(folder)
    if verified_cache(folder,signature):return pd.DataFrame(json.loads((folder/'scores.json').read_text()))
    folder.mkdir(parents=True,exist_ok=True);trials=pd.read_csv(Path(cache)/'trials.csv')
    X=np.load(Path(cache)/'features.npy',mmap_mode='r',allow_pickle=False)
    with threadpool_limits(2):lookup=score_unique(model,X,np.r_[trials.initial_uid.to_numpy(),trials.retake_uid.to_numpy()])
    rows=[]
    for trial in trials.itertuples(index=False):
        row=dict(score_origin='frozen_development_fixed_classifier')
        for role in ('initial','retake'):
            for name,value in lookup[getattr(trial,role+'_uid')].items():row[role+'_'+name]=value
        rows.append(row)
    frame=attach_quality(cache,pd.DataFrame(rows));write_json(folder/'scores.json',frame.to_dict('records'))
    finish_cache(folder,signature)
    return frame


def estimate_latency(frame,policy,decisions,decision_ms):
    """Explicit path-cost replay, not a fabricated fresh end-to-end benchmark."""
    trigger=decisions.retake_triggered.to_numpy(dtype=bool);kind=policy['kind']
    classify={role:(frame[role+'_feature_ms']+frame[role+'_classifier_ms']).to_numpy(dtype=float) for role in ('initial','retake')}
    basic={role:(frame[role+'_gray_ms']+frame[role+'_brightness_ms']+frame[role+'_sharpness_ms']).to_numpy(dtype=float) for role in ('initial','retake')}
    expanded={role:(frame[role+'_gray_ms']+sum(frame[role+'_'+name+'_ms'] for name in NAMES)).to_numpy(dtype=float) for role in ('initial','retake')}
    if kind=='R0':cost=classify['initial'];calls=np.ones(len(frame),dtype=int)
    elif kind=='R1':cost=classify['retake'];calls=np.ones(len(frame),dtype=int)
    elif kind=='R2':cost=basic['initial']+np.where(trigger,classify['retake'],classify['initial']);calls=np.ones(len(frame),dtype=int)
    elif kind=='R3':cost=expanded['initial']+np.where(trigger,classify['retake'],classify['initial']);calls=np.ones(len(frame),dtype=int)
    elif kind=='R4':cost=expanded['initial']+classify['initial']+trigger*classify['retake'];calls=1+trigger.astype(int)
    else:cost=expanded['initial']+classify['initial']+trigger*(expanded['retake']+classify['retake']);calls=1+trigger.astype(int)
    # Measured batch-normalization/rank transform is amortized over each capture, not mislabelled scalar timing.
    transform=float(frame.attrs.get('amortized_transform_ms_per_image',0.))
    cost=cost+np.asarray(decision_ms)+ (0 if kind in ('R0','R1','R2') else transform*(1+(trigger.astype(int) if kind=='R5' else 0)))
    if not np.isfinite(cost).all():raise ValueError('Missing measured development capture timings')
    return cost,calls


def evaluate_policy(frame,policy,folder,context,calibration,model_bytes):
    folder=Path(folder)
    signature=digest_value(dict(context=context,policy=policy,calibration=calibration))
    if verified_cache(folder,signature):return
    folder.mkdir(parents=True,exist_ok=True)
    decisions,table=evaluate_frame(frame,policy)
    # Only policy dispatch is timed here; expensive capture work is reused and accounted separately.
    for i in range(min(20,len(frame))):decide(frame.iloc[i:i+1],policy)
    dispatch=[]
    for i in range(len(frame)):
        row=frame.iloc[i:i+1];start=time.perf_counter();decide(row,policy);dispatch.append(1000*(time.perf_counter()-start))
    latency,calls=estimate_latency(frame,policy,decisions,dispatch)
    decisions['policy']=policy['id'];decisions['target_budget']=policy.get('target_budget')
    decisions['estimated_compute_path_ms']=latency;decisions['measured_policy_dispatch_ms']=dispatch;decisions['classifier_calls_in_policy_path']=calls
    decisions.to_csv(folder/'trial_decisions.csv',index=False)
    for index,row in table.iterrows():
        mask=np.ones(len(frame),dtype=bool) if row.condition=='overall' else (frame.condition==row.condition).to_numpy()
        table.loc[index,'estimated_latency_mean_ms']=np.mean(latency[mask]);table.loc[index,'estimated_latency_median_ms']=np.median(latency[mask]);table.loc[index,'estimated_latency_p95_ms']=np.percentile(latency[mask],95)
        table.loc[index,'policy_dispatch_mean_ms']=np.mean(np.asarray(dispatch)[mask])
    table.to_csv(folder/'metrics.csv',index=False)
    table[['condition','tn_live_correct','fp_live_rejected','genuine_inconclusive','fn_spoof_accepted','tp_spoof_rejected','spoof_inconclusive']].to_csv(folder/'confusion_2x3.csv',index=False)
    write_json(folder/'standalone_policy.json',dict(policy=policy,calibration=calibration))
    write_json(folder/'resources.json',dict(policy=policy['id'],model_size_bytes=model_bytes,
        standalone_policy_size_bytes=(folder/'standalone_policy.json').stat().st_size,
        shared_process_peak_ram=peak_memory(),threads=2,score_extraction_repeated_for_policy=False,
        latency_scope='Measured per-capture feature/classifier/quality components summed along policy path + measured cached-policy dispatch; computational estimate, not a fresh end-to-end run. Disk, camera and human delays excluded.'))
    finish_cache(folder,signature)


def publish(run,destination):
    run=Path(run).resolve();destination=Path(destination).resolve()
    if destination.suffix!='.zip' or destination.is_relative_to(Path('/kaggle/input').resolve()):raise ValueError('Invalid output ZIP')
    destination.parent.mkdir(parents=True,exist_ok=True);temporary=destination.with_name('.'+destination.name+'.'+uuid.uuid4().hex+'.tmp')
    members=[p for p in sorted(run.rglob('*')) if p.is_file() and p.name!='artifact_sha256.json' and
        (p.suffix in {'.json','.csv','.md','.txt','.log','.joblib','.py'} or p.name.endswith('_plot.png'))]
    hashes={}
    try:
        with zipfile.ZipFile(temporary,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in members:
                name=path.relative_to(run).as_posix();digest=hashlib.sha256()
                with path.open('rb') as source,archive.open(name,'w') as target:
                    for chunk in iter(lambda:source.read(1024*1024),b''):target.write(chunk);digest.update(chunk)
                hashes[name]=digest.hexdigest()
            archive.writestr('artifact_sha256.json',json.dumps(hashes,indent=2).encode())
        atomic_json(run/'artifact_sha256.json',hashes);os.replace(temporary,destination)
    finally:temporary.unlink(missing_ok=True)
    print('Intermediate export:',destination,flush=True)
    return destination


def aggregate(run,frozen):
    import matplotlib.pyplot as plt
    run=Path(run);tables=[];resources=[];decisions={}
    for policy in frozen['policies']:
        folder=run/'policies'/policy['id']
        if not (folder/'cache_complete.json').exists():continue
        receipt=json.loads((folder/'cache_complete.json').read_text())
        if not verified_cache(folder,receipt['signature']):continue
        frame=pd.read_csv(folder/'metrics.csv');frame.insert(0,'policy',policy['id']);frame['kind']=policy['kind'];frame['target_budget']=policy.get('target_budget')
        frame['training_security_guard_met']=policy.get('training_security_guard_met')
        tables.append(frame);resources.append(json.loads((folder/'resources.json').read_text()))
        decisions[policy['id']]=pd.read_csv(folder/'trial_decisions.csv')
    if not tables:return
    combined=pd.concat(tables,ignore_index=True);combined.to_csv(run/'policy_comparison_metrics.csv',index=False)
    pd.concat([df.assign(policy=name) for name,df in decisions.items()],ignore_index=True).to_csv(run/'per_trial_decisions.csv',index=False)
    resource_frame=pd.DataFrame(resources);resource_frame['shared_run_peak_rss_bytes']=peak_memory()['peak_rss_bytes']
    resource_frame.to_csv(run/'computational_resources.csv',index=False)
    if 'R2' in decisions:
        intervals,differences=bootstrap_policies(decisions)
        intervals.to_csv(run/'component_bootstrap.csv',index=False);differences.to_csv(run/'paired_uncertainty_vs_R2.csv',index=False)
    overall=combined[combined.condition=='overall'].copy()
    overall['non_dominated_development']=nondominated(overall,('apcer_pct','bpcer_pct','retake_rate_pct','inconclusive_rate_pct','estimated_latency_mean_ms'))
    overall.to_csv(run/'development_operating_points.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,metric in zip(axes,('acer_pct','apcer_pct','bpcer_pct')):
        for kind,part in overall.groupby('kind',sort=False):ax.plot(part.retake_rate_pct,part[metric],marker='o',label=kind)
        ax.set(xlabel='Actual development retake rate (%)',ylabel=metric);ax.grid(alpha=.3);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(run/'error_vs_retake_plot.png',dpi=125);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for row in overall.itertuples():
        axes[0].scatter(row.estimated_latency_mean_ms,row.balanced_accuracy_pct)
        axes[0].annotate(row.policy,(row.estimated_latency_mean_ms,row.balanced_accuracy_pct),fontsize=6)
        axes[1].scatter(row.apcer_pct,row.bpcer_pct,marker='*' if row.non_dominated_development else 'o')
        axes[1].annotate(row.policy,(row.apcer_pct,row.bpcer_pct),fontsize=6)
    axes[0].set(xlabel='Estimated compute-path latency (ms)',ylabel='Full-cohort conservative balanced accuracy (%)')
    axes[1].set(xlabel='Full-cohort conservative APCER (%)',ylabel='Full-cohort conservative BPCER (%)')
    fig.tight_layout();fig.savefig(run/'accuracy_latency_security_plot.png',dpi=125);plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(15,13))
    for ax,metric in zip(axes,('apcer_pct','bpcer_pct','acer_pct','retake_rate_pct')):
        pivot=combined.pivot(index='condition',columns='policy',values=metric)
        view=ax.imshow(pivot.to_numpy(),aspect='auto',cmap='viridis');fig.colorbar(view,ax=ax)
        ax.set(yticks=range(len(pivot)),yticklabels=pivot.index,xticks=range(len(pivot.columns)),xticklabels=pivot.columns,title=metric)
        ax.tick_params(axis='x',rotation=60)
    fig.tight_layout();fig.savefig(run/'environmental_comparison_plot.png',dpi=125);plt.close(fig)
    fig,axes=plt.subplots(6,3,figsize=(12,20))
    for ax,row in zip(axes.flat,overall.itertuples()):
        matrix=np.array([[row.tn_live_correct,row.fp_live_rejected,row.genuine_inconclusive],[row.fn_spoof_accepted,row.tp_spoof_rejected,row.spoof_inconclusive]])
        ax.imshow(matrix,cmap='Blues')
        for (i,j),value in np.ndenumerate(matrix):ax.text(j,i,str(int(value)),ha='center',va='center',fontsize=7)
        ax.set(title=row.policy,xticks=[0,1,2],xticklabels=['live','spoof','review'],yticks=[0,1],yticklabels=['live','spoof'])
    for ax in axes.flat[len(overall):]:ax.axis('off')
    fig.tight_layout();fig.savefig(run/'confusion_matrices_plot.png',dpi=110);plt.close(fig)
    reference={}
    if {'R0','R2'}<=set(decisions):
        before=overall[overall.policy=='R0'].iloc[0];after=overall[overall.policy=='R2'].iloc[0]
        reference=dict(before_acer_pct=float(before.acer_pct),after_acer_pct=float(after.acer_pct),
            after_apcer_pct=float(after.apcer_pct),after_bpcer_pct=float(after.bpcer_pct),
            after_balanced_accuracy_pct=float(after.balanced_accuracy_pct),after_retake_rate_pct=float(after.retake_rate_pct))
        provenance=json.loads((run/'classifier/provenance.json').read_text())
        reproduction=dict(supplied=SUPPLIED,observed=reference,saved_model_verified=provenance.get('reused',False),
            supplied_rates_match=all(abs(reference[k]-v)<=.011 for k,v in SUPPLIED.items() if k in reference),model_size_bytes=(run/'classifier/color_lbp.joblib').stat().st_size,
            note='Supplied values are not saved evidence. Historical model KB units unspecified. R0/R2 reproduce classifier decisions, not old timing procedures.')
        if provenance.get('reused'):
            saved=pd.read_csv(Path(provenance['source'])/'trial_decisions.csv')
            new=decisions['R2'];before_new=decisions['R0']
            reproduction['saved_r2_predictions_match']=saved.retake_pred.tolist()==new.prediction.tolist()
            reproduction['saved_r0_predictions_match']=saved.baseline_pred.tolist()==before_new.prediction.tolist()
            reproduction['saved_retake_flags_match']=saved.retake_triggered.tolist()==new.retake_triggered.tolist()
        write_json(run/'reference_reproduction.json',reproduction)
    report='# Combined Phase 5/6 retake optimization\n\n'
    report+='Classifier and data are fixed: Phase 3 F1 / Phase 4 D1 Color LBP1593 + original SVM, 3,200 B2 sources / 1,616 normal classifier rows; 570 frozen validation sources / 855 trials. No CNN work or official evaluation scoring.\n\n'
    report+='Policies were frozen before development score extraction. Nested component-held-out training scores calibrate confidence and policy thresholds; all SVM fold fitting and C selection use only normal training images. Quality normalization uses normal training initial captures. Small predefined search: 165 candidates, 18 frozen policies. Budgets are training targets, not development guarantees. Training APCER guard failures are explicit.\n\n'
    report+='R5 never silently drops difficult trials. Primary APCER/BPCER/ACER/BA count every inconclusive as an error for its true class. These are full-cohort conservative upper bounds; automated attack acceptance and conditional decided-trial errors are reported separately with coverage and genuine/spoof review counts. At most one extra capture; reliable initial images can be retained when a second image fails verification.\n\n'
    report+='Latency is an estimated computational path cost: once-measured feature/classifier/quality components plus cached-policy dispatch. R4/R5 pay for initial classification even when requesting a second image. It is not a fresh end-to-end benchmark, camera acquisition or human delay. RAM is shared-process high-water usage, not independently isolated per-policy RAM.\n\n'
    report+='Component bootstrap: 1,000 paired resamples, seed42, relative to R2; intervals condition on fitted models/policies and do not account for training-seed or population uncertainty. Non-dominated points are descriptive development results, not independent final-test performance or a new validation-selected configuration. OOF margin scales may shift when transferred to the full-training model.\n\n'
    report+='## Full-cohort overall metrics\n\n```csv\n'+overall.to_csv(index=False)+'```\n\n'
    report+='## Computational/storage resources\n\n```csv\n'+resource_frame.drop(columns=['shared_process_peak_ram'],errors='ignore').to_csv(index=False)+'```\n\n'
    report+='Reference verification is recorded in reference_reproduction.json. Factual mirror license uncertainty remains informational. No permission gate or repeated full decode audit is introduced. See paired intervals, condition-wise tables, policy search candidates and per-trial decisions for exact evidence.\n'
    (run/'EXPERIMENT_REPORT.md').write_text(report,encoding='utf-8')


def run_complete(run,context):
    try:
        run=Path(run);record=json.loads((run/'completed_run.json').read_text())
        return record['context']==context and bool(record['artifacts']) and all((run/name).resolve().is_relative_to(run.resolve()) and file_digest(run/name)==digest for name,digest in record['artifacts'].items())
    except (OSError,ValueError,KeyError,TypeError):return False


def run_retake(root,project,workspace,cache,prior_audit,bundle_hashes,zip_path,reference_runs=None,expected_counts=(3200,1616,4848,855)):
    root,project,workspace,cache=(Path(p).resolve() for p in (root,project,workspace,cache))
    cv2.setNumThreads(2)
    for protected in (root,Path('/kaggle/input').resolve()):
        if workspace.is_relative_to(protected) or protected.is_relative_to(workspace):raise ValueError('Output overlaps protected inputs')
    if cache.is_relative_to(root) or root.is_relative_to(cache):raise ValueError('Cache overlaps dataset')
    if Path('/kaggle/input').is_dir() and not workspace.is_relative_to(Path('/kaggle/working')):raise ValueError('Kaggle outputs must stay in working directory')
    references=discover_references(reference_runs);reference_evidence={}
    for run in references:
        for name in ('F1/completed.json','D1/completed.json','run_context.json'):
            if (run/name).is_file():reference_evidence[str(run/name)]=file_digest(run/name)
    cpu=platform.processor()
    if Path('/proc/cpuinfo').is_file():cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),cpu)
    hardware=dict(cpu=cpu,logical_cpus=os.cpu_count(),platform=platform.platform())
    context=digest_value(dict(source=bundle_hashes,versions=versions(),root=str(root),references=reference_evidence,threads=2,seed=42,search=SEARCH,hardware=hardware))
    workspace.mkdir(parents=True,exist_ok=True);pointer=workspace/'active_retake_run.json'
    saved=json.loads(pointer.read_text()) if pointer.exists() else {}
    if saved.get('context')==context:
        run=Path(saved['run'])
        if not run.resolve().is_relative_to(workspace/'runs') or not run.is_dir():raise ValueError('Invalid run pointer')
    else:run=new_run(workspace/'runs',root,project);atomic_json(pointer,dict(context=context,run=str(run)))
    if run_complete(run,context):
        print('Reused complete policy comparison; no audits, scores or fits repeated',flush=True);publish(run,zip_path);return run
    plan=project/'phase2/manifests'
    for name in bundle_hashes:
        target=run/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(project/name,target)
    (run/'manifests').mkdir(exist_ok=True)
    for name in ('B2_training_sources.csv','frozen_validation_sources.csv','frozen_validation_trials.csv'):shutil.copyfile(plan/name,run/'manifests'/name)
    write_json(run/'run_context.json',dict(context=context,versions=versions(),hardware=hardware,threads=2,seed=42,official_evaluation=False,
        references=[str(p) for p in references],licensing='Mirror license Unknown; informational only'))
    write_json(run/'quality_specifications.json',SPEC)
    frozen=None
    try:
        pool=pd.read_csv(plan/'pool_eligibility.csv',keep_default_na=False);sources,_=validate_frozen_protocol(pool,project/'protocols')
        with ProgressMonitor('verified source and pair cache',run/'execution_progress.csv'):
            import_pool_receipt(cache,[prior_audit,Path('/kaggle/working/ipa_cnn_comparison/cache'),Path('/kaggle/working/ipa_feature_comparison/cache'),Path('/kaggle/working/ipa_data_scaling/cache')])
            verify_pool(root,pool,cache,prior_audit)
            pair_key=digest_value(dict(protocol=file_digest(project/'protocols/lcc_baseline_v1_sources.csv'),trace=file_digest(plan/'historical_pair_trace.csv'),
                preparation=file_digest(project/'src/prepare_lcc_fasd.py'),versions=versions(),root=str(root)))
            paired=frozen_pairs(root,cache,pool,sources,pd.read_csv(plan/'historical_pair_trace.csv'),pair_key)
        validation=absolute_trials(paired,'holdout')
        if len(validation)!=expected_counts[3]:raise ValueError('Frozen validation trial count differs')
        validation_hashes=validation.copy()
        for role in ('initial','retake'):
            validation_hashes[role+'_path_sha256']=validation_hashes[role+'_path'].map(file_digest)
            validation_hashes[role+'_path']=validation_hashes[role+'_path'].map(lambda p:Path(p).relative_to(paired).as_posix())
        validation_hashes.to_csv(run/'frozen_validation_image_hashes.csv',index=False)
        selected=pd.read_csv(plan/'B2_training_sources.csv',keep_default_na=False);base=pd.read_csv(plan/'B0_training_sources.csv',keep_default_na=False)
        if len(selected)!=expected_counts[0]:raise ValueError('B2 source count differs')
        training=absolute_trials(paired,'training');train_key=digest_value(dict(context=context,stage='training_captures'))
        with ProgressMonitor('training image/quality/feature cache',run/'execution_progress.csv'):
            train_cache=capture_cache(cache/train_key,training_pairs(training,selected,base,root),train_key,expected_counts[2],feature_seed=feature_seed(references,project))
        trial_train=pd.read_csv(train_cache/'trials.csv');fit=trial_train[trial_train.condition=='normal_light'].reset_index(drop=True)
        if len(fit)!=expected_counts[1] or set(fit.component_id)&set(validation.component_id):raise ValueError('Normal training count or component separation differs')
        if set(trial_train.initial_source_path)|set(trial_train.retake_source_path)!=set(selected.relative_path):raise ValueError('B2 source coverage differs')
        fit[FIT_COLUMNS].to_csv(run/'manifests/classifier_training_samples.csv',index=False)
        trial_train.to_csv(run/'manifests/training_pair_sources.csv',index=False)
        images=image_records(train_cache);quality=pd.DataFrame({name:images.set_index('uid').loc[trial_train.initial_uid,name].to_numpy() for name in NAMES})
        quality['condition']=trial_train.condition.to_numpy();brightness,sharpness=calibrate_cached(quality)
        model_context=digest_value(dict(context=context,features=file_digest(train_cache/'features.npy'),trials=file_digest(train_cache/'trials.csv')))
        classifier_dir=run/'classifier'
        if verified_cache(classifier_dir,model_context):model=joblib.load(classifier_dir/'color_lbp.joblib')
        else:
            classifier_dir.mkdir(parents=True,exist_ok=True)
            model,provenance=load_saved_color(references,project,train_cache,validation_hashes,brightness,sharpness)
            start=time.perf_counter()
            if model is None:
                X=np.load(train_cache/'features.npy',mmap_mode='r',allow_pickle=False)
                model=FeatureClassifier('F1',brightness_threshold=brightness,sharpness_threshold=sharpness)
                with ProgressMonitor('one fixed Color LBP refit',run/'execution_progress.csv'),threadpool_limits(2):
                    model.fit_cv(X[fit.initial_uid.to_numpy()],(fit.label=='replay').to_numpy(dtype=int),fit.component_id.to_numpy(),c_grid=C_GRID)
                del X;gc.collect()
            provenance['new_fitting_seconds']=0. if provenance.get('reused') else time.perf_counter()-start
            model.timings=[];model.save(str(classifier_dir/'color_lbp.joblib'));write_json(classifier_dir/'provenance.json',provenance)
            write_json(classifier_dir/'original_quality_thresholds.json',dict(brightness=brightness,sharpness=sharpness,training_only=True))
            finish_cache(classifier_dir,model_context)
        policy_dir=run/'frozen_policy_configuration';policy_signature=digest_value(dict(context=model_context,stage='training_policy_calibration'))
        if verified_cache(policy_dir,policy_signature):frozen=json.loads((policy_dir/'policies.json').read_text())
        else:
            with ProgressMonitor('nested training-only OOF confidence',run/'execution_progress.csv'):
                oof=oof_scores(train_cache,run/'training_oof',model_context,brightness,sharpness)
            policy_dir.mkdir(parents=True,exist_ok=True)
            frozen,candidates=calibrate_policies(oof,(oof.condition=='normal_light').to_numpy(),brightness,sharpness)
            candidates.to_csv(policy_dir/'training_policy_candidates.csv',index=False);write_json(policy_dir/'policies.json',frozen)
            finish_cache(policy_dir,policy_signature)
        freeze_hash=file_digest(policy_dir/'policies.json')
        write_json(run/'policy_freeze_record.json',dict(policy_sha256=freeze_hash,policies=len(frozen['policies']),
            frozen_before_development_scoring=True,training_only=True))
        publish(run,zip_path)
        # First development quality/feature/score extraction occurs only AFTER policy freezing.
        dev_key=digest_value(dict(context=context,stage='development_captures',policy_freeze=freeze_hash))
        with ProgressMonitor('one frozen development capture pass',run/'execution_progress.csv'):
            dev_cache=capture_cache(cache/dev_key,validation_pairs(validation),dev_key,expected_counts[3])
            score_key=digest_value(dict(context=context,freeze=freeze_hash,model=file_digest(classifier_dir/'color_lbp.joblib')))
            frame=development_scores(dev_cache,cache/(score_key+'_scores'),model,score_key)
        frame.to_csv(run/'cached_development_scores_quality.csv',index=False)
        start=time.perf_counter();enriched=enrich(frame,frozen['calibration'])
        enriched.attrs['amortized_transform_ms_per_image']=1000*(time.perf_counter()-start)/(2*len(frame))
        write_json(run/'capture_cache_report.json',dict(training=json.loads((train_cache/'capture_report.json').read_text()),
            development=json.loads((dev_cache/'capture_report.json').read_text()),recorded_scores_per_unique_development_image=1,additional_warmup_predictions=20,
            timings='Once-measured capture components; shared across policies; no fresh end-to-end timing claim'))
        with ProgressMonitor('cached policy evaluation',run/'execution_progress.csv'):
            for policy in frozen['policies']:
                if file_digest(policy_dir/'policies.json')!=freeze_hash:raise ValueError('Frozen policy file changed during development evaluation')
                evaluate_policy(enriched,policy,run/'policies'/policy['id'],score_key,frozen['calibration'],(classifier_dir/'color_lbp.joblib').stat().st_size)
                publish(run,zip_path)
        aggregate(run,frozen)
        required=['policy_comparison_metrics.csv','per_trial_decisions.csv','computational_resources.csv','EXPERIMENT_REPORT.md',
            'reference_reproduction.json','frozen_policy_configuration/policies.json','classifier/color_lbp.joblib','policy_freeze_record.json']
        if not all((run/name).is_file() for name in required):raise ValueError('Incomplete final result artifacts')
        atomic_json(run/'completed_run.json',dict(context=context,artifacts={path.relative_to(run).as_posix():file_digest(path)
            for path in sorted(run.rglob('*')) if path.is_file() and path.name not in ('artifact_sha256.json','completed_run.json')}))
    finally:
        publish(run,zip_path)
    return run
