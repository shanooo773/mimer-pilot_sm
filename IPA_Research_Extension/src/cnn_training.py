"""Nested component-only CNN selection, independent OOF calibration and epoch recovery."""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import time
import uuid
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from src.cnn_model import CachedRGB,CompactPAD,configure
from src.paired_baseline import peak_memory
from src.scaling_runtime import digest_value
from src.training_runtime import atomic_json,file_digest

TRAINING_DEFAULTS=dict(optimizer="AdamW",learning_rate=.001,weight_decay=.0001,batch_size=32,
    maximum_epochs=50,patience=8,folds=3,inner_stop_fraction=.2,split_seed=42,export_every_epochs=5)


def component_plan(fit):
    """OOF calibration components are never used for fold early stopping or fitting."""
    groups=fit.component_id.to_numpy();labels=(fit.label=="replay").to_numpy(dtype=int)
    folds=[]
    if len(set(groups))<3:raise ValueError("Three training components required for CNN OOF calibration")
    for fold,(outer,calibration) in enumerate(GroupKFold(3).split(np.zeros(len(fit)),labels,groups),1):
        chosen=None
        candidates=GroupShuffleSplit(20,test_size=.2,random_state=42+fold)
        for a,b in candidates.split(outer,labels[outer],groups[outer]):
            if all(len(set(labels[ix]))==2 for ix in (outer[a],outer[b],calibration)):
                chosen=(outer[a],outer[b]);break
        if chosen is None:raise ValueError("No component-separated two-class early-stop split available")
        train,stop=chosen
        partitions=[set(groups[ix]) for ix in (train,stop,calibration)]
        if any(partitions[i]&partitions[j] for i in range(3) for j in range(i)):
            raise ValueError("CNN inner component overlap")
        folds.append(dict(fold=fold,fit=train.tolist(),early_stop=stop.tolist(),
                          refit=outer.tolist(),oof_calibration=calibration.tolist()))
    if sorted(i for f in folds for i in f['oof_calibration'])!=list(range(len(fit))):
        raise ValueError("OOF rows do not cover training exactly once")
    return folds


def class_weights(labels):
    counts=np.bincount(np.asarray(labels,dtype=int),minlength=2)
    if np.any(counts==0):raise ValueError("Both classes required in CNN fit partition")
    return torch.tensor(len(labels)/(2*counts),dtype=torch.float32)


def calibrate_threshold(labels,probabilities):
    """Minimize training-only OOF ACER, tie closest to .5, then smallest threshold."""
    labels=np.asarray(labels,dtype=int);p=np.asarray(probabilities,dtype=float)
    if len(p)!=len(labels) or set(labels)!={0,1} or not np.isfinite(p).all():
        raise ValueError("Invalid OOF calibration inputs")
    candidates=np.unique(np.r_[0.,p,np.nextafter(float(np.max(p)),np.inf),1.])
    results=[]
    for threshold in candidates:
        pred=p>=threshold
        apcer=float((~pred[labels==1]).mean());bpcer=float(pred[labels==0].mean())
        results.append(dict(threshold=float(threshold),apcer_pct=100*apcer,bpcer_pct=100*bpcer,
                            acer_pct=50*(apcer+bpcer)))
    best=min(results,key=lambda r:(r['acer_pct'],abs(r['threshold']-.5),r['threshold']))
    return best['threshold'],pd.DataFrame(results)


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def atomic_torch(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        torch.save(payload,temporary);os.replace(temporary,path)
    finally:temporary.unlink(missing_ok=True)


def read_training_state(folder,context):
    folder=Path(folder)
    try:
        receipt=json.loads((folder/'training_state.json').read_text())
        path=folder/receipt['file']
        if not path.resolve().is_relative_to(folder.resolve()) or receipt['context']!=context or file_digest(path)!=receipt['sha256']:
            return None
        state=torch.load(path,map_location='cpu',weights_only=True)
        return state if state['context']==context else None
    except (OSError,ValueError,KeyError,RuntimeError,EOFError):return None


def save_training_state(folder,state):
    """Two rotating slots plus atomic pointer retain the previous complete epoch on interruption."""
    folder=Path(folder);path=folder/f"epoch_slot_{state['epoch']%2}.pt"
    atomic_torch(path,state)
    atomic_json(folder/'training_state.json',dict(context=state['context'],file=path.name,sha256=file_digest(path)))


def rng_state(generator):
    numpy=np.random.get_state()
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        loader=generator.get_state(),python=random.getstate(),numpy=[numpy[0],torch.tensor(numpy[1].astype(np.int64)),numpy[2],numpy[3],numpy[4]])


def restore_rng(state,generator):
    torch.set_rng_state(state['torch']);generator.set_state(state['loader']);random.setstate(state['python'])
    a=state['numpy'];np.random.set_state((a[0],a[1].numpy().astype(np.uint32),a[2],a[3],a[4]))
    if torch.cuda.is_available() and state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def run_epoch(model,loader,criterion,device,optimizer=None):
    training=optimizer is not None;model.train(training)
    numerator,denominator=0.,0.;ys=[];probabilities=[]
    for images,labels in loader:
        images,labels=images.to(device),labels.to(device)
        with torch.set_grad_enabled(training):
            logits=model(images);loss=criterion(logits,labels)
            if training:
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        weight=float(criterion.weight[labels].sum().item())
        numerator+=float(loss.detach().item())*weight;denominator+=weight
        ys.extend(labels.detach().cpu().tolist())
        probabilities.extend(logits.detach().softmax(1)[:,1].cpu().tolist())
    y=np.asarray(ys);p=np.asarray(probabilities);pred=p>=.5
    acer=.5*(float((~pred[y==1]).mean())+float(pred[y==0].mean()))
    return dict(loss=numerator/denominator,acer_pct=100*acer,balanced_accuracy_pct=100*(1-acer)),y,p


def train_job(rgb_path,labels,train_indices,stop_indices,folder,seed,device,settings,context,
              epochs=None,on_epoch=None):
    """No frozen development data is accepted by this API."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    train_indices=np.asarray(train_indices,dtype=int)
    stop_indices=None if stop_indices is None else np.asarray(stop_indices,dtype=int)
    if stop_indices is not None and set(train_indices)&set(stop_indices):raise ValueError("Early-stop row overlap")
    configure(seed);model=CompactPAD().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=settings['weight_decay'])
    weights=class_weights(np.asarray(labels)[train_indices]).to(device);criterion=nn.CrossEntropyLoss(weight=weights)
    generator=torch.Generator().manual_seed(seed)
    train=DataLoader(CachedRGB(rgb_path,labels,train_indices),batch_size=settings['batch_size'],shuffle=True,
        num_workers=0,pin_memory=device.type=='cuda',generator=generator)
    stop=None if stop_indices is None else DataLoader(CachedRGB(rgb_path,labels,stop_indices),
        batch_size=settings['batch_size'],shuffle=False,num_workers=0)
    maximum=int(epochs or settings['maximum_epochs']);early=stop is not None
    job_context=digest_value(dict(context=context,seed=seed,train=train_indices.tolist(),
        early_stop=None if stop_indices is None else stop_indices.tolist(),settings=settings,epochs=maximum))
    state=read_training_state(folder,job_context)
    if state is not None:
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'],generator)
        if state['complete']:
            model.load_state_dict(state['best_model'] if early else state['model'])
            print('Recovered completed training stage:',folder.name,flush=True)
            return model,state
    else:
        state=dict(context=job_context,epoch=0,best_loss=float('inf'),best_epoch=0,bad_epochs=0,
            history=[],elapsed_seconds=0.,complete=False,train_class_counts=np.bincount(np.asarray(labels)[train_indices],minlength=2).tolist(),
            training_class_weights=weights.cpu().tolist())
    for epoch in range(state['epoch']+1,maximum+1):
        started=time.perf_counter()
        training,_,_=run_epoch(model,train,criterion,device,optimizer)
        validation,_,_=run_epoch(model,stop,criterion,device) if early else ({},None,None)
        loss=validation.get('loss',training['loss'])
        if loss < state['best_loss']-1e-8:
            state.update(best_loss=loss,best_epoch=epoch,bad_epochs=0,best_model=cpu_state(model))
        else:state['bad_epochs']+=1
        elapsed=time.perf_counter()-started
        state['history'].append(dict(epoch=epoch,training_loss=training['loss'],training_acer_pct=training['acer_pct'],
            inner_validation_loss=validation.get('loss'),inner_validation_acer_pct=validation.get('acer_pct'),
            inner_validation_balanced_accuracy_pct=validation.get('balanced_accuracy_pct'),epoch_seconds=elapsed))
        state.update(epoch=epoch,elapsed_seconds=state['elapsed_seconds']+elapsed,
            complete=epoch==maximum or (early and state['bad_epochs']>=settings['patience']),
            model=cpu_state(model),optimizer=optimizer.state_dict(),rng=rng_state(generator))
        save_training_state(folder,state)
        pd.DataFrame(state['history']).to_csv(folder/'training_history.csv',index=False)
        print(f"{folder.name} epoch {epoch}/{maximum}: train loss {training['loss']:.5f}; inner loss {validation.get('loss')}; "
              f"elapsed {state['elapsed_seconds']:.1f}s; RSS {peak_memory()['rss_bytes']/2**20:.0f} MiB",flush=True)
        if on_epoch:on_epoch(folder,epoch)
        if state['complete']:break
    model.load_state_dict(state['best_model'] if early else state['model'])
    return model,state


def predict_rows(model,rgb_path,labels,indices,device,batch_size=32):
    model.eval();result=[]
    loader=DataLoader(CachedRGB(rgb_path,labels,indices),batch_size=batch_size,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for images,_ in loader:result.extend(model(images.to(device)).softmax(1)[:,1].cpu().tolist())
    return np.asarray(result)


def train_protocol(rgb_path,fit,folder,seed,device,settings,context,on_epoch=None):
    """Three independent OOF folds, nested early stopping, fold refits, then full-training refit."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    folds=component_plan(fit);labels=(fit.label=='replay').to_numpy(dtype=int)
    atomic_json(folder/'component_selection_plan.json',dict(folds=folds,development_used=False))
    records=[]
    for fold in folds:
        for role in ('fit','early_stop','refit','oof_calibration'):
            for index in fold[role]:records.append(dict(fold=fold['fold'],role=role,fit_row=index,
                component_id=str(fit.component_id.iloc[index]),label=str(fit.label.iloc[index])))
    pd.DataFrame(records).to_csv(folder/'component_selection_membership.csv',index=False)
    oof=np.full(len(fit),np.nan);best_epochs=[];stages=[]
    for fold in folds:
        number=fold['fold'];fold_seed=seed+1000*number
        model,selection=train_job(rgb_path,labels,fold['fit'],fold['early_stop'],folder/f'fold_{number}_selection',
            fold_seed,device,settings,context,on_epoch=on_epoch)
        chosen=int(selection['best_epoch']);best_epochs.append(chosen);stages.append(selection['elapsed_seconds'])
        del model
        model,refit=train_job(rgb_path,labels,fold['refit'],None,folder/f'fold_{number}_refit',fold_seed,
            device,settings,context,epochs=chosen,on_epoch=on_epoch)
        stages.append(refit['elapsed_seconds'])
        oof[fold['oof_calibration']]=predict_rows(model,rgb_path,labels,fold['oof_calibration'],device,settings['batch_size'])
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    threshold,curve=calibrate_threshold(labels,oof)
    curve.to_csv(folder/'training_oof_threshold_tradeoffs.csv',index=False)
    prediction=fit.copy();prediction['replay_probability']=oof
    prediction.to_csv(folder/'training_oof_predictions.csv',index=False)
    epochs=int(np.median(best_epochs))
    atomic_json(folder/'decision_calibration.json',dict(threshold=threshold,method='Minimum normal-training OOF ACER; tie closest to .5, then lowest threshold',
        fold_best_epochs=best_epochs,final_epochs=epochs,development_used=False,
        independence='OOF calibration components excluded from both early stopping and fold refitting; threshold transferred to final full-training refit'))
    model,final=train_job(rgb_path,labels,np.arange(len(fit)),None,folder/'final_refit',seed,
        device,settings,context,epochs=epochs,on_epoch=on_epoch)
    stages.append(final['elapsed_seconds'])
    return model,dict(threshold=threshold,final_epochs=epochs,fold_best_epochs=best_epochs,
        training_duration_seconds=sum(stages),seed=seed)
