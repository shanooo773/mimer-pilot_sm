"""Phase 6 small predefined policy search, conservative inconclusive accounting and paired CIs."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.retake_quality import NAMES,fit_quality_calibration,quality_risk,rank

BUDGETS=(.20,.30,.40,.50,.70)
SEARCH=dict(budgets=BUDGETS,quality_weights=(.5,.75),budget_offsets=(-.02,0.,.02),
    reliability_quality_quantiles=(.90,.95),reliability_margin_quantiles=(.05,.10),
    security_guard_apcer_increase_pp=0.,budget_tolerance_pp=2.)
KEYS=['subject_id','condition','trial_id','label','component_id']


def enrich(frame,calibration):
    result=frame.copy()
    for role in ('initial','retake'):
        qualities=result[[role+'_'+name for name in NAMES]].to_numpy()
        risk=quality_risk(qualities,calibration['normalization'])
        result[role+'_quality_risk']=risk
        result[role+'_quality_rank']=rank(risk,calibration['quality_cdf'])
        result[role+'_margin']=np.abs(result[role+'_score'])
        result[role+'_uncertainty']=1-rank(result[role+'_margin'],calibration['margin_cdf'])
    return result


def decide(frame,policy):
    """At most one additional capture. R5 verifies both quality and confidence."""
    kind=policy['kind'];n=len(frame)
    if kind=='R0':trigger=np.zeros(n,dtype=bool)
    elif kind=='R1':trigger=np.ones(n,dtype=bool)
    elif kind=='R2':trigger=(frame.initial_brightness.to_numpy()<policy['brightness'])|(frame.initial_sharpness.to_numpy()<policy['sharpness'])
    else:
        q=frame.initial_quality_rank.to_numpy();u=frame.initial_uncertainty.to_numpy()
        score=q if kind=='R3' else policy['quality_weight']*q+(1-policy['quality_weight'])*u
        trigger=score>(np.inf if policy['risk_threshold'] is None else policy['risk_threshold'])
    chosen=np.where(trigger,1,0)
    if kind=='R5':
        first=(frame.initial_quality_risk.to_numpy()<=policy['reliable_quality_max'])&(frame.initial_margin.to_numpy()>=policy['reliable_margin_min'])
        second=(frame.retake_quality_risk.to_numpy()<=policy['reliable_quality_max'])&(frame.retake_margin.to_numpy()>=policy['reliable_margin_min'])
        trigger=trigger|~first
        # A poor second image never displaces a reliable initial image.
        chosen=np.where(trigger & second,1,np.where(first,0,-1))
    prediction=np.where(chosen==1,frame.retake_pred.to_numpy(),frame.initial_pred.to_numpy()).astype(object)
    prediction[chosen==-1]='inconclusive'
    return trigger,chosen,prediction


def metrics(labels,prediction,trigger):
    labels=np.asarray(labels);prediction=np.asarray(prediction);trigger=np.asarray(trigger,dtype=bool)
    live=labels=='live';spoof=labels=='replay';inc=prediction=='inconclusive';decided=~inc
    if not live.any() or not spoof.any():raise ValueError('Both classes required for policy rates')
    fp=int((live&(prediction=='replay')).sum());fn=int((spoof&(prediction=='live')).sum())
    gi=int((live&inc).sum());si=int((spoof&inc).sum())
    apcer=100*(fn+si)/spoof.sum();bpcer=100*(fp+gi)/live.sum()
    conditional_apcer=100*fn/(spoof&decided).sum() if (spoof&decided).any() else np.nan
    conditional_bpcer=100*fp/(live&decided).sum() if (live&decided).any() else np.nan
    return dict(n_trials=len(labels),genuine=int(live.sum()),spoof=int(spoof.sum()),
        tn_live_correct=int((live&(prediction=='live')).sum()),fp_live_rejected=fp,
        fn_spoof_accepted=fn,tp_spoof_rejected=int((spoof&(prediction=='replay')).sum()),
        genuine_inconclusive=gi,spoof_inconclusive=si,inconclusive_count=gi+si,
        apcer_pct=apcer,bpcer_pct=bpcer,acer_pct=(apcer+bpcer)/2,balanced_accuracy_pct=100-(apcer+bpcer)/2,
        accuracy_pct=100*float((prediction==labels).mean()),
        automated_attack_acceptance_pct=100*fn/spoof.sum(),
        retake_rate_pct=100*float(trigger.mean()),genuine_retake_rate_pct=100*float(trigger[live].mean()),spoof_retake_rate_pct=100*float(trigger[spoof].mean()),
        inconclusive_rate_pct=100*float(inc.mean()),decision_coverage_pct=100*float(decided.mean()),
        conditional_apcer_pct=conditional_apcer,conditional_bpcer_pct=conditional_bpcer,
        conditional_acer_pct=(conditional_apcer+conditional_bpcer)/2,
        conditional_balanced_accuracy_pct=100-(conditional_apcer+conditional_bpcer)/2,
        full_cohort_accounting='Every inconclusive is an error for its true class; conservative upper bounds, not automatic attack acceptance')


def evaluate_frame(frame,policy):
    trigger,chosen,prediction=decide(frame,policy)
    decisions=frame[KEYS].copy();decisions['retake_triggered']=trigger
    decisions['captures_used']=1+trigger.astype(int);decisions['selected_capture']=np.where(chosen==-1,'manual_review',np.where(chosen==1,'second','initial'))
    decisions['prediction']=prediction
    rows=[]
    for condition in ('normal_light','dim_light','mild_blur','overall'):
        mask=np.ones(len(frame),dtype=bool) if condition=='overall' else (frame.condition==condition).to_numpy()
        if mask.any():rows.append(dict(condition=condition,**metrics(frame.label.to_numpy()[mask],prediction[mask],trigger[mask])))
    return decisions,pd.DataFrame(rows)


def nondominated(frame,columns):
    values=frame[list(columns)].to_numpy(dtype=float);result=np.ones(len(values),dtype=bool)
    for index,point in enumerate(values):result[index]=not np.any(np.all(values<=point,axis=1)&np.any(values<point,axis=1))
    return result


def threshold_for_budget(risk,budget,forced=None):
    risk=np.asarray(risk);forced=np.zeros(len(risk),dtype=bool) if forced is None else np.asarray(forced,dtype=bool)
    remaining=risk[~forced];additional=np.clip((budget-forced.mean())/(1-forced.mean()),0,1) if (~forced).any() else 0.
    if additional<=0 or not len(remaining):return None
    # Strict > preserves ties. The resulting achieved budget is always reported.
    return float(np.quantile(remaining,1-additional))


def calibrate_policies(training,normal_mask,brightness,sharpness):
    """No development argument exists. All confidence scores must be component-held-out."""
    if 'score_origin' not in training or set(training.score_origin)!={'training_component_oof'}:
        raise ValueError('Policy calibration requires component-held-out training scores')
    if not np.asarray(normal_mask).any():raise ValueError('No normal training initial rows')
    values=training[['initial_'+name for name in NAMES]].to_numpy()
    calibration=fit_quality_calibration(values[np.asarray(normal_mask)],values,training.initial_score.to_numpy())
    frame=enrich(training,calibration)
    policies=[dict(id='R0',kind='R0'),dict(id='R1',kind='R1'),dict(id='R2',kind='R2',brightness=float(brightness),sharpness=float(sharpness))]
    r2_trigger,_,r2_prediction=decide(frame,policies[-1])
    r2=metrics(frame.label,r2_prediction,r2_trigger)
    candidates=[]
    for kind in ('R3','R4','R5'):
        for budget in BUDGETS:
            for alpha in ((1.,) if kind=='R3' else SEARCH['quality_weights']):
                pairs=[(None,None)] if kind!='R5' else [(q,m) for q in SEARCH['reliability_quality_quantiles'] for m in SEARCH['reliability_margin_quantiles']]
                for qlevel,mlevel in pairs:
                    risk=frame.initial_quality_rank.to_numpy() if kind=='R3' else alpha*frame.initial_quality_rank.to_numpy()+(1-alpha)*frame.initial_uncertainty.to_numpy()
                    forced=None;extras={}
                    if kind=='R5':
                        quality_max=float(np.quantile(frame.initial_quality_risk,qlevel));margin_min=float(np.quantile(frame.initial_margin,mlevel))
                        extras=dict(reliable_quality_max=quality_max,reliable_margin_min=margin_min,reliability_quality_quantile=qlevel,reliability_margin_quantile=mlevel)
                        forced=(frame.initial_quality_risk.to_numpy()>quality_max)|(frame.initial_margin.to_numpy()<margin_min)
                    for offset in SEARCH['budget_offsets']:
                        policy=dict(id=f'{kind}_B{round(100*budget)}',kind=kind,target_budget=budget,
                            quality_weight=alpha,risk_threshold=threshold_for_budget(risk,np.clip(budget+offset,0,1),forced),**extras)
                        t,_,p=decide(frame,policy);result=metrics(frame.label,p,t)
                        candidates.append(dict(candidate=len(candidates),policy=policy,**result))
    for kind in ('R3','R4','R5'):
        for budget in BUDGETS:
            options=[row for row in candidates if row['policy']['kind']==kind and row['policy']['target_budget']==budget]
            table=pd.DataFrame(options)
            frontier=nondominated(table,('apcer_pct','bpcer_pct','retake_rate_pct','inconclusive_rate_pct'))
            for row,flag in zip(options,frontier):row['training_nondominated']=bool(flag)
            distance=np.asarray([abs(row['retake_rate_pct']-100*budget) for row in options])
            near=[row for row,d in zip(options,distance) if d<=max(2.,distance.min()+1e-8)]
            safe=[row for row in near if row['apcer_pct']<=r2['apcer_pct']+1e-10]
            pool=safe or near
            best=min(pool,key=(lambda r:(r['acer_pct'],r['bpcer_pct'],abs(r['retake_rate_pct']-100*budget),r['inconclusive_rate_pct'],r['apcer_pct'])) if safe else
                (lambda r:(r['apcer_pct'],r['bpcer_pct'],abs(r['retake_rate_pct']-100*budget),r['acer_pct'],r['inconclusive_rate_pct'])))
            best['selected']=True
            selected=dict(best['policy'],training_security_guard_met=bool(safe),training_actual_retake_pct=best['retake_rate_pct'],
                training_budget_gap_pp=best['retake_rate_pct']-100*budget,training_apcer_pct=best['apcer_pct'],training_bpcer_pct=best['bpcer_pct'])
            policies.append(selected)
    table=pd.DataFrame([{k:v for k,v in row.items() if k!='policy'}|{f'config_{k}':v for k,v in row['policy'].items()} for row in candidates])
    table['selected']=table.selected.fillna(False).astype(bool)
    return dict(calibration=calibration,policies=policies,search=SEARCH,training_r2=r2,development_used=False,
        selection='Near target budget; training APCER no greater than R2 when achievable; then ACER/BPCER. If guard fails, minimum APCER and explicit failure flag.'),table


def bootstrap_policies(decisions,repeats=1000,seed=42):
    base=decisions['R2'];components=sorted(base.component_id.unique())
    weights=np.random.default_rng(seed).multinomial(len(components),np.full(len(components),1/len(components)),size=repeats)
    intervals=[];differences=[];draws={}
    for name,frame in {'R2':base,**{k:v for k,v in decisions.items() if k!='R2'}}.items():
        if frame[KEYS].to_dict('records')!=base[KEYS].to_dict('records'):raise ValueError('Frozen paired trial order differs')
        for condition in ('normal_light','dim_light','mild_blur','overall'):
            part=frame if condition=='overall' else frame[frame.condition==condition]
            counts=[]
            for component in components:
                p=part[part.component_id==component];g=p.label=='live';s=p.label=='replay';i=p.prediction=='inconclusive'
                counts.append([g.sum(),s.sum(),(g&(p.prediction=='replay')).sum(),(s&(p.prediction=='live')).sum(),(g&i).sum(),(s&i).sum(),p.retake_triggered.sum(),(g&p.retake_triggered).sum(),(s&p.retake_triggered).sum()])
            c=weights@np.asarray(counts,dtype=float)
            with np.errstate(divide='ignore',invalid='ignore'):
                apcer=100*(c[:,3]+c[:,5])/c[:,1];bpcer=100*(c[:,2]+c[:,4])/c[:,0]
                conditional_a=100*c[:,3]/(c[:,1]-c[:,5]);conditional_b=100*c[:,2]/(c[:,0]-c[:,4])
                values=dict(apcer_pct=apcer,bpcer_pct=bpcer,acer_pct=(apcer+bpcer)/2,balanced_accuracy_pct=100-(apcer+bpcer)/2,
                    retake_rate_pct=100*c[:,6]/(c[:,0]+c[:,1]),inconclusive_rate_pct=100*(c[:,4]+c[:,5])/(c[:,0]+c[:,1]),
                    genuine_retake_rate_pct=100*c[:,7]/c[:,0],spoof_retake_rate_pct=100*c[:,8]/c[:,1],
                    decision_coverage_pct=100-100*(c[:,4]+c[:,5])/(c[:,0]+c[:,1]),
                    conditional_apcer_pct=conditional_a,conditional_bpcer_pct=conditional_b,
                    conditional_acer_pct=(conditional_a+conditional_b)/2,conditional_balanced_accuracy_pct=100-(conditional_a+conditional_b)/2)
            for metric,value in values.items():
                draws[name,condition,metric]=value;valid=value[np.isfinite(value)]
                bounds=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                intervals.append(dict(policy=name,condition=condition,metric=metric,low=bounds[0],high=bounds[1],valid_replicates=len(valid),components=len(components)))
                if name!='R2':
                    delta=value-draws['R2',condition,metric];valid=delta[np.isfinite(delta)]
                    bounds=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                    differences.append(dict(policy=name,reference='R2',condition=condition,metric=metric,low=bounds[0],high=bounds[1],valid_replicates=len(valid)))
    return pd.DataFrame(intervals),pd.DataFrame(differences)
