"""Fixed Phase 5 quality definitions, robust training-only normalization and confidence ranks."""
from __future__ import annotations
import time
import cv2
import numpy as np

NAMES=('brightness','sharpness','contrast','underexposed_pct','overexposed_pct','tenengrad')
SPEC=dict(resolution=[128,128],grayscale='Original OpenCV BGR2GRAY before resize; pre_cropped=True',
    brightness='Mean uint8 grayscale intensity',sharpness='Variance of cv2.Laplacian(gray, CV_64F)',
    contrast='Population grayscale intensity standard deviation, ddof=0',
    underexposed_pct='100 * fraction of pixels <=20',overexposed_pct='100 * fraction of pixels >=235',
    tenengrad='Mean(Sobel_x^2 + Sobel_y^2), CV_64F, ksize=3; no gradient threshold',
    exposure_cutoffs_fixed_before_data=[20,235],normalization_fit='Normal-condition training initial images only',
    directions=['higher better','higher better','higher better','lower better','lower better','higher better'])


def measurements(gray):
    values={};times={}
    functions=(lambda:float(np.mean(gray)),lambda:float(cv2.Laplacian(gray,cv2.CV_64F).var()),
        lambda:float(np.std(gray)),lambda:100.*float(np.mean(gray<=20)),lambda:100.*float(np.mean(gray>=235)),
        lambda:float(np.mean(cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)**2+cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)**2)))
    for name,fn in zip(NAMES,functions):
        started=time.perf_counter();values[name]=fn();times[name+'_ms']=1000*(time.perf_counter()-started)
    return values,times


def transformed(values):
    result=np.asarray(values,dtype=float).copy()
    result[...,1]=np.log1p(np.maximum(result[...,1],0))
    result[...,5]=np.log1p(np.maximum(result[...,5],0))
    return result


def fit_normalization(normal_training_quality):
    values=transformed(normal_training_quality)
    if values.ndim!=2 or values.shape[1]!=6 or not len(values) or not np.isfinite(values).all():raise ValueError('Invalid normal training quality')
    median=np.median(values,axis=0);q25,q75=np.percentile(values,[25,75],axis=0)
    scale=q75-q25;fallback=np.maximum(np.std(values,axis=0),1.)
    scale=np.where(scale>1e-8,scale,fallback)
    return dict(median=median.tolist(),scale=scale.tolist(),fit_rows=len(values),development_used=False,
                logarithmic_features=['sharpness','tenengrad'],directions=[-1,-1,-1,1,1,-1])


def quality_risk(values,normalization):
    standardized=(transformed(values)-np.asarray(normalization['median']))/np.asarray(normalization['scale'])
    badness=np.maximum(0,standardized*np.asarray(normalization['directions']))
    return np.mean(badness,axis=-1)


def cdf_knots(values):
    values=np.asarray(values,dtype=float)
    if not len(values) or not np.isfinite(values).all():raise ValueError('Invalid training distribution')
    probabilities=np.linspace(0,1,21);points=np.quantile(values,probabilities)
    unique=np.unique(points)
    # Ties are not artificially jittered to manufacture a retake budget.
    ranks=[float(probabilities[points==point].max()) for point in unique]
    return dict(x=unique.tolist(),cdf=ranks)


def rank(values,knots):return np.interp(values,knots['x'],knots['cdf'],left=0.,right=1.)


def fit_quality_calibration(normal_training_quality,all_initial_training_quality,oof_initial_scores):
    normalization=fit_normalization(normal_training_quality)
    risk=quality_risk(all_initial_training_quality,normalization)
    return dict(normalization=normalization,quality_cdf=cdf_knots(risk),
                margin_cdf=cdf_knots(np.abs(oof_initial_scores)),development_used=False,
                confidence_note='Absolute SVM margin ranks from component-held-out training scores; transfer to the fixed full-training classifier can shift calibration')
