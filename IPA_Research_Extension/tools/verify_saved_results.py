"""Verify published claims against aggregate saved CSVs without fitting models."""
from pathlib import Path
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('corrected_baseline', 'phase1/IPA_Results_2_project/experiments_comparison.csv',
     {'experiment':'B','configuration':'block_normal','condition':'overall','method':'One Optional Retake'},72.15),
    ('dataset_scaling', 'phase2/IPA_Data_Scaling_Results_1_project/data_scaling_comparison.csv',
     {'level':'B2','condition':'overall','method':'One Optional Retake'},76.24),
    ('color_lbp', 'phase3/IPA_Feature_Comparison_Results_project/feature_metrics_comparison.csv',
     {'configuration':'F1','condition':'overall','method':'One Optional Retake'},83.44),
    ('cnn_primary_seed42', 'phase4/IPA_CNN_Comparison_Results_project/cnn_metrics_comparison.csv',
     {'configuration':'D2_seed42','condition':'overall','method':'One Optional Retake'},51.43),
    ('intelligent_retake', 'phase56/IPA_Retake_Optimization_Results_project/policy_comparison_metrics.csv',
     {'policy':'R4_B70','condition':'overall'},84.81),
    ('reduced_retake', 'phase56/IPA_Retake_Optimization_Results_project/policy_comparison_metrics.csv',
     {'policy':'R4_B50','condition':'overall'},82.53),
    ('always_retake', 'phase56/IPA_Retake_Optimization_Results_project/policy_comparison_metrics.csv',
     {'policy':'R1','condition':'overall'},85.09),
]


def verify():
    evidence = []
    for name, path, selector, expected in CASES:
        with (ROOT/'results'/path).open(newline='',encoding='utf-8-sig') as f:
            matches = [r for r in csv.DictReader(f) if all(r.get(k)==v for k,v in selector.items())]
        assert len(matches)==1,(name,len(matches))
        row = matches[0]
        ba = float(row['balanced_accuracy_pct'])
        assert round(ba,2)==expected,(name,ba,expected)
        assert math.isclose(ba,100-float(row['acer_pct']),abs_tol=1e-9)
        assert math.isclose(float(row['acer_pct']),
                            (float(row['apcer_pct'])+float(row['bpcer_pct']))/2,abs_tol=1e-9)
        # The saved tables use live-correct / spoof-correct counts; no private rows required.
        keys = ['tn_live_correct','fp_live_rejected','fn_spoof_accepted','tp_spoof_rejected']
        if all(k in row for k in keys):
            tn,fp,fn,tp = [int(row[k]) for k in keys]
            calculated = 50*(tn/(tn+fp)+tp/(tp+fn))
            assert math.isclose(calculated,ba,abs_tol=1e-9),(name,calculated,ba)
            assert tn+fp+fn+tp==int(row['n_trials'])
        else:
            # Policy exports name their count columns differently; verify their actual schema.
            count_keys = ['genuine_accept','genuine_reject','spoof_accept','spoof_reject']
            if all(k in row for k in count_keys):
                tn,fp,fn,tp = [int(row[k]) for k in count_keys]
                assert math.isclose(50*(tn/(tn+fp)+tp/(tp+fn)),ba,abs_tol=1e-9)
        evidence.append(dict(claim=name,file='results/'+path,selector=selector,
                             balanced_accuracy_pct=ba,retake_rate_pct=float(row['retake_rate_pct']),
                             n_trials=int(row['n_trials']),saved_row=row))
    values = {r['claim']:r for r in evidence}
    assert round(values['reduced_retake']['retake_rate_pct'],2)==47.49
    assert round(values['color_lbp']['retake_rate_pct'],2)==70.88
    return dict(success=True,scope='Saved aggregate outputs only; no training or algorithm optimization',
                evidence=evidence,improvement_pp=values['intelligent_retake']['balanced_accuracy_pct']-
                values['corrected_baseline']['balanced_accuracy_pct'],
                retake_reduction_pp=values['color_lbp']['retake_rate_pct']-values['reduced_retake']['retake_rate_pct'])


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
