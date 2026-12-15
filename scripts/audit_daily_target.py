#!/usr/bin/env python3
"""Verify completed daily composition outputs and describe coverage limits."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def main(root, smoke):
    plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text())
    summary=json.loads((root/'summary.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('complete_signatures',status['state']==summary['state']=='complete' and
          status['signature']==summary['signature']==plan['signature'])
    check('complete_development_calendar',set(status['completed_dates'])==set(plan['dates']) and
          all(2003<=int(d[:4])<=2016 for d in plan['dates']))
    check('no_fit_selection_or_final_test',not any(status[k] for k in ['model_fit_performed','target_selected','final_test_values_opened','scientific_reviewer_closure']))
    check('source_fingerprints',all(sha256_file(PROJECT/k)==v for k,v in plan['source_sha256'].items()))
    check('source_audit_unchanged',sha256_file(PROJECT/plan['source']/'completion_audit.json')==plan['source_audit_sha256'])
    frames=[]
    for day in plan['dates']:
        r=json.loads((root/'days'/f'{day}.json').read_text());p=root/'days'/f'{day}.parquet'
        assert r['signature']==plan['signature'] and sha256_file(p)==r['parquet_sha256']
        assert r['source_sha256']==plan['day_sha256'][day]==sha256_file(PROJECT/plan['source']/'days'/f'{day}.parquet')
        f=pd.read_parquet(p);assert len(f)==r['rows'];frames.append(f)
    check('all_daily_source_and_output_checksums',True)
    f=pd.concat(frames,ignore_index=True)
    pd.testing.assert_frame_equal(f,pd.read_parquet(root/'station_days.parquet'))
    check('combined_equals_daily',True)
    keys=['date','AERONET_Site','support','pixel_policy','temporal_rule']
    check('factorial_complete',(f.groupby(['date','AERONET_Site']).size()==len(plan['variants'])*len(plan['supports'])*len(plan['pixel_policies'])*len(plan['temporal_rules'])).all())
    check('unique_results',not f.duplicated(keys+['variant']).any())
    check('reference_independent_of_variant',(f.groupby(keys).reference_aod550.nunique(dropna=False)==1).all())
    check('geometry_independent_of_variant',(f.groupby(keys)[['required_passes','required_platforms','terra_geometry_weight','aqua_geometry_weight']].nunique(dropna=False)==1).all().all())
    check('missing_passes_not_hidden',f.loc[f.available_passes<f.required_passes,'prediction'].isna().all())
    check('absent_geometry_not_invented',f.loc[f.required_passes==0,['prediction','reference_aod550','available_passes_diagnostic']].isna().all().all())
    check('missing_reference_not_renormalized',f.loc[~f.reference_complete,'reference_aod550'].isna().all())
    check('valid_weights',f.available_geometry_weight.between(0,1+1e-12).all())
    has_geometry=f.required_passes>0
    check('platform_weights_sum_one',np.allclose((f.terra_geometry_weight+f.aqua_geometry_weight)[has_geometry],1))
    check('complete_predictions_equal_available_diagnostic',np.allclose(f.loc[f.prediction_complete,'prediction'],f.loc[f.prediction_complete,'available_passes_diagnostic']))
    check('summary_counts',summary['rows']==len(f) and summary['station_days']==len(f[['date','AERONET_Site']].drop_duplicates()))
    if smoke:
        old=pd.read_parquet(smoke/'station_days.parquet');new=f[f.date.isin(old.date.unique())]
        order=keys+['variant']
        pd.testing.assert_frame_equal(new.sort_values(order).reset_index(drop=True),old.sort_values(order).reset_index(drop=True))
        check('smoke_outputs_unchanged',True)
        evidence=json.loads((smoke/'verification.json').read_text())
        check('independent_arithmetic_smoke_passed',evidence['state']=='passed' and all(evidence['checks'].values()))
    equal=f[(f.variant=='equal')&(f.pixel_policy=='method_available_pixels')]
    diagnostics=[]
    for (support,rule),b in equal.groupby(['support','temporal_rule']):
        partial=b[(b.available_passes>0)&~b.prediction_complete&b.reference_complete]
        error=partial.available_passes_diagnostic-partial.reference_aod550
        diagnostics.append({'support':support,'temporal_rule':rule,'partial_only_full_reference_days':len(partial),
            'missing_geometry_mass_median':float(partial.missing_geometry_weight.median()) if len(partial) else None,
            'partial_only_diagnostic_rmse':float(np.sqrt(np.mean(error**2))) if len(partial) else None,
            'interpretation':'Selected partial-pass diagnostic against full pass-time reference; different from the complete-case sample and not a reconstruction.'})
    report={'state':'passed','checks':checks,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'days':len(plan['dates']),'station_days':summary['station_days'],'rows':len(f),
        'partial_pass_diagnostics':diagnostics,'scientific_closure':False,'target_selected':False,
        'script_sha256':sha256_file(Path(__file__)),
        'outputs_sha256':{n:sha256_file(root/n) for n in ['station_days.parquet','metrics.csv','coverage.csv','summary.json']}}
    atomic_json(root/'completion_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['partial_pass_diagnostics','outputs_sha256']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--smoke',type=Path)
    a=p.parse_args();main(a.root,a.smoke)
