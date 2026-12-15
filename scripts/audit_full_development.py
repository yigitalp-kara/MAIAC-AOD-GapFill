#!/usr/bin/env python3
"""Completion audit for full-development samples, masks and exclusion policy."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import SHAPE,atomic_json,sha256_file
from src.revision.full_development import verify_complete,check_day_tables
from src.revision.native_collocation import parse_orbit_timestamps


def main(root):
    plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text());summary=json.loads((root/'summary.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('complete_matching_signature',status['state']==summary['state']=='complete' and status['signature']==summary['signature']==plan['signature'])
    check('all_planned_dates_completed',set(status['completed_dates'])==set(plan['dates'])==set(summary['day_manifest_sha256']))
    check('inputs_and_code_unchanged',all(sha256_file(PROJECT/n)==h for n,h in {**plan['source_sha256'],**plan['input_sha256']}.items()))
    check('original_protocol_unchanged',sha256_file(PROJECT/'config/revision_protocol.json')=='a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    check('no_model_fit_or_final_test',not status['model_fit_performed'] and not status['final_test_values_opened'] and not summary['scientific_closure'])
    base=PROJECT/plan['calendar_design'];calendar=pd.read_csv(base/'calendar.csv').set_index('date')
    check('development_phase_only',(calendar.loc[plan['dates'],'phase']=='development').all())
    with np.load(base/'spatial_masks.npz',allow_pickle=False) as z:
        exclusions={p:z['primary_excluded' if p=='primary' else p+'_excluded'].ravel() for p in plan['pools']};lat=z['lat'];lon=z['lon']
    old=PROJECT/plan['verified_development_run'];old_summary=json.loads((old/'summary.json').read_text());rows=[];matched=[];weather_summaries=[]
    for index,day in enumerate(plan['dates'],1):
        folder=root/'days'/day;check_hash=sha256_file(folder/'manifest.json')
        assert check_hash==summary['day_manifest_sha256'][day]
        r=verify_complete(folder,plan['signature']);rows.append(r)
        assert r['phase_eligible']==bool(calendar.loc[day,'phase_eligible'])
        missing=calendar.loc[day,'missing_tiles'];missing='' if pd.isna(missing) else missing
        assert r['missing_tiles']==missing and r['source_files']==int(calendar.loc[day,'raw_files'])
        train=pd.read_parquet(folder/'samples.parquet');weather=pd.read_parquet(folder/'weather.parquet')
        sampling=json.loads((folder/'sampling.json').read_text())
        with np.load(folder/'daily_support.npz',allow_pickle=False) as support,np.load(folder/'fragment_support.npz',allow_pickle=False) as fragment:
            audit=check_day_tables(train,weather,support,fragment,sampling,exclusions,plan,r['phase_eligible'])
            assert all(audit['checks'].values())
        for table in [train,weather]:
            assert set(table.date)<={day}
            ids=table.flat_grid_index.to_numpy(dtype=int)
            assert np.allclose(table.lat,lat[ids//SHAPE[1]]) and np.allclose(table.lon,lon[ids%SHAPE[1]])
            for token,b in table.groupby('orbit_token'):
                stamp,platform,_=parse_orbit_timestamps(token,1)[0]
                assert (b.overpass_utc_ns==stamp.value).all() and (b.platform_terra==(platform=='Terra')).all()
        wx=json.loads((folder/'weather_summary.json').read_text())
        assert wx['sample']==sampling['weather']
        for v,value in wx['means'].items():
            assert (value is None and not len(weather)) or np.isclose(value,weather[v].mean(),rtol=1e-7,atol=1e-9)
        weather_summaries.append({'date':day,'phase_eligible':r['phase_eligible'],'N':sampling['weather']['N'],'n':sampling['weather']['n'],**wx['means']})
        if day in old_summary['day_manifests_sha256']:
            previous=old/'days'/day;assert sha256_file(previous/'manifest.json')==old_summary['day_manifests_sha256'][day]
            rec=json.loads((previous/'manifest.json').read_text());assert sha256_file(previous/'samples.parquet')==rec['output_sha256']['samples.parquet']
            reference=pd.read_parquet(previous/'samples.parquet');cols=list(reference.columns)
            rank_cols=[c for c in cols if c.startswith('rank_')]
            natural=train[train[rank_cols].max(axis=1)>0][cols]
            order=['orbit_token','flat_grid_index']
            pd.testing.assert_frame_equal(natural.sort_values(order).reset_index(drop=True),reference.sort_values(order).reset_index(drop=True))
            matched.append(day)
        if index%100==0:print(f'AUDITED {index}/{len(plan["dates"])} days',flush=True)
    check('all_daily_artifacts_rechecked',True)
    check('source_shortages_and_purges_match_calendar',True)
    check('targets_and_weights_excluded_correctly',True)
    check('bitpacked_fragment_and_daily_support_agree',True)
    check('geometry_weather_sampling_independent_of_target',True)
    check('sample_grid_platform_time_identities',True)
    check('natural_samples_match_all_available_development_references',len(matched)==len(set(plan['dates'])&set(old_summary['day_manifests_sha256'])))
    check('pooled_totals',all(sum(r[k] for r in rows)==summary[k] for k in ['geometry_rows_processed','training_rows','weather_rows','output_data_bytes']) and sum(r['phase_eligible'] for r in rows)==summary['eligible_days'])
    pd.DataFrame(weather_summaries).sort_values('date').to_csv(root/'weather_summaries.csv',index=False)
    report={'state':'passed','checks':checks,'days':len(rows),'eligible_days':summary['eligible_days'],
            'full_development_calendar':set(plan['dates'])==set(calendar.index[calendar.phase=='development']),
            'natural_reference_days_matched':len(matched),'training_rows':summary['training_rows'],'weather_rows':summary['weather_rows'],
            'output_data_bytes':summary['output_data_bytes'],'summary_sha256':sha256_file(root/'summary.json'),
            'weather_summaries_sha256':sha256_file(root/'weather_summaries.csv'),'audit_script_sha256':sha256_file(Path(__file__)),
            'completed_utc':datetime.now(timezone.utc).isoformat(),'model_fit_performed':False,'scientific_closure':False}
    atomic_json(root/'completion_audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();main(a.root)
