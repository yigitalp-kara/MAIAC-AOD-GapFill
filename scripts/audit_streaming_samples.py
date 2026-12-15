#!/usr/bin/env python3
"""Check sampled features, exact reservoir accounting and unchanged coverage."""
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
from src.revision.native_collocation import parse_orbit_timestamps
from src.models.model_registry import get_feature_lists


def audit(root,smoke=None):
    plan=json.loads((root/'plan.json').read_text());status=json.loads((root/'status.json').read_text());summary=json.loads((root/'summary.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('complete_matching_identity',status['state']==summary['state']=='complete' and status['signature']==summary['signature']==plan['signature'])
    check('inputs_and_source_unchanged',all(sha256_file(PROJECT/n)==h for n,h in {**plan['source_sha256'],**plan['input_sha256']}.items()))
    check('all_development_dates',set(status['completed_dates'])==set(plan['dates']) and all(2003<=int(x[:4])<=2016 for x in plan['dates']))
    check('no_model_or_final_test',not status['model_fit_performed'] and not status['final_test_values_opened'] and not summary['scientific_closure'])
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:
        excluded={n:z['primary_excluded' if n=='primary' else n+'_excluded'].ravel() for n in plan['pools']};lat=z['lat'];lon=z['lon']
    records=[];total_bytes=0
    for day in plan['dates']:
        folder=root/'days'/day;manifest=folder/'manifest.json'
        assert sha256_file(manifest)==summary['day_manifests_sha256'][day]
        rec=json.loads(manifest.read_text());records.append(rec)
        assert rec['signature']==plan['signature']
        for name,h in rec['output_sha256'].items():assert sha256_file(folder/name)==h
        f=pd.read_parquet(folder/'samples.parquet');ids=f.flat_grid_index.to_numpy();total_bytes+=sum((folder/n).stat().st_size for n in rec['output_sha256'])
        assert len(f)==rec['saved_sample_rows'] and not f.duplicated(['date','orbit_token','flat_grid_index']).any()
        assert set(f.date)=={day} and f.maiac_aod.notna().all() and (f.training_eligible==1).all() and not excluded['primary'][ids].any()
        assert np.isfinite(f[get_feature_lists()['all_derived']].to_numpy()).all()
        assert np.allclose(f.residual,f.maiac_aod-f.cams_aod550,equal_nan=False)
        assert np.allclose(f.lat,lat[ids//SHAPE[1]]) and np.allclose(f.lon,lon[ids%SHAPE[1]])
        assert (f.observed_native_pixels<=f.geometry_native_pixels).all() and (f.observed_native_pixels>0).all()
        for token,b in f.groupby('orbit_token'):
            stamp,platform,_=parse_orbit_timestamps(token,1)[0]
            assert (b.overpass_utc_ns==stamp.value).all() and (b.platform_terra==(platform=='Terra')).all()
        ranknames=[]
        for name,b in rec['populations'].items():
            pool,minimum=name.rsplit('_n',1);rank=f['rank_'+name];ranknames.append('rank_'+name)
            selected=rank>0;assert int(selected.sum())==b['n']==min(plan['reservoir_cap'],b['N'])
            assert set(rank[selected])==set(range(1,b['n']+1)) and not excluded[pool][ids[selected]].any()
            assert (f.loc[selected,'observed_native_pixels']>=int(minimum)).all()
            if b['N']:
                assert np.isclose(b['inclusion_probability'],b['n']/b['N']) and np.isclose(b['inverse_probability_weight'],b['N']/b['n'])
            else:assert b['inclusion_probability'] is None and b['inverse_probability_weight'] is None
            for cap in plan['nested_stage_caps_per_day'].values():assert int(((rank>0)&(rank<=cap)).sum())==min(cap,b['N'])
        assert (f[ranknames].max(axis=1)>0).all()
        with np.load(folder/'daily_support.npz',allow_pickle=False) as z:
            assert np.array_equal(z['spatial_exclusion'].ravel(),excluded['primary'])
            assert not (z['retrieval_present']&~z['retrieval_present_before_ownership']).any()
            assert not (z['retrieval_present']&~z['geometry_present']).any()
            before=z['retrieval_present_before_ownership'];after=z['retrieval_present'];valid=~z['spatial_exclusion']
            assert int((before&~after&valid).sum())==rec['observed_cell_days_lost_after_ownership']
            assert int((before&valid).sum())==rec['observed_cell_days_before_ownership']
            oldroot=PROJECT/'results/rebuild_2026_12_05/orbit_grid_development_v1/days'/day
            oldmeta=json.loads((oldroot/'manifest.json').read_text())
            assert sha256_file(oldroot/'daily_support.npz')==oldmeta['output_sha256']['daily_support.npz']
            with np.load(oldroot/'daily_support.npz',allow_pickle=False) as old:
                assert np.array_equal(old['native_pixel_count'],z['native_pixel_count'])
                assert np.array_equal(old['geometry_present'],z['geometry_present'])
                assert np.array_equal(old['retrieval_present'],before)
        if smoke and (smoke/'days'/day/'samples.parquet').exists():
            pd.testing.assert_frame_equal(f,pd.read_parquet(smoke/'days'/day/'samples.parquet'))
    for name in ['geometry_rows_processed','saved_sample_rows','observed_cell_days_lost_after_ownership','observed_cell_days_before_ownership']:
        check('pooled_'+name,sum(r[name] for r in records)==summary[name])
    for name in ['all_day_checksums','unique_valid_targets','all_42_predictors_finite','time_platform_and_grid_identity','exact_pool_sizes_and_probability_weights','nested_stage_caps','all_station_region_and_fold_exclusions','geometry_and_source_coverage_preserved','before_ownership_matches_original_grid','retrieval_loss_explicit']:
        check(name,True)
    result={'state':'passed','checks':checks,'days':len(records),'sample_rows':summary['saved_sample_rows'],
            'output_data_bytes':total_bytes,'summary_sha256':sha256_file(root/'summary.json'),
            'script_sha256':sha256_file(Path(__file__)),'completed_utc':datetime.now(timezone.utc).isoformat(),
            'model_fit_performed':False,'scientific_closure':False}
    atomic_json(root/'completion_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--smoke',type=Path)
    a=p.parse_args();audit(a.root,a.smoke)
