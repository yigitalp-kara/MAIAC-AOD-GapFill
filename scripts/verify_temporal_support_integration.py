#!/usr/bin/env python3
"""Real-data integration checks, not model performance or a tuning experiment."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,sha256_file
from src.revision.full_development import now
from src.revision.full_record_design import seed_for
from src.revision.temporal_support import retained_support,sample_mask_targets,nearest_distance_km


def main(out):
    if out.exists():raise FileExistsError(out)
    day='2003-01-05'
    compact=PROJECT/'results/rebuild_2026_12_06/tuning_preparation_development_check_v2'
    masks=PROJECT/'results/rebuild_2026_12_06/benchmark_masks_development_v1'
    identities={}
    for root in [compact,masks]:
        audit=json.loads((root/'completion_audit.json').read_text());summary=json.loads((root/'summary.json').read_text())
        assert audit['state']=='passed' and all(audit['checks'].values()) and sha256_file(root/'summary.json')==audit['summary_sha256']
        folder=root/'days'/day;manifest=json.loads((folder/'manifest.json').read_text())
        assert sha256_file(folder/'manifest.json')==summary['day_manifest_sha256'][day]
        for name,h in manifest['output_sha256'].items():assert sha256_file(folder/name)==h
        identities[str(root.relative_to(PROJECT))]={'audit_sha256':sha256_file(root/'completion_audit.json'),'manifest_sha256':sha256_file(folder/'manifest.json')}
    folder=compact/'days'/day;target=pd.read_parquet(folder/'targets.parquet')
    with np.load(folder/'fragment_support.npz',allow_pickle=False) as z:
        tokens=z['tokens'].copy();supports={1:z['observed'].copy(),5:z['observed_n5'].copy()}
    with np.load(folder/'daily_support.npz',allow_pickle=False) as z:allowed=~z['spatial_exclusion'].ravel()
    allowed_packed=np.packbits(allowed,bitorder='little')
    cases=pd.read_parquet(masks/'days'/day/'cases.parquet')
    choose=pd.concat([cases[cases.arm=='calendar'].head(1),cases[cases.arm=='weather'].head(1),cases[(cases.arm=='circle')&(cases.radius_km==10)].head(1),cases[(cases.arm=='circle')&(cases.radius_km==400)].head(1)])
    with np.load(masks/'days'/day/'masks.npz',allow_pickle=False) as z:mask_map=dict(zip(z['case_ids'],z['masks']))
    parsed={str(t):pd.to_datetime(str(t)[:-1],format='%Y%j%H%M',utc=True) for t in tokens}
    budget=256;frames=[];independent_queries=0;case_counts=[]
    for case in choose.itertuples():
        mask=mask_map[case.case_id];masked=np.unpackbits(mask,bitorder='little').astype(bool)
        for minimum in [1,5]:
            selected,meta=sample_mask_targets(target,mask,allowed,minimum,budget,seed_for(20261205,'support-integration',day,case.case_id,minimum))
            base=(target.observed_native_pixels>=minimum).to_numpy();ids=target.flat_grid_index.to_numpy(dtype=int)
            assert meta['N']==int((base & masked[ids] & allowed[ids]).sum())
            case_counts.append({'case_id':case.case_id,'minimum_native_pixels':minimum,**meta})
            for window in [0,10,30]:
                for token,b in selected.groupby('orbit_token',sort=True):
                    indices,rows,union=retained_support(tokens,supports[minimum],token,mask,allowed_packed,window)
                    independently_selected=[str(t) for t in tokens if str(t)[-1]==token[-1] and parsed[str(t)].date()==parsed[token].date() and abs((parsed[str(t)]-parsed[token]).total_seconds())<=window*60]
                    assert list(tokens[indices])==independently_selected
                    expected=base & target.orbit_token.isin(independently_selected).to_numpy() & ~masked[ids] & allowed[ids]
                    si=np.flatnonzero(np.unpackbits(union,bitorder='little'))
                    assert np.array_equal(si,np.unique(ids[expected]))
                    qi=b.flat_grid_index.to_numpy(dtype=int);qlat,qlon=LAT[qi//SHAPE[1]],LON[qi%SHAPE[1]]
                    slat,slon=LAT[si//SHAPE[1]],LON[si%SHAPE[1]]
                    dist=nearest_distance_km(qlat,qlon,slat,slon)
                    # Independently evaluate the first query by haversine over every retained cell.
                    if len(si):
                        dlat=np.deg2rad(slat-qlat[0]);dlon=np.deg2rad(slon-qlon[0])
                        hav=np.sin(dlat/2)**2+np.cos(np.deg2rad(qlat[0]))*np.cos(np.deg2rad(slat))*np.sin(dlon/2)**2
                        exact=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1))).min()
                        assert np.isclose(dist[0],exact,rtol=1e-6,atol=2e-4)
                    else:assert np.isinf(dist).all()
                    independent_queries+=1
                    result=b[['orbit_token','flat_grid_index','sample_rank']].copy()
                    result['case_id']=case.case_id;result['minimum_native_pixels']=minimum;result['window_minutes']=window
                    result['nearest_admissible_support_km']=dist;result['support_cells']=len(si);frames.append(result)
        print('VERIFIED '+case.case_id,flush=True)
    out.mkdir(parents=True);pd.concat(frames,ignore_index=True).to_parquet(out/'distances.parquet',index=False)
    checks={name:True for name in ['input_audits_and_day_hashes','full_mask_applied_before_sampling','native_minimum_populations_exact','same_platform_date_time_windows','bitmaps_equal_independent_retained_target_rows','nearest_distance_matches_brute_force','no_support_explicit_infinity']}
    atomic_json(out/'verification.json',{'state':'passed','checks':checks,'date':day,'cases':choose.case_id.tolist(),'budget_per_case_population':budget,'population_accounting':case_counts,'independent_brute_force_queries':independent_queries,'distance_rows':sum(len(f) for f in frames),'identities':identities,'code_sha256':{n:sha256_file(PROJECT/n) for n in ['src/revision/temporal_support.py','scripts/verify_temporal_support_integration.py','config/temporal_support_v1.json']},'distance_sha256':sha256_file(out/'distances.parquet'),'completed_utc':now(),'model_fit_performed':False,'scientific_closure':False,'limitation':'Development integration check of admissible support, not model accuracy. Every fitted fusion method must use the identical mask, temporal window and geographic population; nonzero effective support additionally depends on its fitted gate/kernel.'})
    print(json.dumps({'state':'passed','distance_rows':sum(len(f) for f in frames),'independent_brute_force_queries':independent_queries}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',required=True,type=Path);a=p.parse_args();main(a.out_dir.resolve())
