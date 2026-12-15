#!/usr/bin/env python3
"""Verify native geometry audit outputs and report coverage, without target reads."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file


def report(root,smoke=None):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text());status=json.loads((root/'status.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('complete_matching_identity',summary['state']==status['state']=='complete' and summary['signature']==status['signature']==plan['signature'])
    check('complete_development_dates',set(status['completed_dates'])==set(plan['dates']) and all(2003<=int(d[:4])<=2016 for d in plan['dates']))
    check('source_code_and_design_unchanged',all(sha256_file(PROJECT/n)==h for n,h in plan['source_sha256'].items()))
    check('no_targets_or_models',not summary['aod_qa_arrays_read'] and not status['model_fit_performed'] and not summary['scientific_closure'])
    unique='all_geometry_invariants_passed' in summary
    rows=[];support_sums={};land_sums={};seen_source=None;never_source=None
    for day in plan['dates']:
        rec=root/'days'/f'{day}.json';assert sha256_file(rec)==summary['day_records_sha256'][day]
        r=json.loads(rec.read_text());assert r['signature']==plan['signature'];rows.append(r)
        if unique:
            assert r['geometry_and_pair_invariants_passed'] and r['source_identity_verified']
            for t,b in r['thresholds'].items():
                assert b['before_native_occurrences']-b['after_native_occurrences']==b['removed_native_occurrences']>=0
                assert b['remaining_native_pair_overlap']==0 and b['maximum_group_span_minutes']<=float(t)
        else:
            pairs=root/'days'/f'{day}.parquet';assert sha256_file(pairs)==r['pairs_sha256']
            f=pd.read_parquet(pairs)
            for row in f.itertuples():
                assert row.token_a[-1]==row.token_b[-1] and row.platform=={'T':'Terra','A':'Aqua'}[row.token_a[-1]]
                a=pd.to_datetime(row.token_a[:-1],format='%Y%j%H%M',utc=True);b=pd.to_datetime(row.token_b[:-1],format='%Y%j%H%M',utc=True)
                assert abs((a-b).total_seconds())/60==row.delta_minutes
            for t,b in r['thresholds'].items():
                sub=f[f.delta_minutes<=float(t)]
                assert len(sub)==b['tested_pairs'] and int((sub.overlap_native_positions>0).sum())==b['positive_pairs']
                assert int(sub.overlap_native_positions.sum())==b['overlap_native_pair_occurrences']
            support=PROJECT/plan['grid_source']/'days'/day/'daily_support.npz';assert sha256_file(support)==r['support_sha256']
            with np.load(support,allow_pickle=False) as z:
                src=z['native_pixel_count']>0;geom=z['geometry_present'];obs=z['retrieval_present'];valid=~z['spatial_exclusion']
                masks={'source_absent':~src&valid,'source_present_geometry_absent':src&~geom&valid,
                       'geometry_present_retrieval_missing':geom&~obs&valid,'observed':obs&valid}
                if seen_source is None:
                    from global_land_mask import globe
                    lat,lon=np.meshgrid(z['lat'],z['lon'],indexing='ij');land=globe.is_land(lat,lon)
                    seen_source=src.copy();never_source=~src&valid
                else:seen_source|=src;never_source&=~src&valid
                for k,m in masks.items():
                    assert int(m.sum())==r['support_counts'][k]
                    support_sums[k]=support_sums.get(k,0)+int(m.sum());land_sums[k]=land_sums.get(k,0)+int((m&land).sum())
            if smoke and (smoke/'days'/f'{day}.json').exists():
                old=json.loads((smoke/'days'/f'{day}.json').read_text())
                assert all(r[k]==old[k] for k in ['thresholds','support_counts','geometry_native_occurrences'])
                pd.testing.assert_frame_equal(f,pd.read_parquet(smoke/'days'/f'{day}.parquet'))
    check('daily_checksums_and_arithmetic',True)
    totals={}
    for t in rows[0]['thresholds']:
        totals[t]={k:(max(r['thresholds'][t][k] for r in rows) if k=='maximum_group_span_minutes' else sum(r['thresholds'][t][k] for r in rows)) for k in rows[0]['thresholds'][t]}
    check('pooled_counts_match_daily',totals==summary['thresholds'])
    if unique:check('all_ownership_and_union_invariants',summary['all_geometry_invariants_passed'])
    else:check('support_totals_match',all(n==summary['support_counts'][k] for k,n in support_sums.items()))
    result={'state':'passed','checks':checks,'days':len(rows),'thresholds':totals,
            'source_summary_sha256':sha256_file(root/'summary.json'),'script_sha256':sha256_file(Path(__file__)),
            'completed_utc':datetime.now(timezone.utc).isoformat(),'scientific_closure':False}
    if not unique:
        result.update(support_cell_days=support_sums,land_support_cell_days=land_sums,
                      cells_without_native_source_on_all_audited_dates=int(never_source.sum()),
                      land_cells_without_native_source_on_all_audited_dates=int((never_source&land).sum()),
                      coverage_interpretation='Source absent means no native centre from the supplied tiles at that grid cell. It is not necessarily a missing file, cloud or failed download. The land mask is a grid-centre ancillary classifier. No clock is invented for source/geometry absence.')
    atomic_json(root/'completion_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['script_sha256','source_summary_sha256']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--smoke',type=Path)
    a=p.parse_args();report(a.root,a.smoke)
