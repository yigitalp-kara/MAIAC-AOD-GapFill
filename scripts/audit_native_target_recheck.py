#!/usr/bin/env python3
"""Verify native target recheck outputs and report descriptive development metrics."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.orbit_grid_builder import verify_catalog
from src.revision.time_alignment_experiment import point_metrics


def audit(root):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text());status=json.loads((root/'status.json').read_text());checks={}
    def check(name,value):
        checks[name]=bool(value)
        if not value:raise ValueError(name)
    check('complete_identity',status['state']==summary['state']=='complete' and status['signature']==summary['signature']==plan['signature'])
    signed={k:v for k,v in plan.items() if k!='signature'}
    check('plan_signature',hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()==plan['signature'])
    check('source_and_code_hashes',all(sha256_file(PROJECT/n)==h for n,h in plan['source_sha256'].items()))
    check('all_planned_development_dates',set(plan['dates'])==set(status['completed_dates'])==set(summary['day_manifest_sha256']) and all(2003<=int(d[:4])<=2016 for d in plan['dates']))
    check('original_protocol_preserved',sha256_file(PROJECT/'config/revision_protocol.json')=='a82e2291e7cdf0e1fb6ca5036e1055340a2adf3bb136bb319c5f8227c68bd0e3')
    records=[];all_predictions=[];all_accounting=[]
    catalog=PROJECT/plan['reference_source'];training=PROJECT/plan['training_source']
    training_summary=json.loads((training/'summary.json').read_text())
    for day in plan['dates']:
        folder=root/'days'/day
        assert sha256_file(folder/'manifest.json')==summary['day_manifest_sha256'][day]
        record=json.loads((folder/'manifest.json').read_text());records.append(record)
        assert record['date']==day and record['signature']==plan['signature'] and record['all_raw_support_and_sample_checks_passed']
        assert all(sha256_file(folder/n)==h for n,h in record['output_sha256'].items())
        _,identities=verify_catalog(day,catalog);assert identities==record['source_identities']
        assert sha256_file(training/'days'/day/'manifest.json')==training_summary['day_manifest_sha256'][day]==record['training_manifest_sha256']
        tm=json.loads((training/'days'/day/'manifest.json').read_text())
        for name in ['samples.parquet','fragment_support.npz']:
            assert sha256_file(training/'days'/day/name)==tm['output_sha256'][name]
        accounting=pd.read_parquet(folder/'reference_accounting.parquet');all_accounting.append(accounting)
        pred=pd.read_parquet(folder/'predictions.parquet')
        raw=pd.read_parquet(folder/'raw_grid_checks.parquet')
        common=pd.read_parquet(folder/'training_sample_checks.parquet')
        assert len(accounting)==record['reference_rows'] and accounting.reserved_reference.sum()==record['reserved_reference_rows']
        assert len(raw)==record['grid_support_checks'] and len(common)==record['sample_row_comparisons'] and len(pred)==record['prediction_rows']
        assert (raw.geometry_native_pixels>=raw.observed_native_pixels).all() and (raw.observed_native_pixels>=0).all()
        assert np.array_equal(np.isfinite(raw.maiac_aod.to_numpy(float)),raw.observed_native_pixels>0)
        with np.load(training/'days'/day/'fragment_support.npz',allow_pickle=False) as z:
            support={t:(g,o) for t,g,o in zip(z['tokens'],z['geometry'],z['observed'])}
            for token,b in raw.groupby('orbit_token'):
                ids=b.flat_grid_index.to_numpy(dtype=int)
                if token not in support:
                    assert not b.geometry_native_pixels.any();continue
                g,o=support[token]
                assert np.array_equal(np.unpackbits(g,bitorder='little')[ids],b.geometry_native_pixels>0)
                assert np.array_equal(np.unpackbits(o,bitorder='little')[ids],b.observed_native_pixels>0)
        sampled=pd.read_parquet(training/'days'/day/'samples.parquet',columns=['orbit_token','flat_grid_index','geometry_native_pixels','observed_native_pixels','maiac_aod'])
        expected=raw.merge(sampled,on=['orbit_token','flat_grid_index'],suffixes=('_raw','_stored'),validate='many_to_one')
        pd.testing.assert_frame_equal(common,expected)
        assert all(np.array_equal(common[k+'_raw'],common[k+'_stored']) for k in ['geometry_native_pixels','observed_native_pixels'])
        assert np.allclose(common.maiac_aod_raw.to_numpy(float),common.maiac_aod_stored.to_numpy(float),rtol=1e-6,atol=2e-7,equal_nan=True)
        if len(pred):
            keys=['date','AERONET_Site','platform','overpass_utc'];eligible=accounting[~accounting.reserved_reference]
            counts=pred.groupby(keys).size().reset_index(name='n')
            assert counts.n.eq(14).all() and len(counts)==len(eligible)
            assert not pred.duplicated(keys+['support','minimum_native_support']).any()
            original=pd.read_parquet(catalog/'days'/f'{day}.parquet',columns=keys+['aeronet_n','aeronet_aod550','station_geometry_covered'],filters=[('AERONET_Site','in',eligible.AERONET_Site.unique().tolist())])
            ref=pred[keys+['aeronet_n','aeronet_aod550','station_geometry_covered']].drop_duplicates()
            pd.testing.assert_frame_equal(ref.sort_values(keys).reset_index(drop=True),original.sort_values(keys).reset_index(drop=True))
            forbidden=set(accounting.loc[accounting.reserved_reference,'AERONET_Site'])
            assert not pred.AERONET_Site.isin(forbidden).any()
            all_predictions.append(pred)
    check('daily_hashes_sources_and_counts',True)
    check('cropped_geometry_retrieval_matches_full_fragments',True)
    check('native_counts_means_match_all_intersecting_training_samples',True)
    check('reserved_references_excluded_from_scientific_outputs',True)
    check('reference_clocks_values_and_factorial_preserved',True)
    check('pooled_totals',all(sum(r[k] for r in records)==summary[k] for k in ['reference_rows','eligible_reference_rows','reserved_reference_rows','grid_support_checks','sample_row_comparisons','distinct_sample_rows_checked','prediction_rows']))
    check('no_model_fit_or_scientific_closure',not summary['model_fit_performed'] and not summary['scientific_closure'])
    f=pd.concat(all_predictions,ignore_index=True);f.to_parquet(root/'station_predictions.parquet',index=False)
    accounting=pd.concat(all_accounting,ignore_index=True);accounting.to_parquet(root/'reference_accounting.parquet',index=False)
    keys=['date','AERONET_Site','platform','overpass_utc','minimum_native_support']
    finite=np.isfinite(f.prediction)&np.isfinite(f.aeronet_aod550)
    f['common_all_supports']=finite.groupby([f[k] for k in keys]).transform('all')
    metric_rows=[]
    for (support,minimum),block in f.groupby(['support','minimum_native_support']):
        for policy in ['available','all_support_common']:
            use=np.isfinite(block.prediction)&np.isfinite(block.aeronet_aod550)
            if policy=='all_support_common':use &= block.common_all_supports
            regimes=[('all',np.ones(len(block),bool)),('complete_neighbourhood',block.complete_25km_grid_neighbourhood),
                     ('boundary_truncated',~block.complete_25km_grid_neighbourhood),('revised_centre_present',block.revised_centre_geometry),
                     ('revised_centre_absent',~block.revised_centre_geometry),('aod_le_0.2',block.aeronet_aod550<=.2),
                     ('aod_0.2_0.8',(block.aeronet_aod550>.2)&(block.aeronet_aod550<=.8)),('aod_gt_0.8',block.aeronet_aod550>.8)]
            for name,selection in regimes:
                chosen=block[use & selection]
                m=point_metrics(chosen.aeronet_aod550,chosen.prediction) if len(chosen) else {'n':0,'rmse':np.nan,'mae':np.nan,'bias':np.nan,'pearson_r':np.nan,'r2':np.nan}
                metric_rows.append({'support':support,'minimum_native_support':minimum,'sample':policy,'stratum':name,'days':chosen.date.nunique(),'stations':chosen.AERONET_Site.nunique(),**m})
    pd.DataFrame(metric_rows).to_parquet(root/'descriptive_metrics.parquet',index=False)
    report={'state':'passed','checks':checks,'completed_utc':datetime.now(timezone.utc).isoformat(),
            'summary_sha256':sha256_file(root/'summary.json'),'audit_script_sha256':sha256_file(Path(__file__)),
            'days':summary['days'],'full_reference_calendar':summary['full_reference_calendar'],
            'grid_support_checks':summary['grid_support_checks'],'distinct_sample_rows_checked':summary['distinct_sample_rows_checked'],
            'reserved_reference_rows':summary['reserved_reference_rows'],'eligible_reference_rows':summary['eligible_reference_rows'],
            'outputs_sha256':{n:sha256_file(root/n) for n in ['station_predictions.parquet','reference_accounting.parquet','descriptive_metrics.parquet']},
            'scientific_closure':False,'model_fit_performed':False,'limitations':plan['limitations']}
    atomic_json(root/'completion_audit.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['outputs_sha256','limitations']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);audit(p.parse_args().root.resolve())
