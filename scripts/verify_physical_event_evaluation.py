#!/usr/bin/env python3
"""Independent coverage, CAMS risk, station bootstrap and artifact audit."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1]
root=P/'results/rebuild_2026_12_08'
out=root/'physical_event_evaluation_v1'
def read(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def req(v,m):
    if not v:raise ValueError(m)
s=read(out/'summary.json');p=read(out/'plan.json');req(s['state']=='complete_and_audited','Incomplete source')
for f,h in s['hashes'].items():req(sha(out/f)==h,'Output hash differs '+f)
cfg=read(P/'config/physical_event_catalogue_v1.json');req(sha(P/'config/physical_event_catalogue_v1.json')==p['config_sha256'],'Config changed')
# Build date -> active external cases with pandas date_range, independently of the scoring runner.
all_days=set(p['dates']);core={};expanded={}
for g in cfg['source_groups']:
    for a,b in g['intervals']:
        for dst,margin in [(core,0),(expanded,cfg['context_days_each_side'])]:
            for day in pd.date_range(pd.Timestamp(a)-pd.Timedelta(days=margin),pd.Timestamp(b)+pd.Timedelta(days=margin)):
                ds=day.strftime('%Y-%m-%d')
                if ds in all_days:dst.setdefault(ds,[]).extend(g['regions'])
req(set(expanded)==set(p['windows']),'Event days differ')
for w,dic in [('core',core),('expanded',expanded)]:
    for day in p['windows']:
        req(sorted(map(tuple,p['windows'][day][w]))==sorted(map(tuple,dic.get(day,[]))),'External event bounds differ')
# Original complete source, no candidate subsets.
ref=pd.read_parquet(root/'aeronet_tuning_inputs_v1/reference_links.parquet')
ref=ref[ref.primary_reference_eligible].copy()
req(len(ref)==49710,'Reference universe changed')
# Direct baseline errors computed from raw persisted target features, not event accumulator.
preds=[]
for day in sorted(expanded):
    x=pd.read_parquet(root/'aeronet_tuning_inputs_v1/days'/day/'features.parquet',columns=['target_id','cams_aod550'])
    x['date']=day;preds.append(x)
f=pd.concat(preds,ignore_index=True)
r=ref[ref.date.isin(expanded)].merge(f,on=['date','target_id'],validate='many_to_one')
req(len(r)==len(ref[ref.date.isin(expanded)]),'Missing aligned CAMS')
metric=pd.read_parquet(out/'event_metrics.parquet',filters=[('candidate_id','==','cams')])
cov=pd.read_parquet(out/'coverage.parquet');groups={'all':lambda y:np.ones(len(y),bool),'low_le_0.2':lambda y:y<=.2,'high_gt_0.8':lambda y:y>.8,'extreme_gt_1.5':lambda y:y>1.5}
checks=0
for w,dic in [('core',core),('expanded',expanded)]:
    valid=[]
    for day,rows in r.groupby('date'):
        # Explicit scalar station membership over the declared box union (no model-based filtering).
        keep=[any(a<=la<=b and c<=lo<=d for a,b,c,d in dic.get(day,[])) for la,lo in zip(rows.station_lat,rows.station_lon)]
        v=rows.loc[keep].copy();v['event_id']=p['windows'][day]['event_id'];valid.append(v)
    d0=pd.concat(valid)
    for n in [1,5]:
        for t in ['actual_gap','station_mask_observed']:
            d1=d0.loc[(d0.observed_native_pixels<n) if t=='actual_gap' else (d0.observed_native_pixels>=n)]
            for name,maskfun in groups.items():
                d2=d1.loc[maskfun(d1.aeronet_aod550.to_numpy())].copy();d2['sq']=(d2.cams_aod550.astype(float)-d2.aeronet_aod550)**2
                for e in [x['event_id'] for x in p['events']]+['all_events']:
                    a=d2 if e=='all_events' else d2[d2.event_id==e]
                    c=cov[(cov.minimum_native==n)&(cov.task==t)&(cov.window==w)&(cov.event_id==e)&(cov.stratum==name)].iloc[0]
                    req(c.fragments==len(a) and c.dates==a.date.nunique() and c.stations==a.site.nunique() and c.clusters==a.event_id.nunique(),'Event cohort counts differ')
                    m=metric[(metric.minimum_native==n)&(metric.task==t)&(metric.window==w)&(metric.label==e)&(metric.stratum==name)&(metric.weighting=='pooled_fragment')].iloc[0]
                    expected=np.sqrt(a.sq.mean()) if len(a) else np.nan
                    np.testing.assert_allclose(m.rmse,expected,atol=1e-12,rtol=1e-10,equal_nan=True)
                    bal=metric[(metric.minimum_native==n)&(metric.task==t)&(metric.window==w)&(metric.label==e)&(metric.stratum==name)&(metric.weighting==('equal_event_date_site_fragment' if e=='all_events' else 'equal_date_site_fragment'))].iloc[0]
                    expected2=np.sqrt(a.groupby(['event_id','date','site']).sq.mean().groupby(level=[0,1]).mean().groupby(level=[0]).mean().mean()) if len(a) else np.nan
                    np.testing.assert_allclose(bal.rmse,expected2,atol=1e-12,rtol=1e-10,equal_nan=True);checks+=1
# Check all station component counts directly from ground references and compare bootstrap outputs on the
# predeclared baseline/representative candidates using an independent explicit draw loop.
ci=pd.read_parquet(out/'paired_cluster_intervals.parquet')
checks2=0
for n in [1,5]:
    d=ref[ref.observed_native_pixels<n]
    with np.load(out/f'station_component_n{n}.npz') as z:
        for j,(name,maskfun) in enumerate(groups.items()):
            x=d.loc[maskfun(d.aeronet_aod550.to_numpy())].groupby('component').size()
            counts=np.array([x.get(c,0) for c in z['component']])
            np.testing.assert_array_equal(counts,z['count'][:,j]);good=counts>0
            N=good.sum()
            q=ci[(ci.minimum_native==n)&(ci.stratum==name)&(ci.method=='station_component_pooled')]
            req(q.represented_clusters.eq(N).all() and q.interval_available.eq(N>=30).all(),'Wrong sparse group handling')
            if N>=30:
                rng=np.random.default_rng(20261206);draw=rng.multinomial(N,np.repeat(1/N,N),size=5000)
                for cand in ['cams','rf::n5::residual_derived_without_coordinates::natural','fusion::CAMS__spatial_only_L20_a1_t1.75_d1']:
                    b=p['candidate_ids'].index('cams');k=p['candidate_ids'].index(cand);ss=z['sums'][good,j,:,0]
                    delta=np.array([np.sqrt(np.dot(row,ss[:,k])/np.dot(row,counts[good]))-np.sqrt(np.dot(row,ss[:,b])/np.dot(row,counts[good])) for row in draw])
                    h=q[q.candidate_id==cand].iloc[0]
                    np.testing.assert_allclose([h.ci95_lower,h.ci95_upper,h.one_sided95_upper],np.quantile(delta,[.025,.975,.95]),atol=1e-12,rtol=1e-10);checks2+=1
# Map integrity: each map preserves common geometry and complete-raw cells; no out-of-domain values.
maps=root/'event_map_cases_v1';ms=read(maps/'summary.json');req(ms['state']=='complete_and_audited','Map incomplete')
for c in ms['records']:
    day=c['date'];d=maps/'cases'/day;req(sha(d/'maps.npz')==c['output_sha256']['maps.npz'],'Map changed')
    with np.load(d/'maps.npz') as z:
        g=z['geometry_weight'];o=z['observed_geometry_weight'];m=z['missing_geometry_weight'];mask=z['excluded'];req(np.array_equal(g,o+m) and (g[mask]==0).all(),'Map support mismatch')
        raw=z['raw_observed_partial'];req(np.array_equal(np.isfinite(raw),o>0),'Raw availability mismatch')
        for k in ['cams_filler']+read(maps/'plan.json')['model_ids']:
            req(np.array_equal(np.isfinite(z[k]),g>0),'Map missing prediction')
            np.testing.assert_array_equal(z[k][(g>0)&(m==0)],raw[(g>0)&(m==0)])
    for name in ['field_comparison.png','field_comparison.pdf']:req((d/name).stat().st_size>0,'Missing rendered map')
result=dict(state='passed',event_coverage_and_baseline_metric_cells_checked=checks,station_bootstrap_intervals_checked=checks2,all_map_arrays_checked=len(ms['records']),source_summary_sha256=sha(out/'summary.json'),map_summary_sha256=sha(maps/'summary.json'),production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False)
(out/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
