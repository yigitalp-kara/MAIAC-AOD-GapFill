#!/usr/bin/env python3
"""Independent principal final estimand and paired-date report verification from raw scoreboard rows."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'src'))
from revision.build_daily_features import sha256_file,atomic_json
R=P/'results/rebuild_2026_12_08';F=R/'final_evaluation_v1';O=R/'final_reports_v1'
C=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']
def work(day):
    root=F/'days'/day;result=[]
    for kind,file,tasks,y in [('masked','masked',['real'],'maiac_aod'),('fragment','ground_fragments',['actual_gap','station_mask_observed'],'aeronet_aod550'),('daily','ground_daily',['any_gap'],'aeronet_aod550')]:
        a=pd.read_parquet(root/(file+'.parquet'))
        if not len(a):continue
        a=a[a.minimum_native.eq(1)]
        a=a[a.pool.eq('primary')] if kind=='masked' else a[a.primary]
        for t in tasks:
            if t=='real':g=a[a.arm.isin(['calendar','weather'])]
            elif t=='actual_gap':g=a[a.task.eq(t)]
            elif t=='station_mask_observed':g=a[a.task.eq('station_mask') & a.observed_native_pixels.ge(1)]
            else:g=a[a.missing_geometry_fraction.gt(0)]
            if not len(g):continue
            z=pd.DataFrame({k:(g['p_'+k]-g[y])**2 for k in C})
            if t=='station_mask_observed':z['raw_maiac']=(g.maiac_aod-g[y])**2
            if t=='any_gap':z['cams_unblended']=(g.p_cams_unblended-g[y])**2
            for k in ['pi90','pi95']:
                z[k]=(abs(g.p_selected-g[y])<=g[k+'_half_width']).where(g[k+'_half_width'].notna())
            if kind=='masked':x=z.groupby([g.arm,g.case_id]).mean().groupby(level=0).mean().mean()
            else:x=z.groupby(g.site).mean().mean()
            result.append(dict(date=day,kind=kind,task=t,rows=len(g),**x.to_dict()))
    return result
def main():
    s=json.loads((O/'summary.json').read_text());q=json.loads((F/'summary.json').read_text());p=json.loads((O/'plan.json').read_text())
    for n,h in s['output_sha256'].items():assert sha256_file(O/n)==h,n
    assert sha256_file(F/'summary.json')==p['source_summary_sha256'] and q['signature']==s['source_signature']
    with ProcessPoolExecutor(max_workers=16) as e:
        a=pd.DataFrame([row for v in e.map(work,p['dates'],chunksize=5) for row in v])
    m=pd.read_parquet(O/'metrics.parquet').query("period=='all' and pool=='primary' and minimum_native==1 and stratum=='all' and weighting=='equal_date'")
    u=pd.read_parquet(O/'paired_date_intervals.parquet').query("pool=='primary' and minimum_native==1 and stratum=='all' and weighting=='equal_date'")
    n=0;boot=0
    for (kind,task),g in a.groupby(['kind','task']):
        f=m[(m.kind==kind)&(m.task==task)].set_index('candidate')
        ids=list(f.index);agg=g[ids].mean()
        np.testing.assert_allclose(f.rmse,np.sqrt(agg),rtol=1e-12,atol=1e-12)
        assert (f.sample_rows==g.rows.sum()).all() and (f.represented_dates==len(g)).all()
        for k in ['pi90','pi95']:
            if g[k].notna().any():np.testing.assert_allclose(f.loc['selected',k+'_coverage'],g[k].mean(),atol=1e-12)
        full=g.set_index('date').reindex(p['dates']);mat=full[ids].to_numpy(float);den=full.rows.notna().to_numpy()
        for method in ['utc_date','moving_block_28_days']:
            ix=np.load(O/(method+'_draws.npz'))['indices'];out=[]
            for batch in np.array_split(ix,50):
                d=den[batch].sum(axis=1);out.append(np.sqrt(np.nansum(mat[batch],axis=1)/d[:,None]))
            sm=np.concatenate(out);dif=sm[:,[ids.index('selected')]]-sm
            lohi=np.quantile(dif,[.025,.975],axis=0)
            v=u[(u.kind==kind)&(u.task==task)&(u.method==method)].set_index('reference').loc[ids]
            np.testing.assert_allclose(v[['difference_ci_lower','difference_ci_upper']].to_numpy(),lohi.T,atol=1e-12,rtol=1e-12);boot+=len(ids)
        n+=len(ids)
    v=dict(state='passed',dates=len(p['dates']),independent_principal_candidate_metrics=n,independent_paired_intervals=boot,score_summary_sha256=sha256_file(F/'summary.json'),report_summary_sha256=sha256_file(O/'summary.json'),model_changed=False)
    atomic_json(O/'independent_main_results_audit.json',v);print(json.dumps(v),flush=True)
if __name__=='__main__':main()
