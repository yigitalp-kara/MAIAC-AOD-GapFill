#!/usr/bin/env python3
"""Join predeclared decision evidence; report candidate eligibility and measured-cost shortlist.
This stage does not freeze a production winner."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]
ROOT=P/'results/rebuild_2026_12_08'
OUT=ROOT/'model_selection_evidence_v1'
OUT.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={}
def load(f):
    p=P/f;sources[str(f)]=sha(p);return pd.read_parquet(p)
def require(v,msg):
    if not v:raise ValueError(msg)
def get_rmse(path,n):
    d=load(path);d=d[(d.pool=='four_contexts')&(d.method=='utc_date')].copy()
    def key(r):
        if r.kind=='fusion':return 'fusion::'+r.recipe
        if r.kind=='baseline':return r.architecture
        return 'rf::n'+str(1 if n==1 else int(r.training_minimum_native))+'::'+r.architecture+'::'+r.sampling_arm
    d['candidate_id']=d.apply(key,axis=1)
    if n==1:
        x=load('results/rebuild_2026_12_07/rf_paired_uncertainty_v1/rmse_intervals.parquet')
        x=x[(x.cohort=='min_native')&(x.pool=='four_contexts')&(x.method=='utc_date')&(x.training_minimum_native==5)].copy()
        x['candidate_id']='rf::n5::'+x.architecture+'::'+x.sampling_arm
        d=pd.concat([d,x],ignore_index=True)
    require(len(d)==920 and d.candidate_id.nunique()==920,'Incomplete main candidate registry')
    return d.set_index('candidate_id')
def evidence(n,rank,paired_dir):
    a=load(f'{paired_dir}/paired_intervals.parquet')
    a=a[(a.pool=='four_contexts')&(a.method=='utc_date')]
    ar=load(f'results/rebuild_2026_12_08/aeronet_fragment_uncertainty_v1/contexts/primary_n{n}/paired_intervals.parquet')
    guard=ar[ar.low_aod_guard_applicable].set_index('candidate');require(len(guard)==919,'Incomplete external noninferiority guard')
    ar_scores=load(f'results/rebuild_2026_12_08/aeronet_fragment_scores_v2/reports/primary_n{n}_metrics.parquet')
    ar_scores=ar_scores[(ar_scores.period=='all')&(ar_scores.task=='actual_gap')&(ar_scores.weighting=='equal_date_site_fragment')]
    ar_all=ar_scores[ar_scores.stratum=='all'].set_index('candidate_id');ar_low=ar_scores[ar_scores.stratum=='aod_le_0.2'].set_index('candidate_id')
    cost=load('results/rebuild_2026_12_08/controlled_cost_v1/candidate_cost_summary.parquet');cost=cost[cost.minimum_native==n].set_index('candidate_id')
    require(set(rank.index)==set(cost.index)==set(ar_all.index),'Candidate identity mismatch')
    event=load('results/rebuild_2026_12_08/physical_event_evaluation_v1/event_metrics.parquet')
    event=event[(event.label=='all_events')&(event.minimum_native==n)&(event.task=='actual_gap')&(event.window=='expanded')&(event.weighting=='equal_event_date_site_fragment')&(event.stratum=='all')].set_index('candidate_id')
    daily=load(f'results/rebuild_2026_12_08/aeronet_daily_scores_v2/reports/primary_n{n}_metrics.parquet')
    daily=daily[(daily.period=='all')&(daily.task=='product_any_gap')&(daily.stratum=='all')&(daily.weighting=='equal_date_site_location')].set_index('candidate_id')
    result=[]
    for k,r in rank.iterrows():
        checks=[]
        k0=r.result_id
        def paired(family, reference_id=None):
            q=a[(a.candidate==k0)&(a.family==family)]
            if reference_id is not None:q=q[q.reference==reference_id]
            require(len(q)==1,f'Missing/ambiguous contrast {k} {family}')
            z=q.iloc[0];gain=-z.point_difference;rel=gain/z.reference_point_rmse
            passed=(z.ci95_upper<0 and gain>=.005 and rel>=.01)
            require(abs(z.candidate_point_rmse-r.point_rmse)<1e-12,'Paired point differs')
            checks.append(dict(family=family,reference=z.reference,gain=gain,relative=rel,upper=z.ci95_upper,passed=bool(passed)))
        if k.startswith('fusion::'):
            branch=r.branch
            if branch=='spatial_only':paired('versus_all_rf_and_cams_references',rank.loc['cams'].result_id)
            if branch in ('fusion','gate','gate_fusion'):paired('versus_own_unchanged_rf')
            if branch=='gate_fusion':
                paired('gate_added_to_same_fusion')
                paired('fusion_added_to_same_gate')
        else:branch='forest' if k.startswith('rf::') else 'baseline'
        complexity=all(x['passed'] for x in checks)
        ar_guard=True if k=='cams' else guard.loc[k].low_aod_guard_status=='threshold_met'
        result.append(dict(candidate_id=k,minimum_native_eval=n,branch=branch,masked_rmse=r.point_rmse,masked_ci95_lower=r.ci95_lower,masked_ci95_upper=r.ci95_upper,
           complexity_increment_passed=complexity,increment_checks=json.dumps(checks),low_aod_guard_passed=bool(ar_guard),
           low_aod_upper95_vs_cams=0. if k=='cams' else guard.loc[k].one_sided_95_upper,
           aeronet_actual_gap_rmse=ar_all.loc[k].rmse,aeronet_low_aod_rmse=ar_low.loc[k].rmse,
           event_window_rmse=event.loc[k].rmse,daily_any_gap_rmse=daily.loc[k].rmse,
           cost_seconds=cost.loc[k].mean_case_seconds,cost_measurement_type=cost.loc[k].measurement_type,
           peak_component_rss_bytes=cost.loc[k].max_component_process_peak_rss_bytes,
           component_count={'baseline':0,'forest':1,'background':1,'gate':2,'fusion':2,'gate_fusion':3,'spatial_only':1}[branch],
           numeric_eligibility=bool(complexity and ar_guard)))
    f=pd.DataFrame(result)
    best=f.loc[f.numeric_eligibility,'masked_rmse'].min();f['within_0p005_of_best_eligible']=f.numeric_eligibility&(f.masked_rmse<=best+.005+1e-12)
    # Pareto flags across accuracy, low-AOD error, actual-gap error and engineering cost. Lower is better.
    x=f[['masked_rmse','aeronet_actual_gap_rmse','aeronet_low_aod_rmse','cost_seconds']].to_numpy()
    f['pareto_nondominated']=[not np.any(np.all(x<=v,axis=1)&np.any(x<v,axis=1)) for v in x]
    f['engineering_cost_shortlist_rank']=np.nan
    q=f[f.within_0p005_of_best_eligible].sort_values(['cost_seconds','peak_component_rss_bytes','component_count','candidate_id'])
    f.loc[q.index,'engineering_cost_shortlist_rank']=np.arange(1,len(q)+1)
    return f
if __name__=='__main__':
    for path in [ROOT/'controlled_cost_v1/independent_verification.json', ROOT/'event_map_cases_v1/summary.json',ROOT/'physical_event_evaluation_v1/summary.json']:
        j=read(path);require(j['state'] in ('passed','complete_and_audited'),'Prerequisite incomplete');sources[str(path.relative_to(P))]=sha(path)
    rows=[]
    for n,p in [(1,'results/rebuild_2026_12_07/fusion_uncertainty_v1'),(5,'results/rebuild_2026_12_08/fusion_min5_uncertainty_v1')]:
        rank=get_rmse(p+'/rmse_intervals.parquet',n)
        f=evidence(n,rank,p);rows.append(f)
        q=f[f.within_0p005_of_best_eligible].sort_values('engineering_cost_shortlist_rank')
        print('n',n,'eligible',f.numeric_eligibility.sum(),'close',len(q),'best',f.loc[f.numeric_eligibility,'masked_rmse'].min())
        print(q[['candidate_id','masked_rmse','aeronet_actual_gap_rmse','cost_seconds','cost_measurement_type']].head(12).to_string(index=False))
    table=pd.concat(rows,ignore_index=True)
    table.to_parquet(OUT/'candidate_evidence.parquet',index=False)
    # Deliberately leave model selection uncommitted until direct finalist comparisons and signed freeze.
    s=dict(state='numeric_evidence_prepared',candidates_per_population=920,numerical_eligibility={str(n):int(f.numeric_eligibility.sum()) for n,f in zip((1,5),rows)},cost_shortlist={str(n):int(f.within_0p005_of_best_eligible.sum()) for n,f in zip((1,5),rows)},production_model_selected=False,calibration_or_final_values_opened=False,source_sha256=sources,output_sha256=sha(OUT/'candidate_evidence.parquet'))
    (OUT/'summary.json').write_text(json.dumps(s,indent=2)+'\n')
