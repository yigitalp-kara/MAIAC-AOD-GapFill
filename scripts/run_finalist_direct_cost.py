#!/usr/bin/env python3
"""Re-measure every numerically eligible close primary-population candidate end-to-end.
Same controlled cases/CPU/thread/warmup/repeats; no final data or production model selection."""
import argparse, sys, os, subprocess, json, hashlib, time, fcntl
from pathlib import Path
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,identity_hash
from src.revision.tuning_masks import now
def read(p):return json.loads(Path(p).read_text())
def require(v,m):
    if not v:raise ValueError(m)
def build(out):
    root=PROJECT/'results/rebuild_2026_12_08'
    evidence=root/'model_selection_evidence_v1';cost=root/'controlled_cost_v1'
    p=read(cost/'plan.json');old=read(cost/'independent_verification.json');require(old['state']=='passed','Unverified original cost setup')
    ev=read(evidence/'summary.json');require(ev['state']=='numeric_evidence_prepared' and not ev['production_model_selected'],'Selection evidence differs')
    require(sha256_file(evidence/'candidate_evidence.parquet')==ev['output_sha256'],'Evidence output changed')
    f=pd.read_parquet(evidence/'candidate_evidence.parquet');q=f[(f.minimum_native_eval==1)&f.within_0p005_of_best_eligible]
    require(len(q)==ev['cost_shortlist']['1'] and q.branch.eq('fusion').all(),'Unexpected primary shortlist')
    # Seeded random timing order avoids doing fastest estimates first or last. No candidate exclusions.
    ids=sorted(q.candidate_id);ids=list(np.asarray(ids)[np.random.default_rng(20261208).permutation(len(ids))])
    recipes={r['recipe']:r for r in p['recipes']}
    tasks=[]
    for i,k in enumerate(ids):
        recipe=k.removeprefix('fusion::');m=recipes[recipe]
        tasks.append(dict(id=f'finalist_{i:03d}',kind='direct',minimum_native=1,model_id=p['model_lookup'][m['base']],recipe=recipe,candidate_id=k))
    p={**p,'version':'finalist_direct_cost_v1','tasks':tasks,'source_cost_signature':old['signature'],'source_cost_plan':str((cost/'plan.json').relative_to(PROJECT)),'source_plan_sha256':sha256_file(cost/'plan.json'),'selection_evidence_sha256':sha256_file(evidence/'candidate_evidence.parquet'),'preparation_code_sha256':sha256_file(Path(__file__)),'worker_sha256':sha256_file(PROJECT/'scripts/controlled_cost_worker.py'),'production_model_selected':False,'case_order_policy':'Same existing cases; candidate task order randomized with seed 20261208. Sequential on fixed original CPU, separate subprocess per candidate. All eligible close candidates, not a subset.'}
    p.pop('signature',None);p['signature']=identity_hash(p)
    return p
def check_task(p,t,d):
    m=read(d/'manifest.json');require(m['signature']==p['signature'] and m['task']==t['id'],'Task identity changed')
    require(all(sha256_file(d/k)==v for k,v in m['output_sha256'].items()),'Task output changed')
    rows=read(d/'timings.json')['rows'];require(len(rows)==3,'Case count differs')
    for r,case in zip(rows,p['cases']):
        require(r['date']==case['date'] and r['method']==t['candidate_id'] and len(r['wall_seconds'])==p['repetitions'] and r['oracle_values']==r['query_rows'],'Incomplete direct timing or parity')
    return rows
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',type=Path,required=True);args=ap.parse_args();out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=build(out)
        if (out/'plan.json').exists():require(read(out/'plan.json')==p,'Plan changed')
        else:atomic_json(out/'plan.json',p)
        if (out/'summary.json').exists():
            s=read(out/'summary.json');require(s['state']=='complete_and_audited' and sha256_file(out/'direct_cost_ranking.parquet')==s['output_sha256'],'Completed summary changed');print('COMPLETE',flush=True);return
        (out/'tasks').mkdir(exist_ok=True);(out/'quarantine').mkdir(exist_ok=True)
        status=dict(state='running',tasks_total=len(p['tasks']),tasks_completed=0,started_utc=now(),production_model_selected=False)
        rows=[]
        try:
            for i,t in enumerate(p['tasks']):
                d=out/'tasks'/t['id']
                if d.exists() and not (d/'manifest.json').exists():os.replace(d,out/'quarantine'/(d.name+'_'+str(time.time_ns())))
                status.update(active_candidate=t['candidate_id'],updated_utc=now());atomic_json(out/'status.json',status)
                if not d.exists():
                    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
                    subprocess.run([sys.executable,str(PROJECT/'scripts/controlled_cost_worker.py'),'--plan',str(out/'plan.json'),'--task',t['id'],'--out-dir',str(d)],env=env,check=True)
                current=check_task(p,t,d)
                for r in current:r['candidate_id']=t['candidate_id']
                rows+=current;status.update(tasks_completed=i+1,updated_utc=now());atomic_json(out/'status.json',status);print('DIRECT',i+1,len(p['tasks']),t['candidate_id'],sum(r['median_wall_seconds'] for r in current)/3,flush=True)
            measurements=pd.DataFrame(rows);measurements.to_parquet(out/'direct_case_costs.parquet',index=False)
            summary=measurements.groupby('candidate_id').agg(mean_case_seconds=('median_wall_seconds','mean'),max_case_peak_rss_bytes=('process_peak_rss_bytes','max'),case_count=('date','nunique'),queries=('query_rows','sum')).reset_index().sort_values(['mean_case_seconds','max_case_peak_rss_bytes','candidate_id'])
            require(len(summary)==len(p['tasks']) and summary.case_count.eq(3).all(),'Missing finalist')
            summary.to_parquet(out/'direct_cost_ranking.parquet',index=False)
            s=dict(state='complete_and_audited',candidate_count=len(summary),case_count=len(rows),production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,signature=p['signature'],output_sha256=sha256_file(out/'direct_cost_ranking.parquet'),completed_utc=now());atomic_json(out/'summary.json',s)
            status.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',status)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
