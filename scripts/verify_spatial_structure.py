#!/usr/bin/env python3
"""Independent all-day pair identity/coverage and period metric audit."""
import argparse,sys,subprocess,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from scripts.run_spatial_structure import read,require,check,check_folder,R,GROUPS,MOMENTS,direct_pairs
from src.revision.aeronet_fragment_scores import PERIODS


def audit_context(root,p,native,pool):
    root=Path(root);source=p['sources'][native];name='n'+native+'_'+pool;ids=[m['result_id'] for m in source['models'] if m['pool']==pool]+['raw_maiac'];N=len(ids);G=len(GROUPS)
    b=np.zeros((8,G,N,5));s=np.zeros_like(b);bh=np.zeros((8,3,N,11));ph=np.zeros_like(bh);nd=np.zeros((8,G),int);cnt=np.zeros((8,G),int);mass=np.zeros((8,G));dists=np.zeros((8,G));cc=np.zeros((8,G));ac=np.zeros((8,G));checked=0
    for day in p['dates']:
        f=root/'days'/day;cache=PROJECT/source['evaluation']/'cache/evaluation'/day;require(sha256_file(cache/'manifest.json')==source['cache_hashes'][day],'Source day changed');m=read(cache/'manifest.json')
        files=[pool+'_targets.parquet',pool+'_links.parquet',pool+'_cases.parquet']
        for file in files:require(sha256_file(cache/file)==m['output_sha256'][file],'Source membership changed')
        targets=pd.read_parquet(cache/files[0],columns=['orbit_token','flat_grid_index']);links=pd.read_parquet(cache/files[1]);cases=pd.read_parquet(cache/files[2]);q=targets.iloc[links.eval_row.to_numpy(int)];ci=links.case_row.to_numpy(int);flat=q.flat_grid_index.to_numpy(int);token=q.orbit_token.to_numpy();c=pd.read_parquet(f/'coverage.parquet');c=c[c.pool.eq(pool)&c.minimum_native.eq(int(native))].reset_index(drop=True);require(c.group.tolist()==list(GROUPS),'Coverage group changed')
        pp=pd.read_parquet(f/(name+'_pairs.parquet'));i=pp['first'].to_numpy(int);j=pp['second'].to_numpy(int);k=pp.case_row.to_numpy(int);require((i>=0).all() and (j<len(q)).all() and (i<j).all() and not pp.duplicated(['case_row','first','second']).any(),'Invalid/duplicate pair identity')
        require(np.array_equal(ci[i],k) and np.array_equal(ci[j],k) and np.array_equal(token[i],token[j]),'Cross-case/token pair')
        eligible=cases.arm.isin(['calendar','weather']).to_numpy()&cases.source_complete.to_numpy(bool);require(eligible[k].all(),'Circle or incomplete-source pair')
        la=np.deg2rad(LAT[flat//len(LON)]);lo=np.deg2rad(LON[flat%len(LON)]);h=np.sin((la[j]-la[i])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[j]-lo[i])/2)**2;dd=2*R*np.arcsin(np.sqrt(np.clip(h,0,1)));np.testing.assert_allclose(dd,pp.distance_km,rtol=1e-11,atol=1e-8);require((dd>0).all() and (dd<=200+1e-8).all(),'Lag domain differs')
        ew=(abs(flat[i]-flat[j])==1)&(flat[i]//len(LON)==flat[j]//len(LON));ns=abs(flat[i]-flat[j])==len(LON);np.testing.assert_array_equal(ew,pp.ew);np.testing.assert_array_equal(ns,pp.ns);np.testing.assert_array_equal(np.searchsorted([10.,25.,50.,100.,200.],dd,side='left'),pp.lag)
        if day in p['integration_dates']:
            oracle=direct_pairs(targets,links,cases);np.testing.assert_array_equal(pp[['case_row','first','second']].to_numpy(),oracle[['case_row','first','second']].to_numpy())
        count=[];estimated=[];dmean=[];cases_count=[];arms_count=[]
        arm=cases.arm.to_numpy();Npop=cases.N.to_numpy(float);nsample=cases.n_256.to_numpy(float)
        for g,sel in enumerate([pp.lag.eq(x).to_numpy() for x in range(5)]+[ew,ns,ew|ns]):
            count.append(sel.sum());pop=0.;arms=[];cset=np.unique(k[sel]);cases_count.append(len(cset))
            for a in ['calendar','weather']:
                cmeans=[]
                for z in cset:
                    if arm[z]!=a:continue
                    take=sel&(k==z);pop+=take.sum()*Npop[z]*(Npop[z]-1)/(nsample[z]*(nsample[z]-1));cmeans.append(dd[take].mean())
                if cmeans:arms.append(np.mean(cmeans))
            arms_count.append(len(arms));estimated.append(pop);dmean.append(np.mean(arms) if arms else np.nan)
        count=np.array(count);estimated=np.array(estimated);np.testing.assert_array_equal(c.sample_pairs,count);np.testing.assert_allclose(c.estimated_pair_mass,estimated,rtol=1e-12,atol=1e-10);np.testing.assert_array_equal(c.represented_cases,cases_count);np.testing.assert_array_equal(c.represented_arms,arms_count);np.testing.assert_allclose(c.mean_distance_km,dmean,rtol=1e-11,atol=1e-8,equal_nan=True)
        with np.load(f/(name+'_statistics.npz'),allow_pickle=False) as z:bb=z['balanced'];ss=z['pooled'];hh=z['hist_balanced'];hp=z['hist_pooled']
        require(bb.shape==ss.shape==(N,G,5) and hh.shape==hp.shape==(N,3,11),'Moment shape mismatch');present=count>0;require(np.isfinite(bb[:,present]).all() and np.isnan(bb[:,~present]).all() and (ss[:,~present]==0).all(),'Empty group differs');np.testing.assert_array_equal(bb[-1,present,3:],0.);np.testing.assert_allclose(np.nansum(hh,axis=2),np.broadcast_to(present[None,5:].astype(float),hh.shape[:2]),atol=1e-12);np.testing.assert_allclose(hp.sum(axis=2),np.broadcast_to(estimated[None,5:],hp.shape[:2]),rtol=1e-12,atol=1e-9)
        stamp=pd.Timestamp(day);seas={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}[stamp.month]
        for a in [0,PERIODS.index(str(stamp.year)),PERIODS.index(seas)]:b[a]+=np.nan_to_num(bb.transpose(1,0,2),nan=0.);s[a]+=ss.transpose(1,0,2);bh[a]+=np.nan_to_num(hh.transpose(1,0,2),nan=0.);ph[a]+=hp.transpose(1,0,2);nd[a]+=present;cnt[a]+=count;mass[a]+=estimated;dists[a]+=np.nan_to_num(dmean,nan=0.);cc[a]+=cases_count;ac[a]+=arms_count
        checked+=len(pp)
    f=pd.read_parquet(root/'reports'/(name+'_metrics.parquet'));rows=0
    for period_index,period in enumerate(PERIODS):
        for weight,arr,h,den in [('balanced_date',b[period_index],bh[period_index],nd[period_index]),('pooled_pair_ipw_ratio',s[period_index],ph[period_index],mass[period_index])]:
            for g,group in enumerate(GROUPS):
                part=f[f.period.eq(period)&f.weighting.eq(weight)&f.group.eq(group)];require(part.candidate_id.tolist()==ids,'Report catalogue differs')
                v=arr[g]/den[g] if den[g] else np.full((N,5),np.nan);np.testing.assert_allclose(part[list(MOMENTS)],v,rtol=2e-11,atol=2e-12,equal_nan=True);np.testing.assert_allclose(part.increment_rmse_vs_raw,np.sqrt(np.maximum(v[:,3],0)),rtol=2e-11,atol=2e-12,equal_nan=True)
                for col,idx in [('semivariance_ratio_to_raw',0),('gradient_ratio_to_raw',2)]:np.testing.assert_allclose(part[col],v[:,idx]/v[-1,idx] if v[-1,idx]>0 else np.full(N,np.nan),rtol=2e-11,atol=2e-12,equal_nan=True)
                for col,expected in [('dates',nd[period_index,g]),('sample_pairs',cnt[period_index,g]),('represented_case_date_count',cc[period_index,g]),('represented_arm_date_count',ac[period_index,g])]:require(part[col].eq(expected).all(),'Coverage report differs')
                np.testing.assert_allclose(part.estimated_pair_mass,mass[period_index,g],rtol=2e-11,atol=1e-8);np.testing.assert_allclose(part.mean_balanced_distance_km,dists[period_index,g]/nd[period_index,g] if nd[period_index,g] else np.nan,rtol=2e-11,atol=1e-8,equal_nan=True)
                hist=h[g-5]/den[g] if g>=5 and den[g] else np.full((N,11),np.nan);np.testing.assert_allclose(part[['gradient_bin_'+str(i) for i in range(11)]],hist,rtol=2e-11,atol=2e-12,equal_nan=True);tv=.5*np.sum(abs(hist-hist[-1]),axis=1);np.testing.assert_allclose(part.gradient_histogram_tv_to_raw,tv,rtol=2e-11,atol=2e-12,equal_nan=True);rows+=len(part)
    require(rows==len(f),'Unexpected report rows');return dict(context=name,pairs_checked=checked,report_rows_checked=rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8);args=a.parse_args();root=args.out_dir.resolve();p=read(root/'plan.json');check(p);s=read(root/'summary.json');v=read(root/'completion_audit.json');require(s['state']=='complete' and v['state']=='passed','Incomplete run')
    for n,h in v['output_sha256'].items():require(sha256_file(root/n)==h,'Report changed')
    for d in p['dates']:
        folder=root/'days'/d;check_folder(folder,p);require(sha256_file(folder/'manifest.json')==s['day_manifest_sha256'][d],'Day manifest changed')
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as w:
        jobs=[w.submit(audit_context,str(root),p,n,pool) for n in ['1','5'] for pool in p['pools']]
        for j in as_completed(jobs):z=j.result();results.append(z);print('VERIFIED',json.dumps(z),flush=True)
    require(sum(x['pairs_checked'] for x in results)==s['pairs'] and sum(x['report_rows_checked'] for x in results)==s['report_rows'],'Scope totals differ')
    files=[x for x in root.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json'] and 'quarantine' not in x.parts];before={str(x.relative_to(root)):sha256_file(x) for x in files};cmd=[sys.executable,str(PROJECT/'scripts/run_spatial_structure.py'),'--out-dir',str(root),'--workers','1']
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,cwd=PROJECT,check=True,capture_output=True);require(before=={str(x.relative_to(root)):sha256_file(x) for x in files},'Resume changed files');check(p)
    proof=dict(state='passed',signature=p['signature'],verifier_sha256=sha256_file(Path(__file__)),pairs_checked=sum(x['pairs_checked'] for x in results),report_rows_checked=sum(x['report_rows_checked'] for x in results),unchanged_resume_files=len(files),checks={k:True for k in ['common_token_case_and_geography','full_pair_identity_and_distance_audit','pair_inclusion_and_coverage','raw_comparator_zero_error','histogram_normalization','independent_period_aggregation','completed_resume_unchanged']},scientific_closure=False,production_model_selected=False,verified_utc=now());atomic_json(root/'independent_verification.json',proof);print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
