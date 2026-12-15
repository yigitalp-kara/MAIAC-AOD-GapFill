#!/usr/bin/env python3
"""Independent paired interval audit of frozen AERONET date/block outputs."""
import argparse,json,sys,subprocess,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_aeronet_fragment_uncertainty import read,require,check,folder_check


def percentile_sorted(x,alphas):
    # Independent partition/interpolate implementation of the registered linear quantile.
    t=(len(x)-1)*np.asarray(alphas);lo=np.floor(t).astype(int);hi=np.ceil(t).astype(int)
    a=np.partition(x,np.unique(np.r_[lo,hi]),axis=0);return a[lo]+(t-lo)[:,None]*(a[hi]-a[lo])


def audit_context(root,p,pool,n):
    root=Path(root);name=pool+'_n'+str(n);folder=root/'contexts'/name;manifest=folder_check(folder,p)
    with np.load(folder/'risks.npz',allow_pickle=False) as z:B=z['balanced'];S=z['pooled'];F=z['fragments']
    src=PROJECT/p['source'];ids=p['candidate_ids'];C=len(ids);T=len(p['dates']);G=len(p['strata'])
    require(B.shape==S.shape==(T,3,G,C+1) and F.shape==(T,3,G),'Risk cache shape differs')
    gs=[p['source_strata'].index(g) for g in p['strata']];source_values=0
    # Direct independently extracted daily cache values, on every date.
    for i,day in enumerate(p['dates']):
        sf=src/'days'/day;mp=sf/'manifest.json';require(sha256_file(mp)==p['source_day_hashes'][day],'Source day manifest changed');m=read(mp)
        file=sf/(name+'_statistics.npz');require(sha256_file(file)==m['output_sha256'][file.name] and sha256_file(sf/'coverage.parquet')==m['output_sha256']['coverage.parquet'],'Source day data changed')
        cov=pd.read_parquet(sf/'coverage.parquet',columns=['pool','minimum_native','task','stratum','fragments']);cov=cov[cov.pool.eq(pool)&cov.minimum_native.eq(n)].set_index(['task','stratum'])
        with np.load(file,allow_pickle=False) as z:
            bal=z['balanced'];pooled=z['pooled'];rb=z['raw_balanced'];rp=z['raw_pooled']
            for t,task in enumerate(p['tasks']):
                for j,g in enumerate(p['strata']):
                    require(F[i,t,j]==cov.loc[(task,g),'fragments'],'Daily coverage mismatch')
                    np.testing.assert_array_equal(B[i,t,j,:C],np.nan_to_num(bal[:,t,gs[j],0],nan=0.));np.testing.assert_array_equal(S[i,t,j,:C],pooled[:,t,gs[j],0]);source_values+=2*C
                    if t==2:
                        np.testing.assert_array_equal(B[i,t,j,C],np.nan_to_num(rb[t,gs[j],0],nan=0.));np.testing.assert_array_equal(S[i,t,j,C],rp[t,gs[j],0]);source_values+=2
                    else:require(B[i,t,j,C]==S[i,t,j,C]==0.,'Unexpected raw comparator')
    allm=pd.read_parquet(folder/'candidate_intervals.parquet');allc=pd.read_parquet(folder/'paired_intervals.parquet');counts={}
    for method in p['methods']:
        with np.load(root/'draws'/(method+'.npz'),allow_pickle=False) as z:
            ix=z['indices'];c=np.zeros((len(ix),T),float);np.add.at(c,(np.repeat(np.arange(len(ix)),T),ix.ravel()),1.)
            np.testing.assert_array_equal(c,z['counts']);counts[method]=c
    mchecked=cchecked=0
    for t,task in enumerate(p['tasks']):
        keys=ids+(['raw_maiac'] if t==2 else []);N=len(keys);mapping={k:i for i,k in enumerate(keys)}
        for j,g in enumerate(p['strata']):
            f=F[:,t,j];nd=int((f>0).sum());nf=int(f.sum())
            for w in p['weightings']:
                num=(B if w=='equal_date_site_fragment' else S)[:,t,j,:N];den=(f>0).astype(float) if w=='equal_date_site_fragment' else f.astype(float)
                point=np.sqrt(num.sum(axis=0)/den.sum()) if den.sum() else np.full(N,np.nan)
                for method,c in counts.items():
                    mask=lambda a:a.task.eq(task)&a.stratum.eq(g)&a.weighting.eq(w)&a.method.eq(method)
                    m=allm[mask(allm)];a=allc[mask(allc)]
                    require(m.candidate_id.tolist()==keys and len(a)==(4018 if t==2 else 3098) and not a.duplicated(['candidate','reference']).any(),'Result catalogue mismatch')
                    require(set(a[a.family.str.contains('versus_cams')].candidate)==set(ids)-{'cams'},'Incomplete CAMS pairs')
                    if t==2:require(set(a[a.family.str.contains('versus_raw_common')].candidate)==set(ids),'Incomplete raw pairs')
                    else:require(not a.reference.eq('raw_maiac').any(),'Invalid raw comparison')
                    ai=a.candidate.map(mapping).to_numpy(int);bi=a.reference.map(mapping).to_numpy(int)
                    np.testing.assert_allclose(m.point_rmse,point,rtol=2e-12,atol=2e-13,equal_nan=True)
                    np.testing.assert_allclose(a.point_difference,point[ai]-point[bi],rtol=2e-12,atol=2e-13,equal_nan=True)
                    np.testing.assert_allclose(a.candidate_point_rmse,point[ai],rtol=2e-12,atol=2e-13,equal_nan=True);np.testing.assert_allclose(a.reference_point_rmse,point[bi],rtol=2e-12,atol=2e-13,equal_nan=True)
                    dd=c.dot(den);valid=dd>0;available=nd>=30 and valid.sum()>=.95*len(c)
                    for table in [m,a]:
                        require(table.represented_dates.eq(nd).all() and table.fragments.eq(nf).all() and table.valid_draws.eq(int(valid.sum())).all() and table.empty_draws.eq(int((~valid).sum())).all() and table.interval_available.eq(available).all(),'Coverage/availability mismatch')
                    if available:
                        samples=np.sqrt(c[valid].dot(num)/dd[valid,None]);q=percentile_sorted(samples,[.025,.975]);np.testing.assert_allclose(m[['ci95_lower','ci95_upper']].to_numpy(),q.T,rtol=3e-12,atol=3e-13)
                        for start in range(0,len(a),128):
                            sl=slice(start,start+128);q=percentile_sorted(samples[:,ai[sl]]-samples[:,bi[sl]],[.025,.975,.95]);np.testing.assert_allclose(a[['ci95_lower','ci95_upper','one_sided_95_upper']].iloc[sl].to_numpy(),q.T,rtol=3e-12,atol=3e-13)
                    else:require(m[['ci95_lower','ci95_upper']].isna().all().all() and a[['ci95_lower','ci95_upper','one_sided_95_upper']].isna().all().all(),'Sparse interval was fabricated')
                    applicable=(pool=='primary' and task=='actual_gap' and g=='aod_le_0.2' and w=='equal_date_site_fragment' and method=='utc_date')&a.reference.eq('cams')
                    expected=np.where(applicable,np.where(not available,'insufficient',np.where(a.one_sided_95_upper<=.005,'threshold_met','threshold_not_met')),'not_applicable')
                    np.testing.assert_array_equal(a.low_aod_guard_applicable,applicable);np.testing.assert_array_equal(a.low_aod_guard_status,expected)
                    mchecked+=len(m);cchecked+=len(a)
    require(mchecked==manifest['candidate_rows']==len(allm) and cchecked==manifest['contrast_rows']==len(allc),'Output scope mismatch')
    return {'context':name,'candidate_rows_checked':mchecked,'paired_rows_checked':cchecked,'source_daily_risk_values_checked':source_values}


def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8);args=a.parse_args();root=args.out_dir.resolve()
    p=read(root/'plan.json');check(p);s=read(root/'summary.json');audit=read(root/'completion_audit.json');require(s['state']=='complete' and audit['state']=='passed','Incomplete stage')
    for n,h in audit['output_sha256'].items():require(sha256_file(root/n)==h,'Output changed')
    # Direct independent reconstruction of the two shared random draw arrays from the frozen seed.
    T=len(p['dates']);R=p['repetitions'];D=p['block_days']
    for method in p['methods']:
        rng=np.random.default_rng(p['seed'])
        if method=='utc_date':ix=rng.integers(T,size=(R,T));starts=np.empty((R,0),int)
        else:
            starts=rng.integers(T-D+1,size=(R,(T+D-1)//D));ix=(starts[...,None]+np.arange(D)).reshape(R,-1)[:,:T]
        with np.load(root/'draws'/(method+'.npz')) as z:np.testing.assert_array_equal(ix,z['indices']);np.testing.assert_array_equal(starts,z['starts'])
    res=[]
    with ProcessPoolExecutor(max_workers=args.workers) as w:
        jobs=[w.submit(audit_context,str(root),p,pool,n) for pool in p['pools'] for n in p['minimum_native']]
        for j in as_completed(jobs):
            r=j.result();res.append(r);print('VERIFIED',json.dumps(r),flush=True)
    require(sum(x['candidate_rows_checked'] for x in res)==s['candidate_rows'] and sum(x['paired_rows_checked'] for x in res)==s['contrast_rows'],'Audit total differs')
    files=[x for x in root.rglob('*') if x.is_file() and x.name not in ['status.json','.lock','independent_verification.json'] and 'quarantine' not in x.parts];hashes={str(x.relative_to(root)):sha256_file(x) for x in files}
    subprocess.run([sys.executable,str(PROJECT/'scripts/run_aeronet_fragment_uncertainty.py'),'--out-dir',str(root),'--workers','1'],cwd=PROJECT,check=True,capture_output=True)
    require(hashes=={str(x.relative_to(root)):sha256_file(x) for x in files},'Completed resume changed outputs');check(p)
    proof={'state':'passed','signature':p['signature'],'verifier_sha256':sha256_file(Path(__file__)),'contexts':len(res),'candidate_rows_checked':sum(x['candidate_rows_checked'] for x in res),'paired_rows_checked':sum(x['paired_rows_checked'] for x in res),'source_daily_risk_values_checked':sum(x['source_daily_risk_values_checked'] for x in res),'unchanged_resume_files':len(files),'checks':{k:True for k in ['all_source_daily_risks','shared_rng_draw_reconstruction','conditional_denominators','all_interval_endpoints_by_separate_partition','sparse_and_empty_intervals','low_aod_guard','completed_resume_unchanged']},'production_model_selected':False,'scientific_closure':False,'verified_utc':now()}
    atomic_json(root/'independent_verification.json',proof);print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
