#!/usr/bin/env python3
"""Fixed external fragment RMSE intervals, paired on the complete tuning calendar."""
import argparse, fcntl, json, os, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.aeronet_fragment_uncertainty import counts_for_draws,resample,pairs,intervals


def read(p):return json.loads(p.read_text())
def require(v,msg):
    if not v:raise ValueError(msg)


def make_plan(config):
    d=read(config);r=PROJECT/d['source'];sp=read(r/'plan.json');s=read(r/'summary.json');a=read(r/'completion_audit.json');v=read(r/'independent_verification.json')
    require(read(r/'status.json')['state']=='complete_and_independently_verified' and v['state']=='passed' and all(v['checks'].values()),'Verified full scoring source required')
    require(d['source_signature']==sp['signature']==s['signature']==v['signature']==a['signature'] and s['dates']==1067 and not s['verification_subset'],'Source identity/scope differs')
    require(a['state']=='passed' and all(a['checks'].values()),'Source audit differs')
    for name,h in a['output_sha256'].items():require(sha256_file(r/name)==h,'Source output changed '+name)
    protocol=read(PROJECT/d['protocol']);require(d['seed']==protocol['statistics']['seed'] and d['repetitions']==protocol['statistics']['date_bootstrap_repetitions'] and d['block_days']==28,'Resampling protocol changed')
    require(d['pools']==sp['pools'] and d['minimum_native']==sp['minimum_native'] and d['tasks']==sp['tasks'] and d['weightings']==['equal_date_site_fragment','pooled_fragment'] and set(d['strata'])<=set(sp['strata']),'Source scope differs')
    paths=[config,Path(__file__),PROJECT/'src/revision/aeronet_fragment_uncertainty.py',PROJECT/'src/revision/rf_paired_uncertainty.py',PROJECT/'tests/test_aeronet_fragment_uncertainty.py',PROJECT/d['protocol']]+[r/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json','catalogue.parquet']]
    paths += [r/n for n in a['output_sha256'] if n not in ['summary.json','catalogue.parquet']]
    p={**d,'dates':sp['dates'],'source_strata':sp['strata'],'candidate_ids':sp['candidate_ids'],'recipes':sp['recipes'],'source_day_hashes':s['day_manifest_sha256'],'source_sha256':{str(x):sha256_file(x) for x in paths},'registered_utc':now()};p['signature']=identity_hash(p);return p


def check(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for f,h in p['source_sha256'].items():require(sha256_file(Path(f))==h,'Registered source changed '+f)


def folder_check(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Context plan differs')
    for f,h in m['output_sha256'].items():require(sha256_file(folder/f)==h,'Changed context output '+f)
    return m


def context(p,out,pool,n):
    out=Path(out);r=PROJECT/p['source'];name=pool+'_n'+str(n);folder=out/'contexts'/name
    if folder.exists():return folder_check(folder,p)
    temp=folder.with_name('.'+name+'.partial')
    if temp.exists():
        q=out/'quarantine';q.mkdir(exist_ok=True);os.replace(temp,q/(name+'_'+str(time.time_ns())))
    temp.mkdir(parents=True);start=time.monotonic();meta=pd.read_parquet(r/'catalogue.parquet');meta=meta[meta.pool.eq(pool)].reset_index(drop=True)
    require(meta.candidate_id.tolist()==p['candidate_ids'],'Candidate identity differs')
    gs=[p['source_strata'].index(g) for g in p['strata']];T=len(p['dates']);G=len(gs);C=len(meta)
    # Date, task, stratum, model; raw comparator in the last column.
    balanced=np.zeros((T,3,G,C+1));pooled=np.zeros_like(balanced);fragments=np.zeros((T,3,G),dtype='i8')
    for i,day in enumerate(p['dates']):
        sf=r/'days'/day;require(sha256_file(sf/'manifest.json')==p['source_day_hashes'][day],'Source day manifest changed');m=read(sf/'manifest.json')
        f=name+'_statistics.npz';require(sha256_file(sf/f)==m['output_sha256'][f] and sha256_file(sf/'coverage.parquet')==m['output_sha256']['coverage.parquet'],'Source daily data changed')
        cov=pd.read_parquet(sf/'coverage.parquet',columns=['pool','minimum_native','task','stratum','fragments']);cov=cov[cov.pool.eq(pool)&cov.minimum_native.eq(n)]
        require(cov.task.tolist()==[t for t in p['tasks'] for _ in p['source_strata']] and cov.stratum.tolist()==p['source_strata']*3,'Coverage order differs')
        fragments[i]=cov.fragments.to_numpy().reshape(3,19)[:,gs]
        with np.load(sf/f,allow_pickle=False) as z:
            a=z['balanced'][...,0].transpose(1,2,0)[:,gs];b=z['pooled'][...,0].transpose(1,2,0)[:,gs];present=fragments[i]>0
            require(np.isfinite(a[present]).all() and np.isnan(a[~present]).all() and (b[~present]==0).all(),'Empty cohort mismatch')
            balanced[i,:,:,:C]=np.nan_to_num(a,nan=0.);pooled[i,:,:,:C]=b
            balanced[i,2,:,C]=np.nan_to_num(z['raw_balanced'][2,gs,0],nan=0.);pooled[i,2,:,C]=z['raw_pooled'][2,gs,0]
    np.savez(temp/'risks.npz',balanced=balanced,pooled=pooled,fragments=fragments)
    report=pd.read_parquet(r/'reports'/(name+'_metrics.parquet'));report=report[report.period.eq('all')]
    raw=pd.read_parquet(r/'reports'/(name+'_raw_maiac.parquet'));raw=raw[raw.period.eq('all')]
    common={}
    for method in p['methods']:
        z=np.load(out/'draws'/ (method+'.npz'),allow_pickle=False);ix=z['indices'];counts=z['counts'];common[method]=(ix,counts);z.close()
    result=[];contrasts=[];point_checks=oracle_checks=groups=0
    for ti,task in enumerate(p['tasks']):
        include_raw=ti==2;m=meta.copy()
        if include_raw:m=pd.concat([m,pd.DataFrame([dict(candidate_id='raw_maiac',kind='observed_reference')])],ignore_index=True)
        ids=m.candidate_id.tolist();N=len(ids);cf=pairs(p['recipes'],m,include_raw)
        for gi,g in enumerate(p['strata']):
            f=fragments[:,ti,gi];nd=int((f>0).sum());nf=int(f.sum())
            for weighting in p['weightings']:
                x=(balanced if weighting=='equal_date_site_fragment' else pooled)[:,ti,gi,:N];den=(f>0).astype('f8') if weighting=='equal_date_site_fragment' else f.astype('f8')
                ref=report[report.task.eq(task)&report.stratum.eq(g)&report.weighting.eq(weighting)].set_index('candidate_id').loc[p['candidate_ids']]
                require(ref.dates.eq(nd).all() and ref.fragments.eq(nf).all(),'Source report coverage differs');expected=ref.rmse.to_numpy()
                if include_raw:
                    rr=raw[raw.task.eq(task)&raw.stratum.eq(g)&raw.weighting.eq(weighting)];require(len(rr)==1 and rr.dates.iloc[0]==nd and rr.fragments.iloc[0]==nf,'Raw report coverage differs');expected=np.r_[expected,rr.rmse.iloc[0]]
                for method,(ix,counts) in common.items():
                    # No need to form a huge risk matrix for sparse groups with explicitly unavailable intervals.
                    if nd<30:
                        point=np.sqrt(x.sum(axis=0)/den.sum()) if den.sum() else np.full(N,np.nan);valid=(counts@den)>0;sample=np.full((len(ix),N),np.nan)
                    else:point,sample,valid=resample(x,den,counts)
                    np.testing.assert_allclose(point,expected,rtol=2e-12,atol=2e-13,equal_nan=True);point_checks+=N
                    # Independent explicit indexing of the original cluster draw, using its multiplicity.
                    for j in [0,137,4999]:
                        d=den[ix[j]].sum();require(bool(d>0)==bool(valid[j]),'Draw availability differs')
                        if nd>=30 and d>0:
                            oracle=np.sqrt(x[ix[j]].sum(axis=0)/d);np.testing.assert_allclose(sample[j],oracle,rtol=2e-12,atol=2e-13);oracle_checks+=N
                    mm,cc=intervals(point,sample,valid,ids,cf,nd)
                    # Separate direct percentile calculation on representative pairs, without relying on the comparison loop.
                    if cc.interval_available.iloc[0]:
                        for j in [0,len(cf)//2,len(cf)-1]:
                            row=cc.iloc[j];a=ids.index(row.candidate);b=ids.index(row.reference)
                            q=np.sort(sample[valid,a]-sample[valid,b]);answers=[]
                            for alpha in [.025,.975,.95]:
                                u=(len(q)-1)*alpha;k=int(u);answers.append(q[k]+(u-k)*(q[min(k+1,len(q)-1)]-q[k]))
                            np.testing.assert_allclose([row.ci95_lower,row.ci95_upper,row.one_sided_95_upper],answers,rtol=1e-12,atol=1e-13)
                    for table in [mm,cc]:
                        table['pool']=pool;table['minimum_native']=n;table['task']=task;table['stratum']=g;table['weighting']=weighting;table['method']=method;table['fragments']=nf
                        table['exploratory_tuning']=True;table['multiplicity_adjusted']=False;table['production_selected']=False
                    cc['low_aod_guard_applicable']=(pool=='primary' and task=='actual_gap' and g=='aod_le_0.2' and weighting=='equal_date_site_fragment' and method=='utc_date')&cc.reference.eq('cams')
                    cc['low_aod_guard_status']=np.where(cc.low_aod_guard_applicable,np.where(~cc.interval_available,'insufficient',np.where(cc.one_sided_95_upper<=.005,'threshold_met','threshold_not_met')),'not_applicable')
                    result.append(mm);contrasts.append(cc);groups+=1
    a=pd.concat(result,ignore_index=True);b=pd.concat(contrasts,ignore_index=True);a.to_parquet(temp/'candidate_intervals.parquet',index=False);b.to_parquet(temp/'paired_intervals.parquet',index=False)
    details=dict(signature=p['signature'],context=name,groups=groups,candidate_rows=len(a),contrast_rows=len(b),point_values_checked=point_checks,direct_draw_values_checked=oracle_checks,seconds=time.monotonic()-start,
        output_sha256={x.name:sha256_file(x) for x in temp.iterdir()},completed_utc=now())
    atomic_json(temp/'manifest.json',details);os.replace(temp,folder);return details


def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_fragment_uncertainty_v1.json');a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=8);a.add_argument('--wait-for-source',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():p=read(out/'plan.json');check(p)
        else:
            d=read(args.config);src=PROJECT/d['source'];until=time.monotonic()+86400
            while read(src/'status.json')['state']!='complete_and_independently_verified':
                state=read(src/'status.json')['state'];require(state!='failed','Upstream score verification failed');require(args.wait_for_source and time.monotonic()<until,'Verified source missing or wait expired')
                atomic_json(out/'status.json',dict(state='waiting_for_verified_source',updated_utc=now()));time.sleep(15)
            require(not [x for x in out.iterdir() if x.name not in ['.lock','status.json']],'Nonempty unregistered output');p=make_plan(args.config);atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for n,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/n)==h,'Completed output changed')
            for pool in p['pools']:
                for n in p['minimum_native']:folder_check(out/'contexts'/(pool+'_n'+str(n)),p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',contexts_total=8,contexts_completed=0,workers=args.workers,started_utc=now());atomic_json(out/'status.json',status)
        try:
            (out/'draws').mkdir(exist_ok=True);(out/'contexts').mkdir(exist_ok=True)
            for method in p['methods']:
                i,s,c=counts_for_draws(p['dates'],method,p['repetitions'],p['seed'],p['block_days']);f=out/'draws'/(method+'.npz')
                if f.exists():
                    with np.load(f,allow_pickle=False) as z:
                        for k,val in [('indices',i),('starts',s),('counts',c)]:np.testing.assert_array_equal(z[k],val)
                else:
                    temp=f.with_suffix('.partial.npz');np.savez_compressed(temp,indices=i,starts=s,counts=c);os.replace(temp,f)
            records={}
            with ProcessPoolExecutor(max_workers=args.workers) as worker:
                jobs={worker.submit(context,p,str(out),pool,n):pool+'_n'+str(n) for pool in p['pools'] for n in p['minimum_native']}
                for f in as_completed(jobs):
                    m=f.result();records[m['context']]=m;status.update(contexts_completed=len(records),last_context=m['context'],updated_utc=now());atomic_json(out/'status.json',status);print('CONTEXT COMPLETE',m['context'],round(m['seconds']),flush=True)
            check(p);summary=dict(state='complete',signature=p['signature'],dates=len(p['dates']),contexts=len(records),repetitions=p['repetitions'],methods=p['methods'],strata=p['strata'],candidate_rows=sum(r['candidate_rows'] for r in records.values()),contrast_rows=sum(r['contrast_rows'] for r in records.values()),point_values_checked=sum(r['point_values_checked'] for r in records.values()),direct_draw_values_checked=sum(r['direct_draw_values_checked'] for r in records.values()),production_model_selected=False,scientific_closure=False,completed_utc=now())
            atomic_json(out/'summary.json',summary)
            outputs={str(x.relative_to(out)):sha256_file(x) for x in [out/'summary.json',out/'plan.json',*(out/'draws').glob('*.npz'),*(out/'contexts').glob('*/manifest.json')]}
            atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],output_sha256=outputs,checks={'all_source_points_match':True,'direct_draw_oracle':True,'direct_quantile_oracle':True,'fixed_scope':True,'no_selection':True},completed_utc=now()));status.update(state='complete_and_audited',completed_utc=now());atomic_json(out/'status.json',status);print(json.dumps(summary),flush=True)
        except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise

if __name__=='__main__':main()
