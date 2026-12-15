#!/usr/bin/env python3
"""All fixed candidates on the complete, independently prepared AERONET cohort."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.aeronet_fragment_scores import (TASKS,STRATA,PERIODS,MOMENTS,forest_id,catalogue,
    predict_all,selections,weights,statistics,day_periods,report_rows)
STATE={}


def read(p):return json.loads(p.read_text())
def require(v,message):
    if not v:raise ValueError(message)


def make_plan(config,integration):
    d=read(config);plans={};paths=[config,Path(__file__)]+[PROJECT/x for x in [
        'src/revision/aeronet_fragment_scores.py','scripts/verify_aeronet_fragment_scores_v2.py',
        'tests/test_aeronet_fragment_scores.py','tests/test_aeronet_fragment_scores_v2.py','src/revision/fusion_evaluation.py',
        'src/revision/fusion_numerics.py','src/revision/fusion_family.py','src/revision/conditional_diagnostics.py',
        'src/revision/build_daily_features.py',d['protocol']]]
    for key,signature_key in [('inputs','input_signature'),('predictions','prediction_signature'),('support','support_signature'),('fusion_registry','fusion_registry_signature')]:
        root=PROJECT/d[key];p,s,a=[read(root/n) for n in ['plan.json','summary.json','completion_audit.json']]
        require(p['signature']==s['signature']==d[signature_key] and s['state']=='complete' and a['state']=='passed' and all(a['checks'].values()),'Incomplete/wrong source: '+key)
        h=a.get('summary_sha256',a.get('output_sha256',{}).get('summary.json'))
        require(sha256_file(root/'summary.json')==h,'Source summary changed')
        paths += [root/n for n in ['plan.json','summary.json','completion_audit.json']]
        if key!='fusion_registry':
            proof=read(root/'independent_verification.json')
            require(proof['state']=='passed' and proof['signature']==p['signature'] and all(proof['checks'].values()),'Independent source verification required')
            paths.append(root/'independent_verification.json')
        plans[key]=p
    ip,pp,sp=plans['inputs'],plans['predictions'],plans['support'];dates=ip['dates']
    require(len(dates)==1067 and dates==pp['dates']==sp['dates'] and not ip['verification_subset'] and not pp['verification_subset'] and not sp['verification_subset'],'Full aligned tuning sources required')
    require(sp['input_signature']==d['input_signature'] and sp['prediction_signature']==d['prediction_signature'],'Support lineage differs')
    require(d['minimum_native']==[1,5] and d['tasks']==list(TASKS),'Changed estimand scope')
    recipes=plans['fusion_registry']['recipes'];catalogues={pool:catalogue(recipes,pp['models'],pool) for pool in d['pools']}
    require(all(c.candidate_id.tolist()==catalogues['primary'].candidate_id.tolist() for c in catalogues.values()),'Pool candidates differ')
    source_arrays={}
    pr=PROJECT/d['predictions']
    for parent in ['models','baselines','matrices']:
        names=[m['result_id'] for m in pp['models']] if parent=='models' else ([pool+'__'+n for pool in d['pools'] for n in ['cams','cams_development_bias']] if parent=='baselines' else d['pools'])
        for name in names:
            folder=pr/parent/name;m=read(folder/'manifest.json');require(m['signature']==d['prediction_signature'],'Wrong prediction folder')
            paths.append(folder/'manifest.json')
            needed=['identity.parquet','X.npy'] if parent=='matrices' else ['predictions.npy']+(['tree_sd.npy'] if 'tree_sd.npy' in m['output_sha256'] else [])
            for file in needed:
                h=sha256_file(folder/file);require(h==m['output_sha256'][file],'Prediction array changed')
                paths.append(folder/file);source_arrays[str((folder/file).relative_to(PROJECT))]=h
    selected=d['integration_dates'] if integration else dates
    days={}
    for day in selected:
        days[day]={key:sha256_file(PROJECT/d[key]/'days'/day/'manifest.json') for key in ['inputs','support']}
    p={**d,'dates':selected,'verification_subset':bool(integration),'recipes':recipes,'models':pp['models'],
        'feature_names':pp['feature_names'],'candidate_ids':catalogues['primary'].candidate_id.tolist(),
        'strata':list(STRATA),'moments':list(MOMENTS),'periods':list(PERIODS),'day_sources':days,
        'source_sha256':{str(x.resolve()):sha256_file(x) for x in paths},'registered_utc':now()}
    p['signature']=identity_hash(p);return p


def check_identity(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'],'Plan changed')
    for name,h in p['source_sha256'].items():require(sha256_file(Path(name))==h,'Source/code changed: '+name)


def checked_day(root,day,expected,names):
    folder=root/'days'/day;require(sha256_file(folder/'manifest.json')==expected,'Source day manifest changed')
    m=read(folder/'manifest.json')
    for name in names:require(sha256_file(folder/name)==m['output_sha256'][name],'Source day data changed')
    return folder


def init(p,out):
    global STATE
    STATE=dict(plan=p,out=Path(out),arrays={},meta={})
    root=PROJECT/p['predictions']
    for pool in p['pools']:
        meta=catalogue(p['recipes'],p['models'],pool);STATE['meta'][pool]=meta
        a={'references':{},'backgrounds':{},'dispersions':{}}
        for m in [m for m in p['models'] if m['pool']==pool]:
            f=root/'models'/m['result_id'];pred=np.load(f/'predictions.npy',mmap_mode='r');a['references'][forest_id(m)]=pred
            if m['save_tree_dispersion']:
                require(m['training_minimum_native']==1,'Wrong fusion background training threshold')
                base=m['architecture']+'__'+m['sampling_arm'];a['backgrounds'][base]=pred;a['dispersions'][base]=np.load(f/'tree_sd.npy',mmap_mode='r')
        require(len(a['backgrounds'])==3,'Incomplete fusion backgrounds')
        for name in ['cams','cams_development_bias']:a['references'][name]=np.load(root/'baselines'/(pool+'__'+name)/'predictions.npy',mmap_mode='r')
        a['identity']=pd.read_parquet(root/'matrices'/pool/'identity.parquet').set_index('matrix_row')
        STATE['arrays'][pool]=a


def output_manifest(folder,p):
    m=read(folder/'manifest.json');require(m['signature']==p['signature'],'Wrong output signature')
    for n,h in m['output_sha256'].items():require(sha256_file(folder/n)==h,'Output changed: '+str(folder/n))
    return m


def audit_arrays(z,coverage):
    require(set(z)=={'balanced','pooled','raw_balanced','raw_pooled'},'Wrong statistic schema')
    require(z['balanced'].shape==z['pooled'].shape==(920,3,19,9),'Candidate statistic dimensions differ')
    require(z['raw_balanced'].shape==z['raw_pooled'].shape==(3,19,9),'Raw statistic dimensions differ')
    counts=coverage.fragments.to_numpy().reshape(3,19);present=counts>0
    require(np.isfinite(z['balanced'][:,present,:]).all() and np.isnan(z['balanced'][:,~present,:]).all(),'Missing/nonempty group differs')
    require(np.isfinite(z['pooled']).all() and (z['pooled'][:,~present,:]==0).all(),'Invalid pooled sums')
    raw_present=present.copy();raw_present[:2]=False
    require(np.isfinite(z['raw_balanced'][raw_present]).all() and np.isnan(z['raw_balanced'][~raw_present]).all(),'Raw comparator population differs')
    require(np.isfinite(z['raw_pooled']).all() and (z['raw_pooled'][~raw_present]==0).all(),'Raw pooled population differs')


def work(day):
    st=STATE;p=st['plan'];out=st['out'];start=time.monotonic();folder=out/'days'/day
    if folder.exists():return output_manifest(folder,p)
    temp=folder.with_name('.'+day+'.partial')
    if temp.exists():
        quarantine=out/'quarantine';quarantine.mkdir(exist_ok=True);os.replace(temp,quarantine/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True)
    sr=checked_day(PROJECT/p['inputs'],day,p['day_sources'][day]['inputs'],['reference_links.parquet'])
    refs_all=pd.read_parquet(sr/'reference_links.parquet').set_index('reference_row',drop=False)
    coverage=[];queries_total=0
    support_names=[pool+'_queries.parquet' for pool in p['pools']]+[pool+'_n'+str(n)+'_moments.npz' for pool in p['pools'] for n in [1,5]]
    fr=checked_day(PROJECT/p['support'],day,p['day_sources'][day]['support'],support_names)
    for pool in p['pools']:
        q=pd.read_parquet(fr/(pool+'_queries.parquet'));refs=refs_all.loc[q.reference_row].reset_index(drop=True);queries_total+=len(q)
        for name in ['date','target_id','flat_grid_index','orbit_token','site','location_id','source_complete','observed_native_pixels']:
            np.testing.assert_array_equal(q[name],refs[name])
        ix=q.matrix_row.to_numpy(int);a=st['arrays'][pool];mi=a['identity'].loc[ix]
        for name in ['date','target_id','flat_grid_index','orbit_token']:np.testing.assert_array_equal(q[name],mi[name])
        reference={k:v[ix] for k,v in a['references'].items()};background={k:v[ix] for k,v in a['backgrounds'].items()};sd={k:v[ix] for k,v in a['dispersions'].items()};cams=reference['cams']
        for minimum in [1,5]:
            z={'balanced':np.empty((920,3,19,9)), 'pooled':np.empty((920,3,19,9)),
               'raw_balanced':np.full((3,19,9),np.nan),'raw_pooled':np.zeros((3,19,9))}
            with np.load(fr/(pool+'_n'+str(minimum)+'_moments.npz'),allow_pickle=False) as cache:
                matrices={};distances={}
                for scenario in ['available','station_mask_50km']:
                    m={k.split('__',1)[1]:cache[k] for k in cache.files if k.startswith(scenario+'__')}
                    require(m['nearest_km'].shape==(12,len(q)),'Support/query dimensions differ')
                    np.testing.assert_array_equal(m['nearest_km'],np.broadcast_to(m['nearest_km'][0],m['nearest_km'].shape))
                    matrices[scenario]=predict_all(p['recipes'],st['meta'][pool],background,sd,cams,m,reference);distances[scenario]=m['nearest_km'][0]
            local=[]
            for t,task in enumerate(TASKS):
                scenario='available' if task=='actual_gap' else 'station_mask_50km'
                selected=selections(refs,minimum,task,distances[scenario]);w,c=weights(refs,selected)
                z['balanced'][:,t],z['pooled'][:,t]=statistics(refs.aeronet_aod550,matrices[scenario],w,selected)
                if task=='station_mask_observed':
                    rb,rs=statistics(refs.aeronet_aod550,refs.maiac_aod.to_numpy()[None,:],w,selected)
                    z['raw_balanced'][t]=rb[0];z['raw_pooled'][t]=rs[0]
                c['date']=day;c['pool']=pool;c['minimum_native']=minimum;c['task']=task
                c['query_rows']=len(refs);c['source_complete_rows']=int(refs.source_complete.sum())
                c['complete_reference_rows']=int(refs.reference_complete.sum());c['eligible_reference_rows']=int(refs.primary_reference_eligible.sum())
                c['missing_candidate_predictions']=0;local.append(c)
            c=pd.concat(local,ignore_index=True);audit_arrays(z,c);coverage.append(c)
            np.savez_compressed(temp/(pool+'_n'+str(minimum)+'_statistics.npz'),**z)
    cov=pd.concat(coverage,ignore_index=True);cov.to_parquet(temp/'coverage.parquet',index=False)
    details=dict(date=day,query_rows=queries_total,reference_rows=len(refs_all),coverage_rows=len(cov),seconds=time.monotonic()-start,
        performance_metrics_computed=True,confidence_intervals_computed=False,production_model_selected=False)
    atomic_json(temp/'audit.json',details)
    manifest=dict(signature=p['signature'],**details,output_sha256={x.name:sha256_file(x) for x in temp.iterdir()},completed_utc=now())
    atomic_json(temp/'manifest.json',manifest);os.replace(temp,folder);return manifest


def aggregate(p,out):
    """Stream daily sufficient statistics; never pool unlike contexts."""
    report_root=out/'reports';report_root.mkdir(exist_ok=True);reports={};overall_counts={}
    for pool in p['pools']:
        meta=catalogue(p['recipes'],p['models'],pool)
        for minimum in [1,5]:
            shape=(8,920,3,19,9);balanced=np.zeros(shape);pooled=np.zeros(shape)
            rawb=np.zeros((8,3,19,9));raws=np.zeros_like(rawb)
            counts=np.zeros((8,3,19),dtype='i8');dates=np.zeros_like(counts)
            names={(period,t,g):{k:set() for k in ['sites','locations','clusters']} for period in range(8) for t in range(3) for g in range(19)}
            for day in p['dates']:
                folder=out/'days'/day;c=pd.read_parquet(folder/'coverage.parquet')
                c=c[c.pool.eq(pool)&c.minimum_native.eq(minimum)].reset_index(drop=True)
                require(c.task.tolist()==[t for t in TASKS for _ in STRATA] and c.stratum.tolist()==list(STRATA)*3,'Coverage order changed')
                with np.load(folder/(pool+'_n'+str(minimum)+'_statistics.npz'),allow_pickle=False) as z:
                    for per in day_periods(day):
                        balanced[per]+=np.nan_to_num(z['balanced'],nan=0.);pooled[per]+=z['pooled']
                        rawb[per]+=np.nan_to_num(z['raw_balanced'],nan=0.);raws[per]+=z['raw_pooled']
                n=c.fragments.to_numpy().reshape(3,19)
                for per in day_periods(day):
                    counts[per]+=n;dates[per]+=n>0
                    for i,row in enumerate(c.itertuples()):
                        t,g=divmod(i,19)
                        for key in ['sites','locations','clusters']:names[per,t,g][key].update(getattr(row,key))
            tables=[];raw_tables=[];rawmeta=pd.DataFrame([dict(candidate_id='raw_maiac',kind='observed_reference')])
            for per,period in enumerate(PERIODS):
                for t,task in enumerate(TASKS):
                    for g,stratum in enumerate(STRATA):
                        sets=names[per,t,g];args=(dates[per,t,g],counts[per,t,g],sets['sites'],sets['locations'],sets['clusters'])
                        tables.append(report_rows(meta,period,task,stratum,balanced[per,:,t,g],pooled[per,:,t,g],*args))
                        if task=='station_mask_observed':raw_tables.append(report_rows(rawmeta,period,task,stratum,rawb[per,t,g][None,:],raws[per,t,g][None,:],*args))
            table=pd.concat(tables,ignore_index=True);table['pool']=pool;table['minimum_native']=minimum
            raw=pd.concat(raw_tables,ignore_index=True);raw['pool']=pool;raw['minimum_native']=minimum
            name=pool+'_n'+str(minimum)
            table.to_parquet(report_root/(name+'_metrics.parquet'),index=False);raw.to_parquet(report_root/(name+'_raw_maiac.parquet'),index=False)
            reports[name]={'candidate_rows':len(table),'raw_rows':len(raw)}
            overall_counts[name]={task:{'fragments':int(counts[0,t,0]),'dates':int(dates[0,t,0]),'stations':len(names[0,t,0]['sites'])} for t,task in enumerate(TASKS)}
            print('AGGREGATED',name,flush=True)
    if not p['verification_subset']:
        require(overall_counts['primary_n1']['actual_gap']['fragments']==10316 and overall_counts['primary_n5']['actual_gap']['fragments']==14738,'Actual-gap cohort changed')
        require(overall_counts['primary_n1']['station_mask_all']['fragments']==49710,'Reference cohort changed')
    return reports,overall_counts


def summarize(p,out):
    manifests={day:output_manifest(out/'days'/day,p) for day in p['dates']}
    reports,counts=aggregate(p,out)
    summary=dict(state='complete',signature=p['signature'],dates=len(p['dates']),verification_subset=p['verification_subset'],
        candidates_per_pool=920,forests=72,recipes_per_pool=900,tasks=list(TASKS),strata=19,periods=list(PERIODS),
        reference_rows=sum(x['reference_rows'] for x in manifests.values()),query_rows=sum(x['query_rows'] for x in manifests.values()),
        median_day_seconds=float(np.median([x['seconds'] for x in manifests.values()])),reports=reports,coverage=counts,
        performance_metrics_computed=True,confidence_intervals_computed=False,daily_product_metrics_computed=False,
        model_fit_performed=False,production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,
        day_manifest_sha256={day:sha256_file(out/'days'/day/'manifest.json') for day in p['dates']},completed_utc=now())
    atomic_json(out/'summary.json',summary)
    outputs={'summary.json':sha256_file(out/'summary.json'),'catalogue.parquet':sha256_file(out/'catalogue.parquet')}
    outputs.update({str(x.relative_to(out)):sha256_file(x) for x in (out/'reports').iterdir()})
    atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],output_sha256=outputs,
        checks={k:True for k in ['all_days_and_output_hashes','fixed_candidate_catalogue','complete_reference_and_missingness_cohorts',
            'finite_predictions_without_clipping','all_strata_and_both_weightings','separate_native_and_geographic_contexts','no_model_choice']},completed_utc=now()))
    return summary


def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_fragment_scores_v2.json')
    a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16)
    a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);a.add_argument('--verify-after',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Scope changed');check_identity(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty unregistered output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Verified integration required');ip=read(args.integration_dir/'plan.json');v=read(args.integration_dir/'independent_verification.json')
                require(v['state']=='passed' and v['signature']==ip['signature'] and all(v['checks'].values()),'Integration not verified')
                require(ip['verification_subset'] and ip['dates']==p['integration_dates'] and ip['source_sha256']==p['source_sha256'],'Integration scope/source/code changed')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            for name,h in read(out/'completion_audit.json')['output_sha256'].items():require(sha256_file(out/name)==h,'Completed output changed')
            for day in p['dates']:output_manifest(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',dates_total=len(p['dates']),dates_completed=0,workers=args.workers,started_utc=now());atomic_json(out/'status.json',status)
        try:
            pd.concat([catalogue(p['recipes'],p['models'],pool).assign(pool=pool) for pool in p['pools']],ignore_index=True).to_parquet(out/'catalogue.parquet',index=False)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out))) as pool:
                jobs={pool.submit(work,day):day for day in p['dates']}
                for f in as_completed(jobs):
                    m=f.result();status.update(dates_completed=status['dates_completed']+1,last_day=m['date'],last_day_seconds=m['seconds'],updated_utc=now());atomic_json(out/'status.json',status)
                    if status['dates_completed']%25==0 or args.integration:print('PROGRESS',status['dates_completed'],m['date'],round(m['seconds'],2),flush=True)
            status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status)
            check_identity(p);s=summarize(p,out);status.update(state='complete',completed_utc=now());atomic_json(out/'status.json',status)
            print(json.dumps({k:v for k,v in s.items() if k not in ['day_manifest_sha256','coverage','reports']}),flush=True)
            if args.verify_after:
                fcntl.flock(lock,fcntl.LOCK_UN);subprocess.run([sys.executable,str(PROJECT/'scripts/verify_aeronet_fragment_scores_v2.py'),'--out-dir',str(out)],check=True)
                status.update(state='complete_and_independently_verified',verified_utc=now());atomic_json(out/'status.json',status)
        except Exception as exc:
            status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(out/'status.json',status);raise


if __name__=='__main__':main()
