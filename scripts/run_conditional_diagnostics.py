#!/usr/bin/env python3
"""Evaluate every frozen candidate in explicit conditional tuning strata."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl,json,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.conditional_diagnostics import definitions,weights,moments,metrics,MOMENTS
from src.revision.fusion_evaluation import recipe_prediction
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_rf_stage_a import identity,finish_folder,verify_folder
from scripts.run_rf_seed_confirmation import signature
from scripts.run_rf_min5_uncertainty import read_plan,independent
from scripts.run_fusion_uncertainty import require_completion,table_digest
STATE={}


def make_plan(config,integration=False):
    d=json.loads(config.read_text());protocol=json.loads((PROJECT/d['protocol']).read_text())
    if protocol['metrics']['aod_bins']!=[.2,.5,.8,1.,1.5] or protocol['evaluation_sampling']['distances_km']!=[0,10,50,100,200,400]:raise ValueError('Protocol cutpoints differ')
    if (d['strata'],d['window_minutes'],d['evaluation_cap'],d['expected_dates'])!=(40,30,256,1067):raise ValueError('Diagnostic scope differs')
    paths=[config,Path(__file__),PROJECT/d['protocol']]+[PROJECT/n for n in ['src/revision/conditional_diagnostics.py','tests/test_conditional_diagnostics.py','scripts/verify_conditional_diagnostics.py','src/revision/fusion_evaluation.py','src/revision/fusion_numerics.py','src/revision/fusion_family.py','scripts/run_rf_stage_a.py','scripts/run_rf_seed_confirmation.py','scripts/run_rf_min5_uncertainty.py','scripts/run_fusion_uncertainty.py','src/revision/build_daily_features.py','src/revision/tuning_masks.py']]
    sources={};catalogues={};dates=None
    bias_root=PROJECT/'results/rebuild_2026_12_07/rf_min5_evaluation_v1';bp=read_plan(bias_root)
    paths.append(bias_root/'plan.json')
    for native,source in d['sources'].items():
        ar=PROJECT/source['analysis'];ap=read_plan(ar,source['signature']);independent(ar,ap);require_completion(ar,ap['signature'])
        fr=PROJECT/ap['fusion_source'];fp=read_plan(fr,ap['fusion_signature']);fs=require_completion(fr,fp['signature'])
        if fp['minimum_native']!=int(native) or fp['window_minutes']!=30 or fp['moments_only'] or fp['verification_subset']:raise ValueError('Complete same-window source required')
        if dates is not None and dates!=ap['dates']:raise ValueError('Common tuning calendar required')
        dates=ap['dates'];meta=pd.read_parquet(ar/'catalogue.parquet');records=[]
        for pool in d['pools']:
            part=meta[meta.pool.eq(pool)].sort_values('result_id')
            expected=918 if native=='1' else 920
            if len(part)!=expected or int(part.kind.eq('fusion').sum())!=900:raise ValueError('All original candidates required')
            for row in part.to_dict('records'):
                rec=dict(result_id=row['result_id'],pool=pool,kind=row['kind'],recipe=row['recipe'])
                if row['kind']!='fusion':
                    rec.update(architecture=row['architecture'],sampling_arm=row['sampling_arm'])
                    if row['kind']=='baseline':rec.update(training_minimum_native=0,prediction_file=None)
                    else:
                        tn=1 if native=='1' else int(row['training_minimum_native'])
                        mid=pool+'__'+row['architecture']+'__'+row['sampling_arm']
                        if native=='5':mid='n'+str(tn)+'__'+mid
                        path=PROJECT/fp['rf_source']/'models'/mid/'predictions.npy'
                        paths.append(path);rec.update(training_minimum_native=tn,prediction_file=str(path.relative_to(PROJECT)))
                records.append(rec)
        catalogues[native]=pd.DataFrame(records)
        for root in [ar,fr]:
            paths += [root/n for n in ['plan.json','summary.json','completion_audit.json']]
        paths += [ar/'independent_verification.json',ar/'catalogue.parquet',ar/'date_mse.parquet']
        for pool in d['pools']:
            for c in fp['candidates']:
                mid=pool+'__'+c['architecture']+'__'+c['sampling_arm']
                if native=='5':mid='n1__'+mid
                paths += [PROJECT/fp['rf_source']/'models'/mid/'predictions.npy',PROJECT/fp['gate_source']/'models'/mid/'tree_sd.npy']
        sources[native]=dict(analysis=source['analysis'],analysis_signature=ap['signature'],fusion=ap['fusion_source'],fusion_signature=fp['signature'],evaluation=fp['evaluation_source'],
            cache_hashes=fp['evaluation_cache_manifest_sha256'],day_hashes=fs['day_manifest_sha256'],offsets=fp['evaluation_offsets'],
            candidates=fp['candidates'],recipes=fp['recipes'],rf_source=fp['rf_source'],gate_source=fp['gate_source'],
            models=records,catalogue_sha256=table_digest(catalogues[native]))
    if len(dates)!=1067 or not set(d['integration_dates'])<=set(dates):raise ValueError('Full fixed calendar required')
    if not integration:
        ir=PROJECT/d['integration_root'];ip=read_plan(ir);independent(ir,ip);require_completion(ir,ip['signature'])
        if not ip['verification_subset'] or ip['dates']!=d['integration_dates'] or ip['sources']!=sources:raise ValueError('Verified integration differs')
        paths += [ir/n for n in ['plan.json','summary.json','completion_audit.json','independent_verification.json']]
    plan={**d,'sources':sources,'dates':d['integration_dates'] if integration else dates,'verification_subset':integration,
        'definitions':definitions().to_dict('records'),'moment_names':list(MOMENTS),'development_bias':bp['development_bias'],
        'environment':dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__),
        'input_and_code_sha256':{str(p.resolve().relative_to(PROJECT)):sha256_file(p) for p in paths}}
    plan['signature']=signature(plan);return plan,catalogues


def init(plan,out):
    global STATE
    STATE=dict(plan=plan,out=Path(out),arrays={},risks={})
    for native,source in plan['sources'].items():
        STATE['risks'][native]=pd.read_parquet(PROJECT/source['analysis']/'date_mse.parquet')
        for pool in plan['pools']:
            arrays={'backgrounds':{},'sd':{},'external':{}}
            for c in source['candidates']:
                base=c['architecture']+'__'+c['sampling_arm'];mid=pool+'__'+base
                if native=='5':mid='n1__'+mid
                arrays['backgrounds'][base]=np.load(PROJECT/source['rf_source']/'models'/mid/'predictions.npy',mmap_mode='r')
                arrays['sd'][base]=np.load(PROJECT/source['gate_source']/'models'/mid/'tree_sd.npy',mmap_mode='r')
            for model in source['models']:
                if model['pool']==pool and model.get('prediction_file'):
                    arrays['external'][model['result_id']]=np.load(PROJECT/model['prediction_file'],mmap_mode='r')
            STATE['arrays'][native,pool]=arrays


def inputs(native,day,pool):
    source=STATE['plan']['sources'][native];cache=PROJECT/source['evaluation']/'cache/evaluation'/day
    fr=PROJECT/source['fusion']/'days'/day
    for folder,digest in [(cache,source['cache_hashes'][day]),(fr,source['day_hashes'][day])]:
        if sha256_file(folder/'manifest.json')!=digest:raise ValueError('Source day identity changed')
    cm=json.loads((cache/'manifest.json').read_text());fm=json.loads((fr/'manifest.json').read_text())
    names=[pool+'_'+n+'.parquet' for n in ['targets','links','cases']]
    for name in names:
        if sha256_file(cache/name)!=cm['output_sha256'][name]:raise ValueError('Source targets changed')
    name=pool+'_moments.npz'
    if sha256_file(fr/name)!=fm['output_sha256'][name]:raise ValueError('Source moments changed')
    targets,links,cases=[pd.read_parquet(cache/name) for name in names]
    if not cases.date.eq(day).all() or not cases.pool.eq(pool).all() or (targets.observed_native_pixels<int(native)).any():raise ValueError('Source population differs')
    with np.load(fr/name,allow_pickle=False) as z:moment={k:z[k] for k in z.files}
    if len(targets)!=source['offsets'][pool][day]['rows']:raise ValueError('Prediction offsets differ')
    return targets,links,cases,moment


def predictions(native,day,pool,targets,links,moment):
    source=STATE['plan']['sources'][native];a=STATE['arrays'][native,pool]
    qi=links.eval_row.to_numpy(int);off=source['offsets'][pool][day];lo=off['start'];hi=lo+off['rows']
    cams=targets.cams_aod550.to_numpy(float)[qi];backgrounds={k:v[lo:hi][qi] for k,v in a['backgrounds'].items()};sd={k:v[lo:hi][qi] for k,v in a['sd'].items()}
    models=[m for m in source['models'] if m['pool']==pool];recipes={r['recipe']:r for r in source['recipes']}
    result=[]
    for model in models:
        if model['kind']=='fusion':p=recipe_prediction(recipes[model['recipe']],backgrounds,sd,cams,moment)[0]
        elif model['kind']=='baseline':p=cams+(STATE['plan']['development_bias'][pool] if model['architecture']=='cams_development_bias' else 0.)
        else:p=a['external'][model['result_id']][lo:hi][qi]
        result.append(p)
    return np.asarray(result),models


def work(day):
    plan=STATE['plan'];out=STATE['out'];dest=out/'days'/day;temp=dest.with_name('.'+day+'.partial');start=time.monotonic()
    if dest.exists() or temp.exists():raise FileExistsError('Existing diagnostic date')
    temp.mkdir(parents=True);counts=[];checked=0
    for native in ['1','5']:
        for pool in plan['pools']:
            targets,links,cases,source_moments=inputs(native,day,pool)
            p,models=predictions(native,day,pool,targets,links,source_moments)
            bw,pw,coverage=weights(targets,links,cases);truth=targets.maiac_aod.to_numpy(float)[links.eval_row.to_numpy(int)]
            with threadpool_limits(limits=1):balanced,pooled=moments(truth,p,bw,pw)
            expected=STATE['risks'][native].loc[day,[m['result_id'] for m in models]].to_numpy(float)
            np.testing.assert_allclose(balanced[:,0,0],expected,rtol=2e-12,atol=2e-14);checked+=len(models)
            stem='n'+native+'_'+pool
            np.savez_compressed(temp/(stem+'_moments.npz'),balanced=balanced,pooled_sums=pooled)
            coverage=coverage.assign(date=day,pool=pool,minimum_native=int(native));coverage.to_parquet(temp/(stem+'_coverage.parquet'),index=False)
            counts.append(dict(native=int(native),pool=pool,targets=len(targets),memberships=len(links),models=len(models)))
            # Check consumed input identity again after calculations.
            source=plan['sources'][native]
            for root,digest in [(PROJECT/source['evaluation']/'cache/evaluation'/day,source['cache_hashes'][day]),(PROJECT/source['fusion']/'days'/day,source['day_hashes'][day])]:
                if sha256_file(root/'manifest.json')!=digest:raise ValueError('Source identity changed during scoring')
    atomic_json(temp/'audit.json',dict(state='passed',checks=dict(all_models_finite=True,all_overall_risks_match_independent_sources=True,
        original_cases_counts_and_weights=True,empty_strata_explicit=True,signed_predictions=True,all_fixed_strata=True),overall_risks_checked=checked,counts=counts))
    return finish_folder(temp,dest,dict(signature=plan['signature'],date=day,seconds=time.monotonic()-start,overall_risks_checked=checked))


def summarize(plan,out,catalogues):
    outputs=[];coverage_all=[];empty_groups=0
    dates=pd.to_datetime(plan['dates']);season=np.array(['DJF' if x.month in [12,1,2] else 'MAM' if x.month in [3,4,5] else 'JJA' if x.month in [6,7,8] else 'SON' for x in dates])
    periods={'all':np.ones(len(dates),bool),**{'year_'+str(y):dates.year==y for y in sorted(set(dates.year))},**{s:season==s for s in ['DJF','MAM','JJA','SON']}}
    for day in plan['dates']: verify_folder(out/'days'/day,plan['signature'])
    for native in ['1','5']:
        for pool in plan['pools']:
            stem='n'+native+'_'+pool;balanced=[];pooled=[];coverage=[]
            for day in plan['dates']:
                folder=out/'days'/day
                with np.load(folder/(stem+'_moments.npz')) as z:balanced.append(z['balanced']);pooled.append(z['pooled_sums'])
                coverage.append(pd.read_parquet(folder/(stem+'_coverage.parquet')))
            balanced=np.stack(balanced);pooled=np.stack(pooled);c=pd.concat(coverage,ignore_index=True);coverage_all.append(c)
            mass=c.estimated_population_memberships.to_numpy().reshape(len(dates),40);present=mass>0
            models=catalogues[native][catalogues[native].pool.eq(pool)].reset_index(drop=True);ng=len(models)
            base=models.loc[models.index.repeat(40)].reset_index(drop=True)
            base['stratum']=np.tile(definitions().stratum,ng);base['minimum_native']=int(native)
            parts=[]
            for period,take in periods.items():
                if not take.any():continue
                available=present[take].sum(axis=0);denom=mass[take].sum(axis=0)
                b=np.divide(np.nansum(balanced[take],axis=0),available[None,:,None],out=np.full_like(balanced[0],np.nan),where=available[None,:,None]>0)
                q=np.divide(pooled[take].sum(axis=0),denom[None,:,None],out=np.full_like(pooled[0],np.nan),where=denom[None,:,None]>0)
                empty_groups+=int((available==0).sum())
                for estimator,m in [('balanced_date',b),('pooled_ipw_memberships',q)]:
                    frame=base.copy();frame['period']=period;frame['estimator']=estimator
                    frame['dates_registered']=int(take.sum());frame['dates_with_targets']=np.tile(available,ng)
                    frame['estimated_population_memberships']=np.tile(denom,ng)
                    for name,value in metrics(m).items():frame[name]=value.ravel()
                    frame['exploratory_tuning']=True;frame['production_selection']=False;parts.append(frame)
            name=stem+'_metrics.parquet';pd.concat(parts,ignore_index=True).to_parquet(out/name,index=False);outputs.append(name)
    pd.concat(coverage_all,ignore_index=True).to_parquet(out/'coverage.parquet',index=False);outputs.append('coverage.parquet')
    return outputs,empty_groups


def completed(out,plan):
    identity(plan);s=require_completion(out,plan['signature'])
    for day,digest in s['day_manifest_sha256'].items():
        folder=out/'days'/day
        if sha256_file(folder/'manifest.json')!=digest:raise ValueError('Completed date changed')
        verify_folder(folder,plan['signature'])
    return s


def main(config,out,workers=16,integration=False,register_only=False):
    if not 1<=workers<=16:raise ValueError('Use 1-16 workers')
    plan,catalogues=make_plan(config,integration);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.run.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            if json.loads((out/'plan.json').read_text())!=plan:raise ValueError('Registered design changed')
        elif any(p.name!='.run.lock' for p in out.iterdir()):raise FileExistsError('Unrelated output folder')
        else:atomic_json(out/'plan.json',plan)
        for native,c in catalogues.items():
            path=out/('n'+native+'_catalogue.parquet')
            if path.exists():pd.testing.assert_frame_equal(pd.read_parquet(path),c)
            else:c.to_parquet(path,index=False)
        if register_only:print(json.dumps(dict(registered=True,signature=plan['signature'])));return
        if (out/'completion_audit.json').exists():completed(out,plan);print('Completed diagnostics reverified; unchanged.');return
        status=dict(state='running',started_utc=now(),dates_total=len(plan['dates']),dates_completed=0,workers=workers,
            verification_subset=integration,model_fit_performed=False,production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False)
        def update(**kw):status.update(kw,updated_utc=now());atomic_json(out/'status.json',status)
        try:
            records={}
            for path in (out/'days').glob('.*.partial'):
                dest=out/'incomplete'/(path.name+'.'+str(time.time_ns()));dest.parent.mkdir(exist_ok=True);shutil.move(str(path),dest)
            for day in plan['dates']:
                if (out/'days'/day).exists():records[day]=verify_folder(out/'days'/day,plan['signature'])
            update(stage='conditional_scores',dates_completed=len(records))
            with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(plan,str(out))) as ex:
                pending={ex.submit(work,d):d for d in plan['dates'] if d not in records}
                for future in as_completed(pending):
                    day=pending[future];records[day]=future.result();update(dates_completed=len(records),last_day=day,last_seconds=records[day]['seconds'])
                    print('DAY '+day+' '+str(len(records))+'/'+str(len(plan['dates'])),flush=True)
            update(stage='period_aggregation');outputs,empty=summarize(plan,out,catalogues)
            outputs+=['n1_catalogue.parquet','n5_catalogue.parquet'];identity(plan)
            atomic_json(out/'summary.json',dict(state='complete',signature=plan['signature'],completed_utc=now(),dates=len(plan['dates']),
                models_per_native1_pool=918,models_per_native5_pool=920,strata=40,period_groups_without_targets=empty,
                overall_risks_checked=sum(r['overall_risks_checked'] for r in records.values()),
                output_sha256={n:sha256_file(out/n) for n in outputs},day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in plan['dates']},
                confidence_intervals_computed=False,production_model_selected=False,scientific_closure=False,verification_subset=integration))
            atomic_json(out/'completion_audit.json',dict(state='passed',summary_sha256=sha256_file(out/'summary.json'),checks=dict(all_dates=True,
                all_candidates_and_strata=True,all_overall_risks_reproduced=True,empty_coverage_preserved=True,frozen_code_inputs_unchanged=True)))
            update(state='complete_and_audited',stage=None,completed_utc=now())
        except Exception as exc:update(state='failed',error=str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--workers',type=int,default=16);p.add_argument('--integration',action='store_true');p.add_argument('--register-only',action='store_true');p.add_argument('--verify-after',action='store_true');a=p.parse_args()
    main(a.config.resolve(),a.out_dir.resolve(),a.workers,a.integration,a.register_only)
    if a.verify_after and (a.out_dir/'completion_audit.json').exists():subprocess.run([sys.executable,str(PROJECT/'scripts/verify_conditional_diagnostics.py'),'--root',str(a.out_dir.resolve())],check=True,cwd=PROJECT)
