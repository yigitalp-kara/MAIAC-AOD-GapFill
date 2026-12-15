#!/usr/bin/env python3
"""Cache actual and station-masked spatial support on the full tuning cohort."""
import argparse, fcntl, json, os, shutil, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, identity_hash, sha256_file
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_evaluation import temporal_reductions
from src.revision.fusion_family import empty_moments, FIELDS
from src.revision.aeronet_fusion_support import queries, compute_context, SCENARIOS
from scripts.prepare_tuning_target_samples import checked_input
STATE = {}


def read(p): return json.loads(p.read_text())
def require(v, message):
    if not v: raise ValueError(message)


def make_plan(config, integration):
    d = read(config); roots = {k:PROJECT/d[k] for k in ['inputs', 'predictions', 'innovations', 'target_source']}
    paths = [config, Path(__file__)]+[PROJECT/x for x in [
        'scripts/verify_aeronet_fusion_support.py', 'tests/test_aeronet_fusion_support.py',
        'src/revision/aeronet_fusion_support.py', 'src/revision/fusion_evaluation.py',
        'src/revision/fusion_numerics.py', 'src/revision/fusion_family.py',
        'src/revision/temporal_support.py', 'src/revision/tuning_inputs.py',
        'src/revision/build_daily_features.py', 'scripts/prepare_tuning_target_samples.py',
        'config/expanded_tuning_protocol_v1.json', d['numerical_contract']]]
    plans = {}
    for key, root in roots.items():
        p, s, a = [read(root/n) for n in ['plan.json', 'summary.json', 'completion_audit.json']]
        require(s['state']=='complete' and a['state']=='passed' and all(a['checks'].values()), 'Incomplete source: '+key)
        require(s['signature']==p['signature'], 'Source signature differs')
        if 'summary_sha256' in a: require(a['summary_sha256']==sha256_file(root/'summary.json'), 'Source summary changed')
        else: require(a['output_sha256']['summary.json']==sha256_file(root/'summary.json'), 'Source summary changed')
        paths += [root/n for n in ['plan.json', 'summary.json', 'completion_audit.json']]
        if key in ['inputs', 'predictions']:
            proof = read(root/'independent_verification.json')
            require(proof['state']=='passed' and all(proof['checks'].values()) and proof['signature']==p['signature'], 'Independent source verification required')
            paths.append(root/'independent_verification.json')
        plans[key] = p
    require(plans['inputs']['signature']==d['input_signature'] and plans['predictions']['signature']==d['prediction_signature'] and plans['innovations']['signature']==d['innovation_signature'], 'Wrong source version')
    require(plans['predictions']['active_input_signature']==d['input_signature'], 'Prediction/input link changed')
    dates = plans['inputs']['dates']; require(len(dates)==1067 and dates==plans['predictions']['dates']==plans['innovations']['dates'], 'Full common tuning calendar required')
    require(not plans['inputs']['verification_subset'] and not plans['predictions']['verification_subset'], 'Full sources required')
    require(d['window_minutes']==30 and d['minimum_native']==[1,5] and d['scenarios']==list(SCENARIOS), 'Unregistered support scope')
    base = PROJECT/d['calendar_design']; paths += [base/'calendar.csv', base/'spatial_masks.npz']
    calendar = pd.read_csv(base/'calendar.csv')
    require(dates==calendar.loc[calendar.phase.eq('tuning')&calendar.phase_eligible,'date'].tolist(), 'Calendar differs')
    selected = d['integration_dates'] if integration else dates
    day_sources = {}
    for day in selected:
        row = {}
        for key in ['inputs', 'innovations', 'target_source']:
            folder = roots[key]/'days'/day; m = read(folder/'manifest.json')
            require(m['signature']==plans[key]['signature'], 'Day/source signature differs')
            row[key] = sha256_file(folder/'manifest.json')
        day_sources[day] = row
    matrices = {}
    for pool in d['pools']:
        folder = roots['predictions']/'matrices'/pool; m = read(folder/'manifest.json')
        require(m['signature']==d['prediction_signature'], 'Prediction matrix signature differs')
        require(sha256_file(folder/'identity.parquet')==m['output_sha256']['identity.parquet'], 'Matrix identity changed')
        paths += [folder/'manifest.json', folder/'identity.parquet']; matrices[pool] = m['rows']
    p = {**d, 'dates':selected, 'verification_subset':bool(integration), 'day_sources':day_sources,
         'source_signatures':{k:v['signature'] for k,v in plans.items()}, 'matrix_rows':matrices,
         'source_sha256':{str(x.resolve()):sha256_file(x) for x in paths}, 'registered_utc':now()}
    p['signature'] = identity_hash(p); return p


def check_identity(p):
    require(identity_hash({k:v for k,v in p.items() if k!='signature'})==p['signature'], 'Plan changed')
    for path, h in p['source_sha256'].items(): require(sha256_file(Path(path))==h, 'Registered source/code changed: '+path)


def init(p, out):
    global STATE
    STATE = dict(plan=p, out=Path(out), summaries={}, matrices={})
    for key in ['inputs', 'innovations', 'target_source']: STATE['summaries'][key] = read(PROJECT/p[key]/'summary.json')
    with np.load(PROJECT/p['calendar_design']/'spatial_masks.npz', allow_pickle=False) as z:
        STATE['allowed'] = support_pools(z)
        primary = ~z['primary_excluded'].ravel()
        STATE['targets'] = {'primary':primary, **{k:primary & z[k+'_validation'].ravel() for k in p['pools'][1:]}}
    for pool in p['pools']:
        f = pd.read_parquet(PROJECT/p['predictions']/'matrices'/pool/'identity.parquet')
        STATE['matrices'][pool] = {day:b.reset_index(drop=True) for day,b in f.groupby('date', sort=False)}


def inputs_for_day(p, day):
    sf = PROJECT/p['target_source']/'days'/day; inf = PROJECT/p['innovations']/'days'/day; st = PROJECT/p['inputs']/'days'/day
    for key, folder, names in [('target_source', sf, ['targets.parquet','fragment_support.npz']),
                               ('innovations', inf, ['innovations.parquet']), ('inputs', st, ['features.parquet','reference_links.parquet'])]:
        require(sha256_file(folder/'manifest.json')==p['day_sources'][day][key], 'Day manifest changed')
        m = read(folder/'manifest.json')
        for name in names: require(sha256_file(folder/name)==m['output_sha256'][name], 'Day data changed: '+name)
    require(read(inf/'manifest.json')['source_manifest_sha256']==p['day_sources'][day]['target_source'], 'Innovation source differs')
    f = pd.read_parquet(sf/'targets.parquet', columns=['orbit_token','flat_grid_index','maiac_aod','observed_native_pixels','geometry_native_pixels'])
    inn = pd.read_parquet(inf/'innovations.parquet')
    np.testing.assert_array_equal(inn.source_row, np.arange(len(f)))
    np.testing.assert_array_equal(inn.innovation, f.maiac_aod.to_numpy('f8')-inn.cams_aod550.to_numpy('f8'))
    f['cams_aod550'] = inn.cams_aod550.to_numpy()
    with np.load(sf/'fragment_support.npz', allow_pickle=False) as z: tokens = z['tokens'].tolist()
    features = pd.read_parquet(st/'features.parquet'); refs = pd.read_parquet(st/'reference_links.parquet')
    require(set(refs.orbit_token)<=set(tokens) and refs.date.eq(day).all(), 'Station clock/date missing')
    return f, tokens, features, refs


def checked_folder(folder, p):
    m = read(folder/'manifest.json'); require(m['signature']==p['signature'], 'Output registration differs')
    for name,h in m['output_sha256'].items(): require(sha256_file(folder/name)==h, 'Output changed: '+str(folder/name))
    return m


def audit_moments(arrays, n):
    for scenario in SCENARIOS:
        for name in FIELDS:
            a = arrays[scenario+'__'+name]; require(a.shape==(12,n), 'Moment shape differs')
            if name=='nearest_km': require(not np.isnan(a).any() and (a>=0).all(), 'Invalid nearest distance')
            else: require(np.isfinite(a).all(), 'Nonfinite moment')
            if name in ['density','count']: require((a>=0).all(), 'Negative support mass')
        count = arrays[scenario+'__count']; no = count==0
        for name in ['density','innovation','observation']: require((arrays[scenario+'__'+name][no]==0).all(), 'Unsupported moment not zero')
    require((arrays['station_mask_50km__nearest_km']+1e-9>=arrays['available__nearest_km']).all(), 'Mask decreased nearest distance')


def work(day):
    s = STATE; p = s['plan']; out = s['out']; start = time.monotonic(); folder = out/'days'/day
    if folder.exists(): return checked_folder(folder,p)
    temp = folder.with_name('.'+day+'.partial')
    if temp.exists():
        quarantine = out/'quarantine'; quarantine.mkdir(exist_ok=True)
        os.replace(temp, quarantine/(day+'_'+str(time.time_ns())))
    temp.mkdir(parents=True)
    f,tokens,features,refs = inputs_for_day(p,day)
    qq = {}; counts = {}; total_contexts = 0
    for pool in p['pools']:
        matrix = s['matrices'][pool].get(day, pd.DataFrame(columns=['date','target_id','flat_grid_index','orbit_token','matrix_row']))
        q = queries(refs,features,matrix); ids = refs.flat_grid_index.to_numpy(int)
        np.testing.assert_array_equal(q.reference_row, refs.loc[s['targets'][pool][ids],'reference_row'])
        q.to_parquet(temp/(pool+'_queries.parquet'), index=False); qq[pool] = q; counts[pool] = len(q)
    require(sum(counts.values())==2*len(refs), 'Station band partition differs')
    for minimum in p['minimum_native']:
        selection,reduced = temporal_reductions(f,tokens,p['window_minutes'],minimum)
        for pool,q in qq.items():
            result = {scenario:empty_moments(len(q)) for scenario in SCENARIOS}; assigned = np.zeros(len(q),bool)
            groups = {}
            for i,token in enumerate(q.orbit_token): groups.setdefault(selection[token],[]).append(i)
            for key,positions in groups.items():
                positions = np.asarray(positions,int); support = reduced[key]; ids = support.flat_grid_index.to_numpy(int)
                support = support.loc[s['allowed'][pool][ids]]
                context = compute_context(q.iloc[positions],support)
                for scenario in SCENARIOS:
                    for name in FIELDS: result[scenario][name][:,positions] = context[scenario][name]
                assigned[positions] = True; total_contexts += 1
            require(assigned.all(), 'Unassigned query')
            arrays = {scenario+'__'+name:a for scenario,m in result.items() for name,a in m.items()}
            audit_moments(arrays,len(q)); np.savez_compressed(temp/(pool+'_n'+str(minimum)+'_moments.npz'), **arrays)
    audit = dict(date=day,reference_rows=len(refs),query_rows=counts,source_rows=len(f),support_contexts=total_contexts,
        source_complete=bool(read(PROJECT/p['inputs']/'days'/day/'manifest.json')['source_complete']),
        seconds=time.monotonic()-start,performance_metrics_computed=False,model_fit_performed=False)
    atomic_json(temp/'audit.json',audit)
    manifest = dict(signature=p['signature'],**audit,output_sha256={x.name:sha256_file(x) for x in temp.iterdir()},completed_utc=now())
    atomic_json(temp/'manifest.json',manifest); os.replace(temp,folder); return manifest


def summarize(p,out):
    manifests = [checked_folder(out/'days'/day,p) for day in p['dates']]
    summary = dict(state='complete',signature=p['signature'],dates=len(p['dates']),verification_subset=p['verification_subset'],
        reference_rows=sum(x['reference_rows'] for x in manifests),query_rows=sum(sum(x['query_rows'].values()) for x in manifests),
        support_contexts=sum(x['support_contexts'] for x in manifests),median_day_seconds=float(np.median([x['seconds'] for x in manifests])),
        scenarios=list(SCENARIOS),minimum_native=p['minimum_native'],kernels=12,performance_metrics_computed=False,
        model_fit_performed=False,production_model_selected=False,calibration_or_final_values_opened=False,scientific_closure=False,
        day_manifest_sha256={day:sha256_file(out/'days'/day/'manifest.json') for day in p['dates']},completed_utc=now())
    require(summary['query_rows']==2*summary['reference_rows'], 'Full band partition differs')
    if not p['verification_subset']: require(summary['reference_rows']==194188, 'Full reference universe differs')
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'completion_audit.json',dict(state='passed',signature=p['signature'],summary_sha256=sha256_file(out/'summary.json'),
        checks={k:True for k in ['all_source_and_output_hashes','all_query_identity_and_band_partitions','both_native_populations_and_scenarios',
                                'finite_moments_and_missing_support','no_scoring_or_refit','frozen_sources']},completed_utc=now()))
    return summary


def main():
    a=argparse.ArgumentParser();a.add_argument('--config',type=Path,default=PROJECT/'config/aeronet_fusion_support_v1.json')
    a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16)
    a.add_argument('--integration',action='store_true');a.add_argument('--integration-dir',type=Path);a.add_argument('--verify-after',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'plan.json').exists():
            p=read(out/'plan.json');require(p['verification_subset']==args.integration,'Scope differs');check_identity(p)
        else:
            require(not [x for x in out.iterdir() if x.name!='.lock'],'Nonempty unregistered output');p=make_plan(args.config,args.integration)
            if not args.integration:
                require(args.integration_dir is not None,'Verified integration required')
                ip=read(args.integration_dir/'plan.json');v=read(args.integration_dir/'independent_verification.json')
                require(v['state']=='passed' and v['signature']==ip['signature'] and all(v['checks'].values()),'Integration did not pass')
                require(ip['verification_subset'] and ip['dates']==p['integration_dates'],'Wrong integration scope')
                require(p['source_sha256']==ip['source_sha256'],'Integration source/code differs')
            atomic_json(out/'plan.json',p)
        if (out/'completion_audit.json').exists():
            require(read(out/'completion_audit.json')['summary_sha256']==sha256_file(out/'summary.json'),'Summary changed')
            for day in p['dates']:checked_folder(out/'days'/day,p)
            print('COMPLETE RESUME UNCHANGED',flush=True);return
        status=dict(state='running',dates_total=len(p['dates']),dates_completed=0,workers=args.workers,started_utc=now())
        atomic_json(out/'status.json',status)
        try:
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(p,str(out))) as pool:
                jobs={pool.submit(work,day):day for day in p['dates']}
                for f in as_completed(jobs):
                    m=f.result();status.update(dates_completed=status['dates_completed']+1,last_day=m['date'],last_day_seconds=m['seconds'],updated_utc=now())
                    atomic_json(out/'status.json',status)
                    if status['dates_completed']%25==0 or args.integration:print('PROGRESS',status['dates_completed'],m['date'],round(m['seconds'],2),flush=True)
            check_identity(p);s=summarize(p,out);status.update(state='complete',completed_utc=now());atomic_json(out/'status.json',status)
            print(json.dumps({k:v for k,v in s.items() if k!='day_manifest_sha256'}),flush=True)
            if args.verify_after:
                fcntl.flock(lock,fcntl.LOCK_UN);subprocess.run([sys.executable,str(PROJECT/'scripts/verify_aeronet_fusion_support.py'),'--out-dir',str(out)],check=True)
                status.update(state='complete_and_independently_verified',verified_utc=now());atomic_json(out/'status.json',status)
        except Exception as exc:
            status.update(state='failed',error=repr(exc),updated_utc=now());atomic_json(out/'status.json',status);raise


if __name__=='__main__':main()
