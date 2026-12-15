#!/usr/bin/env python3
"""Independent minimum-five support, full-family errors and date-risk checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_family import KERNELS
from src.revision.fusion_numerics import support_rows,collapse_support,kernel_moments
from src.revision.fusion_uncertainty import audit_case_risks
from scripts.run_fusion_min5 import completed,check_cache
from scripts.run_rf_stage_a import identity,verify_folder
STATE={}

def real_checks(root,plan):
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z: allowed = support_pools(z)
    contexts = queries = score_checks = 0
    selected = plan['recipes']
    for day in plan['integration_dates']:
        sr = PROJECT/plan['target_source']/'days'/day; f = pd.read_parquet(sr/'targets.parquet')
        innovation = pd.read_parquet(PROJECT/plan['innovation_source']/'days'/day/'innovations.parquet'); np.testing.assert_array_equal(innovation.source_row,np.arange(len(f)))
        f['cams_aod550'] = innovation.cams_aod550.to_numpy()
        with np.load(sr/'fragment_support.npz',allow_pickle=False) as z: tokens = z['tokens'].tolist()
        with np.load(PROJECT/plan['mask_source']/'days'/day/'masks.npz',allow_pickle=False) as z: masks = dict(zip(z['case_ids'].tolist(),z['masks']))
        cache = PROJECT/plan['evaluation_source']/'cache/evaluation'/day
        for pool in plan['pools']:
            targets,links,cases = [pd.read_parquet(cache/(pool+'_'+n+'.parquet')) for n in ('targets','links','cases')]
            qi,ci = links.eval_row.to_numpy(int),links.case_row.to_numpy(int)
            if not plan['moments_only']:
                truth = targets.maiac_aod.to_numpy('f8')[qi]; cams = targets.cams_aod550.to_numpy('f8')[qi]
                off = plan['evaluation_offsets'][pool][day]; lo,hi = off['start'],off['start']+off['rows']; backgrounds = {}; dispersions = {}
                for c in plan['candidates']:
                    base = c['architecture']+'__'+c['sampling_arm']; mid = pool+'__'+base
                    backgrounds[base] = np.load(PROJECT/plan['rf_source']/'models'/('n1__'+mid)/'predictions.npy',mmap_mode='r')[lo:hi][qi]
                    dispersions[base] = np.load(PROJECT/plan['gate_source']/'models'/('n1__'+mid)/'tree_sd.npy',mmap_mode='r')[lo:hi][qi]
            for window in [plan['window_minutes']]:
                stem = pool
                with np.load(root/'days'/day/(stem+'_moments.npz'),allow_pickle=False) as z: moments = {k:z[k] for k in z.files}
                for pos in np.unique(np.linspace(0,len(links)-1,min(6,len(links)),dtype=int)):
                    link = links.iloc[pos]; target = targets.iloc[int(link.eval_row)]; case = cases.iloc[int(link.case_row)]
                    support = collapse_support(support_rows(f,tokens,target.orbit_token,masks[case.case_id],allowed[pool],window,5))
                    ids = support.flat_grid_index.to_numpy(int); qid = int(target.flat_grid_index)
                    for k,(L,aspect) in enumerate(KERNELS):
                        oracle = kernel_moments([LAT[qid//len(LON)]],[LON[qid % len(LON)]],[target.era5_u10],[target.era5_v10],
                            LAT[ids//len(LON)],LON[ids % len(LON)],support.innovation,support.maiac_aod,support.retrieval_fraction,L,aspect)
                        for field,value in oracle.items():
                            if value.dtype.kind in 'bu': np.testing.assert_array_equal(moments[field][k,pos],value[0])
                            else: np.testing.assert_allclose(moments[field][k,pos],value[0],rtol=3e-12,atol=1e-12)
                        queries += 1
                    contexts += 1
                if plan['moments_only']: continue
                stats = pd.read_parquet(root/'days'/day/(stem+'_case_metrics.parquet')).set_index(['model','case_id'])
                for r in selected:
                    prediction = cams.copy() if r['base'] is None else backgrounds[r['base']].copy()
                    if r['gate'] is not None: prediction = np.where(dispersions[r['base']] < r['gate'],prediction,cams)
                    if r['kernel'] is not None:
                        k = r['kernel']; z = np.clip((moments['nearest_km'][k]-r['L'])/(r['L']*(r['taper_end']-1)),0,1)
                        weight = np.clip((1-np.exp(-moments['density'][k]/r['density_constant']))*(1-3*z*z+2*z*z*z),0,1)
                        analysis = moments['observation'][k] if r['branch']=='spatial_only' else cams+moments['innovation'][k]
                        use = weight > 0; prediction[use] = (1-weight[use])*prediction[use]+weight[use]*analysis[use]
                    errors = prediction-truth
                    count = np.bincount(ci,minlength=len(cases))
                    factors = np.divide(cases.N.to_numpy(float),count,out=np.zeros(len(cases)),where=count>0)
                    expected = np.stack([np.bincount(ci,weights=v,minlength=len(cases))*factors for v in [errors**2,errors,np.abs(errors)]],axis=1)
                    actual = stats.loc[[(pool+'__'+r['recipe'],case) for case in cases.case_id],['weighted_sse','weighted_error','weighted_absolute_error']].to_numpy(float)
                    np.testing.assert_allclose(actual,expected,rtol=1e-11,atol=1e-9);score_checks += len(cases)
        print('INDEPENDENT MIN5 SOURCES '+day,flush=True)
    return dict(support_contexts=contexts,kernel_queries=queries,source_case_prediction_comparisons=score_checks)


def init(root,plan):
    global STATE
    STATE={'root':Path(root),'plan':plan}


def audit_day(day):
    root,plan=STATE['root'],STATE['plan'];folder=root/'days'/day
    manifest=verify_folder(folder,plan['signature']);audit=json.loads((folder/'audit.json').read_text())
    if manifest['date']!=day or not manifest['fusion_scores_computed'] or audit['background_reference_comparisons']!=12 or audit['state']!='passed' or not all(audit['checks'].values()):
        raise ValueError('Daily min5 completion differs')
    cache=check_cache(plan,day);values={}
    for pool in plan['pools']:
        canonical=pd.read_parquet(cache/(pool+'_cases.parquet'));stats=pd.read_parquet(folder/(pool+'_case_metrics.parquet'))
        ids=[pool+'__'+r['recipe'] for r in plan['recipes']]
        risk,_,_=audit_case_risks(stats,canonical,ids,pd.read_parquet(folder/(pool+'_date_mse.parquet')),pd.read_parquet(folder/(pool+'_coverage.parquet')))
        values[pool]=risk.to_numpy()[0]
    return day,values


def check_all_dates(root,plan):
    records={}
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(str(root),plan)) as executor:
        tasks=[executor.submit(audit_day,day) for day in plan['dates']]
        for task in as_completed(tasks):
            day,values=task.result();records[day]=values
            if len(records)%100==0 or len(records)==len(plan['dates']):print(f'INDEPENDENT DATE {len(records)}/{len(plan["dates"])}',flush=True)
    values=[]
    for pool in plan['pools']:
        expected=np.array([records[d][pool] for d in plan['dates']]);actual=pd.read_parquet(root/(pool+'_date_mse.parquet'))
        if actual.index.tolist()!=plan['dates'] or actual.columns.tolist()!=[pool+'__'+r['recipe'] for r in plan['recipes']]:raise ValueError('Full date/recipe identities differ')
        np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=1e-15);values.append(expected)
    four=pd.read_parquet(root/'four_context_date_mse.parquet');np.testing.assert_allclose(four,np.mean(values,axis=0),rtol=1e-13,atol=1e-15)
    ranking=pd.read_parquet(root/'candidate_ranking.parquet').set_index('recipe')
    np.testing.assert_allclose(ranking.loc[four.columns,'four_context_rmse'],np.sqrt(four.mean()).to_numpy(),rtol=1e-13,atol=1e-15)
    return {'all_date_pool_recipe_risks_checked':len(plan['dates'])*4*900,'canonical_case_rows_checked':len(plan['dates'])*4*31*900}


def main(root):
    plan=json.loads((root/'plan.json').read_text());identity(plan);summary=completed(root)
    if plan['minimum_native']!=5 or plan['window_minutes']!=30 or summary['days']!=len(plan['dates']) or summary['fusion_scores_computed']==plan['moments_only']:
        raise ValueError('Completed native5 scope differs')
    for day,digest in summary['day_manifest_sha256'].items():
        if sha256_file(root/'days'/day/'manifest.json')!=digest:raise ValueError('Day manifest changed')
    for name,digest in summary['output_sha256'].items():
        if sha256_file(root/name)!=digest:raise ValueError('Summary output changed')
    details=real_checks(root,plan)
    if not plan['moments_only']:details.update(check_all_dates(root,plan))
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock','status.json','run.log','independent_verification.json')]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    command=[sys.executable,str(PROJECT/'scripts/run_fusion_min5.py'),'--config',str(PROJECT/'config/fusion_min5_v1.json'),'--out-dir',str(root),'--workers','1']
    if plan['moments_only']:command.append('--moments-only')
    subprocess.run(command,cwd=PROJECT,check=True,capture_output=True,text=True)
    if before!={str(p.relative_to(root)):sha256_file(p) for p in files}:raise ValueError('Completed min5 resume mutated outputs')
    report={'state':'passed','plan_signature':plan['signature'],'verified_utc':now(),**details,'unchanged_resume_files':len(files),
        'fusion_scores_computed':not plan['moments_only'],'scientific_closure':False,'checks':{'independent_native5_selection_before_reduction':True,
        'all_twelve_single_kernel_oracles':True,'canonical_membership_order':True,'all_recipe_direct_case_scores_or_moments_only':True,
        'all_date_canonical_risks_or_moments_only':True,'completed_resume_unchanged':True}}
    atomic_json(root/'independent_verification.json',report)
    status=json.loads((root/'status.json').read_text());status.update(state='complete_and_independently_verified',verified_utc=now(),updated_utc=now())
    atomic_json(root/'status.json',status);print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);root=p.parse_args().root.resolve()
    try:main(root)
    except Exception as exc:
        status=json.loads((root/'status.json').read_text());status.update(state='failed_independent_verification',error=str(exc),updated_utc=now());atomic_json(root/'status.json',status);raise
