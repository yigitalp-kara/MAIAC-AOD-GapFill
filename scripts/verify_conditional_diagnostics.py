#!/usr/bin/env python3
"""Independent conditional labels, case means, predictions and period checks."""
import argparse,json,re,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts import run_conditional_diagnostics as runner
from scripts.run_rf_min5_uncertainty import read_plan


def interval(x,label):
    out=np.ones(len(x),bool)
    for op,value in re.findall(r'(le|lt|ge|gt)_([0-9.]+)',label):
        z=float(value);out &= {'le':np.less_equal,'lt':np.less,'ge':np.greater_equal,'gt':np.greater}[op](x,z)
    return out


def oracle_selection(row,q,links,cases):
    arms=cases.arm.to_numpy()[links.case_row.to_numpy(int)];axis=row['axis'];label=row['label']
    selected=np.isin(arms,['calendar','weather'])
    if axis=='all':return selected
    if axis in ['aod','aod_tail']:condition=interval(q.maiac_aod.to_numpy(float),label)
    elif axis in ['distance','distance_tail']:
        x=links.distance_km_30.to_numpy(float)
        condition=np.isposinf(x) if label=='no_support' else interval(x,label)&np.isfinite(x)
    elif axis=='era5_cloud':condition=interval(np.clip(q.era5_tcc.to_numpy(float),0,1),label)
    elif axis=='wind10m':condition=interval(q.derived_wind_speed_10m.to_numpy(float),label)
    elif axis=='platform':condition=q.platform_terra.to_numpy()==(1 if label=='Terra' else 0)
    elif axis=='surface':condition=q.is_land.to_numpy()==(1 if label=='land' else 0)
    elif axis=='retrieval_fraction':condition=interval(q.observed_native_pixels.to_numpy(float)/q.geometry_native_pixels.to_numpy(float),label)
    elif axis=='cloudy_native':condition=(q.cloudy_native_pixels.to_numpy()==0) if label=='none' else (q.cloudy_native_pixels.to_numpy()>0)
    elif axis=='mask_arm':condition=arms==label
    elif axis=='radius_km':return np.array([x.startswith('circle_') and int(x.split('_')[-1])==int(label) for x in cases.case_id.to_numpy()[links.case_row.to_numpy(int)]])
    else:raise ValueError('Unknown axis')
    return selected&condition


def oracle_moments(y,p,sel,links,cases):
    ci=links.case_row.to_numpy(int);arms={};pooled=np.zeros((len(p),9))
    for i,case in cases.iterrows():
        use=sel&(ci==i)
        if not use.any():continue
        yy=y[use];pp=p[:,use];e=pp-yy
        vals=np.stack([e*e,np.abs(e),e,np.broadcast_to(yy,pp.shape),np.broadcast_to(yy*yy,pp.shape),pp,pp*pp,pp*yy,pp<0],axis=-1)
        arms.setdefault(case.arm,[]).append(vals.mean(axis=1))
        pooled+=vals.sum(axis=1)*(case.N/case.n_256)
    balanced=np.mean([np.mean(a,axis=0) for a in arms.values()],axis=0) if arms else np.full((len(p),9),np.nan)
    return balanced,pooled


def oracle_predictions(native,day,pool,targets,links,mom,models):
    source=runner.STATE['plan']['sources'][native];a=runner.STATE['arrays'][native,pool]
    off=source['offsets'][pool][day];lo=off['start'];hi=lo+off['rows'];qi=links.eval_row.to_numpy(int)
    cams=targets.cams_aod550.to_numpy(float)[qi];recipes={r['recipe']:r for r in source['recipes']};pred=[]
    for model in models:
        if model['kind']=='baseline':p=cams+(runner.STATE['plan']['development_bias'][pool] if model['architecture']=='cams_development_bias' else 0.)
        elif model['kind']!='fusion':p=np.load(PROJECT/model['prediction_file'],mmap_mode='r')[lo:hi][qi]
        else:
            r=recipes[model['recipe']];p=cams.copy() if r['base'] is None else a['backgrounds'][r['base']][lo:hi][qi].copy()
            if r['gate'] is not None:p=np.where(a['sd'][r['base']][lo:hi][qi]<r['gate'],p,cams)
            k=r['kernel']
            if k is not None:
                z=np.clip((mom['nearest_km'][k]-r['L'])/(r['L']*(r['taper_end']-1)),0,1)
                weight=np.clip((1-np.exp(-mom['density'][k]/r['density_constant']))*(1-3*z*z+2*z*z*z),0,1)
                analysis=mom['observation'][k] if r['branch']=='spatial_only' else cams+mom['innovation'][k]
                use=weight>0;p[use]=(1-weight[use])*p[use]+weight[use]*analysis[use]
        pred.append(p)
    return np.asarray(pred)


def manual_metrics(x):
    e,mae,bias,y,y2,p,p2,yp,neg=x;vy=max(y2-y*y,0);vp=max(p2-p*p,0)
    return [np.sqrt(max(e,0)),mae,bias,np.clip((yp-y*p)/np.sqrt(vy*vp),-1,1) if vy>1e-14 and vp>1e-14 else np.nan,1-e/vy if vy>1e-14 else np.nan,neg]


def main(root):
    plan=read_plan(root);runner.completed(root,plan);runner.init(plan,root)
    compared=labels=0
    for day in plan['integration_dates']:
        for native in ['1','5']:
            for pool in plan['pools']:
                t,l,c,m=runner.inputs(native,day,pool);allmodels=[x for x in plan['sources'][native]['models'] if x['pool']==pool]
                ids=[i for i,x in enumerate(allmodels) if x['kind']!='fusion' or i%37==0]
                models=[allmodels[i] for i in ids];p=oracle_predictions(native,day,pool,t,l,m,models);q=t.iloc[l.eval_row.to_numpy(int)];y=q.maiac_aod.to_numpy(float)
                stem='n'+native+'_'+pool
                with np.load(root/'days'/day/(stem+'_moments.npz')) as z:b=z['balanced'][ids];s=z['pooled_sums'][ids]
                cov=pd.read_parquet(root/'days'/day/(stem+'_coverage.parquet'))
                for g,row in enumerate(plan['definitions']):
                    sel=oracle_selection(row,q,l,c);expected_b,expected_s=oracle_moments(y,p,sel,l,c)
                    np.testing.assert_allclose(b[:,g],expected_b,rtol=3e-11,atol=3e-13,equal_nan=True)
                    np.testing.assert_allclose(s[:,g],expected_s,rtol=3e-11,atol=1e-8,equal_nan=True)
                    assert int(sel.sum())==cov.iloc[g].sample_memberships
                    assert len(np.unique(l.eval_row.to_numpy()[sel]))==cov.iloc[g].unique_targets
                    assert len(np.unique(l.case_row.to_numpy()[sel]))==cov.iloc[g].populated_cases
                    mass=sum(float(c.iloc[i].N/c.iloc[i].n_256)*int((sel&(l.case_row.to_numpy()==i)).sum()) for i in np.unique(l.case_row.to_numpy()[sel]))
                    np.testing.assert_allclose(mass,cov.iloc[g].estimated_population_memberships,rtol=1e-13,atol=1e-9)
                    compared+=len(ids)*9*2;labels+=1
        print('INDEPENDENT CONDITIONAL '+day,flush=True)
    periods_checked=0;names=['rmse','mae','bias','pearson_r','r2','negative_prediction_fraction']
    for native in ['1','5']:
        for pool in plan['pools']:
            models=[x for x in plan['sources'][native]['models'] if x['pool']==pool];indices=[0,len(models)//2,len(models)-1];stem='n'+native+'_'+pool
            daily=[];sums=[];mass=[]
            for day in plan['dates']:
                with np.load(root/'days'/day/(stem+'_moments.npz')) as z:daily.append(z['balanced'][indices]);sums.append(z['pooled_sums'][indices])
                mass.append(pd.read_parquet(root/'days'/day/(stem+'_coverage.parquet')).estimated_population_memberships.to_numpy())
            daily=np.array(daily);sums=np.array(sums);mass=np.array(mass)
            report=pd.read_parquet(root/(stem+'_metrics.parquet')).set_index(['result_id','stratum','period','estimator'])
            for period in report.index.get_level_values('period').unique():
                if period=='all':take=np.ones(len(plan['dates']),bool)
                elif period.startswith('year_'):take=np.array([d.startswith(period[5:]) for d in plan['dates']])
                else:
                    months={'DJF':[12,1,2],'MAM':[3,4,5],'JJA':[6,7,8],'SON':[9,10,11]}[period]
                    take=np.array([int(d[5:7]) in months for d in plan['dates']])
                for mi,index in enumerate(indices):
                    for g,row in enumerate(plan['definitions']):
                        valid=take&(mass[:,g]>0)
                        for estimator in ['balanced_date','pooled_ipw_memberships']:
                            if not valid.any():m=np.full(9,np.nan)
                            elif estimator=='balanced_date':m=daily[valid,mi,g].mean(axis=0)
                            else:m=sums[take,mi,g].sum(axis=0)/mass[take,g].sum()
                            actual=report.loc[(models[index]['result_id'],row['stratum'],period,estimator)]
                            assert actual.dates_with_targets==int(valid.sum()) and actual.dates_registered==int(take.sum())
                            np.testing.assert_allclose(actual[names].to_numpy(float),manual_metrics(m),rtol=2e-10,atol=2e-12,equal_nan=True);periods_checked+=1
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ['status.json','run.log','.run.lock','independent_verification.json']]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    cmd=[sys.executable,str(PROJECT/'scripts/run_conditional_diagnostics.py'),'--config',str(PROJECT/'config/conditional_diagnostics_v1.json'),'--out-dir',str(root),'--workers','1']
    if plan['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,check=True,cwd=PROJECT,capture_output=True,text=True)
    if before!={str(p.relative_to(root)):sha256_file(p) for p in files}:raise ValueError('Completed resume changed outputs')
    record=dict(state='passed',verified_utc=now(),plan_signature=plan['signature'],independent_stratum_contexts=labels,
        direct_signed_moment_values_checked=compared,period_metric_rows_checked=periods_checked,unchanged_resume_files=len(files),
        checks=dict(independent_stratum_selection=True,independent_signed_blend_predictions=True,independent_case_arm_stratum_arithmetic=True,
            original_sampling_weights=True,empty_group_nan_and_coverage=True,all_periods_two_estimands_three_fixed_models=True,
            full_completion_hashes=True,completed_resume_unchanged=True),scientific_closure=False)
    atomic_json(root/'independent_verification.json',record)
    status=json.loads((root/'status.json').read_text());status.update(state='complete_and_independently_verified',verified_utc=now(),updated_utc=now());atomic_json(root/'status.json',status);print(json.dumps(record))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=p.parse_args().root.resolve()
    try:main(root)
    except Exception as exc:
        status=json.loads((root/'status.json').read_text());status.update(state='failed_independent_verification',error=str(exc),updated_utc=now());atomic_json(root/'status.json',status);raise
