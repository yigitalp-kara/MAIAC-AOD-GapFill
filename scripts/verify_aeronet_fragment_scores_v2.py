#!/usr/bin/env python3
"""Independent blend algebra, external sample/weight arithmetic and report checks."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from src.revision.aeronet_fragment_scores import TASKS,STRATA,PERIODS,forest_id
from scripts.run_aeronet_fragment_scores_v2 import read,require,check_identity,output_manifest,audit_arrays,checked_day


def oracle_selection(r,n,task,d):
    y=r.aeronet_aod550.to_numpy(float);obs=r.observed_native_pixels.to_numpy()>=n
    keep=r.source_complete.to_numpy(bool)&r.reference_complete.to_numpy(bool)&np.isfinite(y)
    if task=='actual_gap':keep &= ~obs
    if task=='station_mask_observed':keep &= obs
    groups=[np.ones(len(r),bool),y<=.2,(y>.2)&(y<=.5),(y>.5)&(y<=.8),(y>.8)&(y<=1),
        (y>1)&(y<=1.5),y>1.5,y>.8,y>1.5,d<=10,(d>10)&(d<=50),(d>50)&(d<=100),
        (d>100)&(d<=200),(d>200)&(d<=400),(d>400)&np.isfinite(d),np.isinf(d),
        (d>100)&np.isfinite(d),r.platform.eq('Terra').to_numpy(),r.platform.eq('Aqua').to_numpy()]
    return np.array(groups)&keep


def oracle_stats(r,pred,sel):
    # Raw MAIAC is stored as float32; promote before products, as in scoring.
    pred=np.asarray(pred,dtype='f8')
    w=np.zeros(sel.shape)
    for g,s in enumerate(sel):
        part=r.loc[s]
        for site,b in part.groupby('site',sort=True):
            w[g,b.index.to_numpy(int)]=1/(part.site.nunique()*len(b))
    yy=np.nan_to_num(r.aeronet_aod550.to_numpy(float),nan=0.)
    pp=np.where(np.isfinite(pred),pred,0.);err=pp-yy
    vals=[err**2,np.abs(err),err,np.broadcast_to(yy,pp.shape),np.broadcast_to(yy**2,pp.shape),pp,pp**2,pp*yy,(pp<0).astype(float)]
    bal=np.stack([np.einsum('mn,gn->mg',x,w) for x in vals],axis=-1)
    pooled=np.stack([np.einsum('mn,gn->mg',x,sel.astype(float)) for x in vals],axis=-1)
    bal[:,~sel.any(axis=1)]=np.nan
    return bal,pooled


def oracle_predictions(p,pool,q,moments):
    root=PROJECT/p['predictions'];ix=q.matrix_row.to_numpy(int)
    cams=np.load(root/'baselines'/(pool+'__cams')/'predictions.npy',mmap_mode='r')[ix]
    bg={};sd={};rf={}
    for m in [x for x in p['models'] if x['pool']==pool]:
        folder=root/'models'/m['result_id'];v=np.load(folder/'predictions.npy',mmap_mode='r')[ix];rf[forest_id(m)]=v
        if m['save_tree_dispersion']:
            key=m['architecture']+'__'+m['sampling_arm'];bg[key]=v;sd[key]=np.load(folder/'tree_sd.npy',mmap_mode='r')[ix]
    rows=[]
    for r in p['recipes']:
        b=cams.copy() if r['base'] is None else bg[r['base']].copy()
        if r['gate'] is not None:b=np.where(sd[r['base']]<r['gate'],b,cams)
        if r['kernel'] is not None:
            k=r['kernel'];near=moments['nearest_km'][k];mass=moments['density'][k]
            z=np.minimum(np.maximum((near-r['L'])/(r['L']*(r['taper_end']-1)),0.),1.)
            c=np.clip((1-np.exp(-mass/r['density_constant']))*(1-3*z*z+2*z*z*z),0,1)
            val=moments['observation'][k] if r['branch']=='spatial_only' else cams+moments['innovation'][k]
            active=c>0;b[active]=(1-c[active])*b[active]+c[active]*val[active]
        rows.append(b)
    rows += [rf[k] for k in sorted(rf)]+[cams,np.load(root/'baselines'/(pool+'__cams_development_bias')/'predictions.npy',mmap_mode='r')[ix]]
    out=np.array(rows);require(out.shape==(920,len(q)) and np.isfinite(out).all(),'Independent candidate population differs');return out


def verify_reports(p,out):
    checked=0
    for pool in p['pools']:
        for n in [1,5]:
            # Candidate axis last-but-one matches the persisted report ordering.
            b=np.zeros((8,3,19,920,9));s=np.zeros_like(b);cnt=np.zeros((8,3,19),int);nd=np.zeros_like(cnt)
            rb=np.zeros((8,19,1,9));rs=np.zeros_like(rb)
            identities={(per,t,g):{k:set() for k in ['sites','locations','clusters']} for per in range(8) for t in range(3) for g in range(19)}
            for day in p['dates']:
                folder=out/'days'/day;c=pd.read_parquet(folder/'coverage.parquet');c=c[c.pool.eq(pool)&c.minimum_native.eq(n)]
                count=c.fragments.to_numpy().reshape(3,19)
                stamp=pd.Timestamp(day);seas={12:'DJF',1:'DJF',2:'DJF',3:'MAM',4:'MAM',5:'MAM',6:'JJA',7:'JJA',8:'JJA',9:'SON',10:'SON',11:'SON'}[stamp.month]
                periods=[PERIODS.index('all'),PERIODS.index(str(stamp.year)),PERIODS.index(seas)]
                with np.load(folder/(pool+'_n'+str(n)+'_statistics.npz'),allow_pickle=False) as z:
                    for per in periods:
                        b[per]+=np.nan_to_num(z['balanced'].transpose(1,2,0,3));s[per]+=z['pooled'].transpose(1,2,0,3)
                        rb[per]+=np.nan_to_num(z['raw_balanced'][2])[:,None,:];rs[per]+=z['raw_pooled'][2][:,None,:]
                        cnt[per]+=count;nd[per]+=count>0
                for per in periods:
                    for i,row in enumerate(c.itertuples()):
                        t,g=divmod(i,19)
                        for key in ['sites','locations','clusters']:identities[per,t,g][key].update(getattr(row,key))
            for raw in [False,True]:
                file=out/'reports'/(pool+'_n'+str(n)+('_raw_maiac.parquet' if raw else '_metrics.parquet'))
                table=pd.read_parquet(file);models=1 if raw else 920
                bb=rb[:,None] if raw else b;ss=rs[:,None] if raw else s
                counts=cnt[:,2:3] if raw else cnt;dates=nd[:,2:3] if raw else nd
                vals=[]
                for num,den in [(bb,dates),(ss,counts)]:
                    avg=np.divide(num,den[...,None,None],out=np.full_like(num,np.nan),where=den[...,None,None]>0)
                    mse,mae,bias,y,y2,pred,pred2,yp,neg=np.moveaxis(avg,-1,0)
                    vy=np.maximum(y2-y*y,0);vp=np.maximum(pred2-pred*pred,0)
                    rr=np.divide(yp-y*pred,np.sqrt(vy*vp),out=np.full_like(mse,np.nan),where=(vy>1e-14)&(vp>1e-14))
                    r2=1-np.divide(mse,vy,out=np.full_like(mse,np.nan),where=vy>1e-14)
                    vals.append(dict(rmse=np.sqrt(np.maximum(mse,0)),mae=mae,bias=bias,pearson_r=np.clip(rr,-1,1),r2=r2,negative_prediction_fraction=neg))
                for name in vals[0]:
                    expected=np.stack([vals[0][name],vals[1][name]],axis=-2).ravel()
                    np.testing.assert_allclose(table[name],expected,rtol=1e-11,atol=2e-12,equal_nan=True)
                expected_ids=['raw_maiac'] if raw else p['candidate_ids']
                np.testing.assert_array_equal(table.candidate_id,np.tile(expected_ids,len(table)//models))
                tasks=['station_mask_observed'] if raw else list(TASKS)
                np.testing.assert_array_equal(table.period,np.repeat(PERIODS,len(tasks)*19*2*models))
                np.testing.assert_array_equal(table.task,np.tile(np.repeat(tasks,19*2*models),8))
                np.testing.assert_array_equal(table.stratum,np.tile(np.repeat(STRATA,2*models),8*len(tasks)))
                np.testing.assert_array_equal(table.weighting,np.tile(np.repeat(['equal_date_site_fragment','pooled_fragment'],models),8*len(tasks)*19))
                expected_counts=np.broadcast_to(counts[...,None,None],(*counts.shape,2,models)).ravel()
                expected_dates=np.broadcast_to(dates[...,None,None],(*dates.shape,2,models)).ravel()
                np.testing.assert_array_equal(table.fragments,expected_counts);np.testing.assert_array_equal(table.dates,expected_dates)
                for column,key in [('stations','sites'),('locations','locations'),('station_clusters','clusters')]:
                    nn=np.array([[[len(identities[per,t,g][key]) for g in range(19)] for t in ([2] if raw else range(3))] for per in range(8)])
                    np.testing.assert_array_equal(table[column],np.broadcast_to(nn[...,None,None],(*nn.shape,2,models)).ravel())
                require(table.pool.eq(pool).all() and table.minimum_native.eq(n).all(),'Report population label changed')
                checked+=len(table)
            print('REPORT ORACLE',pool,n,flush=True)
    return checked


def main(out):
    p=read(out/'plan.json');check_identity(p);s=read(out/'summary.json');a=read(out/'completion_audit.json')
    require(s['state']=='complete' and a['state']=='passed','Incomplete run')
    for name,h in a['output_sha256'].items():require(sha256_file(out/name)==h,'Report changed')
    coverage_rows=statistic_values=prediction_values=0
    for day in p['dates']:
        folder=out/'days'/day;output_manifest(folder,p)
        require(sha256_file(folder/'manifest.json')==s['day_manifest_sha256'][day],'Summary/day differs')
        source=checked_day(PROJECT/p['inputs'],day,p['day_sources'][day]['inputs'],['reference_links.parquet'])
        refs_all=pd.read_parquet(source/'reference_links.parquet').set_index('reference_row',drop=False)
        support_names=[pool+'_queries.parquet' for pool in p['pools']]+[pool+'_n'+str(n)+'_moments.npz' for pool in p['pools'] for n in [1,5]]
        sf=checked_day(PROJECT/p['support'],day,p['day_sources'][day]['support'],support_names)
        coverage=pd.read_parquet(folder/'coverage.parquet')
        for pool in p['pools']:
            q=pd.read_parquet(sf/(pool+'_queries.parquet'));refs=refs_all.loc[q.reference_row].reset_index(drop=True)
            for name in ['reference_row','site','location_id','target_id','orbit_token','flat_grid_index']:np.testing.assert_array_equal(q[name],refs[name])
            for n in [1,5]:
                c=coverage[coverage.pool.eq(pool)&coverage.minimum_native.eq(n)].reset_index(drop=True)
                with np.load(folder/(pool+'_n'+str(n)+'_statistics.npz'),allow_pickle=False) as z:actual={k:z[k] for k in z.files}
                audit_arrays(actual,c)
                with np.load(sf/(pool+'_n'+str(n)+'_moments.npz'),allow_pickle=False) as z:support={k:z[k] for k in z.files}
                cache={}
                for t,task in enumerate(TASKS):
                    scenario='available' if task=='actual_gap' else 'station_mask_50km'
                    sel=oracle_selection(refs,n,task,support[scenario+'__nearest_km'][0])
                    part=c.iloc[t*19:(t+1)*19]
                    np.testing.assert_array_equal(part.fragments,sel.sum(axis=1));np.testing.assert_array_equal(part.stratum,list(STRATA))
                    require(part.task.eq(task).all(),'Coverage task differs')
                    for g,row in enumerate(part.itertuples()):
                        for key,col in [('sites','site'),('locations','location_id'),('clusters','component')]:
                            require(set(getattr(row,key))==set(refs.loc[sel[g],col]),'Coverage identity set differs')
                    coverage_rows+=len(part)
                    if day not in p['integration_dates']:continue
                    if scenario not in cache:
                        m={k.split('__',1)[1]:v for k,v in support.items() if k.startswith(scenario+'__')}
                        cache[scenario]=oracle_predictions(p,pool,q,m);prediction_values+=cache[scenario].size
                    expected_b,expected_s=oracle_stats(refs,cache[scenario],sel)
                    np.testing.assert_allclose(actual['balanced'][:,t],expected_b,rtol=1e-10,atol=3e-12,equal_nan=True)
                    np.testing.assert_allclose(actual['pooled'][:,t],expected_s,rtol=1e-10,atol=3e-11)
                    statistic_values+=expected_b.size+expected_s.size
                    if task=='station_mask_observed':
                        rb,rs=oracle_stats(refs,refs.maiac_aod.to_numpy()[None,:],sel)
                        np.testing.assert_allclose(actual['raw_balanced'][t],rb[0],rtol=1e-11,atol=2e-12,equal_nan=True)
                        np.testing.assert_allclose(actual['raw_pooled'][t],rs[0],rtol=1e-11,atol=2e-12)
                if day in p['integration_dates']:print('INDEPENDENT SCORES',day,pool,n,flush=True)
    reports=verify_reports(p,out)
    files=[x for x in out.rglob('*') if x.is_file() and 'quarantine' not in x.parts and x.name not in ['.lock','status.json','independent_verification.json','run.log']]
    before={str(x.relative_to(out)):sha256_file(x) for x in files}
    cmd=[sys.executable,str(PROJECT/'scripts/run_aeronet_fragment_scores_v2.py'),'--out-dir',str(out),'--workers','1']
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,cwd=PROJECT,check=True,capture_output=True,text=True)
    require(before=={str(x.relative_to(out)):sha256_file(x) for x in files},'Completed resume changed outputs');check_identity(p)
    proof=dict(state='passed',signature=p['signature'],dates=len(p['dates']),coverage_rows_checked=coverage_rows,
        direct_formula_prediction_values=prediction_values,independent_moment_values=statistic_values,report_rows_checked=reports,
        unchanged_resume_files=len(files),performance_metrics_computed=True,confidence_intervals_computed=False,
        production_model_selected=False,scientific_closure=False,verified_utc=now(),
        checks={k:True for k in ['all_candidate_and_source_identities','all_day_reference_and_missingness_populations',
            'independent_blend_gate_taper_algebra','independent_date_site_fragment_moments','raw_maiac_common_sample',
            'empty_groups_are_missing','all_reports_independent_aggregation','all_output_hashes','completed_resume_unchanged']})
    atomic_json(out/'independent_verification.json',proof);print(json.dumps(proof),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);main(a.parse_args().out_dir.resolve())
