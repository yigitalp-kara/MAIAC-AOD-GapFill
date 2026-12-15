#!/usr/bin/env python3
"""Independent cohort, availability, native/grid and complete-day metric audit."""
import argparse,json,sys,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
from scripts.run_aeronet_native_neighborhood import read,require,check,manifest_check,RADII,VARIANTS

def independent_metrics(frame,pred,mask,weighting):
    f=frame.loc[mask];y=f.reference.to_numpy(float);x=np.asarray(pred,dtype="f8")[mask]
    if not len(f):return [np.nan]*6
    if weighting=='pooled_row':w=np.full(len(f),1/len(f))
    else:
        u,di=np.unique(f.date.to_numpy(),return_inverse=True);_,si=np.unique(f.site.to_numpy(),return_inverse=True);groups,gi,cnt=np.unique(np.column_stack([di,si]),axis=0,return_inverse=True,return_counts=True);per_day=np.bincount(groups[:,0],minlength=len(u));w=1/(len(u)*per_day[di]*cnt[gi])
    e=x-y;err=w@(e*e);my=w@y;mx=w@x;vy=w@(y*y)-my*my;vx=w@(x*x)-mx*mx;corr=np.clip((w@(x*y)-mx*my)/np.sqrt(vy*vx),-1,1) if vy>1e-14 and vx>1e-14 else np.nan
    return [np.sqrt(err),w@abs(e),w@e,corr,1-err/vy if vy>1e-14 else np.nan,w@(x<0)]

def verify_metrics(rows,frame,pred,eligible):
    checks=0;y=frame.reference.to_numpy(float)
    for group,sel in [('all',np.ones(len(y),bool)),('low_le_0.2',y<=.2),('high_gt_0.8',y>.8),('extreme_gt_1.5',y>1.5)]:
        mask=eligible&sel;f=frame.loc[mask]
        for w in ['equal_date_site','pooled_row']:
            r=rows[rows.stratum.eq(group)&rows.weighting.eq(w)];require(len(r)==1,'Metric identity differs');r=r.iloc[0]
            require(r.rows==len(f) and r.dates==f.date.nunique() and r.stations==f.site.nunique() and r.station_clusters==f.component.nunique(),'Metric population differs')
            expect=independent_metrics(frame,pred,mask,w);np.testing.assert_allclose(np.asarray([r[k] for k in ['rmse','mae','bias','pearson_r','r2','negative_prediction_fraction']],float),expect,equal_nan=True,rtol=2e-10,atol=3e-12);checks+=1
    return checks

def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args();root=args.out_dir.resolve();p=read(root/'plan.json');check(p);s=read(root/'summary.json');v=read(root/'completion_audit.json');require(s['state']=='complete' and v['state']=='passed','Incomplete native stage')
    for n,h in v['output_sha256'].items():require(sha256_file(root/n)==h,'Output changed')
    mapping=read(root/'mapping_manifest.json');require(mapping['safe_counts']=={'5':91,'10':90,'25':85},'Radius eligibility changed')
    for n,h in mapping['output_sha256'].items():require(sha256_file(root/n)==h,'Native mapping changed')
    parts=[];central=0;source_rows=0
    for day in p['dates']:
        folder=root/'days'/day;manifest_check(folder,p);require(sha256_file(folder/'manifest.json')==s['day_manifest_sha256'][day],'Day manifest changed');source=PROJECT/p['inputs']/'days'/day
        require(sha256_file(source/'manifest.json')==p['day_sources'][day]['manifest_sha256'],'Source identity changed');m=read(source/'manifest.json');require(sha256_file(source/'reference_links.parquet')==m['output_sha256']['reference_links.parquet'],'Source references changed')
        refs=pd.read_parquet(source/'reference_links.parquet');f=pd.read_parquet(folder/'native_refs.parquet');pd.testing.assert_frame_equal(f[list(refs)],refs,check_exact=True);safe=f.safe_radius_km.gt(0);np.testing.assert_array_equal(f.loc[safe,'geometry_r0_owned'],refs.loc[safe,'geometry_native_pixels']);np.testing.assert_array_equal(f.loc[safe,'observed_r0_owned'],refs.loc[safe,'observed_native_pixels']);np.testing.assert_allclose(f.loc[safe,'aod_r0_owned'],refs.loc[safe,'maiac_aod'],rtol=3e-7,atol=1e-8,equal_nan=True);central+=int(safe.sum());source_rows+=len(f)
        for rad in RADII:
            sf=f['safe_r'+str(rad)].to_numpy(bool)
            for variant in VARIANTS:
                suffix=f'r{rad}_{variant}';g=f['geometry_'+suffix].to_numpy(float);n=f['observed_'+suffix].to_numpy(float);y=f['aod_'+suffix].to_numpy(float)
                require(np.isfinite(g[sf]).all() and np.isfinite(n[sf]).all() and np.isnan(g[~sf]).all() and np.isnan(n[~sf]).all() and (g[sf]>=n[sf]).all() and (n[sf]>=0).all(),'Native coverage differs');require(np.isfinite(y[sf&(n>0)]).all() and np.isnan(y[~(sf&(n>0))]).all(),'Native AOD availability differs')
        parts.append(f)
    f=pd.concat(parts,ignore_index=True);pd.testing.assert_frame_equal(f,pd.read_parquet(root/'native_references.parquet'),check_exact=True);require(source_rows==s['reference_rows'] and central==s['central_rows_checked'],'Totals differ')
    f=f.rename(columns={'aeronet_aod550':'reference'});report=pd.read_parquet(root/'metrics.parquet');daily=pd.read_parquet(root/'daily_neighborhood_references.parquet');coverage=pd.read_parquet(root/'coverage.parquet');checks=0;grid_coverage={}
    for n in [1,5]:grid_coverage[str(n)]=int((f.primary_reference_eligible&f.observed_native_pixels.ge(n)).sum())
    for rad in RADII:
        safe=f['safe_r'+str(rad)].to_numpy(bool)
        for variant in VARIANTS:
            suf=f'r{rad}_{variant}'
            for n in [1,5]:
                filt=lambda a:a.radius_km.eq(rad)&a.variant.eq(variant)&a.minimum_native.eq(n)
                c=coverage[filt(coverage)].iloc[0];eligible=f.primary_reference_eligible.to_numpy(bool);av=eligible&safe&f['observed_'+suf].ge(n).to_numpy();gv=eligible&safe&f.observed_native_pixels.ge(n).to_numpy();common=av&gv;require(c.native_available==av.sum() and c.grid_available==gv.sum() and c.common==common.sum() and c.safe_reference_rows==(eligible&safe).sum() and c.unsafe_circle==(eligible&~safe).sum(),'Coverage report mismatch')
                base=report[filt(report)&report.level.eq('fragment')]
                for model,pred,pop,mask in [('native',f['aod_'+suf].to_numpy(),'available',av),('grid',f.maiac_aod.to_numpy(),'available',gv),('native',f['aod_'+suf].to_numpy(),'common',common),('grid',f.maiac_aod.to_numpy(),'common',common)]:checks+=verify_metrics(base[base.method.eq(model)&base.population.eq(pop)],f,pred,mask)
                dd=daily[filt(daily)].reset_index(drop=True);g=f.assign(valid_native=safe&f['observed_'+suf].ge(n).to_numpy(),valid_grid=safe&f.observed_native_pixels.ge(n).to_numpy(),wy=f.reference*f.weight_geometry,wn=f['aod_'+suf]*f.weight_geometry,wg=f.maiac_aod*f.weight_geometry).groupby(['date','location_id'],sort=False);x=g.agg(native_ok=('valid_native','all'),grid_ok=('valid_grid','all'),ref_ok=('primary_reference_eligible','all'),y=('wy','sum'),native_sum=('wn','sum'),grid_sum=('wg','sum')).reset_index();np.testing.assert_array_equal(dd[['date','location_id']].to_numpy(),x[['date','location_id']].to_numpy());np.testing.assert_allclose(dd.reference,x.y.where(x.ref_ok),rtol=1e-12,atol=1e-13,equal_nan=True);np.testing.assert_allclose(dd.native,x.native_sum.where(x.native_ok),rtol=1e-12,atol=1e-13,equal_nan=True);np.testing.assert_allclose(dd.grid,x.grid_sum.where(x.grid_ok),rtol=1e-12,atol=1e-13,equal_nan=True)
                avd=dd.eligible.to_numpy(bool)&np.isfinite(dd.native);gvd=dd.eligible.to_numpy(bool)&np.isfinite(dd.grid);cd=avd&gvd;base=report[filt(report)&report.level.eq('daily_complete_reference')]
                for model,pred,pop,mask in [('native',dd.native.to_numpy(),'available',avd),('grid',dd.grid.to_numpy(),'available',gvd),('native',dd.native.to_numpy(),'common',cd),('grid',dd.grid.to_numpy(),'common',cd)]:checks+=verify_metrics(base[base.method.eq(model)&base.population.eq(pop)],dd,pred,mask)
    require(checks==s['metrics_rows']==len(report),'Report row count differs')
    files=[x for x in root.rglob('*') if x.is_file() and x.name not in ['.lock','status.json','independent_verification.json'] and 'quarantine' not in x.parts];before={str(x.relative_to(root)):sha256_file(x) for x in files};cmd=[sys.executable,str(PROJECT/'scripts/run_aeronet_native_neighborhood.py'),'--out-dir',str(root),'--workers','1']
    if p['verification_subset']:cmd.append('--integration')
    subprocess.run(cmd,cwd=PROJECT,check=True,capture_output=True);require(before=={str(x.relative_to(root)):sha256_file(x) for x in files},'Completed resume changed files');check(p)
    proof=dict(state='passed',signature=p['signature'],verifier_sha256=sha256_file(Path(__file__)),reference_rows_checked=source_rows,central_parity_rows_checked=central,metrics_rows_checked=checks,grid_available_all_eligible_locations=grid_coverage,unchanged_resume_files=len(files),checks={k:True for k in ['source_reference_identity','all_central_cell_counts_and_means','unavailable_radius_and_counts','common_available_cohorts','complete_daily_composition','independent_metrics','completed_resume_unchanged']},production_model_selected=False,scientific_closure=False,verified_utc=now());atomic_json(root/'independent_verification.json',proof);print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
