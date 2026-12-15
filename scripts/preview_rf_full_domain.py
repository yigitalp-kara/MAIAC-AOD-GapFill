#!/usr/bin/env python3
"""One-day illustrative frozen RF extrapolation on no-geometry cells. No refit or product change."""
from pathlib import Path
import argparse,sys,json
import numpy as np,pandas as pd
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P/'scripts')]
from src.revision.subdaily import SubdailyReader,load_sources,VARIABLES,INTERVAL
from src.features.feature_engineering import build_feature_dict
from src.revision.build_daily_features import LAT,LON,SHAPE,sha256_file,atomic_json
from run_calibration_evaluation import ACQ,AC,fore
from controlled_cost_worker import model_loader
from global_land_mask import globe
INDEX=P/'data/subdaily_predictors/header_index_v1'
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def features_at_ref(day,reader,lats,lons,utcs):
    raw={k:{} for k in VARIABLES}
    for ds,ps in VARIABLES.items():
        spacing=3 if ds=='cams' else 1
        lower=(np.floor((utcs+1e-12)/spacing)*spacing).astype(int)
        upper=lower+spacing
        f=np.clip((utcs-lower)/spacing,0,1)
        for param,name in ps.items():
            if param in INTERVAL:
                hours=np.where(f>1e-12,upper,lower);supports={h:(hours==h).astype(float) for h in np.unique(hours)}
            else:
                supports={h:np.where(lower==h,1-f,0)+np.where(upper==h,f,0) for h in sorted(set(lower)|set(upper))}
            v=np.zeros(len(lats),float)
            for h,w in supports.items():
                m=w>0
                if not m.any():continue
                field,_=reader.field(ds,param,pd.Timestamp(day,tz='UTC')+pd.Timedelta(hours=int(h)))
                v[m]+=w[m]*field((lats[m],lons[m]))
            req(np.isfinite(v).all(),'Nonfinite '+name);raw[ds][name]=v
    # Verify independent single-cell scalar reader values and exact prediction schema.
    checked=0
    for i in np.unique(np.linspace(0,len(lats)-1,min(4,len(lats)),dtype=int)):
        t=pd.Timestamp(day,tz='UTC')+pd.Timedelta(hours=float(utcs[i]));r,_=reader.raw_features(t,np.array([lats[i]]),np.array([lons[i]]))
        for ds,ps in VARIABLES.items():
            for name in ps.values():np.testing.assert_allclose(raw[ds][name][i],r[ds][name][0],rtol=2e-9,atol=1e-12);checked+=1
    f=build_feature_dict(raw['cams'],raw['era5'],lats,lons,globe.is_land(lats,lons).astype('u1'),pd.Timestamp(day).dayofyear)
    return pd.DataFrame({k:np.asarray(v,'f4') for k,v in f.items()}),checked
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);a=ap.parse_args();src=a.source.resolve();out=a.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    sha=sha256_file(src);manifest=json.loads((src.parent/'manifest.json').read_text());req(sha==manifest['output_sha256']['aod550.nc'],'Source hash mismatch')
    p=json.loads((P/'results/rebuild_2026_12_09/full_production_orbits_v2/plan.json').read_text());model,meta,_=model_loader(p['model'])
    with Dataset(src) as nc:
        nc.set_auto_mask(False);day=nc.date;primary=nc['aod550'][0].copy();hybrid=nc['aod550_full_domain'][0].copy();camsfull=nc['aod550_cams_full_domain'][0].copy();flag=nc['full_domain_source'][0].copy();clock=nc['full_domain_reference_utc_hour'][:].copy()
    missing=flag>0;ii,jj=np.where(missing);y=LAT[ii];x=LON[jj];req(len(y)>0 and np.isnan(primary[missing]).all(),'No fallback population')
    vals=[];cams=[];ncheck=0
    with SubdailyReader(load_sources(P/ACQ,P/AC),INDEX,allowed_years={int(day[:4])},cache_fields=192) as reader:
        for i in [0,1]:
            f,n=features_at_ref(day,reader,y,x,clock[i,jj]);ncheck+=n;vals.append(fore(f,p,model,meta));cams.append(f.cams_aod550.to_numpy(float));print('RF fallback',day,'platform',i,'cells',len(f),flush=True)
    pred=np.mean(vals,axis=0).astype('f4');c=np.mean(cams,axis=0).astype('f4')
    np.testing.assert_allclose(c,camsfull[missing],rtol=3e-7,atol=1e-7)
    rf=hybrid.copy();rf[missing]=pred;req(np.isfinite(rf).all(),'Candidate incomplete');np.testing.assert_array_equal(rf[~missing],hybrid[~missing]);req(sha256_file(src)==sha,'Source modified')
    ncfile=out/f'rf_full_domain_example_{day}.nc'
    with Dataset(ncfile,'w',format='NETCDF4') as nc:
        nc.date=day;nc.title='Illustrative frozen RF fallback extrapolation; not selected product';nc.original_sha256=sha;nc.frozen_model_signature=p['frozen_model_signature'];nc.interpretation='Only unobserved-geometry cells replaced by frozen residual RF estimates at the same approximate Terra and Aqua daylight-reference times as CAMS-only fallback; no new validation, no fusion, no refit'
        for k,v in [('lat',LAT),('lon',LON)]:nc.createDimension(k,len(v));nc.createVariable(k,'f8',(k,))[:]=v
        nc.createDimension('time',1);nc.createVariable('time','i4',('time',))[:]=[(pd.Timestamp(day)-pd.Timestamp('2003-01-01')).days];nc['time'].units='days since 2003-01-01'
        for k,v in [('aod550_rf_full_domain_example',rf),('aod550_cams_full_domain',camsfull),('aod550_existing_hybrid',hybrid)]:
            z=nc.createVariable(k,'f4',('time','lat','lon'),zlib=True,complevel=2,shuffle=True);z[0]=v;z.units='1'
        z=nc.createVariable('rf_fallback_mask','u1',('time','lat','lon'),zlib=True,complevel=2);z[0]=missing.astype('u1')
    diff=pred-c;report=dict(date=day,original_unchanged=True,model_changed=False,source_sha256=sha,rf_fallback_cells=len(pred),all_grid_cells=rf.size,feature_scalar_checks=ncheck,mean_rf_fallback=float(pred.mean(dtype='f8')),mean_cams_fallback=float(c.mean(dtype='f8')),mean_rf_minus_cams=float(diff.mean(dtype='f8')),mean_abs_difference=float(abs(diff).mean(dtype='f8')),negative_rf_fallback_cells=int((pred<0).sum()),minmax_rf=[float(pred.min()),float(pred.max())],minmax_cams=[float(c.min()),float(c.max())],validation_claim=False)
    atomic_json(out/'summary.json',report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
