#!/usr/bin/env python3
"""Frozen-model, single-day CAMS-assisted common local solar reference sensitivity.
No original data updated; this is not a second validated production model.
"""
import sys,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P/'scripts')]
from run_full_domain_extension import sample_reference,load_sources,SubdailyReader,ACQ,AC,INDEX
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,sha256_file
def req(v,msg):
    if not v:raise RuntimeError(msg)
def edge_metrics(raw,cams,field,norm,terra,utc,status,ref):
    rec=[]
    regions={'domain':np.ones(SHAPE,bool),'sahara':(LAT[:,None]>=15)&(LAT[:,None]<=30)&(LON[None,:]>=-20)&(LON[None,:]<=30)}
    for region,r in regions.items():
        for cohort in ['common_observed','all_raw','all_reconstructed']:
            vals={}
            for axis in [0,1]:
                a,b=((slice(None,-1),slice(None)),(slice(1,None),slice(None))) if axis==0 else ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))
                yes=r[a]&r[b]
                if cohort=='common_observed':yes&=np.isfinite(raw[a])&np.isfinite(raw[b])
                elif cohort=='all_raw':yes&=(status[a]==1)&(status[b]==1)
                else:yes&=(status[a]==3)&(status[b]==3)
                td=abs(utc[a]-utc[b]);fd=abs(terra[a]-terra[b])
                for name,mask in [('transition',yes&((td>=.5)|(fd>=.35))),('stable',yes&(td<=.05)&(fd<=.03))]:
                    for k,v in [('maiac',raw),('cams_overpass',cams),('primary',field),('common_time',norm),('cams_common_time',ref)]:
                        diff=abs(v[a]-v[b]);vals.setdefault((name,k),[]).append(diff[mask&np.isfinite(diff)])
            for (name,k),l in vals.items():
                z=np.concatenate(l)
                if len(z):rec.append(dict(region=region,cohort=cohort,edge=name,field=k,pairs=len(z),mean_abs_gradient=float(z.mean(dtype='f8')),median_abs_gradient=float(np.median(z)),p90_abs_gradient=float(np.quantile(z,.9))))
    return rec
def main():
    a=argparse.ArgumentParser();a.add_argument('--date',default='2007-05-17');a.add_argument('--source',type=Path,required=True);a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args()
    day=args.date;src=args.source.resolve();out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    h=sha256_file(src);manifest=json.loads((src.parent/'manifest.json').read_text());req(h==manifest['output_sha256']['aod550.nc'],'Source identity mismatch')
    sources=load_sources(P/ACQ,P/AC)
    with Dataset(src) as nc,SubdailyReader(sources,INDEX,allowed_years={int(day[:4])},cache_fields=30) as reader:
        nc.set_auto_mask(False);req(nc.date==day,'wrong date')
        root={k:np.array(nc[k][0],dtype='f4') for k in ['aod550','maiac_observed_only','aod550_cams_unblended','aod550_full_domain','aod550_cams_full_domain','terra_geometry_fraction','geometry_weighted_utc_hour']}
        status=nc['status'][0];flag=nc['full_domain_source'][0];clocks=nc['full_domain_reference_local_solar_hour'][:];clock=float(np.mean(clocks));refutc=clock-LON/15
        ref=sample_reference(day,np.stack([refutc,refutc]),reader)
        valid=np.isfinite(root['aod550']);req(np.array_equal(valid,flag==0),'Mismatch primary flag')
        delta=ref-root['aod550_cams_unblended']
        common=np.where(valid,root['aod550']+delta,ref).astype('f4')
        # Direct independent recomposition from per-pass AOD and true CAMS nominal stamp.
        den=np.zeros(SHAPE,'f8');su=np.zeros(SHAPE,'f8');sc=np.zeros(SHAPE,'f8');sn=np.zeros(SHAPE,'f8');times=pd.to_datetime(nc['orbit_nominal_time'][:],unit='m',origin='2003-01-01',utc=True);rows=0
        for j,stamp in enumerate(times):
            g=nc['orbit_geometry_native_count'][j].astype('f8');i,y=np.where(g>0)
            if not len(i):continue
            p=nc['orbit_aod550'][j,i,y] if False else nc['orbit_aod550'][j][i,y] # paired indexing, not NetCDF orthogonal indexing
            c,_=reader.sample('cams',210207,stamp,LAT[i],LON[y]);c=c.astype('f4')
            r=ref[i,y];w=g[i,y];req(np.isfinite(p).all() and np.isfinite(c).all(),'Nonfinite orbit values')
            den[i,y]+=w;su[i,y]+=w*p;sc[i,y]+=w*c;sn[i,y]+=w*(p.astype('f8')+r.astype('f8')-c.astype('f8'));rows+=len(i)
        req(np.array_equal(den>0,valid),'Orbit complete-support mismatch')
        np.testing.assert_allclose((su[valid]/den[valid]),root['aod550'][valid],rtol=4e-7,atol=1e-7)
        np.testing.assert_allclose((sc[valid]/den[valid]),root['aod550_cams_unblended'][valid],rtol=4e-7,atol=1e-7)
        np.testing.assert_allclose((sn[valid]/den[valid]),common[valid],rtol=5e-7,atol=2e-7)
    req(np.isfinite(common).all(),'Common-time full grid not finite')
    proposed=np.where(valid,common,np.nan);adjustment=common-root['aod550_full_domain']
    rec=edge_metrics(root['maiac_observed_only'],root['aod550_cams_unblended'],root['aod550'],proposed,root['terra_geometry_fraction'],root['geometry_weighted_utc_hour'],status,ref)
    # Separate experimental storage, no changes to existing primary or full-domain release.
    file=out/f'common_time_sensitivity_{day}.nc'
    with Dataset(file,'w',format='NETCDF4') as ds:
        ds.createDimension('lat',len(LAT));ds.createDimension('lon',len(LON));ds.createDimension('time',1);ds.date=day;ds.title='Experimental common-local-solar-time sensitivity; not primary product';ds.source_primary_full_domain_sha256=h;ds.reference_local_solar_hour=clock;ds.source_terra_reference_hour=float(clocks[0]);ds.source_aqua_reference_hour=float(clocks[1]);ds.formula='primary + CAMS(common reference)-CAMS(actual overpass geometry weighted); no-geometry CAMS(common reference)';ds.interpretation='Reference-time adjusted estimates, not observed AOD; no clipping; not independently ground-validated'
        for name,v,units in [('lat',LAT,'degrees_north'),('lon',LON,'degrees_east')]:
            q=ds.createVariable(name,'f8',(name,));q[:]=v;q.units=units
        q=ds.createVariable('time','i4',('time',));q.units='days since 2003-01-01';q.calendar='proleptic_gregorian';q[:]=[(pd.Timestamp(day)-pd.Timestamp('2003-01-01')).days]
        q=ds.createVariable('reference_utc_hour','f8',('lon',));q[:]=refutc;q.units='hour';q.long_name='Estimated common local-solar reference UTC, not actual overpass'
        for k,v in [('aod550_common_time_sensitivity',common),('cams_common_time',ref),('common_time_adjustment',adjustment)]:
            q=ds.createVariable(k,'f4',('time','lat','lon'),zlib=True,complevel=2,shuffle=True,fill_value=np.float32(np.nan));q[0]=v;q.units='1'
        q=ds.createVariable('source_primary_or_cams_only','u1',('time','lat','lon'),zlib=True,complevel=2,fill_value=False);q[0]=flag;q.flag_values=np.array([0,1,2],'u1');q.flag_meanings='primary_adjusted cams_only_no_geometry cams_only_source_incomplete'
    req(sha256_file(src)==h,'Source file modified')
    allgap=(status==3);same_cams=abs(root['aod550'][allgap]-root['aod550_cams_unblended'][allgap])<=1e-6;fallback=flag>0
    report=dict(date=day,source_file=str(src),source_sha256=h,model_changed=False,all_original_files_preserved=True,source_clocks=[float(x) for x in clocks],common_reference_local_solar_hour=clock,common_reference_utc_min=float(refutc.min()),common_reference_utc_max=float(refutc.max()),per_orbit_geometry_rows_independently_recomposed=rows,full_domain_cells=int(common.size),primary_cells=int(valid.sum()),cams_only_fallback_cells=int(fallback.sum()),fallback_equals_cams_full_domain=bool(np.array_equal(root['aod550_full_domain'][fallback],root['aod550_cams_full_domain'][fallback])),actual_gap_all_reconstructed_cells=int(allgap.sum()),actual_gap_all_reconstructed_cells_different_from_cams=int((~same_cams).sum()),primary_adjustment_mean_abs=float(np.mean(abs(delta[valid]),dtype='f8')),primary_adjustment_p95_abs=float(np.quantile(abs(delta[valid]),.95)),negative_common_time_cells=int((common<0).sum()),negative_common_time_primary_cells=int((common[valid]<0).sum()),edge_metrics=rec,scope='single-date sensitivity, no new selection; no proof of improved atmospheric accuracy')
    atomic_json(out/'sensitivity_summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='edge_metrics'},indent=2),flush=True)
    df=pd.DataFrame(rec)
    print(df.query("region=='sahara' and (cohort=='common_observed' or cohort=='all_reconstructed')")[['cohort','edge','field','pairs','mean_abs_gradient']].round(5).to_string(index=False),flush=True)
if __name__=='__main__':main()
