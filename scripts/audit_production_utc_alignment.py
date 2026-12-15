#!/usr/bin/env python3
"""Independent UTC coverage from raw orbit header inventory and GRIB message keys;
recompute sampled NetCDF CAMS composite and all time-aligned predictors."""
from pathlib import Path
from datetime import timedelta
import sqlite3,json,sys
import numpy as np,pandas as pd
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from src.revision.subdaily import SubdailyReader,load_sources,valid_index,index_path,VARIABLES,INTERVAL
from src.revision.build_daily_features import atomic_json,sha256_file
from scripts.run_calibration_evaluation import ACQ,AC
ROOT=P/'results/rebuild_2026_11_30/time_alignment/full_orbit_audit_v1'
PROD=P/'results/rebuild_2026_12_09/full_production_orbits_v2'
INT=P/'results/rebuild_2026_12_09/full_production_orbits_integration_v2'
INDEX=P/'data/subdaily_predictors/header_index_v1'
OUT=P/'results/rebuild_2026_12_09/utc_alignment_double_check_v1';OUT.mkdir(exist_ok=True,parents=True)
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def manual_support(ts,dataset,param):
    step=3 if dataset=='cams' else 1
    # Deliberately independent arithmetic in integer UTC minutes.
    m=ts.hour*60+ts.minute;days=ts.normalize();q,r=divmod(m,step*60)
    lower=days+pd.Timedelta(minutes=q*step*60)
    if not r:return [(lower,1.)]
    upper=lower+pd.Timedelta(hours=step)
    if param in INTERVAL:return [(upper,1.)]
    return [(lower,(step*60-r)/(step*60)),(upper,r/(step*60))]
def corner(field,lat,lon):
    y,x=field.grid;i=np.clip(np.searchsorted(y,lat,side='right')-1,0,len(y)-2);j=np.clip(np.searchsorted(x,lon,side='right')-1,0,len(x)-2)
    fy=(lat-y[i])/(y[i+1]-y[i]);fx=(lon-x[j])/(x[j+1]-x[j]);v=field.values
    return (1-fy)*((1-fx)*v[i,j]+fx*v[i,j+1])+fy*((1-fx)*v[i+1,j]+fx*v[i+1,j+1])
def manual_value(reader,ds,param,ts,lat,lon):
    y=0.;provenance=[]
    for t,w in manual_support(ts,ds,param):
        field,meta=reader.field(ds,param,t)
        req(int(meta['validityDate'])==int(t.strftime('%Y%m%d')) and int(meta['validityTime'])==t.hour*100,'GRIB validity date/time mismatch')
        y+=w*corner(field,lat,lon)
        provenance.append(dict(utc=t.isoformat(),weight=w,source=meta['source_id'],grib_validityDate=int(meta['validityDate']),grib_validityTime=int(meta['validityTime']),step_type=meta['stepType']))
    return y,provenance
def main():
    sources=load_sources(P/ACQ,P/AC);available={'cams':{},'era5':{}};source_counts=[]
    for s in sources:
        req(valid_index(s,INDEX),'Missing/stale GRIB index '+s['id'])
        with sqlite3.connect(f'file:{index_path(s,INDEX)}?mode=ro',uri=True) as db:
            rows=db.execute('SELECT valid_date,valid_time,count(*),group_concat(param) FROM messages GROUP BY valid_date,valid_time').fetchall()
        expected=set(VARIABLES[s['dataset']])
        for date,hour,count,params in rows:
            key=(int(date),int(hour));req(key not in available[s['dataset']],'Duplicate date/hour route')
            req(int(count)==len(expected) and set(map(int,params.split(',')))==expected,'Incomplete actual parameter keys '+s['id']+' '+str(key))
            available[s['dataset']][key]=s['id']
        source_counts.append(dict(source_id=s['id'],dataset=s['dataset'],date_hours=len(rows),parameters=len(expected)))
    print('GRIB indexes verified',len(source_counts),'actual date hours', {k:len(v) for k,v in available.items()},flush=True)
    raw_count=0;all_times=set();header_hashes={}
    for year in range(2003,2026):
        path=ROOT/str(year)/'orbits.csv';q=pd.read_csv(path,usecols=['stamp_utc','platform','domain_intersects'])
        req(q.platform.isin(['T','A']).all(),'Unknown platform');q=q[q.domain_intersects];raw_count+=len(q)
        times=pd.to_datetime(q.stamp_utc,utc=True);all_times.update(times.unique())
        header_hashes[str(year)]=sha256_file(path)
    req(raw_count>0,'Empty orbit header inventory')
    ts=pd.DatetimeIndex(sorted(all_times));need={}
    for ds,spacing in [('cams',3),('era5',1)]:
        times=ts.floor(f'{spacing}h').union(ts.ceil(f'{spacing}h'))
        key={(int(v.strftime('%Y%m%d')),v.hour*100) for v in times}
        missing=key-set(available[ds]);req(not missing,'Missing '+ds+' UTC brackets '+str(sorted(missing)[:10]))
        need[ds]=dict(required_date_hour_keys=len(key),required_message_keys=len(key)*len(VARIABLES[ds]),acquired_date_hour_keys=len(available[ds]),hours_utc=sorted({k[1]//100 for k in key}),missing_date_hour_keys=0)
    print('All raw orbit UTC brackets covered',raw_count,len(ts),need,flush=True)
    rows=[];comparisons=0;nc_checks=0;token_checks=0;examples=[]
    # Deterministic completed dates, plus the fixed final integration example.
    targets=[(PROD,'2003-01-15'),(PROD,'2004-01-15'),(PROD,'2005-01-15'),(INT,'2022-01-15')]
    with SubdailyReader(sources,INDEX,allowed_years=set(range(2003,2026)),cache_fields=192) as reader:
        for root,day in targets:
            path=root/'days'/day/'aod550.nc';req(path.exists(),'Expected audited sample unavailable '+day)
            droot=ROOT/day[:4]/'orbits.csv';h=pd.read_csv(droot,usecols=['date','stamp_utc','platform'])
            h=h[h.date.eq(day)];times=pd.to_datetime(h.stamp_utc,utc=True);raw_tokens=set(times.dt.strftime('%Y%j%H%M')+h.platform)
            prep=P/'results'/('rebuild_2026_12_08/final_preparation_v1' if day.startswith('2022') else 'rebuild_2026_12_05/full_development_v1')/'days'/day/'fragment_support.npz'
            with Dataset(path) as nc,np.load(prep) as z:
                nc.set_auto_mask(False);tokens=list(nc['orbit_token'][:]);np.testing.assert_array_equal(tokens,z['tokens']);req(set(tokens)<=raw_tokens,'NetCDF token absent from MAIAC header')
                utc=pd.to_datetime(nc['orbit_nominal_time'][:],unit='m',origin='2003-01-01',utc=True)
                for t,stamp,pf in zip(tokens,utc,nc['orbit_platform'][:]):
                    req(stamp.strftime('%Y%j%H%M')+('A' if pf==1 else 'T')==t,'Final UTC/platform differs from raw token')
                token_checks+=len(tokens)
                lat=nc['lat'][:];lon=nc['lon'][:];cells=[(41.275,36.325),(28.525,-15.325)] if day=='2022-01-15' else [(35.025,15.025)]
                for yy,xx in cells:
                    iy=int(np.argmin(abs(lat-yy)));ix=int(np.argmin(abs(lon-xx)));y=float(lat[iy]);x=float(lon[ix]);geo=nc['orbit_geometry_native_count'][:,iy,ix].astype(float);ids=np.flatnonzero(geo)
                    if not len(ids):continue
                    cams=[];weights=[]
                    for i in ids:
                        stamp=utc[i];tok=tokens[i];v={}
                        for ds,params in VARIABLES.items():
                            for param,name in params.items():
                                independent,pr=manual_value(reader,ds,param,stamp,y,x)
                                current,provenance=reader.sample(ds,param,stamp,np.array([y]),np.array([x]))
                                np.testing.assert_allclose(current[0],independent,rtol=2e-12,atol=1e-12)
                                req([(x['utc'],x['weight']) for x in pr]==[(pd.Timestamp(q['valid_time']).isoformat(),q['weight']) for q in provenance] or all(pd.Timestamp(x['utc'])==pd.Timestamp(q['valid_time']) and np.isclose(x['weight'],q['weight'],rtol=0,atol=1e-15) for x,q in zip(pr,provenance)),'Reader temporal support differs')
                                comparisons+=1
                                if name in ['aod550','t2m','avg_tprate','bld']:
                                    rows.append(dict(date=day,token=tok,latitude=y,longitude=x,dataset=ds,param=name,value=float(independent),supports=pr))
                                if ds=='cams' and name=='aod550':cams.append(float(np.float32(independent)));weights.append(geo[i]);v['cams_aod550']=float(independent)
                        if day=='2022-01-15' and yy>40:examples.append(dict(token=tok,utc=stamp.isoformat(),platform='Aqua' if tok.endswith('A') else 'Terra',geometry_native_count=int(geo[i]),orbit_status=int(nc['orbit_status'][i,iy,ix]),orbit_aod=float(nc['orbit_aod550'][i,iy,ix]),**v))
                    expected=np.average(cams,weights=weights)
                    actual=float(nc['aod550_cams_unblended'][0,iy,ix]);np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=2e-7);nc_checks+=1
                    print('Independent NetCDF CAMS UTC composite',day,y,x,'pass',len(ids),'expected',round(expected,7),'actual',round(actual,7),flush=True)
    atomic_json(OUT/'sample_provenance.json',{'sample_records':rows,'samsun_examples':examples})
    result=dict(state='passed',raw_domain_orbit_header_rows=int(raw_count),unique_utc_timestamps=len(ts),grib_sources=len(source_counts),required=need,netcdf_token_checks=token_checks,all_predictor_value_checks=comparisons,netcdf_cams_composite_checks=nc_checks,source_counts=source_counts,header_sha256=header_hashes,production_model_changed=False,scope='All raw domain orbit headers vs actual indexed GRIB validity key coverage; deterministic sampled NetCDF tokens vs audited raw header/geometry, every predictor time/space sample independently recomputed, actual CAMS daily recomposed. Nominal orbit times, not exact per-native scan.')
    atomic_json(OUT/'audit.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['source_counts','header_sha256']}),flush=True)
if __name__=='__main__':main()
