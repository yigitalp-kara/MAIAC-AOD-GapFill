#!/usr/bin/env python3
"""Non-destructive same-file frozen-RF full-grid extension of the immutable orbit archive."""
from pathlib import Path
import argparse,atexit,fcntl,hashlib,json,os,sys,time,shutil
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np,pandas as pd
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P/'scripts')]
from src.revision.build_daily_features import atomic_json,sha256_file,identity_hash,LAT,LON,SHAPE
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.tuning_masks import now
from run_calibration_evaluation import ACQ,AC,fore
from controlled_cost_worker import model_loader
from reference_rf_exact import features_at_ref
CFG=P/'config/full_domain_rf_extension_v3.json';INDEX=P/'data/subdaily_predictors/header_index_v1';N=int(np.prod(SHAPE));STATE={}
def load(p):return json.loads(Path(p).read_text())
def req(v,msg):
    if not v:raise RuntimeError(msg)
def init(out,p):
    global STATE
    reader=SubdailyReader(load_sources(P/ACQ,P/AC),INDEX,allowed_years=set(range(2003,2026)),cache_fields=192);atexit.register(reader.close);model,meta,_=model_loader(p['model']);STATE=dict(out=Path(out),plan=p,reader=reader,model=model,meta=meta)
def clock(nc,day,reader):
    """AOD-independent geometry-weighted effective local solar clocks."""
    lon=nc['lon'][:];times=pd.to_datetime(nc['orbit_nominal_time'][:],unit='m',origin='2003-01-01',utc=True);platform=nc['orbit_platform'][:]
    mass=np.zeros(2,'f8');sums=np.zeros(2,'f8')
    for i,(stamp,pf) in enumerate(zip(times,platform)):
        counts=nc['orbit_geometry_native_count'][i].astype('f8').sum(axis=0)
        local=(stamp.hour+stamp.minute/60+lon/15)%24
        sums[pf]+=counts@local;mass[pf]+=counts.sum()
    raw=np.divide(sums,mass,out=np.array([10.5,13.5]),where=mass>0)
    # All 8,401 dates have 03,06,09,12,15,18 CAMS UTC; clamp only if needed.
    hours=[h for h in range(3,19) if ('era5',day,f'{h:02d}:00') in reader.routes]
    req(set(range(3,18))<=set(hours),'Required ERA5 reference bracket absent')
    hi_utc=max(hours);lo=3+float(lon.max())/15;hi=hi_utc+float(lon.min())/15
    h=np.clip(raw,lo,hi);basis=(mass==0).astype('u1')+2*(raw!=h).astype('u1')
    utc=h[:,None]-lon[None,:]/15
    req((utc>=3-1e-10).all() and (utc<=hi_utc+1e-10).all(),'Reference UTC out of validated CAMS support')
    return h,basis,utc,raw,mass
def sample_reference(day,utc,reader):
    # Spatial interpolation independently for the two exact continuous reference clocks.
    temporals=[]
    for t in utc:
        # Round harmless floating-point boundary noise only.
        t=np.clip(t,3,18);floor=np.floor((t+1e-12)/3).astype(int)*3
        up=np.minimum(floor+3,18);frac=(t-floor)/3;frac=np.clip(frac,0,1);frac[up==floor]=0.
        v=np.zeros(SHAPE,'f8')
        for hour in sorted(set(floor)|set(up)):
            w=np.where(floor==hour,1-frac,0)+np.where((up==hour)&(floor!=up),frac,0)
            ids=np.flatnonzero(w>0)
            if not len(ids):continue
            f,_=reader.field('cams',210207,pd.Timestamp(day,tz='UTC')+pd.Timedelta(hours=int(hour)))
            vals=f((LAT[:,None],LON[ids][None,:]));req(np.isfinite(vals).all(),'Nonfinite CAMS reference')
            v[:,ids]+=vals*w[ids][None,:]
        temporals.append(v)
    x=(temporals[0]+temporals[1])/2;req(np.isfinite(x).all(),'Missing reference CAMS')
    return x.astype('f4')
def seam(day,raw,cams,filled,status,terra,utc):
    records=[]
    lat=LAT[:,None];lon=LON[None,:]
    areas={'domain':np.ones(SHAPE,bool),'sahara':(lat>=15)&(lat<=30)&(lon>=-20)&(lon<=30)}
    for area,reg in areas.items():
        for group in ['common_observed','all_raw','all_reconstructed']:
            agg={}
            for axis in [0,1]:
                a,b=((slice(None,-1),slice(None)),(slice(1,None),slice(None))) if axis==0 else ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))
                ok=reg[a]&reg[b]
                if group=='common_observed':ok &= np.isfinite(raw[a])&np.isfinite(raw[b])
                elif group=='all_raw':ok &= (status[a]==1)&(status[b]==1)
                else:ok &= (status[a]==3)&(status[b]==3)
                td=np.abs(utc[a]-utc[b]);fd=np.abs(terra[a]-terra[b])
                for label,cond in [('transition',ok&((td>=.5)|(fd>=.35))),('stable',ok&(td<=.05)&(fd<=.03))]:
                    for name,z in [('maiac',raw),('cams',cams),('primary',filled)]:
                        q=np.abs(z[a]-z[b]);v=q[cond&np.isfinite(q)]
                        key=(label,name);cur=agg.get(key,[0,0.,0.]);cur[0]+=len(v);cur[1]+=float(v.sum(dtype='f8'));cur[2]+=float(np.dot(v.astype('f8'),v.astype('f8')));agg[key]=cur
            for (label,name),(n,a,s) in agg.items():records.append(dict(date=day,region=area,pair_cohort=group,edge=label,field=name,n=n,sum_absolute=a,sse=s))
    return pd.DataFrame(records)
def copy_checked(src,dst,expected):
    h=hashlib.sha256()
    with src.open('rb') as f,dst.open('wb') as w:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);w.write(b)
    req(h.hexdigest()==expected,'Primary source NetCDF SHA changed')
def extend_fields(new,day,s,station_idx):
    """Append the released full-domain fields to a newly written primary NetCDF."""
    p=s['plan']
    with Dataset(new,'r+') as nc:
        nc.set_auto_mask(False);lat=nc['lat'][:];lon=nc['lon'][:];np.testing.assert_array_equal(lat,LAT);np.testing.assert_array_equal(lon,LON)
        existing=list(nc.variables);req('aod550_full_domain' not in existing,'Already extended source')
        primary,cams,raw,status,terra,weighted=[nc[k][0] for k in ['aod550','aod550_cams_unblended','maiac_observed_only','status','terra_geometry_fraction','geometry_weighted_utc_hour']]
        clocks,basis,utc,raw_clocks,mass=clock(nc,day,s['reader']);ref=sample_reference(day,utc,s['reader'])
        known=np.isfinite(primary);req(np.array_equal(known,np.isfinite(cams)),'Primary/CAMS geometry mismatch')
        source=np.where(known,0,np.where(status==4,2,1)).astype('u1');req((known|(status==0)|(status==4)).all(),'Unexpected primary missingness')
        # Compute the genuinely frozen residual RF at the same approximate platform
        # clocks, only for missing primary cells + matched stations for sensitivity.
        missing_ids=np.flatnonzero(~known.ravel());ids=np.union1d(missing_ids,station_idx)
        yy=LAT[ids//SHAPE[1]];xx=LON[ids%SHAPE[1]];preds=[];cs=[];checks=0
        for platform in [0,1]:
            if not len(ids):break
            f,ncheck=features_at_ref(day,s['reader'],yy,xx,utc[platform,ids%SHAPE[1]]);checks+=ncheck
            preds.append(fore(f,p,s['model'],s['meta']));cs.append(f.cams_aod550.to_numpy(float))
        pr=np.mean(preds,axis=0).astype('f4') if len(ids) else np.empty(0,'f4')
        if len(ids):np.testing.assert_allclose(np.mean(cs,axis=0),ref.ravel()[ids],rtol=3e-7,atol=1e-7)
        rf_ref=np.full(N,np.nan,'f4');rf_ref[ids]=pr;rf_ref=rf_ref.reshape(SHAPE)
        full=np.where(known,primary,rf_ref).astype('f4');camfull=np.where(known,cams,ref).astype('f4')
        req(np.isfinite(full).all() and np.isfinite(camfull).all(),'Full domain still has gaps')
        np.testing.assert_array_equal(full[known],primary[known]);np.testing.assert_array_equal(camfull[known],cams[known])
        nc.full_domain_extension_signature=p['signature'];nc.full_domain_extension='Supplementary full rectangular coverage; original orbit and daily values preserved; frozen residual RF daylight reference estimate where primary unavailable, not an actual satellite pass or 24-hour mean'
        nc.full_domain_fallback_clock='Geometry-weighted daily per-platform local solar reference; equal Terra/Aqua frozen residual RF predictions and CAMS comparison, without time extrapolation. No innovation fusion where nominal geometry absent. Reference times are not observed pixel acquisition times.'
        nc.createDimension('reference_platform',2);v=nc.createVariable('reference_platform','u1',('reference_platform',));v[:]=[0,1];v.flag_values=np.array([0,1],'u1');v.flag_meanings='Terra Aqua'
        v=nc.createVariable('full_domain_reference_local_solar_hour','f8',('reference_platform',));v[:]=clocks;v.units='hour';v.long_name='Effective local solar reference clock for RF/CAMS extrapolation, not actual overpass'
        v=nc.createVariable('full_domain_reference_utc_hour','f8',('reference_platform','lon'));v[:]=utc;v.units='hour';v.long_name='Longitude-dependent reference UTC hour for RF/CAMS extrapolation, not actual overpass'
        v=nc.createVariable('full_domain_reference_clock_basis','u1',('reference_platform',));v[:]=basis;v.flag_values=np.arange(4,dtype='u1');v.flag_meanings='geometry_derived historical_nominal constrained_geometry_derived constrained_historical_nominal'
        for name,a,meaning in [('aod550_full_domain',full,'Original primary AOD where available; otherwise frozen residual RF AOD evaluated at estimated daylight reference times'),('aod550_cams_full_domain',camfull,'Original overpass-aligned CAMS where available; otherwise CAMS-only estimated daylight-reference AOD')]:
            v=nc.createVariable(name,'f4',('time','lat','lon'),zlib=True,complevel=2,shuffle=True,chunksizes=(1,100,200),fill_value=np.float32(np.nan));v[0]=a;v.long_name=meaning;v.units='1';v.ancillary_variables='full_domain_source'
        v=nc.createVariable('full_domain_source','u1',('time','lat','lon'),zlib=True,complevel=2,shuffle=True,chunksizes=(1,100,200),fill_value=False);v[0]=source;v.flag_values=np.arange(3,dtype='u1');v.flag_meanings='primary_preserved rf_reference_geometry_absent rf_reference_source_incomplete';v.long_name='Full domain source identity; RF reference estimates have no primary prediction interval and no actual nominal pass'
    return existing,primary,cams,raw,status,terra,weighted,clocks,basis,utc,raw_clocks,mass,ref,known,source,rf_ref,full,camfull,checks

def work(src,day):
    s=STATE;out=s['out'];p=s['plan'];src=Path(src)/'days'/day;dest=out/'days'/day
    original=load(src/'manifest.json');mh=sha256_file(src/'manifest.json');req(original['date']==day,'Source day differs')
    if (dest/'manifest.json').exists():
        m=load(dest/'manifest.json');req(m['signature']==p['signature'] and m['source_manifest_sha256']==mh and sha256_file(dest/'aod550.nc')==m['output_sha256']['aod550.nc'],'Existing extension changed');return m
    tmp=dest.with_name('.'+day+'.partial')
    if tmp.exists():
        dst=out/'incomplete';dst.mkdir(exist_ok=True);os.replace(tmp,dst/(day+'_'+str(time.time_ns())))
    tmp.mkdir(parents=True);start=time.monotonic();srcnc=src/'aod550.nc';new=tmp/'aod550.nc'
    copy_checked(srcnc,new,original['output_sha256']['aod550.nc'])
    st=pd.read_parquet(src/'station_daily.parquet');station_idx=st.flat_grid_index.to_numpy(int) if len(st) else np.empty(0,int)
    (existing,primary,cams,raw,status,terra,weighted,clocks,basis,utc,raw_clocks,mass,ref,known,source,rf_ref,full,camfull,checks)=extend_fields(new,day,s,station_idx)
    with Dataset(new) as nc:
        nc.set_auto_mask(False);req(all(k in nc.variables for k in existing),'Original variables lost')
        for k,a in [('aod550',primary),('aod550_cams_unblended',cams),('maiac_observed_only',raw),('status',status),('terra_geometry_fraction',terra),('geometry_weighted_utc_hour',weighted),('aod550_full_domain',full),('aod550_cams_full_domain',camfull),('full_domain_source',source)]:
            np.testing.assert_array_equal(nc[k][0],a)
    z=seam(day,raw,cams,primary,status,terra,weighted);z.to_parquet(tmp/'seam_stats.parquet',index=False)
    err=(ref[known].astype('f8')-cams[known].astype('f8'));d=dict(n=int(known.sum()),sse=float(err@err),bias_sum=float(err.sum()),abs_sum=float(np.abs(err).sum()))
    if len(st):
        i=st.flat_grid_index.to_numpy(int);st=st[['date','site','location_id','component','aeronet_aod550','p_cams_unblended','p_selected']].copy();st['p_cams_reference']=ref.ravel()[i];st['p_rf_reference']=rf_ref.ravel()[i];st['source_complete']=original['source_complete']
    st.to_parquet(tmp/'clock_station_sensitivity.parquet',index=False)
    rf_delta=full[~known].astype('f8')-ref[~known].astype('f8');rf_fallback_stats=dict(n=int((~known).sum()),sum_difference=float(rf_delta.sum()),sum_absolute_difference=float(np.abs(rf_delta).sum()),negative_values=int((full[~known]<0).sum()),feature_scalar_checks=checks)
    manifest=dict(date=day,signature=p['signature'],source_manifest_sha256=mh,primary_source_sha256=original['output_sha256']['aod550.nc'],source_complete=original['source_complete'],counts={str(k):int((source==k).sum()) for k in range(3)},n_full=int(np.isfinite(full).sum()),reference_clocks=clocks.tolist(),unconstrained_clocks=raw_clocks.tolist(),clock_basis=basis.tolist(),geometry_native_mass=mass.tolist(),reference_vs_actual_cams=d,rf_fallback_stats=rf_fallback_stats,station_rows=len(st),output_sha256={f.name:sha256_file(f) for f in tmp.iterdir()},bytes=sum(f.stat().st_size for f in tmp.iterdir()),seconds=time.monotonic()-start,model_changed=False)
    atomic_json(tmp/'manifest.json',manifest);os.replace(tmp,dest);return manifest
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--integration',action='store_true');a=ap.parse_args()
    src=a.source.resolve();out=a.out_dir.resolve();out.mkdir(parents=True,exist_ok=True);(out/'days').mkdir(exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);p=load(CFG);sourceplan=load(src/'plan.json')
        dates=sourceplan['dates'];req(len(dates)==(3 if a.integration else 8401),'Source calendar differs')
        p.update(source=str(src),source_plan_sha256=sha256_file(src/'plan.json'),frozen_model_signature=sourceplan['frozen_model_signature'],model=sourceplan['model'],feature_names=sourceplan['feature_names'],feature_sampler_sha256=sha256_file(P/'scripts/reference_rf_exact.py'),dates=dates,source_code_sha256=sha256_file(Path(__file__)),config_sha256=sha256_file(CFG),clock_source_sha256={str((P/f).relative_to(P)):sha256_file(P/f) for f in [ACQ,AC]});p['signature']=identity_hash(p)
        if (out/'plan.json').exists():req(load(out/'plan.json')==p,'Extension plan changed')
        else:atomic_json(out/'plan.json',p)
        st=dict(state='extending',dates_total=len(dates),dates_completed=0,primary_archive_preserved=True);atomic_json(out/'status.json',st);records={}
        try:
            pending=set(dates)
            with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(out),p)) as pool:
                active={}
                while pending or active:
                    if len(active)<a.workers:
                        ready=[]
                        for d in sorted(pending):
                            if (src/'days'/d/'manifest.json').exists():ready.append(d)
                            if len(ready)>=a.workers-len(active):break
                        for d in ready:pending.remove(d);active[pool.submit(work,str(src),d)]=d
                    if active:
                        done,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
                        for f in done:
                            d=active.pop(f);v=f.result();records[d]=v;st.update(dates_completed=len(records),last_day=d,last_day_seconds=v['seconds'],bytes=sum(x['bytes'] for x in records.values()),updated_utc=now());atomic_json(out/'status.json',st);print('FULL DOMAIN',len(records),len(dates),d,v['counts'],round(v['seconds'],1),flush=True)
                    else:
                        state=load(src/'status.json')['state'];req(state not in ['failed','superseded_by_orbit_resolved_v2'],'Source failed/superseded')
                        req(state!='complete_and_audited','Completed source missing output days')
                        time.sleep(60)
            # All dates available and every new grid is finite.
            req(len(records)==len(dates) and all(v['n_full']==N for v in records.values()),'Incomplete extension')
            summary=dict(state='complete_and_audited',signature=p['signature'],dates=len(records),cells=len(records)*N,source_counts={str(i):sum(v['counts'][str(i)] for v in records.values()) for i in range(3)},clock_constraint_days=sum(any(v>=2 for v in x['clock_basis']) for x in records.values()),bytes=sum(x['bytes'] for x in records.values()),day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in dates},model_changed=False,primary_archive_preserved=True,frozen_rf_fallback=True,rf_fallback_negative_values=sum(v['rf_fallback_stats']['negative_values'] for v in records.values()),completed_utc=now())
            atomic_json(out/'summary.json',summary);st.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',st);print(json.dumps({k:v for k,v in summary.items() if k!='day_manifest_sha256'}),flush=True)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
