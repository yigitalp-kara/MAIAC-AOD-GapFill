#!/usr/bin/env python3
"""Full frozen product and overpass-matched AERONET homogeneity cohort."""
import argparse,atexit,fcntl,json,os,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from netCDF4 import Dataset
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from src.revision.full_development import check_sources
from src.revision.streaming_samples import tile_unique_fragments
from src.revision.orbit_grid_builder import finalize_fragment,add_features
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.native_collocation import parse_orbit_timestamps
from src.revision.fusion_evaluation import temporal_reductions
from src.revision.fusion_numerics import kernel_moments,support_weight,blend
from src.revision.production_kernel import stencil,fixed_grid_moments
from src.revision.aeronet_tuning_cohort import RAW_COLUMNS,locations_by_year,prepare_measurements,references
from run_calibration_evaluation import fore,ACQ,AC,AERONET
from controlled_cost_worker import model_loader
from run_final_preparation import admission
from src.revision.tuning_masks import now
R=PROJECT/'results/rebuild_2026_12_08';F=R/'final_evaluation_v1';REP=R/'final_reports_v1';CAL=R/'calibration_evaluation_v1';CFG=PROJECT/'config/full_production_orbits_v2.json'
N=int(np.prod(SHAPE));NX=SHAPE[1];STATE={}
def read(p):return json.loads(Path(p).read_text())
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def plan(integration):
    protocol,fp,freeze,z,v=admission(False);p=read(CFG);s=read(F/'summary.json');r=read(REP/'summary.json');a=read(REP/'independent_main_results_audit.json')
    req(a['state']=='passed' and a['score_summary_sha256']==sha256_file(F/'summary.json') and a['report_summary_sha256']==sha256_file(REP/'summary.json'),'Independent report audit incomplete')
    req(s['state']==r['state']=='complete_and_audited' and s['frozen_model_signature']==freeze['signature'] and s['calibration_signature']==z['signature'] and not s['model_fit_performed'] and not r['model_changed'],'Frozen evaluation mismatch')
    f=read(F/'plan.json');req(f['recipe']==freeze['selected_recipe'] and f['forest_models']['residual_own']['bundle_sha256']==freeze['bundle_sha256'],'Production identity differs')
    recipe=f['recipe'];req((recipe['L'],recipe['aspect'],recipe['taper_end'],recipe['density_constant'],recipe['gate'])==(20,1,1.25,.1,None),'Accelerated kernel not this recipe')
    cd=PROJECT/p['calendar_design'];c=pd.read_csv(cd/'calendar.csv')
    dates=c.date.tolist();req(len(dates)==8401 and len(set(dates))==8401 and dates==sorted(dates),'Full calendar changed')
    if integration:dates=['2003-01-15','2011-06-03','2022-01-15']
    files=[CFG,Path(__file__),PROJECT/'src/revision/production_kernel.py',PROJECT/'src/revision/fusion_numerics.py',PROJECT/'src/revision/fusion_evaluation.py',PROJECT/'src/revision/streaming_samples.py',PROJECT/'src/revision/orbit_grid_builder.py',PROJECT/'src/revision/native_collocation.py',PROJECT/'src/revision/geometry_unique.py',PROJECT/'src/revision/aeronet_tuning_cohort.py',PROJECT/'src/revision/rf_stage_b.py',PROJECT/'src/revision/subdaily.py',PROJECT/'scripts/run_calibration_evaluation.py',fp,PROJECT/freeze['bundle_relative_path'],F/'plan.json',F/'summary.json',REP/'summary.json',REP/'independent_main_results_audit.json',CAL/'calibration_frozen.json',CAL/'calibrated_interval_table.parquet',cd/'calendar.csv',cd/'source_files.parquet',cd/'station_locations.parquet',cd/'station_locations_by_year.parquet',cd/'spatial_masks.npz',PROJECT/ACQ,PROJECT/AC]
    raw={}
    for year in sorted(set(d[:4] for d in dates)):
        path=AERONET/f'AERONET_V3_L2_AOD_{year}.parquet';raw[year]={'path':str(path),'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    p.update(dates=dates,integration=integration,frozen_model_signature=freeze['signature'],calibration_signature=z['signature'],model=f['forest_models']['residual_own'],recipe=recipe,feature_names=f['feature_names'],source_sha256={str(x.relative_to(PROJECT)):sha256_file(x) for x in files},station_sources=raw,model_fit_performed=False)
    p['signature']=identity_hash(p);return p
def station_inputs(out,p):
    cd=PROJECT/p['calendar_design'];loc=locations_by_year(pd.read_parquet(cd/'station_locations_by_year.parquet'),pd.read_parquet(cd/'station_locations.parquet').drop_duplicates('site'),np.zeros(SHAPE,bool))
    loc=loc[loc.year.isin([int(x) for x in p['station_sources']])&loc.flat_grid_index.ge(0)].reset_index(drop=True)
    (out/'measurements').mkdir(exist_ok=True)
    m=out/'station_inputs.json'
    if m.exists():
        v=read(m);req(v['signature']==p['signature'],'Station input plan changed')
        for k,h in v['sha256'].items():req(sha256_file(out/k)==h,'Station input changed: '+k)
        return
    loc.to_parquet(out/'station_locations.parquet',index=False);files=['station_locations.parquet'];stats=[]
    for year,s in p['station_sources'].items():
        path=Path(s['path']);req(path.stat().st_size==s['size'] and path.stat().st_mtime_ns==s['mtime_ns'],'AERONET source changed')
        dates=[x for x in p['dates'] if x.startswith(year)];allowed=loc[loc.year.eq(int(year))]
        filters=[('AERONET_Site','in',allowed.site.unique().tolist())]
        raw=pd.read_parquet(path,columns=RAW_COLUMNS,filters=filters)
        keys=allowed[['site','lat','lon']].rename(columns={'site':'AERONET_Site','lat':'Site_Latitude(Degrees)','lon':'Site_Longitude(Degrees)'})
        raw=raw.merge(keys,on=list(keys),how='inner',validate='many_to_one')
        raw=raw[raw['Date(dd:mm:yyyy)'].isin([pd.Timestamp(d).strftime('%d:%m:%Y') for d in dates])]
        meas=prepare_measurements(raw,allowed,dates);empty=meas.iloc[:0];groups={k:g for k,g in meas.groupby('date',sort=False)}
        for day in dates:
            k='measurements/'+day+'.parquet';groups.get(day,empty).to_parquet(out/k,index=False);files.append(k)
        req(path.stat().st_size==s['size'] and path.stat().st_mtime_ns==s['mtime_ns'],'AERONET source changed during input')
        stats.append(dict(year=year,sites=int(allowed.site.nunique()),measurements=len(meas),valid=int(meas.reference_valid_measurement.sum()),source_sha256=sha256_file(path)))
        print('STATION INPUT',year,len(meas),flush=True)
    atomic_json(m,dict(signature=p['signature'],stats=stats,sha256={k:sha256_file(out/k) for k in files}))
def init(out,p):
    global STATE
    cd=PROJECT/p['calendar_design'];c=pd.read_csv(cd/'calendar.csv').set_index('date');s=pd.read_parquet(cd/'source_files.parquet')
    s=s[s.date.isin(p['dates'])]
    lookup={d:g[['path','tile','size','mtime_ns','processing','source_root']].sort_values('path').to_dict('records') for d,g in s.groupby('date')}
    reader=SubdailyReader(load_sources(PROJECT/ACQ,PROJECT/AC),PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years=set(map(int,p['station_sources'])),cache_fields=96);atexit.register(reader.close)
    model,meta,_=model_loader(p['model'])
    with np.load(Path(out)/'stencil.npz') as z:st=tuple(z['arr_'+str(i)].copy() for i in range(6))
    interval=pd.read_parquet(CAL/'calibrated_interval_table.parquet').query("target_kind=='daily_ground'")
    table={}
    for level in [90,95]:
        t=interval[interval.nominal_coverage.eq(level/100)].sort_values(['aod_bin','support_bin']);req(len(t)==20,'Interval grid changed')
        table[level]=t.half_width.to_numpy().reshape(5,4)
    STATE=dict(p=p,out=Path(out),calendar=c,lookup=lookup,reader=reader,model=model,meta=meta,st=st,interval=table,loc=pd.read_parquet(Path(out)/'station_locations.parquet'))
def assemble(raw):
    parts=[]
    for row in raw:
        p,_,_,_,_=tile_unique_fragments(row['path'],30);parts.extend(p)
    if not parts:return {}
    f=pd.concat(parts,ignore_index=True);del parts
    frames={};unblocked=np.zeros(N,bool)
    for token,b in f.groupby('orbit_token',sort=True):
        x=finalize_fragment(b,unblocked);x['orbit_token']=token;frames[token]=x
    return frames
def array(shape=N,dtype='f8'):return np.zeros(shape,dtype=dtype)
def div(a,b):return np.divide(a,b,out=np.full(len(a),np.nan,dtype='f8'),where=b>0)
def packed_frames(frames):
    shape=(len(frames),N//8);r={k:np.zeros(shape,'u1') for k in ['geometry','observed','observed_n5']}
    for i,f in enumerate(frames.values()):
        ids=f.flat_grid_index.to_numpy(int);n=f.observed_native_pixels.to_numpy(int)
        for k,ok in [('geometry',np.ones(len(ids),bool)),('observed',n>=1),('observed_n5',n>=5)]:
            x=np.zeros(N,bool);x[ids[ok]]=True;r[k][i]=np.packbits(x,bitorder='little')
    return r
def verify_accelerated(q,s,a,w,pred,bg,cams,st):
    if not len(q):return 0
    idx=np.unique(np.linspace(0,len(q)-1,min(12,len(q)),dtype=int));i=s.flat_grid_index.to_numpy(int);x=q.flat_grid_index.to_numpy(int)[idx]
    b=kernel_moments(LAT[x//NX],LON[x%NX],q.era5_u10.to_numpy(float)[idx],q.era5_v10.to_numpy(float)[idx],LAT[i//NX],LON[i%NX],s.innovation.to_numpy(float),s.maiac_aod.to_numpy(float),s.retrieval_fraction.to_numpy(float),20,1)
    wb=support_weight(b,20,1.25,.1);pb=blend(bg[idx],cams[idx],b,wb)
    np.testing.assert_allclose(w[idx],wb,rtol=1e-10,atol=1e-10);np.testing.assert_allclose(pred[idx],pb,rtol=1e-10,atol=1e-10)
    return len(idx)
def process_tokens(frames,s,complete,day,station_ids):
    arrays={k:array(dtype='u4') for k in ['geometry_native_count','observed_native_count','retained_geometry_count','nominal_fragment_count']}
    sums={k:array() for k in ['product','cams_fill','cams','raw_observed','terrain_terra','utc','weight_gap']}
    audit=0;frame_rows=0;station=[];tokens=list(frames)
    for token,f in frames.items():
        i=f.flat_grid_index.to_numpy(int);g=f.geometry_native_pixels.to_numpy('u4');n=f.observed_native_pixels.to_numpy('u4');ok=n>=1
        arrays['geometry_native_count'][i]+=g;arrays['observed_native_count'][i]+=n;arrays['retained_geometry_count'][i[ok]]+=g[ok];arrays['nominal_fragment_count'][i]+=1
        stamp,platform,_=parse_orbit_timestamps(token,1)[0];req(stamp.strftime('%Y-%m-%d')==day,'Cross-date geometry')
        sums['terrain_terra'][i]+=g*(platform=='Terra');sums['utc'][i]+=g*(stamp.hour+stamp.minute/60);frame_rows+=len(f)
    if not complete:return arrays,sums,station,audit,frame_rows,{token:None for token in frames}
    orbit_predictions={}
    # CAMS at exact each token for retained observations and the innovation support.
    parts=[]
    for token,f in frames.items():
        o=f[f.observed_native_pixels.gt(0)]
        if not len(o):continue
        i=o.flat_grid_index.to_numpy(int);stamp,_,_=parse_orbit_timestamps(token,1)[0]
        cams,_=s['reader'].sample('cams',210207,stamp,LAT[i//NX],LON[i%NX]);cams=np.asarray(cams,'f4');req(np.isfinite(cams).all(),'CAMS nonfinite')
        parts.append(o[['orbit_token','flat_grid_index','maiac_aod','observed_native_pixels','geometry_native_pixels']].assign(cams_aod550=cams))
    source=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame({'orbit_token':pd.Series(dtype='str'),'flat_grid_index':pd.Series(dtype='i4'),'maiac_aod':pd.Series(dtype='f4'),'observed_native_pixels':pd.Series(dtype='u4'),'geometry_native_pixels':pd.Series(dtype='u4'),'cams_aod550':pd.Series(dtype='f4')})
    selection,reduced=temporal_reductions(source,tokens,30,1)
    obs={k:g for k,g in source.groupby('orbit_token',sort=False)}
    for ti,(token,f) in enumerate(frames.items()):
        i=f.flat_grid_index.to_numpy(int);g=f.geometry_native_pixels.to_numpy(float);n=f.observed_native_pixels.to_numpy(int);ok=n>=1;miss=~ok
        p=f.maiac_aod.to_numpy(float).copy();cams=np.full(len(f),np.nan);weight=np.zeros(len(f))
        if ok.any():
            o=obs[token];np.testing.assert_array_equal(o.flat_grid_index.to_numpy(int),i[ok]);cams[ok]=o.cams_aod550.to_numpy(float)
        if miss.any():
            q=add_features(f.loc[miss],token,s['reader'])[0];qi=q.flat_grid_index.to_numpy(int);req(np.array_equal(qi,i[miss]),'Feature ordering changed')
            bg=fore(q,s['p'],s['model'],s['meta']);cc=q.cams_aod550.to_numpy(float);support=reduced[selection[token]]
            mm=fixed_grid_moments(qi,support,SHAPE,s['st']);w=support_weight(mm,20,1.25,.1);pred=blend(bg,cc,mm,w)
            if s['p']['integration'] or (day.endswith('-01') and audit==0):audit+=verify_accelerated(q,support,mm,w,pred,bg,cc,s['st'])
            p[miss]=pred;cams[miss]=cc;weight[miss]=w
        orbit_predictions[token]=p.astype('f4')
        req(np.isfinite(p).all() and np.isfinite(cams).all(),'Incomplete fragment prediction');np.testing.assert_array_equal(p[ok],f.maiac_aod.to_numpy(float)[ok])
        sums['product'][i]+=g*p;sums['cams_fill'][i]+=g*np.where(ok,p,cams);sums['cams'][i]+=g*cams
        sums['raw_observed'][i[ok]]+=g[ok]*p[ok];sums['weight_gap'][i[miss]]+=g[miss]*weight[miss]
        st=np.isin(i,station_ids)
        if st.any():
            station.append(pd.DataFrame(dict(orbit_token=token,flat_grid_index=i[st],geometry_native_pixels=g[st],observed_native_pixels=n[st],maiac_aod=f.maiac_aod.to_numpy(float)[st],p_selected=p[st],p_cams=np.where(ok,p,cams)[st],p_cams_unblended=cams[st],fusion_weight=weight[st])))
    return arrays,sums,station,audit,frame_rows,orbit_predictions
def daily_fields(a,s,complete,interval):
    g=a['geometry_native_count'];ret=a['retained_geometry_count'];missing=g-ret;present=g>0
    fields={**a,'missing_geometry_fraction':div(missing,g),'terra_geometry_fraction':div(s['terrain_terra'],g),'geometry_weighted_utc_hour':div(s['utc'],g)}
    status=np.zeros(N,'u1');status[present&(missing==0)]=1;status[present&(missing>0)&(ret>0)]=2;status[present&(ret==0)]=3
    if not complete:status[:]=4
    fields['status']=status
    for name,key,den in [('aod550','product',g),('aod550_cams_fill','cams_fill',g),('aod550_cams_unblended','cams',g),('maiac_observed_only','raw_observed',ret),('mean_gap_fusion_weight','weight_gap',missing)]:
        fields[name]=div(s[key],den) if complete else np.full(N,np.nan)
    for level in [90,95]:
        width=np.full(N,np.nan);q=(status==2)|(status==3);pred=fields['aod550'][q];frac=fields['missing_geometry_fraction'][q]
        b=np.searchsorted([.2,.5,.8,1.5],pred,side='left');c=np.searchsorted([.25,.5,.75],frac,side='left');width[q]=interval[level][b,c]
        fields['pi'+str(level)+'_half_width']=width
    if complete:
        req(np.isfinite(fields['aod550'][present]).all() and np.isnan(fields['aod550'][~present]).all(),'Daily completeness mismatch')
        raw=status==1;np.testing.assert_array_equal(fields['aod550'][raw],fields['maiac_observed_only'][raw])
        np.testing.assert_array_equal(fields['aod550_cams_fill'][raw],fields['aod550'][raw])
    return fields
def ground(day,loc,meas,frames,complete,station,fields):
    refs,cov=references(day,loc,meas,list(frames),packed_frames(frames),complete,30,2)
    if not complete or not len(refs):return pd.DataFrame(),pd.DataFrame(),cov
    values=pd.concat(station,ignore_index=True);a=refs.merge(values,on=['orbit_token','flat_grid_index'],how='left',validate='many_to_one')
    req(a.geometry_native_pixels.notna().all() and (a.observed_n1==a.observed_native_pixels.ge(1)).all(),'Station geometry/observation mismatch')
    daily=[]
    for locid,g in a.groupby('location_id'):
        if not g.reference_complete.all():continue
        ge=g.geometry_native_pixels.to_numpy(float);w=ge/ge.sum();i=int(g.flat_grid_index.iloc[0]);req(fields['status'][i] in (1,2,3),'Invalid station daily status')
        v=dict(date=day,site=g.site.iloc[0],location_id=locid,component=g.component.iloc[0],station_lat=g.station_lat.iloc[0],station_lon=g.station_lon.iloc[0],flat_grid_index=i,aeronet_aod550=float(w@g.aeronet_aod550),geometry_fragments=len(g),missing_geometry_fraction=float(fields['missing_geometry_fraction'][i]),terra_geometry_fraction=float(fields['terra_geometry_fraction'][i]),geometry_weighted_utc_hour=float(fields['geometry_weighted_utc_hour'][i]),status=int(fields['status'][i]))
        for k,n in [('p_selected','aod550'),('p_cams','aod550_cams_fill'),('p_cams_unblended','aod550_cams_unblended')]:
            v[k]=float(fields[n][i]);np.testing.assert_allclose(v[k],w@g[k],atol=1e-12,rtol=1e-12)
        for level in [90,95]:v['pi'+str(level)+'_half_width']=float(fields['pi'+str(level)+'_half_width'][i])
        daily.append(v)
    return pd.DataFrame(daily),a[a.primary_reference_eligible].copy(),cov
DESC={'aod550':'Frozen RF residual and innovation filled observed-overpass representative daily AOD550','aod550_cams_fill':'Same geometry and retained raw observations, CAMS at exact nominal time as gap filler','aod550_cams_unblended':'Unblended overpass-aligned CAMS for the same geometry','maiac_observed_only':'Mean of available valid nominal fragments only, weighted by their native geometry; not a complete daily product unless status=1','geometry_native_count':'Unique-native ownership geometry count summed over nominal tokens','observed_native_count':'Strict QA valid native retrieval count summed over nominal tokens','retained_geometry_count':'Geometry count for tokens with at least one valid native observation','nominal_fragment_count':'Number of exact nominal orbit tokens with geometry','missing_geometry_fraction':'Fraction of required native geometry weight belonging to missing fragments','terra_geometry_fraction':'Fraction of geometry weight on Terra','geometry_weighted_utc_hour':'Geometry-weighted nominal orbit UTC hour','mean_gap_fusion_weight':'Geometry-weighted fusion weight among missing fragments only','pi90_half_width':'Empirical station-calibrated symmetric 90 percent daily reference interval half-width, transferred to grid, not a guaranteed pointwise interval','pi95_half_width':'Empirical station-calibrated symmetric 95 percent daily reference interval half-width, transferred to grid, not a guaranteed pointwise interval','status':'0 geometry unavailable; 1 raw only; 2 partial reconstruction; 3 all fragments reconstructed; 4 source-incomplete day; no primary product'}
def write_orbits(ds,day,frames,preds,complete):
    tokens=list(frames);ds.createDimension('orbit',len(tokens))
    ds.orbit_timestamp_definition='Nominal UTC minute from MCD19A2 Orbit_time_stamp (tile/orbit proxy, not exact acquisition time of each native pixel)'
    ds.orbit_geometry_definition='Positive valid cosSZA and cosVZA, selected native geometry ownership; no assertion of nighttime coverage or all physical overflights'
    ds.orbit_direction_definition='Nominal daytime orbit design: Terra descending; Aqua ascending; inference from platform, not ephemeris-verified direction'
    ds.orbit_aod_definition='Per nominal token and grid cell: exact retained strict-QA observed fragment or frozen prediction at that nominal timestamp. Daily estimand is native-geometry-count weighted mean, not a 24-hour mean.'
    idx=ds.createVariable('orbit','i4',('orbit',));idx.long_name='Daily index of MAIAC nominal orbit-time token';idx[:]=np.arange(len(tokens),dtype='i4')
    token=ds.createVariable('orbit_token',str,('orbit',));token.long_name='MAIAC YYYYDDDHHMM followed by T or A';token[:]=np.asarray(tokens,dtype=object)
    tm=ds.createVariable('orbit_nominal_time','i4',('orbit',));tm.standard_name='time';tm.long_name='Nominal MAIAC tile/orbit time UTC';tm.units='minutes since 2003-01-01 00:00:00';tm.calendar='proleptic_gregorian'
    pf=ds.createVariable('orbit_platform','u1',('orbit',));pf.flag_values=np.array([0,1],'u1');pf.flag_meanings='Terra Aqua';pf.long_name='MODIS satellite platform'
    dd=ds.createVariable('orbit_nominal_daylight_direction','u1',('orbit',));dd.flag_values=np.array([0,1],'u1');dd.flag_meanings='descending ascending';dd.long_name='Nominal daytime orbit direction inferred from platform, not actual ephemeris'
    tms=[];pfs=[]
    for t in tokens:
        stamp,platform,_=parse_orbit_timestamps(t,1)[0];req(stamp.strftime('%Y-%m-%d')==day,'Orbit timestamp changed')
        tms.append(int((stamp-pd.Timestamp('2003-01-01',tz='UTC')).total_seconds()/60));pfs.append(int(platform=='Aqua'))
    if len(tokens):tm[:]=tms;pf[:]=pfs;dd[:]=pfs
    specs={'orbit_aod550':('f4','AOD at nominal MAIAC token: retained observed fragment or frozen model prediction','1'),
           'orbit_geometry_native_count':('u4','Number of geometry-owned native cells associated with this nominal token, including unavailable retrievals','1'),
           'orbit_observed_native_count':('u4','Number of strict-QA valid native AOD retrievals','1'),
           'orbit_status':('u1','Source of orbit-level AOD or geometry/source absence','1')}
    names={}
    for k,(dtype,desc,units) in specs.items():
        kw={'fill_value':np.float32(np.nan)} if dtype=='f4' else {'fill_value':False}
        v=ds.createVariable(k,dtype,('orbit','lat','lon'),zlib=True,complevel=2,shuffle=True,chunksizes=(1,200,250),**kw)
        v.long_name=desc;v.units=units;v.coordinates='orbit_nominal_time orbit_platform'
        if k=='orbit_status':v.flag_values=np.array([0,1,2,3],'u1');v.flag_meanings='geometry_absent raw_retained reconstructed source_incomplete_geometry_present'
        names[k]=v
    for j,t in enumerate(tokens):
        f=frames[t];i=f.flat_grid_index.to_numpy(int);g=f.geometry_native_pixels.to_numpy('u4');n=f.observed_native_pixels.to_numpy('u4')
        a=np.full(N,np.nan,'f4');cnt=np.zeros(N,'u4');obs=cnt.copy();status=np.zeros(N,'u1')
        cnt[i]=g;obs[i]=n
        if complete:
            a[i]=preds[t];status[i]=np.where(n>0,1,2)
        else:status[i]=3
        names['orbit_aod550'][j,:,:]=a.reshape(SHAPE);names['orbit_geometry_native_count'][j,:,:]=cnt.reshape(SHAPE);names['orbit_observed_native_count'][j,:,:]=obs.reshape(SHAPE);names['orbit_status'][j,:,:]=status.reshape(SHAPE)
def audit_orbits(ds,day,fields,frames,preds,complete):
    tokens=list(frames);req(list(ds['orbit_token'][:])==tokens,'Orbit token readback differs')
    total=np.zeros(N,'u4');observed=total.copy();retained=total.copy();nfr=total.copy();sums=np.zeros(N,'f8');terra=np.zeros(N,'f8');utc=np.zeros(N,'f8')
    for j,t in enumerate(tokens):
        f=frames[t];i=f.flat_grid_index.to_numpy(int);g=f.geometry_native_pixels.to_numpy('u4');n=f.observed_native_pixels.to_numpy('u4')
        stamp,platform,_=parse_orbit_timestamps(t,1)[0];m=int((stamp-pd.Timestamp('2003-01-01',tz='UTC')).total_seconds()/60)
        req(int(ds['orbit_nominal_time'][j])==m and int(ds['orbit_platform'][j])==int(platform=='Aqua') and int(ds['orbit_nominal_daylight_direction'][j])==int(platform=='Aqua'),'Orbit time/platform/direction readback differs')
        a=ds['orbit_aod550'][j].ravel();ge=ds['orbit_geometry_native_count'][j].ravel();ob=ds['orbit_observed_native_count'][j].ravel();st=ds['orbit_status'][j].ravel()
        np.testing.assert_array_equal(np.flatnonzero(ge),i);np.testing.assert_array_equal(ge[i],g);np.testing.assert_array_equal(ob[i],n)
        req((ob<=ge).all() and (st[ge==0]==0).all() and np.isnan(a[ge==0]).all(),'Orbit absent cell changed')
        if complete:
            np.testing.assert_array_equal(a[i],preds[t]);np.testing.assert_array_equal(a[i[n>0]],f.maiac_aod.to_numpy('f4')[n>0]);np.testing.assert_array_equal(st[i],np.where(n>0,1,2));sums[i]+=g.astype(float)*a[i]
        else:req(np.isnan(a).all() and (st[i]==3).all(),'Incomplete-source orbit output')
        total+=ge;observed+=ob;retained+=np.where(ob>0,ge,0).astype('u4');nfr+=(ge>0).astype('u4')
        terra+=ge.astype(float)*(platform=='Terra');utc+=ge.astype(float)*(stamp.hour+stamp.minute/60)
    for k,a in [('geometry_native_count',total),('observed_native_count',observed),('retained_geometry_count',retained),('nominal_fragment_count',nfr)]:
        np.testing.assert_array_equal(fields[k],a)
    np.testing.assert_allclose(fields['terra_geometry_fraction'],div(terra,total),equal_nan=True,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(fields['geometry_weighted_utc_hour'],div(utc,total),equal_nan=True,rtol=1e-12,atol=1e-12)
    if complete:np.testing.assert_allclose(fields['aod550'],div(sums,total),equal_nan=True,rtol=3e-7,atol=1e-7)

def ncwrite(path,day,fields,p,complete,frames,orbit_predictions):
    with Dataset(path,'w',format='NETCDF4') as ds:
        ds.Conventions='CF-1.8';ds.title='Daily geometry-defined overpass-representative AOD550';ds.history='Frozen model; no refit; full production support, separate from held evaluation';ds.frozen_model_signature=p['frozen_model_signature'];ds.calibration_signature=p['calibration_signature'];ds.plan_signature=p['signature'];ds.source_complete=int(complete);ds.geometry_absent='No primary product; not a 24-hour mean';ds.date=day
        ds.createDimension('time',1);ds.createDimension('lat',len(LAT));ds.createDimension('lon',len(LON))
        for name,v,units,std in [('lat',LAT,'degrees_north','latitude'),('lon',LON,'degrees_east','longitude')]:
            x=ds.createVariable(name,'f8',(name,));x[:]=v;x.units=units;x.standard_name=std
        t=ds.createVariable('time','i4',('time',));t.units='days since 2003-01-01 00:00:00';t.calendar='proleptic_gregorian';t[:]=[(pd.Timestamp(day)-pd.Timestamp('2003-01-01')).days]
        for name,a in fields.items():
            dtype='u1' if name=='status' else ('u4' if a.dtype.kind=='u' else 'f4')
            kwargs={'fill_value':np.float32(np.nan)} if dtype=='f4' else {'fill_value':False}
            v=ds.createVariable(name,dtype,('time','lat','lon'),zlib=True,complevel=2,shuffle=True,chunksizes=(1,100,200),**kwargs);v.long_name=DESC[name];v.units='hour' if name=='geometry_weighted_utc_hour' else '1'
            if name=='status':v.flag_values=np.array([0,1,2,3,4],'u1');v.flag_meanings='geometry_absent all_raw partial_fill all_fill incomplete_source'
            v[0,:,:]=a.reshape(SHAPE)
        write_orbits(ds,day,frames,orbit_predictions,complete)
    with Dataset(path) as ds:
        ds.set_auto_mask(False)
        for name,a in fields.items():
            x=ds[name][0,:,:].ravel();expected=a.astype(x.dtype);np.testing.assert_array_equal(x,expected)
        audit_orbits(ds,day,fields,frames,orbit_predictions,complete)
def verify_day(d,p):
    m=read(d/'manifest.json');req(m['signature']==p['signature'],'Resume plan mismatch')
    for f,h in m['output_sha256'].items():req(sha256_file(d/f)==h,'Product changed '+str(d/f))
    check_sources(m['source_identities']);return m
def day_worker(day):
    s=STATE;p=s['p'];out=s['out'];start=time.monotonic();d=out/'days'/day
    if (d/'manifest.json').exists():return verify_day(d,p)
    tmp=d.with_name('.'+day+'.partial')
    if tmp.exists():
        q=out/'incomplete';q.mkdir(exist_ok=True);os.replace(tmp,q/(day+'_'+str(time.time_ns())))
    tmp.mkdir(parents=True);raw=s['lookup'].get(day,[]);check_sources(raw);c=s['calendar'].loc[day]
    req(len(raw)==int(c.raw_files),'Raw inventory count differs')
    complete=pd.isna(c.missing_tiles);loc=s['loc'];loc=loc[loc.year.eq(int(day[:4]))];meas=pd.read_parquet(out/'measurements'/f'{day}.parquet')
    frames=assemble(raw);a,sums,station,audit,n,orbit_predictions=process_tokens(frames,s,complete,day,np.sort(loc.flat_grid_index.unique()))
    fields=daily_fields(a,sums,complete,s['interval']);daily,fr,cov=ground(day,loc,meas,frames,complete,station,fields)
    ncwrite(tmp/'aod550.nc',day,fields,p,complete,frames,orbit_predictions)
    for name,f in [('station_daily.parquet',daily),('station_fragments.parquet',fr),('station_coverage.parquet',cov)]:f.to_parquet(tmp/name,index=False)
    check_sources(raw);status=fields['status'];g=a['geometry_native_count'].astype('f8');terra=sums['terrain_terra'];utc=sums['utc'];total=g.sum()
    m=dict(date=day,signature=p['signature'],source_complete=bool(complete),missing_tiles='' if complete else str(c.missing_tiles),phase=str(c.phase),phase_eligible=bool(c.phase_eligible),geometry_cells=int((g>0).sum()),geometry_rows=n,status_counts={str(i):int((status==i).sum()) for i in range(5)},geometry_native_total=int(total),observed_native_total=int(a['observed_native_count'].sum()),terra_geometry_native_total=int(terra.sum()),utc_geometry_native_sum=float(utc.sum()),station_daily_rows=len(daily),station_fragment_rows=len(fr),kernel_parity_queries=audit,orbit_tokens=len(frames),orbit_product_recomposition_verified=True,source_identities=raw,output_sha256={f.name:sha256_file(f) for f in tmp.iterdir()},bytes=sum(f.stat().st_size for f in tmp.iterdir()),seconds=time.monotonic()-start,model_fit_performed=False)
    atomic_json(tmp/'manifest.json',m);os.replace(tmp,d);return m
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=32);a.add_argument('--integration',action='store_true');args=a.parse_args()
    out=args.out_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);st=dict(state='planning',dates_total=3 if args.integration else 8401,dates_completed=0);atomic_json(out/'status.json',st)
        try:
            p=plan(args.integration)
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Production plan changed')
            else:atomic_json(out/'plan.json',p)
            st.update(state='station_inputs',updated_utc=now());atomic_json(out/'status.json',st);station_inputs(out,p)
            if not (out/'stencil.npz').exists():np.savez_compressed(out/'stencil.npz',*stencil(LAT,LON))
            (out/'days').mkdir(exist_ok=True)
            records={d:verify_day(out/'days'/d,p) for d in p['dates'] if (out/'days'/d/'manifest.json').exists()}
            pending=[d for d in p['dates'] if d not in records];st.update(state='producing',dates_completed=len(records),updated_utc=now());atomic_json(out/'status.json',st)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(str(out),p)) as pool:
                jobs={pool.submit(day_worker,d):d for d in pending}
                for f in as_completed(jobs):
                    d=jobs[f];r=f.result();records[d]=r;st.update(dates_completed=len(records),last_day=d,last_day_seconds=r['seconds'],bytes=sum(v['bytes'] for v in records.values()),updated_utc=now());atomic_json(out/'status.json',st);print('PRODUCED',len(records),len(p['dates']),d,round(r['seconds'],1),r['bytes'],flush=True)
            st.update(state='auditing',updated_utc=now());atomic_json(out/'status.json',st)
            for k,h in p['source_sha256'].items():req(sha256_file(PROJECT/k)==h,'Source changed '+k)
            for d in p['dates']:req(sha256_file(out/'days'/d/'manifest.json') and records[d]['signature']==p['signature'],'Daily manifest missing')
            r=dict(state='complete_and_audited',signature=p['signature'],dates=len(records),source_complete_days=sum(v['source_complete'] for v in records.values()),bytes=sum(v['bytes'] for v in records.values()),station_daily_rows=sum(v['station_daily_rows'] for v in records.values()),station_fragment_rows=sum(v['station_fragment_rows'] for v in records.values()),kernel_parity_queries=sum(v['kernel_parity_queries'] for v in records.values()),orbit_tokens=sum(v['orbit_tokens'] for v in records.values()),all_orbit_product_recomposition_verified=all(v['orbit_product_recomposition_verified'] for v in records.values()),output_day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in p['dates']},model_changed=False,scientific_closure=False,completed_utc=now())
            atomic_json(out/'summary.json',r);st.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',st);print(json.dumps({k:v for k,v in r.items() if k!='output_day_manifest_sha256'}),flush=True)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
