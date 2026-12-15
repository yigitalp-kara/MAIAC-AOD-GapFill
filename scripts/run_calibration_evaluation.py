#!/usr/bin/env python3
"""Score frozen-model calibration samples and actual-gap AERONET, then freeze empirical PI tables."""
import argparse, collections, json, sys, os, time, fcntl, hashlib, atexit
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.full_development import check_sources
from src.revision.full_record_design import seed_for
from src.revision.native_collocation import parse_orbit_timestamps
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.tuning_inputs import target_features,audit_features
from src.revision.fusion_inputs import audit_innovations
from src.revision.fusion_numerics import support_rows,collapse_support,kernel_moments,support_weight,blend
from src.revision.fusion_evaluation import temporal_reductions
from src.revision.temporal_support import token_indices
from src.revision.benchmark_masks import count_bits,pack
from src.revision.aeronet_tuning_cohort import RAW_COLUMNS,locations_by_year,raw_filters,prepare_measurements,references
from src.revision.aeronet_tuning_inputs import tile_mapping,tile_cells,combine_cells,add_cell_features,link_references
from src.revision.rf_stage_b import predict_factorial
from controlled_cost_worker import model_loader,kernel_args
from run_calibration_preparation import frozen_guard
R=PROJECT/'results/rebuild_2026_12_08';PREP=R/'calibration_preparation_v1';MASK=R/'calibration_masks_v1'
PROTOCOL=PROJECT/'config/postfreeze_validation_protocol_v1.json'
AERONET=Path(os.environ.get('AOD_AERONET_ROOT', PROJECT/'data/AERONET_V3_L2')).expanduser().resolve()
ACQ='config/subdaily_download_plan_by_utc_v1.json';AC= 'results/rebuild_2026_11_30/time_alignment/by_utc_acquisition_completion_2026_12_05.json'
STATE={}
def read(p):return json.loads(Path(p).read_text())
def req(v,msg):
    if not v:raise ValueError(msg)
def audited(root):
    au=read(root/'completion_audit.json');s=read(root/'summary.json')
    req(au['state']=='passed' and all(au['checks'].values()) and au['summary_sha256']==sha256_file(root/'summary.json') and au['full_calibration_calendar'],'Full audited calibration input required')
    return s
def checked_day(root,summary,day,files):
    d=root/'days'/day
    req(sha256_file(d/'manifest.json')==summary['day_manifest_sha256'][day],'Daily manifest changed '+day)
    m=read(d/'manifest.json')
    for f in files:req(sha256_file(d/f)==m['output_sha256'][f],'Daily data changed '+day+' '+f)
    return d,m
def make_plan():
    pr=read(PROTOCOL);mfile,frozen=frozen_guard(pr);s=audited(PREP);k=audited(MASK)
    req(s['eligible_days']==k['days']==703,'Incomplete calibration dates')
    cal=PROJECT/pr['calendar'];dates=pd.read_csv(cal/'calendar.csv');dates=dates.loc[dates.phase.eq('calibration')&dates.phase_eligible,'date'].tolist()
    req(all(d.startswith(('2020','2021')) for d in dates) and len(dates)==703,'Calibration phase guard')
    paths=[PROTOCOL,Path(__file__),mfile,PREP/'summary.json',PREP/'completion_audit.json',MASK/'summary.json',MASK/'completion_audit.json',cal/'calendar.csv',cal/'source_files.parquet',cal/'station_locations_by_year.parquet',cal/'station_locations.parquet',cal/'spatial_masks.npz',PROJECT/ACQ,PROJECT/AC,PROJECT/'src/revision/tuning_inputs.py',PROJECT/'src/revision/temporal_support.py',PROJECT/'src/revision/fusion_numerics.py',PROJECT/'src/revision/fusion_inputs.py',PROJECT/'src/revision/fusion_evaluation.py',PROJECT/'src/revision/aeronet_tuning_cohort.py',PROJECT/'src/revision/aeronet_tuning_inputs.py',PROJECT/'src/revision/rf_stage_b.py',PROJECT/'src/revision/subdaily.py',PROJECT/'src/revision/orbit_grid_builder.py']
    raw={str(y):dict(path=str(AERONET/f'AERONET_V3_L2_AOD_{y}.parquet'),sha256=sha256_file(AERONET/f'AERONET_V3_L2_AOD_{y}.parquet')) for y in [2020,2021]}
    cp=read(R/'controlled_cost_v1/plan.json')
    p=dict(version='calibration_evaluation_v1',phase='calibration',dates=dates,calendar=pr['calendar'],frozen_signature=frozen['signature'],forest_identity=frozen['forest_identity'],recipe=frozen['selected_recipe'],feature_names=cp['feature_names'],source_sha256={str(p.relative_to(PROJECT)):sha256_file(p) for p in paths},raw_sources=raw,final_values_opened=False,model_fit_performed=False)
    p['signature']=identity_hash(p);return p
def prepare_stations(out,p):
    base=PROJECT/p['calendar']
    with np.load(base/'spatial_masks.npz') as z:ex=z['primary_excluded']
    loc=locations_by_year(pd.read_parquet(base/'station_locations_by_year.parquet'),pd.read_parquet(base/'station_locations.parquet').drop_duplicates('site'),ex)
    loc=loc[loc.year.isin([2020,2021])].reset_index(drop=True)
    req(loc.eligible.any(),'No eligible calibration locations')
    manifest=out/'station_inputs_manifest.json'
    if manifest.exists():
        a=read(manifest);req(a['signature']==p['signature'],'Station plan changed')
        for k,h in a['output_sha256'].items():req(sha256_file(out/k)==h,'Station input changed')
        return
    loc.to_parquet(out/'station_locations.parquet',index=False)
    (out/'measurements').mkdir(exist_ok=True);(out/'tile_mappings').mkdir(exist_ok=True)
    files=['station_locations.parquet'];counts=[]
    for year,r in p['raw_sources'].items():
        req(sha256_file(r['path'])==r['sha256'],'AERONET raw changed')
        dates=[d for d in p['dates'] if d.startswith(year)];allowed=loc[loc.year.eq(int(year))&loc.eligible]
        f=prepare_measurements(pd.read_parquet(r['path'],columns=RAW_COLUMNS,filters=raw_filters(allowed,dates)),allowed,dates)
        counts.append(dict(year=year,rows=len(f),valid=int(f.reference_valid_measurement.sum()),sites=allowed.site.nunique()))
        for day in dates:
            q=f[f.date==day];path='measurements/'+day+'.parquet';q.to_parquet(out/path,index=False);files.append(path)
        req(sha256_file(r['path'])==r['sha256'],'AERONET raw changed after read')
    source=pd.read_parquet(base/'source_files.parquet');source=source[source.date.isin(p['dates'])].sort_values(['date','path'])
    source=source[['path','tile','size','mtime_ns','processing','source_root']].groupby('tile').first().reset_index()
    wanted=np.sort(loc.loc[loc.eligible,'flat_grid_index'].unique());mappings=0
    for row in source.to_dict('records'):
        check_sources([row]);x=tile_mapping(row['path'],wanted)
        key='tile_mappings/'+row['tile']+'.npz';np.savez_compressed(out/key,**x);files.append(key);mappings+=bool(len(x['positions']))
    atomic_json(manifest,dict(signature=p['signature'],measurements=counts,intersecting_tiles=mappings,output_sha256={n:sha256_file(out/n) for n in files}))
def init(out,p):
    global STATE
    base=PROJECT/p['calendar'];s=load_sources(PROJECT/ACQ,PROJECT/AC)
    reader=SubdailyReader(s,PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2020,2021},cache_fields=96)
    atexit.register(reader.close)
    with np.load(base/'spatial_masks.npz') as z:ex=z['primary_excluded'].ravel().copy()
    forest,meta,_=model_loader(p['forest_identity'])
    station=pd.read_parquet(Path(out)/'station_locations.parquet')
    mappings={}
    for f in (Path(out)/'tile_mappings').glob('*.npz'):
        with np.load(f,allow_pickle=False) as z:mappings[f.stem]={k:z[k].copy() for k in z.files}
    STATE=dict(out=Path(out),plan=p,reader=reader,excluded=ex,forest=forest,meta=meta,station=station,mappings=mappings,prep=read(PREP/'summary.json'),mask=read(MASK/'summary.json'))
def align_source(source,reader,day,features):
    # Exactly the existing aligned-inventions kernel, with a calibration-only phase gate at the caller.
    req(day.startswith(('2020','2021')),'Wrong science phase')
    ids=source.flat_grid_index.to_numpy(int);cams=np.full(len(source),np.nan,dtype='f4');prov={}
    for token,pos in source.groupby('orbit_token',sort=True).indices.items():
        stamp,_,_=parse_orbit_timestamps(token,1)[0];req(stamp.strftime('%Y-%m-%d')==day,'Cross-date support')
        ix=ids[pos];v,prov[token]=reader.sample('cams',210207,stamp,LAT[ix//len(LON)],LON[ix%len(LON)])
        cams[pos]=np.asarray(v,dtype='f4')
    req(np.isfinite(cams).all(),'Nonfinite support CAMS')
    data=pd.DataFrame({'source_row':np.arange(len(source),dtype='u4'),'cams_aod550':cams,'innovation':source.maiac_aod.to_numpy('f8')-cams.astype('f8')})
    if len(source):
        info=audit_innovations(source,data,prov,reader,LAT,LON,features)
    else:info=dict(independent_clock_bilinear_checks=0,all_sampled_target_cams_matches=0,source_rows=0)
    return source.assign(cams_aod550=cams),info
def fore(features,p,model,meta):
    x=features[p['feature_names']].to_numpy('f4');cams=features.cams_aod550.to_numpy('f8')
    req(np.isfinite(x).all(),'Nonfinite prediction features')
    y=predict_factorial(model,x,cams,meta['input_feature_indices'],meta['target_definition'])
    req(np.isfinite(y).all(),'Nonfinite fixed RF')
    return y
def support_prediction(query,support_source,token,tokens,mask,allowed,minimum,recipe,bg,reduced_cache=None):
    if reduced_cache is None:
        selected=[tokens[j] for j in token_indices(tokens,token,30)]
        raw=support_source[support_source.orbit_token.isin(selected)]
        support=collapse_support(support_rows(raw,selected,token,mask,allowed,30,minimum))
    else:
        selection,reduced=reduced_cache
        raw=reduced[selection[token]]
        ids=raw.flat_grid_index.to_numpy(int)
        support=raw.loc[allowed[ids]&((mask[ids//8]&(1<<(ids%8)))==0)]
    ids=support.flat_grid_index.to_numpy(int)
    req((mask[ids//8]&(1<<(ids%8))==0).all(),'Held-back cell leaked to support')
    qids=query.flat_grid_index.to_numpy(int)
    # Features store coordinate predictors in float32. Geometry calculations instead use exact
    # registered float64 grid centres, as the tuning membership_moments implementation did.
    v=kernel_moments(LAT[qids//len(LON)],LON[qids%len(LON)],query.era5_u10.to_numpy(float),query.era5_v10.to_numpy(float),
        LAT[ids//len(LON)],LON[ids%len(LON)],support.innovation.to_numpy(float),support.maiac_aod.to_numpy(float),support.retrieval_fraction.to_numpy(float),recipe['L'],recipe['aspect'])
    weight=support_weight(v,recipe['L'],recipe['taper_end'],recipe['density_constant'])
    cams=query.cams_aod550.to_numpy('f8');pred=blend(bg,cams,v,weight)
    req(np.isfinite(pred).all(),'Missing spatial output')
    np.testing.assert_array_equal(pred[weight==0],bg[weight==0])
    return pred,v['nearest_km'],weight
def sample_rows(source,packed,case_ids,cases,allowed,fragment,day):
    ids=source.flat_grid_index.to_numpy(int);req(allowed[ids].all(),'Reserved source cell')
    out=[];pop=[]
    for name,mask in zip(case_ids,packed):
        inside=(mask[ids//8]&(1<<(ids%8)))!=0
        for minimum in [1,5]:
            population=np.flatnonzero(inside&(source.observed_native_pixels.to_numpy()>=minimum))
            N=len(population);key='observed' if minimum==1 else 'observed_n5'
            req(N==int(count_bits(fragment[key]&mask&pack(allowed))),'Independent full bitmap population mismatch')
            seed=seed_for(20261206,day,str(name),'primary',minimum,'masked_targets')
            chosen=np.random.default_rng(seed).permutation(population)[:256]
            pop.append(dict(date=day,case_id=name,arm=cases.loc[name,'arm'],minimum_native=minimum,N=N,n=len(chosen),seed=str(seed),N_over_n=N/len(chosen) if len(chosen) else np.nan))
            if len(chosen):out.append(pd.DataFrame(dict(case_id=name,minimum_native=minimum,target_id=chosen.astype('u4'),sample_rank=np.arange(1,len(chosen)+1))))
    cols=['case_id','minimum_native','target_id','sample_rank']
    return (pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=cols)),pd.DataFrame(pop)
def station_inputs(day,s,src,manifest,fragment):
    out=s['out'];p=s['plan'];loc=s['station'];loc=loc[loc.year.eq(int(day[:4]))&loc.eligible].copy()
    meas=pd.read_parquet(out/'measurements'/f'{day}.parquet')
    refs,coverage=references(day,loc,meas,fragment['tokens'],fragment,manifest['source_complete'],30,2)
    if not len(refs):
        return refs,coverage,None,None,{}
    wanted=np.sort(refs.flat_grid_index.unique());parts=[]
    check_sources(manifest['source_identities'])
    for raw in manifest['source_identities']:
        mp=s['mappings'][raw['tile']]
        if np.isin(mp['grid_indices'],wanted).any():parts.append(tile_cells(raw['path'],mp,wanted,30))
    check_sources(manifest['source_identities'])
    cells=combine_cells(parts,s['excluded'])
    req(set(zip(cells.orbit_token,cells.flat_grid_index))==set(zip(refs.orbit_token,refs.flat_grid_index)),'Ground geometry identity differs')
    known=src[src.flat_grid_index.isin(wanted)]
    obs=cells[cells.observed_native_pixels.gt(0)]
    j=obs.merge(known,on=['orbit_token','flat_grid_index'],how='outer',suffixes=('_new','_old'),validate='one_to_one',indicator=True);req(j._merge.eq('both').all(),'Observed station sources differ')
    for k in ['geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']:np.testing.assert_array_equal(j[k+'_new'],j[k+'_old'])
    np.testing.assert_allclose(j.maiac_aod_new,j.maiac_aod_old,rtol=3e-7,atol=1e-8)
    ff,prov=add_cell_features(cells,s['reader'],day)
    audit=audit_features(ff,prov,s['reader'],pd.read_parquet(PREP/'days'/day/'weather.parquet'),LAT,LON)
    links,daily=link_references(refs,ff,0,coverage)
    return links,coverage,ff,daily,audit
def verify_folder(path,p):
    m=read(path/'manifest.json');req(m['signature']==p['signature'] and m['date']==path.name,'Wrong daily cache')
    for f,h in m['output_sha256'].items():req(sha256_file(path/f)==h,'Output changed '+str(path/f))
    return m
def day_worker(day):
    s=STATE;p=s['plan'];out=s['out'];folder=out/'days'/day
    if folder.exists():return verify_folder(folder,p)
    temp=folder.with_name('.'+day+'.partial')
    if temp.exists():
        q=out/'incomplete';q.mkdir(exist_ok=True);os.replace(temp,q/(day+'_'+str(time.time_ns())))
    temp.mkdir();start=time.monotonic()
    sr,manifest=checked_day(PREP,s['prep'],day,['targets.parquet','fragment_support.npz','weather.parquet'])
    mr,mm=checked_day(MASK,s['mask'],day,['masks.npz','cases.parquet'])
    req(manifest['phase_eligible'] and day.startswith(('2020','2021')),'Noncalibration science date')
    source=pd.read_parquet(sr/'targets.parquet').sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True);allowed=~s['excluded']
    with np.load(sr/'fragment_support.npz',allow_pickle=False) as z:
        fragment={k:z[k] for k in z.files}
    tokens=fragment['tokens'].tolist()
    with np.load(mr/'masks.npz',allow_pickle=False) as z:packed=z['masks'];case_ids=z['case_ids'].tolist()
    cases=pd.read_parquet(mr/'cases.parquet').set_index('case_id')
    members,pop=sample_rows(source,packed,case_ids,cases,allowed,fragment,day)
    np.testing.assert_array_equal(pop[pop.minimum_native.eq(1)].N,cases.loc[case_ids].withheld_primary_fragment_rows)
    use=np.unique(members.target_id.to_numpy(int));x=source.iloc[use].copy();x.insert(0,'target_id',use.astype('u4'))
    if len(x):
        feat,prov=target_features(x,s['reader'],LAT,LON,day)
        fx=audit_features(feat,prov,s['reader'],pd.read_parquet(sr/'weather.parquet'),LAT,LON)
        feat['background']=fore(feat,p,s['forest'],s['meta'])
    else:
        feat=pd.DataFrame(columns=['target_id','orbit_token','flat_grid_index','cams_aod550']);fx={}
    support,ia=align_source(source,s['reader'],day,feat)
    reductions={n:temporal_reductions(support,tokens,30,n) for n in [1,5]}
    # Compatible model target/time identity checked before fusion; support source built once per date.
    queries=members.merge(feat,on='target_id',validate='many_to_one',sort=False)
    result=[];lookup={k:v for k,v in zip(case_ids,packed)}
    for (case,n,token),q in queries.groupby(['case_id','minimum_native','orbit_token'],sort=False):
        pred,dist,w=support_prediction(q,support,token,tokens,lookup[case],allowed,int(n),p['recipe'],q.background.to_numpy('f8'),reductions[int(n)])
        a=q[['case_id','minimum_native','target_id','sample_rank','orbit_token','flat_grid_index','maiac_aod','background','cams_aod550','observed_native_pixels','geometry_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels','era5_tcc','cams_duaod550']].copy()
        a['prediction']=pred;a['nearest_km']=dist;a['fusion_weight']=w;a['date']=day;a['arm']=cases.loc[case,'arm'];a['source_complete']=manifest['source_complete'];result.append(a)
    masked=pd.concat(result,ignore_index=True) if result else pd.DataFrame(columns=['date','case_id','arm','minimum_native','target_id','sample_rank','prediction','maiac_aod','nearest_km'])
    req(len(masked)==len(members),'Lost masked memberships')
    links,coverage,ff,daily,fa=station_inputs(day,s,source,manifest,fragment)
    if ff is not None:
        ff['background']=fore(ff,p,s['forest'],s['meta'])
        actual=ff[ff.observed_native_pixels.eq(0)].copy()
        values=[]
        zero=np.zeros_like(packed[0])
        for token,q in actual.groupby('orbit_token',sort=False):
            pred,dist,w=support_prediction(q,support,token,tokens,zero,allowed,1,p['recipe'],q.background.to_numpy('f8'),reductions[1])
            z=q[['target_id']].copy();z['prediction']=pred;z['nearest_km']=dist;z['fusion_weight']=w;values.append(z)
        pv=pd.concat(values,ignore_index=True) if values else pd.DataFrame(columns=['target_id','prediction','nearest_km','fusion_weight'])
        dff=ff[['target_id','maiac_aod','observed_native_pixels','cams_aod550','background']].merge(pv,on='target_id',how='left',validate='one_to_one')
        miss=dff.observed_native_pixels.eq(0);req(np.isfinite(dff.loc[miss,'prediction']).all(),'Missing station fill prediction')
        dff['product_prediction']=np.where(miss,dff.prediction,dff.maiac_aod)
        np.testing.assert_array_equal(dff.loc[~miss,'product_prediction'],dff.loc[~miss,'maiac_aod'])
        q=links.merge(dff[['target_id','prediction','nearest_km','fusion_weight','product_prediction','cams_aod550','background']],on='target_id',validate='many_to_one')
        complete=q[q.primary_reference_eligible&q.actual_gap_n1].copy()
        elig=set(daily.loc[daily.primary_reference_eligible&daily.missing_geometry_weight_n1.gt(0),'location_id'])
        vals=[]
        for loc,a in q[q.location_id.isin(elig)].groupby('location_id'):
            w=a.weight_geometry.to_numpy(float);req(abs(w.sum()-1)<1e-12 and a.reference_complete.all(),'Incomplete daily reference')
            rec=daily.set_index('location_id').loc[loc]
            vals.append(dict(date=day,site=a.site.iloc[0],location_id=loc,component=a.component.iloc[0],prediction=float(np.dot(w,a.product_prediction)),aeronet_aod550=float(np.dot(w,a.aeronet_aod550)),cams_aod550=float(np.dot(w,a.cams_aod550)),missing_geometry_fraction=float(rec.missing_geometry_weight_n1),geometry_fragments=len(a),source_complete=True))
        daily_actual=pd.DataFrame(vals,columns=['date','site','location_id','component','prediction','aeronet_aod550','cams_aod550','missing_geometry_fraction','geometry_fragments','source_complete'])
        req(len(daily_actual)==len(elig),'Daily complete population changed')
    else:
        q=links.copy();complete=pd.DataFrame(columns=['date','site','location_id','component','prediction','aeronet_aod550','nearest_km']);daily_actual=pd.DataFrame(columns=['date','site','location_id','component','prediction','aeronet_aod550','missing_geometry_fraction'])
    for name,f in [('masked',masked),('mask_populations',pop),('aeronet_actual_gap',complete),('aeronet_daily_any_gap',daily_actual),('aeronet_reference_coverage',coverage)]:
        f.to_parquet(temp/(name+'.parquet'),index=False)
    m=dict(date=day,signature=p['signature'],masked_rows=len(masked),aeronet_actual_gap_rows=len(complete),aeronet_daily_rows=len(daily_actual),masked_population_rows=len(pop),checks={'full_bitmap_populations':True,'source_time_and_target_cams_identity':True,'support_exclusion':True,'frozen_model_signed_predictions':True,'independent_station_raw_geometry_and_daily_weights':True},feature_audit=fx,innovation_audit=ia,station_audit=fa,seconds=time.monotonic()-start,output_sha256={f.name:sha256_file(f) for f in temp.iterdir()})
    atomic_json(temp/'manifest.json',m);os.replace(temp,folder);return m
def hierarchy_weights(frame,kind):
    if not len(frame):return np.empty(0,float)
    keys=['date','arm','case_id'] if kind=='masked_maiac' else ['date','site']
    leaf=frame.groupby(keys,sort=False).prediction.transform('size').to_numpy(float)
    if kind=='masked_maiac':
        distinct=frame[keys].drop_duplicates()
        c=distinct.groupby(keys[:-1]).case_id.size().rename('ncase')
        a=distinct[keys[:-1]].drop_duplicates().groupby('date').arm.size().rename('narm')
        c_count=frame.merge(c.reset_index(),on=keys[:-1],how='left',sort=False).ncase.to_numpy(float)
        a_count=frame.date.map(a).to_numpy(float)
        w=1/(leaf*c_count*a_count*frame.date.nunique())
    else:
        a=frame[['date','site']].drop_duplicates().groupby('date').site.size()
        w=1/(leaf*frame.date.map(a).to_numpy(float)*frame.date.nunique())
    np.testing.assert_allclose(w.sum(),1,atol=1e-12,rtol=1e-12)
    return w
def weighted_quantile(error,w,p):
    e=np.asarray(error,float);w=np.asarray(w,float)
    req(len(e)>0 and len(e)==len(w) and np.isfinite(e).all() and (w>0).all(),'Invalid quantile sample')
    order=np.argsort(e,kind='stable');cum=np.cumsum(w[order]);idx=np.searchsorted(cum,p*cum[-1],side='left')
    return float(e[order[min(idx,len(order)-1)]])
def interval_tables(frame,kind,protocol):
    # Predicted AOD and nearest support/missing fraction bins, never the observed target.
    rules=protocol['intervals'];tol=rules['minimum_calibration_memberships'];nd=rules['minimum_calibration_dates']
    pred=np.asarray(frame.prediction,float);truth=np.asarray(frame.maiac_aod if kind=='masked_maiac' else frame.aeronet_aod550,float)
    req(np.isfinite(pred).all() and np.isfinite(truth).all(),'Nonfinite calibration values')
    frame=frame.copy();frame['abs_error']=np.abs(pred-truth)
    frame['aod_bin']=np.searchsorted([.2,.5,.8,1.5],pred,side='left')
    if kind=='daily_ground':
        near=frame.missing_geometry_fraction.to_numpy(float);req(np.isfinite(near).all() and (near>0).all() and (near<=1+1e-12).all(),'Invalid daily missing fraction')
        frame['support_bin']=np.searchsorted([.25,.5,.75],near,side='left');n_support=4
    else:
        near=frame.nearest_km.to_numpy(float);req(not np.isnan(near).any() and (near>=0).all(),'Invalid nearest distance')
        frame['support_bin']=np.where(np.isposinf(near),4,np.searchsorted([10.,25.,100.],near,side='left'));n_support=5
    def sufficiently(x):return len(x)>=tol and x.date.nunique()>=nd
    global_ok=sufficiently(frame)
    table=[]
    # exact deterministic fallback hierarchy per bin and level.
    for a in range(5):
        pred_subset=frame[frame.aod_bin.eq(a)]
        for b in range(n_support):
            cell=pred_subset[pred_subset.support_bin.eq(b)]
            if sufficiently(cell):sample,level=cell,'joint'
            elif sufficiently(pred_subset):sample,level=pred_subset,'prediction_only'
            elif global_ok:sample,level=frame,'global'
            else:sample,level=frame.iloc[:0],'uncalibrated'
            w=hierarchy_weights(sample,kind) if len(sample) else np.array([])
            for conf in rules['levels']:
                q=weighted_quantile(sample.abs_error,w,conf) if len(sample) else np.nan
                if len(cell) and np.isfinite(q):
                    coverage=float(np.dot(hierarchy_weights(cell,kind),cell.abs_error.le(q)));pooled=float(cell.abs_error.le(q).mean())
                else:coverage=pooled=np.nan
                table.append(dict(target_kind=kind,aod_bin=a,support_bin=b,nominal_coverage=conf,half_width=q,fallback=level,n_in_bin=len(cell),dates_in_bin=cell.date.nunique(),n_calibration=len(sample),dates_calibration=sample.date.nunique(),calibration_coverage=coverage,calibration_pooled_coverage=pooled))
    return pd.DataFrame(table)
def freeze_intervals(out,p,protocol,records):
    frames={}
    for key in ['masked','aeronet_actual_gap','aeronet_daily_any_gap']:
        frames[key]=pd.concat([pd.read_parquet(out/'days'/d/(key+'.parquet')) for d in p['dates']],ignore_index=True)
    masked=frames['masked'];ground=frames['aeronet_actual_gap'];daily=frames['aeronet_daily_any_gap']
    real=masked[masked.minimum_native.eq(1)&masked.arm.isin(['calendar','weather'])].copy()
    req(len(real)>0 and len(ground)>0 and len(daily)>0,'No empirical calibration cohort')
    t=pd.concat([interval_tables(real,'masked_maiac',protocol),interval_tables(ground,'fragment_ground',protocol),interval_tables(daily,'daily_ground',protocol)],ignore_index=True)
    req(len(t)==140 and t.fallback.ne('uncalibrated').all(),'Insufficient calibration: no final opening')
    for _,f in t.groupby(['target_kind','aod_bin','support_bin']):
        req(f.loc[f.nominal_coverage.eq(.95),'half_width'].iloc[0]>=f.loc[f.nominal_coverage.eq(.9),'half_width'].iloc[0],'Interval nesting failed')
    t.to_parquet(out/'calibrated_interval_table.parquet',index=False)
    # Coverage and population identities remain explicit; no final values have been processed.
    status=dict(state='calibration_frozen',frozen_model_signature=p['frozen_signature'],protocol_sha256=sha256_file(PROTOCOL),plan_sha256=sha256_file(out/'plan.json'),interval_table_sha256=sha256_file(out/'calibrated_interval_table.parquet'),masked_real_n1_memberships=len(real),masked_real_n1_dates=real.date.nunique(),actual_gap_ground_fragments=len(ground),ground_dates=ground.date.nunique(),daily_any_gap_reference_rows=len(daily),daily_dates=daily.date.nunique(),interval_rows=len(t),fallback_counts={str(k):int(v) for k,v in t.fallback.value_counts().items()},calibration_dates=703,final_values_opened=False,scientific_closure=False,model_changed=False,all_daily_manifests={d:sha256_file(out/'days'/d/'manifest.json') for d in p['dates']},completed_utc=now())
    status['signature']=identity_hash(status)
    atomic_json(out/'calibration_frozen.json',status)
    return status
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',type=Path,required=True);a.add_argument('--workers',type=int,default=16);a.add_argument('--wait',action='store_true');args=a.parse_args();out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=dict(state='waiting_for_calibration_masks',dates_total=703,dates_completed=0,final_values_opened=False,production_model_selected=True);atomic_json(out/'status.json',st)
        try:
            protocol=read(PROTOCOL);frozen_guard(protocol)
            while True:
                status=read(MASK/'status.json') if (MASK/'status.json').exists() else {'state':'not_started'}
                if status['state']=='complete_and_audited':break
                req(status['state']!='failed','Calibration masks failed');req(args.wait,'Masks incomplete');time.sleep(30)
            p=make_plan()
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Resume plan changed')
            else:atomic_json(out/'plan.json',p)
            if (out/'calibration_frozen.json').exists():
                f=read(out/'calibration_frozen.json');req(sha256_file(out/'calibrated_interval_table.parquet')==f['interval_table_sha256'],'Frozen interval changed');st.update(state='calibration_frozen',dates_completed=703,updated_utc=now());atomic_json(out/'status.json',st);return
            st.update(state='station_inputs',updated_utc=now());atomic_json(out/'status.json',st)
            prepare_stations(out,p);(out/'days').mkdir(exist_ok=True)
            records={d:verify_folder(out/'days'/d,p) for d in p['dates'] if (out/'days'/d).exists()}
            st.update(state='scoring',dates_completed=len(records),updated_utc=now());atomic_json(out/'status.json',st)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(str(out),p)) as pool:
                jobs={pool.submit(day_worker,d):d for d in p['dates'] if d not in records}
                for f in as_completed(jobs):
                    d=jobs[f];records[d]=f.result()
                    st.update(dates_completed=len(records),last_day=d,updated_utc=now());atomic_json(out/'status.json',st);print('CALIBRATION SCORED',len(records),703,d,flush=True)
            for d in p['dates']:verify_folder(out/'days'/d,p)
            for k,h in p['source_sha256'].items():req(sha256_file(PROJECT/k)==h,'Source changed')
            st.update(state='quantile_calibration',updated_utc=now());atomic_json(out/'status.json',st)
            result=freeze_intervals(out,p,protocol,records)
            st.update(state='calibration_frozen',signature=result['signature'],updated_utc=now());atomic_json(out/'status.json',st);print(json.dumps({k:v for k,v in result.items() if k!='all_daily_manifests'}),flush=True)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
