#!/usr/bin/env python3
"""After verified calibration, evaluate the frozen model and fixed comparators on common final targets."""
from pathlib import Path
import argparse,json,sys,time,os,fcntl,atexit
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
PROJECT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(PROJECT),str(PROJECT/'scripts')]
from src.revision.build_daily_features import LAT,LON,SHAPE,atomic_json,identity_hash,sha256_file
from src.revision.tuning_masks import now
from src.revision.full_development import check_sources
from src.revision.full_record_design import seed_for
from src.revision.native_collocation import parse_orbit_timestamps
from src.revision.subdaily import SubdailyReader,load_sources
from src.revision.tuning_inputs import target_features,audit_features
from src.revision.fusion_inputs import audit_innovations
from src.revision.fusion_numerics import kernel_moments,support_weight,blend,offsets_km
from src.revision.fusion_evaluation import temporal_reductions
from src.revision.temporal_support import unit_xyz
from src.revision.aeronet_fusion_support import masked_nearest
from src.revision.benchmark_masks import count_bits,pack
from src.revision.aeronet_tuning_cohort import RAW_COLUMNS,locations_by_year,raw_filters,prepare_measurements,references
from src.revision.aeronet_tuning_inputs import tile_mapping,tile_cells,combine_cells,add_cell_features,link_references
from controlled_cost_worker import model_loader
from src.revision.aeronet_fragment_scores import forest_id
from run_calibration_evaluation import fore,ACQ,AC,AERONET
from run_final_preparation import admission
R=PROJECT/'results/rebuild_2026_12_08';PREP=R/'final_preparation_v1';MASK=R/'final_masks_v1';CAL=R/'calibration_evaluation_v1'
CFG=PROJECT/'config/final_evaluation_v1.json';P=PROJECT/'config/postfreeze_validation_protocol_v1.json'
CAND=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']
MODELS=['residual_own','direct_coord','residual_no_coord']
POOLS=['primary','outer_core','held_station']
STATE={}
def read(p):return json.loads(Path(p).read_text())
def req(v,m):
    if not v:raise ValueError(m)
def audited(root):
    a=read(root/'completion_audit.json');s=read(root/'summary.json')
    req(a['state']=='passed' and all(a['checks'].values()) and a['summary_sha256']==sha256_file(root/'summary.json') and a['full_final_test_calendar'],'Unaudited final source')
    return s
def check_day(root,summary,day,files):
    f=root/'days'/day;req(sha256_file(f/'manifest.json')==summary['day_manifest_sha256'][day],'Daily manifest changed')
    m=read(f/'manifest.json')
    for n in files:req(sha256_file(f/n)==m['output_sha256'][n],'Daily data changed '+day+' '+n)
    return f,m
def make_plan():
    pr,fp,model,z,v=admission(False);conf=read(CFG);s=audited(PREP);a=audited(MASK)
    req(s['eligible_days']==a['days']==1447,'Final calendar coverage changed')
    cal=PROJECT/pr['calendar'];c=pd.read_csv(cal/'calendar.csv');dates=c.loc[c.phase.eq('final_test')&c.phase_eligible,'date'].tolist()
    req(len(dates)==1447 and all(2022<=int(d[:4])<=2025 for d in dates),'Final phase changed')
    cp=read(R/'controlled_cost_v1/plan.json');registry={forest_id(m):m for m in cp['models']}
    models={k:registry[conf['comparators'][k]] for k in MODELS}
    req(models['residual_own']['bundle_sha256']==model['bundle_sha256'],'Selected background changed')
    paths=[CFG,Path(__file__),P,fp,CAL/'calibration_frozen.json',CAL/'independent_verification.json',CAL/'calibrated_interval_table.parquet',PROJECT/conf['event_plan'],PREP/'summary.json',PREP/'completion_audit.json',MASK/'summary.json',MASK/'completion_audit.json',cal/'calendar.csv',cal/'spatial_masks.npz',cal/'source_files.parquet',cal/'station_locations.parquet',cal/'station_locations_by_year.parquet',PROJECT/ACQ,PROJECT/AC,PROJECT/'scripts/run_calibration_evaluation.py',PROJECT/'scripts/controlled_cost_worker.py',PROJECT/'src/revision/tuning_inputs.py',PROJECT/'src/revision/fusion_numerics.py',PROJECT/'src/revision/fusion_evaluation.py',PROJECT/'src/revision/aeronet_fusion_support.py',PROJECT/'src/revision/fusion_inputs.py',PROJECT/'src/revision/aeronet_tuning_cohort.py',PROJECT/'src/revision/aeronet_tuning_inputs.py',PROJECT/'src/revision/subdaily.py',PROJECT/'src/revision/temporal_support.py']
    for m in models.values():
        b=PROJECT/m['source_root']/'models'/m['source_model_id']/'bundle.joblib'
        req(sha256_file(b)==m['bundle_sha256'],'Frozen comparator changed');paths.append(b)
    raw={str(y):dict(path=str(AERONET/f'AERONET_V3_L2_AOD_{y}.parquet'),sha256=sha256_file(AERONET/f'AERONET_V3_L2_AOD_{y}.parquet')) for y in range(2022,2026)}
    p=dict(**conf,dates=dates,calendar=pr['calendar'],forest_models=models,feature_names=cp['feature_names'],recipe=model['selected_recipe'],frozen_model_signature=model['signature'],calibration_signature=z['signature'],interval_table_sha256=z['interval_table_sha256'],source_sha256={str(f.relative_to(PROJECT)):sha256_file(f) for f in paths},raw_sources=raw,final_values_opened=True,model_fit_performed=False)
    p['signature']=identity_hash(p);return p
def station_prep(out,p):
    cal=PROJECT/p['calendar']
    with np.load(cal/'spatial_masks.npz') as z:ex=z['primary_excluded'];outer=z['outer_core'].ravel()
    loc=locations_by_year(pd.read_parquet(cal/'station_locations_by_year.parquet'),pd.read_parquet(cal/'station_locations.parquet').drop_duplicates('site'),ex)
    loc=loc[loc.year.isin([2022,2023,2024,2025])].reset_index(drop=True)
    inside=loc.flat_grid_index.ge(0).to_numpy();ids=loc.flat_grid_index.to_numpy(int)
    loc['primary']=loc.eligible
    loc['outer_core']=inside&outer[np.maximum(ids,0)]
    loc['held_station']=inside&loc.held_station
    loc['eligible']=loc[POOLS].any(axis=1)
    if (out/'station_inputs_manifest.json').exists():
        m=read(out/'station_inputs_manifest.json');req(m['signature']==p['signature'],'Station input signature changed')
        for k,h in m['output_sha256'].items():req(sha256_file(out/k)==h,'Station input changed')
        return
    loc.to_parquet(out/'station_locations.parquet',index=False);files=['station_locations.parquet'];stats=[]
    (out/'measurements').mkdir(exist_ok=True);(out/'tile_mappings').mkdir(exist_ok=True)
    for year,s in p['raw_sources'].items():
        dates=[d for d in p['dates'] if d.startswith(year)];allowed=loc[loc.year.eq(int(year))&loc.eligible]
        req(sha256_file(s['path'])==s['sha256'],'AERONET source changed')
        f=prepare_measurements(pd.read_parquet(s['path'],columns=RAW_COLUMNS,filters=raw_filters(allowed,dates)),allowed,dates)
        for day in dates:
            k='measurements/'+day+'.parquet';f[f.date.eq(day)].to_parquet(out/k,index=False);files.append(k)
        stats.append(dict(year=year,measurements=len(f),valid=int(f.reference_valid_measurement.sum()),eligible_sites=int(allowed.site.nunique()),pool_sites={k:int(allowed.loc[allowed[k],'site'].nunique()) for k in POOLS}))
        req(sha256_file(s['path'])==s['sha256'],'AERONET source changed after read')
    src=pd.read_parquet(cal/'source_files.parquet');src=src[src.date.isin(p['dates'])].sort_values(['date','path']);src=src[['path','tile','size','mtime_ns','processing','source_root']].groupby('tile').first().reset_index()
    wanted=np.sort(loc.loc[loc.eligible,'flat_grid_index'].unique())
    for row in src.to_dict('records'):
        check_sources([row]);m=tile_mapping(row['path'],wanted);k='tile_mappings/'+row['tile']+'.npz';np.savez_compressed(out/k,**m);files.append(k)
    atomic_json(out/'station_inputs_manifest.json',dict(signature=p['signature'],stats=stats,output_sha256={k:sha256_file(out/k) for k in files}))
def init(out,p):
    global STATE
    cal=PROJECT/p['calendar']
    with np.load(cal/'spatial_masks.npz') as z:
        ex=z['primary_excluded'].ravel();outer=z['outer_core'].ravel()
        req((ex|~outer).all(),'Outer core outside exclusion')
    reader=SubdailyReader(load_sources(PROJECT/ACQ,PROJECT/AC),PROJECT/'data/subdaily_predictors/header_index_v1',allowed_years={2022,2023,2024,2025},cache_fields=96);atexit.register(reader.close)
    models={k:model_loader(v)[:2] for k,v in p['forest_models'].items()}
    mapping={}
    for f in (Path(out)/'tile_mappings').glob('*.npz'):
        with np.load(f,allow_pickle=False) as z:mapping[f.stem]={k:z[k].copy() for k in z.files}
    events=read(PROJECT/p['event_plan'])
    req(events['state']=='frozen_metadata_only' and not events['final_values_opened'],'Event plan invalid')
    interval=pd.read_parquet(CAL/'calibrated_interval_table.parquet')
    req(len(interval)==140 and interval.fallback.ne('uncalibrated').all(),'Incomplete interval table')
    STATE=dict(out=Path(out),p=p,ex=ex,outer=outer,reader=reader,models=models,station=pd.read_parquet(Path(out)/'station_locations.parquet'),mapping=mapping,prep=read(PREP/'summary.json'),mask=read(MASK/'summary.json'),event_windows=events['windows'],interval=interval)
def sample(source,packed,case_ids,cases,target_mask,fragment,day,pool):
    source=source.sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    ids=source.flat_grid_index.to_numpy(int)
    req(target_mask[ids].all(),'Wrong target population storage')
    rows=[];pop=[]
    for case,mask in zip(case_ids,packed):
        inside=(mask[ids//8]&(1<<(ids%8)))!=0
        for n in [1,5]:
            h='observed' if n==1 else 'observed_n5'
            eligible=np.flatnonzero(inside&(source.observed_native_pixels.to_numpy()>=n))
            N=len(eligible);req(N==int(count_bits(fragment[h]&mask&pack(target_mask))),'Independent full-mask bitmap target count differs')
            seed=seed_for(20261206,day,case,pool,n,'masked_targets');ix=np.random.default_rng(seed).permutation(eligible)[:256]
            pop.append(dict(date=day,pool=pool,case_id=case,arm=cases.loc[case,'arm'],minimum_native=n,N=N,n=len(ix),seed=str(seed),N_over_n=N/len(ix) if len(ix) else np.nan,radius_km=cases.loc[case,'radius_km']))
            if len(ix):rows.append(pd.DataFrame(dict(case_id=case,minimum_native=n,target_id=ix.astype('u4'),sample_rank=np.arange(1,len(ix)+1))))
    members=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['case_id','minimum_native','target_id','sample_rank'])
    ix=np.unique(members.target_id.to_numpy(int));target=source.iloc[ix].copy();target.insert(0,'target_id',ix.astype('u4'))
    return target,members,pd.DataFrame(pop)
def own_cams(source,reader,day,feat):
    req(2022<=int(day[:4])<=2025,'Final-only science')
    ids=source.flat_grid_index.to_numpy(int);a=np.full(len(source),np.nan,dtype='f4');prov={}
    for token,pos in source.groupby('orbit_token',sort=True).indices.items():
        stamp,_,_=parse_orbit_timestamps(token,1)[0];req(stamp.strftime('%Y-%m-%d')==day,'Cross-date support')
        ix=ids[pos];v,prov[token]=reader.sample('cams',210207,stamp,LAT[ix//len(LON)],LON[ix%len(LON)]);a[pos]=np.asarray(v,dtype='f4')
    req(np.isfinite(a).all(),'Nonfinite source CAMS')
    data=pd.DataFrame({'source_row':np.arange(len(source),dtype='u4'),'cams_aod550':a,'innovation':source.maiac_aod.to_numpy('f8')-a.astype('f8')})
    audit=audit_innovations(source,data,prov,reader,LAT,LON,feat) if len(source) else {}
    return source.assign(cams_aod550=a),audit
def rf_predictions(feat,s):
    for k,(model,meta) in s['models'].items():
        feat['p_'+k]=fore(feat,s['p'],model,meta)
    feat['p_cams']=feat.cams_aod550.astype('f8')
    return feat
def add_context(feat,sel):
    # Deterministic group index avoids pandas groupby tuple ambiguity; contexts preserve exact token selection.
    keys=sorted(set(sel.values()));idx={v:i for i,v in enumerate(keys)}
    f=feat.copy();f['_context']=f.orbit_token.map(lambda t:idx[sel[t]])
    return f
def moments(q,support):
    ids=support.flat_grid_index.to_numpy(int);qi=q.flat_grid_index.to_numpy(int)
    return kernel_moments(LAT[qi//len(LON)],LON[qi%len(LON)],q.era5_u10.to_numpy(float),q.era5_v10.to_numpy(float),LAT[ids//len(LON)],LON[ids%len(LON)],support.innovation.to_numpy(float),support.maiac_aod.to_numpy(float),support.retrieval_fraction.to_numpy(float),20,1)
def apply_kernel(q,m,recipe):
    a=q.copy();w=support_weight(m,20,recipe['taper_end'],recipe['density_constant']);ws=support_weight(m,20,1.75,1.)
    a['p_selected']=blend(a.p_residual_own.to_numpy(float),a.p_cams.to_numpy(float),m,w)
    a['p_spatial_only']=blend(a.p_cams.to_numpy(float),a.p_cams.to_numpy(float),m,ws,spatial_only=True)
    a['nearest_km']=m['nearest_km'];a['fusion_weight']=w;a['spatial_weight']=ws
    np.testing.assert_array_equal(a.loc[w==0,'p_selected'],a.loc[w==0,'p_residual_own'])
    np.testing.assert_array_equal(a.loc[ws==0,'p_spatial_only'],a.loc[ws==0,'p_cams'])
    req(np.isfinite(a[['p_'+k for k in CAND]].to_numpy()).all(),'Missing common prediction')
    return a
def event_labels(f,day,s,lat,lon):
    ev=s['event_windows'].get(day)
    for mode in ['core','expanded']:
        flag=np.zeros(len(f),bool)
        if ev:
            for a,b,c,d in ev[mode]:flag|=(lat>=a)&(lat<=b)&(lon>=c)&(lon<=d)
        f['event_'+mode]=np.where(flag,ev['event_id'] if ev else '','')
    return f
def interval_apply(f,kind,s,n):
    f=f.copy()
    for level in [90,95]:f['pi'+str(level)+'_half_width']=np.nan;f['pi'+str(level)+'_fallback']='not_applicable'
    if n!=1 or not len(f):return f
    if kind=='daily_ground':
        eligible=f.missing_geometry_fraction.gt(0).to_numpy();support=np.searchsorted([.25,.5,.75],f.missing_geometry_fraction.to_numpy(),side='left')
    else:
        eligible=np.ones(len(f),bool);near=f.nearest_km.to_numpy(float)
        req(not np.isnan(near).any(),'Missing distance on PI target')
        support=np.where(np.isposinf(near),4,np.searchsorted([10.,25.,100.],near,side='left'))
    aod=np.searchsorted([.2,.5,.8,1.5],f.p_selected.to_numpy(float),side='left')
    table=s['interval'][s['interval'].target_kind.eq(kind)]
    for level in [90,95]:
        t=table[table.nominal_coverage.eq(level/100)].set_index(['aod_bin','support_bin'])
        ix=pd.MultiIndex.from_arrays([aod[eligible],support[eligible]])
        x=t.reindex(ix)
        req(x.half_width.notna().all(),'Missing frozen interval bin')
        f.loc[eligible,'pi'+str(level)+'_half_width']=x.half_width.to_numpy()
        f.loc[eligible,'pi'+str(level)+'_fallback']=x.fallback.to_numpy()
    return f
def station_cells(day,s,source,held,manifest,fragment):
    loc=s['station'];loc=loc[loc.year.eq(int(day[:4]))&loc.eligible].copy()
    meas=pd.read_parquet(s['out']/'measurements'/f'{day}.parquet')
    refs,cov=references(day,loc,meas,fragment['tokens'],fragment,manifest['source_complete'],30,2)
    if not len(refs):return None,None,cov,None,{}
    wanted=np.sort(refs.flat_grid_index.unique());parts=[]
    check_sources(manifest['source_identities'])
    for raw in manifest['source_identities']:
        mp=s['mapping'][raw['tile']]
        if np.isin(mp['grid_indices'],wanted).any():parts.append(tile_cells(raw['path'],mp,wanted,30))
    check_sources(manifest['source_identities'])
    # WITHHELD values allowed only in targets and references; none cr​oss to support.
    cells=combine_cells(parts,np.zeros_like(s['ex'],bool))
    req(set(zip(cells.orbit_token,cells.flat_grid_index))==set(zip(refs.orbit_token,refs.flat_grid_index)),'Station geometry identity differs')
    known=pd.concat([source[source.flat_grid_index.isin(wanted)],held[held.flat_grid_index.isin(wanted)]],ignore_index=True)
    obs=cells[cells.observed_native_pixels.gt(0)]
    j=obs.merge(known,on=['orbit_token','flat_grid_index'],how='outer',suffixes=('_new','_old'),validate='one_to_one',indicator=True)
    req(j._merge.eq('both').all(),'Original observed values differ')
    for k in ['geometry_native_pixels','observed_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']:np.testing.assert_array_equal(j[k+'_new'],j[k+'_old'])
    np.testing.assert_allclose(j.maiac_aod_new,j.maiac_aod_old,rtol=3e-7,atol=1e-8)
    f,prov=add_cell_features(cells,s['reader'],day)
    audit=audit_features(f,prov,s['reader'],pd.read_parquet(PREP/'days'/day/'weather.parquet'),LAT,LON)
    links,daily=link_references(refs,f,0,cov)
    flags=loc[['location_id']+POOLS]
    links=links.merge(flags,on='location_id',validate='many_to_one');daily=daily.merge(flags,on='location_id',validate='one_to_one')
    return rf_predictions(f,s),links,cov,daily,audit
def station_scores(day,s,ff,links,daily,reductions):
    base_cols=['target_id','orbit_token','flat_grid_index','era5_tcc','cams_duaod550','maiac_aod','observed_native_pixels','geometry_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels']+['p_'+k for k in ['cams']+MODELS]
    frag_rows=[];daily_rows=[]
    for n in [1,5]:
        selection,red=reductions[n];context_views={}
        q=add_context(ff,selection)
        # Actual-gap reconstruction + preserved-raw daily composite, all geometry evaluated.
        actual=q[q.observed_native_pixels.lt(n)]
        vals=[]
        for _,group in actual.groupby('_context',sort=False):
            support=red[selection[group.orbit_token.iloc[0]]];req((~s['ex'][support.flat_grid_index.to_numpy(int)]).all(),'Reserved support')
            vals.append(apply_kernel(group,moments(group,support),s['p']['recipe']))
        v=pd.concat(vals,ignore_index=True) if vals else pd.DataFrame(columns=list(q.columns)+['p_selected','p_spatial_only','nearest_km','fusion_weight','spatial_weight'])
        fields=['target_id','p_selected','p_spatial_only','nearest_km','fusion_weight','spatial_weight']
        f=q.merge(v[fields],on='target_id',how='left',validate='one_to_one')
        miss=f.observed_native_pixels.lt(n)
        if miss.any():req(np.isfinite(f.loc[miss,['p_selected','p_spatial_only']].to_numpy()).all(),'Missing actual-gap predictions')
        fl=links.merge(f[['target_id','era5_tcc','cams_duaod550']+['p_'+k for k in CAND]+['nearest_km','fusion_weight','spatial_weight']],on='target_id',validate='many_to_one')
        for k in CAND:
            fl['product_'+k]=np.where(fl.observed_native_pixels.lt(n),fl['p_'+k],fl.maiac_aod)
            req(np.isfinite(fl['product_'+k]).all(),'Incomplete product station values')
            obs=fl.observed_native_pixels.ge(n);np.testing.assert_array_equal(fl.loc[obs,'product_'+k],fl.loc[obs,'maiac_aod'])
        # Only source-complete matched references are score-eligible; retain geometry/availability separately.
        actual_ref=fl[fl.primary_reference_eligible&fl.observed_native_pixels.lt(n)].copy()
        actual_ref['task']='actual_gap';actual_ref['minimum_native']=n
        actual_ref=interval_apply(actual_ref,'fragment_ground',s,n)
        frag_rows.append(actual_ref)
        # Exact station-centred 50 km mask: both 20 km tapers necessarily vanish. Calculate global exact masked nearest.
        m=links[links.primary_reference_eligible].merge(q[['target_id','era5_u10','era5_v10','era5_tcc','cams_duaod550','_context']+['p_'+k for k in ['cams']+MODELS]],on='target_id',validate='many_to_one')
        ms=[]
        for _,g in m.groupby('_context',sort=False):
            support=red[selection[g.orbit_token.iloc[0]]];ids=support.flat_grid_index.to_numpy(int);qi=g.flat_grid_index.to_numpy(int)
            la,lo=LAT[qi//len(LON)],LON[qi%len(LON)]
            offset=offsets_km(la,lo,g.station_lat.to_numpy(),g.station_lon.to_numpy())[0]
            req((offset<15).all(),'Station grid distance invalid for taper proof')
            if len(ids):
                slat,slon=LAT[ids//len(LON)],LON[ids%len(LON)]
                tree=cKDTree(unit_xyz(slat,slon));near=masked_nearest(tree,unit_xyz(la,lo),slat,slon,g.station_lat.to_numpy(),g.station_lon.to_numpy(),50.)
            else:near=np.full(len(g),np.inf)
            req((near>=35).all(),'Station mask support could affect short taper')
            h=g.copy();h['nearest_km']=near;h['p_selected']=h.p_residual_own;h['p_spatial_only']=h.p_cams;h['fusion_weight']=0.;h['spatial_weight']=0.;ms.append(h)
        masked=pd.concat(ms,ignore_index=True) if ms else m.iloc[:0].copy()
        if len(masked):
            masked['task']='station_mask';masked['minimum_native']=n;masked['pi90_half_width']=np.nan;masked['pi95_half_width']=np.nan;masked['pi90_fallback']='not_applicable';masked['pi95_fallback']='not_applicable';frag_rows.append(masked)
        dflag=daily.set_index('location_id');eligible=set(daily.loc[daily.primary_reference_eligible,'location_id'])
        rec=[]
        for loc,g in fl[fl.location_id.isin(eligible)].groupby('location_id',sort=False):
            w=g.weight_geometry.to_numpy(float);req(abs(w.sum()-1)<1e-12 and g.reference_complete.all(),'Incomplete matched daily reference')
            d=dflag.loc[loc];fraction=float(g.loc[g.observed_native_pixels.lt(n),'weight_geometry'].sum())
            a=dict(date=day,site=g.site.iloc[0],location_id=loc,component=g.component.iloc[0],station_lat=g.station_lat.iloc[0],station_lon=g.station_lon.iloc[0],aeronet_aod550=float(np.dot(w,g.aeronet_aod550)),missing_geometry_fraction=fraction,geometry_fragments=len(g),minimum_native=n,source_complete=True,raw_maiac_daily=float(np.dot(w,g.maiac_aod)) if fraction==0 else np.nan,p_cams_unblended=float(np.dot(w,g.p_cams)),era5_tcc=float(np.dot(w,g.era5_tcc)),cams_duaod550=float(np.dot(w,g.cams_duaod550)),**{k:bool(g[k].iloc[0]) for k in POOLS})
            for k in CAND:a['p_'+k]=float(np.dot(w,g['product_'+k]))
            rec.append(a)
        dailyf=pd.DataFrame(rec)
        if len(dailyf):req(len(dailyf)==len(eligible),'Daily reference universe changed');daily_rows.append(interval_apply(dailyf,'daily_ground',s,n))
    fr=pd.concat(frag_rows,ignore_index=True) if frag_rows else pd.DataFrame()
    if len(fr):fr=event_labels(fr,day,s,fr.station_lat.to_numpy(),fr.station_lon.to_numpy())
    dy=pd.concat(daily_rows,ignore_index=True) if daily_rows else pd.DataFrame()
    if len(dy):dy=event_labels(dy,day,s,dy.station_lat.to_numpy(),dy.station_lon.to_numpy())
    # Distances and exact cohort masks retained; raw comparison only observed common task.
    cols=['date','site','location_id','component','station_lat','station_lon','orbit_token','platform','flat_grid_index','minimum_native','task','aeronet_aod550','maiac_aod','observed_native_pixels','geometry_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels','era5_tcc','cams_duaod550','nearest_km','fusion_weight','spatial_weight']+POOLS+['p_'+k for k in CAND]+['pi90_half_width','pi95_half_width','pi90_fallback','pi95_fallback','event_core','event_expanded']
    if len(fr):fr=fr[cols]
    else:fr=pd.DataFrame(columns=cols)
    return fr,dy
def verify_folder(d,p):
    m=read(d/'manifest.json');req(m['signature']==p['signature'] and m['date']==d.name,'Daily identity mismatch')
    for k,h in m['output_sha256'].items():req(sha256_file(d/k)==h,'Daily output changed')
    return m
def day_worker(day):
    s=STATE;p=s['p'];out=s['out'];dest=out/'days'/day
    if dest.exists():return verify_folder(dest,p)
    tmp=dest.with_name('.'+day+'.partial')
    if tmp.exists():
        quarantine=out/'incomplete';quarantine.mkdir(exist_ok=True);os.replace(tmp,quarantine/(day+'_'+str(time.time_ns())))
    tmp.mkdir();start=time.monotonic()
    src,manifest=check_day(PREP,s['prep'],day,['targets.parquet','holdout_targets.parquet','fragment_support.npz','weather.parquet'])
    mr,mm=check_day(MASK,s['mask'],day,['masks.npz','cases.parquet'])
    req(manifest['phase_eligible'] and 2022<=int(day[:4])<=2025,'Purged/nonfinal test')
    source=pd.read_parquet(src/'targets.parquet').sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    held=pd.read_parquet(src/'holdout_targets.parquet')
    outer=held[s['outer'][held.flat_grid_index.to_numpy(int)]].copy()
    req((~s['ex'][source.flat_grid_index.to_numpy(int)]).all(),'Excluded source')
    with np.load(src/'fragment_support.npz') as z:fragment={k:z[k] for k in z.files}
    tokens=fragment['tokens'].tolist()
    with np.load(mr/'masks.npz') as z:packed=z['masks'];case_ids=z['case_ids'].tolist()
    cases=pd.read_parquet(mr/'cases.parquet').set_index('case_id');lookup=dict(zip(case_ids,packed))
    sampled={};feature_audits={}
    for pool,table,allowed in [('primary',source,~s['ex']),('outer_core',outer,s['outer'])]:
        target,members,pop=sample(table,packed,case_ids,cases,allowed,fragment,day,pool)
        if pool=='primary':np.testing.assert_array_equal(pop[pop.minimum_native.eq(1)].N,cases.loc[case_ids].withheld_primary_fragment_rows)
        if len(target):
            f,prov=target_features(target,s['reader'],LAT,LON,day)
            feature_audits[pool]=audit_features(f,prov,s['reader'],pd.read_parquet(src/'weather.parquet'),LAT,LON)
            f=rf_predictions(f,s)
        else:f=pd.DataFrame(columns=['target_id','orbit_token','flat_grid_index','cams_aod550']);feature_audits[pool]={}
        sampled[pool]=(f,members,pop)
    # Only PRIMARY targets supply any fusion support. Held target truth never enters this function.
    support,ia=own_cams(source,s['reader'],day,sampled['primary'][0]);reductions={n:temporal_reductions(support,tokens,30,n) for n in [1,5]}
    scored=[];pops=[]
    for pool,(f,members,pop) in sampled.items():
        pops.append(pop)
        if not len(members):continue
        q=members.merge(f,on='target_id',validate='many_to_one')
        for n in [1,5]:
            sel,red=reductions[n];nq=add_context(q[q.minimum_native.eq(n)],sel);rr=[]
            for (case,ctx),g in nq.groupby(['case_id','_context'],sort=False):
                reduced=red[sel[g.orbit_token.iloc[0]]];ids=reduced.flat_grid_index.to_numpy(int);mask=lookup[case]
                keep=(mask[ids//8]&(1<<(ids%8)))==0
                h=reduced.loc[keep]
                req((~s['ex'][h.flat_grid_index.to_numpy(int)]).all(),'Reserved support')
                qi=g.flat_grid_index.to_numpy(int);req(((mask[qi//8]&(1<<(qi%8)))!=0).all(),'Unmasked target')
                a=apply_kernel(g,moments(g,h),p['recipe'])
                cols=['case_id','minimum_native','target_id','sample_rank','orbit_token','flat_grid_index','maiac_aod','observed_native_pixels','geometry_native_pixels','cloudy_native_pixels','possible_cloud_native_pixels','era5_tcc','cams_duaod550','platform_terra','nearest_km','fusion_weight','spatial_weight']+['p_'+k for k in CAND]
                a=a[cols].copy();a['date']=day;a['pool']=pool;a['arm']=cases.loc[case,'arm'];a['radius_km']=cases.loc[case,'radius_km'];a['source_complete']=manifest['source_complete'];rr.append(a)
            if rr:
                a=pd.concat(rr,ignore_index=True)
                a=interval_apply(a,'masked_maiac',s,n)
                qi=a.flat_grid_index.to_numpy(int);a=event_labels(a,day,s,LAT[qi//len(LON)],LON[qi%len(LON)])
                if pool=='outer_core':req((a.fusion_weight==0).all() and (a.spatial_weight==0).all(),'Outer-core 100 km support buffer violated')
                scored.append(a)
    maskdf=pd.concat(scored,ignore_index=True) if scored else pd.DataFrame()
    popdf=pd.concat(pops,ignore_index=True)
    req(len(maskdf)==int(popdf.n.sum()),'Masked target memberships lost')
    ff,links,cov,daily,sta=station_cells(day,s,source,held,manifest,fragment)
    if ff is None:fr=pd.DataFrame();dy=pd.DataFrame()
    else:fr,dy=station_scores(day,s,ff,links,daily,reductions)
    for k,f in [('masked',maskdf),('mask_populations',popdf),('ground_fragments',fr),('ground_daily',dy),('station_coverage',cov)]:
        f.to_parquet(tmp/(k+'.parquet'),index=False)
    m=dict(date=day,signature=p['signature'],masked_rows=len(maskdf),ground_fragment_rows=len(fr),ground_daily_rows=len(dy),source_complete=manifest['source_complete'],feature_audit=feature_audits,source_innovation_audit=ia,station_audit=sta,checks={'full_population_bitmap':True,'all_compared_candidates_common':True,'support_exclusion':True,'frozen_interval_and_recipe':True,'station_geometry_and_daily_support':True,'no_refit':True},seconds=time.monotonic()-start,output_sha256={x.name:sha256_file(x) for x in tmp.iterdir()})
    atomic_json(tmp/'manifest.json',m);os.replace(tmp,dest);return m
def main():
    a=argparse.ArgumentParser();a.add_argument('--out-dir',required=True,type=Path);a.add_argument('--workers',type=int,default=16);a.add_argument('--wait',action='store_true');args=a.parse_args();out=args.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=dict(state='waiting_for_final_masks',dates_total=1447,dates_completed=0,production_model_selected=True,model_changed=False);atomic_json(out/'status.json',st)
        try:
            admission(False)
            while True:
                q=read(MASK/'status.json') if (MASK/'status.json').exists() else {'state':'not_started'}
                if q['state']=='complete_and_audited':break
                req(q['state']!='failed','Final masks failed '+str(q.get('error')));req(args.wait,'Final masks incomplete');time.sleep(30)
            p=make_plan()
            if (out/'plan.json').exists():req(read(out/'plan.json')==p,'Resume plan changed')
            else:atomic_json(out/'plan.json',p)
            st.update(state='station_inputs',updated_utc=now());atomic_json(out/'status.json',st)
            station_prep(out,p);(out/'days').mkdir(exist_ok=True)
            records={d:verify_folder(out/'days'/d,p) for d in p['dates'] if (out/'days'/d).exists()}
            st.update(state='scoring',dates_completed=len(records),updated_utc=now());atomic_json(out/'status.json',st)
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(str(out),p)) as pool:
                jobs={pool.submit(day_worker,d):d for d in p['dates'] if d not in records}
                for f in as_completed(jobs):
                    d=jobs[f];records[d]=f.result();st.update(dates_completed=len(records),last_day=d,updated_utc=now());atomic_json(out/'status.json',st);print('FINAL SCORED',len(records),1447,d,flush=True)
            for d in p['dates']:verify_folder(out/'days'/d,p)
            for k,h in p['source_sha256'].items():req(sha256_file(PROJECT/k)==h,'Final source changed')
            for k,r in p['raw_sources'].items():req(sha256_file(r['path'])==r['sha256'],'AERONET source changed')
            x=dict(state='complete_and_audited',signature=p['signature'],frozen_model_signature=p['frozen_model_signature'],calibration_signature=p['calibration_signature'],dates=len(records),masked_rows=sum(v['masked_rows'] for v in records.values()),ground_fragment_rows=sum(v['ground_fragment_rows'] for v in records.values()),ground_daily_rows=sum(v['ground_daily_rows'] for v in records.values()),day_manifest_sha256={d:sha256_file(out/'days'/d/'manifest.json') for d in p['dates']},model_changed=False,model_fit_performed=False,scientific_closure=False,completed_utc=now())
            atomic_json(out/'summary.json',x);st.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',st);print(json.dumps({k:v for k,v in x.items() if k!='day_manifest_sha256'}),flush=True)
        except Exception as e:st.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',st);raise
if __name__=='__main__':main()
