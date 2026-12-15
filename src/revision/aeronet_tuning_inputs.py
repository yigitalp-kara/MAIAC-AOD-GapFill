"""Small native crops and overpass inputs on the frozen station-cell universe."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .build_daily_features import LAT,LON,SHAPE,packed_valid
from .geometry_clock import geometry_mask
from .geometry_unique import geometry_unique
from .native_collocation import parse_orbit_timestamps,tile_bounds,strict_qa
from .orbit_grid_builder import grid_mapping,finalize_fragment,add_features,COUNT_NAMES


def tile_mapping(path,wanted):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        bounds=tuple(tile_bounds(h.attributes()['StructMetadata.0']))
        shape=tuple(h.select('Optical_Depth_055').info()[2][1:])
        pos,cells,inverse=grid_mapping(bounds,shape)
        keep=np.isin(cells[inverse],np.asarray(wanted,dtype=int))
        return dict(bounds=np.asarray(bounds),shape=np.asarray(shape),
                    positions=pos[keep].astype('i4'),grid_indices=cells[inverse[keep]].astype('i4'))
    finally:h.end()


def crop_statistics(raw,qa,geometry,aod_attrs,qa_attrs):
    raw,qa,g=np.asarray(raw),np.asarray(qa),np.asarray(geometry,bool)
    if raw.ndim!=2 or raw.shape!=qa.shape or raw.shape!=g.shape:
        raise ValueError('Matching orbit/native-position matrices required')
    if np.asarray(qa_attrs['valid_range']).ravel()[1]<65535:
        raise ValueError('Truncated QA valid range')
    qvalid=packed_valid(qa,qa_attrs)
    good=g&packed_valid(raw,aod_attrs)&qvalid&strict_qa(qa)
    values=(raw.astype(float)-aod_attrs.get('add_offset',0))*aod_attrs['scale_factor']
    return dict(aod_sum=np.where(good,values,0.).sum(axis=1),
        geometry_native_pixels=g.sum(axis=1,dtype='u4'),observed_native_pixels=good.sum(axis=1,dtype='u4'),
        cloudy_native_pixels=(g&qvalid&((qa&7)==3)).sum(axis=1,dtype='u4'),
        possible_cloud_native_pixels=(g&qvalid&((qa&7)==2)).sum(axis=1,dtype='u4'))


def tile_cells(path,mapping,wanted,maximum_minutes):
    from pyhdf.SD import SD,SDC
    keep=np.isin(mapping['grid_indices'],np.asarray(wanted,int))
    if not keep.any():return pd.DataFrame(columns=['orbit_token','flat_grid_index','aod_sum',*COUNT_NAMES])
    h=SD(str(path),SDC.READ)
    try:
        attrs=h.attributes();aod,qa=h.select('Optical_Depth_055'),h.select('AOD_QA')
        shape=tuple(aod.info()[2]);count,ny,nx=shape
        if tuple(qa.info()[2])!=shape or (ny,nx)!=tuple(mapping['shape']):raise ValueError('Tile dimensions changed')
        if not np.array_equal(tile_bounds(attrs['StructMetadata.0']),mapping['bounds']):raise ValueError('Tile coordinates changed')
        stamps=parse_orbit_timestamps(attrs['Orbit_time_stamp'],count)
        v,s=h.select('cosVZA'),h.select('cosSZA');rv,rs=v.get(),s.get();va,sa=v.attributes(),s.attributes()
        old=geometry_mask(rv,va,rs,sa)
        cosine=(rv.astype(float)-va.get('add_offset',0))*va['scale_factor']
        owned,_=geometry_unique(old,cosine,stamps,maximum_minutes)
        if owned.shape[0]!=count or ny%owned.shape[1] or nx%owned.shape[2]:raise ValueError('Non-nesting native geometry')
        fy,fx=ny//owned.shape[1],nx//owned.shape[2]
        positions=mapping['positions'][keep];ids=mapping['grid_indices'][keep]
        rows=[];aa,qq=aod.attributes(),qa.attributes()
        for cell in np.unique(ids):
            pp=positions[ids==cell];rr,cc=pp//nx,pp%nx
            g=owned[:,rr//fy,cc//fx]
            if not g.any():continue
            r0,r1,c0,c1=int(rr.min()),int(rr.max()+1),int(cc.min()),int(cc.max()+1)
            raw=aod.get(start=(0,r0,c0),count=(count,r1-r0,c1-c0))[:,rr-r0,cc-c0]
            q=qa.get(start=(0,r0,c0),count=(count,r1-r0,c1-c0))[:,rr-r0,cc-c0]
            stats=crop_statistics(raw,q,g,aa,qq)
            for i,(_,_,token) in enumerate(stamps):
                if stats['geometry_native_pixels'][i]:
                    rows.append(dict(orbit_token=token,flat_grid_index=int(cell),
                                     **{k:v[i] for k,v in stats.items()}))
        return pd.DataFrame(rows,columns=['orbit_token','flat_grid_index','aod_sum',*COUNT_NAMES])
    finally:h.end()


def combine_cells(parts,excluded):
    nonempty=[p for p in parts if len(p)]
    if not nonempty:raise ValueError('Expected station-cell geometry is absent')
    raw=pd.concat(nonempty,ignore_index=True);rows=[]
    for token,b in raw.groupby('orbit_token',sort=True):
        f=finalize_fragment(b,excluded);f['orbit_token']=token;rows.append(f)
    f=pd.concat(rows,ignore_index=True).sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    f.insert(0,'target_id',np.arange(len(f),dtype='i4'))
    if not f.training_eligible.eq(1).all():raise ValueError('Reserved cell entered station inputs')
    return f


def add_cell_features(cells,reader,day):
    parts=[];provenance={}
    for token,b in cells.groupby('orbit_token',sort=True):
        if parse_orbit_timestamps(token,1)[0][0].strftime('%Y-%m-%d')!=day:raise ValueError('Cross-date token')
        f,provenance[token]=add_features(b,token,reader);parts.append(f)
    result=pd.concat(parts,ignore_index=True).sort_values('target_id').reset_index(drop=True)
    result['date']=day
    return result,provenance


def link_references(refs,cells,offset,coverage):
    keys=['orbit_token','flat_grid_index']
    if cells.duplicated(keys).any():raise ValueError('Duplicate cell inputs')
    q=refs.copy();q.insert(0,'reference_row',np.arange(offset,offset+len(q),dtype='i8'))
    q=q.merge(cells[keys+['target_id',*COUNT_NAMES,'maiac_aod']],on=keys,how='left',validate='many_to_one',sort=False)
    if q.target_id.isna().any() or len(q)!=len(refs):raise ValueError('Reference link missing')
    if not np.array_equal(q.reference_row,np.arange(offset,offset+len(q))):raise ValueError('Reference row order changed')
    if not np.array_equal(q.observed_n1,q.observed_native_pixels.ge(1)) or not np.array_equal(q.observed_n5,q.observed_native_pixels.ge(5)):
        raise ValueError('Reconstructed counts differ from frozen missingness')
    group=q.groupby('location_id',sort=False)
    q['weight_geometry']=q.geometry_native_pixels/group.geometry_native_pixels.transform('sum')
    q['weight_equal_fragments']=1/group.target_id.transform('size')
    per_platform=q.groupby(['location_id','platform']).target_id.transform('size')
    q['weight_equal_platforms']=1/(per_platform*group.platform.transform('nunique'))
    daily=[]
    for loc,f in q.groupby('location_id',sort=True):
        complete=bool(f.reference_complete.all() and np.isfinite(f.aeronet_aod550).all())
        rec={'location_id':loc,'reference_complete':complete,'raw_maiac_complete_n1':bool(f.observed_n1.all()),
             'raw_maiac_complete_n5':bool(f.observed_n5.all()),'geometry_native_pixels':int(f.geometry_native_pixels.sum()),
             'missing_geometry_weight_n1':float(f.loc[f.actual_gap_n1,'weight_geometry'].sum()),
             'missing_geometry_weight_n5':float(f.loc[f.actual_gap_n5,'weight_geometry'].sum())}
        for name in ['geometry','equal_fragments','equal_platforms']:
            rec['aeronet_aod550_'+name]=float(np.dot(f['weight_'+name],f.aeronet_aod550)) if complete else np.nan
        daily.append(rec)
    d=coverage.merge(pd.DataFrame(daily),on='location_id',how='left',validate='one_to_one')
    for name in ['reference_complete','raw_maiac_complete_n1','raw_maiac_complete_n5']:d[name]=d[name].eq(True)
    d['geometry_native_pixels']=d.geometry_native_pixels.fillna(0).astype('i8')
    d['primary_reference_eligible']=d.source_complete&d.reference_complete
    return q,d
