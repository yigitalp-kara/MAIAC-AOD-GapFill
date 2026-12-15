"""Geometry-owned native targets and small, exactly counted natural reservoirs."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .build_daily_features import SHAPE
from .geometry_clock import geometry_mask
from .geometry_unique import geometry_unique
from .native_collocation import parse_orbit_timestamps,tile_bounds
from .orbit_grid_builder import grid_mapping,expand_geometry,aggregate_fragment


def tile_unique_fragments(path,maximum_minutes):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        attrs=h.attributes();aod=h.select('Optical_Depth_055');qa=h.select('AOD_QA')
        shape=tuple(aod.info()[2]);count,ny,nx=shape
        if tuple(qa.info()[2])!=shape:raise ValueError('Target/QA dimension mismatch')
        stamps=parse_orbit_timestamps(attrs['Orbit_time_stamp'],count)
        v,s=h.select('cosVZA'),h.select('cosSZA');raw_v=v.get()
        old=geometry_mask(raw_v,v.attributes(),s.get(),s.attributes())
        va=v.attributes();cosine=(raw_v.astype(float)-va.get('add_offset',0))*va['scale_factor']
        kept,_=geometry_unique(old,cosine,stamps,maximum_minutes)
        positions,cells,inverse=grid_mapping(tuple(tile_bounds(attrs['StructMetadata.0'])),(ny,nx))
        native=np.bincount(inverse,minlength=len(cells)).astype('u4')
        parts=[];observed_before=np.zeros(len(cells),bool)
        counts={'native_geometry_before':0,'native_geometry_after':0,'native_observed_before':0,'native_observed_after':0}
        for orbit,(_,_,token) in enumerate(stamps):
            if not len(positions):continue
            raw=aod.get(start=(orbit,0,0),count=(1,ny,nx))[0]
            q=qa.get(start=(orbit,0,0),count=(1,ny,nx))[0]
            new,_=aggregate_fragment(raw,q,expand_geometry(kept[orbit],(ny,nx)),aod.attributes(),qa.attributes(),positions,cells,inverse)
            if np.array_equal(kept[orbit],old[orbit]):before=new
            else:before,_=aggregate_fragment(raw,q,expand_geometry(old[orbit],(ny,nx)),aod.attributes(),qa.attributes(),positions,cells,inverse)
            observed_before[np.searchsorted(cells,before.loc[before.observed_native_pixels>0,'flat_grid_index'])]=True
            for label,f in [('before',before),('after',new)]:
                counts['native_geometry_'+label]+=int(f.geometry_native_pixels.sum())
                counts['native_observed_'+label]+=int(f.observed_native_pixels.sum())
            if len(new):
                new['orbit_token']=token;parts.append(new)
        return parts,cells,native,observed_before,counts
    finally:h.end()


def reservoirs(frame,exclusions,seed,cap,minimums):
    """Uniform row order; each exact eligible population has its own prefix."""
    if cap<=0 or cap>65535:raise ValueError('Reservoir capacity out of range')
    if frame.duplicated(['orbit_token','flat_grid_index']).any():raise ValueError('Duplicate candidate identity')
    ordered=frame.sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True)
    positions=ordered.flat_grid_index.to_numpy()
    valid=ordered.maiac_aod.notna().to_numpy()
    permutation=np.random.default_rng(seed).permutation(len(ordered))
    population={};all_selected=np.zeros(len(ordered),bool);ranks={}
    for pool,excluded in exclusions.items():
        for minimum in minimums:
            name=f'{pool}_n{minimum}'
            eligible=valid&~excluded[positions]&(ordered.observed_native_pixels.to_numpy()>=minimum)
            n_total=int(eligible.sum());selected=permutation[eligible[permutation]][:cap];n=len(selected)
            rank=np.zeros(len(ordered),dtype='u2');rank[selected]=np.arange(1,n+1,dtype='u2')
            ranks[name]=rank;all_selected[selected]=True
            population[name]={'N':n_total,'n':n,'inclusion_probability':n/n_total if n_total else None,
                              'inverse_probability_weight':n_total/n if n else None}
    result=ordered[all_selected].copy()
    for name,rank in ranks.items():result['rank_'+name]=rank[all_selected]
    return result.reset_index(drop=True),population
