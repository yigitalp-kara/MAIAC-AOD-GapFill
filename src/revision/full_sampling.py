"""Matched-budget natural/enriched sampling and independent weather rows."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .full_record_design import seed_for
from .streaming_samples import reservoirs


def quotas(counts,weights,budget):
    counts=np.asarray(counts,dtype=np.int64);weights=np.asarray(weights,float)
    if counts.ndim!=1 or counts.shape!=weights.shape or (counts<0).any() or not np.isfinite(weights).all() or (weights<=0).any() or budget<0:
        raise ValueError('Invalid counts, weights or budget')
    total=min(int(budget),int(counts.sum()));nonempty=counts>0
    if total and total<int(nonempty.sum()):raise ValueError('Budget cannot give positive inclusion to every stratum')
    result=nonempty.astype(np.int64) if total else np.zeros_like(counts)
    while int(result.sum())<total:
        active=result<counts;remaining=total-int(result.sum())
        ideal=remaining*weights[active]/weights[active].sum();ids=np.flatnonzero(active)
        add=np.minimum(np.floor(ideal).astype(np.int64),counts[active]-result[active]);result[ids]+=add
        remaining=total-int(result.sum())
        if remaining:
            # Stable stratum order breaks equal fractional remainders.
            order=ids[np.argsort(-(ideal-np.floor(ideal)),kind='stable')]
            for i in order:
                if result[i]<counts[i] and remaining:result[i]+=1;remaining-=1
    return result


def strata(aod,is_land):
    # Targets are persisted as float32. Use thresholds in that representation
    # so a saved value equal to 0.8 does not change bins after float64 promotion.
    aod=np.asarray(aod,dtype='f4');land=np.asarray(is_land,bool)
    out=np.full(aod.shape,-1,dtype='i1');valid=np.isfinite(aod)
    normal=valid&(aod<=.8)
    out[normal]=np.searchsorted(np.array([.2,.5],dtype='f4'),aod[normal],side='left')+3*land[normal]
    out[valid&(aod>.8)&(aod<=1)]=6;out[valid&(aod>1)]=7
    return out


def select_samples(frame,exclusions,land,seed,design,phase_eligible=True):
    ordered=frame.sort_values(['orbit_token','flat_grid_index']).reset_index(drop=True).copy()
    ordered['_row']=np.arange(len(ordered));ids=ordered.flat_grid_index.to_numpy()
    ordered['aod_stratum']=strata(ordered.maiac_aod.to_numpy(),land[ids])
    minimums=design['minimum_native_pixels'];spec=design['enriched_sampling'];cols=[]
    if phase_eligible:
        selected,natural=reservoirs(ordered,exclusions,seed,design['natural_reservoir_cap'],minimums)
        keep=np.zeros(len(ordered),bool);keep[selected['_row'].to_numpy()]=True
        for name in natural:
            col='rank_'+name;cols.append(col);ordered[col]=np.uint16(0)
            ordered.loc[selected['_row'].to_numpy(),col]=selected[col].to_numpy()
    else:
        natural={};keep=np.zeros(len(ordered),bool)
        for pool in exclusions:
            for minimum in minimums:
                name=f'{pool}_n{minimum}';natural[name]={'N':0,'n':0,'inclusion_probability':None,'inverse_probability_weight':None,'phase_purged':True}
                col='rank_'+name;cols.append(col);ordered[col]=np.uint16(0)
    permutation=np.random.default_rng(seed_for(seed,'enriched')).permutation(len(ordered))
    enriched={}
    for pool,excluded in exclusions.items():
        for minimum in minimums:
            name=f'{pool}_n{minimum}';rank=np.zeros(len(ordered),dtype='u2')
            eligible=(ordered.aod_stratum.to_numpy()>=0)&~excluded[ids]&(ordered.observed_native_pixels.to_numpy()>=minimum)&phase_eligible
            counts=np.bincount(ordered.aod_stratum.to_numpy()[eligible],minlength=8)
            for h in range(8):
                use=eligible&(ordered.aod_stratum.to_numpy()==h)
                chosen=permutation[use[permutation]][:spec['stratum_reservoir_cap']]
                rank[chosen]=np.arange(1,len(chosen)+1,dtype='u2');keep[chosen]=True
            col='rank_enriched_'+name;cols.append(col);ordered[col]=rank
            enriched[name]={'N_h':counts.tolist(),'stored_n_h':np.minimum(counts,spec['stratum_reservoir_cap']).tolist(),
                'stage_n_h':{stage:quotas(counts,spec['relative_quota_weights'],b).tolist() for stage,b in spec['stage_budgets'].items()},
                'phase_purged':not phase_eligible}
    weather_pool=np.flatnonzero(~exclusions['primary'][ids]);weather_seed=seed_for(seed,'weather')
    weather=np.random.default_rng(weather_seed).permutation(weather_pool)[:design['weather_sampling']['max_rows_per_day']]
    ordered['weather_sample']=False;ordered.loc[weather,'weather_sample']=True
    ordered['training_sample']=keep;keep[weather]=True
    n=len(weather);N=len(weather_pool)
    info={'natural':natural,'enriched':enriched,'weather':{'N':N,'n':n,'seed':weather_seed,'inclusion_probability':n/N if N else None,'inverse_probability_weight':N/n if n else None}}
    return ordered.loc[keep].drop(columns='_row').reset_index(drop=True),info
