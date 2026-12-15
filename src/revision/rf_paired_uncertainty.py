"""Paired date/block uncertainty on a fixed, common masked-MAIAC calendar."""
from __future__ import annotations
from itertools import combinations
import numpy as np
import pandas as pd

POOLS = ('primary', 'west', 'central', 'east')
META = ['cohort','architecture','sampling_arm','setting','training_cap','training_minimum_native','seed']


def group_id(row):
    return '::'.join(str(row[k]) for k in META)


def result_id(row):
    return group_id(row)+'::'+row['pool']


def validate_calendar(dates, block_days=28):
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    if (len(idx) < max(2, block_days) or idx.hasnans or idx.has_duplicates or not idx.is_monotonic_increasing
            or not (idx == idx.normalize()).all() or not (np.diff(idx.asi8) == 86400*10**9).all()):
        raise ValueError('Complete sorted unique consecutive UTC dates required')
    return idx


def draw_indices(dates, method, repetitions=5000, seed=20261206, block_days=28):
    validate_calendar(dates, block_days)
    if repetitions < 2 or block_days < 1: raise ValueError('Invalid resampling budget')
    n = len(dates); rng = np.random.default_rng(seed)
    if method == 'utc_date':
        indices = rng.integers(n, size=(repetitions,n))
        starts = np.empty((repetitions,0),dtype='i4')
    elif method == 'moving_block_28_days':
        starts = rng.integers(n-block_days+1, size=(repetitions,(n+block_days-1)//block_days))
        indices = (starts[:,:,None]+np.arange(block_days)).reshape(repetitions,-1)[:,:n]
    else: raise ValueError('Unknown registered resampling method')
    return indices.astype('i4'), starts.astype('i4')


def bootstrap_risks(risks, indices, batch=128):
    x = np.asarray(risks,dtype='f8'); indices = np.asarray(indices)
    if (x.ndim != 2 or x.shape[0] < 2 or not x.shape[1] or not np.isfinite(x).all() or (x<0).any()
            or indices.ndim != 2 or indices.shape[1] != x.shape[0] or len(indices)<2
            or not np.issubdtype(indices.dtype,np.integer) or (indices<0).any() or (indices>=len(x)).any() or batch<1):
        raise ValueError('Invalid risk matrix or paired draws')
    samples = np.empty((len(indices),x.shape[1]),dtype='f8')
    # Counts retain draw multiplicity and keep the memory independent of model count.
    for start in range(0,len(indices),batch):
        part = indices[start:start+batch]
        counts = np.stack([np.bincount(row,minlength=len(x)) for row in part]).astype('f8')
        samples[start:start+len(part)] = np.sqrt((counts@x)/len(x))
    return np.sqrt(x.mean(axis=0)), samples


def append_four_contexts(risks, catalogue):
    if risks.columns.has_duplicates or catalogue.result_id.duplicated().any() or set(risks) != set(catalogue.result_id):
        raise ValueError('Risk/catalogue identities differ')
    records = catalogue.to_dict('records'); output = risks.copy()
    for _, group in catalogue.groupby(META,sort=True,dropna=False):
        pools = set(group.pool)
        if len(group) != len(pools) or not pools <= set(POOLS): raise ValueError('Invalid pool coverage')
        if pools != set(POOLS):
            if pools != {'primary'} or group.cohort.iloc[0] != 'learning_curve':
                raise ValueError('Incomplete four-context candidate')
            continue
        row = {k:group.iloc[0][k] for k in META}; row['pool']='four_contexts'; row['result_id']=result_id(row)
        row['source_kind']='derived_equal_four_contexts'; row['member_ids']=group.sort_values('pool').result_id.tolist()
        output[row['result_id']] = output[row['member_ids']].mean(axis=1)
        records.append(row)
    meta = pd.DataFrame(records).sort_values('result_id').reset_index(drop=True)
    return output[meta.result_id], meta


def comparison_catalogue(meta):
    if meta.result_id.duplicated().any(): raise ValueError('Duplicate result identity')
    lookup = {r['result_id']:r for r in meta.to_dict('records')}; rows=[]; seen=set()
    def add(candidate, reference, family):
        c=lookup[candidate]; r=lookup[reference]
        if c['pool'] != r['pool'] or candidate==reference: raise ValueError('Unpaired comparison')
        key=(family,candidate,reference)
        if key in seen: raise ValueError('Duplicate declared comparison')
        seen.add(key); rows.append({'candidate':candidate,'reference':reference,'pool':c['pool'],'family':family,
            'candidate_cohort':c['cohort'],'reference_cohort':r['cohort']})
    for (cohort,pool), group in meta.groupby(['cohort','pool'],sort=True):
        for reference,candidate in combinations(sorted(group.result_id),2):
            add(candidate,reference,'within_cohort_all_pairs')
    for row in meta[meta.cohort.ne('baseline')].to_dict('records'):
        for ref in meta[(meta.cohort=='baseline') & (meta.pool==row['pool'])].result_id:
            add(row['result_id'],ref,'versus_baseline')
    def matching(row,cohort,seed=42):
        candidates=meta[(meta.cohort==cohort)&(meta.pool==row['pool'])&(meta.architecture==row['architecture'])
            &(meta.sampling_arm==row['sampling_arm'])&(meta.setting==row['setting'])&(meta.seed==seed)]
        if len(candidates)!=1: raise ValueError('Matched reference missing or ambiguous')
        return candidates.result_id.iloc[0]
    for row in meta.to_dict('records'):
        if row['cohort']=='refinement': add(row['result_id'],matching(row,'stage_b'),'training_1024_minus_256')
        elif row['cohort']=='seed_confirmation': add(row['result_id'],matching(row,'refinement'),'new_seed_minus_42')
        elif row['cohort']=='learning_curve':
            for source,cap in [('stage_b',256),('refinement',1024)]:
                add(row['result_id'],matching(row,source),'training_2048_minus_'+str(cap))
        elif row['cohort']=='min_native': add(row['result_id'],matching(row,'refinement'),'native_5_minus_1')
    result=pd.DataFrame(rows).sort_values(['family','pool','candidate','reference']).reset_index(drop=True)
    result.insert(0,'contrast_id',['contrast_'+str(i).zfill(5) for i in range(len(result))])
    return result


def interval_tables(point, samples, meta, contrasts, method):
    point=np.asarray(point,dtype='f8'); samples=np.asarray(samples,dtype='f8')
    if point.shape!=(len(meta),) or samples.ndim!=2 or samples.shape[1]!=len(meta) or len(samples)<2:
        raise ValueError('RMSE/catalogue shape differs')
    if not np.isfinite(point).all() or not np.isfinite(samples).all() or (point<0).any() or (samples<0).any():
        raise ValueError('Invalid RMSE distribution')
    q=np.quantile(samples,[.025,.975],axis=0,method='linear')
    table=meta.drop(columns=['member_ids'],errors='ignore').copy()
    table['method']=method; table['point_rmse']=point; table['bootstrap_mean_rmse']=samples.mean(axis=0)
    table['ci95_lower']=q[0]; table['ci95_upper']=q[1]; table['repetitions']=len(samples)
    table['multiplicity_adjusted']=False; table['exploratory_tuning']=True
    positions={key:i for i,key in enumerate(meta.result_id)}; pairs=[]
    for row in contrasts.to_dict('records'):
        c=positions[row['candidate']]; r=positions[row['reference']]; diff=samples[:,c]-samples[:,r]
        lo,hi=np.quantile(diff,[.025,.975],method='linear'); delta=float(point[c]-point[r])
        pairs.append({**row,'method':method,'candidate_point_rmse':float(point[c]),'reference_point_rmse':float(point[r]),
            'point_difference':delta,'bootstrap_mean_difference':float(diff.mean()),'ci95_lower':float(lo),'ci95_upper':float(hi),
            'ci_excludes_zero':bool(lo>0 or hi<0),'repetitions':len(samples),'multiplicity_adjusted':False,
            'exploratory_tuning':True,'production_selection':False})
    return table,pd.DataFrame(pairs)
