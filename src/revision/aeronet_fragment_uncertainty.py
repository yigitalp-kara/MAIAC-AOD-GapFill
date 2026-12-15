"""Paired uncertainty for fixed AERONET cohorts with possibly empty dates."""
import numpy as np
import pandas as pd
from .rf_paired_uncertainty import draw_indices


def counts_for_draws(dates, method, repetitions, seed, block_days):
    indices, starts = draw_indices(dates, method, repetitions, seed, block_days)
    counts = np.stack([np.bincount(i, minlength=len(dates)) for i in indices]).astype('f8')
    return indices, starts, counts


def resample(numerators, denominator, counts):
    x=np.asarray(numerators,'f8');den=np.asarray(denominator,'f8');c=np.asarray(counts,'f8')
    if x.ndim!=2 or den.shape!=(len(x),) or c.ndim!=2 or c.shape[1]!=len(x):raise ValueError('Risk/denominator/draw shape mismatch')
    if not np.isfinite(x).all() or not np.isfinite(den).all() or not np.isfinite(c).all() or (x<0).any() or (den<0).any() or (c<0).any() or ((den==0)&(x!=0).any(axis=1)).any():raise ValueError('Invalid risks or empty-day sums')
    point=np.sqrt(x.sum(axis=0)/den.sum()) if den.sum()>0 else np.full(x.shape[1],np.nan)
    d=c@den;valid=d>0
    sample=np.full((len(c),x.shape[1]),np.nan)
    if valid.any():sample[valid]=np.sqrt((c[valid]@x)/d[valid,None])
    return point,sample,valid


def pairs(recipes, meta, raw):
    ids=meta.candidate_id.tolist();seen={}
    def add(c,r,f):
        if c==r:return
        if c not in ids or r not in ids:raise ValueError('Contrast references missing: '+c+' '+r)
        seen.setdefault((c,r),set()).add(f)
    def fid(r):return 'fusion::'+r['recipe']
    keys=('base','branch','gate','L','aspect','taper_end','density_constant')
    index={tuple(r[k] for k in keys):r for r in recipes}
    def match(r,**kw):
        m={**r,**kw};return fid(index[tuple(m[k] for k in keys)])
    for c in ids:
        if c!='raw_maiac':add(c,'cams','versus_cams')
        if raw:add(c,'raw_maiac','versus_raw_common')
    for r in recipes:
        c=fid(r)
        if r['base'] is not None and r['branch']!='background':
            add(c,match(r,branch='background',gate=None,L=None,aspect=None,taper_end=None,density_constant=None),'versus_own_rf')
        if r['branch']=='gate_fusion':
            add(c,match(r,branch='gate',L=None,aspect=None,taper_end=None,density_constant=None),'fusion_added_to_gate')
            add(c,match(r,branch='fusion',gate=None),'gate_added_to_fusion')
    for r in meta[meta.kind.eq('forest')].itertuples():
        if r.training_minimum_native==5:add(r.candidate_id,'rf::n1::'+r.architecture+'::'+r.sampling_arm,'native_training_5_minus_1')
        if r.sampling_arm!='natural':add(r.candidate_id,'rf::n'+str(int(r.training_minimum_native))+'::'+r.architecture+'::natural','sampling_minus_natural')
    return pd.DataFrame([dict(candidate=c,reference=r,family=';'.join(sorted(f))) for (c,r),f in sorted(seen.items())])


def intervals(point,samples,valid,ids,contrasts,dates,minimum_dates=30,valid_fraction=.95):
    """Missing intervals stay explicit for sparse or empty conditional cohorts."""
    n=int(valid.sum());adequate=dates>=minimum_dates and n>=valid_fraction*len(valid)
    m=pd.DataFrame(dict(candidate_id=ids,point_rmse=point));m['represented_dates']=dates;m['valid_draws']=n;m['empty_draws']=len(valid)-n;m['interval_available']=adequate
    if adequate:
        q=np.quantile(samples[valid],[.025,.975],axis=0);m['ci95_lower']=q[0];m['ci95_upper']=q[1]
    else:m['ci95_lower']=np.nan;m['ci95_upper']=np.nan
    cf=contrasts.copy();ix={k:i for i,k in enumerate(ids)};a=cf.candidate.map(ix).to_numpy(int);b=cf.reference.map(ix).to_numpy(int)
    cf['candidate_point_rmse']=point[a];cf['reference_point_rmse']=point[b];cf['point_difference']=point[a]-point[b]
    cf['represented_dates']=dates;cf['valid_draws']=n;cf['empty_draws']=len(valid)-n;cf['interval_available']=adequate
    lo=np.full(len(cf),np.nan);hi=lo.copy();upper=lo.copy()
    if adequate:
        x=samples[valid]
        for j in range(0,len(cf),128):
            sl=slice(j,j+128);q=np.quantile(x[:,a[sl]]-x[:,b[sl]],[.025,.975,.95],axis=0);lo[sl],hi[sl],upper[sl]=q
    cf['ci95_lower']=lo;cf['ci95_upper']=hi;cf['one_sided_95_upper']=upper
    return m,cf
