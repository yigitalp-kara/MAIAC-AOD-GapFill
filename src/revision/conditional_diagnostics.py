"""Outcome-independent strata and explicit conditional case/arm/date weights."""
import re
import numpy as np
import pandas as pd

MOMENTS = ('mse', 'mae', 'bias', 'mean_y', 'mean_y2', 'mean_pred', 'mean_pred2', 'mean_y_pred', 'negative_prediction_fraction')


def definitions():
    rows = []
    def add(axis, labels, scope='real'):
        rows.extend(dict(stratum=scope+'::'+axis+'::'+label, axis=axis, label=label, scope=scope) for label in labels)
    add('all', ['all'])
    add('aod', ['le_0.2','gt_0.2_le_0.5','gt_0.5_le_0.8','gt_0.8_le_1','gt_1_le_1.5','gt_1.5'])
    add('aod_tail', ['gt_0.8','gt_1.5'])
    add('distance', ['le_10','gt_10_le_50','gt_50_le_100','gt_100_le_200','gt_200_le_400','gt_400','no_support'])
    add('distance_tail', ['gt_100_finite'])
    add('era5_cloud', ['le_0.2','gt_0.2_le_0.8','gt_0.8'])
    add('wind10m', ['lt_5','ge_5_lt_10','ge_10'])
    add('platform', ['Terra','Aqua'])
    add('surface', ['land','water'])
    add('retrieval_fraction', ['le_0.25','gt_0.25_le_0.5','gt_0.5_le_0.75','gt_0.75'])
    add('cloudy_native', ['none','some'])
    add('mask_arm', ['calendar','weather'])
    add('radius_km', ['10','50','100','200','400'], 'circle')
    return pd.DataFrame(rows)


def selections(targets, links, cases):
    qi = links.eval_row.to_numpy(int); ci = links.case_row.to_numpy(int)
    if len(cases) != 31 or cases.case_id.duplicated().any(): raise ValueError('All 31 unique cases required')
    if ((qi<0)|(qi>=len(targets))).any() or ((ci<0)|(ci>=len(cases))).any(): raise ValueError('Invalid membership mapping')
    if not np.array_equal(np.bincount(ci,minlength=len(cases)),cases.n_256): raise ValueError('Original sample counts differ')
    if links.duplicated(['case_row','eval_row']).any(): raise ValueError('Repeated target within case')
    q=targets.iloc[qi]; arm=cases.arm.to_numpy()[ci]; real=np.isin(arm,['calendar','weather'])
    y=q.maiac_aod.to_numpy(float); d=links.distance_km_30.to_numpy(float)
    if not np.isfinite(y).all() or np.isnan(d).any() or (d<0).any(): raise ValueError('Invalid truth or independent support distance')
    geom=q.geometry_native_pixels.to_numpy(float); obs=q.observed_native_pixels.to_numpy(float)
    if (geom<=0).any() or (obs<=0).any() or (obs>geom).any(): raise ValueError('Invalid native coverage')
    cloud=q.era5_tcc.to_numpy(float); wind=q.derived_wind_speed_10m.to_numpy(float)
    if not np.isfinite(cloud).all() or (cloud < -1e-6).any() or (cloud > 1+1e-6).any() or not np.isfinite(wind).all() or (wind<0).any(): raise ValueError('Invalid weather')
    cloud=np.clip(cloud,0,1); land=q.is_land.to_numpy(); platform=q.platform_terra.to_numpy()
    if not np.isin(land,[0,1]).all() or not np.isin(platform,[0,1]).all(): raise ValueError('Invalid land/platform code')
    ab=np.searchsorted([.2,.5,.8,1,1.5],y,side='left')
    db=np.searchsorted([10,50,100,200,400],d,side='left'); db[np.isinf(d)]=6
    cb=np.searchsorted([.2,.8],cloud,side='left'); wb=np.searchsorted([5,10],wind,side='right')
    fb=np.searchsorted([.25,.5,.75],obs/geom,side='left')
    conditions=[np.ones(len(q),bool)]
    conditions += [ab==i for i in range(6)]+[y>.8,y>1.5]+[db==i for i in range(7)]+[(d>100)&np.isfinite(d)]
    conditions += [cb==i for i in range(3)]+[wb==i for i in range(3)]+[platform==1,platform==0,land==1,land==0]
    conditions += [fb==i for i in range(4)]+[q.cloudy_native_pixels.to_numpy()==0,q.cloudy_native_pixels.to_numpy()>0]
    conditions += [arm=='calendar',arm=='weather']
    selected=[x&real for x in conditions]; eligible=[]
    real_cases=np.isin(cases.arm,['calendar','weather'])
    for row in definitions().iloc[:35].itertuples():
        eligible.append((cases.arm.to_numpy()==row.label) if row.axis=='mask_arm' else real_cases)
    for radius in (10,50,100,200,400):
        case_mask=np.array([bool(re.fullmatch(r'circle_\d+_'+str(radius), x)) for x in cases.case_id])
        if case_mask.sum()!=5: raise ValueError('Expected five circle cases per radius')
        selected.append(case_mask[ci]);eligible.append(case_mask)
    if len(selected)!=40: raise ValueError('Incomplete strata')
    return np.asarray(selected),np.asarray(eligible)


def weights(targets, links, cases):
    select,eligible=selections(targets,links,cases);ci=links.case_row.to_numpy(int);qi=links.eval_row.to_numpy(int)
    arms=cases.arm.to_numpy(); n=cases.n_256.to_numpy(float); N=cases.N.to_numpy(float)
    if (N<0).any() or (n<0).any() or (n>N).any() or not np.array_equal(n==0,N==0): raise ValueError('Invalid case populations')
    ipw=np.divide(N,n,out=np.zeros(len(n)),where=n>0)
    bw=np.zeros(select.shape,float);pw=np.zeros(select.shape,float);records=[]
    for g,sel in enumerate(select):
        counts=np.bincount(ci[sel],minlength=len(cases));populated=counts>0
        present=[a for a in sorted(set(arms[eligible[g]])) if (populated & (arms==a)).any()]
        for arm in present:
            used=populated & (arms==arm);denom=len(present)*int(used.sum())
            rows=sel & used[ci];bw[g,rows]=1/(counts[ci[rows]]*denom)
        pw[g,sel]=ipw[ci[sel]]
        records.append(dict(stratum=definitions().iloc[g].stratum, sample_memberships=int(sel.sum()),
            unique_targets=int(np.unique(qi[sel]).size), registered_cases=int(eligible[g].sum()),
            populated_cases=int(populated.sum()), registered_arms=int(len(set(arms[eligible[g]]))),
            populated_arms=len(present), estimated_population_memberships=float(pw[g].sum()),
            balanced_weight_sum=float(bw[g].sum())))
    if not np.allclose(bw.sum(axis=1),select.any(axis=1).astype(float),rtol=1e-14,atol=1e-14): raise ValueError('Conditional weights do not normalize')
    return bw,pw,pd.DataFrame(records)


def moments(truth, predictions, balanced, pooled):
    y=np.asarray(truth,float);p=np.asarray(predictions,float)
    if p.ndim!=2 or p.shape[1]!=len(y) or not np.isfinite(p).all() or not np.isfinite(y).all(): raise ValueError('All models must predict every target')
    e=p-y[None,:];values=[e*e,np.abs(e),e,None,None,p,p*p,p*y[None,:],(p<0).astype(float)]
    b=np.empty((len(p),len(balanced),len(MOMENTS)));s=np.empty_like(b)
    for k,v in enumerate(values):
        if v is None:
            v=y if k==3 else y*y
            b[:,:,k]=(balanced@v)[None,:];s[:,:,k]=(pooled@v)[None,:]
        else:
            b[:,:,k]=v@balanced.T;s[:,:,k]=v@pooled.T
    b[:,balanced.sum(axis=1)==0,:]=np.nan
    return b,s


def metrics(m):
    m=np.asarray(m,float);err,mae,bias,y,y2,p,p2,yp,neg=np.moveaxis(m,-1,0)
    vy=np.maximum(y2-y*y,0);vp=np.maximum(p2-p*p,0)
    valid_y=vy>1e-14;valid=valid_y&(vp>1e-14)
    r=np.divide(yp-y*p,np.sqrt(vy*vp),out=np.full_like(err,np.nan),where=valid)
    return dict(rmse=np.sqrt(np.maximum(err,0)),mae=mae,bias=bias,
        pearson_r=np.clip(r,-1,1),r2=1-np.divide(err,vy,out=np.full_like(err,np.nan),where=valid_y),
        negative_prediction_fraction=neg)
