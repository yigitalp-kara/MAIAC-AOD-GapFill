"""Frozen external-reference fragment estimands and sufficient statistics."""
import numpy as np
import pandas as pd
from .fusion_evaluation import recipe_prediction
from .conditional_diagnostics import MOMENTS, metrics

TASKS = ('actual_gap', 'station_mask_all', 'station_mask_observed')
PERIODS = ('all', '2017', '2018', '2019', 'DJF', 'MAM', 'JJA', 'SON')
STRATA = ('all', 'aod_le_0.2', 'aod_gt_0.2_le_0.5', 'aod_gt_0.5_le_0.8',
    'aod_gt_0.8_le_1', 'aod_gt_1_le_1.5', 'aod_gt_1.5', 'tail_gt_0.8', 'tail_gt_1.5',
    'distance_le_10', 'distance_gt_10_le_50', 'distance_gt_50_le_100',
    'distance_gt_100_le_200', 'distance_gt_200_le_400', 'distance_gt_400_finite',
    'no_support', 'distance_gt_100_finite', 'Terra', 'Aqua')


def forest_id(m):
    return 'rf::n'+str(m['training_minimum_native'])+'::'+m['architecture']+'::'+m['sampling_arm']


def catalogue(recipes, models, pool):
    rows = [dict(candidate_id='fusion::'+r['recipe'],kind='fusion',training_minimum_native=1 if r['base'] else 0,
                 architecture=None,sampling_arm=None,base=r['base'],branch=r['branch'],source_result_id=None) for r in recipes]
    for m in sorted([x for x in models if x['pool']==pool],key=forest_id):
        rows.append(dict(candidate_id=forest_id(m),kind='forest',training_minimum_native=m['training_minimum_native'],
            architecture=m['architecture'],sampling_arm=m['sampling_arm'],base=m['architecture']+'__'+m['sampling_arm'],
            branch='external_reference',source_result_id=m['result_id']))
    for name in ['cams','cams_development_bias']:
        rows.append(dict(candidate_id=name,kind='baseline',training_minimum_native=0,architecture=None,
            sampling_arm=None,base=None,branch='external_reference',source_result_id=pool+'__'+name))
    out=pd.DataFrame(rows)
    if len(recipes)!=900 or len(out)!=920 or out.candidate_id.duplicated().any() or out.kind.value_counts().to_dict()!=dict(fusion=900,forest=18,baseline=2):
        raise ValueError('Complete 920-candidate catalogue required')
    return out


def predict_all(recipes, meta, backgrounds, dispersions, cams, moments, references):
    out=np.empty((len(meta),len(cams)),dtype='f8')
    for i,r in enumerate(recipes):out[i]=recipe_prediction(r,backgrounds,dispersions,cams,moments)[0]
    for i in range(len(recipes),len(meta)):out[i]=references[meta.iloc[i].candidate_id]
    if not np.isfinite(out).all():raise ValueError('Every candidate must predict every query')
    return out


def selections(refs, minimum, task, nearest):
    if minimum not in (1,5) or task not in TASKS:raise ValueError('Unknown evaluation population')
    y=refs.aeronet_aod550.to_numpy(float);near=np.asarray(nearest,float)
    if near.shape!=(len(refs),) or np.isnan(near).any() or (near<0).any():raise ValueError('Invalid support distance')
    complete=refs.reference_complete.to_numpy(bool)
    if (~np.isfinite(y[complete])).any():raise ValueError('Complete reference must be finite')
    eligible=refs.source_complete.to_numpy(bool)&complete&np.isfinite(y)
    if not np.array_equal(refs.primary_reference_eligible,eligible):raise ValueError('Reference eligibility changed')
    observed=refs.observed_native_pixels.to_numpy()>=minimum
    if task=='actual_gap':eligible &= ~observed
    if task=='station_mask_observed':eligible &= observed
    ab=np.searchsorted([.2,.5,.8,1.,1.5],y,side='left')
    db=np.searchsorted([10.,50.,100.,200.,400.],near,side='left');db[np.isinf(near)]=6
    groups=[np.ones(len(refs),bool)]+[ab==i for i in range(6)]+[y>.8,y>1.5]
    groups += [db==i for i in range(7)]+[(near>100)&np.isfinite(near)]
    groups += [refs.platform.eq('Terra').to_numpy(),refs.platform.eq('Aqua').to_numpy()]
    if len(groups)!=len(STRATA):raise ValueError('Incomplete strata')
    return np.asarray(groups)&eligible[None,:]


def weights(refs, selected):
    selected=np.asarray(selected,bool)
    if selected.shape!=(len(STRATA),len(refs)):raise ValueError('Wrong selection shape')
    w=np.zeros(selected.shape,float);records=[]
    sites=refs.site.to_numpy();locations=refs.location_id.to_numpy();clusters=refs.component.to_numpy()
    for g,keep in enumerate(selected):
        names,inv,counts=np.unique(sites[keep],return_inverse=True,return_counts=True)
        if len(names):w[g,keep]=1/(len(names)*counts[inv])
        records.append(dict(stratum=STRATA[g],fragments=int(keep.sum()),sites=names.tolist(),
            locations=sorted(set(locations[keep])),clusters=sorted(set(clusters[keep])),
            station_count=len(names),location_count=len(set(locations[keep])),cluster_count=len(set(clusters[keep]))))
    if not np.allclose(w.sum(axis=1),selected.any(axis=1),atol=1e-14,rtol=1e-14):raise ValueError('Weights do not normalize')
    return w,pd.DataFrame(records)


def statistics(y,predictions,w,selected):
    y=np.asarray(y,float);pred=np.asarray(predictions,float);w=np.asarray(w,float);selected=np.asarray(selected,bool)
    if pred.ndim!=2 or pred.shape[1]!=len(y) or w.shape!=selected.shape or w.shape[1]!=len(y):raise ValueError('Statistic dimensions differ')
    used=selected.any(axis=0)
    if not np.isfinite(y[used]).all() or not np.isfinite(pred[:,used]).all():raise ValueError('Missing selected truth/prediction')
    if not np.isfinite(w).all() or (w<0).any() or (w[~selected]!=0).any():raise ValueError('Invalid weights')
    yy=np.where(np.isfinite(y),y,0.);pp=np.where(np.isfinite(pred),pred,0.)
    e=pp-yy;values=[e*e,np.abs(e),e,None,None,pp,pp*pp,pp*yy,(pp<0).astype(float)]
    b=np.empty((len(pred),len(w),len(MOMENTS)));s=np.empty_like(b);pool=selected.astype(float)
    for k,a in enumerate(values):
        if a is None:
            a=yy if k==3 else yy*yy;b[:,:,k]=(w@a)[None,:];s[:,:,k]=(pool@a)[None,:]
        else:b[:,:,k]=a@w.T;s[:,:,k]=a@pool.T
    b[:,~selected.any(axis=1),:]=np.nan
    return b,s


def day_periods(day):
    month=int(day[5:7]);season='DJF' if month in (12,1,2) else 'MAM' if month<6 else 'JJA' if month<9 else 'SON'
    return [0,PERIODS.index(day[:4]),PERIODS.index(season)]


def report_rows(meta,period,task,stratum,balanced_sum,pooled_sum,dates,fragments,sites,locations,clusters):
    rows=[]
    for name,num,den in [('equal_date_site_fragment',balanced_sum,dates),('pooled_fragment',pooled_sum,fragments)]:
        avg=num/den if den else np.full_like(num,np.nan)
        vals=metrics(avg)
        f=pd.DataFrame({'candidate_id':meta.candidate_id,'kind':meta.kind,'period':period,'task':task,'stratum':stratum,
            'weighting':name,'dates':dates,'fragments':fragments,'stations':len(sites),'locations':len(locations),
            'station_clusters':len(clusters),'physical_events_assigned':False,
            'missing_candidate_predictions':0,**vals})
        rows.append(f)
    return pd.concat(rows,ignore_index=True)
