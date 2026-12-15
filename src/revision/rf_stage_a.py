"""Registered natural-sample RF setting comparison on independent tuning dates."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from .balanced_statistics import balanced_date_mse

POOLS=('primary','west','central','east')
ANCHORS=('direct_derived_with_coordinates','residual_derived_without_coordinates')


def training_block(source,sampling,pool,allowed,features,day,cap=256):
    if not 2003<=int(day[:4])<=2016:
        raise ValueError('Training year forbidden')
    rank='rank_'+pool+'_n1';meta=sampling['natural'][pool+'_n1']
    chosen=source[source[rank].between(1,cap)].sort_values(rank).copy()
    n=min(cap,int(meta['N']))
    if len(chosen)!=n or not np.array_equal(chosen[rank],np.arange(1,n+1)):
        raise ValueError('Natural sample rank/population differs')
    ids=chosen.flat_grid_index.to_numpy(dtype=int)
    if n and (not allowed[ids].all() or not chosen.training_sample.astype(bool).all()
              or not chosen.training_eligible.astype(bool).all()
              or not chosen.date.eq(day).all() or (chosen.observed_native_pixels<1).any()):
        raise ValueError('Training geographic/date/native exclusion failed')
    if chosen.duplicated(['orbit_token','flat_grid_index']).any():
        raise ValueError('Duplicate training target')
    if not np.isfinite(chosen[features+['maiac_aod']].to_numpy()).all():
        raise ValueError('Nonfinite training data')
    columns=list(dict.fromkeys(['date','orbit_token','flat_grid_index','maiac_aod','overpass_utc_ns','observed_native_pixels']+features))
    block=chosen[columns].reset_index(drop=True)
    block['weight']=np.full(n,1/n if n else 0.,dtype='f8')
    if n and not np.isclose(block.weight.sum(),1.,atol=1e-14):raise ValueError('Training date weight differs')
    return block,{'date':day,'pool':pool,'N':int(meta['N']),'n':n,'date_weight':1. if n else 0.}


def evaluation_block(features,members,populations,cases,distances,pool,target_allowed,day,cap=256):
    if not 2017<=int(day[:4])<=2019:raise ValueError('Evaluation year forbidden')
    if len(members)!=len(distances) or not np.array_equal(distances.membership_row,np.arange(len(members))):
        raise ValueError('Membership distance identity differs')
    selected=members[(members.pool==pool)&(members.minimum_native==1)&(members.sample_rank<=cap)].copy()
    pop=populations[(populations.pool==pool)&(populations.minimum_native==1)].copy()
    case=pop[['case_id','N','n_256','ipw_256']].merge(cases[['case_id','arm']],on='case_id',validate='one_to_one')
    if len(case)!=len(cases):raise ValueError('Missing empty/nonempty cases')
    case=case.sort_values('case_id').reset_index(drop=True)
    case['date']=day;case['pool']=pool
    counts=selected.groupby('case_id').size().reindex(case.case_id,fill_value=0).to_numpy()
    if not np.array_equal(counts,case.n_256) or not np.array_equal(case.n_256,np.minimum(case.N,cap)):
        raise ValueError('Evaluation sample size differs')
    selected_ids=np.sort(selected.target_id.unique())
    targets=features.set_index('target_id').loc[selected_ids].reset_index()
    ids=targets.flat_grid_index.to_numpy(dtype=int)
    if len(ids) and not target_allowed[ids].all():raise ValueError('Evaluation target outside held-band core')
    if not np.isfinite(targets.maiac_aod).all():raise ValueError('Invalid evaluation target')
    mapping=pd.Series(np.arange(len(targets)),index=targets.target_id)
    cmapping=pd.Series(np.arange(len(case)),index=case.case_id)
    links=pd.DataFrame({'eval_row':selected.target_id.map(mapping).to_numpy(dtype='i8'),
                        'case_row':selected.case_id.map(cmapping).to_numpy(dtype='i8'),
                        'sample_rank':selected.sample_rank.to_numpy(dtype='u2')})
    for w in (0,10,30):
        links[f'distance_km_{w}']=distances.loc[selected.index,f'distance_km_{w}'].to_numpy()
    for c,b in selected.groupby('case_id'):
        if not np.array_equal(np.sort(b.sample_rank),np.arange(1,len(b)+1)):
            raise ValueError('Evaluation prefix differs')
    targets['date']=day
    return targets,links,case


def fit_anchor(X,y,cams,weights,all_features,anchor,setting,defaults,seed,n_jobs):
    if anchor not in ANCHORS:raise ValueError('Unregistered anchor')
    selected=[i for i,f in enumerate(all_features) if anchor==ANCHORS[0] or f not in ('lat','lon')]
    names=[all_features[i] for i in selected]
    X=np.asarray(X,dtype='f4');y=np.asarray(y,dtype='f8');cams=np.asarray(cams,dtype='f8');weights=np.asarray(weights,dtype='f8')
    if X.shape!=(len(y),len(all_features)) or cams.shape!=y.shape or weights.shape!=y.shape:
        raise ValueError('Training array shapes differ')
    if not all(np.isfinite(v).all() for v in (X,y,cams,weights)) or (weights<=0).any():raise ValueError('Invalid training values')
    params={**defaults,**{k:v for k,v in setting.items() if k!='id'},'random_state':seed,'n_jobs':n_jobs}
    model=RandomForestRegressor(**params)
    target=y if anchor==ANCHORS[0] else y-cams
    model.fit(X[:,selected],target,sample_weight=weights)
    return model,selected,names


def predict_anchor(model,X,cams,indices,anchor):
    prediction=model.predict(np.asarray(X,dtype='f4')[:,indices]).astype('f8')
    if anchor==ANCHORS[1]:prediction+=np.asarray(cams,dtype='f8')
    if not np.isfinite(prediction).all():raise ValueError('Nonfinite model prediction')
    return prediction


def case_statistics(y,prediction,links,cases,model):
    y=np.asarray(y,dtype='f8');prediction=np.asarray(prediction,dtype='f8')
    if y.shape!=prediction.shape or not np.isfinite(prediction).all():raise ValueError('Missing/invalid predictions')
    qi=links.eval_row.to_numpy(dtype=int);ci=links.case_row.to_numpy(dtype=int)
    if (qi<0).any() or (qi>=len(y)).any() or (ci<0).any() or (ci>=len(cases)).any():raise ValueError('Invalid evaluation links')
    n=np.bincount(ci,minlength=len(cases))
    if not np.array_equal(n,cases.n_256):raise ValueError('Case sample count differs')
    weight=np.divide(cases.N.to_numpy(float),n,out=np.zeros(len(cases)),where=n>0)
    if not np.allclose(weight[n>0],cases.loc[n>0,'ipw_256']):raise ValueError('IPW arithmetic differs')
    error=prediction[qi]-y[qi];ref=y[qi];est=prediction[qi]
    values={'weighted_sse':error**2,'weighted_error':error,'weighted_absolute_error':np.abs(error),
            'weighted_y':ref,'weighted_pred':est,'weighted_y2':ref**2,'weighted_pred2':est**2,'weighted_y_pred':ref*est}
    result=cases.copy();result['model']=model;result['target_rows']=n;result['finite_predictions']=n
    result['weight_sum']=n*weight
    for k,v in values.items():result[k]=np.bincount(ci,weights=v,minlength=len(cases))*weight
    if not np.isfinite(result[list(values)+['weight_sum']].to_numpy()).all():raise ValueError('Invalid case statistics')
    return result


def score_cases(cases,model):
    risks,coverage,diagnostics=balanced_date_mse(cases,[model])
    return {'balanced_mse':float(risks[model].mean()),'balanced_rmse':float(np.sqrt(risks[model].mean())),**diagnostics},risks,coverage


def select_common_setting(scores,settings,tolerance):
    expected={(a,p) for a in ANCHORS for p in POOLS};rows=[]
    if set(scores.setting)!=set(x['id'] for x in settings):raise ValueError('Incomplete RF settings')
    for setting in settings:
        block=scores[scores.setting==setting['id']]
        if len(block)!=8 or set(zip(block.anchor,block.pool))!=expected or not np.isfinite(block.balanced_mse).all():
            raise ValueError('Incomplete eight-context comparison')
        rows.append({'setting':setting['id'],'mean_eight_context_mse':float(block.balanced_mse.mean())})
    ranking=pd.DataFrame(rows);best=ranking.mean_eight_context_mse.min()
    ties=ranking.loc[np.isclose(ranking.mean_eight_context_mse,best,**tolerance),'setting'].tolist()
    lookup={s['id']:s for s in settings}
    winner=min(ties,key=lambda k:(lookup[k]['n_estimators'],lookup[k]['max_depth'] if lookup[k]['max_depth'] is not None else np.inf,-lookup[k]['min_samples_leaf'],k))
    return winner,ranking.sort_values(['mean_eight_context_mse','setting']).reset_index(drop=True)
