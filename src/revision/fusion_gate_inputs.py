"""Dispersion of fixed forest members, not calibrated predictive uncertainty."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def base_candidates(ranking):
    required={'architecture','sampling_arm','mean_four_context_mse'}
    if not required<=set(ranking) or len(ranking)!=16 or ranking.duplicated(['architecture','sampling_arm']).any():raise ValueError('Complete refinement ranking required')
    if not np.isfinite(ranking.mean_four_context_mse).all() or (ranking.mean_four_context_mse<0).any():raise ValueError('Invalid refinement ranking')
    ordered=ranking.sort_values(['mean_four_context_mse','architecture','sampling_arm'])
    items=[{'architecture':a,'sampling_arm':'natural'} for a in ['residual_derived_with_coordinates','residual_derived_without_coordinates']]
    items+=ordered[['architecture','sampling_arm']].head(2).to_dict('records')
    unique=[]
    for item in items:
        if item not in unique:unique.append(item)
    existing=set(zip(ranking.architecture,ranking.sampling_arm))
    if not all((x['architecture'],x['sampling_arm']) in existing for x in unique):raise ValueError('Required residual anchor absent')
    return unique


def dispersion_chunks(model,X,cams,indices,residual,reference,output,batch=16384,threads=4):
    if threads<1 or batch<1 or len(model.estimators_)<2 or len(X)!=len(cams) or len(X)!=len(reference) or output.shape!=(len(X),):raise ValueError('Invalid forest dispersion inputs')
    maximum=0.;minimum_sd=np.inf;maximum_sd=0.
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for start in range(0,len(X),batch):
            stop=min(start+batch,len(X));features=np.asarray(X[start:stop],dtype='f4')[:,indices]
            if not np.isfinite(features).all():raise ValueError('Nonfinite RF feature')
            mean=np.zeros(stop-start);m2=np.zeros(stop-start)
            # map preserves tree order; online variance avoids an all-row/tree array.
            for count,pred in enumerate(pool.map(lambda tree:tree.predict(features),model.estimators_),1):
                delta=pred-mean;mean+=delta/count;m2+=delta*(pred-mean)
            sd=np.sqrt(np.maximum(m2/len(model.estimators_),0.));prediction=mean+np.asarray(cams[start:stop],dtype='f8') if residual else mean
            if not np.isfinite(sd).all() or not np.allclose(prediction,reference[start:stop],rtol=1e-12,atol=1e-12):raise ValueError('Fixed tree mean differs from cached RF background')
            maximum=max(maximum,float(np.max(np.abs(prediction-reference[start:stop]))));output[start:stop]=sd
            minimum_sd=min(minimum_sd,float(sd.min()));maximum_sd=max(maximum_sd,float(sd.max()))
    return {'rows':len(X),'trees':len(model.estimators_),'max_mean_difference_from_cached':maximum,'minimum_sd':minimum_sd,'maximum_sd':maximum_sd,'ddof':0}
