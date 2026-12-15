"""Complete-reference overpass-day composition, separate from fragment errors."""
import numpy as np
import pandas as pd
from .aeronet_fragment_scores import STRATA
TASKS=('product_all','product_any_gap','product_all_gap','masked_all','masked_complete_raw')
GROUPS=STRATA[:9]
EXTRA=('cams_unblended','cams_development_bias_unblended')

def compose(daily,refs,available,masked,cams,bias,minimum):
    if daily.location_id.duplicated().any() or refs.reference_row.duplicated().any() or not refs.location_id.isin(daily.location_id).all():raise ValueError('Daily identity mismatch')
    n=len(daily);m=len(refs);available=np.asarray(available,float);masked=np.asarray(masked,float);cams=np.asarray(cams,float);bias=np.asarray(bias,float)
    if available.shape!=masked.shape or available.ndim!=2 or available.shape[1]!=m or cams.shape!=(m,) or bias.shape!=(m,):raise ValueError('Prediction shapes differ')
    if not all(np.isfinite(x).all() for x in [available,masked,cams,bias]):raise ValueError('Missing candidate fragment')
    idx=pd.Index(daily.location_id).get_indexer(refs.location_id);g=refs.geometry_native_pixels.to_numpy(float)
    raw=refs.maiac_aod.to_numpy(float);observed=refs.observed_native_pixels.to_numpy()>=minimum
    if (g<=0).any() or not np.isfinite(raw[observed]).all():raise ValueError('Invalid required fragment')
    W=np.zeros((m,n));W[np.arange(m),idx]=refs.weight_geometry.to_numpy(float)
    counts=np.bincount(idx,minlength=n);geometry=np.bincount(idx,weights=g,minlength=n)
    np.testing.assert_array_equal(counts,daily.geometry_fragments);np.testing.assert_array_equal(geometry,daily.geometry_native_pixels)
    np.testing.assert_allclose(W.sum(axis=0),(counts>0).astype(float),rtol=1e-13,atol=1e-13)
    np.testing.assert_allclose(refs.weight_geometry,g/geometry[idx],rtol=1e-13,atol=1e-13)
    missing=np.bincount(idx,weights=(~observed).astype(float),minlength=n).astype(int)
    np.testing.assert_array_equal(missing,daily['actual_gap_n'+str(minimum)+'_fragments'])
    complete=(counts>0)&(missing==0);np.testing.assert_array_equal(complete,daily['raw_maiac_complete_n'+str(minimum)])
    ref_values=refs.aeronet_aod550.to_numpy(float);ref_complete=refs.reference_complete.to_numpy(bool)&np.isfinite(ref_values)
    expected_ref=(counts>0)&(np.bincount(idx,weights=ref_complete.astype(float),minlength=n)==counts)
    np.testing.assert_array_equal(expected_ref,daily.reference_complete)
    y=np.where(ref_complete,ref_values,0.)@W;y[~expected_ref]=np.nan
    np.testing.assert_allclose(y,daily.aeronet_aod550_geometry,rtol=1e-12,atol=1e-13,equal_nan=True)
    eligible=expected_ref&daily.source_complete.to_numpy(bool);np.testing.assert_array_equal(eligible,daily.primary_reference_eligible)
    product=np.vstack([np.where(observed[None,:],raw[None,:],available),cams,bias])@W
    forced=np.vstack([masked,cams,bias])@W
    r=np.where(observed,raw,0.)@W;r[~complete]=np.nan
    for x in [product,forced]:x[:,counts==0]=np.nan
    # Raw preserved for every ordinary candidate on wholly observed days.
    np.testing.assert_allclose(product[:-2,complete],np.broadcast_to(r[complete],product[:-2,complete].shape),rtol=1e-13,atol=1e-13)
    return product,forced,r,y,eligible,missing,counts

def masks(y,eligible,missing,counts):
    y=np.asarray(y,float);edges=np.searchsorted([.2,.5,.8,1.,1.5],y,side='left');groups=np.array([np.ones(len(y),bool),*[edges==i for i in range(6)],y>.8,y>1.5]);base=[eligible,eligible&(missing>0),eligible&(missing==counts),eligible,eligible&(missing==0)]
    return np.asarray([groups&k for k in base])

def weights(daily,selected):
    w=np.zeros(selected.shape);records=[]
    for j,sel in enumerate(selected):
        names,inv,cnt=np.unique(daily.site.to_numpy()[sel],return_inverse=True,return_counts=True)
        if len(names):w[j,sel]=1/(len(names)*cnt[inv])
        records.append(dict(stratum=GROUPS[j],fragments=int(sel.sum()),sites=names.tolist(),locations=sorted(set(daily.location_id[sel])),clusters=sorted(set(daily.component[sel]))))
    np.testing.assert_allclose(w.sum(axis=1),selected.any(axis=1),rtol=1e-13,atol=1e-13)
    return w,pd.DataFrame(records)
