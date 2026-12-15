"""Own-token CAMS innovations; complete source rows, no mask scoring."""
import numpy as np
import pandas as pd
from .native_collocation import parse_orbit_timestamps


def aligned_innovations(frame,reader,lat,lon,day):
    if not 2017<=int(day[:4])<=2019:raise ValueError('Only tuning years allowed')
    if frame.duplicated(['orbit_token','flat_grid_index']).any():raise ValueError('Duplicate support identity')
    ids=frame.flat_grid_index.to_numpy(dtype=int)
    if (ids<0).any() or (ids>=len(lat)*len(lon)).any():raise ValueError('Invalid grid')
    if (frame.observed_native_pixels<=0).any() or (frame.observed_native_pixels>frame.geometry_native_pixels).any() or not np.isfinite(frame.maiac_aod).all():raise ValueError('Invalid original support')
    cams=np.full(len(frame),np.nan,dtype='f4');provenance={}
    for token,positions in frame.groupby('orbit_token',sort=True).indices.items():
        stamp,_,_=parse_orbit_timestamps(token,1)[0]
        if stamp.strftime('%Y-%m-%d')!=day:raise ValueError('Cross-date support')
        ix=ids[positions];values,provenance[token]=reader.sample('cams',210207,stamp,lat[ix//len(lon)],lon[ix%len(lon)])
        cams[positions]=np.asarray(values,dtype='f4')
    if not np.isfinite(cams).all():raise ValueError('Nonfinite own-time CAMS; no silent support exclusion')
    innovation=frame.maiac_aod.to_numpy(dtype='f8')-cams.astype('f8')
    return pd.DataFrame({'source_row':np.arange(len(frame),dtype='u4'),'cams_aod550':cams,'innovation':innovation}),provenance


def audit_innovations(frame,data,provenance,reader,lat,lon,features):
    if len(frame)!=len(data) or not np.array_equal(data.source_row,np.arange(len(frame))):raise ValueError('Source row identity differs')
    np.testing.assert_array_equal(data.innovation,frame.maiac_aod.to_numpy(dtype='f8')-data.cams_aod550.to_numpy(dtype='f8'))
    comparisons=0
    for pos in np.unique(np.linspace(0,len(frame)-1,min(16,len(frame)),dtype=int)):
        row=frame.iloc[pos];stamp=pd.to_datetime(row.orbit_token[:-1],format='%Y%j%H%M',utc=True)
        minute=stamp.hour*60+stamp.minute;floor=stamp.normalize()+pd.Timedelta(minutes=(minute//180)*180);fraction=(minute%180)/180
        supports=[(floor,1.)] if fraction==0 else [(floor,1-fraction),(floor+pd.Timedelta(hours=3),fraction)]
        recorded=[(pd.Timestamp(a['valid_time']),a['weight']) for a in provenance[row.orbit_token]]
        if supports!=recorded:raise ValueError('Own-token clock brackets differ')
        la=lat[int(row.flat_grid_index)//len(lon)];lo=lon[int(row.flat_grid_index)%len(lon)];total=0.
        for when,weight in supports:
            field,_=reader.field('cams',210207,when);ys,xs=field.grid
            iy=np.clip(np.searchsorted(ys,la,side='right')-1,0,len(ys)-2);ix=np.clip(np.searchsorted(xs,lo,side='right')-1,0,len(xs)-2)
            fy=(la-ys[iy])/(ys[iy+1]-ys[iy]);fx=(lo-xs[ix])/(xs[ix+1]-xs[ix]);z=field.values
            total+=weight*((1-fy)*((1-fx)*z[iy,ix]+fx*z[iy,ix+1])+fy*((1-fx)*z[iy+1,ix]+fx*z[iy+1,ix+1]))
        np.testing.assert_allclose(data.cams_aod550.iloc[pos],np.float32(total),rtol=3e-7,atol=1e-8);comparisons+=1
    # Sampled evaluation targets are reused only for identity and predictor checks.
    # No fusion predictions, errors or scientific performance are computed here.
    ids=frame[['orbit_token','flat_grid_index']].copy();ids['cams_aod550']=data.cams_aod550.to_numpy()
    common=features[['orbit_token','flat_grid_index','cams_aod550']].merge(ids,on=['orbit_token','flat_grid_index'],validate='one_to_one',suffixes=('_target','_support'))
    if len(common)!=len(features):raise ValueError('Sampled target missing from source support cache')
    np.testing.assert_array_equal(common.cams_aod550_target.to_numpy(dtype='f4'),common.cams_aod550_support.to_numpy(dtype='f4'))
    return {'independent_clock_bilinear_checks':comparisons,'all_sampled_target_cams_matches':len(common),'source_rows':len(frame)}
