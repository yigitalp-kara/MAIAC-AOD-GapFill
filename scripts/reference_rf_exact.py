#!/usr/bin/env python3
"""One-day illustrative frozen RF extrapolation on no-geometry cells. No refit or product change."""
from pathlib import Path
import argparse,sys,json
import numpy as np,pandas as pd
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1];sys.path[:0]=[str(P),str(P/'scripts')]
from src.revision.subdaily import SubdailyReader,load_sources,VARIABLES,INTERVAL
from src.features.feature_engineering import build_feature_dict
from src.revision.build_daily_features import LAT,LON,SHAPE,sha256_file,atomic_json
from run_calibration_evaluation import ACQ,AC,fore
from controlled_cost_worker import model_loader
from global_land_mask import globe
INDEX=P/'data/subdaily_predictors/header_index_v1'
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def features_at_ref(day,reader,lats,lons,utcs):
    # Build the exact scalar timestamp supports once per unique longitude
    # rather than recomputing approximate float hours. This eliminates harmless
    # sub-microsecond rounding disagreement with SubdailyReader.sample.
    from src.revision.subdaily import temporal_support
    clocks,inv=np.unique(np.asarray(utcs,dtype='f8'),return_inverse=True)
    stamps=[pd.Timestamp(day,tz='UTC')+pd.Timedelta(hours=float(t)) for t in clocks]
    raw={k:{} for k in VARIABLES}
    for ds,ps in VARIABLES.items():
        spacing=3 if ds=='cams' else 1
        plans={}
        for interval in set(param in INTERVAL for param in ps):
            supports={}
            for i,stamp in enumerate(stamps):
                for t,w in temporal_support(stamp,spacing,interval=interval):
                    req(t.strftime('%Y-%m-%d')==day,'Unexpected cross-day fallback reference')
                    supports.setdefault(t,np.zeros(len(clocks),'f8'))[i]=w
            plans[interval]=[(t,w[inv]) for t,w in sorted(supports.items())]
        for param,name in ps.items():
            v=np.zeros(len(lats),float)
            for t,w in plans[param in INTERVAL]:
                m=w>0
                if not m.any():continue
                field,_=reader.field(ds,param,t)
                v[m]+=w[m]*field(np.column_stack((lats[m],lons[m])))
            req(np.isfinite(v).all(),'Nonfinite '+name);raw[ds][name]=v
    checked=0
    for i in np.unique(np.linspace(0,len(lats)-1,min(4,len(lats)),dtype=int)):
        t=stamps[inv[i]];r,_=reader.raw_features(t,np.array([lats[i]]),np.array([lons[i]]))
        for ds,ps in VARIABLES.items():
            for name in ps.values():
                np.testing.assert_allclose(raw[ds][name][i],r[ds][name][0],rtol=2e-9,atol=1e-12);checked+=1
    f=build_feature_dict(raw['cams'],raw['era5'],lats,lons,globe.is_land(lats,lons).astype('u1'),pd.Timestamp(day).dayofyear)
    return pd.DataFrame({k:np.asarray(v,'f4') for k,v in f.items()}),checked
