"""Common-support variogram and axial finite-difference diagnostics."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .temporal_support import unit_xyz
from .build_daily_features import LAT,LON
R=6371.0088
LAG_EDGES=np.array([10.,25.,50.,100.,200.])
GRADIENT_EDGES=np.array([.1,.25,.5,1.,2.,5.,10.,20.,50.,100.])
GROUPS=('lag_le_10','lag_gt_10_le_25','lag_gt_25_le_50','lag_gt_50_le_100','lag_gt_100_le_200','adjacent_east_west','adjacent_north_south','adjacent_axial')
MOMENTS=('semivariance','mean_abs_increment','mean_abs_gradient_per_100km','increment_mse_vs_raw','gradient_mae_vs_raw')


def pairs(targets,links,cases):
    if links.duplicated(['case_row','eval_row']).any() or cases.case_id.duplicated().any():raise ValueError('Repeated target in case')
    qi=links.eval_row.to_numpy(int);ci=links.case_row.to_numpy(int)
    if ((qi<0)|(qi>=len(targets))).any() or ((ci<0)|(ci>=len(cases))).any():raise ValueError('Invalid membership index')
    if not np.array_equal(np.bincount(ci,minlength=len(cases)),cases.n_256):raise ValueError('Original sample count differs')
    q=targets.iloc[qi];ids=q.flat_grid_index.to_numpy(int);tok=q.orbit_token.to_numpy()
    if (ids<0).any() or (ids>=len(LAT)*len(LON)).any():raise ValueError('Grid identity outside domain')
    if not np.isfinite(q.maiac_aod).all():raise ValueError('Missing observed target')
    eligible=cases.arm.isin(['calendar','weather']).to_numpy()&cases.source_complete.to_numpy(bool)
    out=[]
    for j in np.flatnonzero(eligible):
        cpos=np.flatnonzero(ci==j)
        for token in np.unique(tok[cpos]):
            pos=cpos[tok[cpos]==token]
            if len(pos)<2:continue
            if len(np.unique(ids[pos]))!=len(pos):raise ValueError('Duplicate cell within token/case')
            xyz=unit_xyz(LAT[ids[pos]//len(LON)],LON[ids[pos]%len(LON)])
            dd=cKDTree(xyz).query_pairs(np.nextafter(2*np.sin(LAG_EDGES[-1]/(2*R)),np.inf),output_type='ndarray')
            if not len(dd):continue
            a=pos[dd[:,0]];b=pos[dd[:,1]];dist=2*R*np.arcsin(np.clip(np.linalg.norm(xyz[dd[:,0]]-xyz[dd[:,1]],axis=1)/2,0,1));valid=(dist>0)&(dist<=LAG_EDGES[-1]);a,b,dist=a[valid],b[valid],dist[valid]
            ew=(np.abs(ids[a]-ids[b])==1)&(ids[a]//len(LON)==ids[b]//len(LON));ns=np.abs(ids[a]-ids[b])==len(LON)
            if (ew&ns).any():raise ValueError('Ambiguous axis')
            out.append(pd.DataFrame(dict(case_row=j,first=a,second=b,distance_km=dist,lag=np.searchsorted(LAG_EDGES,dist,side='left'),ew=ew,ns=ns)))
    f=pd.concat(out,ignore_index=True) if out else pd.DataFrame({k:pd.Series(dtype=t) for k,t in [('case_row','int64'),('first','int64'),('second','int64'),('distance_km','float64'),('lag','int64'),('ew','bool'),('ns','bool')]})
    return f.sort_values(['case_row','first','second']).reset_index(drop=True)


def pair_weights(f,cases):
    ci=f.case_row.to_numpy(int);n=cases.n_256.to_numpy(float);N=cases.N.to_numpy(float);arm=cases.arm.to_numpy();eligible=cases.arm.isin(['calendar','weather']).to_numpy()&cases.source_complete.to_numpy(bool)
    if (n>N).any() or (n<0).any() or (N<0).any() or not eligible[ci].all():raise ValueError('Invalid pair sample')
    ipw=np.divide(N*(N-1),n*(n-1),out=np.zeros_like(n),where=n>=2)
    if (ipw[ci]<1).any():raise ValueError('Invalid pair inclusion')
    sel=np.array([f.lag.eq(i).to_numpy() for i in range(5)]+[f.ew.to_numpy(bool),f.ns.to_numpy(bool),(f.ew|f.ns).to_numpy(bool)])
    bw=np.zeros(sel.shape);pw=np.zeros(sel.shape);rows=[]
    for j,k in enumerate(sel):
        count=np.bincount(ci[k],minlength=len(cases));present=count>0;arms=[a for a in ['calendar','weather'] if (present&(arm==a)).any()]
        for a in arms:
            use=present&(arm==a);pos=k&use[ci];bw[j,pos]=1/(len(arms)*use.sum()*count[ci[pos]])
        pw[j,k]=ipw[ci[k]]
        rows.append(dict(group=GROUPS[j],sample_pairs=int(k.sum()),represented_cases=int(present.sum()),registered_real_cases=int(eligible.sum()),represented_arms=len(arms),estimated_pair_mass=float(pw[j].sum()),mean_distance_km=float(bw[j]@f.distance_km.to_numpy()) if k.any() else np.nan))
    np.testing.assert_allclose(bw.sum(axis=1),sel.any(axis=1),atol=1e-13,rtol=1e-13)
    return bw,pw,pd.DataFrame(rows)


def statistics(predictions,truth,f,bw,pw):
    """Last candidate is the raw comparator; common exact pairs for every row."""
    y=np.asarray(truth,float);p=np.asarray(predictions,float)
    if p.ndim!=2 or p.shape[1]!=len(y) or not np.isfinite(p).all() or not np.isfinite(y).all():raise ValueError('Missing truth or predictions')
    a=f['first'].to_numpy(int);b=f['second'].to_numpy(int);d=f.distance_km.to_numpy(float)
    if (d<=0).any():raise ValueError('Invalid distance')
    raw=y[b]-y[a];grad=np.abs(raw)*100/d
    vals=np.vstack([p,y]);delta=vals[:,b]-vals[:,a];g=np.abs(delta)*100/d
    shape=(len(vals),len(GROUPS),len(MOMENTS));balanced=np.empty(shape);pooled=np.empty(shape)
    for k,x in enumerate([.5*delta**2,np.abs(delta),g,(delta-raw)**2,np.abs(g-grad)]):balanced[:,:,k]=x@bw.T;pooled[:,:,k]=x@pw.T
    balanced[:,bw.sum(axis=1)==0]=np.nan
    # Distribution only on true axial neighbours, not every broad lag.
    bh=np.zeros((len(vals),3,len(GRADIENT_EDGES)+1));ph=np.zeros_like(bh);use=np.flatnonzero((f.ew|f.ns).to_numpy(bool));gg=g[:,use];wb=bw[5:,use];wp=pw[5:,use]
    code=np.searchsorted(GRADIENT_EDGES,gg,side='left')
    for k in range(len(GRADIENT_EDGES)+1):
        hit=code==k;bh[:,:,k]=hit@wb.T;ph[:,:,k]=hit@wp.T
    bh[:,bw[5:].sum(axis=1)==0]=np.nan
    np.testing.assert_allclose(np.nansum(bh,axis=2),np.broadcast_to((bw[5:].sum(axis=1)>0).astype(float),bh.shape[:2]),atol=1e-12)
    return balanced,pooled,bh,ph
