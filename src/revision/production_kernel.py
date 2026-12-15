"""Exact isotropic fixed-grid implementation for the frozen L20/25 km fusion.
Outside the taper, the reported internal distance is infinity (not a distance
estimate). Only the fusion weight and prediction are used in production.
"""
import numpy as np
from numba import njit
from .fusion_numerics import R, cell_area, normalization

def stencil(lat,lon):
    # The regular grid permits longitude-translation-invariant spherical distances.
    dy=int(np.ceil(60/(R*np.deg2rad(abs(lat[1]-lat[0])))))+1
    dx=int(np.ceil(60/(R*np.deg2rad(abs(lon[1]-lon[0]))*np.cos(np.deg2rad(np.max(np.abs(lat)))))))+2
    rows=[];near=[];weights=[];dist=[];offsets=[]
    for j,y in enumerate(lat):
        a=[];b=[];c=[];d=[];e=[]
        for k in range(max(0,j-dy),min(len(lat),j+dy+1)):
            phi,phik=np.deg2rad([y,lat[k]])
            xs=np.arange(-dx,dx+1)
            h=np.sin((phik-phi)/2)**2+np.cos(phi)*np.cos(phik)*np.sin(np.deg2rad(xs*.05)/2)**2
            dd=2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))
            for q,x in enumerate(xs):
                if dd[q]<=60:
                    a.append(k-j);b.append(int(x));c.append(dd[q]);d.append(np.exp(-.5*(dd[q]/20)**2)*cell_area(lat[k]));e.append(dd[q]<25.)
        rows.append(np.array(a,'i2'));offsets.append(np.array(b,'i2'));dist.append(np.array(c,'f8'));weights.append(np.array(d,'f8'));near.append(np.array(e,bool))
    nmax=max(map(len,rows));n=np.array(list(map(len,rows)),'i4')
    rr=np.zeros((len(lat),nmax),'i2');cc=rr.copy();dd=np.full(rr.shape,np.inf);ww=np.zeros(rr.shape);nn=np.zeros(rr.shape,bool)
    for j,count in enumerate(n):
        rr[j,:count]=rows[j];cc[j,:count]=offsets[j];dd[j,:count]=dist[j];ww[j,:count]=weights[j];nn[j,:count]=near[j]
    return n,rr,cc,dd,ww,nn

@njit(cache=True,nogil=True)
def _moments(q, quality, innov, n, rr,cc,dd,ww,nn, nx, norm):
    near=np.full(len(q),np.inf);density=np.zeros(len(q));result=np.zeros(len(q))
    for i in range(len(q)):
        j=q[i]//nx;x=q[i]%nx;best=np.inf
        for k in range(n[j]):
            if not nn[j,k]:continue
            col=x+cc[j,k]
            if 0<=col<nx and quality[(j+rr[j,k])*nx+col]>0 and dd[j,k]<best:best=dd[j,k]
        if best>=25:continue
        near[i]=best
        den=0.;num=0.
        for k in range(n[j]):
            col=x+cc[j,k]
            if 0<=col<nx:
                ind=(j+rr[j,k])*nx+col
                a=quality[ind]*ww[j,k]
                den+=a;num+=a*innov[ind]
        if den>0:
            density[i]=den/norm;result[i]=num/den
    return near,density,result

def fixed_grid_moments(qids,support,shape,st):
    ngrid=np.prod(shape);ids=support.flat_grid_index.to_numpy(int)
    quality=np.zeros(ngrid,'f8');innovation=np.zeros_like(quality)
    quality[ids]=support.retrieval_fraction.to_numpy(float);innovation[ids]=support.innovation.to_numpy(float)
    near,dens,inn=_moments(np.asarray(qids,'i8'),quality,innovation,*st,shape[1],normalization(20,1))
    return dict(nearest_km=near,density=dens,innovation=inn)
