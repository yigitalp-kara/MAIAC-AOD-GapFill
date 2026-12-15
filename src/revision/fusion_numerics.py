"""Spherical, area-normalized empirical innovation fusion; no scoring or fitting."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .temporal_support import token_indices, unit_xyz

R=6371.0088


def support_rows(frame,tokens,target,packed_mask,allowed,window=30,minimum=1):
    if minimum not in (1,5):raise ValueError('Unregistered native population')
    if frame.duplicated(['orbit_token','flat_grid_index']).any():raise ValueError('Duplicate token/cell')
    if not set(frame.orbit_token)<=set(tokens):raise ValueError('Unknown support token')
    ids=frame.flat_grid_index.to_numpy(dtype=int);allowed=np.asarray(allowed,dtype=bool)
    mask=np.unpackbits(np.asarray(packed_mask,dtype='u1'),bitorder='little',count=len(allowed)).astype(bool)
    if len(mask)!=len(allowed) or (ids<0).any() or (ids>=len(allowed)).any():raise ValueError('Invalid support grid')
    selected=[tokens[i] for i in token_indices(list(tokens),target,window)]
    keep=frame.orbit_token.isin(selected).to_numpy() & allowed[ids] & ~mask[ids] & (frame.observed_native_pixels.to_numpy()>=minimum)
    return frame.loc[keep].sort_values(['flat_grid_index','orbit_token']).reset_index(drop=True)


def collapse_support(frame):
    columns=['flat_grid_index','maiac_aod','cams_aod550','innovation','retrieval_fraction','token_count']
    if not len(frame):return pd.DataFrame({c:pd.Series(dtype='i8' if c in ('flat_grid_index','token_count') else 'f8') for c in columns})
    if frame.duplicated(['orbit_token','flat_grid_index']).any():raise ValueError('Duplicate token/cell')
    x=frame.sort_values(['flat_grid_index','orbit_token']).copy()
    n=x.observed_native_pixels.to_numpy(dtype='f8');g=x.geometry_native_pixels.to_numpy(dtype='f8')
    y=x.maiac_aod.to_numpy(dtype='f8');cams=x.cams_aod550.to_numpy(dtype='f8')
    if not all(np.isfinite(a).all() for a in (n,g,y,cams)) or (n<=0).any() or (g<n).any():raise ValueError('Invalid support values/counts')
    ids,inverse=np.unique(x.flat_grid_index.to_numpy(dtype=int),return_inverse=True)
    count=np.bincount(inverse);mass=np.bincount(inverse,weights=n);geometry=np.bincount(inverse,weights=g)
    mean_y=np.bincount(inverse,weights=n*y)/mass;mean_cams=np.bincount(inverse,weights=n*cams)/mass
    return pd.DataFrame(dict(flat_grid_index=ids,maiac_aod=mean_y,cams_aod550=mean_cams,
        innovation=mean_y-mean_cams,retrieval_fraction=mass/geometry,token_count=count))[columns]


def offsets_km(qlat,qlon,slat,slon):
    qlat,qlon,slat,slon=np.broadcast_arrays(*[np.deg2rad(np.asarray(v,dtype='f8')) for v in (qlat,qlon,slat,slon)])
    h=np.sin((slat-qlat)/2)**2+np.cos(qlat)*np.cos(slat)*np.sin((slon-qlon)/2)**2
    d=2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))
    bearing=np.arctan2(np.sin(slon-qlon)*np.cos(slat),np.cos(qlat)*np.sin(slat)-np.sin(qlat)*np.cos(slat)*np.cos(slon-qlon))
    return d,d*np.sin(bearing),d*np.cos(bearing)


@lru_cache(maxsize=64)
def normalization(L,aspect,radial=64,angular=128):
    if L not in (20,40,80,120) or aspect not in (1,2,4):raise ValueError('Unregistered kernel')
    points,weights=np.polynomial.legendre.leggauss(radial);t=(points+1)*1.5;weights=weights*1.5
    phi=(np.arange(angular)+.5)*2*np.pi/angular
    r=L*t[:,None]*np.sqrt(aspect*np.cos(phi)**2+np.sin(phi)**2/aspect)
    jac=np.sinc(r/(np.pi*R))
    return float(L**2*2*np.pi*np.sum(weights*np.exp(-t*t/2)*t*jac.mean(axis=1)))


def cell_area(lat,spacing=.05):
    lat=np.asarray(lat,dtype='f8')
    return R**2*np.deg2rad(spacing)*(np.sin(np.deg2rad(np.minimum(lat+spacing/2,90)))-np.sin(np.deg2rad(np.maximum(lat-spacing/2,-90))))


def kernel_moments(qlat,qlon,u,v,slat,slon,innovation,observation,retrieval_fraction,L,aspect,chunk=32):
    qlat,qlon,u,v=[np.asarray(x,dtype='f8') for x in (qlat,qlon,u,v)]
    slat,slon,innovation,observation,quality=[np.asarray(x,dtype='f8') for x in (slat,slon,innovation,observation,retrieval_fraction)]
    if any(x.ndim!=1 for x in (qlat,qlon,u,v,slat,slon,innovation,observation,quality)) or not len({len(x) for x in (qlat,qlon,u,v)})==1 or not len({len(x) for x in (slat,slon,innovation,observation,quality)})==1:
        raise ValueError('Kernel array dimensions differ')
    if not all(np.isfinite(x).all() for x in (qlat,qlon,slat,slon,innovation,observation,quality)) or (quality<=0).any() or (quality>1).any() or chunk<1:
        raise ValueError('Invalid kernel input')
    if len(np.unique(np.column_stack([slat,slon]),axis=0))!=len(slat):raise ValueError('Duplicate spatial support must be reduced')
    mass_normalization=normalization(L,aspect);qxyz=unit_xyz(qlat,qlon);sxyz=unit_xyz(slat,slon)
    n=len(qlat);speed=np.hypot(u,v);missing=~np.isfinite(u)|~np.isfinite(v);calm=(speed<1)&~missing
    effective=np.where(missing|calm,1.,aspect);fallback=(aspect!=1)&(missing|calm)
    result={k:np.zeros(n,dtype='f8') for k in ('innovation','observation','density')}
    result.update(count=np.zeros(n,dtype='u4'),nearest_km=np.full(n,np.inf),
        calm_fallback=(aspect!=1)&calm,missing_wind_fallback=(aspect!=1)&missing,skipped_beyond_taper=np.ones(n,dtype=bool))
    if not len(slat) or not n:return result
    tree=cKDTree(sxyz);chord,_=tree.query(qxyz,workers=1);near=2*R*np.arcsin(np.clip(chord/2,0,1));result['nearest_km']=near
    active=np.flatnonzero(near<1.75*L);result['skipped_beyond_taper'][active]=False
    area=cell_area(slat)*quality
    for start in range(0,len(active),chunk):
        rows=active[start:start+chunk];radius=3*L*np.sqrt(effective[rows]);cutoff=np.nextafter(2*np.sin(radius/(2*R)),np.inf)
        neighbours=tree.query_ball_point(qxyz[rows],cutoff,eps=0,workers=1,return_sorted=True)
        lengths=np.array([len(a) for a in neighbours]);local=np.repeat(np.arange(len(rows)),lengths)
        if not lengths.sum():continue
        si=np.concatenate(neighbours).astype(int);qi=rows[local]
        d,east,north=offsets_km(qlat[qi],qlon[qi],slat[si],slon[si]);safe=np.where(missing[qi]|calm[qi],1.,speed[qi])
        ue=np.where(missing[qi]|calm[qi],1.,u[qi])/safe;vn=np.where(missing[qi]|calm[qi],0.,v[qi])/safe
        parallel=ue*east+vn*north;perpendicular=-vn*east+ue*north
        q2=(parallel/L)**2/effective[qi]+(perpendicular/L)**2*effective[qi]
        # Isotropic coordinates are rotation-independent, including missing wind.
        q2=np.where(effective[qi]==1,(d/L)**2,q2);inside=q2<=9
        weights=np.where(inside,np.exp(-q2/2)*area[si],0.)
        den=np.bincount(local,weights=weights,minlength=len(rows));count=np.bincount(local,weights=inside,minlength=len(rows))
        for name,values in [('innovation',innovation),('observation',observation)]:
            num=np.bincount(local,weights=weights*values[si],minlength=len(rows));result[name][rows]=np.divide(num,den,out=np.zeros(len(rows)),where=den>0)
        z=np.where(fallback[rows],normalization(L,1),mass_normalization)
        result['density'][rows]=den/z;result['count'][rows]=count.astype('u4')
    return result


def support_weight(moment,L,end,density_constant):
    if L not in (20,40,80,120) or end not in (1.25,1.75) or density_constant not in (.1,.35,1.):raise ValueError('Unregistered blend')
    near=np.asarray(moment['nearest_km']);density=np.asarray(moment['density'])
    if np.isnan(near).any() or (near<0).any() or not np.isfinite(density).all() or (density<0).any():raise ValueError('Invalid support diagnostics')
    z=np.clip((near-L)/(L*(end-1)),0,1);fade=1-z*z*(3-2*z)
    return np.clip(-np.expm1(-density/density_constant)*fade,0,1)


def blend(background,cams,moment,weight,sd=None,threshold=None,spatial_only=False):
    background,cams,weight=[np.asarray(x,dtype='f8') for x in (background,cams,weight)]
    if background.shape!=cams.shape or cams.shape!=weight.shape or not all(np.isfinite(x).all() for x in (background,cams,weight)) or (weight<0).any() or (weight>1).any():raise ValueError('Invalid blend values')
    if (sd is None)!=(threshold is None):raise ValueError('Both gate values required')
    if sd is not None:
        sd=np.asarray(sd,dtype='f8')
        if threshold not in (.2,.45,.8) or sd.shape!=cams.shape or not np.isfinite(sd).all() or (sd<0).any():raise ValueError('Invalid tree dispersion')
        background=cams+(sd<threshold)*(background-cams)
    if spatial_only:
        if sd is not None:raise ValueError('Spatial baseline has no gate')
        background=cams.copy();analysis=np.asarray(moment['observation'],dtype='f8')
    else:analysis=cams+np.asarray(moment['innovation'],dtype='f8')
    result=background.copy();use=weight>0
    if analysis.shape!=result.shape or not np.isfinite(analysis[use]).all():raise ValueError('Invalid active analysis')
    result[use]=(1-weight[use])*background[use]+weight[use]*analysis[use]
    return result
