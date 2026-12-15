"""Native neighbourhoods on the frozen station-token cohort."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .temporal_support import unit_xyz
from .build_daily_features import LAT,LON,SHAPE,packed_valid,cell_indices
from .native_collocation import GEOD,TO_GEO,station_crop_bounds,crop_indices,tile_bounds,parse_orbit_timestamps,distances_km,strict_qa
from .geometry_clock import geometry_mask
from .geometry_unique import geometry_unique
RADII=(5,10,25)
VARIANTS=('owned','nominal')


def location_policy(loc,excluded):
    x=loc.drop_duplicates('location_id').sort_values('location_id').reset_index(drop=True).copy();x.insert(0,'location_index',np.arange(len(x),dtype='i4'))
    idx=np.flatnonzero(excluded);tree=cKDTree(unit_xyz(LAT[idx//len(LON)],LON[idx%len(LON)]));chord,_=tree.query(unit_xyz(x.lat,x.lon));dist=2*6371.0088*np.arcsin(np.clip(chord/2,0,1));x['nearest_excluded_center_km']=dist
    b=np.arange(0,360,5.);a=np.repeat(x.lon.to_numpy(),len(b));l=np.repeat(x.lat.to_numpy(),len(b));x['safe_radius_km']=0
    for r in RADII:
        lon,lat,_=GEOD.fwd(a,l,np.tile(b,len(x)),np.full(len(a),(r+5)*1000.));roi=((lon>=-30)&(lon<=70)&(lat>=10)&(lat<=50)).reshape(len(x),len(b)).all(1)
        x['safe_r'+str(r)]=(dist>r+5)&roi;x.loc[x['safe_r'+str(r)],'safe_radius_km']=r
    return x


def map_tile(path,locations,excluded):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        bounds=tuple(tile_bounds(h.attributes()['StructMetadata.0']));shape=tuple(h.select('Optical_Depth_055').info()[2][1:]);ny,nx=shape;ulx,uly,lrx,lry=bounds;parts=[]
        for l in locations.itertuples():
            if not l.safe_radius_km:continue
            crop=crop_indices(bounds,shape,station_crop_bounds(l.lat,l.lon,l.safe_radius_km,.05))
            if crop is None:continue
            r0,r1,c0,c1=crop;rr,cc=np.meshgrid(np.arange(r0,r1),np.arange(c0,c1),indexing='ij');rr=rr.ravel();cc=cc.ravel();x=ulx+(cc+.5)*(lrx-ulx)/nx;y=uly+(rr+.5)*(lry-uly)/ny;lon,lat=TO_GEO.transform(x,y);d=distances_km(lat,lon,l.lat,l.lon);inside,ids=cell_indices(lat,lon);full=np.full(len(rr),-1,int);full[inside]=ids
            central=full==l.flat_grid_index;take=(d<=l.safe_radius_km)|central
            if (full[take]<0).any() or excluded[full[take]].any():raise ValueError('Retained mapping crossed exclusion')
            if take.any():parts.append(pd.DataFrame(dict(location_index=l.location_index,position=(rr[take]*nx+cc[take]).astype('i4'),distance_km=d[take],central=central[take])))
        f=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame({'location_index':pd.Series(dtype='i4'),'position':pd.Series(dtype='i4'),'distance_km':pd.Series(dtype='f8'),'central':pd.Series(dtype=bool)})
        return dict(bounds=np.asarray(bounds),shape=np.asarray(shape),location_index=f.location_index.to_numpy('i4'),position=f.position.to_numpy('i4'),distance_km=f.distance_km.to_numpy('f8'),central=f.central.to_numpy(bool))
    finally:h.end()


def native_counts(raw,qa,geom,aa,qq):
    if raw.shape!=qa.shape or raw.shape!=geom.shape or np.asarray(qq['valid_range']).ravel()[1]<65535:raise ValueError('Raw crop dimensions or QA range differ')
    good=geom&packed_valid(raw,aa)&packed_valid(qa,qq)&strict_qa(qa);val=(raw.astype(float)-aa.get('add_offset',0))*aa['scale_factor']
    return int(geom.sum()),int(good.sum()),float(val[good].sum())


def tile_extract(path,mapping,locations,query_tokens,oracle=False):
    from pyhdf.SD import SD,SDC
    h=SD(str(path),SDC.READ)
    try:
        attrs=h.attributes();a=h.select('Optical_Depth_055');qa=h.select('AOD_QA');count,ny,nx=tuple(a.info()[2]);shape=(ny,nx)
        if tuple(qa.info()[2])!=(count,ny,nx) or shape!=tuple(mapping['shape']) or not np.array_equal(tile_bounds(attrs['StructMetadata.0']),mapping['bounds']):raise ValueError('Tile changed')
        stamps=parse_orbit_timestamps(attrs['Orbit_time_stamp'],count);v=h.select('cosVZA');s=h.select('cosSZA');rv=v.get();rs=s.get();va=v.attributes();sa=s.attributes();nominal=geometry_mask(rv,va,rs,sa);cos=(rv.astype(float)-va.get('add_offset',0))*va['scale_factor'];owned,_=geometry_unique(nominal,cos,stamps,30)
        if ny%owned.shape[1] or nx%owned.shape[2]:raise ValueError('Geometry nesting differs')
        fy,fx=ny//owned.shape[1],nx//owned.shape[2];aa=a.attributes();qq=qa.attributes();rows=[]
        for loc in np.unique(mapping['location_index']):
            if int(loc) not in query_tokens:continue
            l=locations.loc[int(loc)];keep=mapping['location_index']==loc;positions=mapping['position'][keep];rr=positions//nx;cc=positions%nx;distance=mapping['distance_km'][keep];central=mapping['central'][keep];r0,r1,c0,c1=int(rr.min()),int(rr.max()+1),int(cc.min()),int(cc.max()+1)
            if oracle:
                # Full native orbit arrays give an independent extraction of the same pixel positions.
                get=lambda sd,i:sd.get(start=(i,0,0),count=(1,ny,nx))[0,rr,cc]
            else:
                raw=a.get(start=(0,r0,c0),count=(count,r1-r0,c1-c0))[:,rr-r0,cc-c0];q=qa.get(start=(0,r0,c0),count=(count,r1-r0,c1-c0))[:,rr-r0,cc-c0]
            for i,(_,_,token) in enumerate(stamps):
                if token not in query_tokens[int(loc)]:continue
                g=owned[i,rr//fy,cc//fx];u=nominal[i,rr//fy,cc//fx]
                if not (g|u).any():continue
                ar=get(a,i) if oracle else raw[i];qr=get(qa,i) if oracle else q[i];radii=[(0,central)]+[(r,distance<=r) for r in RADII if l['safe_r'+str(r)]]
                for rad,sel in radii:
                    for variant,geom in [('owned',g),('nominal',u)]:
                        if rad==0 and variant=='nominal':continue
                        geom_count,obs,total=native_counts(ar[sel],qr[sel],geom[sel],aa,qq);rows.append(dict(location_index=int(loc),orbit_token=token,radius=rad,variant=variant,geometry=geom_count,observed=obs,aod_sum=total))
        return rows
    finally:h.end()


def link_counts(refs,locations,parts):
    q=refs.copy();q=q.merge(locations[['location_id','location_index','safe_radius_km',*[f'safe_r{r}' for r in RADII]]],on='location_id',validate='many_to_one',how='left',sort=False)
    if q.location_index.isna().any():raise ValueError('Station location missing')
    p=pd.DataFrame(parts,columns=['location_index','orbit_token','radius','variant','geometry','observed','aod_sum']);p=p.groupby(['location_index','orbit_token','radius','variant'],as_index=False)[['geometry','observed','aod_sum']].sum();keys=['location_index','orbit_token']
    for rad,variant in [(0,'owned')]+[(r,v) for r in RADII for v in VARIANTS]:
        suffix=f'r{rad}_{variant}';sel=p[p.radius.eq(rad)&p.variant.eq(variant)];b=q[keys].merge(sel[keys+['geometry','observed','aod_sum']],on=keys,how='left',validate='many_to_one');safe=q.safe_radius_km.gt(0) if rad==0 else q['safe_r'+str(rad)];g=b.geometry.fillna(0).to_numpy(float);n=b.observed.fillna(0).to_numpy(float);s=b.aod_sum.fillna(0).to_numpy(float)
        if (n>g).any():raise ValueError('Counts inconsistent')
        q['geometry_'+suffix]=np.where(safe,g,np.nan);q['observed_'+suffix]=np.where(safe,n,np.nan);q['aod_'+suffix]=np.divide(s,n,out=np.full(len(q),np.nan),where=safe.to_numpy()&(n>0))
    safe=q.safe_radius_km.gt(0);np.testing.assert_array_equal(q.loc[safe,'geometry_r0_owned'],q.loc[safe,'geometry_native_pixels']);np.testing.assert_array_equal(q.loc[safe,'observed_r0_owned'],q.loc[safe,'observed_native_pixels']);np.testing.assert_allclose(q.loc[safe,'aod_r0_owned'],q.loc[safe,'maiac_aod'],rtol=3e-7,atol=1e-8,equal_nan=True)
    return q
