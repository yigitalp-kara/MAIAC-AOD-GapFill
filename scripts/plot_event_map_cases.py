#!/usr/bin/env python3
"""Reproducible, identical-scale event-field comparison plots from frozen numerical arrays."""
from pathlib import Path
import sys,struct,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,Normalize
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
import hashlib
P=Path(__file__).resolve().parents[1]
out=P/'results/rebuild_2026_12_08/event_map_cases_v1'
conf=json.loads((out/'plan.json').read_text())
coast=Path.home()/'.local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp'
def coastlines(path,region):
    a,b,c,d=region;result=[]
    with path.open('rb') as f:
        assert len(f.read(100))==100
        while (head:=f.read(8)):
            if len(head)!=8:raise ValueError('Truncated coastline record')
            _,length=struct.unpack('>2i',head);r=f.read(length*2);typ=struct.unpack_from('<i',r)[0]
            if typ==0:continue
            if typ!=3:raise ValueError('Expected PolyLine')
            x0,y0,x1,y1,np_,nt=struct.unpack_from('<4d2i',r,4)
            if x1<c or x0>d or y1<a or y0>b:continue
            ix=np.frombuffer(r,dtype='<i4',count=np_,offset=44)
            xy=np.frombuffer(r,dtype='<f8',count=nt*2,offset=44+np_*4).reshape(-1,2)
            for begin,end in zip(ix,np.r_[ix[1:],nt]):result.append(xy[begin:end].copy())
    return result
labels=[('raw_observed_partial','(a) MAIAC (observed only)'),('cams_unblended','(b) CAMS (unblended)'),('cams_filler','(c) CAMS gap fill'),
        (conf['model_ids'][0],'(d) Direct RF + coordinates'),(conf['model_ids'][1],'(e) Residual RF + coordinates'),(conf['model_ids'][2],'(f) Residual RF, no coordinates'),
        (conf['model_ids'][3],'(g) Residual RF + fusion + coords'),(conf['model_ids'][4],'(h) Residual RF + fusion, no coords'),(conf['model_ids'][5],'(i) CAMS + spatial-only')]
for c in conf['cases']:
    day=c['date'];folder=out/'cases'/day
    m=json.loads((folder/'manifest.json').read_text());assert hashlib.sha256((folder/'maps.npz').read_bytes()).hexdigest()==m['output_sha256']['maps.npz']
    with np.load(folder/'maps.npz',allow_pickle=False) as z:
        fig,axs=plt.subplots(3,3,figsize=(15,10.8),layout='constrained',sharex=True,sharey=True)
        cm=matplotlib.colormaps['viridis'].copy();cm.set_bad('#f5f5f5');cm.set_under('#30144b');cm.set_over('#f8ec31')
        bounds=c['region'];lines=coastlines(coast,bounds);lat=z['lat'];lon=z['lon'];extent=(lon[0]-.025,lon[-1]+.025,lat[0]-.025,lat[-1]+.025)
        for (key,title),ax in zip(labels,axs.flat):
            arr=z[key];assert arr.shape==(len(lat),len(lon))
            if lat[0]>lat[-1]:arr=arr[::-1,:];ex=z['excluded'][::-1,:]
            else:ex=z['excluded']
            im=ax.imshow(np.ma.masked_invalid(arr),origin='lower',extent=(lon.min()-.025,lon.max()+.025,lat.min()-.025,lat.max()+.025),cmap=cm,norm=Normalize(0,2),interpolation='none',aspect='auto')
            ax.imshow(np.ma.masked_where(~ex,ex),cmap=ListedColormap(['#bdbdbd']),origin='lower',extent=(lon.min()-.025,lon.max()+.025,lat.min()-.025,lat.max()+.025),interpolation='none',vmin=0,vmax=1,aspect='auto')
            ax.add_collection(LineCollection(lines,colors='#2b2b2b',linewidths=.5))
            ax.set(xlim=(bounds[2],bounds[3]),ylim=(bounds[0],bounds[1]),title=title);ax.tick_params(labelsize=9)
            ax.set_aspect(1/np.cos(np.deg2rad((bounds[0]+bounds[1])/2)))
        for ax in axs[-1,:]:ax.set_xlabel('Longitude (°E)')
        for ax in axs[:,0]:ax.set_ylabel('Latitude (°N)')
        fig.suptitle(day+'  |  '+c['label']+'\nGeometry-weighted overpass daily fields; observed MAIAC retained in filled products',fontsize=15)
        cb=fig.colorbar(im,ax=axs.ravel().tolist(),orientation='horizontal',shrink=.65,pad=.04,extend='both',label='AOD at 550 nm')
        fig.legend(handles=[Patch(facecolor='#f5f5f5',edgecolor='#ccc',label='No value / no geometry'),Patch(facecolor='#bdbdbd',label='Reserved exclusion')],loc='outside lower center',ncol=2,frameon=False)
        for ext in ['png','pdf']:fig.savefig(folder/('field_comparison.'+ext),dpi=200,bbox_inches='tight')
        plt.close(fig)
        print(day,'rendered',flush=True)
