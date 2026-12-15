#!/usr/bin/env python3
"""One completed full-domain production date, identical AOD scale and true platform share."""
import sys, argparse, struct, json, hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import FuncFormatter,FixedLocator
from matplotlib.patches import Patch
from netCDF4 import Dataset
P=Path(__file__).resolve().parents[1]
COAST=Path.home()/'.local/share/cartopy/shapefiles/natural_earth/physical/ne_50m_coastline.shp'
BORDER=Path.home()/'.local/share/cartopy/shapefiles/natural_earth/cultural/ne_50m_admin_0_boundary_lines_land.shp'
def polylines(path,bounds):
    x0,y0,x1,y1=bounds;lines=[]
    with path.open('rb') as f:
        f.read(100)
        while h:=f.read(8):
            _,n=struct.unpack('>2i',h);r=f.read(n*2);typ=struct.unpack_from('<i',r)[0]
            if typ==0:continue
            if typ not in (3,13,23):raise ValueError('Unsupported shapefile shape type')
            a,b,c,d,np_,nt=struct.unpack_from('<4d2i',r,4)
            if c<x0 or a>x1 or d<y0 or b>y1:continue
            ii=np.frombuffer(r,dtype='<i4',count=np_,offset=44);coords=np.frombuffer(r,dtype='<f8',count=nt*2,offset=44+np_*4).reshape(-1,2)
            lines.extend([coords[i:j].copy() for i,j in zip(ii,np.r_[ii[1:],nt])])
    return lines
def lonlab(x,_):return '0°' if x==0 else f'{abs(x):.0f}°'+('W' if x<0 else 'E')
def latlab(y,_):return f'{abs(y):.0f}°'+('S' if y<0 else 'N')
def main():
    p=argparse.ArgumentParser();p.add_argument('--date',required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--vmax',type=float,default=1.5);a=p.parse_args()
    folder=P/'results/rebuild_2026_12_09/full_production_orbits_v2/days'/a.date
    m=json.loads((folder/'manifest.json').read_text());f=folder/'aod550.nc'
    assert m['source_complete'] and hashlib.sha256(f.read_bytes()).hexdigest()==m['output_sha256']['aod550.nc']
    with Dataset(f) as nc:
        nc.set_auto_mask(False);lat=nc['lat'][:];lon=nc['lon'][:]
        raw,cams,filled,terra,st=[np.array(nc[k][0],float) for k in ['maiac_observed_only','aod550_cams_unblended','aod550','terra_geometry_fraction','status']]
        assert raw.shape==cams.shape==filled.shape==terra.shape==(800,2000)
    l,b,r,t=lon[0]-.025,lat[0]-.025,lon[-1]+.025,lat[-1]+.025
    lines=polylines(COAST,(l,b,r,t));borders=polylines(BORDER,(l,b,r,t))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titlesize':13,'axes.titleweight':'semibold','axes.labelsize':10.5,'axes.edgecolor':'#6b7280','axes.linewidth':.65,'xtick.color':'#4b5563','ytick.color':'#4b5563','savefig.facecolor':'white','pdf.fonttype':42})
    fig=plt.figure(figsize=(14,8.9),facecolor='white')
    gs=fig.add_gridspec(3,2,height_ratios=[1,1,.10],left=.075,right=.94,top=.86,bottom=.115,wspace=.09,hspace=.23)
    axs=np.array([[fig.add_subplot(gs[i,j]) for j in range(2)] for i in range(2)])
    # AOD colours identical for 3 fields, masked cells visually separate.
    cmap=matplotlib.colormaps['turbo'].copy();cmap.set_bad('#e5e7eb');cmap.set_under('#312e81');cmap.set_over('#721a1a')
    pcmap=LinearSegmentedColormap.from_list('TerraAqua',['#673AB7','#9B6BB8','#D6A3A6','#EFB07F','#E87818'],N=256);pcmap.set_bad('#e5e7eb')
    norm=Normalize(0,a.vmax)
    fields=[(raw,'a','MAIAC · observed only'),(cams,'b','CAMS · overpass-aligned'),(filled,'c','Gap-filled MAIAC'),(terra,'d','Terra–Aqua geometry contribution')]
    for idx,(arr,tag,title) in enumerate(fields):
        i,j=divmod(idx,2);ax=axs[i,j]
        im=ax.imshow(np.ma.masked_invalid(arr),extent=[l,r,b,t],origin='lower',cmap=cmap if idx<3 else pcmap,norm=norm if idx<3 else Normalize(0,1),interpolation='none',aspect='auto',zorder=1)
        # Coastlines are dark and country boundaries are subordinate.
        ax.add_collection(LineCollection(borders,colors='#3f3f46',linewidths=.26,alpha=.62,zorder=2))
        ax.add_collection(LineCollection(lines,colors='#191c24',linewidths=.48,alpha=.85,zorder=3))
        ax.set_xlim(l,r);ax.set_ylim(b,t);ax.set_aspect(1/np.cos(np.deg2rad((b+t)/2)))
        ax.set_title(f'({tag})  {title}',loc='left',pad=9,color='#182333')
        ax.xaxis.set_major_locator(FixedLocator([-30,-15,0,15,30,45,60,70]))
        ax.yaxis.set_major_locator(FixedLocator([10,20,30,40,50]))
        ax.xaxis.set_major_formatter(FuncFormatter(lonlab));ax.yaxis.set_major_formatter(FuncFormatter(latlab))
        ax.tick_params(length=3,labelsize=8.5,pad=3)
        ax.grid(True,alpha=.20,color='#30343b',linewidth=.38,linestyle='--',zorder=4)
        if j==1:ax.tick_params(labelleft=False)
        if i==0:ax.tick_params(labelbottom=False)
        if idx==0:ma=im
        if idx==3:mp=im
    # Dedicated shared scale for panels a,b,c; platform-specific scale for d.
    cb1=fig.add_subplot(gs[2,0]);cb2=fig.add_subplot(gs[2,1])
    c1=fig.colorbar(ma,cax=cb1,orientation='horizontal',extend='both',ticks=np.linspace(0,a.vmax,7))
    c1.set_label('Aerosol optical depth at 550 nm  ·  panels (a–c)',fontweight='medium',labelpad=6)
    c2=fig.colorbar(mp,cax=cb2,orientation='horizontal',ticks=[0,.25,.5,.75,1])
    c2.set_ticklabels(['Aqua only','25%','50%','75%','Terra only'])
    c2.set_label('Terra share of total native geometry  ·  panel (d)',fontweight='medium',labelpad=6)
    for cb in [c1,c2]:cb.ax.tick_params(labelsize=9,length=4);cb.outline.set_linewidth(.55)
    fig.text(.075,.967,'Daily AOD reconstruction and satellite sampling',fontsize=18,weight='semibold',color='#132237',ha='left',va='top')
    fig.text(.075,.925,f'{a.date}  |  0.05° grid  ·  10–50°N, 30°W–70°E',fontsize=11,color='#4f5e70',ha='left',va='top')
    fig.text(.94,.947,'MODIS MAIAC  /  CAMS',fontsize=10,color='#506174',ha='right',va='top')
    fig.legend(handles=[Patch(facecolor='#e5e7eb',edgecolor='#9ca3af',label='No value / no geometry')],loc='lower center',bbox_to_anchor=(.5,.016),frameon=False,fontsize=9,ncol=1)
    a.out_dir.mkdir(exist_ok=True,parents=True)
    filename=f'aod_daily_2x2_{a.date}'
    png=a.out_dir/(filename+'.png');pdf=a.out_dir/(filename+'.pdf')
    fig.savefig(png,dpi=280);fig.savefig(pdf,dpi=240)
    plt.close(fig)
    stat=dict(date=a.date,source=str(f),source_hash=m['output_sha256']['aod550.nc'],aod_color_max=a.vmax,observed_cells=int(np.isfinite(raw).sum()),gap_filled_cells=int(np.isfinite(filled).sum()),geometry_absent=int((st==0).sum()),aqua_only=int((terra==0).sum()),terra_only=int((terra==1).sum()),shared_geometry=int(((terra>0)&(terra<1)).sum()),png=str(png),pdf=str(pdf))
    (a.out_dir/(filename+'.json')).write_text(json.dumps(stat,indent=2)+'\n');print(json.dumps(stat,indent=2))
if __name__=='__main__':main()
