#!/usr/bin/env python3
"""Before/after maps for the fixed common-time sensitivity; common scale, no source change."""
import argparse,json
from pathlib import Path
from netCDF4 import Dataset
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib.ticker import FixedLocator,FuncFormatter
from matplotlib.patches import Patch
from plot_daily_production_2x2 import polylines,COAST,BORDER,lonlab,latlab
P=Path(__file__).resolve().parents[1]
def main():
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--candidate',type=Path,required=True);a.add_argument('--out-dir',type=Path,required=True);a=a.parse_args()
    with Dataset(a.source) as s,Dataset(a.candidate) as c:
        s.set_auto_mask(False);c.set_auto_mask(False);lat=s['lat'][:];lon=s['lon'][:];day=s.date
        raw=s['maiac_observed_only'][0];primary=s['aod550_full_domain'][0];norm=c['aod550_common_time_sensitivity'][0];flag=s['full_domain_source'][0];adjust=c['common_time_adjustment'][0];clock=float(c.reference_local_solar_hour)
    assert np.isfinite(primary).all() and np.isfinite(norm).all()
    E=(lon[0]-.025,lon[-1]+.025,lat[0]-.025,lat[-1]+.025);x0,x1,y0,y1=E
    lines=polylines(COAST,(x0,y0,x1,y1));borders=polylines(BORDER,(x0,y0,x1,y1))
    cmap=matplotlib.colormaps['turbo'].copy();cmap.set_bad('#e5e7eb');cmap.set_under('#312e81');cmap.set_over('#721a1a')
    diffc=matplotlib.colormaps['RdBu_r'].copy();diffc.set_bad('#e5e7eb')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titlesize':13,'axes.titleweight':'semibold','axes.edgecolor':'#6b7280','axes.linewidth':.65,'xtick.color':'#4b5563','ytick.color':'#4b5563','savefig.facecolor':'white','pdf.fonttype':42})
    fig=plt.figure(figsize=(14,8.9),facecolor='white');gs=fig.add_gridspec(3,2,height_ratios=[1,1,.10],left=.075,right=.94,top=.86,bottom=.115,wspace=.09,hspace=.23)
    titles=['(a)  Original MAIAC observations','(b)  Original full-domain product','(c)  Common-time sensitivity','(d)  Adjustment on MAIAC-supported grid']
    for i,(arr,title) in enumerate(zip([raw,primary,norm,np.where(flag==0,adjust,np.nan)],titles)):
        r,k=divmod(i,2);ax=fig.add_subplot(gs[r,k])
        im=ax.imshow(np.ma.masked_invalid(arr),extent=E,origin='lower',interpolation='none',cmap=cmap if i<3 else diffc,norm=Normalize(0,1.5) if i<3 else TwoSlopeNorm(vmin=-.1,vcenter=0,vmax=.1),aspect='auto',zorder=1)
        ax.add_collection(LineCollection(borders,colors='#3f3f46',linewidths=.26,alpha=.62,zorder=2));ax.add_collection(LineCollection(lines,colors='#191c24',linewidths=.48,alpha=.85,zorder=3))
        ax.set_xlim(x0,x1);ax.set_ylim(y0,y1);ax.set_aspect(1/np.cos(np.deg2rad((y0+y1)/2)));ax.set_title(title,loc='left',pad=9,color='#182333')
        ax.xaxis.set_major_locator(FixedLocator([-30,-15,0,15,30,45,60,70]));ax.yaxis.set_major_locator(FixedLocator([10,20,30,40,50]))
        ax.xaxis.set_major_formatter(FuncFormatter(lonlab));ax.yaxis.set_major_formatter(FuncFormatter(latlab));ax.tick_params(length=3,labelsize=8.5,pad=3)
        ax.grid(True,alpha=.20,color='#30343b',linewidth=.38,linestyle='--',zorder=4)
        if k==1:ax.tick_params(labelleft=False)
        if r==0:ax.tick_params(labelbottom=False)
        if i==0:ma=im
        if i==3:md=im
    c1=fig.colorbar(ma,cax=fig.add_subplot(gs[2,0]),orientation='horizontal',extend='both',ticks=np.linspace(0,1.5,7));c1.set_label('AOD at 550 nm  ·  panels (a–c)',labelpad=6)
    c2=fig.colorbar(md,cax=fig.add_subplot(gs[2,1]),orientation='horizontal',extend='both',ticks=[-.1,-.05,0,.05,.1]);c2.set_label('Adjusted − original AOD  ·  panel (d)',labelpad=6)
    for c in [c1,c2]:c.ax.tick_params(labelsize=9,length=4);c.outline.set_linewidth(.55)
    fig.text(.075,.967,'Can a common-time correction reduce swath structure?',fontsize=18,weight='semibold',color='#132237',ha='left',va='top')
    mm=int(round(clock*60));fig.text(.075,.925,f'{day}  |  common local solar reference {mm//60:02d}:{mm%60:02d}  ·  full 0.05° domain',fontsize=11,color='#4f5e70',ha='left',va='top')
    fig.text(.94,.947,'Sensitivity only  /  original retained',fontsize=10,color='#506174',ha='right',va='top')
    fig.legend(handles=[Patch(facecolor='#e5e7eb',edgecolor='#9ca3af',label='No observation / fallback excluded from adjustment panel')],loc='lower center',bbox_to_anchor=(.5,.016),frameon=False,fontsize=9)
    a.out_dir.mkdir(parents=True,exist_ok=True);name=f'common_time_comparison_{day}'
    fig.savefig(a.out_dir/(name+'.png'),dpi=280);fig.savefig(a.out_dir/(name+'.pdf'),dpi=240);plt.close(fig)
    print(a.out_dir/(name+'.png'))
if __name__=='__main__':main()
