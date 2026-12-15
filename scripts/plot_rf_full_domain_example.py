#!/usr/bin/env python3
"""Same-day full-domain CAMS vs frozen RF fallback illustration; original preserved."""
import argparse
from pathlib import Path
from netCDF4 import Dataset
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib.ticker import FixedLocator,FuncFormatter
from matplotlib.lines import Line2D
from plot_daily_production_2x2 import polylines,COAST,BORDER,lonlab,latlab
def main():
 a=argparse.ArgumentParser();a.add_argument('--candidate',type=Path,required=True);a.add_argument('--out-dir',type=Path,required=True);args=a.parse_args()
 with Dataset(args.candidate) as ds:
  ds.set_auto_mask(False);lat=ds['lat'][:];lon=ds['lon'][:];cams=ds['aod550_cams_full_domain'][0];rf=ds['aod550_rf_full_domain_example'][0];mask=ds['rf_fallback_mask'][0]>0;day=ds.date
 assert np.isfinite(cams).all() and np.isfinite(rf).all()
 cm=matplotlib.colormaps['turbo'].copy();cm.set_bad('#e5e7eb');cm.set_under('#312e81');cm.set_over('#721a1a')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.titleweight':'semibold','axes.edgecolor':'#6b7280','axes.linewidth':.65,'xtick.color':'#4b5563','ytick.color':'#4b5563','savefig.facecolor':'white','pdf.fonttype':42})
 fig=plt.figure(figsize=(14,10.1),facecolor='white')
 gs=fig.add_gridspec(4,2,height_ratios=[1,.075,1,.075],left=.075,right=.94,top=.86,bottom=.09,wspace=.09,hspace=.36)
 region=[(-30,70,10,50),(-30,5,20,50)]
 titles=[['(a)  CAMS full domain','(b)  MAIAC + frozen RF full-domain example'],['(c)  CAMS · Atlantic detail','(d)  RF · Atlantic detail']]
 ims=[]
 for row in range(2):
  l,r,b,t=region[row];maxv=1.5 if row==0 else .5;lines=polylines(COAST,(l,b,r,t));borders=polylines(BORDER,(l,b,r,t))
  for col,arr in enumerate([cams,rf]):
   ax=fig.add_subplot(gs[row*2,col]);im=ax.imshow(arr,extent=[-30,70,10,50],origin='lower',cmap=cm,norm=Normalize(0,maxv),interpolation='none',aspect='auto',zorder=1)
   ax.add_collection(LineCollection(borders,colors='#3f3f46',linewidths=.26,alpha=.62,zorder=2));ax.add_collection(LineCollection(lines,colors='#191c24',linewidths=.48,alpha=.85,zorder=3))
   # Actual no-geometry footprint (same in both panels); thin white dashed boundary.
   ax.contour(lon,lat,mask.astype('u1'),levels=[.5],colors=['white'],linewidths=.9,linestyles='--',zorder=4)
   ax.set(xlim=(l,r),ylim=(b,t));ax.set_aspect(1/np.cos(np.deg2rad((b+t)/2)));ax.set_title(titles[row][col],loc='left',pad=8,color='#182333')
   ax.xaxis.set_major_locator(FixedLocator([-30,-15,0,15,30,45,60,70] if row==0 else [-30,-25,-20,-15,-10,-5,0,5]));ax.yaxis.set_major_locator(FixedLocator([10,20,30,40,50] if row==0 else [20,30,40,50]))
   ax.xaxis.set_major_formatter(FuncFormatter(lonlab));ax.yaxis.set_major_formatter(FuncFormatter(latlab));ax.grid(True,color='#30343b',alpha=.18,linestyle='--',linewidth=.35,zorder=5)
   ax.tick_params(labelsize=8.5,pad=3,length=3)
   if col==1:ax.tick_params(labelleft=False)
  cax=fig.add_subplot(gs[row*2+1,:]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',extend='both',ticks=np.linspace(0,maxv,7 if row==0 else 6));cb.set_label('AOD at 550 nm  ·  '+('full domain' if row==0 else 'detail (magnified color scale)'),labelpad=5);cb.ax.tick_params(labelsize=9);cb.outline.set_linewidth(.55)
 fig.text(.075,.967,'Full-domain CAMS versus frozen RF extrapolation',fontsize=18,weight='semibold',color='#132237',ha='left',va='top')
 fig.text(.075,.925,f'{day}  |  0.05° grid  ·  1,600,000 cells  ·  same reference clocks',fontsize=11,color='#4f5e70',ha='left',va='top')
 fig.text(.94,.947,'Illustrative example only',fontsize=10,color='#506174',ha='right',va='top')
 # A visible dashed outline in a neutral patch for the swath absent mask.
 fig.legend(handles=[Line2D([0],[0],color='#6b7280',ls='--',lw=1.3,label='Boundary of MAIAC geometry-absent cells (white on maps)')],loc='lower center',bbox_to_anchor=(.5,.013),frameon=False,fontsize=9)
 args.out_dir.mkdir(exist_ok=True,parents=True);name=f'rf_vs_cams_full_domain_{day}';fig.savefig(args.out_dir/(name+'.png'),dpi=280);fig.savefig(args.out_dir/(name+'.pdf'),dpi=240);plt.close(fig);print(args.out_dir/(name+'.png'))
if __name__=='__main__':main()
