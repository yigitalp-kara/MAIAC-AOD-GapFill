from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,Normalize
from matplotlib.collections import LineCollection
from matplotlib.ticker import PercentFormatter
from plot_daily_production_2x2 import polylines,COAST
R=Path('results/rebuild_2026_12_09/reviewer_completion_v1')
P=Path('MAKALE/MANUSCRIPT_REVISED_STYLE_2026-12-09');F=P/'supplementary_figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titleweight':'bold','axes.titlesize':12,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
M=['selected','cams','residual_own','direct_coord','residual_no_coord','spatial_only']
N=['RF–SF','CAMS','Residual RF + XY','Direct RF + XY','Residual RF − XY','Spatial-only']
PC=['#188f98','#da963d','#3d668e','#896cb1','#80a9c3','#b4614c']
def read(n):return pd.read_csv(R/(n+'.csv'))
def fig(n,title,shape=(2,2),sz=(12,8)):
 f,a=plt.subplots(*shape,figsize=sz,layout='constrained');f.suptitle(f'Supplementary Fig. S{n} | {title}',fontsize=16,fontweight='bold',x=.02,ha='left');return f,a
def save(f,n,s):
 f.savefig(F/f'S{n:02d}_{s}.pdf',bbox_inches='tight');f.savefig(F/f'S{n:02d}_{s}.png',dpi=300,bbox_inches='tight');plt.close(f)
def heat(ax,mat,rows,cols,name,fmt='.3f',cmap='viridis_r',div=False):
 x=np.asarray(mat,float);finite=x[np.isfinite(x)]
 if not len(finite):ax.axis('off');ax.text(.5,.5,'No matched references',ha='center');return
 norm=Normalize(0,100) if 'coverage (%)' in name.lower() else TwoSlopeNorm(vmin=-max(abs(finite)),vcenter=0,vmax=max(abs(finite))) if div and max(abs(finite))>0 else None
 im=ax.imshow(x,cmap=cmap,norm=norm,aspect='auto')
 ax.set_yticks(range(len(rows)),rows,fontsize=9);ax.set_xticks(range(len(cols)),cols,fontsize=8,rotation=25,ha='right')
 for i,j in zip(*np.where(np.isfinite(x))):
  a,b,c,_=im.cmap(im.norm(x[i,j]));ax.text(j,i,format(x[i,j],fmt),color='black' if .2126*a+.7152*b+.0722*c>.57 else 'white',ha='center',va='center',fontsize=8)
 ax.figure.colorbar(im,ax=ax,shrink=.77,label=name)
# S39: physical mask shape and persistence
s=read('gap_shape_summary');f,a=fig(39,'Gap geometry and multi-day persistence',shape=(2,3),sz=(15,8))
order=['natural','calendar','weather','circle_10','circle_50','circle_100','circle_200','circle_400'];labs=['Natural','Calendar','Weather','10 km','50 km','100 km','200 km','400 km'];z=s[s.season.eq('all')].set_index('family').reindex(order)
a[0,0].barh(labs,z.median_area_km2,color=['#39958a','#6e90b5','#9c82b1']+['#c8a874']*5);a[0,0].set_xscale('log');a[0,0].invert_yaxis();a[0,0].set_xlabel('Median mask area (km², log)');a[0,0].set_title('(a) Physical gap area')
a[0,1].barh(labs,z.median_compactness,color=['#39958a','#6e90b5','#9c82b1']+['#c8a874']*5);a[0,1].invert_yaxis();a[0,1].set_xlabel('Largest-component compactness');a[0,1].set_title('(b) Component shapes')
d=read('gap_daily_union_distance');d['family']=d.case_id.map(lambda x:'circle_'+x.rsplit('_',1)[1] if x.startswith('circle_') else x.split('_')[0])
v=d.groupby('family').agg(n=('sample','sum'),n100=('gt100','sum'),n200=('gt200','sum')).reindex(order).dropna()
a[0,2].barh(np.arange(len(v))-.18,100*v.n100/v.n,height=.32,color='#6f95a7',label='>100 km');a[0,2].barh(np.arange(len(v))+.18,100*v.n200/v.n,height=.32,color='#d28c57',label='>200 km');a[0,2].set_yticks(np.arange(len(v)),[dict(zip(order,labs))[k] for k in v.index]);a[0,2].invert_yaxis();a[0,2].set_xlabel('Sampled gap-cell fraction (%)');a[0,2].legend(frameon=False,fontsize=8);a[0,2].set_title('(c) Distance to retained daily observation')
r=read('persistent_transferred_mask_metrics');v=r[r.stratum.eq('run')].pivot(index='candidate',columns='level',values='rmse').reindex(index=M,columns=['1','2–3','4–7','8–14','15–28']);heat(a[1,0],v,N,v.columns,'RMSE');a[1,0].set_title('(d) Reconstruction by consecutive run length')
r=r[r.stratum.eq('run_remote')].pivot(index='candidate',columns='level',values='rmse').reindex(M);heat(a[1,1],r,N,[x.replace(' and ','; ') for x in r.columns],'RMSE');a[1,1].set_title('(e) Persistent and remote targets')
n=pd.read_parquet(R/'natural_gap_run_daily.parquet');h=np.array([n[f'length_{i}'].sum() for i in range(1,29)]);c=np.array([n[f'censored_{i}'].sum() for i in range(1,29)])
a[1,2].bar(np.arange(1,29),h/1e6,color='#6f95a7',label='Run contained in block');a[1,2].bar(np.arange(1,29),c/1e6,color='#d6a25a',label='Boundary-censored');# replace base heights so stacked bars represent total
for rect,y in zip(a[1,2].containers[0],(h-c)/1e6):rect.set_height(y)
for rect,y in zip(a[1,2].containers[1],(h-c)/1e6):rect.set_y(y)
a[1,2].set_xlabel('Consecutive natural-gap days');a[1,2].set_ylabel('Grid-cell days (million)');a[1,2].legend(frameon=False,fontsize=8);a[1,2].set_title('(f) Natural gap-run persistence');save(f,39,'gap_geometry_persistence')
# S40 natural geographic missingness and ground validation
z=np.load(R/'geographic_gap_persistence.npz');f,a=fig(40,'Geographic persistence and ground-reference agreement',sz=(13,8));ext=[-30,70,10,50];lines=polylines(COAST,(-30,10,70,50))
for j,(k,label) in enumerate([('rate','Natural retrieval missingness'),('run_ge4_rate','Fourth and later consecutive missing days')]):
 ax=a[0,j];im=ax.imshow(z[k],origin='lower',extent=ext,cmap='viridis',vmin=0,vmax=1);ax.add_collection(LineCollection(lines,colors='#252525',linewidths=.4));ax.set_title(f'({chr(97+j)}) {label}');f.colorbar(im,ax=ax,shrink=.8,label='Fraction of geometry-supported days')
q=read('geographic_persistence_ground_metrics');order=['low_<25%','25–50%','50–75%','persistent_>=75%','other_geometry']
v=q.pivot(index='candidate',columns='frequency_level',values='rmse').reindex(index=M,columns=order);heat(a[1,0],v,N,['<25%','25–50%','50–75%','≥75%','Other geometry'],'RMSE');a[1,0].set_title('(c) Genuine-gap AERONET RMSE')
v=q[q.candidate.eq('selected')].set_index('frequency_level').reindex(order);a[1,1].bar(['<25%','25–50%','50–75%','≥75%','Other'],v.memberships,color=plt.cm.viridis(np.linspace(.2,.85,5)));a[1,1].set_ylabel('Ground-reference fragment memberships');a[1,1].tick_params(axis='x',rotation=25);a[1,1].set_title('(d) Reference availability');save(f,40,'geographic_gap_persistence')
# S41 full-grid fusion
q=read('full_grid_fusion_summary');f,a=fig(41,'Spatial-fusion support in the daily archive',sz=(11,7))
v=q[q.period.astype(str).eq('all')];bins=['0–.01','.01–.05','.05–.10','.10–.25','.25–.50','.50–.75','.75–.90','.90–1'];cs=['#35285f','#584080','#8877b0','#71b1be','#409e9a','#65a879','#aac55d','#e5c95e']
for j,(group,lab) in enumerate([('missing_fragments','All gap cells'),('partial_fill','Mixed observation/model cells'),('all_fill','Fully reconstructed overpasses')]):
 d=v[v.cohort.eq(group)].iloc[0];h=np.array([d[f'bin{i}_count'] for i in range(8)])/d.cells;bottom=0
 for k,hv in enumerate(h):a[0,0].bar(j,hv,bottom=bottom,color=cs[k],width=.6,label=bins[k] if j==0 else None);bottom+=hv
a[0,0].set_xticks(range(3),['All gaps','Mixed','All fill']);a[0,0].yaxis.set_major_formatter(PercentFormatter(1));a[0,0].legend(ncol=4,frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.14));a[0,0].set_title('(a) Daily mean fusion-weight distribution')
for group,c in zip(['missing_fragments','partial_fill','all_fill'],PC):
 d=q[(q.cohort.eq(group))&~q.period.astype(str).eq('all')].sort_values('period');yr=d.period.astype(int)
 a[0,1].scatter(yr,d['mean'],s=18,c=c);a[0,1].plot(yr,d['mean'],c=c,label=group.replace('_',' '));a[1,0].plot(yr,d.fraction_below_005*100,'-o',c=c,ms=2,label=group.replace('_',' '));a[1,1].plot(yr,d.fraction_zero*100,'-o',c=c,ms=2)
a[0,1].legend(frameon=False,fontsize=8);a[0,1].set_title('(b) Mean contribution');a[0,1].set_ylabel('Mean fusion weight');a[1,0].set_title('(c) Weight below 0.05');a[1,1].set_title('(d) Zero fusion weight');a[1,0].set_ylabel('Fraction (%)');a[1,1].set_ylabel('Fraction (%)');save(f,41,'archive_fusion_contribution')
# S42 PI coverage and tail event sensitivity
q=read('interval_diagnostics');z=q.query("period=='all' and pool=='primary' and stratum=='all'");f,a=fig(42,'Empirical intervals and aerosol event sensitivity',sz=(12,8));ks=['masked_maiac','fragment_ground','daily_ground'];labels=['MAIAC masks','Ground fragments','Daily composites']
for j,(col,ttl,fmt) in enumerate([('coverage','Empirical coverage (%)','.1f'),('interval_score','Interval score','.3f')]):
 v=z.pivot(index='kind',columns='nominal',values=col).reindex(ks);heat(a[0,j],v*(100 if col=='coverage' else 1),labels,[f'{x}%' for x in v.columns],ttl,fmt,cmap='RdYlGn' if col=='coverage' else 'magma_r');a[0,j].set_title(f'({chr(97+j)}) {ttl}')
r=q.query("period=='all' and pool=='primary' and stratum=='reference_tail' and kind=='fragment_ground'");v=r.pivot(index='level',columns='nominal',values='coverage');heat(a[1,0],v*100,v.index,[f'{x}%' for x in v.columns],'Coverage (%)',fmt='.1f',cmap='RdYlGn');a[1,0].set_title('(c) High-AOD ground-reference coverage')
e=read('event_leave_one_out');r=e[e.comparator.eq('cams')];y=np.arange(len(r));a[1,1].hlines(y,r.loo_min,r.loo_max,color='#3c8d91',lw=3);a[1,1].scatter(r.difference,y,c='#b44d39',s=55,zorder=5);a[1,1].axvline(0,ls='--',c='.4');a[1,1].set_yticks(y,[x.replace('_',' ') for x in r.kind]);a[1,1].set_xlabel('RF–SF minus CAMS RMSE');a[1,1].set_title('(d) Leave-one-event-out sensitivity');save(f,42,'interval_event_sensitivity')
# S43 all RF settings and contexts
t=read('rf_hyperparameter_texture');p=read('rf_hyperparameter_point_metrics');f,a=fig(43,'RF hyperparameter sensitivity of spatial structure',sz=(13,8));r=t[(t.lag=='adjacent_axial') & t.architecture.ne('raw')]
def rows(p):return p.architecture.str.replace('direct_derived_with_coordinates','D expanded +XY').str.replace('residual_derived_without_coordinates','R expanded −XY')+' / '+p.setting.str.replace('_',' ')
for j,(metric,label) in enumerate([('gradient_ratio','Gradient / MAIAC'),('semivariance_ratio','Semivariance / MAIAC')]):
 v=r.copy();v['label']=rows(v);v=v.pivot(index='label',columns='pool',values=metric).reindex(columns=['primary','west','central','east']);heat(a[0,j],v,v.index,v.columns,label,fmt='.2f',cmap='magma');a[0,j].set_title(f'({chr(97+j)}) {label}')
for j,(metric,label) in enumerate([('rmse','RMSE'),('bias','Bias')]):
 v=p.copy();v['label']=rows(v);v=v.pivot(index='label',columns='pool',values=metric).reindex(columns=['primary','west','central','east']);heat(a[1,j],v,v.index,v.columns,label,fmt='.3f',div=metric=='bias',cmap='RdBu_r' if metric=='bias' else 'viridis_r');a[1,j].set_title(f'({chr(99+j)}) {label}')
save(f,43,'rf_hyperparameters_spatial_texture')
# S44 segmented sensitivity at known observing system epochs
z=read('segmented_station_error_sensitivity');f,a=fig(44,'Long-record station error at observing-system epochs',sz=(12,7))
for j,(task,metric) in enumerate([('all','bias'),('all','rmse'),('any_gap','bias'),('any_gap','rmse')]):
 ax=a.flat[j];q=z[(z.task==task)&z.series.str.endswith('_'+metric)&z.term.eq('step_at_epoch')];yy=np.arange(3)
 for i,k in enumerate(['p_selected','p_cams','p_cams_unblended']):
  v=q[q.series.eq(k+'_'+metric)].set_index('break_year').reindex([2012,2016,2020]);y=yy+(i-1)*.18;ax.hlines(y,v.leave_component_out_min,v.leave_component_out_max,color=PC[i],lw=2);ax.scatter(v.estimate,y,color=PC[i],label=['RF–SF','CAMS filler','CAMS'][i],s=38)
 ax.axvline(0,c='.4',ls='--');ax.set_yticks(yy,[2012,2016,2020]);ax.set_xlabel('Estimated level change (AOD)');ax.set_title(f'({chr(97+j)}) '+('All days' if task=='all' else 'Days with gaps')+' — '+metric.upper())
a[0,0].legend(frameon=False,fontsize=8);save(f,44,'station_break_sensitivity')
# S45 informative selection sensitivity
d=read('informative_selection_sensitivity');f,a=fig(45,'Aerosol- and cloud-dependent evaluation sensitivity',shape=(1,2),sz=(12,5));order=['unweighted','high_aod_enriched','cloud_dust_enriched','joint_enriched'];lab=['Natural benchmark','High-AOD enriched','Cloud/dust enriched','Joint enrichment']
for i,k in enumerate(['rmse','bias']):
 v=d.pivot(index='candidate',columns='scenario',values=k).reindex(index=M,columns=order);heat(a[i],v,N,lab,k.upper(),div=k=='bias',cmap='RdBu_r' if k=='bias' else 'viridis_r');a[i].set_title(f'({chr(97+i)}) {k.upper()}')
save(f,45,'informative_missingness_sensitivity')
print("New supplementary figures complete",flush=True)
