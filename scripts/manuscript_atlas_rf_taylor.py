"""All physically fitted RF models, exact Taylor moments from stored case sufficient statistics."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from manuscript_atlas_moments import taylor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import manuscript_atlas_taylor as plot
R=Path('results');O=Path('MAKALE/EXPERIMENT_ATLAS_2026-12-09');T=O/'tables'
stages=['rf_stage_a_v1','rf_stage_b_v1','rf_refinement_v1','rf_seed_confirmation_v1','rf_learning_curve_v1','rf_min_native_v1']
jobs=[]
for stage in stages:
 root=next(R.glob('rebuild_*/'+stage));s=pd.read_parquet(root/'model_scores.parquet')
 if 'reused' in s:s=s[~s.reused]
 assert s.model_id.is_unique
 for row in s.to_dict('records'):
  f=root/'models'/row['model_id']/'case_metrics.parquet'
  assert f.is_file(),f;jobs.append((stage,row,f))
assert len(jobs)==284,len(jobs)
names=['weighted_sse','weighted_absolute_error','weighted_error','weighted_y','weighted_y2','weighted_pred','weighted_pred2','weighted_y_pred']
def read(job):
 stage,row,f=job
 a=pd.read_parquet(f,columns=['date','arm','target_rows','weight_sum']+names)
 a=a[a.arm.isin(['calendar','weather'])&a.target_rows.gt(0)]
 b=a[names].div(a.weight_sum,axis=0);b['date']=a.date;b['arm']=a.arm
 # Identical case->arm->date hierarchy as the published risk estimator.
 by=b.groupby(['date','arm'])[names].mean().groupby('date').mean()
 m=np.r_[by.mean().to_numpy(),np.nan];v=taylor(m)
 np.testing.assert_allclose(v['rmse'],row['balanced_rmse'],atol=2e-10,rtol=1e-8)
 return {**row,'stage':stage,'dates':len(by),**{k:float(x) for k,x in v.items()}}
with ThreadPoolExecutor(5) as p:
 results=[]
 for i,row in enumerate(p.map(read,jobs)):
  results.append(row)
  if (i+1)%40==0:print('RF fits verified',i+1,flush=True)
x=pd.DataFrame(results)
x['candidate_id']=x.model_id;x.to_parquet(T/'RF15_Taylor_all_284_individual_fits.parquet',index=False)
x.to_csv(T/'RF15_Taylor_all_284_individual_fits.csv',index=False,float_format='%.9g')
print('Verified all',len(x),flush=True)
# For all earlier fitted models use the exact same polar geometry, with colours and markers by individual model class.
from matplotlib.lines import Line2D
pools=['primary','west','central','east'];colors={'direct':'#284a7a','residual':'#168b96'}
settings=['half_features','leaf20','trees100','depth30','unlimited_depth','reference','full_bootstrap','leaf1','legacy','trees10']
# Draw separate Taylor polar axes and all fit points; no aggregate substitution.
def draw(ax,d,title,stage):
 z=d.copy();z['family']=z.get('architecture',pd.Series(index=z.index,dtype=str)).fillna(z.get('anchor',pd.Series(index=z.index,dtype=str))).str.split('_').str[0]
 # use backgrounds & grid from shared Taylor style, suppress its points via empty overlay not possible:
 # plot.taylor has common family markers; then replace actual candidate id temporarily for plotting family group.
 # The two categories use explicit colours below, with stage-dependent marker shape.
 theta=np.arccos(z.pearson_r);rr=max(1.2,np.ceil(z.sd_ratio.max()*5)/5+.05);ax.set_thetamin(0);ax.set_thetamax(180 if z.pearson_r.min()<0 else 90);ax.set_theta_zero_location('E');ax.set_ylim(0,rr)
 r=np.array([0,.2,.4,.6,.7,.8,.9,.95,.99,1.]);ax.set_thetagrids(np.degrees(np.arccos(r)),[str(i) for i in r],fontsize=7);ax.set_rgrids(np.arange(.2,rr+.02,.2),angle=86,fontsize=7);ax.grid(alpha=.35)
 th,rad=np.meshgrid(np.linspace(0,np.pi/2,200),np.linspace(0,rr,180));cc=np.sqrt(1+rad**2-2*rad*np.cos(th));cs=ax.contour(th,rad,cc,levels=np.arange(.2,2.4,.2),colors='#729d82',linestyles='--',linewidths=.6);ax.clabel(cs,cs.levels[::2],fontsize=6,fmt='%.1f')
 ax.scatter([0],[1],s=40,facecolor='white',edgecolor='black',clip_on=False,zorder=8)
 for _,r in z.iterrows():
  c=colors.get(r.family,'#8b9db1')
  mk='o' if r.get('sampling_arm')=='natural' else 's' if r.get('sampling_arm')=='enriched' else '^' if r.get('sampling_arm')=='enriched_ipw' else 'o'
  ax.scatter(np.arccos(r.pearson_r),r.sd_ratio,s=24,marker=mk,c=c,alpha=.83,edgecolor='white',lw=.3)
 ax.set_title(title+f'\n{len(z)} actual fits',loc='left',fontsize=10,pad=12)
def legend(fig):
 h=[Line2D([0],[0],marker='o',c=c,linestyle='',label=k.title()) for k,c in colors.items()]
 h += [Line2D([0],[0],marker=m,c='#5c707e',linestyle='',label=k) for m,k in [('o','Natural / anchor'),('s','Enriched'),('^','Enriched + IPW')]]
 fig.legend(handles=h,loc='outside lower center',ncol=5,frameon=False)
fig,axs=plt.subplots(3,4,subplot_kw={'projection':'polar'},figsize=(17,15),layout='constrained')
for i,(stage,lab) in enumerate(zip(stages[:3],['Parameter screen','Architecture × sampling','Refinement'])):
 for j,p in enumerate(pools):draw(axs[i,j],x.query("stage==@stage and pool==@p"),f'{chr(97+i*4+j)}) {lab} · {p.title()}',stage)
plot.title(fig,'Taylor diagrams of all 240 initial RF fits — model architecture and hyperparameter stages');legend(fig);plot.save(fig,'T08_Taylor_all_240_initial_RF_fits')
fig,axs=plt.subplots(2,3,subplot_kw={'projection':'polar'},figsize=(15,11.5),layout='constrained')
for i,p in enumerate(pools):draw(axs.flat[i],x.query("stage=='rf_seed_confirmation_v1' and pool==@p"),f'{chr(97+i)}) Additional seeds · {p.title()}','seed')
draw(axs.flat[4],x.query("stage=='rf_learning_curve_v1'"),'e) Enlarged training budget','budget')
draw(axs.flat[5],x.query("stage=='rf_min_native_v1'"),'f) Alternative native training','native')
plot.title(fig,'Taylor diagrams of all 44 additional fitted RF sensitivity models');legend(fig);plot.save(fig,'T09_Taylor_all_44_additional_RF_fits')
