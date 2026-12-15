#!/usr/bin/env python3
"""Summarize complete-domain augmentation and fixed orbit-transition diagnostics."""
from pathlib import Path
import argparse,json,sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from src.revision.build_daily_features import atomic_json,sha256_file
from src.revision.tuning_masks import now
def read(p):return json.loads(Path(p).read_text())
def req(v,msg):
    if not v:raise RuntimeError(msg)
def daily(a):
    src,day,h=a;r=src/'days'/day;req(sha256_file(r/'manifest.json')==h,'Manifest changed');m=read(r/'manifest.json')
    fs=[]
    for f in ['seam_stats.parquet','clock_station_sensitivity.parquet']:
        req(sha256_file(r/f)==m['output_sha256'][f],'Daily diagnostic changed');fs.append(pd.read_parquet(r/f))
    z=dict(date=day,n_primary=m['counts']['0'],n_no_geometry=m['counts']['1'],n_incomplete=m['counts']['2'],n_full=m['n_full'],terra_clock=m['reference_clocks'][0],aqua_clock=m['reference_clocks'][1],terra_basis=m['clock_basis'][0],aqua_basis=m['clock_basis'][1],**{'clock_'+k:v for k,v in m['reference_vs_actual_cams'].items()},**{'rf_fallback_'+k:v for k,v in m['rf_fallback_stats'].items()})
    return z,fs
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--wait',action='store_true');a=ap.parse_args();src=a.source.resolve();out=a.out_dir.resolve();out.mkdir(exist_ok=True,parents=True)
    status=dict(state='waiting_for_full_domain');atomic_json(out/'status.json',status)
    try:
        while True:
            s=read(src/'status.json') if (src/'status.json').exists() else {'state':'waiting'};req(s['state']!='failed','Extension failed '+str(s.get('error')))
            if s['state']=='complete_and_audited':break
            req(a.wait,'Extension incomplete');time.sleep(60)
        s=read(src/'summary.json');req(s['dates']==8401,'Expected full archive')
        status.update(state='aggregating',updated_utc=now());atomic_json(out/'status.json',status)
        with ThreadPoolExecutor(max_workers=8) as pool:r=list(pool.map(daily,[(src,d,h) for d,h in s['day_manifest_sha256'].items()]))
        coverage=pd.DataFrame([v[0] for v in r]);seam=pd.concat([v[1][0] for v in r],ignore_index=True);station=pd.concat([v[1][1] for v in r if len(v[1][1])],ignore_index=True)
        cal=pd.read_csv(P/'results/rebuild_2026_12_05/full_record_design_v2/calendar.csv')[['date','year','phase','phase_eligible']]
        for k in ['coverage','seam','station']:
            f=locals()[k];f['year']=f.date.map(cal.set_index('date').year);f['phase']=f.date.map(cal.set_index('date').phase);f['phase_eligible']=f.date.map(cal.set_index('date').phase_eligible)
        req(coverage.n_full.sum()==8401*1600000 and (coverage.n_primary+coverage.n_no_geometry+coverage.n_incomplete==coverage.n_full).all(),'Coverage wrong')
        seam=seam[seam.n>0].copy();seam['mean_abs']=seam.sum_absolute/seam.n;seam['mean_sq']=seam.sse/seam.n
        records=[]
        for period,data in [('all',seam),*((str(y),f) for y,f in seam.groupby('year')), *((p,f) for p,f in seam[seam.phase_eligible].groupby('phase'))]:
            for key,g in data.groupby(['region','pair_cohort','edge','field']):
                records.append(dict(zip(['region','pair_cohort','edge','field'],key),period=period,pairs=int(g.n.sum()),represented_dates=g.date.nunique(),pooled_ma_gradient=g.sum_absolute.sum()/g.n.sum(),equal_date_ma_gradient=g.mean_abs.mean(),pooled_rms_gradient=np.sqrt(g.sse.sum()/g.n.sum()),equal_date_rms_gradient=np.sqrt(g.mean_sq.mean())))
        pd.DataFrame(records).to_parquet(out/'seam_annual_phase_summary.parquet',index=False)
        rows=[]
        for period,data in [('all',station),*((str(y),f) for y,f in station.groupby('year')), *((p,f) for p,f in station[station.phase_eligible].groupby('phase'))]:
            for k in ['p_selected','p_cams_unblended','p_cams_reference','p_rf_reference']:
                e=data[k]-data.aeronet_aod550;g=pd.DataFrame(dict(err=e,sq=e**2,ab=abs(e),date=data.date,site=data.site))
                z=g.groupby(['date','site'])[['err','sq','ab']].mean().groupby(level=0).mean().mean()
                rows.append(dict(period=period,candidate=k,sample_rows=len(g),dates=g.date.nunique(),sites=g.site.nunique(),rmse=np.sqrt(z.sq),mae=z.ab,bias=z.err,interpretation='Reference clock timing sensitivity on observed-geometry station matches; not validation in no-geometry cells'))
        pd.DataFrame(rows).to_parquet(out/'clock_station_summary.parquet',index=False)
        coverage.to_parquet(out/'daily_coverage.parquet',index=False);seam.to_parquet(out/'daily_seam_stats.parquet',index=False);station.to_parquet(out/'clock_station_sensitivity.parquet',index=False)
        final=dict(state='complete_and_audited',dates=len(coverage),cells=int(coverage.n_full.sum()),primary_cells=int(coverage.n_primary.sum()),no_geometry_rf_cells=int(coverage.n_no_geometry.sum()),incomplete_source_rf_cells=int(coverage.n_incomplete.sum()),rf_fallback_negative_values=int(coverage.rf_fallback_negative_values.sum()),source_summary_sha256=sha256_file(src/'summary.json'),output_sha256={f.name:sha256_file(f) for f in out.glob('*.parquet')},model_changed=False)
        atomic_json(out/'summary.json',final);status.update(state='complete_and_audited',updated_utc=now());atomic_json(out/'status.json',status);print(json.dumps(final),flush=True)
    except Exception as e:status.update(state='failed',error=repr(e),updated_utc=now());atomic_json(out/'status.json',status);raise
if __name__=='__main__':main()
