#!/usr/bin/env python3
"""Independent check of frozen residual quantiles and hierarchical weights before any final data access."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np,pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,identity_hash
from src.revision.tuning_masks import now
R=PROJECT/'results/rebuild_2026_12_08/calibration_evaluation_v1'
P=PROJECT/'config/postfreeze_validation_protocol_v1.json'
def read(p):return json.loads(Path(p).read_text())
def req(v,m):
    if not v:raise ValueError(m)
def independently_weight(f,kind):
    if kind=='masked_maiac':
        count=f.groupby(['date','arm','case_id'],sort=False).prediction.transform('count')
        perarm=f[['date','arm','case_id']].drop_duplicates()
        c=perarm.groupby(['date','arm']).size().to_dict()
        a=perarm[['date','arm']].drop_duplicates().groupby('date').size().to_dict()
        w=np.array([1/(k*c[(d,r)]*a[d]) for d,r,k in zip(f.date,f.arm,count)],float)
    else:
        count=f.groupby(['date','site'],sort=False).prediction.transform('count')
        a=f[['date','site']].drop_duplicates().groupby('date').size().to_dict()
        w=np.array([1/(n*a[d]) for d,n in zip(f.date,count)],float)
    req(abs(w.sum()-f.date.nunique())<1e-8,'Date weight denominator differs')
    return w/w.sum()
def quantile(f,w,p):
    # Aggregate tied values first; independent check of first noninterpolated crossing.
    d=pd.DataFrame({'error':f.abs_error.to_numpy(),'w':w}).groupby('error',sort=True).w.sum()
    c=d.cumsum().to_numpy()
    return float(d.index[np.flatnonzero(c>=p*c[-1])[0]])
def audit_kind(t,f,kind):
    true=f.maiac_aod.to_numpy(float) if kind=='masked_maiac' else f.aeronet_aod550.to_numpy(float)
    pred=f.prediction.to_numpy(float)
    req(np.isfinite(true).all() and np.isfinite(pred).all(),'Nonfinite truth or prediction')
    f=f.copy();f['abs_error']=np.abs(pred-true)
    f['aod_bin']=sum(pred>x for x in [.2,.5,.8,1.5])
    if kind=='daily_ground':f['support_bin']=sum(f.missing_geometry_fraction.to_numpy()>x for x in [.25,.5,.75])
    else:
        v=f.nearest_km.to_numpy();f['support_bin']=np.where(np.isinf(v),4,sum(v>x for x in [10.,25.,100.]))
    total=0
    sufficient=lambda f:len(f)>=200 and f.date.nunique()>=30
    for (a,b),group in t.groupby(['aod_bin','support_bin']):
        pa=f[f.aod_bin.eq(a)];cell=pa[pa.support_bin.eq(b)]
        sample,kind0=(cell,'joint') if sufficient(cell) else (pa,'prediction_only') if sufficient(pa) else (f,'global') if sufficient(f) else (None,'uncalibrated')
        req(sample is not None and group.fallback.eq(kind0).all(),'Wrong fallback')
        req(group.n_in_bin.eq(len(cell)).all() and group.dates_in_bin.eq(cell.date.nunique()).all(),'Wrong cell population')
        req(group.n_calibration.eq(len(sample)).all() and group.dates_calibration.eq(sample.date.nunique()).all(),'Wrong calibration population')
        w=independently_weight(sample,kind)
        for row in group.itertuples():
            q=quantile(sample,w,row.nominal_coverage)
            recorded=float(row.half_width)
            # Different summation orders can cross an exactly tied cumulative mass at adjacent
            # empirical order statistics. Independently validate the crossing if roundoff differs.
            if not np.isclose(q,recorded,rtol=1e-12,atol=1e-12):
                err=sample.abs_error.to_numpy()
                eps=2e-12
                req(np.any(err==recorded) and w[err<recorded].sum()<=row.nominal_coverage+eps and w[err<=recorded].sum()>=row.nominal_coverage-eps,'Quantile crossing differs')
            q=recorded
            if len(cell):
                ww=independently_weight(cell,kind);p=float(ww[cell.abs_error.to_numpy()<=q].sum())
                np.testing.assert_allclose([p,cell.abs_error.le(q).mean()],[row.calibration_coverage,row.calibration_pooled_coverage],rtol=1e-10,atol=1e-12)
            else:req(np.isnan(row.calibration_coverage) and np.isnan(row.calibration_pooled_coverage),'Empty-bin coverage fabricated')
            total+=1
    return total
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');args=ap.parse_args()
    status=R/'verification_status.json';R.mkdir(parents=True,exist_ok=True)
    atomic_json(status,{'state':'waiting_for_calibration_freeze','final_values_opened':False})
    try:
        while True:
            s=read(R/'status.json') if (R/'status.json').exists() else {'state':'not_started'}
            if s['state']=='calibration_frozen':break
            req(s['state']!='failed','Upstream calibration failed');req(args.wait,'Calibration incomplete');time.sleep(30)
        z=read(R/'calibration_frozen.json');p=read(R/'plan.json')
        req(identity_hash({k:v for k,v in z.items() if k!='signature'})==z['signature'],'Freeze signature mismatch')
        req(z['protocol_sha256']==sha256_file(P) and z['plan_sha256']==sha256_file(R/'plan.json'),'Protocol or plan changed')
        req(not z['final_values_opened'] and not z['model_changed'] and len(p['dates'])==703 and all(d.startswith(('2020','2021')) for d in p['dates']),'Wrong scientific phase')
        req(sha256_file(R/'calibrated_interval_table.parquet')==z['interval_table_sha256'],'Interval table changed')
        for f,h in p['source_sha256'].items():req(sha256_file(PROJECT/f)==h,'Calibration plan source changed')
        for r in p['raw_sources'].values():req(sha256_file(r['path'])==r['sha256'],'AERONET source changed')
        sta=read(R/'station_inputs_manifest.json')
        for k,h in sta['output_sha256'].items():req(sha256_file(R/k)==h,'Station input changed')
        for day,h in z['all_daily_manifests'].items():
            root=R/'days'/day;req(sha256_file(root/'manifest.json')==h,'Daily manifest changed')
            q=read(root/'manifest.json')
            for k,d in q['output_sha256'].items():req(sha256_file(root/k)==d,'Daily output changed')
        tables=pd.read_parquet(R/'calibrated_interval_table.parquet')
        checks={}
        for kind,file in [('masked_maiac','masked'),('fragment_ground','aeronet_actual_gap'),('daily_ground','aeronet_daily_any_gap')]:
            atomic_json(status,{'state':'verifying_quantiles','target_kind':kind,'final_values_opened':False,'updated_utc':now()})
            if kind=='masked_maiac':
                pieces=[pd.read_parquet(R/'days'/d/(file+'.parquet'),columns=['date','arm','case_id','minimum_native','prediction','maiac_aod','nearest_km'],filters=[('minimum_native','=',1),('arm','in',['calendar','weather'])]) for d in p['dates']]
            else:pieces=[pd.read_parquet(R/'days'/d/(file+'.parquet')) for d in p['dates']]
            f=pd.concat(pieces,ignore_index=True)
            checks[kind]=audit_kind(tables[tables.target_kind.eq(kind)],f,kind)
        result=dict(state='passed',calibration_signature=z['signature'],fit_plan_sha256=sha256_file(R/'plan.json'),interval_table_sha256=z['interval_table_sha256'],independent_quantile_and_coverage_rows=sum(checks.values()),checks=checks,station_input_manifest_sha256=sha256_file(R/'station_inputs_manifest.json'),daily_manifest_count=len(z['all_daily_manifests']),final_values_opened=False,model_changed=False,scientific_closure=False,verified_utc=now())
        atomic_json(R/'independent_verification.json',result);atomic_json(status,{'state':'passed','final_values_opened':False,'updated_utc':now()});print(json.dumps(result),flush=True)
    except Exception as e:atomic_json(status,{'state':'failed','error':repr(e),'final_values_opened':False});raise
if __name__=='__main__':main()
