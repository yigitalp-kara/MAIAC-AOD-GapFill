"""Use the fixed scoring integration only; statistical checks without inspecting final scores."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_final_reports as r

def main():
    s=r.BASE/'final_evaluation_integration_v1'
    o=r.BASE/'final_reports_integration_v2'
    day='2022-01-15'
    audit=r.day_worker(day,s,o,r.sha(s/'days'/day/'manifest.json'))
    a=pd.read_parquet(s/'days'/day/'masked.parquet')
    a=a[(a.pool=='primary')&(a.minimum_native==1)&a.arm.isin(['calendar','weather'])]
    t=pd.read_parquet(o/'days'/day/'stats.parquet')
    g=t.query("kind=='masked' and pool=='primary' and minimum_native==1 and task=='real' and stratum=='all'")
    e=(a.p_selected-a.maiac_aod)**2
    pooled=g[g.weighting=='pooled'].iloc[0];balanced=g[g.weighting=='equal_date'].iloc[0]
    assert pooled.rows==balanced.rows==len(a)
    np.testing.assert_allclose(pooled.selected_sse,e.sum(),rtol=1e-12)
    h=a.assign(e=e).groupby(['arm','case_id']).e.mean().groupby('arm').mean().mean()
    np.testing.assert_allclose(balanced.selected_sse,h,rtol=1e-12)
    for k in r.PI:
        lower=np.abs(a.p_selected-a.maiac_aod)<=a[k+'_half_width']
        assert pooled[k+'_coverage']==int(lower.sum())
        np.testing.assert_allclose(pooled[k+'_width'],2*a[k+'_half_width'].sum(),rtol=1e-12)
    days=pd.date_range(day,periods=35).strftime('%Y-%m-%d').tolist()
    f=pd.concat([g[g.weighting=='equal_date'].assign(date=d) for d in days],ignore_index=True)
    key=tuple(f.iloc[0][r.KEY])
    draws={method:r.counts_for_draws(days,method,5000,20261206,28)[2] for method in ['utc_date','moving_block_28_days']}
    b=list(r.bootstrap(f,key,draws,pd.Index(days)));p=list(r.pi_bootstrap(f,key,draws,pd.Index(days)))
    assert all(x['interval_available'] for x in b+p)
    for row in b:
        np.testing.assert_allclose([row['difference_ci_lower'],row['difference_ci_upper']],row['difference'],atol=1e-12,rtol=0)
    for row in p:
        np.testing.assert_allclose([row['coverage_ci_lower'],row['coverage_ci_upper']],row['coverage'],atol=1e-12,rtol=0)
    print('Final report fixed integration: independent pooled and hierarchical risk, PI, and repeated-day bootstrap passed.')
    r.atomic(o/'report_integration_audit.json',dict(state='passed',report_code_sha256=r.sha(ROOT/'scripts/run_final_reports.py'),source_manifest_sha256=audit['source_sha256'],checks=['pooled_sse','hierarchical_sse','interval_coverage_width','utc_date_bootstrap_constant_risk','moving_block_bootstrap_constant_risk'],synthetic_bootstrap_dates=35,bootstrap_draws_per_method=5000))
if __name__=='__main__':main()
