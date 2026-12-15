#!/usr/bin/env python3
"""Verify completed persistence manifests and report censored cell-run counts."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.revision.build_daily_features import atomic_json, sha256_file


def main(root):
    state = json.loads((root/'status.json').read_text()); summary = json.loads((root/'summary.json').read_text())
    plan = json.loads((root/'plan.json').read_text())
    assert state['state'] == summary['state'] == 'complete'
    assert state['signature'] == summary['signature'] == plan['signature']
    assert set(state['completed_dates']) == set(plan['dates'])
    assert not state['final_test_values_opened'] and not state['model_fit_performed']
    for name, digest in plan['source_sha256'].items():
        assert sha256_file(PROJECT/name) == digest, name
    manifests = {}; checked = 0
    for day in plan['dates']:
        p = root/'days'/day; r = json.loads((p/'manifest.json').read_text())
        assert r['signature'] == plan['signature'] and not r['target_magnitudes_written']
        for name, digest in r['output_sha256'].items():
            assert sha256_file(p/name) == digest, str(p/name)
            checked += 1
        manifests[day] = r
    windows, runs = [], []
    expected = {w['id']: w for w in plan['windows'] if set(w['dates']) <= set(plan['dates'])}
    assert {w['id'] for w in summary['windows']} == set(expected)
    for w in summary['windows']:
        assert json.loads((root/'windows'/f"{w['id']}.json").read_text()) == w
        assert w['dates'] == expected[w['id']]['dates']
        assert sum(r['cell_runs']*r['observed_run_days'] for r in w['runs']) == w['gap_cell_days']
        assert sum(r['cell_runs'] for r in w['runs'] if r['observed_run_days'] == 7) == w['cells_missing_entire_window']
        assert all(r['left_censored'] and r['right_censored'] for r in w['runs'] if r['observed_run_days'] == 7 and r['cell_runs'])
        for day, digest in w['daily_support_sha256'].items():
            assert digest == manifests[day]['output_sha256']['daily_support.npz']
        windows.append({k:v for k,v in w.items() if k not in ['signature','runs','daily_support_sha256','dates','unit']})
        runs.extend([{**r, 'window_id': w['id'], 'year': int(w['centre'][:4])} for r in w['runs']])
    wf = pd.DataFrame(windows); rf = pd.DataFrame(runs)
    aggregate = rf.groupby(['observed_run_days','left_censored','right_censored'], as_index=False).cell_runs.sum()
    totals = {k: int(wf[k].sum()) for k in ['unknown_cell_days','observed_cell_days','gap_cell_days',
                                           'cells_eligible_every_day','cells_missing_entire_window']}
    total_runs = int(rf.cell_runs.sum()); censored = int(rf.loc[rf.left_censored | rf.right_censored,'cell_runs'].sum())
    report = {'state':'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'days': len(plan['dates']), 'windows': len(wf), 'verified_daily_output_files': checked,
        'reused_days': summary['reused_days'], 'totals': totals, 'cell_runs': total_runs,
        'censored_cell_runs': censored, 'censored_fraction': censored/total_runs,
        'runs': aggregate.to_dict('records'), 'scientific_closure':False,
        'claim_limits': plan['claim_limits'], 'unit_notes': [
            'Counts are spatial cell-runs and cell-days, not independent meteorological events.',
            'At least seven days applies to whole-window missing cells; it is not an exact event duration.',
            'Unknown includes absent source/geometry and the excluded spatial region; it is not clear weather.',
            'The 56 development weeks do not estimate unrestricted annual or full-period persistence.'],
        'summary_sha256': sha256_file(root/'summary.json'), 'script_sha256': sha256_file(Path(__file__))}
    atomic_json(root/'persistence_report.json', report)
    wf.to_csv(root/'window_counts.csv', index=False); aggregate.to_csv(root/'run_counts.csv', index=False)
    x = np.arange(1,8); complete=[]; bounds=[]
    for length in x:
        rows=aggregate[aggregate.observed_run_days==length]
        censor=rows.left_censored | rows.right_censored
        complete.append(rows.loc[~censor,'cell_runs'].sum()/1e6)
        bounds.append(rows.loc[censor,'cell_runs'].sum()/1e6)
    fig,ax=plt.subplots(figsize=(9,5.5));ax.bar(x,complete,label='Both ends observed',color='#38758b')
    ax.bar(x,bounds,bottom=complete,label='One or both ends censored',color='#ddaa6c')
    ax.set_xticks(x);ax.set_xlabel('Observed run length within seven-day windows (days)')
    ax.set_ylabel('Cell-runs (millions)');ax.set_title('MAIAC retrieval-gap persistence: 56 development weeks')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.025,'Censored durations are lower bounds. Spatial cell-runs are dependent; these are not cloud-event counts.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1]);fig.savefig(root/'persistence.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k not in ['runs','claim_limits','unit_notes']},indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    main(p.parse_args().root)
