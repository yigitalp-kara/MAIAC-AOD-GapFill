#!/usr/bin/env python3
"""Real-source support and spherical kernel checks, never fusion error scoring."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))
from src.revision.build_daily_features import atomic_json,sha256_file,LAT,LON
from src.revision.tuning_masks import now
from src.revision.tuning_inputs import support_pools
from src.revision.fusion_numerics import support_rows,collapse_support,kernel_moments,normalization


def main(root):
    plan=json.loads((root/'plan.json').read_text());summary=json.loads((root/'summary.json').read_text())
    if not plan['verification_subset'] or summary['days']!=3 or summary['state']!='complete':raise ValueError('Three complete integration dates required')
    with np.load(PROJECT/plan['calendar_design']/'spatial_masks.npz',allow_pickle=False) as z:allowed=support_pools(z)
    sizes=0;support_checks=0;moment_checks=0;checked_cells=0
    for day in plan['dates']:
        source=PROJECT/plan['target_source']/'days'/day;f=pd.read_parquet(source/'targets.parquet');d=pd.read_parquet(root/'days'/day/'innovations.parquet')
        np.testing.assert_array_equal(d.source_row,np.arange(len(f)));np.testing.assert_array_equal(d.innovation,f.maiac_aod.to_numpy('f8')-d.cams_aod550.to_numpy('f8'))
        f['cams_aod550']=d.cams_aod550.to_numpy();sizes+=len(f)
        with np.load(source/'fragment_support.npz',allow_pickle=False) as z:tokens=z['tokens'].tolist()
        with np.load(PROJECT/plan['mask_source']/'days'/day/'masks.npz',allow_pickle=False) as z:masks=dict(zip(z['case_ids'].tolist(),z['masks']))
        features=pd.read_parquet(PROJECT/plan['feature_source']/'days'/day/'features.parquet').set_index('target_id')
        sr=PROJECT/'results/rebuild_2026_12_06/tuning_target_samples_v1/days'/day
        members=pd.read_parquet(sr/'memberships.parquet');distances=pd.read_parquet(PROJECT/'results/rebuild_2026_12_06/tuning_distances_v1/days'/day/'distances.parquet')
        probes=members.groupby(['pool','minimum_native'],sort=True).head(1)
        clocks=pd.to_datetime(f.orbit_token.str[:-1],format='%Y%j%H%M',utc=True);ids=f.flat_grid_index.to_numpy(dtype=int)
        for pos,m in probes.iterrows():
            target=features.loc[m.target_id];stamp=pd.to_datetime(target.orbit_token[:-1],format='%Y%j%H%M',utc=True)
            masked=np.unpackbits(masks[m.case_id],count=len(LAT)*len(LON),bitorder='little').astype(bool)
            for window in (0,10,30):
                actual=support_rows(f,tokens,target.orbit_token,masks[m.case_id],allowed[m.pool],window,int(m.minimum_native))
                keep=((clocks-stamp).abs().dt.total_seconds().to_numpy()<=window*60)&f.orbit_token.str[-1].eq(target.orbit_token[-1]).to_numpy()
                keep &= (clocks.dt.date==stamp.date()).to_numpy() & ~masked[ids] & allowed[m.pool][ids] & (f.observed_native_pixels.to_numpy()>=m.minimum_native)
                expected=f.loc[keep].sort_values(['flat_grid_index','orbit_token']).reset_index(drop=True)
                pd.testing.assert_frame_equal(actual,expected);support_checks+=1
                reduced=collapse_support(actual)
                if not len(reduced):
                    assert np.isinf(distances.loc[pos,f'distance_km_{window}']);continue
                # Independent pandas grouped sums rather than the production bincount.
                oracle=actual.assign(yw=actual.maiac_aod.astype('f8')*actual.observed_native_pixels,
                    cw=actual.cams_aod550.astype('f8')*actual.observed_native_pixels).groupby('flat_grid_index',sort=True)[['yw','cw','observed_native_pixels','geometry_native_pixels']].sum()
                np.testing.assert_array_equal(reduced.flat_grid_index,oracle.index)
                np.testing.assert_allclose(reduced.maiac_aod,oracle.yw/oracle.observed_native_pixels,rtol=1e-13,atol=1e-15)
                np.testing.assert_allclose(reduced.innovation,(oracle.yw-oracle.cw)/oracle.observed_native_pixels,rtol=1e-12,atol=1e-14)
                np.testing.assert_allclose(reduced.retrieval_fraction,oracle.observed_native_pixels/oracle.geometry_native_pixels,rtol=1e-14)
                checked_cells+=len(reduced)
                qid=int(target.flat_grid_index);qlat=LAT[qid//len(LON)];qlon=LON[qid%len(LON)]
                ri=reduced.flat_grid_index.to_numpy(dtype=int);slat=LAT[ri//len(LON)];slon=LON[ri%len(LON)]
                p1,p2,dl=np.deg2rad(qlat),np.deg2rad(slat),np.deg2rad(slon-qlon)
                hav=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2;distance=2*6371.0088*np.arcsin(np.sqrt(np.clip(hav,0,1)))
                np.testing.assert_allclose(distance.min(),distances.loc[pos,f'distance_km_{window}'],rtol=2e-6,atol=2e-5)
                if window!=30 or m.minimum_native!=1:continue
                bearing=np.arctan2(np.sin(dl)*np.cos(p2),np.cos(p1)*np.sin(p2)-np.sin(p1)*np.cos(p2)*np.cos(dl));east=distance*np.sin(bearing);north=distance*np.cos(bearing)
                u,v=np.float32(target.era5_u10),np.float32(target.era5_v10);speed=np.hypot(float(u),float(v));area=6371.0088**2*np.deg2rad(.05)*(np.sin(np.deg2rad(slat+.025))-np.sin(np.deg2rad(slat-.025)))
                for aspect in (1,4):
                    result=kernel_moments([qlat],[qlon],[u],[v],slat,slon,reduced.innovation,reduced.maiac_aod,reduced.retrieval_fraction,40,aspect)
                    np.testing.assert_allclose(result['nearest_km'][0],distance.min(),rtol=1e-10,atol=1e-7)
                    if distance.min()>=70:
                        assert result['density'][0]==0;moment_checks+=1;continue
                    effective=aspect if speed>=1 else 1
                    radius=(distance/40)**2 if effective==1 else ((u*east+v*north)/speed/40)**2/effective+((-v*east+u*north)/speed/40)**2*effective
                    weights=np.where(radius<=9,np.exp(-radius/2)*area*reduced.retrieval_fraction.to_numpy(),0.)
                    den=sum(weights);np.testing.assert_allclose(result['density'][0],den/normalization(40,effective),rtol=1e-9,atol=1e-12)
                    for name,values in [('innovation',reduced.innovation),('observation',reduced.maiac_aod)]:np.testing.assert_allclose(result[name][0],sum(weights*values)/den if den else 0.,rtol=1e-9,atol=1e-11)
                    moment_checks+=1
        print('Verified source/support/kernel',day,flush=True)
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in ('.run.lock','status.json','integration_verification.json')]
    before={str(p.relative_to(root)):sha256_file(p) for p in files}
    subprocess.run([sys.executable,str(PROJECT/'scripts/prepare_fusion_innovations.py'),'--config',str(PROJECT/'config/fusion_numerics_v1.json'),
        '--out-dir',str(root),'--workers','1','--dates',*plan['dates']],cwd=PROJECT,check=True,capture_output=True,text=True)
    assert before=={str(p.relative_to(root)):sha256_file(p) for p in files}
    report={'state':'passed','verified_utc':now(),'source_rows':sizes,'support_selection_contexts':support_checks,'reduced_cells_checked':checked_cells,
        'real_kernel_queries':moment_checks,'unchanged_resume_files':len(files),'fusion_scores_computed':False,'scientific_closure':False,
        'checks':{'source_row_and_signed_innovation':True,'independent_datetime_mask_geography_native_selection':True,
            'independent_duplicate_weight_arithmetic':True,'all_existing_nearest_distances':True,
            'real_spherical_isotropic_anisotropic_moments':True,'safe_completed_resume':True}}
    atomic_json(root/'integration_verification.json',report);print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);main(p.parse_args().root.resolve())
