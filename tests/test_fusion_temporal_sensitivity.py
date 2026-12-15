import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.revision.fusion_evaluation import temporal_reductions, membership_moments
from src.revision.fusion_family import KERNELS
from src.revision.fusion_numerics import support_rows, collapse_support, kernel_moments
from src.revision.fusion_temporal_sensitivity import membership_moments_window, window_catalogues, assemble_windows, POOLS
from src.revision.rf_paired_uncertainty import draw_indices, bootstrap_risks, interval_tables


def fixture():
    tokens = ['20170151000T','20170151010T','20170151030T','20170151000A','20170161000T']
    rows = [(tokens[0],6),(tokens[0],7),(tokens[1],4),(tokens[1],5),(tokens[1],0),
            (tokens[2],2),(tokens[2],3),(tokens[2],6),(tokens[3],8),(tokens[4],2)]
    frame = pd.DataFrame([dict(orbit_token=t,flat_grid_index=i,maiac_aod=-.1+j*.1,cams_aod550=.02*j,
        observed_native_pixels=j%5+1,geometry_native_pixels=8) for j,(t,i) in enumerate(rows)])
    targets = pd.DataFrame(dict(orbit_token=[tokens[0]]*2,flat_grid_index=[0,1],era5_u10=[6.,.1],era5_v10=[2.,.1]))
    cases = pd.DataFrame({'case_id':['one','two','empty']})
    links = pd.DataFrame({'eval_row':[0,1,0],'case_row':[0,0,1]})
    allowed = np.ones(12,bool); allowed[5] = False
    masks = {}
    for name,ids in [('one',[0,1]),('two',[0,1,2]),('empty',[0])]:
        m = np.zeros(12,bool); m[ids] = True; masks[name] = np.packbits(m,bitorder='little')
    lat = np.array([30.025]); lon = -.075+np.arange(12)*.05
    oracles = {}
    for window in (0,10,30):
        nearest = []
        for pos,link in links.iterrows():
            q = targets.iloc[int(link.eval_row)]; c = cases.iloc[int(link.case_row)]
            source = collapse_support(support_rows(frame,tokens,q.orbit_token,masks[c.case_id],allowed,window,1)); ids = source.flat_grid_index.to_numpy(int); qid = int(q.flat_grid_index)
            for k,(L,a) in enumerate(KERNELS):
                oracles[window,pos,k] = kernel_moments([lat[0]],[lon[qid]],[q.era5_u10],[q.era5_v10],
                    lat[ids//len(lon)],lon[ids%len(lon)],source.innovation,source.maiac_aod,source.retrieval_fraction,L,a)
            nearest.append(oracles[window,pos,0]['nearest_km'][0])
        links[f'distance_km_{window}'] = nearest
    return frame,tokens,targets,links,cases,masks,allowed,lat,lon,oracles


class TemporalFusionTests(unittest.TestCase):
    def test_every_window_matches_direct_mask_platform_date_selection_and_single_kernels(self):
        f,t,q,l,c,m,a,lat,lon,oracles = fixture()
        for window in (0,10,30):
            selection,reduced = temporal_reductions(f,t,window,1)
            result,_ = membership_moments_window(q,l,c,m,a,selection,reduced,lat,lon,window)
            for pos in range(len(l)):
                for k in range(len(KERNELS)):
                    for field,expected in oracles[window,pos,k].items():
                        np.testing.assert_allclose(result[field][k,pos],expected[0],rtol=3e-13,atol=1e-13)
        self.assertTrue((l.distance_km_0 > l.distance_km_10).all())
        self.assertTrue((l.distance_km_10 > l.distance_km_30).all())
        self.assertNotEqual(l.distance_km_30.iloc[0],l.distance_km_30.iloc[2])

    def test_thirty_minutes_is_identical_to_frozen_membership_implementation(self):
        f,t,q,l,c,m,a,lat,lon,_ = fixture(); sel,red = temporal_reductions(f,t,30,1)
        old,_ = membership_moments(q,l,c,m,a,sel,red,lat,lon)
        new,_ = membership_moments_window(q,l,c,m,a,sel,red,lat,lon,30)
        for name in old: np.testing.assert_array_equal(old[name],new[name])

    def test_correct_independent_distance_column_and_input_immutability(self):
        f,t,q,l,c,m,a,lat,lon,_ = fixture(); original = l.copy(deep=True)
        bad = l.copy(); bad['distance_km_0'] += 10
        sel,red = temporal_reductions(f,t,0,1)
        with self.assertRaises(AssertionError): membership_moments_window(q,bad,c,m,a,sel,red,lat,lon,0)
        sel,red = temporal_reductions(f,t,10,1)
        membership_moments_window(q,bad,c,m,a,sel,red,lat,lon,10)
        pd.testing.assert_frame_equal(l,original)

    def test_no_support_remains_infinite_and_unknown_window_or_missing_distance_rejected(self):
        f,t,q,l,c,m,a,lat,lon,_ = fixture(); sel,red = temporal_reductions(f,t,0,1)
        a[:] = False; l['distance_km_0'] = np.inf
        result,_ = membership_moments_window(q,l,c,m,a,sel,red,lat,lon,0)
        self.assertTrue(np.isinf(result['nearest_km']).all()); self.assertFalse(result['density'].any()); self.assertFalse(result['count'].any())
        with self.assertRaisesRegex(ValueError,'window'): membership_moments_window(q,l,c,m,a,sel,red,lat,lon,12)
        with self.assertRaisesRegex(ValueError,'distances'): membership_moments_window(q,l.drop(columns='distance_km_0'),c,m,a,sel,red,lat,lon,0)

    def test_complete_matched_catalogue_changes_only_window(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').is_file():
            self.skipTest('Requires the generated fusion_tuning_v2 study plan')
        root = Path(__file__).resolve().parents[1]
        recipes = json.loads((root/'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').read_text())['recipes']
        meta,pairs = window_catalogues(recipes)
        self.assertEqual((len(meta),len(pairs)),(13500,13500)); lookup = meta.set_index('result_id')
        self.assertEqual(pairs.family.value_counts().to_dict(),{'window_0_minus_10':4500,'window_0_minus_30':4500,'window_10_minus_30':4500})
        for row in pairs.itertuples():
            c,r = lookup.loc[row.candidate],lookup.loc[row.reference]
            self.assertEqual((c.recipe,c.pool),(r.recipe,r.pool)); self.assertLess(c.window_minutes,r.window_minutes)

    def test_joint_window_aggregation_and_paired_signs_keep_adverse_sensitivity(self):
        recipes = [{'recipe':'fixed'},{'recipe':'changing'},{'recipe':'adverse'}]; dates = pd.date_range('2017-01-15',periods=32).strftime('%Y-%m-%d').tolist()
        tables = {}
        for w in (0,10,30):
            for i,p in enumerate(POOLS):
                tables[w,p] = pd.DataFrame({p+'__fixed':np.full(32,(i+1)**2),p+'__changing':np.full(32,(i+1)**2+w),
                    p+'__adverse':np.full(32,(i+1)**2+40-w)},index=pd.Index(dates,name='date'))
        risk,meta,pairs = assemble_windows(tables,recipes,dates)
        np.testing.assert_array_equal(risk['w10::changing::four_contexts'],np.full(32,17.5))
        indices,_ = draw_indices(dates,'moving_block_28_days',13,42); point,samples = bootstrap_risks(risk,indices)
        _,intervals = interval_tables(point,samples,meta,pairs,'moving_block_28_days')
        fixed = intervals[intervals.candidate.str.contains('::fixed::')]; changing = intervals[intervals.candidate.str.contains('::changing::')]
        np.testing.assert_array_equal(fixed.point_difference,0); self.assertTrue((changing.point_difference < 0).all())
        self.assertTrue((intervals.loc[intervals.candidate.str.contains('::adverse::'),'point_difference'] > 0).all())
        self.assertFalse(intervals.production_selection.any()); self.assertFalse(intervals.multiplicity_adjusted.any())

    def test_partial_family_wrong_dates_and_nonfinite_predictions_cannot_enter_comparison(self):
        recipes = [{'recipe':'a'}]; dates = ['2017-01-15']
        tables = {(w,p):pd.DataFrame({p+'__a':[1.]},index=pd.Index(dates,name='date')) for w in (0,10,30) for p in POOLS}
        with self.assertRaisesRegex(ValueError,'Incomplete'): assemble_windows({k:v for k,v in tables.items() if k != (0,'west')},recipes,dates)
        bad = {k:v.copy() for k,v in tables.items()}; bad[0,'west'].index = ['2017-01-16']
        with self.assertRaisesRegex(ValueError,'identity'): assemble_windows(bad,recipes,dates)
        bad = {k:v.copy() for k,v in tables.items()}; bad[0,'west'].iloc[0,0] = np.nan
        with self.assertRaisesRegex(ValueError,'Invalid'): assemble_windows(bad,recipes,dates)


if __name__ == '__main__': unittest.main()
