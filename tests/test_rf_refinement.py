import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.revision.full_sampling import quotas
from src.revision.rf_stage_a import POOLS, training_block, case_statistics, score_cases
from src.revision.rf_stage_b import architectures, enriched_block
from src.revision.rf_refinement import verify_candidate_selection, refinement_blocks, verify_nested_rows, compare_training_sizes, rank_refinement

PROJECT = Path(__file__).resolve().parents[1]


class RefinementTests(unittest.TestCase):
    def test_selected_candidates_preserve_list_order_after_dictionary_serialization(self):
        candidates = [{'architecture': str(i), 'sampling_arm': arm} for i in range(8) for arm in ('natural', 'enriched_ipw')]
        self.assertEqual(verify_candidate_selection(candidates, candidates[::-1]), candidates)
        changed = deepcopy(candidates); changed[-1]['sampling_arm'] = 'enriched'
        with self.assertRaisesRegex(ValueError, 'selection differs'):
            verify_candidate_selection(candidates, changed)
        changed = candidates[:-1]+[candidates[0]]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            verify_candidate_selection(candidates, changed)

    def fixture(self, counts=None):
        counts = [1200, 400, 200, 3500, 600, 200, 100, 50] if counts is None else counts
        values = [-.1, .3, .7, .1, .3, .7, .9, 1.7]; rows = []
        for h, count in enumerate(counts):
            for rank in range(1, count+1):
                rows.append({'date': '2010-01-01', 'orbit_token': '20100011000T', 'flat_grid_index': len(rows),
                             'maiac_aod': np.float32(values[h]), 'is_land': np.uint8(h in (3, 4, 5)),
                             'cams_aod550': np.float32(.2), 'observed_native_pixels': 2, 'overpass_utc_ns': 0,
                             'training_sample': True, 'training_eligible': True, 'aod_stratum': h,
                             'rank_enriched_primary_n1': rank})
        columns = ['date', 'orbit_token', 'flat_grid_index', 'maiac_aod', 'is_land', 'cams_aod550', 'observed_native_pixels',
                   'overpass_utc_ns', 'training_sample', 'training_eligible', 'aod_stratum', 'rank_enriched_primary_n1']
        source = pd.DataFrame(rows, columns=columns)
        source['rank_primary_n1'] = np.random.default_rng(87).permutation(len(source))+1
        source = source.astype({'maiac_aod': 'f4', 'cams_aod550': 'f4', 'is_land': 'u1'})
        weights = [2, 2, 2, 2, 2, 2, 2, 1]
        sampling = {'natural': {'primary_n1': {'N': sum(counts)}}, 'enriched': {'primary_n1': {
            'N_h': counts, 'phase_purged': False, 'stage_n_h': {
                'screening': quotas(counts, weights, 256).tolist(),
                'tuning_refinement': quotas(counts, weights, 1024).tolist()}}}}
        return source, sampling, weights

    def blocks(self, source, sampling, weights, day='2010-01-01', allowed=None):
        return refinement_blocks(source, sampling, 'primary', np.ones(len(source), bool) if allowed is None else allowed,
                                 ['cams_aod550', 'is_land'], day, weights)

    def test_refinement_quotas_nested_rows_and_population_weights_without_source_mutation(self):
        source, sampling, weights = self.fixture(); untouched = deepcopy(sampling)
        natural, enriched, nmeta, emeta = self.blocks(source, sampling, weights)
        self.assertEqual(sampling, untouched); self.assertEqual(len(natural), 1024); self.assertEqual(len(enriched), 1024)
        self.assertEqual(nmeta['N'], emeta['N']); self.assertEqual(emeta['sampling_stage'], 'tuning_refinement')
        expected = source[source.rank_primary_n1.between(1, 1024)].sort_values('rank_primary_n1')
        np.testing.assert_array_equal(natural.flat_grid_index, expected.flat_grid_index)
        np.testing.assert_array_equal(natural.weight, np.full(1024, 1/1024))
        self.assertLess(natural.maiac_aod.min(), 0)
        for h, count in enumerate(sampling['enriched']['primary_n1']['stage_n_h']['tuning_refinement']):
            selected = enriched[enriched.aod_stratum == h]
            self.assertEqual(len(selected), count)
            self.assertAlmostEqual(selected.weight_ipw.sum(), sampling['enriched']['primary_n1']['N_h'][h]/nmeta['N'])
        oldn, _ = training_block(source, sampling, 'primary', np.ones(len(source), bool), ['cams_aod550', 'is_land'], '2010-01-01')
        olde, _ = enriched_block(source, sampling, 'primary', np.ones(len(source), bool), ['cams_aod550', 'is_land'], '2010-01-01', weights)
        verify_nested_rows(natural, enriched, oldn, olde, 'primary', ['cams_aod550', 'is_land'])
        oldn.loc[0, 'cams_aod550'] += 1
        with self.assertRaisesRegex(ValueError, 'Natural screening prefix'):
            verify_nested_rows(natural, enriched, oldn, olde, 'primary', ['cams_aod550', 'is_land'])

    def test_phase_geography_and_wrong_stage_quota_guards(self):
        source, sampling, weights = self.fixture()
        with self.assertRaisesRegex(ValueError, 'year forbidden'):
            self.blocks(source, sampling, weights, day='2022-01-01')
        with self.assertRaisesRegex(ValueError, 'geographic'):
            self.blocks(source, sampling, weights, allowed=np.zeros(len(source), bool))
        sampling['enriched']['primary_n1']['stage_n_h']['tuning_refinement'] = sampling['enriched']['primary_n1']['stage_n_h']['screening']
        with self.assertRaisesRegex(ValueError, 'Quota'):
            self.blocks(source, sampling, weights)

    def test_small_and_empty_populations_keep_their_dates(self):
        for counts in ([4, 0, 3, 2, 0, 1, 1, 1], [0]*8):
            source, sampling, weights = self.fixture(counts)
            natural, enriched, nmeta, emeta = self.blocks(source, sampling, weights)
            self.assertEqual(len(natural), sum(counts)); self.assertEqual(len(enriched), sum(counts))
            self.assertEqual(nmeta['date'], '2010-01-01'); self.assertEqual(emeta['date'], '2010-01-01')
            if sum(counts):
                np.testing.assert_array_equal(enriched.weight_ipw, np.full(sum(counts), 1/sum(counts)))

    def test_paired_risk_uses_matching_case_populations_and_dates(self):
        cases = pd.DataFrame({'date': ['2017-01-15', '2018-01-15'], 'case_id': ['a', 'a'], 'N': [100, 200]})
        old = pd.DataFrame({'model': [1., 9.]}, index=pd.Index(cases.date, name='date'))
        new = pd.DataFrame({'model': [4., 4.]}, index=old.index)
        paired, result = compare_training_sizes(cases, new, cases.copy(), old, 'model', list(cases.columns))
        self.assertAlmostEqual(result['rmse_difference_1024_minus_256'], 2-np.sqrt(5))
        self.assertEqual(len(paired), 2)
        changed = cases.copy(); changed.loc[0, 'N'] += 1
        with self.assertRaisesRegex(ValueError, 'case populations'):
            compare_training_sizes(cases, new, changed, old, 'model', list(cases.columns))
        with self.assertRaisesRegex(ValueError, 'scoring dates'):
            compare_training_sizes(cases, new.iloc[::-1], cases, old, 'model', list(cases.columns))

    def test_complete_refinement_and_confirmation_keeps_anchors(self):
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        candidates = [{'architecture': a, 'sampling_arm': arm} for a in architectures(protocol) for arm in ('natural', 'enriched_ipw')]
        scores = pd.DataFrame([{**c, 'pool': p, 'balanced_mse': i+1.} for i, c in enumerate(candidates) for p in POOLS])
        ranking, confirmation = rank_refinement(scores, candidates)
        self.assertEqual(len(ranking), 16); self.assertEqual(len(confirmation), 4)
        self.assertIn({'architecture': 'direct_derived_with_coordinates', 'sampling_arm': 'natural'}, confirmation)
        self.assertIn({'architecture': 'residual_derived_without_coordinates', 'sampling_arm': 'natural'}, confirmation)
        with self.assertRaisesRegex(ValueError, '64-fit'):
            rank_refinement(scores.iloc[:-1], candidates)

    def test_worker_uses_refined_training_and_persists_matched_stage_b_comparison(self):
        import joblib
        from scripts import run_rf_refinement as runner
        from scripts.run_rf_stage_a import finish_folder, verify_folder
        from src.revision.build_daily_features import atomic_json, sha256_file
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        specs = architectures(protocol); name = 'residual_derived_without_coordinates'; spec = specs[name]
        features = protocol['feature_sets']['derived_with_coordinates']; ids = [features.index(f) for f in spec['features']]
        rng = np.random.default_rng(318); X = rng.normal(size=(80, 42)).astype('f4'); cams_idx = features.index('cams_aod550')
        y = X[:, cams_idx].astype('f8') + X[:, 11]**2-.3; tx = rng.normal(size=(12, 42)).astype('f4')
        ty = tx[:, cams_idx].astype('f8') + tx[:, 11]**2-.3
        setting = {'id': 'fixture', 'n_estimators': 7, 'max_depth': 4, 'min_samples_leaf': 2, 'max_samples': .75, 'max_features': .5, 'bootstrap': True}
        params = {k:v for k,v in setting.items() if k != 'id'}
        cases = pd.DataFrame({'date': ['2017-01-15']*4, 'case_id': ['c', 'w', 'circle', 'empty'],
                              'arm': ['calendar', 'weather', 'circle', 'circle'], 'N': [40, 400, 4, 0],
                              'n_256': [4, 4, 4, 0], 'ipw_256': [10., 100., 1., np.nan]})
        links = pd.DataFrame({'eval_row': np.arange(12), 'case_row': np.repeat([0, 1, 2], 4)})
        (PROJECT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT / 'tmp') as tmp:
            root = Path(tmp); a = root/'a'; b = root/'b'; out = root/'new'; at = a/'matrices/.primary.partial'; at.mkdir(parents=True)
            np.save(at/'eval_X.npy', tx); np.save(at/'eval_y.npy', ty)
            cases.to_parquet(at/'cases.parquet', index=False); links.to_parquet(at/'links.parquet', index=False)
            finish_folder(at, a/'matrices/primary', {'signature': 'a'}); eval_hash = sha256_file(a/'matrices/primary/manifest.json')
            for arm in ('natural', 'enriched_ipw'):
                kind = 'natural' if arm == 'natural' else 'enriched'; key = 'primary__'+kind
                wt = np.full(80, 1/40) if arm == 'natural' else np.tile(np.r_[np.full(20, .8/20), np.full(20, .2/20)], 2)
                folder = out/'matrices'/('.'+key+'.partial'); folder.mkdir(parents=True)
                np.save(folder/'train_X.npy', X); np.save(folder/'train_y.npy', y)
                np.save(folder/('train_weight.npy' if arm == 'natural' else 'weight_ipw.npy'), wt)
                finish_folder(folder, out/'matrices'/key, {'signature': 'new'})
                mid = 'primary__'+name+'__'+arm
                oldmodel = RandomForestRegressor(**params, random_state=42, n_jobs=1)
                oldmodel.fit(X[:40, ids], y[:40]-X[:40, cams_idx], sample_weight=np.full(40, 1/20))
                oldpred = oldmodel.predict(tx[:, ids])+tx[:, cams_idx].astype('f8')
                oldstats = case_statistics(ty, oldpred, links, cases, mid); oldscore, oldrisk, _ = score_cases(oldstats, mid)
                olddir = b/'models'/('.'+mid+'.partial'); olddir.mkdir(parents=True)
                oldstats.to_parquet(olddir/'case_metrics.parquet', index=False); oldrisk.to_parquet(olddir/'date_mse.parquet')
                atomic_json(olddir/'summary.json', {**oldscore, 'evaluation_manifest_sha256': eval_hash})
                finish_folder(olddir, b/'models'/mid, {'signature': 'b'})
                plan = {'signature': 'new', 'stage_a_signature': 'a', 'stage_b_signature': 'b', 'architectures': specs,
                        'feature_names': features, 'common_setting': setting, 'rf_defaults_explicit': {}, 'seed': 42,
                        'development_dates': ['2010-01-01', '2010-01-02'], 'environment': {'fixture': True},
                        'stage_a_matrix_sha256': {'primary': eval_hash}, 'stage_b_model_sha256': {mid: sha256_file(b/'models'/mid/'manifest.json')}}
                runner.STATE = {'plan': plan, 'a': a, 'b': b, 'out': out}
                result = runner.model_work(('primary', name, arm, 1)); folder = out/'models'/mid; verify_folder(folder, 'new')
                pred = np.load(folder/'predictions.npy'); bundle = joblib.load(folder/'bundle.joblib')
                oracle = RandomForestRegressor(**params, random_state=42, n_jobs=1)
                oracle.fit(X[:, ids], y-X[:, cams_idx], sample_weight=wt)
                np.testing.assert_array_equal(pred, oracle.predict(tx[:, ids])+tx[:, cams_idx].astype('f8'))
                self.assertEqual(bundle['metadata']['sampling_cap'], 1024)
                self.assertEqual(bundle['metadata']['train_rows'], 80)
                paired = pd.read_parquet(folder/'training_size_date_mse.parquet')
                expected_new = (np.mean((pred[:4]-ty[:4])**2)+np.mean((pred[4:8]-ty[4:8])**2))/2
                expected_old = (np.mean((oldpred[:4]-ty[:4])**2)+np.mean((oldpred[4:8]-ty[4:8])**2))/2
                self.assertAlmostEqual(paired.stage_b_256.iloc[0], expected_old)
                self.assertAlmostEqual(paired.refinement_1024.iloc[0], expected_new)
                self.assertAlmostEqual(bundle['metadata']['training_size_comparison']['rmse_difference_1024_minus_256'], np.sqrt(expected_new)-np.sqrt(expected_old))


if __name__ == '__main__':
    unittest.main()
