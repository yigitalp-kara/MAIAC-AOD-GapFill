import json
from pathlib import Path
import unittest
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.revision.rf_stage_a import POOLS
from src.revision.rf_stage_b import ARMS, architectures, enriched_block, fit_factorial, predict_factorial, rank_factorial

PROJECT = Path(__file__).resolve().parents[1]


class RFStageBTests(unittest.TestCase):
    def fixture(self):
        counts = [100, 0, 20, 70, 0, 6, 3, 1]
        allocation = [3, 0, 3, 3, 0, 3, 3, 1]
        values = [-.1, .3, .7, .1, .3, .7, .9, 1.7]
        rows = []
        for h, count in enumerate(counts):
            for rank in range(1, count + 1):
                rows.append({'date': '2010-01-01', 'orbit_token': '20100011000T', 'flat_grid_index': len(rows),
                             'maiac_aod': np.float32(values[h]), 'is_land': h in (3, 4, 5),
                             'cams_aod550': np.float32(.2), 'observed_native_pixels': 2,
                             'overpass_utc_ns': 0, 'training_sample': True, 'training_eligible': True,
                             'aod_stratum': h, 'rank_enriched_primary_n1': rank})
        source = pd.DataFrame(rows)
        sampling = {'natural': {'primary_n1': {'N': 200}}, 'enriched': {'primary_n1': {
            'N_h': counts, 'stage_n_h': {'screening': allocation}, 'phase_purged': False}}}
        return source, sampling

    def block(self, source, sampling, allowed=None, day='2010-01-01', cap=16):
        return enriched_block(source, sampling, 'primary', np.ones(200, bool) if allowed is None else allowed,
                              ['cams_aod550', 'is_land'], day, [2, 2, 2, 2, 2, 2, 2, 1], cap)

    def test_ipw_restores_population_mass_and_mean_with_negative_targets(self):
        source, sampling = self.fixture(); block, meta = self.block(source, sampling)
        self.assertEqual(len(block), 16); self.assertEqual(meta['N'], 200)
        np.testing.assert_array_equal(block.aod_stratum, [0]*3 + [2]*3 + [3]*3 + [5]*3 + [6]*3 + [7])
        np.testing.assert_allclose(block.weight_enriched, np.full(16, 1/16))
        expected = [100/3/200]*3 + [20/3/200]*3 + [70/3/200]*3 + [6/3/200]*3 + [3/3/200]*3 + [1/200]
        np.testing.assert_array_equal(block.weight_ipw, expected)
        self.assertAlmostEqual(float(np.sum(block.maiac_aod * block.weight_ipw)), float(source.maiac_aod.astype('f8').mean()))
        self.assertGreater(abs(float(np.sum(block.maiac_aod*block.weight_enriched))-float(source.maiac_aod.mean())), .1)
        self.assertLess(block.maiac_aod.min(), 0)

    def test_guards_for_quota_rank_stratum_geography_and_year(self):
        source, sampling = self.fixture()
        with self.assertRaisesRegex(ValueError, 'year forbidden'):
            self.block(source, sampling, day='2022-01-01')
        allowed = np.ones(200, bool); allowed[0] = False
        with self.assertRaisesRegex(ValueError, 'geographic'):
            self.block(source, sampling, allowed)
        with self.assertRaisesRegex(ValueError, 'rank differs'):
            self.block(source.iloc[1:], sampling)
        altered = source.copy(); altered.loc[0, 'maiac_aod'] = .7
        with self.assertRaisesRegex(ValueError, 'stratum assignment'):
            self.block(altered, sampling)
        sampling['enriched']['primary_n1']['stage_n_h']['screening'][0] = 4
        with self.assertRaisesRegex(ValueError, 'Quota'):
            self.block(source, sampling)

    def test_empty_and_small_populations_preserved(self):
        source, sampling = self.fixture()
        sampling['enriched']['primary_n1']['stage_n_h']['screening'] = sampling['enriched']['primary_n1']['N_h']
        block, _ = self.block(source, sampling, cap=256)
        self.assertEqual(len(block), 200)
        np.testing.assert_array_equal(block.weight_ipw, block.weight_enriched)
        sampling['natural']['primary_n1']['N'] = 0
        sampling['enriched']['primary_n1'].update(N_h=[0]*8, stage_n_h={'screening': [0]*8})
        block, meta = self.block(source.iloc[:0], sampling)
        self.assertEqual(len(block), 0); self.assertEqual(meta['n'], 0)
        self.assertIn('weight_ipw', block)

    def test_all_eight_architectures_match_independent_weighted_fits(self):
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        designs = architectures(protocol); self.assertEqual(len(designs), 8)
        features = protocol['feature_sets']['derived_with_coordinates']
        rng = np.random.default_rng(71); X = rng.normal(size=(90, len(features))).astype('f4')
        cams = X[:, features.index('cams_aod550')]; y = cams.astype('f8') + X[:, 11]**2 - .3
        w = np.r_[np.full(30, 1/30), np.full(60, 1/60)]
        setting = {'id': 'fixture', 'n_estimators': 7, 'max_depth': 4, 'min_samples_leaf': 2,
                   'max_samples': .75, 'max_features': .5, 'bootstrap': True}
        for name, spec in designs.items():
            model, indices = fit_factorial(X, y, cams, w, features, spec, setting, {}, 42, 1)
            expected_ids = [features.index(f) for f in protocol['feature_sets'][spec['feature_set']]]
            oracle = RandomForestRegressor(**{k:v for k,v in setting.items() if k != 'id'}, random_state=42, n_jobs=1)
            oracle.fit(X[:, expected_ids], y-cams if spec['target'] == 'residual' else y, sample_weight=w)
            expected = oracle.predict(X[:, expected_ids]) + (cams.astype('f8') if spec['target'] == 'residual' else 0)
            np.testing.assert_array_equal(predict_factorial(model, X, cams, indices, spec['target']), expected)
            changed = X.copy(); excluded = sorted(set(range(len(features)))-set(expected_ids)); changed[:, excluded] += 1000
            np.testing.assert_array_equal(predict_factorial(model, changed, cams, indices, spec['target']), expected)
            self.assertIn('is_land', spec['features'])

    def test_ranking_requires_complete_factorial_and_selects_nonnatural_by_four_context_mean(self):
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        names = architectures(protocol)
        scores = pd.DataFrame([{'pool': p, 'architecture': a, 'sampling_arm': arm,
                                'balanced_mse': {'natural': 1., 'enriched': 2., 'enriched_ipw': 1.5}[arm]}
                               for p in POOLS for a in names for arm in ARMS])
        ranking, refinement = rank_factorial(scores, names)
        self.assertEqual(len(ranking), 24); self.assertEqual(len(refinement), 16)
        self.assertEqual({r['sampling_arm'] for r in refinement}, {'natural', 'enriched_ipw'})
        scores.loc[(scores.pool == 'east') & (scores.sampling_arm == 'enriched_ipw'), 'balanced_mse'] = 10.
        _, refinement = rank_factorial(scores, names)
        self.assertEqual({r['sampling_arm'] for r in refinement}, {'natural', 'enriched'})
        with self.assertRaisesRegex(ValueError, '96-context'):
            rank_factorial(scores.iloc[:-1], names)
        scores.loc[0, 'balanced_mse'] = np.nan
        with self.assertRaisesRegex(ValueError, '96-context'):
            rank_factorial(scores, names)

    def test_model_worker_persists_same_evaluation_and_restorable_bundles_for_three_arms(self):
        import joblib
        from scripts import run_rf_stage_b as runner
        from scripts.run_rf_stage_a import finish_folder, verify_folder
        from src.revision.build_daily_features import sha256_file
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        features = protocol['feature_sets']['derived_with_coordinates']
        specs = architectures(protocol); name = 'direct_raw_without_coordinates'
        rng = np.random.default_rng(813); X = rng.normal(size=(80, 42)).astype('f4')
        y = (X[:, 1].astype('f8') + X[:, 11]**2 - .5); tx = rng.normal(size=(12, 42)).astype('f4')
        ty = tx[:, 1].astype('f8') + tx[:, 11]**2 - .5
        uniform = np.r_[np.full(40, 1/40), np.full(40, 1/40)]
        ipw = np.tile(np.r_[np.full(20, .8/20), np.full(20, .2/20)], 2)
        setting = {'id': 'fixture', 'n_estimators': 7, 'max_depth': 4, 'min_samples_leaf': 2,
                   'max_samples': .75, 'max_features': .5, 'bootstrap': True}
        cases = pd.DataFrame({'date': ['2017-01-15']*4, 'case_id': ['c', 'w', 'circle', 'empty'],
                              'arm': ['calendar', 'weather', 'circle', 'circle'],
                              'N': [40, 400, 4, 0], 'n_256': [4, 4, 4, 0], 'ipw_256': [10., 100., 1., np.nan]})
        links = pd.DataFrame({'eval_row': np.arange(12), 'case_row': np.repeat([0, 1, 2], 4)})
        (PROJECT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT / 'tmp') as tmp:
            root = Path(tmp); a = root / 'a'; out = root / 'b'; at = a / 'matrices/.primary.partial'; at.mkdir(parents=True)
            for key, value in {'train_X': X, 'train_y': y, 'train_weight': uniform, 'eval_X': tx, 'eval_y': ty}.items():
                np.save(at / (key + '.npy'), value)
            cases.to_parquet(at / 'cases.parquet', index=False); links.to_parquet(at / 'links.parquet', index=False)
            finish_folder(at, a / 'matrices/primary', {'signature': 'a'})
            bt = out / 'matrices/.primary.partial'; bt.mkdir(parents=True)
            for key, value in {'train_X': X, 'train_y': y, 'weight_enriched': uniform, 'weight_ipw': ipw}.items():
                np.save(bt / (key + '.npy'), value)
            finish_folder(bt, out / 'matrices/primary', {'signature': 'b'})
            plan = {'signature': 'b', 'stage_a_signature': 'a', 'architectures': specs, 'feature_names': features,
                    'common_setting': setting, 'rf_defaults_explicit': {}, 'seed': 42,
                    'development_dates': ['2010-01-01', '2010-01-02'], 'environment': {'fixture': True},
                    'stage_a_matrix_sha256': {'primary': sha256_file(a / 'matrices/primary/manifest.json')}}
            runner.STATE = {'plan': plan, 'a': a, 'out': out}
            evaluation_hash = plan['stage_a_matrix_sha256']['primary']
            for arm in ARMS:
                result = runner.model_work(('primary', name, arm, 1))
                folder = out / 'models' / result['model_id']; verify_folder(folder, 'b')
                pred = np.load(folder / 'predictions.npy'); bundle = joblib.load(folder / 'bundle.joblib')
                ids = [features.index(f) for f in specs[name]['features']]
                oracle = RandomForestRegressor(**{k:v for k,v in setting.items() if k != 'id'}, random_state=42, n_jobs=1)
                oracle.fit(X[:, ids], y, sample_weight=ipw if arm == 'enriched_ipw' else uniform)
                np.testing.assert_array_equal(pred, oracle.predict(tx[:, ids]))
                np.testing.assert_array_equal(pred, bundle['model'].predict(tx[:, ids]))
                stats = pd.read_parquet(folder / 'case_metrics.parquet')
                for c in range(4):
                    rows = links.loc[links.case_row == c, 'eval_row'].tolist()
                    expected = sum(float(pred[i]-ty[i])**2 for i in rows) * (cases.N.iloc[c]/len(rows) if rows else 0)
                    self.assertAlmostEqual(stats.weighted_sse.iloc[c], expected)
                expected_risk = (np.mean((pred[:4]-ty[:4])**2) + np.mean((pred[4:8]-ty[4:8])**2))/2
                self.assertAlmostEqual(result['balanced_mse'], expected_risk)
                self.assertEqual(sha256_file(a / 'matrices/primary/manifest.json'), evaluation_hash)


if __name__ == '__main__':
    unittest.main()
