import json
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.rf_stage_a import POOLS, ANCHORS, case_statistics, score_cases
from src.revision.rf_stage_b import architectures
from src.revision.rf_refinement import rank_refinement
from src.revision.rf_seed_confirmation import verified_candidates, paired_seed_risk, summarize_seeds
from scripts import run_rf_seed_confirmation as runner
from scripts.run_rf_stage_a import finish_folder, verify_folder

PROJECT = Path(__file__).resolve().parents[1]


class SeedConfirmationTests(unittest.TestCase):
    def selection(self):
        protocol = json.loads((PROJECT / 'config/expanded_tuning_protocol_v1.json').read_text())
        candidates = [{'architecture': name, 'sampling_arm': arm}
                      for name in architectures(protocol) for arm in ('natural', 'enriched_ipw')]
        scores = pd.DataFrame([{**c, 'pool': p, 'balanced_mse': i+1.}
                              for i, c in enumerate(candidates) for p in POOLS])
        _, selected = rank_refinement(scores, candidates)
        recorded = {'candidates': selected, 'training_cap': 1024, 'pools': list(POOLS),
                    'seeds': [42, 1729, 20261206], 'existing_seed': 42, 'pending_seeds': [1729, 20261206],
                    'production_selection': False}
        return candidates, scores, recorded

    def test_selection_requires_complete_results_and_retains_natural_anchors(self):
        candidates, scores, recorded = self.selection()
        self.assertEqual(len(verified_candidates(scores, candidates, recorded)), 4)
        for anchor in ANCHORS:
            self.assertIn({'architecture': anchor, 'sampling_arm': 'natural'}, recorded['candidates'])
        with self.assertRaisesRegex(ValueError, '64-fit'):
            verified_candidates(scores.iloc[:-1], candidates, recorded)
        changed = deepcopy(recorded); changed['candidates'][-1] = changed['candidates'][0]
        with self.assertRaisesRegex(ValueError, 'candidates differ'):
            verified_candidates(scores, candidates, changed)
        changed = deepcopy(recorded); changed['pending_seeds'] = [17, 23]
        with self.assertRaisesRegex(ValueError, 'scope differs'):
            verified_candidates(scores, candidates, changed)
        scores.loc[0, 'balanced_mse'] = -1
        with self.assertRaisesRegex(ValueError, 'Negative'):
            verified_candidates(scores, candidates, recorded)

    def test_seed_pairing_preserves_cases_dates_and_difference_of_root_means(self):
        cases = pd.DataFrame({'date': ['2017-01-15', '2018-01-15'], 'case_id': ['a', 'a'], 'N': [100, 200]})
        old = pd.DataFrame({'old': [1., 9.]}, index=pd.Index(cases.date, name='date'))
        new = pd.DataFrame({'new': [4., 4.]}, index=old.index)
        paired, score = paired_seed_risk(cases, new, cases.copy(), old, 'new', 'old', 1729, list(cases))
        self.assertEqual(list(paired), ['seed_42', 'seed_1729'])
        self.assertAlmostEqual(score['rmse_difference_from_seed_42'], 2-np.sqrt(5))
        changed = cases.copy(); changed.loc[0, 'N'] += 1
        with self.assertRaisesRegex(ValueError, 'case populations'):
            paired_seed_risk(changed, new, cases, old, 'new', 'old', 1729, list(cases))
        with self.assertRaisesRegex(ValueError, 'scoring dates'):
            paired_seed_risk(cases, new.iloc[::-1], cases, old, 'new', 'old', 1729, list(cases))
        new.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Invalid paired'):
            paired_seed_risk(cases, new, cases, old, 'new', 'old', 1729, list(cases))

    def test_seed_summary_has_equal_context_weights_and_no_seed_selection(self):
        candidates = [{'architecture': a, 'sampling_arm': 'natural'} for a in ANCHORS]
        rows = [{**c, 'pool': p, 'seed': seed, 'balanced_mse': float((i+1)**2*(j+1)),
                 'balanced_rmse': float((i+1)*np.sqrt(j+1))}
                for c in candidates for i, seed in enumerate((42, 1729, 20261206)) for j, p in enumerate(POOLS)]
        scores = pd.DataFrame(rows); contexts, sensitivity = summarize_seeds(scores, candidates)
        self.assertEqual(len(contexts), 6); self.assertEqual(len(sensitivity), 2)
        self.assertAlmostEqual(sensitivity.iloc[0].mean_seed_rmse, 2*np.sqrt(2.5))
        self.assertAlmostEqual(sensitivity.iloc[0].sqrt_mean_seed_mse, np.sqrt(2.5*14/3))
        self.assertFalse(sensitivity.ensemble_prediction_metric.any()); self.assertFalse(sensitivity.production_selection.any())
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize_seeds(scores.iloc[:-1], candidates)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            summarize_seeds(pd.concat([scores, scores.iloc[:1]]), candidates)
        scores.loc[0, 'balanced_rmse'] += 1
        with self.assertRaisesRegex(ValueError, 'RMSE and MSE'):
            summarize_seeds(scores, candidates)

    def test_source_gate_rejects_failure_missing_audit_and_partial_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            atomic_json(source/'status.json', {'state': 'running', 'model_fits_completed': 63})
            atomic_json(source/'completion_audit.json', {'state': 'passed'})
            self.assertFalse(runner.source_ready(source))
            atomic_json(source/'status.json', {'state': 'failed', 'error': 'fixture'})
            with self.assertRaisesRegex(RuntimeError, 'Refinement failed: fixture'):
                runner.source_ready(source)
            atomic_json(source/'status.json', {'state': 'complete_and_audited'})
            self.assertTrue(runner.source_ready(source))
            (source/'completion_audit.json').unlink()
            with self.assertRaisesRegex(ValueError, 'no completion audit'):
                runner.source_ready(source)

    def test_runner_cannot_fit_before_completed_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source'; source.mkdir(); out = Path(tmp)/'out'
            atomic_json(source/'status.json', {'state': 'running'})
            registration = {'design': {'refinement_source': str(source)}, 'signature': 'fixture'}
            with patch.object(runner, 'register', return_value=registration), patch.object(runner, 'make_plan') as plan:
                with self.assertRaisesRegex(RuntimeError, 'partial results cannot select'):
                    runner.main(PROJECT/'config/rf_seed_confirmation_v1.json', out)
                plan.assert_not_called()
            self.assertFalse((out/'models').exists()); self.assertFalse((out/'plan.json').exists())
            self.assertEqual(json.loads((out/'status.json').read_text())['state'], 'failed')

    def test_background_dependency_wait_wakes_only_after_source_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source'; source.mkdir(); out = Path(tmp)/'out'
            atomic_json(source/'status.json', {'state': 'running'})
            registration = {'design': {'refinement_source': str(source)}, 'signature': 'fixture'}
            plan = {'fit_budget': 16, 'reused_seed_42_models': 8, 'candidates': [], 'signature': 'plan'}
            def finish(_):
                self.assertFalse((out/'plan.json').exists())
                self.assertEqual(json.loads((out/'status.json').read_text())['stage'], 'waiting_for_completed_refinement')
                atomic_json(source/'completion_audit.json', {'state': 'passed'})
                atomic_json(source/'status.json', {'state': 'complete_and_audited'})
            with patch.object(runner, 'register', return_value=registration), patch.object(runner.time, 'sleep', side_effect=finish) as sleep:
                with patch.object(runner, 'make_plan', return_value=plan) as make, patch.object(runner, 'verify_sources') as verify:
                    runner.main(PROJECT/'config/rf_seed_confirmation_v1.json', out, wait_for_refinement=True, prepare_only=True)
                    make.assert_called_once(); verify.assert_called_once(); sleep.assert_called_once_with(30)
            self.assertEqual(json.loads((out/'status.json').read_text())['state'], 'prepared_and_audited')
            self.assertFalse((out/'models').exists())

    def test_complete_source_plan_recomputes_selection_and_rejects_changed_results(self):
        if not (Path(__file__).resolve().parents[1] / 'results/rebuild_2026_12_07/rf_refinement_v1/plan.json').is_file():
            self.skipTest('Requires the generated rf_refinement_v1 study plan')
        design = json.loads((PROJECT/'config/rf_seed_confirmation_v1.json').read_text())
        cp = json.loads((PROJECT/design['refinement_source']/'plan.json').read_text())
        (PROJECT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            root = Path(tmp); source = root/'source'; source.mkdir()
            atomic_json(source/'plan.json', cp)
            design['refinement_source'] = str(source.relative_to(PROJECT))
            config = root/'config.json'; atomic_json(config, design)
            scores = pd.DataFrame([{**c, 'pool': p, 'balanced_mse': i+1.}
                                   for i, c in enumerate(cp['candidates']) for p in POOLS])
            ranking, selected = rank_refinement(scores, cp['candidates'])
            scores.to_parquet(source/'model_scores.parquet', index=False)
            ranking.to_parquet(source/'candidate_ranking.parquet', index=False)
            pd.DataFrame({'fixture': [True]}).to_parquet(source/'training_size_comparisons.parquet', index=False)
            atomic_json(source/'confirmation_candidates.json', {'candidates': selected, 'training_cap': 1024,
                'pools': list(POOLS), 'seeds': [42, 1729, 20261206], 'existing_seed': 42,
                'pending_seeds': [1729, 20261206], 'production_selection': False})
            models = {}; matrices = {}
            for c in cp['candidates']:
                for p in POOLS:
                    mid = p+'__'+c['architecture']+'__'+c['sampling_arm']
                    folder = source/'models'/mid; folder.mkdir(parents=True)
                    atomic_json(folder/'manifest.json', {'signature': cp['signature'], 'synthetic_fixture': True})
                    models[mid] = sha256_file(folder/'manifest.json')
            for p in POOLS:
                for kind in ('natural', 'enriched'):
                    key = p+'__'+kind; folder = source/'matrices'/key; folder.mkdir(parents=True)
                    atomic_json(folder/'manifest.json', {'signature': cp['signature'], 'synthetic_fixture': True})
                    matrices[key] = sha256_file(folder/'manifest.json')
            outputs = ['model_scores.parquet', 'candidate_ranking.parquet', 'training_size_comparisons.parquet', 'confirmation_candidates.json']
            atomic_json(source/'cache_audit.json', {'state': 'passed', 'checks': {'synthetic_fixture': True},
                'signature': cp['signature'], 'matrix_manifest_sha256': matrices})
            atomic_json(source/'summary.json', {'state': 'complete', 'fits': 64, 'candidates': 16,
                'signature': cp['signature'], 'training_cap': 1024, 'evaluation_cap': 256,
                'production_model_selected': False, 'common_rf_setting': cp['common_setting'],
                'output_sha256': {n: sha256_file(source/n) for n in outputs}, 'model_manifest_sha256': models})
            atomic_json(source/'completion_audit.json', {'state': 'passed', 'checks': {'synthetic_fixture': True},
                'summary_sha256': sha256_file(source/'summary.json')})
            atomic_json(source/'status.json', {'state': 'complete_and_audited'})
            registration = runner.register(config); plan = runner.make_plan(registration)
            self.assertEqual(plan['candidates'], selected)
            self.assertEqual(plan['fit_budget'], len(selected)*8)
            self.assertEqual(plan['reused_seed_42_models'], len(selected)*4)
            self.assertEqual(plan['training_matrix_sha256'], matrices)
            self.assertEqual(plan['signature'], runner.signature({k: v for k, v in plan.items() if k != 'signature'}))
            scores.loc[0, 'balanced_mse'] += 1
            scores.to_parquet(source/'model_scores.parquet', index=False)
            with self.assertRaisesRegex(ValueError, 'Refinement output changed'):
                runner.make_plan(registration)

    def test_model_worker_matches_independent_sklearn_for_both_targets_arms_and_seeds(self):
        protocol = json.loads((PROJECT/'config/expanded_tuning_protocol_v1.json').read_text()); specs = architectures(protocol)
        features = protocol['feature_sets']['derived_with_coordinates']; cams = features.index('cams_aod550')
        rng = np.random.default_rng(884); X = rng.normal(size=(100, 42)).astype('f4'); tx = rng.normal(size=(16, 42)).astype('f4')
        y = X[:, cams].astype('f8') + X[:, 11].astype('f8')**2-.4
        ty = tx[:, cams].astype('f8') + tx[:, 11].astype('f8')**2-.4
        setting = {'id': 'fixture', 'n_estimators': 7, 'max_depth': 4, 'min_samples_leaf': 2,
                   'max_samples': .75, 'max_features': .5, 'bootstrap': True}
        params = {k: v for k, v in setting.items() if k != 'id'}
        cases = pd.DataFrame({'date': ['2017-01-15']*5, 'case_id': ['c', 'w', 'w2', 'circle', 'empty'],
                              'arm': ['calendar', 'weather', 'weather', 'circle', 'circle'], 'N': [40, 400, 80, 4, 0],
                              'n_256': [4, 4, 4, 4, 0], 'ipw_256': [10., 100., 20., 1., np.nan]})
        links = pd.DataFrame({'eval_row': np.arange(16), 'case_row': np.repeat([0, 1, 2, 3], 4)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a'; source = root/'source'; out = root/'out'
            at = a/'matrices/.primary.partial'; at.mkdir(parents=True)
            np.save(at/'eval_X.npy', tx); np.save(at/'eval_y.npy', ty)
            cases.to_parquet(at/'cases.parquet', index=False); links.to_parquet(at/'links.parquet', index=False)
            finish_folder(at, a/'matrices/primary', {'signature': 'a'}); ah = sha256_file(a/'matrices/primary/manifest.json')
            plan = {'signature': 'new', 'refinement_signature': 'source', 'stage_a_signature': 'a', 'architectures': specs,
                    'feature_names': features, 'common_setting': setting, 'rf_defaults_explicit': {},
                    'pending_seeds': [1729, 20261206], 'training_matrix_sha256': {}, 'refinement_model_sha256': {},
                    'stage_a_matrix_sha256': {'primary': ah}, 'development_dates': ['2010-01-01', '2010-01-02'],
                    'environment': {'fixture': True}}
            for arm in ('natural', 'enriched_ipw'):
                kind = 'natural' if arm == 'natural' else 'enriched'; key = 'primary__'+kind
                wt = np.full(100, 1/50) if arm == 'natural' else np.tile(np.r_[np.full(25, .8/25), np.full(25, .2/25)], 2)
                folder = source/'matrices'/('.'+key+'.partial'); folder.mkdir(parents=True)
                np.save(folder/'train_X.npy', X); np.save(folder/'train_y.npy', y)
                np.save(folder/('train_weight.npy' if arm == 'natural' else 'weight_ipw.npy'), wt)
                finish_folder(folder, source/'matrices'/key, {'signature': 'source'})
                mh = sha256_file(source/'matrices'/key/'manifest.json'); plan['training_matrix_sha256'][key] = mh
                for name in ('direct_raw_with_coordinates', 'residual_derived_without_coordinates'):
                    spec = specs[name]; indices = [features.index(f) for f in spec['features']]
                    target = y if spec['target'] == 'direct' else y-X[:, cams].astype('f8')
                    base_id = 'primary__'+name+'__'+arm
                    old = RandomForestRegressor(**params, random_state=42, n_jobs=1).fit(X[:, indices], target, sample_weight=wt)
                    oldpred = old.predict(tx[:, indices])
                    if spec['target'] == 'residual':
                        oldpred += tx[:, cams].astype('f8')
                    oldstats = case_statistics(ty, oldpred, links, cases, base_id); oldscore, oldrisk, _ = score_cases(oldstats, base_id)
                    folder = source/'models'/('.'+base_id+'.partial'); folder.mkdir(parents=True)
                    oldstats.to_parquet(folder/'case_metrics.parquet', index=False); oldrisk.to_parquet(folder/'date_mse.parquet')
                    atomic_json(folder/'summary.json', {**oldscore, 'evaluation_manifest_sha256': ah, 'training_manifest_sha256': mh})
                    finish_folder(folder, source/'models'/base_id, {'signature': 'source'})
                    plan['refinement_model_sha256'][base_id] = sha256_file(source/'models'/base_id/'manifest.json')
                    before = {str(p): sha256_file(p) for parent in (source, a) for p in parent.rglob('*') if p.is_file()}
                    runner.STATE = {'plan': plan, 'source': source, 'a': a, 'out': out}
                    for seed in (1729, 20261206):
                        result = runner.model_work(('primary', name, arm, seed, 1)); folder = out/'models'/result['model_id']
                        verify_folder(folder, 'new'); prediction = np.load(folder/'predictions.npy'); bundle = joblib.load(folder/'bundle.joblib')
                        oracle = RandomForestRegressor(**params, random_state=seed, n_jobs=1).fit(X[:, indices], target, sample_weight=wt)
                        expected = oracle.predict(tx[:, indices])
                        if spec['target'] == 'residual':
                            expected += tx[:, cams].astype('f8')
                        np.testing.assert_array_equal(prediction, expected)
                        self.assertEqual(bundle['model'].random_state, seed)
                        self.assertEqual(bundle['metadata']['sampling_cap'], 1024)
                        self.assertEqual(bundle['metadata']['train_rows'], 100)
                        paired = pd.read_parquet(folder/'paired_seed_date_mse.parquet')
                        err = (prediction-ty)**2
                        expected_mse = (err[:4].mean()+(err[4:8].mean()+err[8:12].mean())/2)/2
                        self.assertAlmostEqual(paired['seed_'+str(seed)].iloc[0], expected_mse)
                        self.assertAlmostEqual(bundle['metadata']['seed_comparison']['rmse_difference_from_seed_42'],
                                               np.sqrt(expected_mse)-oldscore['balanced_rmse'])
                        with self.assertRaises(FileExistsError):
                            runner.model_work(('primary', name, arm, seed, 1))
                    self.assertEqual(before, {str(p): sha256_file(p) for parent in (source, a) for p in parent.rglob('*') if p.is_file()})
            with self.assertRaisesRegex(ValueError, 'Unregistered new seed'):
                runner.model_work(('primary', name, arm, 42, 1))

    def test_full_synthetic_execution_and_resume_preserve_source_and_reuse_seed_42(self):
        protocol = json.loads((PROJECT/'config/expanded_tuning_protocol_v1.json').read_text()); specs = architectures(protocol)
        features = protocol['feature_sets']['derived_with_coordinates']; cams = features.index('cams_aod550')
        candidates = [{'architecture': name, 'sampling_arm': 'natural'} for name in ANCHORS]
        rng = np.random.default_rng(732); X = rng.normal(size=(40, 42)).astype('f4'); tx = rng.normal(size=(8, 42)).astype('f4')
        y = X[:, 2].astype('f8')-X[:, 12].astype('f8')**2; ty = tx[:, 2].astype('f8')-tx[:, 12].astype('f8')**2
        weights = np.full(40, 1/20)
        setting = {'id': 'fixture', 'n_estimators': 3, 'max_depth': 3, 'min_samples_leaf': 2,
                   'max_samples': .75, 'max_features': .5, 'bootstrap': True}
        params = {k: v for k, v in setting.items() if k != 'id'}
        cases = pd.DataFrame({'date': ['2017-01-15']*3, 'case_id': ['c', 'w', 'empty'],
                              'arm': ['calendar', 'weather', 'circle'], 'N': [40, 400, 0],
                              'n_256': [4, 4, 0], 'ipw_256': [10., 100., np.nan]})
        links = pd.DataFrame({'eval_row': np.arange(8), 'case_row': np.repeat([0, 1], 4)})
        (PROJECT/'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=PROJECT/'tmp') as tmp:
            root = Path(tmp); a = root/'a'; source = root/'source'; out = root/'out'; source.mkdir()
            atomic_json(source/'status.json', {'state': 'complete_and_audited'})
            atomic_json(source/'completion_audit.json', {'state': 'passed'})
            plan = {'signature': 'fixture', 'candidates': candidates, 'fit_budget': 16, 'reused_seed_42_models': 8,
                    'refinement_source': str(source), 'refinement_signature': 'source',
                    'stage_a_source': str(a), 'stage_a_signature': 'a', 'stage_a_matrix_sha256': {},
                    'training_matrix_sha256': {}, 'refinement_model_sha256': {}, 'architectures': specs,
                    'feature_names': features, 'common_setting': setting, 'rf_defaults_explicit': {},
                    'seeds': [42, 1729, 20261206], 'pending_seeds': [1729, 20261206],
                    'development_dates': ['2010-01-01', '2010-01-02'], 'environment': {'synthetic_fixture': True},
                    'input_and_code_sha256': {}}
            for pool in POOLS:
                at = a/'matrices'/('.'+pool+'.partial'); at.mkdir(parents=True)
                np.save(at/'eval_X.npy', tx); np.save(at/'eval_y.npy', ty)
                cases.to_parquet(at/'cases.parquet', index=False); links.to_parquet(at/'links.parquet', index=False)
                finish_folder(at, a/'matrices'/pool, {'signature': 'a'})
                ah = sha256_file(a/'matrices'/pool/'manifest.json'); plan['stage_a_matrix_sha256'][pool] = ah
                for kind in ('natural', 'enriched'):
                    key = pool+'__'+kind; folder = source/'matrices'/('.'+key+'.partial'); folder.mkdir(parents=True)
                    np.save(folder/'train_X.npy', X); np.save(folder/'train_y.npy', y)
                    for name in (('train_weight',) if kind == 'natural' else ('weight_ipw', 'weight_enriched')):
                        np.save(folder/(name+'.npy'), weights)
                    finish_folder(folder, source/'matrices'/key, {'signature': 'source'})
                    plan['training_matrix_sha256'][key] = sha256_file(source/'matrices'/key/'manifest.json')
                for candidate in candidates:
                    name = candidate['architecture']; spec = specs[name]; indices = [features.index(f) for f in spec['features']]
                    mid = pool+'__'+name+'__natural'; target = y if spec['target'] == 'direct' else y-X[:, cams].astype('f8')
                    model = RandomForestRegressor(**params, random_state=42, n_jobs=1).fit(X[:, indices], target, sample_weight=weights)
                    pred = model.predict(tx[:, indices])
                    if spec['target'] == 'residual':
                        pred += tx[:, cams].astype('f8')
                    stats = case_statistics(ty, pred, links, cases, mid); score, risks, coverage = score_cases(stats, mid)
                    summary = {'model_id': mid, **candidate, 'pool': pool, **score, 'training_cap': 1024,
                               'evaluation_manifest_sha256': ah, 'training_manifest_sha256': plan['training_matrix_sha256'][pool+'__natural'],
                               'model_parameters': model.get_params(), 'feature_names': spec['features'], 'target_definition': spec['target'],
                               'fit_seconds': 0., 'inference_seconds': 0., 'train_rows': len(y), 'eval_rows': len(ty)}
                    folder = source/'models'/('.'+mid+'.partial'); folder.mkdir(parents=True)
                    np.save(folder/'predictions.npy', pred); joblib.dump({'model': model, 'metadata': summary}, folder/'bundle.joblib')
                    stats.to_parquet(folder/'case_metrics.parquet', index=False); risks.to_parquet(folder/'date_mse.parquet')
                    coverage.to_parquet(folder/'coverage.parquet'); atomic_json(folder/'summary.json', summary)
                    finish_folder(folder, source/'models'/mid, {'signature': 'source'})
                    plan['refinement_model_sha256'][mid] = sha256_file(source/'models'/mid/'manifest.json')
            before = {str(p): sha256_file(p) for parent in (a, source) for p in parent.rglob('*') if p.is_file()}
            registration = {'signature': 'fixture', 'design': {'refinement_source': str(source)}}
            # Only the admission plan is synthetic. Source verification, process
            # workers, persisted bundles, completion and resume run unmodified.
            with patch.object(runner, 'register', return_value=registration), patch.object(runner, 'make_plan', return_value=plan):
                runner.main(PROJECT/'config/rf_seed_confirmation_v1.json', out, workers=2, threads=1)
                status = json.loads((out/'status.json').read_text())
                self.assertEqual(status['state'], 'complete_and_audited'); self.assertEqual(status['model_fits_completed'], 16)
                score = pd.read_parquet(out/'model_scores.parquet')
                self.assertEqual(len(score), 24); self.assertEqual(int(score.reused.sum()), 8)
                self.assertEqual(set(score.seed), {42, 1729, 20261206})
                self.assertFalse(list((out/'models').glob('*__seed_42')))
                saved = {str(p): sha256_file(p) for p in out.rglob('*') if p.is_file() and p.name not in ('status.json', '.run.lock')}
                runner.main(PROJECT/'config/rf_seed_confirmation_v1.json', out, workers=1, threads=1)
                self.assertEqual(saved, {str(p): sha256_file(p) for p in out.rglob('*') if p.is_file() and p.name not in ('status.json', '.run.lock')})
            self.assertEqual(before, {str(p): sha256_file(p) for parent in (a, source) for p in parent.rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
