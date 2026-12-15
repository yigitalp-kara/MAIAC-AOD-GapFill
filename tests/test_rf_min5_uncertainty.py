import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from src.revision.rf_min5_uncertainty import POOLS, catalogue, contrast_catalogue, append_contexts
from src.revision.rf_paired_uncertainty import draw_indices, bootstrap_risks, interval_tables
from src.revision.build_daily_features import atomic_json, sha256_file
from src.revision.rf_stage_a import score_cases
from scripts.run_rf_stage_a import finish_folder, verify_folder
from scripts import run_rf_min5_uncertainty as runner
from tests.test_balanced_statistics import example


def models():
    return [dict(result_id=f'n{native}__{pool}__arch{arch}__{arm}', pool=pool,
        architecture=f'arch{arch}', sampling_arm=arm, training_minimum_native=native)
        for pool in POOLS for native in (1, 5) for arch in range(8 if native == 1 else 2)
        for arm in (['natural', 'enriched_ipw'] if native == 1 else ['natural'])]


class Min5UncertaintyTests(unittest.TestCase):
    def test_full_catalogue_all_pairs_and_matched_sign_without_duplicate(self):
        meta = catalogue(models()); pairs = contrast_catalogue(meta)
        self.assertEqual(len(meta), 100); self.assertEqual(len(pairs), 950)
        self.assertEqual(pairs.groupby('pool').size().tolist(), [190]*5)
        lookup = meta.set_index('result_id')
        self.assertFalse(pairs.duplicated(['candidate', 'reference']).any())
        selected = pairs[pairs.matched_training_native5_minus_native1]
        self.assertEqual(len(selected), 10)
        for row in selected.itertuples():
            c, r = lookup.loc[row.candidate], lookup.loc[row.reference]
            self.assertEqual((c.training_minimum_native, r.training_minimum_native), (5, 1))
            self.assertEqual((c.pool, c.architecture, c.sampling_arm), (r.pool, r.architecture, r.sampling_arm))

    def test_catalogue_is_invariant_to_model_order_and_rejects_missing_or_duplicate(self):
        a = catalogue(models()); b = catalogue(models()[::-1])
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(contrast_catalogue(a), contrast_catalogue(b))
        for bad in (models()[:-1], models()[:-1]+models()[:1]):
            with self.assertRaises(ValueError): catalogue(bad)
        bad = models()
        for m in bad:
            if m['training_minimum_native'] == 5: m['architecture'] = 'unmatched'
        with self.assertRaises(ValueError): catalogue(bad)

    def test_four_contexts_average_mse_not_rmse_and_preserve_common_draws(self):
        meta = catalogue(models()); rawmeta = meta[meta.source_kind.ne('derived')]
        dates = pd.date_range('2017-01-15', periods=35).strftime('%Y-%m-%d').tolist()
        raw = pd.DataFrame(np.random.default_rng(5).uniform(.001, 2, (35, 80)), index=dates, columns=rawmeta.result_id)
        full = append_contexts(raw, meta, dates)
        indices, _ = draw_indices(dates, 'moving_block_28_days', 17, 12)
        point, samples = bootstrap_risks(full, indices)
        for i, row in enumerate(meta.to_dict('records')):
            if row['source_kind'] == 'derived':
                oracle = np.array([np.sqrt(raw[row['member_ids']].to_numpy()[draw].mean()) for draw in indices])
                np.testing.assert_allclose(samples[:, i], oracle, rtol=1e-14, atol=1e-15)
        tables, pairs = interval_tables(point, samples, meta, contrast_catalogue(meta), 'moving_block_28_days')
        self.assertEqual(len(pairs), 950); self.assertFalse(pairs.multiplicity_adjusted.any())
        positions = {k:i for i,k in enumerate(meta.result_id)}
        for row in pairs[pairs.matched_training_native5_minus_native1].itertuples():
            c, r = positions[row.candidate], positions[row.reference]
            np.testing.assert_allclose([row.ci95_lower, row.ci95_upper], np.quantile(samples[:, c]-samples[:, r], [.025, .975]))

    def test_missing_calendar_identity_and_risks_are_rejected(self):
        meta = catalogue(models()); base = meta[meta.source_kind.ne('derived')]
        dates = ['2017-01-15', '2017-01-16']; raw = pd.DataFrame(1., index=dates, columns=base.result_id)
        for bad in (raw.iloc[:, :-1], raw.iloc[::-1], raw.iloc[:1]):
            with self.assertRaises(ValueError): append_contexts(bad, meta, dates)
        for value in (np.nan, np.inf, -1):
            bad = raw.copy(); bad.iloc[0, 0] = value
            with self.assertRaises(ValueError): append_contexts(bad, meta, dates)

    def test_risk_worker_retains_empty_cases_rejects_changed_population_and_hash(self):
        stats = example(); stats = stats[stats.model.eq('A')].reset_index(drop=True)
        stats['N'] = stats.weight_sum.astype(int); stats['n_256'] = stats.target_rows
        stats['ipw_256'] = np.divide(stats.N, stats.n_256, out=np.full(len(stats), np.nan), where=stats.n_256 > 0)
        stats['minimum_native'] = 5
        canonical = stats[['case_id', 'date', 'arm', 'N', 'n_256', 'ipw_256', 'minimum_native']].copy()
        score, risks, coverage = score_cases(stats, 'A')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'source'; temp = root/'.source.partial'; temp.mkdir()
            for name, frame in [('case_metrics', stats), ('date_mse', risks), ('coverage', coverage)]: frame.to_parquet(temp/(name+'.parquet'))
            atomic_json(temp/'summary.json', score); finish_folder(temp, src, {'signature':'source-fixture'})
            record = dict(metadata=dict(result_id='fixture', pool='primary'), folder=str(src), raw_model_id='A',
                manifest_sha256=sha256_file(src/'manifest.json'), source_signature='source-fixture',
                consumed_names=['case_metrics.parquet', 'date_mse.parquet', 'coverage.parquet', 'summary.json'],
                expected_rmse=score['balanced_rmse'], cache_key='item_000')
            runner.STATE = dict(plan={'signature':'fixture', 'dates':risks.index.tolist()}, out=root/'out', cases={'primary':canonical})
            runner.prepare_risk(record); dest = root/'out/cache/item_000'; verify_folder(dest, 'fixture')
            np.testing.assert_array_equal(pd.read_parquet(dest/'date_mse.parquet')['fixture'], [4.,16.])
            self.assertEqual(json.loads((dest/'audit.json').read_text())['empty_cases_all_arms'], 2)
            runner.STATE['cases']['primary'] = canonical.copy(); runner.STATE['cases']['primary'].iloc[0, 3] += 1
            with self.assertRaisesRegex(ValueError, 'populations'): runner.prepare_risk(dict(record, cache_key='item_001'))
            stats.iloc[0, stats.columns.get_loc('weighted_sse')] += 1; stats.to_parquet(src/'case_metrics.parquet')
            with self.assertRaisesRegex(ValueError, 'Consumed source file changed'): runner.prepare_risk(dict(record, cache_key='item_002'))
