import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.revision.fusion_uncertainty import (POOLS, KEYS, catalogue, contrast_catalogue, fusion_id, audit_case_risks, append_contexts)
from src.revision.balanced_statistics import balanced_date_mse
from src.revision.rf_paired_uncertainty import draw_indices, bootstrap_risks, interval_tables
from src.revision.build_daily_features import atomic_json, sha256_file
from scripts.run_fusion_uncertainty import require_completion, table_digest, checked_day
from tests.test_balanced_statistics import example
PROJECT = Path(__file__).resolve().parents[1]


class FusionUncertaintyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (PROJECT / 'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').is_file():
            raise unittest.SkipTest('Requires the generated fusion_tuning_v2 study plan')
        cls.recipes = json.loads((PROJECT/'results/rebuild_2026_12_07/fusion_tuning_v2/plan.json').read_text())['recipes']
        cls.rfmeta = pd.read_parquet(PROJECT/'results/rebuild_2026_12_07/rf_paired_uncertainty_v1/catalogue.parquet')
        cls.meta = catalogue(cls.recipes, cls.rfmeta); cls.contrasts = contrast_catalogue(cls.recipes, cls.meta)

    def test_complete_identity_defined_scope_and_orientation(self):
        self.assertEqual(len(self.meta), 4590); self.assertEqual(len(self.contrasts), 121470)
        self.assertEqual(self.contrasts.family.eq('versus_all_rf_and_cams_references').sum(), 81000)
        self.assertEqual(self.contrasts.family.eq('versus_own_unchanged_rf').sum(), 4365)
        self.assertFalse(self.contrasts.duplicated(['candidate', 'reference', 'pool']).any())
        self.assertFalse((self.contrasts.candidate == self.contrasts.reference).any())
        self.assertEqual(self.meta[self.meta.kind != 'fusion'].groupby('pool').size().tolist(), [18]*5)

    def test_all_axis_pairs_change_only_declared_semantic_coordinate(self):
        lookup = {fusion_id(r['recipe'], p): r for r in self.recipes for p in (*POOLS, 'four_contexts')}
        counts = {}
        for row in self.contrasts[self.contrasts.family.str.startswith('axis_')].itertuples():
            factor = row.family[len('axis_'):]; c, r = lookup[row.candidate], lookup[row.reference]
            changed = [k for k in KEYS if c[k] != r[k]]
            self.assertEqual(changed, [factor]); self.assertGreater(c[factor], r[factor])
            counts[factor] = counts.get(factor, 0)+1
        self.assertEqual(counts, dict(base=4380, gate=3285, L=6660, aspect=4320, taper_end=2220, density_constant=4440))

    def test_component_contrasts_use_exact_same_gate_and_spatial_settings(self):
        lookup = {fusion_id(r['recipe'], p): r for r in self.recipes for p in (*POOLS, 'four_contexts')}
        families = ['fusion_added_to_same_gate', 'gate_added_to_same_fusion', 'versus_isotropic_spatial_only']
        for row in self.contrasts[self.contrasts.family.isin(families)].itertuples():
            c, r = lookup[row.candidate], lookup[row.reference]
            if row.family == 'fusion_added_to_same_gate':
                self.assertEqual((c['base'], c['gate']), (r['base'], r['gate'])); self.assertEqual(r['branch'], 'gate')
            elif row.family == 'gate_added_to_same_fusion':
                for k in ('base', 'L', 'aspect', 'taper_end', 'density_constant'): self.assertEqual(c[k], r[k])
                self.assertIsNone(r['gate']); self.assertEqual(r['branch'], 'fusion')
            else:
                self.assertIsNone(r['base']); self.assertEqual(r['aspect'], 1)
                for k in ('L', 'taper_end', 'density_constant'): self.assertEqual(c[k], r[k])

    def test_catalogue_independent_of_input_order_and_unrelated_score_columns(self):
        altered = self.rfmeta.iloc[::-1].copy(); altered['hypothetical_score'] = np.arange(len(altered))
        m = catalogue(self.recipes[::-1], altered); c = contrast_catalogue(self.recipes[::-1], m)
        self.assertEqual(table_digest(m), table_digest(self.meta)); pd.testing.assert_frame_equal(c, self.contrasts)
        with self.assertRaisesRegex(ValueError, 'references'): catalogue(self.recipes, self.rfmeta[self.rfmeta.result_id != self.meta.loc[self.meta.kind.ne('fusion'), 'result_id'].iloc[0]])

    def case_fixture(self):
        stats = example(); stats = stats[stats.date == '2017-01-15'].copy()
        stats['N'] = stats.weight_sum.astype(int); stats['n_256'] = stats.target_rows
        stats['ipw_256'] = np.divide(stats.N, stats.n_256, out=np.full(len(stats), np.nan), where=stats.n_256 > 0)
        stats['pool'] = 'primary'; stats['source_complete'] = True
        cols = ['case_id', 'date', 'arm', 'N', 'n_256', 'ipw_256', 'pool', 'source_complete']
        canonical = stats[stats.model == 'A'][cols].reset_index(drop=True)
        risks, coverage, _ = balanced_date_mse(stats, ['A', 'B'])
        return stats, canonical, risks, coverage

    def test_case_audit_reorders_by_identity_keeps_empty_cases_and_stress_separate(self):
        stats, canonical, risks, coverage = self.case_fixture()
        actual, cov, _ = audit_case_risks(stats.sample(frac=1, random_state=19), canonical, ['A', 'B'], risks, coverage)
        np.testing.assert_allclose(actual.to_numpy(), [[4., 16.]])
        self.assertEqual(cov.loc[('2017-01-15', 'weather'), 'nonempty_cases'], 1)
        self.assertEqual(cov.loc[('2017-01-15', 'weather'), 'registered_cases'], 2)

    def test_missing_targets_changed_weights_and_different_risks_fail(self):
        stats, canonical, risks, coverage = self.case_fixture()
        bad = stats.copy(); bad.iloc[0, bad.columns.get_loc('N')] += 1
        with self.assertRaisesRegex(ValueError, 'populations'): audit_case_risks(bad, canonical, ['A', 'B'], risks, coverage)
        with self.assertRaisesRegex(ValueError, 'scope'): audit_case_risks(stats.iloc[1:], canonical, ['A', 'B'], risks, coverage)
        with self.assertRaises(AssertionError): audit_case_risks(stats, canonical, ['A', 'B'], risks*2, coverage)

    def test_four_contexts_average_mse_before_joint_bootstrap(self):
        dates = pd.date_range('2017-01-15', periods=32).strftime('%Y-%m-%d').tolist()
        raw = pd.DataFrame({fusion_id(r['recipe'], p): np.full(32, (i+1)**2) for r in self.recipes for i, p in enumerate(POOLS)}, index=pd.Index(dates, name='date'))
        ids = self.meta.loc[self.meta.kind.ne('fusion'), 'result_id']
        external = pd.DataFrame(2., index=raw.index, columns=ids)
        full = append_contexts(raw, self.recipes, external, self.meta, dates)
        col = fusion_id(self.recipes[0]['recipe'], 'four_contexts')
        np.testing.assert_array_equal(full[col], np.full(32, 7.5))
        ix, _ = draw_indices(dates, 'moving_block_28_days', 9, 42)
        point, samples = bootstrap_risks(full[[col]], ix)
        np.testing.assert_allclose(point, [np.sqrt(7.5)]); np.testing.assert_allclose(samples, np.sqrt(7.5))
        with self.assertRaisesRegex(ValueError, 'date'): append_contexts(raw.iloc[::-1], self.recipes, external, self.meta, dates)
        with self.assertRaisesRegex(ValueError, 'context'): append_contexts(raw.drop(columns=raw.columns[0]), self.recipes, external, self.meta, dates)

    def test_partial_or_corrupt_source_cannot_pass_completion_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'completion required'): require_completion(root, 'fixed')
            atomic_json(root/'summary.json', {'state': 'complete', 'signature': 'fixed', 'output_sha256': {}})
            atomic_json(root/'completion_audit.json', {'state': 'passed', 'checks': {'all': False}, 'summary_sha256': sha256_file(root/'summary.json')})
            with self.assertRaisesRegex(ValueError, 'checks differ'): require_completion(root, 'fixed')
            atomic_json(root/'completion_audit.json', {'state': 'passed', 'checks': {'all': True}, 'summary_sha256': sha256_file(root/'summary.json')})
            self.assertEqual(require_completion(root, 'fixed')['state'], 'complete')
            atomic_json(root/'summary.json', {'state': 'complete', 'signature': 'changed', 'output_sha256': {}})
            with self.assertRaisesRegex(ValueError, 'identity'): require_completion(root, 'fixed')

    def test_intervals_keep_signed_paired_difference_and_adverse_results(self):
        meta = pd.DataFrame({'result_id': ['a', 'b', 'c'], 'pool': ['primary']*3})
        contrasts = pd.DataFrame([dict(contrast_id=str(i), candidate=c, reference='a', pool='primary', family='fixture') for i, c in enumerate(['b', 'c'])])
        samples = np.array([[1., .9, 1.2], [3., 2.9, 3.2], [7., 6.9, 7.2]])
        _, pairs = interval_tables(np.array([2., 1.9, 2.2]), samples, meta, contrasts, 'utc_date')
        np.testing.assert_allclose(pairs.point_difference, [-.1, .2])
        np.testing.assert_allclose(pairs.ci95_lower, [-.1, .2]); np.testing.assert_allclose(pairs.ci95_upper, [-.1, .2])
        self.assertFalse(pairs.multiplicity_adjusted.any()); self.assertFalse(pairs.production_selection.any())


if __name__ == '__main__': unittest.main()
