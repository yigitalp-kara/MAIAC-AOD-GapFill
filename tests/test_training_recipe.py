import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from src.models.model_registry import get_registry, get_rf_parameters
from src.models.train_all_final import train_and_bundle_all
from src.core.production_state import acquire_output_lock


class TrainingRecipeTests(unittest.TestCase):
    def make_fixture(self, root):
        rng = np.random.default_rng(1)
        features = get_registry()['M6_DirectRF_AllDerived']['features']
        frame = pd.DataFrame(rng.normal(size=(80, len(features))), columns=features)
        frame['year'] = [2003] * 40 + [2004] * 40
        frame['doy'] = 5
        frame['maiac_aod'] = .3 + np.abs(frame['cams_aod550'])
        frame['residual'] = frame.maiac_aod - frame.cams_aod550
        frame.to_parquet(root / 'dataset_V2_test.parquet')

    def test_heldout_year_excluded_and_recipe_shared(self):
        rng=np.random.default_rng(1)
        features=get_registry()['M6_DirectRF_AllDerived']['features']
        frame=pd.DataFrame(rng.normal(size=(80,len(features))),columns=features)
        frame['year']=[2003]*40+[2004]*40; frame['doy']=5
        frame['maiac_aod']=.3+np.abs(frame['cams_aod550'])
        frame['residual']=frame.maiac_aod-frame.cams_aod550
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); frame.to_parquet(root/'dataset_V2_test.parquet')
            params=get_rf_parameters(n_estimators=2,max_depth=2,n_jobs=1)
            names=['M6_DirectRF_AllDerived','S1_CoordinateFree']
            paths=train_and_bundle_all(root,root/'models',names,[2003],params)
            for path in paths.values():
                bundle=joblib.load(path)
                self.assertEqual(bundle['metadata']['training_dates'],['2003-01-05'])
                self.assertEqual(bundle['metadata']['training_pixels'],40)
                self.assertEqual(bundle['model'].max_samples,.25)
                self.assertEqual(bundle['metadata']['rf_parameters'], bundle['model'].get_params())
                for key, value in params.items():
                    self.assertEqual(bundle['metadata']['rf_parameters'][key], value)
                self.assertIn('bundle_sha256',json.loads(path.with_suffix('.json').read_text()))
            with self.assertRaises(FileExistsError):
                train_and_bundle_all(root,root/'models',names,[2003],params)

    def test_partial_override_preserves_shared_defaults_and_actual_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_fixture(root)
            paths = train_and_bundle_all(root, root / 'models', ['S1_CoordinateFree'], [2003],
                                         {'n_estimators': 2, 'n_jobs': 1})
            bundle = joblib.load(paths['S1_CoordinateFree'])
            self.assertEqual(bundle['model'].max_depth, 15)
            self.assertEqual(bundle['model'].max_samples, .25)
            self.assertEqual(bundle['metadata']['rf_parameters'], bundle['model'].get_params())
            for key, value in bundle['model'].get_params().items():
                self.assertEqual(bundle['hyperparameters'][key], value)

    def test_active_writer_lock_prevents_second_training_before_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_fixture(root)
            output = root / 'models'
            with acquire_output_lock(output):
                with patch('src.models.train_all_final.RandomForestRegressor.fit') as fit:
                    with self.assertRaisesRegex(RuntimeError, 'already holds the lock'):
                        train_and_bundle_all(root, output, ['S1_CoordinateFree'], [2003],
                                             {'n_estimators': 2, 'n_jobs': 1})
                    fit.assert_not_called()
            self.assertEqual(list(output.glob('*.joblib')), [])

    def test_publish_does_not_replace_a_late_uncooperative_writer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_fixture(root)
            output = root / 'models'
            final = output / 'S1_CoordinateFree_Bundle_v2.joblib'
            real_dump = joblib.dump

            def competing_dump(bundle, temporary):
                result = real_dump(bundle, temporary)
                final.write_bytes(b'other writer artifact')
                return result

            with patch('src.models.train_all_final.joblib.dump', side_effect=competing_dump):
                with self.assertRaises(FileExistsError):
                    train_and_bundle_all(root, output, ['S1_CoordinateFree'], [2003],
                                         {'n_estimators': 2, 'n_jobs': 1})
            self.assertEqual(final.read_bytes(), b'other writer artifact')
            self.assertEqual(list(output.glob('*.partial')), [])
            self.assertFalse(final.with_suffix('.json').exists())


if __name__ == '__main__':
    unittest.main()
