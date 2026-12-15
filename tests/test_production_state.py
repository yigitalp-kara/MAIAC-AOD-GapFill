"""Exercise interrupted writes, invalid outputs and duplicate-run protection."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.production_state import (
    OUTPUT_VARIABLES, acquire_output_lock, atomic_write_netcdf,
    quarantine_invalid, validate_output, write_status,
)


class ProductionStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / 'AOD_CF_RF_OI_2021-08-15.nc'
        values = np.ones((1, 3, 4), dtype=np.float32)
        values[:, -1, :] = np.nan  # Expected boundary NaNs must be accepted.
        self.data = xr.Dataset(
            {name: (('time', 'lat', 'lon'), values.copy()) for name in OUTPUT_VARIABLES},
            coords={'time': [np.datetime64('2021-08-15')], 'lat': [10., 11., 12.],
                    'lon': [20., 21., 22., 23.]},
            attrs={'date': '2021-08-15'},
        )

    def test_successful_atomic_write_and_date_validation(self):
        atomic_write_netcdf(self.data, self.path, {})
        self.assertEqual(validate_output(self.path, '2021-08-15', (3, 4)), (True, 'ok'))
        self.assertFalse(validate_output(self.path, '2021-08-16', (3, 4))[0])
        self.assertEqual(list(self.root.glob('*.partial')), [])

    def test_failed_write_preserves_previous_file(self):
        self.path.write_bytes(b'existing result')
        def interrupted(ds, path, **kwargs):
            Path(path).write_bytes(b'partial output')
            raise OSError('simulated interrupted writer')
        with patch.object(xr.Dataset, 'to_netcdf', interrupted):
            with self.assertRaises(OSError):
                atomic_write_netcdf(self.data, self.path, {})
        self.assertEqual(self.path.read_bytes(), b'existing result')
        self.assertEqual(list(self.root.glob('*.partial')), [])

    def test_nonproduction_schema_is_rejected_on_resume(self):
        self.data.rename({'cf_rf_oi_maiac_blending': 'deprecated_blend'}).to_netcdf(self.path)
        self.assertFalse(validate_output(self.path, '2021-08-15', (3, 4))[0])

    def test_missing_variable_is_not_published(self):
        broken = self.data.drop_vars('raw_cams')
        with self.assertRaisesRegex(RuntimeError, 'missing variables'):
            atomic_write_netcdf(broken, self.path, {})
        self.assertFalse(self.path.exists())

    def test_duplicate_lock_and_release(self):
        handle = acquire_output_lock(self.root)
        try:
            with self.assertRaises(RuntimeError):
                acquire_output_lock(self.root)
        finally:
            handle.close()
        acquire_output_lock(self.root).close()

    def test_invalid_file_preserved_and_status_readable(self):
        self.path.write_bytes(b'broken HDF5')
        self.assertFalse(validate_output(self.path, '2021-08-15', (3, 4))[0])
        saved = quarantine_invalid(self.path)
        self.assertEqual(saved.read_bytes(), b'broken HDF5')
        self.assertFalse(self.path.exists())
        status = self.root / 'status.json'
        write_status(status, state='running', current_date='2021-08-15')
        self.assertEqual(json.loads(status.read_text())['state'], 'running')


if __name__ == '__main__':
    unittest.main()
