import json
from pathlib import Path
import tempfile
import unittest
from src.core.provenance import ensure_run_manifest, sha256_file, verify_netcdf_identity


class ProvenanceTests(unittest.TestCase):
    def test_resume_accepts_only_identical_science(self):
        with tempfile.TemporaryDirectory() as d:
            identity = {'oi_algorithm_version': 'spherical_gaussian_v2', 'model_sha256': 'one'}
            original = ensure_run_manifest(d, identity)
            self.assertEqual(original, ensure_run_manifest(d, identity.copy()))
            with self.assertRaises(ValueError):
                ensure_run_manifest(d, dict(identity, model_sha256='two'))
            self.assertEqual(json.loads((Path(d)/'run_identity.json').read_text()), original)

    def test_new_method_cannot_adopt_unversioned_archive(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'AOD_CF_RF_OI_2003-01-01.nc').write_bytes(b'historical')
            with self.assertRaises(ValueError):
                ensure_run_manifest(d, {'oi_algorithm_version': 'spherical_gaussian_v2'})
            self.assertFalse((Path(d)/'run_identity.json').exists())
            with self.assertRaises(ValueError):
                ensure_run_manifest(d, {'oi_algorithm_version': 'legacy_grid_v1'})

    def test_foreign_netcdf_not_accepted_under_matching_directory(self):
        import netCDF4
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'foreign.nc'
            with netCDF4.Dataset(p,'w') as ds:
                ds.run_identity_json=json.dumps({'model_sha256':'other'})
            with self.assertRaises(ValueError):
                verify_netcdf_identity(p, {'model_sha256':'expected'})
            verify_netcdf_identity(p, {'model_sha256':'other'})

    def test_digest_tracks_contents(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model';p.write_bytes(b'abc')
            self.assertEqual(sha256_file(p), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')


if __name__ == '__main__':
    unittest.main()
