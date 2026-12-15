import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/inventory_orbit_times.py'
spec = importlib.util.spec_from_file_location('orbit_inventory', SCRIPT)
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit
spec.loader.exec_module(audit)


def geometry(west=-10, east=10, south=20, north=30, nx=2, ny=2):
    radius = 6371007.181
    # x inputs are sinusoidal metres, represented as equatorial longitude degrees.
    x0, x1, y0, y1 = [radius * math.radians(x) for x in (west, east, north, south)]
    return (f'Projection=GCTP_SNSOID\nProjParams=({radius},0)\n'
            f'UpperLeftPointMtrs=({x0},{y0})\nLowerRightMtrs=({x1},{y1})\n'
            f'XDim={nx}\nYDim={ny}')


class TimestampAndDomainTests(unittest.TestCase):
    def test_signed_utc_hours_previous_and_next_year(self):
        rows = audit.parse_stamps('20023652330T 20030010015A 20030020005T ', '2003-01-01', 3)
        self.assertEqual([x['utc_date_offset'] for x in rows], [-1, 0, 1])
        self.assertEqual([x['relative_hour'] for x in rows], [-.5, .25, 24 + 5/60])

    def test_roundtrip_rejects_nonleap_day_366_and_syntax(self):
        for raw, count in [('20033660000T', 1), ('20030012400A', 1), ('20030011200X', 1),
                           ('20030011200T trailing', 1), ('20030011200T', 2)]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                audit.parse_stamps(raw, '2003-01-01', count)
        self.assertEqual(len(audit.parse_stamps('20043661200T', '2004-12-31', 1)), 1)

    def test_forecast_brackets_cross_date_and_exact_hours(self):
        cams = audit.bracket_times('2020-12-31T23:55:00+00:00', 3)
        self.assertEqual([x.isoformat() for x in cams], ['2020-12-31T21:00:00+00:00', '2021-01-01T00:00:00+00:00'])
        self.assertEqual(len(audit.bracket_times('2020-12-31T12:00:00+00:00', 1)), 1)
        req = {}
        audit.add_requirements(req, '2020-12-31', {'stamp_utc': '2020-12-31T23:55:00+00:00'})
        self.assertEqual(req['cams/2021-01-01']['hours_utc'], ['00:00'])
        self.assertTrue(req['era5/2021-01-01']['has_cross_date_dependency'])

    def test_analytic_domain_intersection_and_boundary_touch(self):
        self.assertTrue(audit.parse_geometry(geometry(), (2, 2))['domain_intersects'])
        self.assertFalse(audit.parse_geometry(geometry(south=50, north=60), (2, 2))['domain_intersects'])
        self.assertFalse(audit.parse_geometry(geometry(west=80, east=90), (2, 2))['domain_intersects'])
        # At 20N east boundary is 70*cos(20)=65.78 in sinusoidal x degrees:
        # x=65..66 intersects despite its eastern edge lying outside the domain.
        self.assertTrue(audit.parse_geometry(geometry(west=65, east=66), (2, 2))['domain_intersects'])
        with self.assertRaises(ValueError):
            audit.parse_geometry(geometry(), (3, 2))


class SourceAndReaderTests(unittest.TestCase):
    def test_newest_processing_wins_and_original_wins_identical_tie(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp)/'original', Path(tmp)/'recovery']
            names = ['MCD19A2.A2003001.h18v05.061.2023001000000.hdf',
                     'MCD19A2.A2003001.h18v05.061.2024001000000.hdf']
            for root in roots:
                (root/'2003').mkdir(parents=True)
                (root/'2003'/names[1]).write_bytes(b'header-placeholder')
            (roots[0]/'2003'/names[0]).write_bytes(b'older')
            chosen, dup, invalid, digest, total = audit.inventory_year(roots, 2003)
            self.assertEqual(len(chosen), 1); self.assertEqual(chosen[0].source_rank, 0)
            self.assertEqual(chosen[0].processing, '2024001000000')
            self.assertEqual(total, 3); self.assertEqual(len(dup), 3); self.assertEqual(invalid, [])
            (roots[0]/'2003'/names[0]).write_bytes(b'changed-source-stat')
            self.assertNotEqual(digest, audit.inventory_year(roots, 2003)[3])

    def test_header_reader_never_accesses_science_arrays_and_keeps_night_stamps(self):
        class ForbiddenSDS:
            def info(self): return ('Optical_Depth_055', 3, [2, 2, 2], 22, 6)
            def endaccess(self): pass
            def get(self): raise AssertionError('Science array read forbidden')
            def __getitem__(self, key): raise AssertionError('Science array slicing forbidden')
        class FakeHDF:
            Orbit_time_stamp = '20030010300T 20030011330A'
            def __getattr__(self, name):
                if name == 'StructMetadata.0': return geometry()
                if name == 'CoreMetadata.0': return 'OBJECT=DAYNIGHTFLAG\nVALUE="Night"\nEND_OBJECT=DAYNIGHTFLAG'
                raise AttributeError(name)
            def select(self, name):
                if name != 'Optical_Depth_055': raise AssertionError('Unexpected SDS access')
                return ForbiddenSDS()
            def end(self): pass
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.hdf'; path.write_bytes(b'placeholder'); stat = path.stat()
            source = audit.Source('2003-01-01', 'h18v05', str(path), tmp, 0, '2023001000000', stat.st_size, stat.st_mtime_ns)
            result = audit.read_header(source, lambda path: FakeHDF())
            self.assertEqual(result['status'], 'ok'); self.assertEqual(result['scientific_array_reads'], 0)
            self.assertEqual(result['orbit_count'], 2); self.assertEqual(result['core_daynight_flag'], 'Night')
            summary = audit.new_year_summary(2003); audit.observe(summary, result)
            self.assertEqual(summary['domain_orbit_count'], 2)
            self.assertEqual(summary['requirements']['cams/2003-01-01']['hours_utc'], ['03:00','12:00','15:00'])
            path.write_bytes(b'modified')
            self.assertEqual(audit.read_header(source, lambda path: FakeHDF())['status'], 'error')

    def test_resume_requires_source_and_output_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp); output=directory/'files.csv'; output.write_text('date\n2003-01-01\n')
            summary={'status':'complete','source_stat_sha256':'source','config_sha256':'config',
                     'output_files':{'files.csv':{'bytes':output.stat().st_size,'sha256':audit.digest_file(output)}}}
            audit.atomic_json(directory/'summary.json',summary)
            self.assertTrue(audit.shard_valid(directory,'source','config'))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):audit.shard_valid(directory,'changed','config')
            output.write_text('date\n2003-01-02\n')
            with self.assertRaisesRegex(ValueError,'integrity mismatch'):audit.shard_valid(directory,'source','config')


class AggregationTests(unittest.TestCase):
    def test_month_and_range_are_required_utc_date_not_granule_date(self):
        s=audit.new_year_summary(2020)
        orbit=audit.parse_stamps('20203662355T','2020-12-31',1)[0]
        row={'status':'ok','date':'2020-12-31','tile':'h18v05','core_daynight_flag':'Day',
             'domain_intersects':True,'orbit_count':1,'orbits':[orbit]}
        audit.observe(s,row)
        with tempfile.TemporaryDirectory() as tmp:
            result=audit.finalize_summary(Path(tmp),[s],2020,2020,'partial',{}, {'selected_files':1},.1)
            self.assertEqual(result['per_month']['2021-01']['cams'],['00:00'])
            self.assertEqual(result['required_date_range']['era5'],['2020-12-31','2021-01-01'])
            self.assertEqual(result['scientific_array_reads'],0)
            self.assertEqual(result['status'],'partial')
            self.assertEqual(result['coverage']['files_ok'],1)


if __name__ == '__main__':
    unittest.main()
