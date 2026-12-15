import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.revision.build_daily_features import SHAPE,sha256_file
from src.revision.full_development import check_sources,verify_complete,check_day_tables
from src.revision.full_sampling import select_samples


class FullDevelopmentTests(unittest.TestCase):
    def test_source_change_and_corrupt_completed_output_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/'source.hdf';raw.write_bytes(b'original')
            stat=raw.stat();rows=[{'path':str(raw),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}]
            check_sources(rows)
            data=root/'samples.parquet';data.write_bytes(b'sample')
            (root/'audit.json').write_text(json.dumps({'state':'passed','checks':{'one':True}}))
            (root/'manifest.json').write_text(json.dumps({'signature':'abc','source_identities':rows,'output_sha256':{'samples.parquet':sha256_file(data)}}))
            self.assertEqual(verify_complete(root,'abc')['signature'],'abc')
            with self.assertRaisesRegex(ValueError,'different scientific plan'):verify_complete(root,'def')
            data.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'output changed'):verify_complete(root,'abc')
            raw.write_bytes(b'changed-length')
            with self.assertRaisesRegex(ValueError,'source identity changed'):check_sources(rows)

    def test_empty_geometry_date_preserved_with_zero_populations(self):
        d=json.loads((Path(__file__).resolve().parents[1]/'config/full_development_samples_v1.json').read_text())
        f=pd.DataFrame({'orbit_token':pd.Series(dtype='str'),'flat_grid_index':pd.Series(dtype='i4'),
                        'maiac_aod':pd.Series(dtype='f4'),'observed_native_pixels':pd.Series(dtype='u4')})
        exclusion={k:np.zeros(np.prod(SHAPE),bool) for k in d['pools']}
        result,pop=select_samples(f,exclusion,np.zeros(np.prod(SHAPE),bool),42,d)
        self.assertTrue(result.empty);self.assertEqual(pop['weather']['N'],0)
        self.assertTrue(all(x['N']==0 for x in pop['natural'].values()))
        support={k:np.zeros(SHAPE,bool) for k in ['geometry_present','retrieval_present','retrieval_present_before_ownership','spatial_exclusion','native_pixel_count']}
        fragment={'tokens':np.array([],dtype='U12'),'geometry':np.empty((0,np.prod(SHAPE)//8),'u1'),'observed':np.empty((0,np.prod(SHAPE)//8),'u1')}
        weather=pd.DataFrame({k:pd.Series(dtype='f4') for k in ['flat_grid_index','orbit_token',*d['weather_sampling']['variables']]})
        audit=check_day_tables(result,weather,support,fragment,pop,exclusion,d,True)
        self.assertTrue(all(audit['checks'].values()))


if __name__=='__main__':unittest.main()
