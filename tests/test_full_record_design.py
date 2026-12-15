import copy
import json
from pathlib import Path
import unittest
import tempfile
import numpy as np
import pandas as pd
from src.revision.full_record_design import calendar,donor_sequences,station_components,seed_for,output_fingerprints


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.design=json.loads((Path(__file__).resolve().parents[1]/'config/full_record_design_v1.json').read_text())

    def test_full_calendar_is_exhaustive_and_phase_boundaries_are_purged(self):
        f=calendar(self.design).set_index('date')
        self.assertEqual(len(f),8401);self.assertEqual(int((~f.phase_eligible).sum()),84)
        self.assertTrue(f.loc['2016-12-17','phase_eligible']);self.assertFalse(f.loc['2016-12-18','phase_eligible'])
        self.assertFalse(f.loc['2017-01-14','phase_eligible']);self.assertTrue(f.loc['2017-01-15','phase_eligible'])
        self.assertEqual(f.loc['2020-02-29','phase'],'calibration')
        self.assertEqual(f.loc['2025-12-31','phase'],'final_test')

    def test_overlapping_phase_years_rejected(self):
        d=copy.deepcopy(self.design);d['phase_years']['tuning'][0]=2016
        with self.assertRaisesRegex(ValueError,'Overlapping'):calendar(d)

    def test_station_components_keep_neighbours_and_all_relocations_together(self):
        f=pd.DataFrame({'site':['a','b','c','a','d','far'],'lat':[30]*6,'lon':[0,.4,.8,10,10.4,60]})
        a=station_components(f,self.design).set_index('site')
        self.assertEqual(a.loc['a','component'],a.loc['c','component'])
        self.assertEqual(a.loc['a','component'],a.loc['d','component'])
        self.assertNotEqual(a.loc['a','component'],a.loc['far','component'])
        b=station_components(f.iloc[::-1].reset_index(drop=True),self.design).set_index('site')
        pd.testing.assert_frame_equal(a.sort_index(),b.sort_index())

    def test_donors_are_contiguous_disjoint_in_phase_and_outside_purges(self):
        f=calendar(self.design);blocks,mapping=donor_sequences(f,self.design)
        lookup=f.set_index('date')
        self.assertFalse(mapping.empty);self.assertFalse(blocks.donor_start.isna().any())
        self.assertTrue(lookup.loc[mapping.target_date,'phase_eligible'].all())
        self.assertTrue(lookup.loc[mapping.donor_date,'phase_eligible'].all())
        self.assertTrue(np.array_equal(lookup.loc[mapping.target_date,'phase'].to_numpy(),lookup.loc[mapping.donor_date,'phase'].to_numpy()))
        for _,b in mapping.groupby(['block_id','rank']):
            target=pd.to_datetime(b.target_date);donor=pd.to_datetime(b.donor_date)
            self.assertTrue(((target.diff().dropna()==pd.Timedelta(days=1))).all())
            self.assertTrue(((donor.diff().dropna()==pd.Timedelta(days=1))).all())
            self.assertFalse(set(b.target_date)&set(b.donor_date))
            self.assertNotEqual(target.iloc[0].year,donor.iloc[0].year)
        self.assertEqual(set(mapping.target_date),set(f.loc[f.phase_eligible,'date']))
        self.assertTrue((mapping.groupby('target_date').size()==3).all())

    def test_seeds_are_stable_and_distinguish_date_and_replicate(self):
        self.assertEqual(seed_for(42,'circle','2003-01-01',0),seed_for(42,'circle','2003-01-01',0))
        self.assertNotEqual(seed_for(42,'circle','2003-01-01',0),seed_for(42,'circle','2003-01-01',1))

    def test_fingerprints_include_data_and_plan_but_not_mutable_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for n in ['plan.json','calendar.csv','x.npz','x.parquet','status.json','summary.json','.lock']:
                (folder/n).write_bytes(b'test')
            before=output_fingerprints(folder)
            self.assertEqual(set(before),{'plan.json','calendar.csv','x.npz','x.parquet'})
            (folder/'calendar.csv').write_bytes(b'changed')
            self.assertNotEqual(before['calendar.csv'],output_fingerprints(folder)['calendar.csv'])


if __name__=='__main__':unittest.main()
