import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_tuning_cohort import locations_by_year,prepare_measurements,references,selected_bits


class CohortTest(unittest.TestCase):
    def setUp(self):
        loc = pd.DataFrame({'site':['free','held','blocked'], 'lat':[10.01]*3, 'lon':[-29.99,-29.94,-29.89], 'year':[2017]*3})
        groups = pd.DataFrame({'site':loc.site, 'component':['a','b','c'], 'held_station':[False,True,False]})
        excluded = np.zeros(1600000,bool);excluded[2]=True
        self.ledger = locations_by_year(loc, groups, excluded)
        self.loc = self.ledger[self.ledger.eligible]

    def raw(self):
        return pd.DataFrame({'AERONET_Site':['free']*5,'Site_Latitude(Degrees)':[10.01]*5,
            'Site_Longitude(Degrees)':[-29.99]*5,'Date(dd:mm:yyyy)':['15:01:2017']*5,
            'Time(hh:mm:ss)':['09:30:00','10:30:00','10:30:01','10:01:00','09:45:00'],
            'Data_Quality_Level':['lev20','lev20','lev20','lev15','lev20'],
            'AOD_500nm':[.2,.4,.8,.5,-999.], '440-675_Angstrom_Exponent':[1.]*5})

    def test_exclusion_and_boundary(self):
        self.assertEqual(self.ledger[self.ledger.eligible].site.tolist(),['free'])
        self.assertEqual(set(self.ledger.exclusion_reason),{'','held_station_component','primary_exclusion'})
        packed=np.array([[129,2]],dtype='u1')
        np.testing.assert_array_equal(selected_bits(packed,[0,1,7,8,9]),[[1,0,1,0,1]])

    def test_gaps_do_not_erase_references_and_window_is_inclusive(self):
        f=prepare_measurements(self.raw(),self.loc,['2017-01-15'])
        masks={'geometry':np.array([[1],[1]],'u1'),'observed':np.array([[0],[1]],'u1'),'observed_n5':np.array([[0],[0]],'u1')}
        r,c=references('2017-01-15',self.loc,f,['20170151000T','20170151005T'],masks,True)
        self.assertEqual(r.iloc[0].aeronet_n,2)
        self.assertAlmostEqual(r.iloc[0].aeronet_aod550,.3*(500/550))
        self.assertTrue(r.iloc[0].actual_gap_n1)
        self.assertFalse(r.iloc[1].actual_gap_n1)
        self.assertTrue(r.actual_gap_n5.all())
        self.assertEqual(c.iloc[0].raw_measurements,5)
        self.assertEqual(c.iloc[0].valid_measurements,3)

    def test_missing_geometry_reference_and_source_are_preserved(self):
        f=prepare_measurements(self.raw().iloc[:1],self.loc,['2017-01-15'])
        masks={k:np.array([[1 if k=='geometry' else 0]],'u1') for k in ['geometry','observed','observed_n5']}
        r,c=references('2017-01-15',self.loc,f,['20170151000T'],masks,False)
        self.assertEqual(r.iloc[0].aeronet_n,1);self.assertTrue(np.isnan(r.iloc[0].aeronet_aod550))
        self.assertFalse(r.iloc[0].primary_reference_eligible)
        masks['geometry'][:]=0
        r,c=references('2017-01-15',self.loc,f,['20170151000T'],masks,True)
        self.assertEqual(len(r),0);self.assertEqual(c.iloc[0].geometry_fragments,0)

    def test_wrong_dates_sites_and_duplicates_fail(self):
        for raw in [self.raw().assign(AERONET_Site='held'),pd.concat([self.raw(),self.raw().iloc[:1]])]:
            with self.assertRaises(ValueError):prepare_measurements(raw,self.loc,['2017-01-15'])
        with self.assertRaises(ValueError):prepare_measurements(self.raw(),self.loc,['2018-01-15'])


if __name__=='__main__':unittest.main()
