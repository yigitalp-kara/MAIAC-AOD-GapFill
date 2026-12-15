import unittest
import numpy as np
import pandas as pd
from src.revision.aeronet_fragment_scores import (TASKS,STRATA,weights,selections,statistics,
    catalogue,day_periods,report_rows)
from src.revision.conditional_diagnostics import metrics
from src.revision.fusion_evaluation import catalogue as fusion_catalogue


def refs(y,sites=None,observed=None):
    n=len(y);sites=sites or ['s'+str(i) for i in range(n)]
    return pd.DataFrame(dict(aeronet_aod550=y,site=sites,location_id=['l'+str(i) for i in range(n)],
        component=sites,reference_complete=np.isfinite(y),source_complete=np.ones(n,bool),
        primary_reference_eligible=np.isfinite(y),observed_native_pixels=np.zeros(n,int) if observed is None else observed,
        platform=['Terra' if i%2==0 else 'Aqua' for i in range(n)]))


class ExternalScoreTests(unittest.TestCase):
    def test_sites_equal_fragments_within_site_and_locations_not_double_weighted(self):
        r=refs([.1,.2,.3],['a','a','b']);sel=selections(r,1,'actual_gap',[0,0,0]);w,c=weights(r,sel)
        np.testing.assert_array_equal(w[0],[.25,.25,.5]);self.assertEqual(c.iloc[0].station_count,2)
        self.assertEqual(c.iloc[0].location_count,3)

    def test_missing_reference_and_source_do_not_enter_errors(self):
        r=refs([.1,np.nan,.3]);r.loc[2,['source_complete','primary_reference_eligible']]=False
        sel=selections(r,1,'actual_gap',[1,2,3]);self.assertEqual(sel[0].tolist(),[True,False,False])
        w,_=weights(r,sel);b,s=statistics(r.aeronet_aod550,[[.2,8.,9.]],w,sel)
        self.assertAlmostEqual(b[0,0,0],.01);self.assertAlmostEqual(s[0,0,0],.01)
        r.loc[1,'reference_complete']=True
        with self.assertRaisesRegex(ValueError,'finite'):selections(r,1,'actual_gap',[1,2,3])

    def test_native_population_and_common_raw_sample(self):
        r=refs([.1,.2,.3],observed=[0,2,6])
        self.assertEqual(selections(r,1,'actual_gap',[0,0,0])[0].tolist(),[True,False,False])
        self.assertEqual(selections(r,5,'actual_gap',[0,0,0])[0].tolist(),[True,True,False])
        obs=selections(r,5,'station_mask_observed',[60,60,60]);self.assertEqual(obs[0].tolist(),[False,False,True])
        w,_=weights(r,obs);raw=np.array([[np.nan,.21,.31]])
        b,_=statistics(r.aeronet_aod550,raw,w,obs);self.assertAlmostEqual(b[0,0,0],.0001)
        gap=selections(r,5,'actual_gap',[0,0,0]);w,_=weights(r,gap)
        with self.assertRaisesRegex(ValueError,'Missing selected'):statistics(r.aeronet_aod550,raw,w,gap)

    def test_exact_aod_and_distance_boundaries(self):
        r=refs([.2,.5,.8,1.,1.5,1.5001,2.]);s=selections(r,1,'actual_gap',[10,50,100,200,400,401,np.inf])
        self.assertEqual(s[STRATA.index('aod_le_0.2')].sum(),1)
        self.assertEqual(s[STRATA.index('tail_gt_0.8')].sum(),4)
        self.assertEqual(s[STRATA.index('aod_gt_1.5')].sum(),2)
        self.assertEqual(s[STRATA.index('distance_gt_400_finite')].tolist(),[False]*5+[True,False])
        self.assertEqual(s[STRATA.index('no_support')].tolist(),[False]*6+[True])
        self.assertEqual(s[STRATA.index('distance_gt_100_finite')].sum(),3)

    def test_signed_errors_pooled_sums_and_empty_groups(self):
        r=refs([.1,.2,.3],['a','a','b']);sel=selections(r,1,'actual_gap',[0,0,0]);w,_=weights(r,sel)
        b,s=statistics(r.aeronet_aod550,[[-.1,.2,.5]],w,sel)
        self.assertAlmostEqual(b[0,0,0],.03);self.assertAlmostEqual(s[0,0,0],.08)
        self.assertAlmostEqual(b[0,0,-1],.25)
        empty=STRATA.index('aod_gt_1.5');self.assertTrue(np.isnan(b[:,empty]).all());self.assertTrue((s[:,empty]==0).all())
        with self.assertRaisesRegex(ValueError,'Missing selected'):statistics(r.aeronet_aod550,[[np.nan,.2,.3]],w,sel)

    def test_report_date_and_fragment_weightings_are_distinct(self):
        meta=pd.DataFrame([dict(candidate_id='x',kind='forest')]);v=np.array([[.04,.2,.2,.1,.01,.3,.09,.03,0.]])
        f=report_rows(meta,'all','actual_gap','all',v+v*.25,v*2+v*.25,2,3,{'a','b'},{'l'},{'c'})
        self.assertAlmostEqual(f.iloc[0].rmse,np.sqrt(.025));self.assertAlmostEqual(f.iloc[1].rmse,np.sqrt(.03))
        self.assertEqual(f.iloc[0].stations,2)

    def test_undefined_correlation_r2_and_periods(self):
        m=np.array([[.01,.1,.1,.2,.04,.3,.09,.06,0.]])
        q=metrics(m);self.assertTrue(np.isnan(q['pearson_r']).all());self.assertTrue(np.isnan(q['r2']).all())
        self.assertEqual(day_periods('2017-12-31'),[0,1,4]);self.assertEqual(day_periods('2018-06-01'),[0,2,6])

    def test_complete_catalogue_no_duplicate_or_threshold_alias(self):
        bases=[dict(architecture=x,sampling_arm='natural') for x in ['r1','r2','r3']]
        recipes=fusion_catalogue(bases)
        models=[dict(pool='primary',training_minimum_native=1,architecture='a'+str(i),sampling_arm='natural',result_id='m'+str(i)) for i in range(16)]
        models += [dict(pool='primary',training_minimum_native=5,architecture='a'+str(i),sampling_arm='natural',result_id='v'+str(i)) for i in range(2)]
        c=catalogue(recipes,models,'primary');self.assertEqual(len(c),920)
        self.assertEqual(c[c.kind.eq('forest')].training_minimum_native.value_counts().to_dict(),{1:16,5:2})
        with self.assertRaisesRegex(ValueError,'920'):catalogue(recipes,models[:-1],'primary')


if __name__=='__main__':unittest.main()
