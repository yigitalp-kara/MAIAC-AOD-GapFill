import unittest
import numpy as np
import pandas as pd
from src.revision.conditional_diagnostics import definitions,selections,weights,moments,metrics
from scripts.verify_conditional_diagnostics import oracle_selection,oracle_moments


def fixture():
    ids=['calendar_'+str(i) for i in range(1,4)]+['weather_'+str(i) for i in range(1,4)]+['circle_'+str(i)+'_'+str(r) for r in [10,50,100,200,400] for i in range(5)]
    cases=pd.DataFrame(dict(case_id=ids,arm=['calendar']*3+['weather']*3+['circle']*25,n_256=[3]*31,N=np.arange(1,32)*30))
    cases.loc[5,['n_256','N']]=0
    y=np.array([0,.2,np.nextafter(.2,1),.5,.8,1,1.5,np.nextafter(1.5,2),2.])
    obs=np.array([1,2,3,4,5,6,8,9,10])
    targets=pd.DataFrame(dict(maiac_aod=y,geometry_native_pixels=10,observed_native_pixels=obs,
        cloudy_native_pixels=10-obs,era5_tcc=[0,.2,np.nextafter(.2,1),.8,1,0,.5,.7,.9],
        derived_wind_speed_10m=[0,5,10,2,6,12,3,7,15],platform_terra=[0,1,0,1,0,1,0,1,0],is_land=[1,0,1,0,1,0,1,0,1]))
    rows=[];dist=[0,10,np.nextafter(10,20),50,100,200,400,900,np.inf]
    for i,case in cases.iterrows():
        for j in range(case.n_256):rows.append(dict(eval_row=(i+j)%9,case_row=i,distance_km_30=dist[(i+j)%9]))
    return targets,pd.DataFrame(rows),cases


class ConditionalTests(unittest.TestCase):
    def test_boundaries_no_support_and_all_strata_independent(self):
        t,l,c=fixture();select,eligible=selections(t,l,c);q=t.iloc[l.eval_row]
        self.assertEqual(select.shape,(40,len(l)));self.assertEqual(eligible.shape,(40,31))
        for i,row in enumerate(definitions().to_dict('records')):np.testing.assert_array_equal(select[i],oracle_selection(row,q,l,c))
        self.assertTrue(np.array_equal(select[1:7].sum(axis=0),select[0].astype(int)))
        self.assertTrue(np.array_equal(select[9:16].sum(axis=0),select[0].astype(int)))
        self.assertFalse((select[14]&np.isinf(l.distance_km_30)).any())
        self.assertTrue((l.distance_km_30[select[15]]==np.inf).all())

    def test_case_arm_weights_original_ipw_and_signed_moments(self):
        t,l,c=fixture();b,w,coverage=weights(t,l,c);y=t.maiac_aod.to_numpy()[l.eval_row]
        p=np.array([y+.1,y*2,y-.5,np.zeros(len(y))]);actual_b,actual_s=moments(y,p,b,w)
        for g,row in enumerate(definitions().to_dict('records')):
            sel=oracle_selection(row,t.iloc[l.eval_row],l,c);eb,es=oracle_moments(y,p,sel,l,c)
            np.testing.assert_allclose(actual_b[:,g],eb,rtol=1e-13,atol=1e-14,equal_nan=True)
            np.testing.assert_allclose(actual_s[:,g],es,rtol=1e-13,atol=1e-12,equal_nan=True)
        self.assertEqual(coverage.iloc[0].populated_cases,5)
        self.assertEqual(coverage.iloc[0].registered_cases,6)
        self.assertLess(coverage.iloc[0].unique_targets,coverage.iloc[0].sample_memberships)
        np.testing.assert_allclose(b.sum(axis=1)[coverage.sample_memberships>0],1)
        self.assertGreater(actual_b[2,0,8],0) # Signed negative predictions are retained.

    def test_empty_stratum_not_zero_error_and_correlations_undefined(self):
        t,l,c=fixture();t.is_land=1;b,w,cov=weights(t,l,c);y=t.maiac_aod.to_numpy()[l.eval_row]
        bm,sm=moments(y,np.zeros((1,len(y))),b,w);g=definitions().index[definitions().stratum.eq('real::surface::water')][0]
        self.assertTrue(np.isnan(bm[0,g]).all());self.assertEqual(sm[0,g].sum(),0);self.assertEqual(cov.iloc[g].sample_memberships,0)
        m=metrics(bm);self.assertTrue(np.isnan(m['pearson_r']).all());self.assertTrue(np.isnan(m['rmse'][0,g]))
        self.assertTrue(np.isfinite(m['rmse'][0,0]));self.assertTrue(np.isfinite(m['r2'][0,0]))

    def test_missing_predictions_or_misaligned_population_rejected(self):
        t,l,c=fixture();b,w,_=weights(t,l,c);y=t.maiac_aod.to_numpy()[l.eval_row];p=y[None,:].copy();p[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'every target'):moments(y,p,b,w)
        bad=c.copy();bad.loc[0,'n_256']=2
        with self.assertRaisesRegex(ValueError,'counts'):weights(t,l,bad)
        bad=l.copy();bad.loc[0,'distance_km_30']=np.nan
        with self.assertRaisesRegex(ValueError,'distance'):weights(t,bad,c)


if __name__=='__main__':unittest.main()
