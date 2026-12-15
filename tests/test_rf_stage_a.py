import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.revision.rf_stage_a import (POOLS,ANCHORS,training_block,evaluation_block,fit_anchor,
    predict_anchor,case_statistics,score_cases,select_common_setting)


class RFStageATests(unittest.TestCase):
    def test_training_equal_date_weight_negative_values_and_geographic_year_guards(self):
        source=pd.DataFrame({'rank_primary_n1':[3,1,2,0],'flat_grid_index':[2,0,1,3],
            'date':['2010-01-01']*4,'orbit_token':['20100011000T']*4,'maiac_aod':[2.,-.1,.2,9.],
            'cams_aod550':[1.,.1,.1,8.],'lat':[10.,10.,10.,10.],'training_sample':[True]*4,
            'training_eligible':[True]*4,'observed_native_pixels':[5]*4,'overpass_utc_ns':[0]*4})
        sampling={'natural':{'primary_n1':{'N':3,'n':3}}}
        block,meta=training_block(source,sampling,'primary',np.ones(4,bool),['lat','cams_aod550'],'2010-01-01')
        np.testing.assert_array_equal(block.flat_grid_index,[0,1,2]);self.assertAlmostEqual(block.weight.sum(),1.)
        self.assertEqual(block.maiac_aod.iloc[0],-.1)
        with self.assertRaisesRegex(ValueError,'year forbidden'):training_block(source,sampling,'primary',np.ones(4,bool),['lat'],'2017-01-01')
        with self.assertRaisesRegex(ValueError,'geographic'):training_block(source,sampling,'primary',np.array([False,True,True,True]),['lat'],'2010-01-01')
        with self.assertRaisesRegex(ValueError,'rank/population'):training_block(source.iloc[1:],sampling,'primary',np.ones(4,bool),['lat'],'2010-01-01')

    def test_evaluation_prefix_dedup_identity_and_empty_cases(self):
        f=pd.DataFrame({'target_id':[8,3],'flat_grid_index':[1,0],'maiac_aod':[.3,-.1]})
        m=pd.DataFrame({'case_id':['c','c','w'],'pool':['primary']*3,'minimum_native':[1]*3,'sample_rank':[1,2,1],'target_id':[8,3,8]})
        pops=pd.DataFrame({'case_id':['c','w','empty'],'pool':['primary']*3,'minimum_native':[1]*3,'N':[100,1,0],'n_256':[2,1,0],'ipw_256':[50.,1.,np.nan]})
        # Production cap=256 expects min(N,256); this small fixture represents N=2.
        pops.loc[0,['N','ipw_256']]=[2,1.]
        cases=pd.DataFrame({'case_id':['c','w','empty'],'arm':['calendar','weather','circle']})
        distances=pd.DataFrame({'membership_row':[0,1,2],**{f'distance_km_{w}':[w+1.,w+2.,w+3.] for w in (0,10,30)}})
        target,links,case=evaluation_block(f,m,pops,cases,distances,'primary',np.ones(2,bool),'2017-01-15')
        np.testing.assert_array_equal(target.target_id,[3,8]);np.testing.assert_array_equal(links.eval_row,[1,0,1])
        self.assertEqual(len(case),3);self.assertEqual(case.N.eq(0).sum(),1)
        np.testing.assert_array_equal(links.distance_km_30,[31,32,33])
        with self.assertRaisesRegex(ValueError,'year forbidden'):evaluation_block(f,m,pops,cases,distances,'primary',np.ones(2,bool),'2022-01-15')
        with self.assertRaisesRegex(ValueError,'identity'):evaluation_block(f,m,pops,cases,distances.iloc[::-1],'primary',np.ones(2,bool),'2017-01-15')

    def test_case_sufficient_statistics_matches_independent_loops_and_balanced_risk(self):
        cases=pd.DataFrame({'date':['2017-01-15']*4,'case_id':['c1','c2','w1','empty'],
            'arm':['calendar','calendar','weather','circle'],'N':[20,3,100,0],'n_256':[2,1,1,0],'ipw_256':[10.,3.,100.,np.nan]})
        links=pd.DataFrame({'eval_row':[0,1,2,0],'case_row':[0,0,1,2]})
        y=np.array([.1,.2,-.1]);pred=np.array([1.1,3.2,1.9])
        stats=case_statistics(y,pred,links,cases,'model')
        # Errors: (1,3) -> MSE 5; (2) -> 4; weather (1) -> 1.
        np.testing.assert_allclose(stats.weighted_sse,[100,12,100,0])
        for c in range(4):
            ids=links.loc[links.case_row==c,'eval_row'].tolist();weight=cases.N.iloc[c]/len(ids) if ids else 0
            self.assertAlmostEqual(stats.weighted_y_pred.iloc[c],sum(y[i]*pred[i]*weight for i in ids))
        score,_,_=score_cases(stats,'model');self.assertAlmostEqual(score['balanced_mse'],2.75)
        with self.assertRaisesRegex(ValueError,'invalid predictions'):case_statistics(y,np.array([np.nan,1,2]),links,cases,'bad')

    def test_fitting_matches_weighted_sklearn_and_residual_does_not_use_coordinates(self):
        rng=np.random.default_rng(7);features=['lat','lon','is_land','cams_aod550','wind'];X=rng.normal(size=(90,5)).astype('f4')
        y=(X[:,3]+X[:,4]**2-.2).astype('f8');w=np.r_[np.full(30,1/30),np.full(60,1/60)]
        setting={'id':'test','n_estimators':7,'max_depth':4,'min_samples_leaf':2,'max_samples':.75,'max_features':1.,'bootstrap':True}
        defaults={'criterion':'squared_error'}
        for anchor in ANCHORS:
            model,indices,names=fit_anchor(X,y,X[:,3],w,features,anchor,setting,defaults,42,1)
            expected_columns=list(range(5)) if anchor==ANCHORS[0] else [2,3,4]
            oracle=RandomForestRegressor(**{k:v for k,v in setting.items() if k!='id'},random_state=42,n_jobs=1)
            oracle.fit(X[:,expected_columns],y if anchor==ANCHORS[0] else y-X[:,3],sample_weight=w)
            expected=oracle.predict(X[:,expected_columns])+(X[:,3] if anchor==ANCHORS[1] else 0)
            np.testing.assert_array_equal(predict_anchor(model,X,X[:,3],indices,anchor),expected)
            if anchor==ANCHORS[1]:
                changed=X.copy();changed[:,:2]+=1000
                np.testing.assert_array_equal(predict_anchor(model,changed,X[:,3],indices,anchor),expected)
                self.assertIn('is_land',names)

    def test_selection_requires_all_contexts_and_uses_mean_mse_and_declared_ties(self):
        settings=[{'id':'a','n_estimators':100,'max_depth':15,'min_samples_leaf':5},
                  {'id':'b','n_estimators':30,'max_depth':15,'min_samples_leaf':5}]
        scores=pd.DataFrame([{'setting':s['id'],'anchor':a,'pool':p,'balanced_mse':1.} for s in settings for a in ANCHORS for p in POOLS])
        tolerance={'rtol':1e-12,'atol':1e-14}
        winner,_=select_common_setting(scores,settings,tolerance);self.assertEqual(winner,'b')
        scores.loc[(scores.setting=='b')&(scores.pool=='east'),'balanced_mse']=2.
        winner,_=select_common_setting(scores,settings,tolerance);self.assertEqual(winner,'a')
        with self.assertRaisesRegex(ValueError,'eight-context'):select_common_setting(scores.iloc[1:],settings,tolerance)


if __name__=='__main__':unittest.main()
