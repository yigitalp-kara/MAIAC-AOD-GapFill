import unittest
import numpy as np
import pandas as pd
from scipy.integrate import quad
from src.revision.fusion_numerics import (R,support_rows,collapse_support,normalization,cell_area,kernel_moments,support_weight,blend)


class FusionNumericsTests(unittest.TestCase):
    def test_normalization_spherical_integral_and_quadrature_convergence(self):
        for L in (20,40,80,120):
            exact=2*np.pi*R*L*quad(lambda t:np.exp(-t*t/2)*np.sin(t*L/R),0,3,epsabs=1e-12)[0]
            self.assertAlmostEqual(normalization(L,1)/exact,1.,places=13)
            for aspect in (1,2,4):
                self.assertAlmostEqual(normalization(L,aspect)/normalization(L,aspect,128,256),1.,places=12)
        L,a=120,4
        def radial(phi):
            length=L*np.sqrt(a*np.cos(phi)**2+np.sin(phi)**2/a)
            return quad(lambda t:np.exp(-t*t/2)*t*(np.sin(length*t/R)/(length*t/R) if t else 1),0,3,epsabs=1e-12)[0]
        exact=L*L*quad(radial,0,2*np.pi,epsabs=1e-10)[0]
        self.assertAlmostEqual(normalization(L,a)/exact,1.,places=12)

    def test_support_time_platform_native_geography_and_full_mask(self):
        tokens=['20170010900T','20170010910T','20170010930T','20170010931T','20170010900A','20170020900T']
        frame=pd.DataFrame([dict(orbit_token=t,flat_grid_index=i,observed_native_pixels=2 if i==3 else 5) for t in tokens for i in range(5)])
        mask=np.packbits([0,1,0,0,0],bitorder='little');allowed=np.array([1,1,0,1,1],bool)
        result=support_rows(frame,tokens,tokens[0],mask,allowed,30,5)
        self.assertEqual(set(result.orbit_token),set(tokens[:3]));self.assertEqual(set(result.flat_grid_index),{0,4})
        self.assertEqual(len(support_rows(frame,tokens,tokens[0],mask,allowed,0,1)),3)
        self.assertEqual(len(support_rows(frame,tokens,tokens[0],mask,allowed,10,1)),6)
        with self.assertRaisesRegex(ValueError,'Duplicate'):support_rows(pd.concat([frame,frame.iloc[:1]]),tokens,tokens[0],mask,allowed)

    def test_duplicate_spatial_cells_are_reduced_once_with_explicit_counts(self):
        frame=pd.DataFrame(dict(orbit_token=['a','b'],flat_grid_index=[9,9],observed_native_pixels=[1,3],geometry_native_pixels=[4,6],maiac_aod=[.1,.5],cams_aod550=[.05,.25]))
        a=collapse_support(frame);self.assertEqual(len(a),1)
        np.testing.assert_allclose(a[['maiac_aod','cams_aod550','innovation','retrieval_fraction']],[ [.4,.2,.2,.4] ],rtol=1e-14)
        doubled=pd.concat([frame,frame.assign(orbit_token=['c','d'])]);b=collapse_support(doubled)
        np.testing.assert_array_equal(a.drop(columns='token_count'),b.drop(columns='token_count'))
        with self.assertRaisesRegex(ValueError,'Duplicate'):collapse_support(pd.concat([frame,frame]))
        with self.assertRaisesRegex(ValueError,'Invalid support'):collapse_support(frame.assign(cams_aod550=np.nan))

    def test_kernel_matches_independent_dense_bearing_and_haversine_oracle(self):
        rng=np.random.default_rng(87);slat=70+rng.uniform(-3,3,91);slon=179+rng.uniform(-3,3,91);slon=(slon+180)%360-180
        qlat=np.array([70,71,69,70]);qlon=np.array([179,-179,178,179]);u=np.array([5,0,np.nan,0]);v=np.array([1,4,1,0])
        innov=rng.normal(0,1,91);obs=innov+.3;q=rng.uniform(.1,1,91)
        for L in (20,120):
            for a in (1,2,4):
                out=kernel_moments(qlat,qlon,u,v,slat,slon,innov,obs,q,L,a,chunk=1)
                for i in range(4):
                    d=[];east=[];north=[]
                    for la,lo in zip(slat,slon):
                        p1,p2,dl=np.radians([qlat[i],la,lo-qlon[i]])
                        h=np.sin((p2-p1)/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
                        dd=2*R*np.arcsin(np.sqrt(h));bearing=np.arctan2(np.sin(dl)*np.cos(p2),np.cos(p1)*np.sin(p2)-np.sin(p1)*np.cos(p2)*np.cos(dl))
                        d.append(dd);east.append(dd*np.sin(bearing));north.append(dd*np.cos(bearing))
                    d=np.array(d);self.assertAlmostEqual(out['nearest_km'][i],d.min(),places=8)
                    if d.min()>=1.75*L:
                        self.assertEqual(out['density'][i],0);continue
                    speed=np.hypot(u[i],v[i]);ae=a if np.isfinite(speed) and speed>=1 else 1
                    if ae==1:radius=(d/L)**2
                    else:
                        x=(u[i]*np.array(east)+v[i]*np.array(north))/speed;y=(-v[i]*np.array(east)+u[i]*np.array(north))/speed
                        radius=x*x/(L*L*ae)+y*y*ae/(L*L)
                    area=R*R*np.radians(.05)*(np.sin(np.radians(slat+.025))-np.sin(np.radians(slat-.025)))
                    weights=np.where(radius<=9,np.exp(-radius/2)*area*q,0)
                    self.assertEqual(out['count'][i],sum(radius<=9))
                    for name,val in [('innovation',innov),('observation',obs)]:
                        np.testing.assert_allclose(out[name][i],sum(weights*val)/sum(weights),rtol=1e-10,atol=1e-11)
                    np.testing.assert_allclose(out['density'][i],sum(weights)/normalization(L,ae),rtol=1e-10)

    def test_constant_fields_wind_reversal_calm_missing_and_chunk_invariance(self):
        slat=np.array([30.,30.1,29.9,30.3]);slon=np.array([0.,.1,-.1,0]);q=np.ones(4)
        args=([30,30,30],[.2,.2,.2],[4,0,np.nan],[0,0,1],slat,slon,np.full(4,-.4),np.full(4,-.2),q,40,4)
        a=kernel_moments(*args);b=kernel_moments(*args,chunk=1)
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_allclose(a['innovation'],-.4);np.testing.assert_allclose(a['observation'],-.2)
        reverse=kernel_moments([30],[.2],[-4],[0],slat,slon,np.full(4,-.4),np.full(4,-.2),q,40,4)
        np.testing.assert_allclose(a['density'][0],reverse['density'][0],rtol=1e-14)
        self.assertEqual(a['calm_fallback'].tolist(),[False,True,False]);self.assertEqual(a['missing_wind_fallback'].tolist(),[False,False,True])
        iso=kernel_moments([30],[.2],[0],[0],slat,slon,np.full(4,-.4),np.full(4,-.2),q,40,1)
        np.testing.assert_allclose(a['density'][1:],iso['density'][0],rtol=1e-14)

    def test_zero_support_and_beyond_taper_have_exact_background_fallback(self):
        m=kernel_moments([30],[0],[5],[0],[],[],[],[],[],40,4)
        self.assertTrue(np.isinf(m['nearest_km'][0]));self.assertEqual(m['count'][0],0)
        c=support_weight(m,40,1.75,.35);np.testing.assert_array_equal(blend([-.2],[.3],m,c),[-.2])
        np.testing.assert_array_equal(blend([-.2],[.3],m,c,spatial_only=True),[.3])
        m=kernel_moments([30],[0],[5],[0],[35],[0],[1],[2],[1],40,4)
        self.assertTrue(m['skipped_beyond_taper'][0]);self.assertEqual(support_weight(m,40,1.75,.35)[0],0.)

    def test_taper_gate_threshold_equality_and_signed_blending(self):
        m={'nearest_km':np.array([40,60,70,np.inf]),'density':np.ones(4),'innovation':np.full(4,-1.),'observation':np.full(4,-.5)}
        c=support_weight(m,40,1.75,.35);self.assertEqual(c[2],0.);self.assertEqual(c[3],0.);self.assertGreater(c[0],c[1])
        base=np.full(4,-.4);cams=np.full(4,.1);zero=np.zeros(4)
        np.testing.assert_array_equal(blend(base,cams,m,zero,sd=[.449,.45,.8,0],threshold=.45),[-.4,.1,.1,-.4])
        out=blend(base,cams,m,np.ones(4));np.testing.assert_allclose(out,-.9)
        with self.assertRaisesRegex(ValueError,'Invalid tree'):blend(base,cams,m,zero,sd=[0,np.nan,0,0],threshold=.45)

    def test_invalid_support_is_rejected_and_cell_area_changes_with_latitude(self):
        self.assertGreater(cell_area([10])[0],cell_area([50])[0])
        with self.assertRaisesRegex(ValueError,'Duplicate spatial'):kernel_moments([30],[0],[1],[0],[30,30],[0,0],[0,0],[0,0],[1,1],40,1)
        with self.assertRaisesRegex(ValueError,'Invalid kernel'):kernel_moments([30],[0],[1],[0],[30],[0],[np.nan],[0],[1],40,1)


if __name__=='__main__':unittest.main()
