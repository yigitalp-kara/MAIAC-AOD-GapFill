import numpy as np
import pandas as pd
import unittest
from src.revision.fusion_family import KERNELS, empty_moments, kernel_family
from src.revision.fusion_numerics import kernel_moments, support_rows, collapse_support
from src.revision.fusion_evaluation import catalogue, temporal_reductions, score_family, identity_digest

CANDIDATES = [{'architecture': a, 'sampling_arm': 'natural'} for a in
    ('residual_derived_with_coordinates', 'residual_derived_without_coordinates', 'residual_raw_with_coordinates')]


def test_family_matches_frozen_oracle(chunk):
    rng = np.random.default_rng(80)
    slat, slon = rng.uniform(20, 45, 2500), rng.uniform(-12, 15, 2500)
    qlat = np.array([31., 22., 37., 40., 10., 80.]); qlon = np.array([0., -11., 14., 10., 35., 90.])
    u, v = np.array([8., .1, np.nan, -12., 2., 1.]), np.array([2., .1, 3., -1., 1., 1.])
    innovation, obs, quality = rng.normal(0, .3, 2500), rng.normal(.2, .3, 2500), rng.uniform(.05, 1, 2500)
    args = (qlat, qlon, u, v, slat, slon, innovation, obs, quality)
    all_moments = kernel_family(*args, chunk=chunk)
    for k, (L, a) in enumerate(KERNELS):
        oracle = kernel_moments(*args, L, a, chunk=3)
        for key, values in oracle.items():
            if values.dtype.kind in 'bu': np.testing.assert_array_equal(all_moments[key][k], values)
            else: np.testing.assert_allclose(all_moments[key][k], values, rtol=3e-13, atol=1e-13)


def test_empty_support_flags_and_invalid_duplicate():
    args = ([25., 30.], [0., 2.], [.1, np.nan], [0., 2.], [], [], [], [], [])
    actual = kernel_family(*args)
    for k, (L, a) in enumerate(KERNELS):
        expected = kernel_moments(*args, L, a)
        for name in actual: np.testing.assert_array_equal(actual[name][k], expected[name])
    with unittest.TestCase().assertRaisesRegex(ValueError, 'Duplicate'):
        kernel_family([30], [0], [1], [2], [30, 30], [0, 0], [1, 1], [1, 1], [1, 1])


def test_reduction_commutes_with_complete_masks_and_geography():
    tokens = ['20170011000T', '20170011010T', '20170011050T', '20170011000A']
    f = pd.DataFrame([dict(orbit_token=t, flat_grid_index=i, maiac_aod=.1*j+i/100,
        cams_aod550=.02*j, observed_native_pixels=i%5+1, geometry_native_pixels=8)
        for j, t in enumerate(tokens) for i in range(8)])
    allowed = np.array([1, 1, 0, 1, 1, 0, 1, 1], bool); mask = np.array([0, 1, 0, 0, 1, 0, 0, 0], bool)
    packed = np.packbits(mask, bitorder='little')
    for minimum in (1, 5):
        for window in (0, 10, 30):
            selection, reduced = temporal_reductions(f, tokens, window, minimum)
            for t in tokens:
                oracle = collapse_support(support_rows(f, tokens, t, packed, allowed, window, minimum))
                r = reduced[selection[t]]; ids = r.flat_grid_index.to_numpy(dtype=int)
                actual = r.loc[allowed[ids] & ~mask[ids]].reset_index(drop=True)
                pd.testing.assert_frame_equal(actual, oracle)


def test_catalogue_complete_and_no_duplicated_baselines():
    c = catalogue(CANDIDATES); assert len(c) == 900
    counts = pd.DataFrame(c).branch.value_counts().to_dict()
    assert counts == dict(gate_fusion=648, fusion=216, spatial_only=24, gate=9, background=3)
    assert all(x['aspect'] == 1 for x in c if x['branch'] == 'spatial_only')
    assert len({x['recipe'] for x in c}) == 900


def test_membership_specific_scores_independent_full_family():
    targets = pd.DataFrame({'maiac_aod': [-.1, .2, .8], 'cams_aod550': [.05, .1, .3]})
    # Target zero occurs in two masks with different innovations and support.
    links = pd.DataFrame({'eval_row': [0, 1, 0, 2, 1], 'case_row': [0, 0, 1, 1, 2]})
    cases = pd.DataFrame({'case_id': ['a', 'b', 'stress', 'empty'], 'date': ['2017-01-15']*4,
        'pool': ['primary']*4, 'arm': ['calendar', 'weather', 'circle', 'calendar'],
        'N': [20, 30, 5, 0], 'n_256': [2, 2, 1, 0], 'ipw_256': [10., 15., 5., np.nan]})
    moments = empty_moments(5)
    moments['innovation'][:] = [.4, -.5, -.2, .1, 2.]
    moments['observation'][:] = [.5, -.3, -.15, .6, 2.3]
    moments['density'][:] = [.4, .2, .7, .1, 0.]
    moments['nearest_km'][:] = [1., 35., 12., 110., np.inf]
    backgrounds = {c['architecture']+'__natural': np.array([-.2, .4, .7])+i*.01 for i, c in enumerate(CANDIDATES)}
    dispersions = {k: np.array([.2, .45, .8]) for k in backgrounds}
    recipes = catalogue(CANDIDATES)
    stats, risks, coverage, _ = score_family(targets, links, cases, backgrounds, dispersions, moments, recipes, 'primary')
    qi, ci = links.eval_row.to_numpy(), links.case_row.to_numpy()
    cams, truth = targets.cams_aod550.to_numpy()[qi], targets.maiac_aod.to_numpy()[qi]
    for recipe in recipes:
        base = cams.copy() if recipe['base'] is None else backgrounds[recipe['base']][qi].copy()
        if recipe['gate'] is not None:
            base = np.where(dispersions[recipe['base']][qi] < recipe['gate'], base, cams)
        if recipe['kernel'] is not None:
            k = recipe['kernel']; L = recipe['L']; z = np.clip((moments['nearest_km'][k]-L)/(L*(recipe['taper_end']-1)), 0, 1)
            weight = (1-np.exp(-moments['density'][k]/recipe['density_constant']))*(1-3*z*z+2*z*z*z)
            analysis = moments['observation'][k] if recipe['branch'] == 'spatial_only' else cams+moments['innovation'][k]
            base = (1-weight)*base+weight*analysis
        mid = 'primary__'+recipe['recipe']; rows = stats.loc[stats.model.eq(mid)].reset_index(drop=True)
        for j in range(4):
            use = ci == j; expected = np.sum((base[use]-truth[use])**2)*(cases.ipw_256[j] if use.any() else 0)
            np.testing.assert_allclose(rows.weighted_sse[j], expected, rtol=1e-12, atol=1e-12)
        expected = np.mean([np.mean((base[ci == j]-truth[ci == j])**2) for j in (0, 1)])
        np.testing.assert_allclose(risks.loc['2017-01-15', mid], expected, rtol=1e-12, atol=1e-14)
    assert coverage.loc[('2017-01-15', 'calendar'), 'registered_cases'] == 2
    assert coverage.loc[('2017-01-15', 'calendar'), 'nonempty_cases'] == 1


def test_target_identity_detects_order_and_token_change():
    f = pd.DataFrame({'date': ['2017-01-15']*2, 'target_id': np.array([1, 2], 'u4'),
                      'orbit_token': ['20170151000T']*2, 'flat_grid_index': np.array([10, 11], 'i4')})
    assert identity_digest(f) != identity_digest(f.iloc[::-1])
    g = f.copy(); g.loc[0, 'orbit_token'] = '20170151000A'
    assert identity_digest(f) != identity_digest(g)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, function in list(globals().items()):
        if name.startswith('test_') and name != 'test_family_matches_frozen_oracle':
            suite.addTest(unittest.FunctionTestCase(function))
    for chunk in (1, 7, 32):
        suite.addTest(unittest.FunctionTestCase(lambda c=chunk: test_family_matches_frozen_oracle(c),
            description=f'family versus frozen oracle, chunk {chunk}'))
    return suite
