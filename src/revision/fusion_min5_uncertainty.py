"""Complete same-population native5 fusion comparisons; no score filtering."""
import pandas as pd
from .fusion_uncertainty import (POOLS, CONTEXTS, fusion_id, append_contexts,
    audit_case_risks, contrast_catalogue as component_contrasts)


def catalogue(recipes, rf_catalogue):
    if len(recipes) != 900 or len({r['recipe'] for r in recipes}) != 900:
        raise ValueError('All 900 unique recipes required')
    if len(rf_catalogue) != 100 or rf_catalogue.result_id.duplicated().any():
        raise ValueError('All 100 unique native5 reference series required')
    records = []
    for pool in CONTEXTS:
        part = rf_catalogue[rf_catalogue.pool.eq(pool)]
        if len(part) != 20 or part.kind.value_counts().to_dict() != {'forest':18, 'baseline':2}:
            raise ValueError('All eighteen RF and two CAMS references required')
        forests = part[part.kind.eq('forest')]
        if forests.training_minimum_native.value_counts().to_dict() != {1:16,5:2}:
            raise ValueError('Both training thresholds must remain distinct')
        for recipe in recipes:
            records.append(dict(result_id=fusion_id(recipe['recipe'], pool), pool=pool,
                kind='fusion', evaluation_minimum_native=5,
                training_minimum_native=1 if recipe['base'] is not None else 0, **recipe))
        for row in part.to_dict('records'):
            expected = 'eval_native5::'+row['candidate_id']+'::'+pool
            if row['result_id'] != expected: raise ValueError('Native5 reference identity differs')
            records.append(dict(result_id=row['result_id'], pool=pool, kind=row['kind'],
                recipe=None, base=row['architecture']+'__'+row['sampling_arm'], branch='external_reference',
                gate=None, L=None, aspect=None, taper_end=None, density_constant=None, kernel=None,
                architecture=row['architecture'], sampling_arm=row['sampling_arm'],
                training_minimum_native=int(row['training_minimum_native']), evaluation_minimum_native=5))
    result = pd.DataFrame(records).sort_values('result_id').reset_index(drop=True)
    if len(result) != 4600 or result.result_id.duplicated().any(): raise ValueError('Complete unique result scope required')
    return result


def contrast_catalogue(recipes, meta):
    # The frozen component enumerator recognizes RF references as "refinement".
    # Project only that dispatch label; preserve original training-native metadata
    # and result IDs in the reported catalogue and every comparison.
    dispatch = meta.copy()
    dispatch.loc[dispatch.kind.eq('forest'), 'kind'] = 'refinement'
    out = component_contrasts(recipes, dispatch)
    if len(out) != 130470: raise ValueError('All fixed component and 20-reference contrasts required')
    return out


def unchanged_background_id(recipe, pool):
    architecture, arm = recipe['base'].rsplit('__', 1)
    return 'eval_native5::forest::1::'+architecture+'::'+arm+'::'+pool
