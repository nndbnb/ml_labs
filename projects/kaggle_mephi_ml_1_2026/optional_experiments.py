"""Optional CatBoost and LightGBM comparisons on notebook split 42.

Run from this folder after installing requirements-experiments.txt. The main
solution.ipynb does not need these extra packages.
"""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

nb = json.loads(Path('solution.ipynb').read_text(encoding='utf-8'))
state = {'__name__': '__main__'}
for i in (2, 4, 6):
    exec(compile(''.join(nb['cells'][i]['source']), f'cell-{i}', 'exec'), state)
exec(compile(''.join(nb['cells'][8]['source']).split('baseline =')[0], 'feature-functions', 'exec'), state)
X_fit, X_valid, y_fit, y_valid = [state[k] for k in ('X_fit', 'X_valid', 'y_fit', 'y_valid')]
metric = state['rmsle']
features = {'raw': lambda x: x.copy(),
            'derived': state['build_features'],
            'advanced': state['build_features_advanced']}
rows, predictions = [], {}

def record(name, model, transformed_fit, transformed_valid, cats=None):
    started = perf_counter()
    if cats is None:
        model.fit(transformed_fit, np.log1p(y_fit))
    else:
        model.fit(transformed_fit, np.log1p(y_fit), cat_features=cats)
    pred = np.maximum(np.expm1(model.predict(transformed_valid)), 0)
    rows.append({'model': name, 'rmsle': metric(y_valid, pred), 'fit_seconds': round(perf_counter()-started, 2)})
    predictions[name] = pred
    print(name, round(rows[-1]['rmsle'], 6), flush=True)

for name, feature_name, depth, iterations in [
    ('cat_raw_d6', 'raw', 6, 900),
    ('cat_derived_d6', 'derived', 6, 900),
    ('cat_advanced_d6', 'advanced', 6, 900),
    ('cat_advanced_d8', 'advanced', 8, 900),
    ('cat_advanced_d5', 'advanced', 5, 1200),
]:
    fit, valid = features[feature_name](X_fit), features[feature_name](X_valid)
    cats = list(fit.select_dtypes(include=['object', 'string', 'category']).columns)
    model = CatBoostRegressor(iterations=iterations, depth=depth, learning_rate=.05, l2_leaf_reg=5,
                              loss_function='RMSE', random_seed=42, thread_count=4, verbose=False,
                              allow_writing_files=False)
    record(name, model, fit, valid, cats=cats)

for name, feature_name, iterations, leaves, minleaf in [
    ('lgbm_derived_31', 'derived', 900, 31, 20),
    ('lgbm_advanced_31', 'advanced', 900, 31, 20),
    ('lgbm_advanced_15', 'advanced', 1100, 15, 15),
]:
    model = Pipeline([
        ('derived', FunctionTransformer(features[feature_name], validate=False)),
        ('encode', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                                       make_column_selector(dtype_include=['object','string','category']))],
                                     remainder='passthrough', sparse_threshold=0)),
        ('regressor', LGBMRegressor(n_estimators=iterations, num_leaves=leaves, min_child_samples=minleaf,
                                    learning_rate=.04, reg_lambda=.2, max_depth=-1, verbosity=-1,
                                    n_jobs=4, random_state=42))])
    record(name, model, X_fit, X_valid)

blend = np.expm1((np.log1p(predictions['cat_advanced_d6']) + np.log1p(predictions['lgbm_advanced_31'])) / 2)
rows.append({'model': 'blend_cat_lgbm', 'rmsle': metric(y_valid, blend), 'fit_seconds': None})
output = Path('results/optional_experiments.csv')
pd.DataFrame(rows).sort_values('rmsle').to_csv(output, index=False)
print('Saved', output)
