"""Повтор экспериментов: python experiments/optimize.py из папки проекта."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error as mae
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments'
SEED = 42


def candidates():
    # Каждый ключ однозначно задаёт рецепт. Первый - прежний победитель.
    forest = dict(n_estimators=200, random_state=SEED, n_jobs=1)
    models = {'original_RF': RandomForestRegressor(**forest, max_features=.8)}
    for leaf in (1, 3):
        models[f'ExtraTrees_leaf{leaf}'] = ExtraTreesRegressor(**forest, min_samples_leaf=leaf)
        models[f'class_RF_leaf{leaf}'] = RandomForestClassifier(**forest, max_features=.8, min_samples_leaf=leaf)
    for C in (.5, 2, 8):
        for gamma in (.025, .1, .4):
            for epsilon in (.02, .15):
                models[f'SVR_C{C}_g{gamma}_e{epsilon}'] = make_pipeline(
                    StandardScaler(), SVR(C=C, gamma=gamma, epsilon=epsilon))
    for loss in ('absolute_error', 'squared_error'):
        for leaves in (7, 15):
            models[f'boost_{loss}_{leaves}'] = HistGradientBoostingRegressor(
                loss=loss, max_iter=160, learning_rate=.045, max_leaf_nodes=leaves,
                min_samples_leaf=15, l2_regularization=1, early_stopping=False, random_state=SEED)
    return models


def predictions(X, y, Xt, without_alcohol=False, only=None):
    if without_alcohol:
        X, Xt = X.drop(columns='alcohol'), Xt.drop(columns='alcohol')
    pred = {}
    blend = 'blend_RF_SVR'
    svr = 'SVR_C2_g0.1_e0.02'
    for name, estimator in candidates().items():
        keys = ([name + '_mean', name + '_median', name + '_half'] if name.startswith('class_RF') else [name])
        if only is not None and only not in keys and not (only == blend and name in ('original_RF', svr)):
            continue
        model = clone(estimator).fit(X, y)
        if name.startswith('class_RF'):
            # Условная медиана минимизирует ожидаемую абсолютную ошибку.
            prob = model.predict_proba(Xt)
            median = model.classes_[(np.cumsum(prob, axis=1) >= .5).argmax(axis=1)]
            mean = prob @ model.classes_
            for key, estimate in zip(keys, (mean, median, .5 * (median + mean))):
                pred[key] = estimate
        else:
            pred[name] = model.predict(Xt)
    if only in (None, blend):
        pred[blend] = .5 * (pred['original_RF'] + pred[svr])
    return pred if only is None else pred[only]


def run():
    d = pd.read_csv(ROOT / 'winequality-red.csv', sep=';')
    X, y = d.drop(columns='quality'), d.quality
    s = pd.read_csv(ROOT / 'artifacts/split_indices.csv').sort_values('row_id')
    assert np.array_equal(s.row_id, np.arange(len(d)))
    groups = d.groupby(list(X.columns), sort=True).ngroup().to_numpy()
    assert np.array_equal(groups, s.group_id)
    assert s.groupby('group_id').split.nunique().max() == 1
    tr, va, te = [s.loc[s.split == part, 'row_id'].to_numpy() for part in ('train','validation','test')]
    folds = GroupKFold(5, shuffle=True, random_state=SEED)
    records, cvpred = [], {}
    for fold, (a,b) in enumerate(folds.split(X.iloc[tr], groups=groups[tr]), 1):
        a, b = tr[a], tr[b]
        assert not set(groups[a]).intersection(groups[b])
        for name, p in predictions(X.iloc[a], y.iloc[a], X.iloc[b]).items():
            records.append((name, fold, len(b), mae(y.iloc[b],p)))
            cvpred.setdefault(name, []).extend(zip(b.tolist(), p.tolist()))
    f = pd.DataFrame(records, columns=['candidate','fold','rows','MAE'])
    f.to_csv(OUT / 'fold_scores.csv', index=False)
    scores = pd.DataFrame([(k, mae(y.iloc[[i for i,_ in v]], [z for _,z in v])) for k,v in cvpred.items()],
                          columns=['candidate','CV_MAE']).sort_values('CV_MAE',kind='stable')
    scores.to_csv(OUT / 'ranking.csv',index=False)
    winner = scores.iloc[0].candidate
    # Заранее заданное правило: при отсутствии выигрыша на validation сохраняется исходный лес.
    def estimate(name, idx, omit=False):
        return predictions(X.iloc[tr], y.iloc[tr], X.iloc[idx], omit, name)
    ref, val = estimate('original_RF', va), estimate(winner, va)
    val0, val1 = mae(y.iloc[va], ref), mae(y.iloc[va], val)
    final = winner if val1 < val0 else 'original_RF'
    no_alc = mae(y.iloc[va], estimate(final, va, True))
    # Тест используется один раз для сравнения зафиксированного рецепта и контроля.
    ref_test, pred = estimate('original_RF', te), estimate(final, te)
    def metrics(p):
        diff = np.abs(y.iloc[te].to_numpy()-p)
        return dict(MAE=diff.mean(), within_half=(diff<=.5).mean(), within_one=(diff<=1).mean())
    test = pd.DataFrame({'row_id':te,'quality':y.iloc[te].to_numpy(),'old':ref_test,'new':pred,'group':groups[te]})
    test.to_csv(OUT/'test_pair.csv',index=False)
    # Парный бутстрэп целыми группами; сохраняется вес строк внутри группы.
    delta = np.abs(test.old-test.quality) - np.abs(test.new-test.quality)
    agg = delta.groupby(test.group).agg(['sum','size']).to_numpy()
    draws = np.random.default_rng(SEED).integers(len(agg),size=(5000,len(agg)))
    sums = agg[draws].sum(axis=1)
    ci = np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist()
    result = dict(cv_winner=winner,final=final,valid_reference=val0,valid_winner=val1,
                  valid_final_without_alcohol=no_alc,test_reference=metrics(ref_test),test_final=metrics(pred),
                  paired_test_gain_ci95=ci,seed=SEED)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(scores.head(10).to_string(index=False),json.dumps(result,indent=2),sep='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
