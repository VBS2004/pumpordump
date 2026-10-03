"""Model-setting variants and feature importance on the feature sets from scratch3."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
import scratch3 as s3

ALL = sum(s3.GROUPS.values(), [])
BP = s3.GROUPS['base'] + s3.GROUPS['pool']
VARIANTS = {
    'current  (15 leaves, mcs80, col.6)': dict(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=80, colsample_bytree=0.6, reg_lambda=5.0),
    'small    (7 leaves, mcs150)':        dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150, colsample_bytree=0.6, reg_lambda=5.0),
    'tiny     (4 leaves, mcs200)':        dict(n_estimators=400, learning_rate=0.03, num_leaves=4, min_child_samples=200, colsample_bytree=0.6, reg_lambda=10.0),
    'large    (31 leaves, mcs50)':        dict(n_estimators=250, learning_rate=0.03, num_leaves=31, min_child_samples=50, colsample_bytree=0.6, reg_lambda=5.0),
    'extra    (extra_trees, 15 leaves)':  dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=80, colsample_bytree=0.6, reg_lambda=5.0, extra_trees=True),
}
cur = {}
def make_fp(params):
    def fp(trn, val, cols):
        y = (trn.max_x.values >= s3.K).astype(int); p = 0
        for sd in range(s3.SEEDS):
            m = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, random_state=sd, verbose=-1, n_jobs=4, **params)
            p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
        return p / s3.SEEDS
    return fp
rows = []
for name, params in VARIANTS.items():
    s3.fit_predict = make_fp(params)
    for label, cols in (('all', ALL), ('base+pool', BP)):
        r, _ = s3.run(cols, f'{label} | {name}')
        rows.append(r)
R = pd.DataFrame(rows)[['set', 'auc_pooled', 'auc_fold', 'top2%_lift', 'top5%_lift', 'top10%_lift', 'ev_trades', 'ev_hit', 'be_hit', 'ev_pnl']]
pd.set_option('display.width', 250, 'display.max_colwidth', 60)
print(R.round(3).to_string(index=False))

# importance: train on everything but the last 14 days, gain-based
d = s3.d; start = pd.Timestamp(sorted(d.day.unique())[-s3.NFOLDS]).timestamp()
trn = d[d.mt <= start - s3.GAP]
imp = 0
for sd in range(3):
    m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.6, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=4, importance_type='gain')
    m.fit(trn[ALL].astype(float), (trn.max_x.values >= s3.K).astype(int)); imp = imp + m.feature_importances_
imp = pd.Series(imp / imp.sum(), index=ALL).sort_values(ascending=False)
print('\n== feature importance (share of total gain), all features, K=%g ==' % s3.K)
print(imp.head(20).round(3).to_string()); print('... bottom 10:'); print(imp.tail(10).round(4).to_string())
