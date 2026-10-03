"""Holdings test (research.md 4s): v1 features vs v1 + holdings, v2 decision layer."""
import sys
sys.argv = [sys.argv[0], '3']
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import scratch3 as s3, feats_hold

COST, MARGIN, NF, GAP, SEEDS = 0.3, 0.2, 14, 7200, 3
LEVELS = [3, 4, 5, 7]
HF = feats_hold.build()
d = s3.d.merge(HF, on='mint', how='left')
assert (d.mint.values == s3.d.mint.values).all()
BASE = sum(s3.GROUPS.values(), [])
HOLD = [c for c in HF.columns if c.startswith('h_')]
mx, fx = d.max_x.values, d.final_x.values


def fit_p(trn, val, k, cols):
    y = (trn.max_x.values >= k).astype(int)
    return np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150 if k <= 5 else 80,
                                       colsample_bytree=0.6, reg_lambda=5.0, subsample=0.8, subsample_freq=1, random_state=s,
                                       verbose=-1, n_jobs=4).fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
                    for s in range(SEEDS)], axis=0)


A = pd.read_parquet('cache/oof_drift1.parquet')
rows = []
for day in sorted(d.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = d[d.day == day], d[d.mt <= start - GAP]
    o = pd.DataFrame({'day': day, 'idx': val.index})
    for k in LEVELS:
        o[f'a{k}'] = A.loc[val.index, f'a{k}'].values
        o[f'h{k}'] = fit_p(trn, val, k, BASE + HOLD)
        o[f'H{k}'] = A.loc[val.index, f'H{k}'].values
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows).set_index('idx')
R.to_parquet('cache/oof_hold.parquet')
idx, days = R.index.values, R.day.values
m_, f_ = mx[idx], fx[idx]

# per-day AUC per level, paired bootstrap over days
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((m_[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS]
                    for dd in ud]) for t in 'ah'}
diff = (auc['h'] - auc['a']).mean(axis=1)                # per day, mean over levels
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\nmean AUC per level (pooled over days):')
for j, k in enumerate(LEVELS):
    print(f'  tp {k}: v1 {roc_auc_score((m_ >= k).astype(int), R[f"a{k}"]):.4f}  +holdings {roc_auc_score((m_ >= k).astype(int), R[f"h{k}"]):.4f}')
print(f'mean per-day AUC gain over levels: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days with gain: {(diff > 0).sum()}/14')

H = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
for t, name in (('a', 'v2 (v1 features)'), ('h', 'v2 + holdings')):
    P = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    ev = P * (lv - 1 - COST) + (1 - P) * H
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev, pp = ev[np.arange(len(tp)), best], P[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<18} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}')

# importance of the holdings columns in a model on all training days before the folds
trn = d[d.mt <= pd.Timestamp(ud[0]).timestamp() - GAP]
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150, colsample_bytree=0.6, reg_lambda=5.0,
                       subsample=0.8, subsample_freq=1, random_state=0, verbose=-1, n_jobs=4, importance_type='gain')
m.fit(trn[BASE + HOLD].astype(float), (trn.max_x.values >= 3).astype(int))
imp = pd.Series(m.feature_importances_ / m.feature_importances_.sum(), index=BASE + HOLD).sort_values(ascending=False)
print('\nholdings columns, gain share and rank (tp 3):')
for c in HOLD:
    print(f'  {c:<20} {imp[c]:.3f}  rank {list(imp.index).index(c) + 1}/{len(imp)}')
