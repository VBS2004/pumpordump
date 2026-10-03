"""Wallet test (research.md 4w): v3 features vs v3 + wallet features, refreshed window, v3 decision layer."""
import sys
PLACEBO = 'placebo' in sys.argv
NOARCHIVE = 'noarchive' in sys.argv
sys.argv = [sys.argv[0], '3']
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import scratch3 as s3, feats_hold, feats_wallet as W

COST, MARGIN, NF, GAP, SEEDS = 0.3, 0.2, 14, 7200, 3
LEVELS = [3, 4, 5, 7]
d = s3.d.merge(feats_hold.build(), on='mint', how='left')
assert (d.mint.values == s3.d.mint.values).all()
P = W.participation()
if NOARCHIVE:                                                 # worst case: the bot only mounts the window's tapes
    P = P[P.day >= d.day.min()]
lf = W.label_free(P, d.set_index('mint').day)
lab = d[['mint', 'mt', 'max_x']].copy()
if PLACEBO:                                                   # outcomes shuffled across tokens: records become noise
    lab['max_x'] = np.random.default_rng(7).permutation(lab.max_x.values)
H = W.history(P, lab)
roll = W.outcome(P, H, d[['mint', 'mt']])                          # valid for every training row (one-hour rule)
d = d.merge(lf, left_on='mint', right_index=True, how='left').merge(roll, left_on='mint', right_index=True, how='left')
assert (d.mint.values == s3.d.mint.values).all()
BASE = sum(s3.GROUPS.values(), []) + [c for c in d.columns if c.startswith('h_')]
WC = W.W_COLS
mx, fx = d.max_x.values, d.final_x.values
print(f'window {d.day.min()}..{d.day.max()}, {len(d)} tokens; features base {len(BASE)}, wallet {len(WC)}')


def fit_p(trn, val, k, cols):
    y = (trn.max_x.values >= k).astype(int)
    return np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150 if k <= 5 else 80,
                                       colsample_bytree=0.6, reg_lambda=5.0, subsample=0.8, subsample_freq=1, random_state=s,
                                       verbose=-1, n_jobs=4).fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
                    for s in range(SEEDS)], axis=0)


rows = []
for day in sorted(d.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = d[d.day == day].copy(), d[d.mt <= start - GAP]
    # test-day rows: wallet records from the training window only
    fixed = W.outcome(P, H, val[['mint', 'mt']], at_time=start - 3600)
    for c in ('w_rep_mean', 'w_smart_share', 'w_cold_share'):
        val[c] = val.mint.map(fixed[c]).values
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'idx': val.index})
    for k in LEVELS:
        o[f'H{k}'] = held[trn.max_x.values < k].mean()
        o[f'b{k}'] = fit_p(trn, val, k, BASE)
        o[f'w{k}'] = fit_p(trn, val, k, BASE + WC)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows).set_index('idx')
assert (d.loc[R.index, 'mint'].values == R.mint.values).all()
R.to_parquet('cache/oof_wallet_placebo.parquet' if PLACEBO else 'cache/oof_wallet_noarchive.parquet' if NOARCHIVE else 'cache/oof_wallet.parquet')
idx, days = R.index.values, R.day.values
m_, f_ = mx[idx], fx[idx]

ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((m_[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud])
       for t in 'bw'}
diff = (auc['w'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (m_ >= k).astype(int)
    print(f'  tp {k}: v3 {roc_auc_score(y, R[f"b{k}"]):.4f}  +wallet {roc_auc_score(y, R[f"w{k}"]):.4f}')
print(f'mean per-day AUC gain over levels: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days with gain: {(diff > 0).sum()}/14')

Hk = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
for t, name in (('b', 'v3'), ('w', 'v3 + wallet')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev, pp = ev[np.arange(len(tp)), best], Pm[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<12} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}')

trn = d[d.mt <= pd.Timestamp(ud[0]).timestamp() - GAP]
m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150, colsample_bytree=0.6, reg_lambda=5.0,
                       subsample=0.8, subsample_freq=1, random_state=0, verbose=-1, n_jobs=4, importance_type='gain')
m.fit(trn[BASE + WC].astype(float), (trn.max_x.values >= 3).astype(int))
imp = pd.Series(m.feature_importances_ / m.feature_importances_.sum(), index=BASE + WC).sort_values(ascending=False)
print('\nwallet columns, gain share and rank (tp 3):')
for c in WC:
    print(f'  {c:<16} {imp[c]:.3f}  rank {list(imp.index).index(c) + 1}/{len(imp)}')
