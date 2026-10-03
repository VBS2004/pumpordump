"""Drift step 1 (research.md 4o): (a) v2 baseline, (b) time-decay weights, (c) recency ensemble."""
import sys
sys.argv = [sys.argv[0], '3']
import numpy as np, pandas as pd, lightgbm as lgb
import scratch3 as s3

COST, MARGIN, NF, GAP, SEEDS, HALF_LIFE = 0.3, 0.2, 14, 7200, 3, 7.0
LEVELS = [3, 4, 5, 7]
DRIFT = {'2026-09-22', '2026-09-23', '2026-09-24', '2026-09-25', '2026-09-26'}
d = s3.d
COLS = sum(s3.GROUPS.values(), [])
mx, fx = d.max_x.values, d.final_x.values


def fit_p(trn, val, k, weight=None):
    y = (trn.max_x.values >= k).astype(int)
    mcs = 150 if k <= 5 else 80
    p = 0
    for sd in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs, colsample_bytree=0.6,
                               reg_lambda=5.0, subsample=0.8, subsample_freq=1, random_state=sd, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[COLS].astype(float), y, sample_weight=weight).predict_proba(val[COLS].astype(float))[:, 1]
    return p / SEEDS


rows = []
for day in sorted(d.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val = d[d.day == day]
    trn = d[d.mt <= start - GAP]
    age_days = (trn.mt.max() - trn.mt.values) / 86400
    w = 0.5 ** (age_days / HALF_LIFE)
    o = pd.DataFrame({'day': day, 'idx': val.index})
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    for k in LEVELS:
        o[f'H{k}'] = held[trn.max_x.values < k].mean()
        o[f'b{k}'] = fit_p(trn, val, k, weight=w)
        parts = [fit_p(trn[trn.mt >= trn.mt.max() - nd * 86400], val, k) for nd in (7, 14)] + [fit_p(trn, val, k)]
        o[f'c{k}'] = np.mean(parts, axis=0)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows).set_index('idx')
B = pd.read_parquet('cache/oofB.parquet')
assert (B.index.values == R.index.values).all()
for k in LEVELS:
    R[f'a{k}'] = B[f'p{k}']
R.to_parquet('cache/oof_drift1.parquet')

idx, days = R.index.values, R.day.values
H = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
m_, f_ = mx[idx], fx[idx]
drift = np.isin(days, list(DRIFT))
print(f'\n{"config":<26}{"trades":>7}{"pnl":>8}{"days>0":>8}{"gap":>7}{"ratio":>7}{"| drift: trades":>16}{"gap":>7}{"ratio":>7}{"pnl":>7}')
for tag, name in (('a', '(a) v2 baseline'), ('b', '(b) time-decay hl=7d'), ('c', '(c) recency ensemble')):
    P = np.minimum.accumulate(R[[f'{tag}{k}' for k in LEVELS]].values, axis=1)
    ev = P * (lv - 1 - COST) + (1 - P) * H
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev = ev[np.arange(len(tp)), best]
    pp = P[np.arange(len(tp)), best]
    hit = (m_ >= tp).astype(float)

    def stats(mask):
        s = buy & mask
        return s.sum(), pev[s].mean() - pnl[s].mean(), hit[s].mean() / pp[s].mean(), pnl[s].sum()

    n, gap, ratio, tot = stats(np.ones(len(tp), bool))
    dn, dgap, dratio, dtot = stats(drift)
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<26}{n:7d}{tot:8.1f}{int((dp > 0).sum()):>5}/14{gap:7.3f}{ratio:7.2f}{dn:16d}{dgap:7.3f}{dratio:7.2f}{dtot:7.1f}')
    # decision-independent: top 10% by P(3x) per fold
    t = pd.DataFrame({'day': days, 'p': P[:, 0], 'y': (m_ >= 3).astype(float)})
    top = t[t.p >= t.groupby('day').p.transform(lambda x: x.quantile(0.9))]
    g = top.groupby(top.day.isin(DRIFT)).agg(pred=('p', 'mean'), real=('y', 'mean'))
    print(f'{"":<26}top-10% P(3x): other folds pred {g.loc[False,"pred"]:.3f} real {g.loc[False,"real"]:.3f} '
          f'(ratio {g.loc[False,"real"]/g.loc[False,"pred"]:.2f}) | drift folds pred {g.loc[True,"pred"]:.3f} '
          f'real {g.loc[True,"real"]:.3f} (ratio {g.loc[True,"real"]/g.loc[True,"pred"]:.2f})')
