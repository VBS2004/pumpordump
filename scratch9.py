"""Selection-noise fixes (research.md 4q): (a) v2, (d) pessimistic day-bootstrap estimate, (e) per-level isotonic."""
import sys
sys.argv = [sys.argv[0], '3']
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
import scratch3 as s3

COST, NF, GAP, SEEDS, NBOOT, Q = 0.3, 14, 7200, 3, 10, 25
LEVELS = [3, 4, 5, 7]
d = s3.d
COLS = sum(s3.GROUPS.values(), [])
mx, fx = d.max_x.values, d.final_x.values


def model(k, seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150 if k <= 5 else 80,
                              colsample_bytree=0.6, reg_lambda=5.0, subsample=0.8, subsample_freq=1,
                              random_state=seed, verbose=-1, n_jobs=4)


def fit_p(trn, val, k, seeds=range(SEEDS), weight=None):
    y = (trn.max_x.values >= k).astype(int)
    return np.mean([model(k, s).fit(trn[COLS].astype(float), y, sample_weight=weight)
                    .predict_proba(val[COLS].astype(float))[:, 1] for s in seeds], axis=0)


A = pd.read_parquet('cache/oof_drift1.parquet')          # holds the v2 predictions as a3..a7
rows = []
for fi, day in enumerate(sorted(d.day.unique())[-NF:]):
    start = pd.Timestamp(day).timestamp()
    val = d[d.day == day]
    trn = d[d.mt <= start - GAP]
    o = pd.DataFrame({'day': day, 'idx': val.index})
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    tdays = np.array(sorted(trn.day.unique()))
    rng = np.random.default_rng(1000 + fi)
    blocks = [tdays[-8:-4], tdays[-4:]]
    for k in LEVELS:
        o[f'H{k}'] = held[trn.max_x.values < k].mean()
        o[f'a{k}'] = A.loc[val.index, f'a{k}'].values
        # (d) day bootstrap
        boots = []
        for b in range(NBOOT):
            pick = rng.choice(tdays, size=len(tdays), replace=True)
            cnt = pd.Series(pick).value_counts()
            w = trn.day.map(cnt).fillna(0).values
            boots.append(fit_p(trn[w > 0], val, k, seeds=[b], weight=w[w > 0]))
        o[f'd{k}'] = np.percentile(np.vstack(boots), Q, axis=0)
        # (e) isotonic on inner out-of-fold scores
        ps, ys = [], []
        for blk in blocks:
            bv = trn[trn.day.isin(blk)]
            bt = trn[trn.mt <= pd.Timestamp(str(blk[0])).timestamp() - GAP]
            ps.append(fit_p(bt, bv, k)); ys.append((bv.max_x.values >= k).astype(int))
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(np.concatenate(ps), np.concatenate(ys))
        o[f'e{k}'] = iso.predict(o[f'a{k}'].values)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows).set_index('idx')
R.to_parquet('cache/oof_sel.parquet')

idx, days = R.index.values, R.day.values
H = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
m_, f_ = mx[idx], fx[idx]
print(f'\n{"config":<34}{"trades":>7}{"pnl":>8}{"days>0":>8}{"pred EV":>9}{"real":>7}{"gap":>7}{"ratio":>7}   per-level ratio (n)')
for tag, name, margin in (('a', '(a) v2 baseline, margin 0.2', 0.2), ('d', '(d) pessimistic, margin 0', 0.0),
                          ('e', '(e) isotonic, margin 0', 0.0), ('d', 'ref: (d) at margin 0.2', 0.2),
                          ('e', 'ref: (e) at margin 0.2', 0.2)):
    P = np.minimum.accumulate(R[[f'{tag}{k}' for k in LEVELS]].values, axis=1)
    ev = P * (lv - 1 - COST) + (1 - P) * H
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > margin, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev, pp = ev[np.arange(len(tp)), best], P[np.arange(len(tp)), best]
    hit = (m_ >= tp).astype(float)
    dp = pd.Series(pnl).groupby(days).sum()
    lvl = ' '.join(f'{k}:{hit[tp == k].mean() / pp[tp == k].mean():.2f}({int((tp == k).sum())})' for k in LEVELS if (tp == k).any())
    if buy.any():
        print(f'{name:<34}{buy.sum():7d}{pnl.sum():8.1f}{int((dp > 0).sum()):>5}/14{pev[buy].mean():9.3f}{pnl[buy].mean():7.3f}'
              f'{pev[buy].mean() - pnl[buy].mean():7.3f}{hit[buy].mean() / pp[buy].mean():7.2f}   {lvl}')
    else:
        print(f'{name:<34}      0 trades')
