"""Pre-registered test (research.md 4l): (i) v1, (ii) v1 levels 3-7, (iii) joint monotone model + Platt calibration.
Same 14 folds, same features, margin 0.2 for all. Primary metric: realized / predicted on the chosen trades."""
import sys
sys.argv = [sys.argv[0], '3']
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
import scratch3 as s3

COST, MARGIN, NF, GAP, SEEDS = 0.3, 0.2, 14, 7200, 3
K_TRAIN = [2, 3, 4, 5, 7, 10, 15]
K_DEC = [3, 4, 5, 6, 7, 8, 10]
d = s3.d
COLS = sum(s3.GROUPS.values(), [])
mx, fx = d.max_x.values, d.final_x.values
held_all = np.maximum(fx - 1 - COST, -1.0)


def stack(X, ks):
    return np.vstack([np.column_stack([X, np.full(len(X), np.log(k))]) for k in ks])


def fit_joint(trn):
    X = trn[COLS].astype(float).values
    Xs = stack(X, K_TRAIN)
    ys = np.concatenate([(trn.max_x.values >= k).astype(int) for k in K_TRAIN])
    mono = [0] * len(COLS) + [-1]
    models = []
    for sd in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=600,
                               colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                               monotone_constraints=mono, random_state=sd, verbose=-1, n_jobs=4)
        models.append(m.fit(Xs, ys))
    return models


def predict_joint(models, df, ks):
    X = df[COLS].astype(float).values
    out = np.zeros((len(df), len(ks)))
    for j, k in enumerate(ks):
        Xk = np.column_stack([X, np.full(len(X), np.log(k))])
        out[:, j] = np.mean([m.predict_proba(Xk)[:, 1] for m in models], axis=0)
    return np.minimum.accumulate(out, axis=1)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


rows = []
for day in sorted(d.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val = d[d.day == day]
    trn = d[d.mt <= start - GAP]
    # calibration: model on the earlier part of trn, scored on its last 5 days
    tdays = sorted(trn.day.unique())
    late = trn[trn.day >= tdays[-5]]
    early = trn[trn.mt <= pd.Timestamp(tdays[-5]).timestamp() - GAP]
    pl = predict_joint(fit_joint(early), late, K_DEC)
    yl = np.column_stack([(late.max_x.values >= k).astype(int) for k in K_DEC])
    cal = LogisticRegression(C=1e6).fit(logit(pl).reshape(-1, 1), yl.reshape(-1))
    # final model on all of trn
    praw = predict_joint(fit_joint(trn), val, K_DEC)
    pcal = cal.predict_proba(logit(praw).reshape(-1, 1))[:, 1].reshape(praw.shape)
    pcal = np.minimum.accumulate(pcal, axis=1)
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    H = np.array([held[trn.max_x.values < k].mean() for k in K_DEC])
    o = pd.DataFrame({'day': day, 'idx': val.index})
    for j, k in enumerate(K_DEC):
        o[f'raw{k}'] = praw[:, j]
        o[f'p{k}'] = pcal[:, j]
        o[f'H{k}'] = H[j]
    o['cal_a'], o['cal_b'] = cal.coef_[0, 0], cal.intercept_[0]
    rows.append(o)
    print(day, f'calibration slope {cal.coef_[0,0]:.2f} intercept {cal.intercept_[0]:+.2f}', flush=True)
J = pd.concat(rows).set_index('idx')
J.to_parquet('cache/oof_joint.parquet')


def evaluate(name, P, H, levels, idx, days):
    lv = np.array(levels, float)
    ev = P * (lv - 1 - COST) + (1 - P) * H
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    m_, f_ = mx[idx], fx[idx]
    pnl = np.where(tp <= 0, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    buy = tp > 0
    dp = pd.Series(pnl).groupby(days).sum()
    pred_ev = ev[np.arange(len(tp)), best][buy].mean()
    print(f'\n== {name} ==  trades {buy.sum()}  pnl {pnl.sum():+.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'pred EV/trade {pred_ev:+.3f}  real pnl/trade {pnl[buy].mean():+.3f}  gap {pred_ev - pnl[buy].mean():+.3f}')
    print(f'  {"tp":>3}{"n":>5}{"pred P":>8}{"real":>7}{"ratio":>7}{"real pnl/tr":>12}')
    for j, k in enumerate(levels):
        s = tp == k
        if s.sum() == 0:
            continue
        pp, rr = P[s, j].mean(), (m_[s] >= k).mean()
        print(f'  {k:>3}{s.sum():5d}{pp:8.3f}{rr:7.3f}{rr / pp:7.2f}{pnl[s].mean():12.3f}')


B = pd.read_parquet('cache/oofB.parquet')
assert (B.index.values == J.index.values).all()
idx, days = J.index.values, J.day.values
LB = [3, 4, 5, 7, 10]
PB = B[[f'p{k}' for k in LB]].values
HB = np.column_stack([B[f'ev{k}'].values - PB[:, i] * (k - 1 - COST) for i, k in enumerate(LB)]) / (1 - PB)
evaluate('(i) v1: independent levels 3,4,5,7,10', PB, HB, LB, idx, days)
evaluate('(ii) v1 restricted to 3,4,5,7', PB[:, :4], HB[:, :4], LB[:4], idx, days)
HJ = J[[f'H{k}' for k in K_DEC]].values
evaluate('(iii) joint monotone + Platt calibration', J[[f'p{k}' for k in K_DEC]].values, HJ, K_DEC, idx, days)
evaluate('diagnostic only: joint monotone, no calibration', J[[f'raw{k}' for k in K_DEC]].values, HJ, K_DEC, idx, days)
