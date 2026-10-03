"""Strategy B: one reach-model per level, pick the level with the best expected profit per token (if > margin)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
sys.argv = [sys.argv[0], '3']
import scratch3 as s3

COST, LEVELS, NF, GAP, SEEDS = 0.3, [3, 4, 5, 7, 10], 14, 7200, 3
d = s3.d; ALL = sum(s3.GROUPS.values(), [])
mx, fx = d.max_x.values, d.final_x.values
held = np.maximum(fx - 1 - COST, -1.0)

def fit_p(trn, val, k):
    y = (trn.max_x.values >= k).astype(int); p = 0
    mcs = 150 if k <= 5 else 80
    for sd in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs, colsample_bytree=0.6,
                               reg_lambda=5.0, subsample=0.8, subsample_freq=1, random_state=sd, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[ALL].astype(float), y).predict_proba(val[ALL].astype(float))[:, 1]
    return p / SEEDS

rows = []
for day in sorted(d.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp(); val = d[d.day == day]; trn = d[d.mt <= start - GAP]
    P = np.column_stack([fit_p(trn, val, k) for k in LEVELS])
    P = np.minimum.accumulate(P, axis=1)                         # reaching more can't be likelier than reaching less
    H = np.array([held[trn.index][trn.max_x.values < k].mean() for k in LEVELS])
    EV = P * (np.array(LEVELS) - 1 - COST) + (1 - P) * H
    o = pd.DataFrame({'day': day, 'idx': val.index})
    for i, k in enumerate(LEVELS):
        o[f'p{k}'] = P[:, i]; o[f'ev{k}'] = EV[:, i]
    rows.append(o)
O = pd.concat(rows).set_index('idx'); O.to_parquet('cache/oofB.parquet')

def pnl_at(idx, tp):                                               # realized pnl for chosen tp (0 = skip)
    m, f = mx[idx], fx[idx]
    return np.where(tp <= 0, 0.0, np.where(m >= tp, tp - 1 - COST, np.maximum(f - 1 - COST, -1.0)))

print(f'folds={NF}  tokens={len(O)}  levels={LEVELS}\n')
print('== fixed level, EV>margin (strategy A at each level, same models) ==')
print(f'{"tp":>3} {"margin":>6} {"trades":>7} {"hit%":>6} {"pnl":>8} {"pnl/trade":>9}')
ev = O[[f'ev{k}' for k in LEVELS]].values
for i, k in enumerate(LEVELS):
    for mg in (0.0, 0.15):
        buy = ev[:, i] > mg; tp = np.where(buy, k, 0); s = pnl_at(O.index.values, tp)
        n = buy.sum()
        print(f'{k:>3} {mg:6.2f} {n:7d} {(mx[O.index.values][buy] >= k).mean()*100 if n else 0:6.1f} {s.sum():8.1f} {s.sum()/max(n,1):9.3f}')
print('\n== strategy B: choose the level with the best EV, if above the margin ==')
print(f'{"margin":>6} {"trades":>7} {"mean tp":>8} {"pnl":>8} {"pnl/trade":>9} {"pos days":>9}')
for mg in (0.0, 0.1, 0.2, 0.3):
    best = ev.argmax(axis=1); bev = ev.max(axis=1); lv = np.array(LEVELS)[best]
    buy = bev > mg; tp = np.where(buy, lv, 0); s = pnl_at(O.index.values, tp)
    dayp = pd.Series(s).groupby(O.day.values).sum()
    print(f'{mg:6.2f} {buy.sum():7d} {lv[buy].mean() if buy.any() else 0:8.2f} {s.sum():8.1f} {s.sum()/max(buy.sum(),1):9.3f} {int((dayp>0).sum()):>4}/{int((dayp!=0).sum()):<4}')
    if mg == 0.0:
        t = pd.DataFrame({'tp': lv[buy], 'pnl': s[buy], 'hit': (mx[O.index.values][buy] >= lv[buy]).astype(int)})
        print(t.groupby('tp').agg(trades=('pnl', 'size'), hit=('hit', 'mean'), pnl=('pnl', 'sum')).round(2).to_string())
