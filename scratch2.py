"""EV > 0 buying rule at tp = K, starter's six features, expanding walk-forward."""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb

DATA, COST = 'data', 0.3
K = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
NFOLDS, GAP, SEEDS = 14, 7200, 3
os.makedirs('cache', exist_ok=True)

tr = pd.read_csv(f'{DATA}/train.csv')
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv',
                  usecols=['mint', 'created_ts', 'dev_balance', 'bundled_buys']).drop_duplicates('mint')
tr['day'] = pd.to_datetime(tr.mt, unit='s').dt.strftime('%Y-%m-%d')

FEAT = 'cache/feat_v0.parquet'
_te = pd.read_csv(f'{DATA}/test.csv', usecols=['mint', 'mt'])
_need = set(tr.mint) | set(_te.mint)
if not os.path.exists(FEAT) or not _need <= set(pd.read_parquet(FEAT).mint):
    parts = []
    for day in sorted(set(tr.day) | set(pd.to_datetime(_te.mt, unit='s').dt.strftime('%Y-%m-%d'))):
        c = pd.read_parquet(f'{DATA}/day_{day}_pumpfun_all_swaps.parquet', columns=['mint', 'failed'])
        a = pd.read_parquet(f'{DATA}/day_{day}_pumpswap_all_swaps.parquet', columns=['mint'])
        parts.append(pd.DataFrame({'n_curve': c[c.failed == 0].groupby('mint').size(),
                                   'n_failed': c[c.failed != 0].groupby('mint').size(),
                                   'n_pool': a.groupby('mint').size()}))
    pd.concat(parts).fillna(0).rename_axis('mint').reset_index().to_parquet(FEAT)
cnt = pd.read_parquet(FEAT)

d = tr.merge(cre, on='mint', how='left').merge(cnt, on='mint', how='left')
d['age_s'] = d.mt - d.created_ts
d = d.sort_values('mt', kind='stable').reset_index(drop=True)
FE = ['n_curve', 'n_failed', 'n_pool', 'age_s', 'dev_balance', 'bundled_buys']

mx, fx = d.max_x.values, d.final_x.values
held = np.maximum(fx - 1 - COST, -1.0)
win = K - 1 - COST
pnl = np.where(mx >= K, win, held)          # pnl if we buy this token at tp = K


def fit_predict(trn, val):
    y = (trn.max_x.values >= K).astype(int)
    p = 0
    for s in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               random_state=s, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[FE].astype(float), y).predict_proba(val[FE].astype(float))[:, 1]
    return p / SEEDS


rows = []
for day in sorted(d.day.unique())[-NFOLDS:]:
    start = pd.Timestamp(day).timestamp()
    val = d[d.day == day]
    trn = d[d.mt <= start - GAP]
    h = held[trn.index][trn.max_x.values < K].mean()          # E[held outcome | miss], training only
    p = fit_predict(trn, val)
    rows.append(pd.DataFrame({'day': day, 'idx': val.index, 'p': p, 'H': h,
                              'p_star': -h / (win - h)}))
oof = pd.concat(rows).set_index('idx')
oof['pnl'] = pnl[oof.index]
oof['hit'] = (mx[oof.index] >= K).astype(int)
oof['ev'] = oof.p * win + (1 - oof.p) * oof.H
oof.to_parquet(f'cache/oof_v0_k{K:g}.parquet')

print(f'folds={NFOLDS}  OOF tokens={len(oof)}  base hit rate={oof.hit.mean():.3%}')
print(f'H (avg held outcome on misses) per fold: {oof.groupby("day").H.first().round(3).min()} .. '
      f'{oof.groupby("day").H.first().round(3).max()}   break-even P: '
      f'{oof.groupby("day").p_star.first().min():.3f} .. {oof.groupby("day").p_star.first().max():.3f}')

print('\n== Reliability: predicted P vs what happened (all folds pooled) ==')
edges = [0, .05, .10, .15, .20, .25, .30, .40, .50, 1.0] if K <= 3 else [0, .02, .04, .06, .08, .10, .14, .18, .25, 1.0]
oof['bin'] = pd.cut(oof.p, edges, include_lowest=True)
g = oof.groupby('bin', observed=True).agg(n=('p', 'size'), mean_p=('p', 'mean'), hit=('hit', 'mean'),
                                          pnl_per_token=('pnl', 'mean'), pnl=('pnl', 'sum'))
print(g.round(3).to_string())

print('\n== EV > 0 rule (buy if EV_hat > 0, i.e. p > p_star), per day ==')
oof['buy'] = oof.ev > 0
pd_ = oof.groupby('day').apply(lambda x: pd.Series({'tokens': len(x), 'taken': int(x.buy.sum()),
                                                    'hits': int(x.hit[x.buy].sum()),
                                                    'pnl': x.pnl[x.buy].sum()}), include_groups=False)
print(pd_.round(2).to_string())
t = oof[oof.buy]
print(f'total pnl {t.pnl.sum():+.2f}  trades {len(t)}  hit rate {t.hit.mean():.1%} (break-even ~{oof.p_star.mean():.1%})  '
      f'positive days {int((pd_.pnl > 0).sum())}/{int((pd_.taken > 0).sum())} days with trades')
print(f'mean predicted p on bought tokens {t.p.mean():.3f}  vs realized hit {t.hit.mean():.3f}')

print('\n== Sweep: buy if p >= cut-off (theory cut-off is the p_star above) ==')
print(f'{"cut":>5} {"trades":>7} {"per day":>8} {"hit%":>6} {"pnl":>8} {"pnl/trade":>10} {"pos days":>9}')
for c in ((.20, .25, .30, .33, .36, .40, .45, .50, .60) if K <= 3 else (.06, .08, .10, .12, .15, .18, .22, .27, .35)):
    s = oof[oof.p >= c]
    if len(s) == 0:
        continue
    dp = s.groupby('day').pnl.sum()
    print(f'{c:5.2f} {len(s):7d} {len(s)/NFOLDS:8.1f} {s.hit.mean()*100:6.1f} {s.pnl.sum():8.1f} '
          f'{s.pnl.mean():10.3f} {int((dp>0).sum()):>4}/{len(dp):<4}')
