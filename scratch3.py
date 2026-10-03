"""Feature-group ablation under the same walk-forward as scratch2.
usage: python scratch3.py K [group,group,...]   groups: base pool curve cross launch
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import feats

DATA, COST = 'data', 0.3
K = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
NFOLDS, GAP, SEEDS = 14, 7200, 3
win = K - 1 - COST

tr = pd.read_csv(f'{DATA}/train.csv')
cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv',
                  usecols=['mint', 'created_ts', 'dev_balance', 'bundled_buys', 'bundle_size', 'bundled_buys_count']
                  ).drop_duplicates('mint')
cnt = pd.read_parquet('cache/feat_v0.parquet')
F = feats.build()
d = tr.merge(cre, on='mint', how='left').merge(cnt, on='mint', how='left').merge(F, on='mint', how='left')
d['day'] = pd.to_datetime(d.mt, unit='s').dt.strftime('%Y-%m-%d')
d['age_s'] = d.mt - d.created_ts
d['hour'] = pd.to_datetime(d.mt, unit='s').dt.hour
d['dow'] = pd.to_datetime(d.mt, unit='s').dt.dayofweek
d = d.sort_values('mt', kind='stable').reset_index(drop=True)

GROUPS = {
    'base': ['n_curve', 'n_failed', 'n_pool', 'age_s', 'dev_balance', 'bundled_buys'],
    'pool': [c for c in F.columns if c.startswith('p_')],
    'curve': [c for c in F.columns if c.startswith('c_')],
    'cross': [c for c in F.columns if c.startswith('x_')],
    'launch': ['bundle_size', 'bundled_buys_count', 'hour', 'dow'],
}

mx, fx = d.max_x.values, d.final_x.values
held = np.maximum(fx - 1 - COST, -1.0)
pnl_if_buy = np.where(mx >= K, win, held)
y_all = (mx >= K).astype(int)


def fit_predict(trn, val, cols):
    y = (trn.max_x.values >= K).astype(int)
    p = 0
    for s in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=80,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                               random_state=s, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    return p / SEEDS


def run(cols, label, verbose=False):
    days = sorted(d.day.unique())[-NFOLDS:]
    parts, aucs = [], []
    for day in days:
        start = pd.Timestamp(day).timestamp()
        val = d[d.day == day]
        trn = d[d.mt <= start - GAP]
        h = held[trn.index][trn.max_x.values < K].mean()
        p = fit_predict(trn, val, cols)
        aucs.append(roc_auc_score(y_all[val.index], p))
        parts.append(pd.DataFrame({'day': day, 'idx': val.index, 'p': p, 'pstar': -h / (win - h)}))
    o = pd.concat(parts).set_index('idx')
    o['pnl'] = pnl_if_buy[o.index]
    o['hit'] = y_all[o.index]
    base = o.hit.mean()
    out = {'set': label, 'nfeat': len(cols), 'auc_pooled': roc_auc_score(o.hit, o.p), 'auc_fold': np.mean(aucs)}
    for q in (2, 5, 10):
        top = o[o.p >= o.p.quantile(1 - q / 100)]
        out[f'top{q}%_hit'] = top.hit.mean()
        out[f'top{q}%_lift'] = top.hit.mean() / base
    buy = o[o.p > o.pstar]
    out['ev_trades'] = len(buy)
    out['ev_hit'] = buy.hit.mean() if len(buy) else np.nan
    out['ev_pnl'] = buy.pnl.sum()
    out['be_hit'] = o.pstar.mean()
    return out, o


if __name__ == '__main__':
    sel = sys.argv[2].split(',') if len(sys.argv) > 2 else None
    print(f'K={K:g}  tokens={len(d)}  break-even P about {-(-0.8)/(win+0.8):.3f}')
    # one feature at a time, over all 30 days (descriptive only, no model)
    uni = []
    for c in sum(GROUPS.values(), []):
        x = d[c].astype(float)
        ok = x.notna()
        if ok.sum() > 500 and x[ok].nunique() > 1:
            uni.append((c, roc_auc_score(y_all[ok], x[ok])))
    uni = pd.DataFrame(uni, columns=['feature', 'auc']).assign(dist=lambda t: (t.auc - 0.5).abs())
    uni = uni.sort_values('dist', ascending=False)
    print('\n== single feature, AUC for max_x >= K (0.5 = nothing; below 0.5 means higher value, fewer hits) ==')
    print(uni.head(18).round(3).drop(columns='dist').to_string(index=False))

    base_cols = GROUPS['base']
    configs = [('base (6 counts)', base_cols)]
    for g in ('pool', 'curve', 'cross', 'launch'):
        configs.append((f'base + {g}', base_cols + GROUPS[g]))
    configs.append(('all', sum(GROUPS.values(), [])))
    if sel:
        configs = [('custom ' + ','.join(sel), sum((GROUPS[g] for g in sel), []))]
    rows = []
    for label, cols in configs:
        r, o = run(cols, label)
        rows.append(r)
        o.to_parquet(f'cache/oof_{label.replace(" ", "_").replace("+", "p").replace("(", "").replace(")", "")}_k{K:g}.parquet')
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    print('\n== walk-forward, 14 folds ==')
    print(R.round(3).to_string(index=False))
