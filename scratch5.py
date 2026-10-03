"""Creator-history features under the one-hour resolution rule, fold-aware.
Training rows: history = earlier training tokens with mt_j <= mt_i - 3600.
Validation rows: history = training tokens only (that is all a real test day can see).
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import scratch3 as s3

K, COST = s3.K, s3.COST
d = s3.d
cr = pd.read_csv('data/pumpfun_token_creation.csv', usecols=['mint', 'creator', 'created_ts']).drop_duplicates('mint')
d = d.merge(cr[['mint', 'creator']], on='mint', how='left')

# all launches (migrated or not) strictly before this token's creation: known at launch time, no outcomes used
cr = cr.sort_values('created_ts', kind='stable')
cr['cr_n_launch'] = cr.groupby('creator').cumcount()
cr['cr_dt_last'] = cr.created_ts - cr.groupby('creator').created_ts.shift()
d = d.merge(cr[['mint', 'cr_n_launch', 'cr_dt_last']], on='mint', how='left')
d = d.sort_values('mt', kind='stable').reset_index(drop=True)
s3.d = d
mx_all, fx_all = d.max_x.values, d.final_x.values
d['_h3'] = (mx_all >= 3).astype(float); d['_h5'] = (mx_all >= 5).astype(float)
d['_lmx'] = np.log(np.clip(mx_all, 0.01, None)); d['_fin'] = np.clip(fx_all, 0, 3)

REP = ['cr_n_res', 'cr_hit3', 'cr_hit5', 'cr_lmx', 'cr_fin', 'cr_last_lmx']
def rep_feats(target, hist, lag=3600):
    m = target[['mint', 'creator', 'mt']].merge(hist[['mint', 'creator', 'mt', '_h3', '_h5', '_lmx', '_fin']],
                                                 on='creator', suffixes=('', '_h'))
    m = m[(m.mt_h <= m.mt - lag) & (m.mint != m.mint_h)].sort_values('mt_h')
    g = m.groupby('mint')
    out = pd.DataFrame({'cr_n_res': g.size(), 'cr_hit3': g._h3.mean(), 'cr_hit5': g._h5.mean(),
                        'cr_lmx': g._lmx.mean(), 'cr_fin': g._fin.mean(), 'cr_last_lmx': g._lmx.last()})
    return target[['mint']].merge(out, left_on='mint', right_index=True, how='left').drop(columns='mint').set_index(target.index)

def with_rep(trn, val):
    t = pd.concat([trn, rep_feats(trn, trn)], axis=1)
    v = pd.concat([val, rep_feats(val, trn)], axis=1)
    t['cr_n_res'] = t.cr_n_res.fillna(0); v['cr_n_res'] = v.cr_n_res.fillna(0)
    return t, v

def run(cols, label, use_rep):
    held = np.maximum(d.final_x.values - 1 - COST, -1.0); win = K - 1 - COST
    y_all = (d.max_x.values >= K).astype(int); pnl_if_buy = np.where(d.max_x.values >= K, win, held)
    parts, aucs = [], []
    for day in sorted(d.day.unique())[-s3.NFOLDS:]:
        start = pd.Timestamp(day).timestamp(); val = d[d.day == day]; trn = d[d.mt <= start - s3.GAP]
        if use_rep: trn, val = with_rep(trn, val)
        h = held[trn.index][trn.max_x.values < K].mean()
        p = s3.fit_predict(trn, val, cols)
        aucs.append(roc_auc_score(y_all[val.index], p))
        parts.append(pd.DataFrame({'day': day, 'idx': val.index, 'p': p, 'pstar': -h / (win - h)}))
    o = pd.concat(parts).set_index('idx'); o['pnl'] = pnl_if_buy[o.index]; o['hit'] = y_all[o.index]
    base = o.hit.mean()
    r = {'set': label, 'nfeat': len(cols), 'auc_pooled': roc_auc_score(o.hit, o.p), 'auc_fold': np.mean(aucs)}
    for q in (2, 5, 10):
        top = o[o.p >= o.p.quantile(1 - q / 100)]; r[f'top{q}%_lift'] = top.hit.mean() / base
    buy = o[o.p > o.pstar]; r.update(ev_trades=len(buy), ev_hit=buy.hit.mean(), be_hit=o.pstar.mean(), ev_pnl=buy.pnl.sum())
    return r, o

if __name__ == '__main__':
    ALL = sum(s3.GROUPS.values(), [])
    # use the 'small' (7 leaves) setting: same AUC as larger, buys more carefully
    def fp(trn, val, cols):
        y = (trn.max_x.values >= K).astype(int); p = 0
        for sd in range(s3.SEEDS):
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150, colsample_bytree=0.6,
                                   reg_lambda=5.0, subsample=0.8, subsample_freq=1, random_state=sd, verbose=-1, n_jobs=4)
            p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
        return p / s3.SEEDS
    s3.fit_predict = fp
    rows = []
    for label, cols, rep in (('all', ALL, False), ('all + creator history', ALL + REP + ['cr_n_launch', 'cr_dt_last'], True),
                             ('all + launch counts only', ALL + ['cr_n_launch', 'cr_dt_last'], False)):
        r, o = run(cols, label, rep); rows.append(r)
        o.to_parquet(f'cache/oof5_{label.replace(" ", "_").replace("+", "p")}_k{K:g}.parquet')
    pd.set_option('display.width', 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
