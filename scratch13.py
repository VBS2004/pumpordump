"""Idea A (research.md 4ab): v4.1 vs v4.1 + richer wallet stats."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import solution as S

COST, MARGIN, NF, GAP = 0.3, 0.2, 14, 7200
LEVELS = S.LEVELS
NEW = ['w_rep_max', 'w_rep_top3', 'w_elite_n', 'w_known_share', 'w_rep5_mean']


def history_rich(P, labels):
    H = P.merge(labels[['mint', 'mt', 'max_x']], on='mint')
    H = H.assign(r=(H.mt + 3600).astype(float), y=(H.max_x >= 3).astype(float), y5=(H.max_x >= 5).astype(float))
    H = H.sort_values(['r'], kind='stable')
    H['cum_n'] = H.groupby('w').cumcount() + 1
    H['cum_y'] = H.groupby('w').y.cumsum()
    H['cum_y5'] = H.groupby('w').y5.cumsum()
    return H[['w', 'r', 'cum_n', 'cum_y', 'cum_y5']]


def outcome_rich(P, H, tokens, at_time=None, a=5.0):
    q = P[P.mint.isin(tokens.mint)].merge(tokens[['mint', 'mt']], on='mint')
    q['t'] = (q.mt if at_time is None else pd.Series(at_time, index=q.index)).astype(float)
    q = pd.merge_asof(q.sort_values('t'), H.sort_values('r'), left_on='t', right_on='r', by='w', allow_exact_matches=True)
    n, y, y5 = q.cum_n.fillna(0), q.cum_y.fillna(0), q.cum_y5.fillna(0)
    q['rep'] = (y + a * 0.14) / (n + a)
    q['rep5'] = (y5 + a * 0.06) / (n + a)
    q['elite'] = ((n >= 5) & (q.rep >= 0.25)).astype(float)
    q['known'] = (n >= 1).astype(float)
    g = q.groupby('mint')
    top3 = q.sort_values('rep', ascending=False, kind='stable').groupby('mint').head(3)
    return pd.DataFrame({'w_rep_max': g.rep.max(), 'w_rep_top3': top3.groupby('mint').rep.mean(),
                         'w_elite_n': g.elite.sum(), 'w_known_share': g.known.mean(),
                         'w_rep5_mean': (q.bsol * q.rep5).groupby(q.mint).sum() / g.bsol.sum()})


train, test, cre = S.load()
feat = S.build_features(pd.concat([train[['mint', 'mt', 'day']], test[['mint', 'mt', 'day']]]), cre.set_index('mint').creator)
TR = S.prep(train, cre, feat)
P = S.wallet_participation(lo=TR.day.min())
lf = S.wallet_label_free(P, TR.set_index('mint').day)
H = S.wallet_history(P, TR[['mint', 'mt', 'max_x']])
roll = S.wallet_outcome(P, H, TR[['mint', 'mt']])
for c in S.W_COLS:
    TR[c] = TR.mint.map((lf if c in lf.columns else roll)[c]).values
HR = history_rich(P, TR[['mint', 'mt', 'max_x']])
rich = outcome_rich(P, HR, TR[['mint', 'mt']])
for c in NEW:
    TR[c] = TR.mint.map(rich[c]).values
BASE = S.feature_columns(TR)
print(f'window {TR.day.min()}..{TR.day.max()}, base {len(BASE)} features + {len(NEW)} new')
print(TR[NEW].describe().T[['mean', '50%', 'max']].round(3).to_string())

rows = []
for day in sorted(TR.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = TR[TR.day == day].copy(), TR[TR.mt <= start - GAP]
    fx = S.wallet_outcome(P, H, val[['mint', 'mt']], at_time=start - 3600)
    for c in ('w_rep_mean', 'w_smart_share', 'w_cold_share'):
        val[c] = val.mint.map(fx[c]).values
    rx = outcome_rich(P, HR, val[['mint', 'mt']], at_time=start - 3600)
    for c in NEW:
        val[c] = val.mint.map(rx[c]).values
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    for k in LEVELS:
        o[f'H{k}'] = held[trn.max_x.values < k].mean()
        o[f'b{k}'] = S.fit_level(trn, val, BASE, k)
        o[f'n{k}'] = S.fit_level(trn, val, BASE + NEW, k)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_richwallet.parquet')
days, m_, f_ = R.day.values, R.max_x.values, R.final_x.values

ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((m_[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud])
       for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (m_ >= k).astype(int)
    print(f'  tp {k}: v4.1 {roc_auc_score(y, R[f"b{k}"]):.4f}  +rich {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain over levels: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days with gain: {(diff > 0).sum()}/14')
Hk = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
for t, name in (('b', 'v4.1'), ('n', 'v4.1 + rich wallet')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev, pp = ev[np.arange(len(tp)), best], Pm[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<20} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}')
