"""4ao (research.md): v6 vs v6 without the calendar features dow and hour. v6 arm re-used from scratch17's cache."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

COST, MARGIN, NF, GAP, LEVELS = 0.3, 0.2, 14, 7200, S.LEVELS
DROP = ['dow', 'hour']
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']

train, test, cre = S.load()
feat = S.build_features(pd.concat([train[['mint', 'mt', 'day']], test[['mint', 'mt', 'day']]]), cre.set_index('mint').creator)
TR = S.prep(train, cre, feat)
lo, hi = TR.day.min(), TR.day.max()
P = S.wallet_participation(lo=lo, hi=hi)
labels = TR[['mint', 'mt', 'max_x']]
lf = S.wallet_label_free(P, TR.set_index('mint').day)
H = S.wallet_history(P, labels)
roll = S.wallet_outcome(P, H, TR[['mint', 'mt']])
for c in S.W_COLS:
    TR[c] = TR.mint.map((lf if c in lf.columns else roll)[c]).values
BASE = S.feature_columns(TR)
CAND = [c for c in BASE if c not in DROP]
print(f'base {len(BASE)} features, candidate {len(CAND)}', flush=True)

B = pd.read_parquet('cache/oof_curvewallet.parquet')
rows = []
for i, day in enumerate(sorted(TR.day.unique())[-NF:]):
    start = pd.Timestamp(day).timestamp()
    val, trn = TR[TR.day == day].copy(), TR[TR.mt <= start - GAP]
    fx = S.wallet_outcome(P, H, val[['mint', 'mt']], at_time=start - 3600)
    for c in OUTC:
        val[c] = val.mint.map(fx[c]).values
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    b = B[B.day == day].set_index('mint').loc[val.mint]
    if i == 0:   # the cached v6 arm must be reproducible
        fresh = S.fit_level(trn, val, BASE, 3)
        print('cached v6 reproduced on first fold:', np.allclose(fresh, b.b3.values), flush=True)
    for k in LEVELS:
        o[f'b{k}'], o[f'bH{k}'] = b[f'b{k}'].values, b[f'bH{k}'].values
        o[f'n{k}'] = S.fit_level(trn, val, CAND, k)
        o[f'nH{k}'] = S.fit_miss(trn, val, CAND, k)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_nocalendar.parquet')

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
    print(f'  tp {k}: v6 {roc_auc_score(y, R[f"b{k}"]):.4f}  no calendar {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC change over levels: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days better: {(diff > 0).sum()}/{len(ud)}')
lv = np.array(LEVELS, float)
for t, name in (('b', 'v6'), ('n', 'v6 no calendar')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    Hk = R[[f'{t}H{k}' for k in LEVELS]].values
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    tp = S.decide(ev)
    buy = tp > 0
    best = ev.argmax(1)
    pnl = S.pnl(tp, m_, f_)
    pev, pp = ev[np.arange(len(tp)), best], Pm[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    late = np.array([d >= '2026-09-28' for d in days])
    print(f'{name:<16} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/{len(ud)}  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}  '
          f'pnl 09-28..10-03 {pnl[late].sum():+.1f} ({buy[late].sum()} trades, hit {(m_[buy & late] >= tp[buy & late]).mean():.3f})')
    print('   per day:', ' '.join(f'{v:+.2f}' for v in dp.values))
