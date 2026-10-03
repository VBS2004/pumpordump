"""Idea B (research.md 4ad): v4.1 vs 50/50 LightGBM + ExtraTrees ensemble, same features and folds."""
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
import solution as S

COST, MARGIN, NF, GAP = 0.3, 0.2, 14, 7200
LEVELS = S.LEVELS


def slog(X):
    X = np.asarray(X, float)
    return np.nan_to_num(np.sign(X) * np.log1p(np.abs(X)), nan=-50.0, posinf=50.0, neginf=-50.0)


def fit_et(trn, val, cols, k):
    m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    return m.fit(slog(trn[cols]), (trn.max_x.values >= k).astype(int)).predict_proba(slog(val[cols]))[:, 1]


train, test, cre = S.load()
feat = S.build_features(pd.concat([train[['mint', 'mt', 'day']], test[['mint', 'mt', 'day']]]), cre.set_index('mint').creator)
TR = S.prep(train, cre, feat)
P = S.wallet_participation(lo=TR.day.min())
lf = S.wallet_label_free(P, TR.set_index('mint').day)
H = S.wallet_history(P, TR[['mint', 'mt', 'max_x']])
roll = S.wallet_outcome(P, H, TR[['mint', 'mt']])
for c in S.W_COLS:
    TR[c] = TR.mint.map((lf if c in lf.columns else roll)[c]).values
COLS = S.feature_columns(TR)

rows = []
for day in sorted(TR.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = TR[TR.day == day].copy(), TR[TR.mt <= start - GAP]
    fx = S.wallet_outcome(P, H, val[['mint', 'mt']], at_time=start - 3600)
    for c in ('w_rep_mean', 'w_smart_share', 'w_cold_share'):
        val[c] = val.mint.map(fx[c]).values
    held = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    for k in LEVELS:
        o[f'H{k}'] = held[trn.max_x.values < k].mean()
        o[f'b{k}'] = S.fit_level(trn, val, COLS, k)
        o[f'x{k}'] = fit_et(trn, val, COLS, k)
        o[f'e{k}'] = 0.5 * o[f'b{k}'] + 0.5 * o[f'x{k}']
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_ensemble.parquet')
days, m_, f_ = R.day.values, R.max_x.values, R.final_x.values

ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((m_[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud])
       for t in 'bxe'}
diff = (auc['e'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (m_ >= k).astype(int)
    print(f'  tp {k}: LightGBM {roc_auc_score(y, R[f"b{k}"]):.4f}  ExtraTrees {roc_auc_score(y, R[f"x{k}"]):.4f}  ensemble {roc_auc_score(y, R[f"e{k}"]):.4f}')
print(f'ensemble vs v4.1, mean per-day AUC gain: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days with gain: {(diff > 0).sum()}/14')
Hk = R[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
for t, name in (('b', 'v4.1 (LightGBM)'), ('x', 'ExtraTrees only (ref)'), ('e', 'ensemble 50/50')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    pev, pp = ev[np.arange(len(tp)), best], Pm[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<24} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}')
