"""Ideas C and D (research.md 4ag.2-3) on top of v5: per-token miss model, direct payoff regression."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import spearmanr
import solution as S

COST, MARGIN, NF, GAP, LEVELS = 0.3, 0.2, 14, 7200, S.LEVELS


def reg(trn_X, y, val_X, objective):
    p = np.mean([lgb.LGBMRegressor(objective=objective, n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150,
                                   colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=s,
                                   verbose=-1, n_jobs=4).fit(trn_X.astype(float), y).predict(val_X.astype(float)) for s in range(3)], axis=0)
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    return 0.5 * p + 0.5 * et.fit(S.slog(trn_X), y).predict(S.slog(val_X))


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
E = pd.read_parquet('cache/oof_ensemble.parquet').set_index('mint')

rows = []
for day in sorted(TR.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = TR[TR.day == day].copy(), TR[TR.mt <= start - GAP]
    fx = S.wallet_outcome(P, H, val[['mint', 'mt']], at_time=start - 3600)
    for c in ('w_rep_mean', 'w_smart_share', 'w_cold_share'):
        val[c] = val.mint.map(fx[c]).values
    held_tr = np.maximum(trn.final_x.values - 1 - COST, -1.0)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    for k in LEVELS:
        o[f'p{k}'] = E.loc[val.mint, f'e{k}'].values          # v5 P, unchanged
        o[f'H{k}'] = E.loc[val.mint, f'H{k}'].values          # v5 constant H
        miss = trn.max_x.values < k
        o[f'hc{k}'] = reg(trn[COLS][miss], held_tr[miss], val[COLS], 'huber')                       # idea C
        pay = np.where(trn.max_x.values >= k, k - 1 - COST, held_tr)
        o[f'd{k}'] = reg(trn[COLS], pay, val[COLS], 'regression')                                   # idea D
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_cd.parquet')
days, m_, f_ = R.day.values, R.max_x.values, R.final_x.values
held = np.maximum(f_ - 1 - COST, -1.0)
ud = sorted(set(days))
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(ud), len(ud)) for _ in range(2000)]
lv = np.array(LEVELS, float)


def interval(per_day):
    return np.percentile([per_day[i].mean() for i in idx], [5, 95])


# --- idea C signal: MAE on validation misses, model vs constant
gain = []
for dd in ud:
    s = days == dd
    g = []
    for k in LEVELS:
        mm = s & (m_ < k)
        g.append(np.abs(held[mm] - R[f'H{k}'].values[mm]).mean() - np.abs(held[mm] - R[f'hc{k}'].values[mm]).mean())
    gain.append(np.mean(g))
gain = np.array(gain)
lo, hi = interval(gain)
print(f'\nC: MAE improvement on misses (constant - model), mean per day {gain.mean():+.4f}  90% [{lo:+.4f}, {hi:+.4f}]  days better {(gain > 0).sum()}/14')
for k in LEVELS:
    mm = m_ < k
    print(f'   tp {k}: MAE constant {np.abs(held[mm] - R[f"H{k}"].values[mm]).mean():.4f}  model {np.abs(held[mm] - R[f"hc{k}"].values[mm]).mean():.4f}'
          f'  | corr(model, held) {np.corrcoef(R[f"hc{k}"].values[mm], held[mm])[0, 1]:.3f}')

# --- idea D signal: Spearman(EV_k, realized pnl at k), D vs v5
Pv = np.minimum.accumulate(R[[f'p{k}' for k in LEVELS]].values, axis=1)
EV5 = Pv * (lv - 1 - COST) + (1 - Pv) * R[[f'H{k}' for k in LEVELS]].values
EVC = Pv * (lv - 1 - COST) + (1 - Pv) * R[[f'hc{k}' for k in LEVELS]].values
EVD = R[[f'd{k}' for k in LEVELS]].values
real = np.column_stack([np.where(m_ >= k, k - 1 - COST, held) for k in LEVELS])
sd = []
for dd in ud:
    s = days == dd
    sd.append(np.mean([spearmanr(EVD[s, j], real[s, j])[0] - spearmanr(EV5[s, j], real[s, j])[0] for j in range(len(LEVELS))]))
sd = np.array(sd)
lo, hi = interval(sd)
print(f'D: Spearman(EV, realized pnl), D minus v5, mean per day {sd.mean():+.4f}  90% [{lo:+.4f}, {hi:+.4f}]  days better {(sd > 0).sum()}/14')
for j, k in enumerate(LEVELS):
    print(f'   tp {k}: v5 {spearmanr(EV5[:, j], real[:, j])[0]:.4f}  D {spearmanr(EVD[:, j], real[:, j])[0]:.4f}')

# --- decision layer
for name, ev in (('v5', EV5), ('C: v5 P + miss model', EVC), ('D: direct payoff', EVD)):
    best = ev.argmax(1)
    tp = np.where(ev.max(1) > MARGIN, lv[best], 0.0)
    buy = tp > 0
    pnl = np.where(~buy, 0.0, np.where(m_ >= tp, tp - 1 - COST, held))
    pev = ev[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<24} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/14  '
          f'pred EV/trade {pev[buy].mean():+.3f}  real/trade {pnl[buy].mean():+.3f}  gap {pev[buy].mean() - pnl[buy].mean():.3f}')
