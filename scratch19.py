"""4aq (research.md): no-calendar v6 vs no-calendar v6 + curve-buyer wallet features (combined records). Derived from scratch17.py."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

COST, MARGIN, NF, GAP, LEVELS = 0.3, 0.2, 14, 7200, S.LEVELS
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
NEW = ['cw_rep_mean', 'cw_smart_share', 'cw_cold_share']
DROP = ['dow', 'hour']
PLACEBO = 'placebo' in sys.argv     # cw_ features from records built on labels shuffled across tokens; v6 features real


def curve_participation(lo, hi):
    """Per (token, wallet): SOL bought in successful curve buys before migration. Window days only."""
    parts = []
    for day in S.pool_tape_days():
        if day < lo or day > hi:
            continue
        c = pd.read_parquet(S.tape(day, 'pumpfun_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'sol', 'failed', 'ts_rel'])
        c = c[(c.failed == 0) & (c.direction == 'buy') & (c.ts_rel <= 0)]
        g = c.groupby(['mint', 'signing_wallet']).sol.sum().reset_index()
        g.columns = ['mint', 'w', 'bsol']
        g['day'] = day
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def rename_outcome(df, prefix):
    return df.rename(columns={'w_rep_mean': f'{prefix}rep_mean', 'w_smart_share': f'{prefix}smart_share', 'w_cold_share': f'{prefix}cold_share'})


train, test, cre = S.load()
feat = S.build_features(pd.concat([train[['mint', 'mt', 'day']], test[['mint', 'mt', 'day']]]), cre.set_index('mint').creator)
TR = S.prep(train, cre, feat)
lo, hi = TR.day.min(), TR.day.max()
P = S.wallet_participation(lo=lo, hi=hi)
C = curve_participation(lo, hi)
# one integer id per wallet across both tables (memory)
codes, uniq = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))
P['w'], C['w'] = codes[:len(P)].astype(np.int32), codes[len(P):].astype(np.int32)
U = pd.concat([P[['mint', 'w']], C[['mint', 'w']]]).drop_duplicates(ignore_index=True)
print(f'window {lo}..{hi} | pool pairs {len(P):,} | curve pairs {len(C):,} | combined {len(U):,} | wallets {len(uniq):,}', flush=True)

labels = TR[['mint', 'mt', 'max_x']]
lf = S.wallet_label_free(P, TR.set_index('mint').day)
Hp = S.wallet_history(P, labels)            # v6: pool-only record
Hu = S.wallet_history(U, labels)            # candidate: combined record
Hc = Hu if not PLACEBO else S.wallet_history(U, labels.assign(max_x=np.random.default_rng(1).permutation(labels.max_x.values)))
for c in lf.columns:
    TR[c] = TR.mint.map(lf[c]).values
roll_p = S.wallet_outcome(P, Hp, TR[['mint', 'mt']])
roll_u = S.wallet_outcome(P, Hu, TR[['mint', 'mt']])
roll_c = rename_outcome(S.wallet_outcome(C, Hc, TR[['mint', 'mt']]), 'cw_')
for c in OUTC:
    TR[c] = TR.mint.map(roll_p[c]).values
    TR['u_' + c] = TR.mint.map(roll_u[c]).values
for c in NEW:
    TR[c] = TR.mint.map(roll_c[c]).values

# leak self-check: features of tokens before a cut-off must not change when later labels are removed
cut = TR.mt.quantile(0.6)
early = TR[TR.mt <= cut][['mint', 'mt']]
chk = rename_outcome(S.wallet_outcome(C, S.wallet_history(U, labels[labels.mt <= cut]), early), 'cw_')
a, b = chk.loc[early.mint, NEW].values, TR.set_index('mint').loc[early.mint, NEW].values
print('leak self-check (identical after removing later labels):', np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9)), flush=True)

BASE = [c for c in S.feature_columns(TR) if c not in DROP]
CACHED = pd.read_parquet('cache/oof_nocalendar.parquet')
CAND = BASE + NEW if PLACEBO else [('u_' + c if c in OUTC else c) for c in BASE] + NEW
print('PLACEBO run' if PLACEBO else 'main run', flush=True)
print(f'base {len(BASE)} features, candidate {len(CAND)}')
print(TR[NEW + ['u_' + c for c in OUTC] + OUTC].describe().T[['mean', '50%', 'max']].round(3).to_string(), flush=True)

rows = []
for day in sorted(TR.day.unique())[-NF:]:
    start = pd.Timestamp(day).timestamp()
    val, trn = TR[TR.day == day].copy(), TR[TR.mt <= start - GAP]
    t0 = start - 3600
    fp = S.wallet_outcome(P, Hp, val[['mint', 'mt']], at_time=t0)
    fu = S.wallet_outcome(P, Hu, val[['mint', 'mt']], at_time=t0)
    fc = rename_outcome(S.wallet_outcome(C, Hc, val[['mint', 'mt']], at_time=t0), 'cw_')
    for c in OUTC:
        val[c] = val.mint.map(fp[c]).values
        val['u_' + c] = val.mint.map(fu[c]).values
    for c in NEW:
        val[c] = val.mint.map(fc[c]).values
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    b = CACHED[CACHED.day == day].set_index('mint').loc[val.mint]
    if day == sorted(TR.day.unique())[-NF]:
        print('cached no-calendar arm reproduced on first fold:', np.allclose(S.fit_level(trn, val, BASE, 3), b.n3.values), flush=True)
    for k in LEVELS:
        o[f'b{k}'], o[f'bH{k}'] = b[f'n{k}'].values, b[f'nH{k}'].values
        o[f'n{k}'] = S.fit_level(trn, val, CAND, k)
        if not PLACEBO:
            o[f'nH{k}'] = S.fit_miss(trn, val, CAND, k)
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_v7cand.parquet')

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
    print(f'  tp {k}: no-cal {roc_auc_score(y, R[f"b{k}"]):.4f}  +curve wallet {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain over levels: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'
      f'  days with gain: {(diff > 0).sum()}/{len(ud)}')
if PLACEBO:
    sys.exit()
lv = np.array(LEVELS, float)
for t, name in (('b', 'no-cal'), ('n', 'no-cal + curve wallet')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    Hk = R[[f'{t}H{k}' for k in LEVELS]].values
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    tp = S.decide(ev)
    buy = tp > 0
    best = ev.argmax(1)
    pnl = S.pnl(tp, m_, f_)
    pev, pp = ev[np.arange(len(tp)), best], Pm[np.arange(len(tp)), best]
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<20} trades {buy.sum():4d}  pnl {pnl.sum():+7.1f}  days>0 {int((dp > 0).sum())}/{len(ud)}  '
          f'gap {pev[buy].mean() - pnl[buy].mean():.3f}  ratio {(m_[buy] >= tp[buy]).mean() / pp[buy].mean():.2f}')
    print('   per day:', ' '.join(f'{v:+.2f}' for v in dp.values))
