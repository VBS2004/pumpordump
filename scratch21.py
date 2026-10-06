"""4av (research.md): v7 vs v7-big (10 LightGBM seeds, 1000 ExtraTrees trees), two replicates each, bot-like folds 09-20..10-03."""
import glob, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LEVELS, COST = '2026-09-20', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
ARMS = {'v7': (3, 300), 'big': (10, 1000)}                         # LightGBM seeds, ExtraTrees trees
REPS = {'A': (0, 0, False), 'B': (100, 1, True)}                   # seed offset, ExtraTrees random_state, reverse columns


def fit_level(trn, val, cols, k, seeds, trees, off, rs):
    y = (trn.max_x.values >= k).astype(int)
    mcs = 150 if k <= 5 else 80
    p = 0
    for seed in range(off, off + seeds):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs,
                               colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                               random_state=seed, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    et = ExtraTreesClassifier(n_estimators=trees, min_samples_leaf=80, max_features=0.5, n_jobs=-1, random_state=rs)
    return 0.5 * p / seeds + 0.5 * et.fit(S.slog(trn[cols]), y).predict_proba(S.slog(val[cols]))[:, 1]


def fit_miss(trn, val, cols, k, seeds, trees, off, rs):
    miss = trn.max_x.values < k
    X, Xv = trn[cols][miss], val[cols]
    y = np.maximum(trn.final_x.values[miss] - 1 - COST, -1.0)
    p = np.mean([lgb.LGBMRegressor(objective='huber', n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150,
                                   colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=s,
                                   verbose=-1, n_jobs=4).fit(X.astype(float), y).predict(Xv.astype(float)) for s in range(off, off + seeds)], axis=0)
    et = ExtraTreesRegressor(n_estimators=trees, min_samples_leaf=80, max_features=0.5, n_jobs=-1, random_state=rs)
    return 0.5 * p + 0.5 * et.fit(S.slog(X), y).predict(S.slog(Xv))


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
COLS = S.feature_columns(A)
print(f'labels {lo_all}..{hi_all}, {len(COLS)} features', flush=True)

rows = []
for day in sorted(d for d in A.day.unique() if d >= FIRST):
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), lo_all)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    U = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = S.wallet_history(U, trn[['mint', 'mt', 'max_x']])
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        ou, oc = S.wallet_outcome(Pf, H, d[['mint', 'mt']], at_time=at), S.wallet_outcome(Cf, H, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    if day == FIRST:
        print('replicate A of v7 equals solution.fit_level:',
              np.allclose(fit_level(trn, val, COLS, 3, 3, 300, 0, 0), S.fit_level(trn, val, COLS, 3)), flush=True)
    for arm, (seeds, trees) in ARMS.items():
        for rep, (off, rs, rev) in REPS.items():
            cols = COLS[::-1] if rev else COLS
            Pk = np.column_stack([fit_level(trn, val, cols, k, seeds, trees, off, rs) for k in LEVELS])
            for i, k in enumerate(LEVELS):
                o[f'{arm}{rep}_p{k}'] = Pk[:, i]
            Pm = np.minimum.accumulate(Pk, axis=1)
            Hk = np.column_stack([fit_miss(trn, val, cols, k, seeds, trees, off, rs) for k in LEVELS])
            o[f'{arm}{rep}_tp'] = S.decide(Pm * (np.array(LEVELS) - 1 - COST) + (1 - Pm) * Hk)
            o[f'{arm}{rep}_pnl'] = S.pnl(o[f'{arm}{rep}_tp'].values, o.max_x.values, o.final_x.values)
    rows.append(o)
    print(day, ' | '.join(f"{a}{r} {int((o[f'{a}{r}_tp'] > 0).sum()):2d} tr {o[f'{a}{r}_pnl'].sum():+6.2f}" for a in ARMS for r in REPS), flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_bigensemble.parquet')

days = R.day.values
ud = sorted(set(days))
print()
res = {}
for arm in ARMS:
    dA, dB = R.groupby('day')[f'{arm}A_pnl'].sum(), R.groupby('day')[f'{arm}B_pnl'].sum()
    bA, bB = R[f'{arm}A_tp'] > 0, R[f'{arm}B_tp'] > 0
    jac = (bA & bB).sum() / (bA | bB).sum()
    tp_same = ((R[f'{arm}A_tp'] == R[f'{arm}B_tp']) & (bA | bB)).sum() / (bA | bB).sum()
    res[arm] = dict(instab=(dA - dB).abs().mean(), jac=jac, pnl=(dA.sum() + dB.sum()) / 2)
    print(f'{arm:<4} pnl A {dA.sum():+7.1f}  B {dB.sum():+7.1f}  mean {res[arm]["pnl"]:+7.1f} | trades A {bA.sum()} B {bB.sum()} | '
          f'mean |pnl_A - pnl_B| per day {res[arm]["instab"]:.2f} | pick Jaccard {jac:.3f} | same tp on union {tp_same:.3f}')
    print('      per day A:', ' '.join(f'{v:+.1f}' for v in dA.values))
    print('      per day B:', ' '.join(f'{v:+.1f}' for v in dB.values))
auc = {a: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{a}A_p{k}'].values[days == dd]) for k in LEVELS] for dd in ud])
       for a in ARMS}
diff = (auc['big'] - auc['v7']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print(f'\nAUC change big - v7 (replicate A): {diff.mean():+.4f}  90% [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days better {(diff > 0).sum()}/{len(ud)}')
print(f"instability reduction: {1 - res['big']['instab'] / res['v7']['instab']:.1%} | Jaccard {res['v7']['jac']:.3f} -> {res['big']['jac']:.3f} | "
      f"pnl {res['v7']['pnl']:+.1f} -> {res['big']['pnl']:+.1f}")
