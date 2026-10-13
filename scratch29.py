"""4bw (research.md): per-family components (LightGBM, ExtraTrees, CatBoost variants) over bot-like folds 09-20..10-11, then CatBoost blends vs v9."""
import glob, os, numpy as np, pandas as pd
import solution as S, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/oof_components_0920_1011.parquet'
FILES_MAX = 'data_archive/train_window_2026-09-12_to_10-11.csv'

if not os.path.exists(OUT):
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv')) if f <= FILES_MAX]).drop_duplicates('mint', keep='last')
    L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
    L = L[L.day <= LAST].sort_values(['mt', 'mint'], kind='stable')
    _, _, cre = S.load()
    feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
    A = S.prep(L, cre, feat)
    lo_all, hi_all = A.day.min(), A.day.max()
    P = S.wallet_participation(lo=lo_all, hi=hi_all)
    C = S.curve_participation(lo=lo_all, hi=hi_all)
    codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
    P['w'], C['w'] = codes[:len(P)], codes[len(P):]
    COLS = S.feature_columns(A)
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
        X, Xv = trn[COLS].astype(float), val[COLS].astype(float)
        for k in LEVELS:
            y = (trn.max_x.values >= k).astype(int)
            mcs = 150 if k <= 5 else 80
            o[f'lgb{k}'] = np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs, colsample_bytree=0.6,
                                    subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=4).fit(X, y).predict_proba(Xv)[:, 1]
                                    for sd in range(S.SEEDS)], axis=0)
            o[f'et{k}'] = ExtraTreesClassifier(n_estimators=S.ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0).fit(
                S.slog(trn[COLS]), y).predict_proba(S.slog(val[COLS]))[:, 1]
            for sd in range(3):
                o[f'cb{sd}_{k}'] = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=sd, thread_count=4,
                                                     verbose=0).fit(X, y).predict_proba(Xv)[:, 1]
            o[f'cbL{k}'] = CatBoostClassifier(iterations=1500, depth=6, learning_rate=0.03, l2_leaf_reg=5, random_seed=0, thread_count=4,
                                             verbose=0).fit(X, y).predict_proba(Xv)[:, 1]
        rows.append(o)
        print(day, 'done', flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT)

R = pd.read_parquet(OUT)
V = pd.read_parquet('cache/oof_v9_PH_0920_1011.parquet')
assert (R.mint.values == V.mint.values).all()
v9P = np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + R[f'cb0_{k}']) / 3 for k in LEVELS])
print('components reproduce cached v9 P:', np.allclose(v9P, V[[f'P{k}' for k in LEVELS]].values))
Hk = V[[f'H{k}' for k in LEVELS]].values
lv = np.array(LEVELS, float)
days = R.day.values
old = days < '2026-10-04'
ud = sorted(set(days))
blends = {'v9': v9P,
          'K1 cb weight 1/2': np.column_stack([0.25 * R[f'lgb{k}'] + 0.25 * R[f'et{k}'] + 0.5 * R[f'cb0_{k}'] for k in LEVELS]),
          'K2 cb 3 seeds': np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + (R[f'cb0_{k}'] + R[f'cb1_{k}'] + R[f'cb2_{k}']) / 3) / 3 for k in LEVELS]),
          'K3 cb-L': np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + R[f'cbL{k}']) / 3 for k in LEVELS])}
from sklearn.metrics import roc_auc_score
auc = {n: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), Pb[days == dd, i]) for i, k in enumerate(LEVELS)] for dd in ud])
       for n, Pb in blends.items()}
rng = np.random.default_rng(0)
print(f"{'blend':<18}{'AUC gain vs v9 [90%]':>30}{'days+':>7}{'trades':>8}{'old':>8}{'fresh':>8}{'all':>8}")
for n, Pb in blends.items():
    Pm = np.minimum.accumulate(Pb, axis=1)
    tp = S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hk)
    pnl = S.pnl(tp, R.max_x.values, R.final_x.values)
    if n == 'v9':
        g = ''; dpos = ''
    else:
        diff = (auc[n] - auc['v9']).mean(axis=1)
        boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
        g = f'{diff.mean():+.4f} [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]'; dpos = f'{(diff > 0).sum()}/{len(ud)}'
    print(f'{n:<18}{g:>30}{dpos:>7}{(tp > 0).sum():>8}{pnl[old].sum():>+8.1f}{pnl[~old].sum():>+8.1f}{pnl.sum():>+8.1f}')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'pooled AUC tp {k}: ' + '  '.join(f'{n.split()[0]} {roc_auc_score(y, Pb[:, LEVELS.index(k)]):.4f}' for n, Pb in blends.items())
          + f"  | lgb {roc_auc_score(y, R[f'lgb{k}']):.4f} et {roc_auc_score(y, R[f'et{k}']):.4f} cb {roc_auc_score(y, R[f'cb0_{k}']):.4f}")
