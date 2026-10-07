"""4bd (research.md): v7-size model vs + CatBoost as a third family in fit_level, bot-like folds 09-20..10-03.
Baseline = replicate A of v7 from cache/oof_bigensemble.parquet (scratch21)."""
import glob, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
import solution as S
from catboost import CatBoostClassifier
USE_CB = False

FIRST, LEVELS, COST, SEEDS, TREES = '2026-09-20', S.LEVELS, S.COST, 3, 300
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
M_COLS = ['m_n1h', 'm_n6h', 'm_ret1h', 'm_vol1h', 'm_peak1h']


def fit_level(trn, val, cols, k):
    y = (trn.max_x.values >= k).astype(int)
    mcs = 150 if k <= 5 else 80
    p = 0
    for seed in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs, colsample_bytree=0.6,
                               subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    et = ExtraTreesClassifier(n_estimators=TREES, min_samples_leaf=80, max_features=0.5, n_jobs=-1, random_state=0)
    p_et = et.fit(S.slog(trn[cols]), y).predict_proba(S.slog(val[cols]))[:, 1]
    if not USE_CB:
        return 0.5 * p / SEEDS + 0.5 * p_et
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=0, thread_count=4, verbose=0)
    p_cb = cb.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    return (p / SEEDS + p_et + p_cb) / 3


def fit_miss(trn, val, cols, k):
    miss = trn.max_x.values < k
    X, Xv = trn[cols][miss], val[cols]
    y = np.maximum(trn.final_x.values[miss] - 1 - COST, -1.0)
    p = np.mean([lgb.LGBMRegressor(objective='huber', n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150,
                                   colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=s,
                                   verbose=-1, n_jobs=4).fit(X.astype(float), y).predict(Xv.astype(float)) for s in range(SEEDS)], axis=0)
    et = ExtraTreesRegressor(n_estimators=TREES, min_samples_leaf=80, max_features=0.5, n_jobs=-1, random_state=0)
    return 0.5 * p + 0.5 * et.fit(S.slog(X), y).predict(S.slog(Xv))


def temperature(U):
    """U: mint, mt, p_ret, p_vol, p_peak for every token the run knows. Token i sees tokens j with mt_i - W <= mt_j <= mt_i - 60."""
    U = U.sort_values('mt', kind='stable').reset_index(drop=True)
    t = U.mt.values.astype(float)
    hi = np.searchsorted(t, t - 60, side='right')
    lo1, lo6 = np.searchsorted(t, t - 3600, side='left'), np.searchsorted(t, t - 21600, side='left')
    out = {'m_n1h': (hi - lo1).astype(float), 'm_n6h': (hi - lo6).astype(float)}
    for c, name in (('p_ret', 'm_ret1h'), ('p_vol', 'm_vol1h'), ('p_peak', 'm_peak1h')):
        v = U[c].values.astype(float)
        out[name] = np.array([np.nanmedian(v[a:b]) if b - a >= 3 and np.isfinite(v[a:b]).any() else np.nan for a, b in zip(lo1, hi)])
    return pd.DataFrame(out, index=U.mint.values)


# exactly the archive files scratch21 read: the row order of same-second tokens depends on the file set (4az note)
FILES = [f for f in sorted(glob.glob('data_archive/*.csv')) if f <= 'data_archive/train_window_2026-09-04_to_10-03.csv']
L = pd.concat([pd.read_csv(f) for f in FILES]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = S.feature_columns(A)
CAND = BASE
B = pd.read_parquet('cache/oof_bigensemble.parquet')
print(f'labels {lo_all}..{hi_all}, base {len(BASE)}, candidate {len(CAND)}', flush=True)

rows = []
for day in sorted(d for d in A.day.unique() if d >= FIRST):
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), lo_all)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    U = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = S.wallet_history(U, trn[['mint', 'mt', 'max_x']])
    T = temperature(pd.concat([trn, val])[['mint', 'mt', 'p_ret', 'p_vol', 'p_peak']])
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        ou, oc = S.wallet_outcome(Pf, H, d[['mint', 'mt']], at_time=at), S.wallet_outcome(Cf, H, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
        for c in M_COLS:
            d[c] = d.mint.map(T[c]).values
    b = B[B.day == day].set_index('mint').loc[val.mint]
    if day == FIRST:
        print('cached v7 replicate A reproduced:', np.allclose(fit_level(trn, val, BASE, 3), b.v7A_p3.values), flush=True)
        USE_CB = True
        cut = val.mt.median()
        T2 = temperature(pd.concat([trn, val[val.mt <= cut]])[['mint', 'mt', 'p_ret', 'p_vol', 'p_peak']])
        early = val[val.mt <= cut].mint
        print('look-ahead self-check (early tokens unchanged without later ones):',
              np.allclose(T2.loc[early].fillna(-9).values, T.loc[early].fillna(-9).values), flush=True)
        print(val[M_COLS].describe().T[['mean', '50%', 'min', 'max']].round(3).to_string(), flush=True)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    Pk = np.column_stack([fit_level(trn, val, CAND, k) for k in LEVELS])
    Pm = np.minimum.accumulate(Pk, axis=1)
    Hk = np.column_stack([fit_miss(trn, val, CAND, k) for k in LEVELS])
    o['n_tp'] = S.decide(Pm * (np.array(LEVELS) - 1 - COST) + (1 - Pm) * Hk)
    o['n_pnl'] = S.pnl(o.n_tp.values, o.max_x.values, o.final_x.values)
    for i, k in enumerate(LEVELS):
        o[f'n{k}'], o[f'b{k}'] = Pk[:, i], b[f'v7A_p{k}'].values
    o['b_tp'], o['b_pnl'] = b.v7A_tp.values, b.v7A_pnl.values
    rows.append(o)
    print(f"{day} | v7 {int((o.b_tp > 0).sum()):2d} tr {o.b_pnl.sum():+6.2f} | +cb {int((o.n_tp > 0).sum()):2d} tr {o.n_pnl.sum():+6.2f}", flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_catboost.parquet')

days = R.day.values
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud])
       for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'  tp {k}: v7 {roc_auc_score(y, R[f"b{k}"]):.4f}  +catboost {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
late = days >= '2026-09-28'
for t, name in (('b', 'v7'), ('n', '+catboost')):
    dp = R.groupby('day')[f'{t}_pnl'].sum()
    buy = R[f'{t}_tp'] > 0
    print(f'{name:<13} trades {buy.sum():4d}  pnl {dp.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}  pnl 09-28..10-03 {R[f"{t}_pnl"][late].sum():+.1f}')
    print('   per day:', ' '.join(f'{v:+.1f}' for v in dp.values))
