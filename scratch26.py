"""4bo (research.md): v9 vs v9 with higher-capacity LightGBM, fresh test days 10-04..10-11, bot-like folds."""
import glob, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
import solution as S

DAYS = ['2026-10-04', '2026-10-05', '2026-10-06', '2026-10-07', '2026-10-08', '2026-10-09', '2026-10-10', '2026-10-11']
LEVELS, COST = S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']


def fit_level(trn, val, cols, k, leaves, ntrees, mcs_lo, mcs_hi):
    """Copy of solution.fit_level with the LightGBM capacity as parameters."""
    y = (trn.max_x.values >= k).astype(int)
    mcs = mcs_lo if k <= 5 else mcs_hi
    p = 0
    for seed in range(S.SEEDS):
        m = lgb.LGBMClassifier(n_estimators=ntrees, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                               colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    et = ExtraTreesClassifier(n_estimators=S.ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    p_et = et.fit(S.slog(trn[cols]), y).predict_proba(S.slog(val[cols]))[:, 1]
    cb = S.CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=0, thread_count=4, verbose=0)
    p_cb = cb.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    return (p / S.SEEDS + p_et + p_cb) / 3


def fit_miss(trn, val, cols, k, leaves, ntrees, mcs):
    miss = trn.max_x.values < k
    X, Xv = trn[cols][miss], val[cols]
    y = np.maximum(trn.final_x.values[miss] - 1 - COST, -1.0)
    p = np.mean([lgb.LGBMRegressor(objective='huber', n_estimators=ntrees, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                                   colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=s,
                                   verbose=-1, n_jobs=4).fit(X.astype(float), y).predict(Xv.astype(float)) for s in range(S.SEEDS)], axis=0)
    et = ExtraTreesRegressor(n_estimators=S.ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    return 0.5 * p + 0.5 * et.fit(S.slog(X), y).predict(S.slog(Xv))


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L.sort_values(['mt', 'mint'], kind='stable')                      # order-stable (4ba note)
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
COLS = S.feature_columns(A)
print(f'labels {lo_all}..{hi_all}, {len(COLS)} features, catboost {S.CatBoostClassifier is not None}', flush=True)

rows = []
for day in DAYS:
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
    if day == DAYS[0]:
        print('parameterised copy with v9 settings equals solution.fit_level:',
              np.allclose(fit_level(trn, val, COLS, 3, 7, 300, 150, 80), S.fit_level(trn, val, COLS, 3)), flush=True)
    arms = {'b': (lambda k: S.fit_level(trn, val, COLS, k), lambda k: S.fit_miss(trn, val, COLS, k)),
            'n': (lambda k: fit_level(trn, val, COLS, k, 15, 600, 80, 40), lambda k: fit_miss(trn, val, COLS, k, 15, 600, 80))}
    for t, (fl, fm) in arms.items():
        Pk = np.column_stack([fl(k) for k in LEVELS])
        Pm = np.minimum.accumulate(Pk, axis=1)
        Hk = np.column_stack([fm(k) for k in LEVELS])
        o[f'{t}_tp'] = S.decide(Pm * (np.array(LEVELS) - 1 - COST) + (1 - Pm) * Hk)
        o[f'{t}_pnl'] = S.pnl(o[f'{t}_tp'].values, o.max_x.values, o.final_x.values)
        for i, k in enumerate(LEVELS):
            o[f'{t}{k}'] = Pk[:, i]
    rows.append(o)
    print(f"{day} | v9 {int((o.b_tp > 0).sum()):2d} tr {o.b_pnl.sum():+6.2f} | v9-cap {int((o.n_tp > 0).sum()):2d} tr {o.n_pnl.sum():+6.2f}", flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_v9cap_fresh.parquet')
days = R.day.values
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud]) for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'  tp {k}: v9 {roc_auc_score(y, R[f"b{k}"]):.4f}  v9-cap {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
for t, name in (('b', 'v9'), ('n', 'v9-cap')):
    dp = R.groupby('day')[f'{t}_pnl'].sum()
    buy = R[f'{t}_tp'] > 0
    print(f'{name:<7} trades {buy.sum():4d}  pnl {dp.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}  hit {(R.max_x[buy] >= R[f"{t}_tp"][buy]).mean():.3f}')
    print('   per day:', ' '.join(f'{v:+.1f}' for v in dp.values))
