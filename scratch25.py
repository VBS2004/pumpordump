"""4bh (research.md): v8 vs v9 as complete versions, bot-like folds 09-20..10-03 (each arm uses its own file's fit_level)."""
import glob, importlib.util, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S                                     # v9

spec = importlib.util.spec_from_file_location('v8', 'versions/solution_v8.py'); V8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(V8)
FIRST, LEVELS, COST = '2026-09-20', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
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
COLS = S.feature_columns(A)
assert COLS == V8.feature_columns(A)
print(f'labels {lo_all}..{hi_all}, {len(COLS)} features, catboost in v9: {S.CatBoostClassifier is not None}', flush=True)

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
    Hk = np.column_stack([S.fit_miss(trn, val, COLS, k) for k in LEVELS])
    for t, mod in (('b', V8), ('n', S)):
        Pk = np.column_stack([mod.fit_level(trn, val, COLS, k) for k in LEVELS])
        Pm = np.minimum.accumulate(Pk, axis=1)
        o[f'{t}_tp'] = S.decide(Pm * (np.array(LEVELS) - 1 - COST) + (1 - Pm) * Hk)
        o[f'{t}_pnl'] = S.pnl(o[f'{t}_tp'].values, o.max_x.values, o.final_x.values)
        for i, k in enumerate(LEVELS):
            o[f'{t}{k}'] = Pk[:, i]
    rows.append(o)
    print(f"{day} | v8 {int((o.b_tp > 0).sum()):2d} tr {o.b_pnl.sum():+6.2f} | v9 {int((o.n_tp > 0).sum()):2d} tr {o.n_pnl.sum():+6.2f}", flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_v8_v9.parquet')
days = R.day.values
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud]) for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'  tp {k}: v8 {roc_auc_score(y, R[f"b{k}"]):.4f}  v9 {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain v9 - v8: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
late = days >= '2026-09-28'
for t, name in (('b', 'v8'), ('n', 'v9')):
    dp = R.groupby('day')[f'{t}_pnl'].sum()
    buy = R[f'{t}_tp'] > 0
    print(f'{name}  trades {buy.sum():4d}  pnl {dp.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}  hit {(R.max_x[buy] >= R[f"{t}_tp"][buy]).mean():.3f}  pnl 09-28..10-03 {R[f"{t}_pnl"][late].sum():+.1f}')
    print('   per day:', ' '.join(f'{v:+.1f}' for v in dp.values))
