"""4cl (research.md): H2O AutoML as a fourth family. Same folds as scratch33 (09-20..10-11, 30-day window, latest tapes);
baseline = scratch33's cached v10 arm (cache/newcols/base_*). H2O leader P cached per day in cache/h2o/."""
import glob, os, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import h2o
from h2o.automl import H2OAutoML
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
EARLIEST = '2026-08-31'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/h2o'
os.makedirs(OUT, exist_ok=True)

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
feat = pd.read_parquet('cache/feat_0831_1011_1016tapes.parquet')          # built by scratch33 on the same tapes
A = S.prep(L, cre, feat)
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
COLS = S.feature_columns(A)
print(f'labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, {len(COLS)} features', flush=True)


def fold(day):
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), EARLIEST)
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
    return trn, val


h2o.init(nthreads=8, max_mem_size='4G')
h2o.no_progress()
days = sorted(d for d in A.day.unique() if d >= FIRST)
for day in days:
    path = f'{OUT}/{day}.parquet'
    if os.path.exists(path):
        continue
    t0 = time.time()
    trn, val = fold(day)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values})
    Xt, Xv = trn[COLS].astype(float), val[COLS].astype(float)
    for k in LEVELS:
        num = {c: 'numeric' for c in COLS}                                   # never let H2O guess a feature is categorical
        ht = h2o.H2OFrame(Xt.assign(y=(trn.max_x.values >= k).astype(int)), column_types={**num, 'y': 'numeric'})
        ht['y'] = ht['y'].asfactor()                                         # levels '0'/'1' -> probability column 'p1'
        hv = h2o.H2OFrame(Xv, column_types=num)
        aml = H2OAutoML(max_models=8, nfolds=3, seed=1, exclude_algos=['DeepLearning'], sort_metric='AUC', verbosity=None)
        aml.train(x=COLS, y='y', training_frame=ht)
        o[f'h{k}'] = aml.leader.predict(hv).as_data_frame()['p1'].values
        o[f'leader{k}'] = aml.leader.model_id
        h2o.remove_all()
    o.to_parquet(path)
    print(day, f'{time.time() - t0:.0f}s', ' '.join(o[f'leader{k}'].iloc[0].split('_')[0] for k in LEVELS), flush=True)
h2o.cluster().shutdown()

B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cache/newcols/base_*.parquet'))], ignore_index=True)
Hh = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/*.parquet'))], ignore_index=True)
B = B.merge(Hh, on=['day', 'mint'], how='inner')
J = B.copy()
for k in LEVELS:
    J[f'P{k}'] = (3 * B[f'P{k}'] + B[f'h{k}']) / 4
dd = B.day.values
ud = sorted(set(dd))


def v10_tp(R):
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


def aucs(R, pre='P'):
    return np.array([[roc_auc_score((R.max_x.values[dd == d] >= k).astype(int), R[f'{pre}{k}'].values[dd == d]) for k in LEVELS] for d in ud])


a0, a1, ah = aucs(B), aucs(J), aucs(B, 'h')
print('\nmean per-day AUC per level (v10 / v10+H2O / H2O alone):')
for i, k in enumerate(LEVELS):
    print(f'  tp {k}: {a0[:, i].mean():.4f} / {a1[:, i].mean():.4f} / {ah[:, i].mean():.4f}')
diff = (a1 - a0).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print(f'v10+H2O vs v10: mean per-day AUC gain {diff.mean():+.4f}  90% [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
old = dd < '2026-10-04'
pp = {}
for nm, R in (('v10', B), ('v10+H2O', J)):
    tp = v10_tp(R)
    p = S.pnl(tp, R.max_x.values, R.final_x.values)
    pp[nm] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    print(f'{nm:<8} trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  pnl 09-20..10-03 {p[old].sum():+6.1f}  '
          f'10-04..10-11 {p[~old].sum():+6.1f}  all {p.sum():+6.1f}  days>0 {(pp[nm] > 0).sum()}/{len(ud)}')
dpb = [(pp['v10+H2O'] - pp['v10'])[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
print(f'pnl difference {pp["v10+H2O"].sum() - pp["v10"].sum():+.1f}  90% [{np.percentile(dpb, 5):+.1f}, {np.percentile(dpb, 95):+.1f}]')
