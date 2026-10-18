"""4cp (research.md): ensembling the existing model outputs. Part A fits the new bagged ridge-logistic family per fold
(scratch33 folds, latest tapes) into cache/ridge/; part B scores B0 and E1-E5 on 09-27..10-11 with v10's decision layer."""
import glob, os, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, EVAL0, LEVELS, COST = '2026-09-20', '2026-10-11', '2026-09-27', S.LEVELS, S.COST
EARLIEST = '2026-08-31'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/ridge'
os.makedirs(OUT, exist_ok=True)
BAGS, COLFRAC, C_RIDGE = 25, 0.7, 0.1

# ---------------- part A: bagged ridge-logistic per fold ----------------
days = pd.date_range(FIRST, LAST).strftime('%Y-%m-%d')
if not all(os.path.exists(f'{OUT}/{d}.parquet') for d in days):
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

    def fold(day):                                                             # identical to scratch33/34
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

    def prep_x(Xt, Xv):
        Xt, Xv = np.sign(Xt) * np.log1p(np.abs(Xt)), np.sign(Xv) * np.log1p(np.abs(Xv))
        med = np.nanmedian(Xt, axis=0)
        med = np.where(np.isnan(med), 0, med)
        Xt, Xv = np.where(np.isnan(Xt), med, Xt), np.where(np.isnan(Xv), med, Xv)
        mu, sd = Xt.mean(0), Xt.std(0)
        sd = np.where(sd < 1e-9, 1, sd)
        return np.clip((Xt - mu) / sd, -8, 8), np.clip((Xv - mu) / sd, -8, 8)

    for day in days:
        path = f'{OUT}/{day}.parquet'
        if os.path.exists(path):
            continue
        t0 = time.time()
        trn, val = fold(day)
        Xt, Xv = prep_x(trn[COLS].astype(float).values, val[COLS].astype(float).values)
        o = pd.DataFrame({'day': day, 'mint': val.mint.values})
        for k in LEVELS:
            y = (trn.max_x.values >= k).astype(int)
            ps = []
            for b in range(BAGS):
                rng = np.random.default_rng(1000 * k + b)
                rows = rng.integers(0, len(y), len(y))
                cols = np.sort(rng.choice(Xt.shape[1], int(COLFRAC * Xt.shape[1]), replace=False))
                m = LogisticRegression(C=C_RIDGE, max_iter=1000).fit(Xt[rows][:, cols], y[rows])
                ps.append(m.predict_proba(Xv[:, cols])[:, 1])
            o[f'ridge{k}'] = np.mean(ps, axis=0)
        o.to_parquet(path)
        print(day, f'{time.time() - t0:.0f}s', flush=True)

# ---------------- part B: arms ----------------
R = pd.read_parquet('cache/oof_components_0920_1011.parquet')
PH = pd.read_parquet('cache/oof_v9_PH_0920_1011.parquet')
R = R.merge(PH[['mint'] + [f'{c}{k}' for k in LEVELS for c in ('H', 'base')]], on='mint')
R = R.merge(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cache/h2o/*.parquet'))])[['mint'] + [f'h{k}' for k in LEVELS]], on='mint')
R = R.merge(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/*.parquet'))])[['mint'] + [f'ridge{k}' for k in LEVELS]], on='mint')
R = R.sort_values(['mt', 'mint'] if 'mt' in R else ['day', 'mint'], kind='stable').reset_index(drop=True)
if 'mt' not in R:
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
    R = R.merge(L[['mint', 'mt']], on='mint').sort_values(['mt', 'mint'], kind='stable').reset_index(drop=True)
print(f'tokens {len(R)} days {R.day.nunique()} ({R.day.min()}..{R.day.max()})')

lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sg = lambda z: 1 / (1 + np.exp(-z))
MEM5 = ['lgb', 'et', 'cb0_', 'h', 'ridge']
col = lambda m, k: f'{m}{k}'
for m in ['lgb', 'et', 'cb0_', 'cb1_', 'cb2_', 'cbL', 'h', 'ridge']:
    print(f'  member {m:<6} AUC ' + ' '.join(f'tp{k} {roc_auc_score(R.max_x >= k, R[col(m, k)]):.4f}' for k in LEVELS))

arms = {}
arms['B0 v10'] = np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + R[f'cb0_{k}']) / 3 for k in LEVELS])
arms['E1 logit mean'] = np.column_stack([sg((lg(R[f'lgb{k}']) + lg(R[f'et{k}']) + lg(R[f'cb0_{k}'])) / 3) for k in LEVELS])
arms['E2 mean of 7'] = np.column_stack([R[[f'lgb{k}', f'et{k}', f'cb0_{k}', f'cb1_{k}', f'cb2_{k}', f'cbL{k}', f'h{k}']].mean(axis=1) for k in LEVELS])
arms['E3 +ridge'] = np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + R[f'cb0_{k}'] + R[f'ridge{k}']) / 4 for k in LEVELS])


def stacker(cross):
    out = np.full((len(R), len(LEVELS)), np.nan)
    Z = {k: np.column_stack([lg(R[col(m, k)].values) for m in MEM5]) for k in LEVELS}
    Zall = np.column_stack([Z[k] for k in LEVELS])
    for day in sorted(R.day.unique()):
        if day < EVAL0:
            continue
        start = pd.Timestamp(day).timestamp()
        tr, te = (R.day < day).values & (R.mt <= start - 7200).values, (R.day == day).values
        for i, k in enumerate(LEVELS):
            X = Zall if cross else Z[k]
            m = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], (R.max_x.values[tr] >= k).astype(int))
            out[te, i] = m.predict_proba(X[te])[:, 1]
    return out


arms['E4 stack'] = stacker(False)
arms['E5 cross-level stack'] = stacker(True)

ev = (R.day >= EVAL0).values
E = R[ev].reset_index(drop=True)
dd = E.day.values
ud = sorted(set(dd))
lv = np.array(LEVELS, float)
base = E[[f'base{k}' for k in LEVELS]].values
Hm = E[[f'H{k}' for k in LEVELS]].values


def run(Pm):
    Pm = Pm.copy()
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    tp = S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hm)
    return tp, S.pnl(tp, E.max_x.values, E.final_x.values)


def aucs(Pm):
    return np.array([[roc_auc_score((E.max_x.values[dd == d] >= k).astype(int), Pm[dd == d, i]) for i, k in enumerate(LEVELS)] for d in ud])


rng = np.random.default_rng(0)
a0 = aucs(arms['B0 v10'][ev])
tp0, p0 = run(arms['B0 v10'][ev])
pd0 = pd.Series(p0).groupby(dd).sum().values
print(f'\nevaluation days {ud[0]}..{ud[-1]} ({len(ud)}), {len(E)} tokens')
for nm, Pa in arms.items():
    Pm = Pa[ev]
    a = aucs(Pm)
    tp, p = run(Pm)
    pdays = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    line = (f'{nm:<22} AUC ' + ' '.join(f'{x:.4f}' for x in a.mean(0)) + f' | trades {buy.sum():3d} hit {(E.max_x.values[buy] >= tp[buy]).mean():.3f} '
            f'pnl {p.sum():+6.1f} days>0 {(pdays > 0).sum():2d}/{len(ud)}')
    if nm != 'B0 v10':
        g = (a - a0).mean(axis=1)
        gb = [g[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
        db = [(pdays - pd0)[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
        line += (f'\n{"":<22} AUC gain {g.mean():+.4f} 90% [{np.percentile(gb, 5):+.4f}, {np.percentile(gb, 95):+.4f}] ({(g > 0).sum()}/{len(ud)} days)'
                 f' | pnl diff {p.sum() - p0.sum():+.1f} [{np.percentile(db, 5):+.1f}, {np.percentile(db, 95):+.1f}]')
    print(line)
