"""Fresh-day confirmation scoreboard (research.md 4bs). For every fully labelled test day from 10-12 on, compute v9's
per-family components and miss predictions once on a bot-like fold (cached), then score v9 and each registered candidate.
Run after ./pull_day.sh. Usage: .venv/bin/python confirm_fresh.py"""
import glob, os, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
from catboost import CatBoostClassifier
import solution as S

FIRST, LEVELS, COST = '2026-10-12', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
CACHE = 'cache/fresh_components.parquet'

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
complete = sorted(d for d in L.day.unique() if FIRST <= d < L.day.max())        # newest labelled day stops at 22:00
done = set(pd.read_parquet(CACHE).day) if os.path.exists(CACHE) else set()
todo = [d for d in complete if d not in done]
print('complete fresh days:', complete, '| to compute:', todo, flush=True)

if todo:
    L = L.sort_values(['mt', 'mint'], kind='stable')
    lo_all = (pd.Timestamp(min(todo)) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    L = L[(L.day >= lo_all) & (L.day <= max(todo))]
    _, _, cre = S.load()
    feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
    A = S.prep(L, cre, feat)
    P = S.wallet_participation(lo=lo_all, hi=max(todo))
    C = S.curve_participation(lo=lo_all, hi=max(todo))
    codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
    P['w'], C['w'] = codes[:len(P)], codes[len(P):]
    COLS = S.feature_columns(A)
    rows = []
    for day in todo:
        start = pd.Timestamp(day).timestamp()
        lo = (pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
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
            o[f'H{k}'] = S.fit_miss(trn, val, COLS, k)
            o[f'base{k}'] = (trn.max_x >= k).mean()
        new = pd.concat([pd.read_parquet(CACHE), o], ignore_index=True) if os.path.exists(CACHE) else o
        new.to_parquet(CACHE)                                  # save each day: a crash or suspend keeps the finished days
        print(day, 'computed', flush=True)

if not os.path.exists(CACHE):
    raise SystemExit('no fresh day complete yet')
R = pd.read_parquet(CACHE)
lv = np.array(LEVELS, float)
Hk = R[[f'H{k}' for k in LEVELS]].values
base = R[[f'base{k}' for k in LEVELS]].values
v9P = np.column_stack([(R[f'lgb{k}'] + R[f'et{k}'] + R[f'cb0_{k}']) / 3 for k in LEVELS])


def tp_of(Pk, margin=S.MARGIN):
    Pm = np.minimum.accumulate(Pk, axis=1)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hk, margin=margin)


shr = v9P.copy()
shr[:, 1:] = 0.7 * v9P[:, 1:] + 0.3 * base[:, 1:]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
lm = np.column_stack([1 / (1 + np.exp(-(lg(R[f'lgb{k}']) + lg(R[f'et{k}']) + lg(R[f'cb0_{k}'])) / 3)) for k in LEVELS])
lm[:, 1:] = 0.7 * lm[:, 1:] + 0.3 * base[:, 1:]
CANDIDATES = {'C1 shrink k>=4 (4bs)': tp_of(shr),           # add only candidates registered in research.md before their days' labels
              'C4 logit mean + shrink (4cq; counts from 10-16)': tp_of(lm),
              'C5 margin 0.1 (4cs; counts from 10-16)': tp_of(shr, 0.1),
              'C6 margin 0.15 (4cs; counts from 10-16)': tp_of(shr, 0.15)}
days = R.day.values
ud = sorted(set(days))
v9_tp = tp_of(v9P)
v9_day = pd.Series(S.pnl(v9_tp, R.max_x.values, R.final_x.values)).groupby(days).sum()
print(f'\nfresh days {ud[0]}..{ud[-1]} ({len(ud)}) | v9: {int((v9_tp > 0).sum())} trades, pnl {v9_day.sum():+.2f}')
rng = np.random.default_rng(0)
for n, tp in CANDIDATES.items():
    dd = pd.Series(S.pnl(tp, R.max_x.values, R.final_x.values)).groupby(days).sum()
    diff = (dd - v9_day).values
    boot = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(2000)]
    print(f'{n}: {int((tp > 0).sum())} trades, pnl {dd.sum():+.2f} | vs v9 {diff.sum():+.2f} [{np.percentile(boot, 5):+.2f}, {np.percentile(boot, 95):+.2f}] '
          f'| ahead on {(diff > 0).sum()} of {(diff != 0).sum()} differing days')
    if not n.startswith('C1'):                                                # later candidates are judged against C1 (= v10)
        c1 = pd.Series(S.pnl(CANDIDATES['C1 shrink k>=4 (4bs)'], R.max_x.values, R.final_x.values)).groupby(days).sum()
        dc = (dd - c1)[dd.index >= '2026-10-16']
        print(f'   vs C1 (v10) on days from 10-16: {dc.sum():+.2f} over {len(dc)} days, ahead on {(dc > 0).sum()} of {(dc != 0).sum()} differing'
              f' | secondary 10-12..10-15: {(dd - c1)[dd.index < "2026-10-16"].sum():+.2f}')
print(pd.DataFrame({'v9': v9_day, **{n: pd.Series(S.pnl(tp, R.max_x.values, R.final_x.values)).groupby(days).sum() for n, tp in CANDIDATES.items()}}).round(2).T.to_string())
