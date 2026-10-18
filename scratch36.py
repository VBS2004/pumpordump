"""4cs part 2 (research.md): level 10 back under v10's shrink. Fits P10 (fit_level) and H10 (fit_miss) per fold
(scratch33 folds, latest tapes) into cache/l10/; levels 3/4/5/7 from cache/newcols/base_* (v10 on the same folds)."""
import glob, os, time, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, COST = '2026-09-20', '2026-10-11', S.COST
EARLIEST = '2026-08-31'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/l10'
os.makedirs(OUT, exist_ok=True)

# ---------------- part A: P10 and H10 per fold ----------------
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

    for day in days:
        path = f'{OUT}/{day}.parquet'
        if os.path.exists(path):
            continue
        t0 = time.time()
        trn, val = fold(day)
        o = pd.DataFrame({'day': day, 'mint': val.mint.values})
        o['P10'] = S.fit_level(trn, val, COLS, 10)
        o['H10'] = S.fit_miss(trn, val, COLS, 10)
        o['base10'] = (trn.max_x.values >= 10).mean()
        o.to_parquet(path)
        print(day, f'{time.time() - t0:.0f}s', flush=True)

# ---------------- part B: B0 vs L10 ----------------
B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cache/newcols/base_*.parquet'))], ignore_index=True)
B = B.merge(pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/*.parquet'))]), on=['day', 'mint'])
dd = B.day.values
ud = sorted(set(dd))
print(f'tokens {len(B)} days {len(ud)}; P10 pooled AUC {roc_auc_score(B.max_x >= 10, B.P10):.4f}, mean per-day AUC '
      f'{np.mean([roc_auc_score(B.max_x.values[dd == d] >= 10, B.P10.values[dd == d]) for d in ud]):.4f}; reach-10 rate {(B.max_x >= 10).mean():.3f}')


def run(levels):
    lv = np.array(levels, float)
    Pm = B[[f'P{k}' for k in levels]].values.copy()
    base = B[[f'base{k}' for k in levels]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * B[[f'H{k}' for k in levels]].values
    tp = S.decide(ev, levels)
    pch = np.where(tp > 0, Pm[np.arange(len(B)), np.maximum(np.searchsorted(lv, tp), 0)], np.nan)
    return tp, S.pnl(tp, B.max_x.values, B.final_x.values), pch


old = dd < '2026-10-04'
res = {}
for nm, levels in (('B0 v10', [3, 4, 5, 7]), ('L10', [3, 4, 5, 7, 10])):
    tp, p, pch = run(levels)
    res[nm] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    mix = ' '.join(f'tp{int(k)}:{(tp == k).sum()}' for k in levels)
    print(f'{nm:<7} trades {buy.sum():3d} ({mix}) hit {(B.max_x.values[buy] >= tp[buy]).mean():.3f} | pnl 09-20..10-03 {p[old].sum():+6.1f} '
          f'10-04..10-11 {p[~old].sum():+6.1f} all {p.sum():+6.1f}')
    if 10 in levels:
        t10 = tp == 10
        print(f'        tp 10 trades {t10.sum()}: hits {(B.max_x.values[t10] >= 10).sum()}, predicted (shrunk) P10 mean {np.nanmean(pch[t10]):.3f}, '
              f'realised/predicted {(B.max_x.values[t10] >= 10).mean() / np.nanmean(pch[t10]):.2f}, pnl {p[t10].sum():+.1f}')
d = res['L10'] - res['B0 v10']
rng = np.random.default_rng(0)
bt = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
print(f'L10 - B0: {d.sum():+.1f} 90% [{np.percentile(bt, 5):+.1f}, {np.percentile(bt, 95):+.1f}] | old {d[np.array(ud) < "2026-10-04"].sum():+.1f} '
      f'fresh {d[np.array(ud) >= "2026-10-04"].sum():+.1f} | differing days {(d != 0).sum()}, L10 ahead on {(d > 0).sum()}')
