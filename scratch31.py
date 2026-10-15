"""4cf (research.md): training-window length. Arms W20 / W30 / WL (up to 60 days, from 08-31) on bot-like folds 09-20..10-11.
Labels, wallet tapes and track records all cover [lo, test day]; model and decision = v10. Folds are cached per (arm, day)."""
import glob, os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
EARLIEST = '2026-08-31'                        # first local day with both tapes and labels
ARMS = {'W20': 20, 'W30': 30, 'WL': 60}
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/window'
os.makedirs(OUT, exist_ok=True)

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
fc = 'cache/feat_0831_1011_refetch.parquet'
if os.path.exists(fc):
    feat = pd.read_parquet(fc)
else:
    feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
    feat.to_parquet(fc)
A = S.prep(L, cre, feat)
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
COLS = S.feature_columns(A)
print(f'labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, {len(COLS)} features', flush=True)


def fold(day, lo):
    start = pd.Timestamp(day).timestamp()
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
    o['n_train'] = len(trn)
    for k in LEVELS:
        o[f'P{k}'] = S.fit_level(trn, val, COLS, k)            # raw P (before the v10 shrink)
        o[f'H{k}'] = S.fit_miss(trn, val, COLS, k)
        o[f'base{k}'] = (trn.max_x.values >= k).mean()
    return o


days = sorted(d for d in A.day.unique() if d >= FIRST)
for day in days:
    for arm, n in ARMS.items():
        lo = max((pd.Timestamp(day) - pd.Timedelta(days=n)).strftime('%Y-%m-%d'), EARLIEST)
        if arm == 'WL' and lo == max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), EARLIEST):
            continue                                            # identical to W30 on this day
        path = f'{OUT}/{arm}_{day}.parquet'
        if os.path.exists(path):
            continue
        fold(day, lo).to_parquet(path)
        print(day, arm, 'lo', lo, flush=True)


def load_arm(arm):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/{arm}_*.parquet'))], ignore_index=True)


def v10_tp(R):
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


def compare(a, b, label):
    Ra, Rb = load_arm(a), load_arm(b)
    ud = sorted(set(Ra.day) & set(Rb.day))
    Ra, Rb = (R[R.day.isin(ud)].set_index(['day', 'mint']).sort_index() for R in (Ra, Rb))
    assert (Ra.index == Rb.index).all()
    dd = Ra.index.get_level_values(0).values
    auc = {}
    for nm, R in ((a, Ra), (b, Rb)):
        auc[nm] = np.array([[roc_auc_score((R.max_x.values[dd == d] >= k).astype(int), R[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
    diff = (auc[b] - auc[a]).mean(axis=1)
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
    print(f'\n{label}: {b} vs {a} on {len(ud)} days ({ud[0]}..{ud[-1]})')
    print('  per-level mean per-day AUC:', ' '.join(f'tp{k} {auc[a][:, i].mean():.4f}->{auc[b][:, i].mean():.4f}' for i, k in enumerate(LEVELS)))
    print(f'  mean per-day AUC gain {diff.mean():+.4f}  90% [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
    for nm, R in ((a, Ra), (b, Rb)):
        tp = v10_tp(R)
        p = S.pnl(tp, R.max_x.values, R.final_x.values)
        dp = pd.Series(p).groupby(dd).sum()
        buy = tp > 0
        print(f'  {nm:<4} train rows {R.n_train.mean():7.0f}  trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  '
              f'pnl {p.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}')
    pa = pd.Series(S.pnl(v10_tp(Ra), Ra.max_x.values, Ra.final_x.values)).groupby(dd).sum().values
    pb = pd.Series(S.pnl(v10_tp(Rb), Rb.max_x.values, Rb.final_x.values)).groupby(dd).sum().values
    dpb = [(pb - pa)[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
    print(f'  pnl difference {pb.sum() - pa.sum():+.1f}  90% [{np.percentile(dpb, 5):+.1f}, {np.percentile(dpb, 95):+.1f}]')


compare('W20', 'W30', 'Rule 1 (dose-response)')
compare('W30', 'WL', 'Rule 2 (direct)')
