"""4de (research.md): v10 vs v10 + D (narrative outcome of same-ticker / same-name-word tokens), bot-like folds, 30-day window.
`python scratch40.py dev` = stage 1 (09-20..10-11); `python scratch40.py fresh` = stage 2 (10-12..10-29). Cached in cache/d/."""
import glob, os, re, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

STAGE = sys.argv[1] if len(sys.argv) > 1 else 'dev'
if STAGE == 'dev':
    EARLIEST, FIRST, LAST, FEAT = '2026-08-31', '2026-09-20', '2026-10-11', 'cache/feat_0831_1011_1016tapes.parquet'
else:
    EARLIEST, FIRST, LAST, FEAT = '2026-09-12', '2026-10-12', '2026-10-29', 'cache/d/feat_base_0912_1029.parquet'
LEVELS, COST = S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = f'cache/d/{STAGE}'
os.makedirs(OUT, exist_ok=True)
D_COLS = ['d_n', 'd_max', 'd_hit3', 'd_fin']
STOP = {'the', 'coin', 'token', 'official', 'and', 'for', 'sol', 'solana', 'pump', 'fun', 'meme', 'inu'}

cr = pd.read_csv(f'{S.DATA}/pumpfun_token_creation.csv', usecols=['mint', 'name', 'symbol']).drop_duplicates('mint')
KEYS = {}
for m, n, s in zip(cr.mint, cr.name, cr.symbol):
    k = set()
    if isinstance(s, str) and s.strip():
        k.add('s:' + s.strip().lower())
    if isinstance(n, str):
        k |= {'w:' + w for w in re.findall(r'[a-z]{3,}', n.lower()) if w not in STOP}
    if k:
        KEYS[m] = k


def explode(df):
    rows = [(m, t, k) for m, t in zip(df.mint, df.mt) for k in KEYS.get(m, ())]
    return pd.DataFrame(rows, columns=['mint', 'mt', 'key'])


def narrative(targets, labelled):
    """targets: mint, mt; labelled: mint, mt, max_x, final_x (the fold's training labels)."""
    T, Lb = explode(targets), explode(labelled).merge(labelled[['mint', 'max_x', 'final_x']], on='mint')
    M = T.merge(Lb, on='key', suffixes=('', '_j'))
    M = M[(M.mt_j <= M.mt - 3600) & (M.mt_j >= M.mt - 86400)].drop_duplicates(['mint', 'mint_j'])
    g = M.groupby('mint')
    f = pd.DataFrame({'d_max': np.log(g.max_x.max()), 'd_hit3': (M.max_x >= 3).groupby(M.mint).mean(),
                      'd_fin': np.log(M.final_x.clip(lower=1e-3)).groupby(M.mint).mean()})
    f['d_n'] = np.log1p(g.size())
    f = f.reindex(targets.mint.values)
    f['d_n'] = f.d_n.fillna(0.0)
    f.loc[~targets.mint.isin(KEYS).values, 'd_n'] = np.nan          # no name/symbol row: unknown, not "no match"
    return f[D_COLS].values


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
if not os.path.exists(FEAT):
    S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator).to_parquet(FEAT)
feat = pd.read_parquet(FEAT)
A = S.prep(L, cre, feat)
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = S.feature_columns(A)
ARMS = {'base': BASE, 'd': BASE + D_COLS}
print(f'stage {STAGE}: labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, base {len(BASE)}, with name/symbol {A.mint.isin(KEYS).mean():.2f}', flush=True)


def fold(day):                                             # identical to scratch33/38, plus D from the fold's training labels
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), EARLIEST)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    U = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = S.wallet_history(U, trn[['mint', 'mt', 'max_x']])
    lab = trn[['mint', 'mt', 'max_x', 'final_x']]
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        ou, oc = S.wallet_outcome(Pf, H, d[['mint', 'mt']], at_time=at), S.wallet_outcome(Cf, H, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
        d[D_COLS] = narrative(d[['mint', 'mt']], lab)
    return trn, val


days = sorted(d for d in A.day.unique() if d >= FIRST)
for day in days:
    if all(os.path.exists(f'{OUT}/{a}_{day}.parquet') for a in ARMS):
        continue
    trn, val = fold(day)
    if day == days[0]:
        print(val[D_COLS].describe().T[['count', 'mean', '50%', 'max']].round(3).to_string(), flush=True)
    for arm, cols in ARMS.items():
        o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
        for k in LEVELS:
            o[f'P{k}'] = S.fit_level(trn, val, cols, k)
            o[f'H{k}'] = S.fit_miss(trn, val, cols, k)
            o[f'base{k}'] = (trn.max_x.values >= k).mean()
        o.to_parquet(f'{OUT}/{arm}_{day}.parquet')
    print(day, 'done', flush=True)


def v10_tp(R):
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


R = {a: pd.concat([pd.read_parquet(f'{OUT}/{a}_{d}.parquet') for d in days], ignore_index=True) for a in ARMS}
dd = R['base'].day.values
ud = sorted(set(dd))
assert (R['d'].mint.values == R['base'].mint.values).all()
auc = {a: np.array([[roc_auc_score((r.max_x.values[dd == d] >= k).astype(int), r[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
       for a, r in R.items()}
pp = {}
for a, r in R.items():
    tp = v10_tp(r)
    p = S.pnl(tp, r.max_x.values, r.final_x.values)
    pp[a] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    print(f'{a:<5} AUC ' + ' '.join(f'tp{k} {auc[a][:, i].mean():.4f}' for i, k in enumerate(LEVELS)) +
          f' | trades {buy.sum():3d} hit {(r.max_x.values[buy] >= tp[buy]).mean() if buy.any() else float("nan"):.3f} pnl {p.sum():+6.2f} days>0 {(pp[a] > 0).sum()}/{len(ud)}')
rng = np.random.default_rng(0)
g = (auc['d'] - auc['base']).mean(axis=1)
gb = [g[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
x = pp['d'] - pp['base']
db = [x[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
print(f'D: mean per-day AUC gain {g.mean():+.4f} 90% [{np.percentile(gb, 5):+.4f}, {np.percentile(gb, 95):+.4f}] ({(g > 0).sum()}/{len(ud)} days)'
      f' | pnl diff {x.sum():+.2f} [{np.percentile(db, 5):+.2f}, {np.percentile(db, 95):+.2f}]')
