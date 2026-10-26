"""4dc (research.md): fresh-day re-test 10-12..10-23 of q (4da/4db) and N (4ck/4cm) vs v10, bot-like folds, current tapes.
Feature functions are taken unchanged from scratch38.py (q) and scratch33.py (N); three arms refitted per fold, cached in cache/q2/."""
import glob, json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

for src in ('scratch38.py', 'scratch33.py'):                 # function definitions only (everything before the data loading)
    exec(open(src).read().split('\nL = pd.concat')[0])
FIRST, LAST, LEVELS, COST = '2026-10-12', '2026-10-23', S.LEVELS, S.COST
EARLIEST = '2026-09-12'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/q2'
os.makedirs(OUT, exist_ok=True)
PROGS = json.load(open('cache/q/programs.json'))
N_COLS = ['n_p_multisig', 'n_p_gas_buy', 'n_c_multisig', 'n_c_tip', 'n_c_gas_last60', 'n_f_last60', 'n_f_last60_frac',
          'n_f_buy_share', 'n_f_nwallet', 'n_f_gas', 'n_f_tip', 'n_m_sol', 'n_m_fee']

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
fc = f'{OUT}/feat_base.parquet'
if not os.path.exists(fc):
    S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator).to_parquet(fc)
feat = pd.read_parquet(fc)
qc, nc = f'{OUT}/feat_q.parquet', f'{OUT}/feat_n.parquet'
if not os.path.exists(qc):
    pd.concat([q_features(d, set(g.mint), PROGS) for d, g in L.groupby('day')]).to_parquet(qc)
if not os.path.exists(nc):
    NF = pd.concat([new_features(d, set(g.mint)) for d, g in L.groupby('day')])
    mig = pd.read_csv(f'{S.DATA}/pfamm_migrations.csv', usecols=['mint', 'mt', 'sol_amount', 'pool_migration_fee'])
    mig = mig.sort_values('mt').drop_duplicates('mint').set_index('mint')
    NF['n_m_sol'] = mig.sol_amount.reindex(NF.index) / 1e9
    NF['n_m_fee'] = mig.pool_migration_fee.reindex(NF.index) / 1e9
    NF.to_parquet(nc)
QF, NF = pd.read_parquet(qc), pd.read_parquet(nc)
Q_COLS = list(QF.columns)
assert len(Q_COLS) == 33 and list(NF.columns) == N_COLS
A = S.prep(L, cre, feat)
for col in Q_COLS:
    A[col] = A.mint.map(QF[col]).values
for col in N_COLS:
    A[col] = A.mint.map(NF[col]).values
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = [c for c in S.feature_columns(A) if c not in Q_COLS + N_COLS]
ARMS = {'base': BASE, 'q': BASE + Q_COLS, 'n': BASE + N_COLS}
print(f'labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, base {len(BASE)}, q {len(ARMS["q"])}, n {len(ARMS["n"])}', flush=True)


def fold(day):                                             # identical to scratch33/38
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


days = sorted(d for d in A.day.unique() if d >= FIRST)
for day in days:
    if all(os.path.exists(f'{OUT}/{a}_{day}.parquet') for a in ARMS):
        continue
    trn, val = fold(day)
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


def load_arm(arm):
    return pd.concat([pd.read_parquet(f'{OUT}/{arm}_{d}.parquet') for d in days], ignore_index=True)


R = {a: load_arm(a) for a in ARMS}
dd = R['base'].day.values
ud = sorted(set(dd))
auc = {a: np.array([[roc_auc_score((r.max_x.values[dd == d] >= k).astype(int), r[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
       for a, r in R.items()}
pp = {}
for a, r in R.items():
    assert (r.mint.values == R['base'].mint.values).all()
    tp = v10_tp(r)
    p = S.pnl(tp, r.max_x.values, r.final_x.values)
    pp[a] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    print(f'{a:<5} AUC ' + ' '.join(f'tp{k} {auc[a][:, i].mean():.4f}' for i, k in enumerate(LEVELS)) +
          f' | trades {buy.sum():3d} hit {(r.max_x.values[buy] >= tp[buy]).mean() if buy.any() else float("nan"):.3f} pnl {p.sum():+6.2f} days>0 {(pp[a] > 0).sum()}/{len(ud)}')
rng = np.random.default_rng(0)
for a in ('q', 'n'):
    g = (auc[a] - auc['base']).mean(axis=1)
    gb = [g[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
    x = pp[a] - pp['base']
    db = [x[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
    print(f'{a}: mean per-day AUC gain {g.mean():+.4f} 90% [{np.percentile(gb, 5):+.4f}, {np.percentile(gb, 95):+.4f}] ({(g > 0).sum()}/{len(ud)} days)'
          f' | pnl diff {x.sum():+.2f} [{np.percentile(db, 5):+.2f}, {np.percentile(db, 95):+.2f}]')
