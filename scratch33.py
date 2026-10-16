"""4ck (research.md): v10 vs v10 + new tape-column features N, bot-like folds 09-20..10-11, 30-day window, latest tapes.
Both arms are fitted in this script on the same folds; folds are cached per (arm, day)."""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
EARLIEST = '2026-08-31'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
N_COLS = ['n_p_multisig', 'n_p_gas_buy', 'n_c_multisig', 'n_c_tip', 'n_c_gas_last60', 'n_f_last60', 'n_f_last60_frac',
          'n_f_buy_share', 'n_f_nwallet', 'n_f_gas', 'n_f_tip', 'n_m_sol', 'n_m_fee']
OUT = 'cache/newcols'
os.makedirs(OUT, exist_ok=True)


def new_features(day, mints):
    f = pd.DataFrame(index=pd.Index(sorted(mints), name='mint'))
    a = pd.read_parquet(S.tape(day, 'pumpswap_all_swaps'), columns=['mint', 'direction', 'base_token', 'num_signatures', 'provided_gas_fee', 'ts_rel'])
    a = a[a.mint.isin(mints) & a.ts_rel.between(0, 60)]
    raw = a.direction.str.upper().str.startswith('B')
    a['buy'] = np.where(a.base_token == S.WSOL, ~raw, raw)
    f['n_p_multisig'] = (a.num_signatures >= 2).groupby(a.mint).mean()
    f['n_p_gas_buy'] = np.log1p(a[a.buy].groupby('mint').provided_gas_fee.median())
    c = pd.read_parquet(S.tape(day, 'pumpfun_all_swaps'), columns=['mint', 'wallet', 'direction', 'failed', 'num_signatures', 'tip_index',
                                                                   'provided_gas_fee', 'ts_rel'])
    c = c[c.mint.isin(mints) & (c.ts_rel <= 0)]
    c['buy'] = c.direction.str.lower().str.startswith('b')
    ok, fl = c[c.failed == 0], c[c.failed != 0]
    f['n_c_multisig'] = (ok.num_signatures >= 2).groupby(ok.mint).mean()
    ob = ok[ok.buy]
    f['n_c_tip'] = (ob.tip_index >= 0).groupby(ob.mint).mean()
    f['n_c_gas_last60'] = np.log1p(ob[ob.ts_rel >= -60].groupby('mint').provided_gas_fee.median())
    nfl = fl.groupby('mint').size().reindex(f.index).fillna(0.0)
    last = fl[fl.ts_rel >= -60].groupby('mint').size().reindex(f.index).fillna(0.0)
    f['n_f_last60'] = np.log1p(last)
    f['n_f_last60_frac'] = (last / nfl).where(nfl > 0)
    f['n_f_buy_share'] = fl.buy.groupby(fl.mint).mean()
    f['n_f_nwallet'] = np.log1p(fl.groupby('mint').wallet.nunique().reindex(f.index).fillna(0.0))
    f['n_f_gas'] = np.log1p(fl.groupby('mint').provided_gas_fee.median())
    f['n_f_tip'] = (fl.tip_index >= 0).groupby(fl.mint).mean()
    return f


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
fc = 'cache/feat_0831_1011_1016tapes.parquet'
if os.path.exists(fc):
    feat = pd.read_parquet(fc)
else:
    feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
    feat.to_parquet(fc)
nc = 'cache/feat_newcols_0831_1011.parquet'
if os.path.exists(nc):
    NF = pd.read_parquet(nc)
else:
    NF = pd.concat([new_features(d, set(g.mint)) for d, g in L.groupby('day')])
    mig = pd.read_csv(f'{S.DATA}/pfamm_migrations.csv', usecols=['mint', 'mt', 'sol_amount', 'pool_migration_fee'])
    mig = mig.sort_values('mt').drop_duplicates('mint').set_index('mint')
    NF['n_m_sol'] = mig.sol_amount.reindex(NF.index) / 1e9
    NF['n_m_fee'] = mig.pool_migration_fee.reindex(NF.index) / 1e9
    NF.to_parquet(nc)
A = S.prep(L, cre, feat)
for col in N_COLS:
    A[col] = A.mint.map(NF[col]).values
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = S.feature_columns(A)
BASE = [c for c in BASE if c not in N_COLS]
ARMS = {'base': BASE, 'new': BASE + N_COLS}
print(f'labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, base {len(BASE)}, new {len(BASE) + len(N_COLS)}', flush=True)
print(A[N_COLS].describe().T[['count', 'mean', '50%', 'max']].round(3).to_string(), flush=True)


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


def load_arm(arm):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{OUT}/{arm}_*.parquet'))], ignore_index=True)


def v10_tp(R):
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


Ra, Rb = load_arm('base'), load_arm('new')
dd = Ra.day.values
ud = sorted(set(dd))
assert (Ra.mint.values == Rb.mint.values).all()
auc = {nm: np.array([[roc_auc_score((R.max_x.values[dd == d] >= k).astype(int), R[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
       for nm, R in (('base', Ra), ('new', Rb))}
diff = (auc['new'] - auc['base']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\nper-level mean per-day AUC:', ' '.join(f'tp{k} {auc["base"][:, i].mean():.4f}->{auc["new"][:, i].mean():.4f}' for i, k in enumerate(LEVELS)))
print(f'mean per-day AUC gain {diff.mean():+.4f}  90% [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
old = dd < '2026-10-04'
pp = {}
for nm, R in (('base', Ra), ('new', Rb)):
    tp = v10_tp(R)
    p = S.pnl(tp, R.max_x.values, R.final_x.values)
    pp[nm] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    print(f'{nm:<5} trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  pnl 09-20..10-03 {p[old].sum():+6.1f}  '
          f'10-04..10-11 {p[~old].sum():+6.1f}  all {p.sum():+6.1f}  days>0 {(pp[nm] > 0).sum()}/{len(ud)}')
dpb = [(pp['new'] - pp['base'])[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
print(f'pnl difference {pp["new"].sum() - pp["base"].sum():+.1f}  90% [{np.percentile(dpb, 5):+.1f}, {np.percentile(dpb, 95):+.1f}]')
