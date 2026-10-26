"""4da (research.md): v10 vs v10 + q (routing / order urgency / fee spend), bot-like folds, 30-day window.
Stage 1: 09-20..10-11 (default). Both arms refitted here on identical folds; cached per (arm, day) in cache/q/."""
import glob, json, os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
EARLIEST, FREEZE_LO, FREEZE_HI = '2026-08-31', '2026-08-31', '2026-09-19'
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/q'
os.makedirs(OUT, exist_ok=True)
PCOLS = ['mint', 'ts_rel', 'direction', 'base_token', 'sol', 'parent_program', 'is_exact_quote', 'quote_token_amount',
         'quote_token_amount_limit', 'top_level_transfers_json']
CCOLS = ['mint', 'ts_rel', 'direction', 'failed', 'sol', 'parent_program', 'max_amount_in', 'quote_coin_amount',
         'transaction_version', 'lookup_tables', 'holder_rewards_bps', 'top_level_transfers_json']


def read_day(day, mints):
    a = pd.read_parquet(S.tape(day, 'pumpswap_all_swaps'), columns=PCOLS)
    a = a[a.mint.isin(mints) & a.ts_rel.between(0, 60)].reset_index(drop=True)
    raw = a.direction.astype(str).str.upper().str.startswith('B')
    a['raw_buy'] = raw
    a['buy'] = np.where(a.base_token == S.WSOL, ~raw, raw)
    c = pd.read_parquet(S.tape(day, 'pumpfun_all_swaps'), columns=CCOLS)
    rew = (c[c.mint.isin(mints)].holder_rewards_bps.fillna(0) > 0).groupby(c.mint).any()
    c = c[c.mint.isin(mints) & (c.failed == 0) & c.ts_rel.between(-600, 0)].reset_index(drop=True)
    c['buy'] = c.direction.astype(str).str.lower().str.startswith('b')
    return a, c, rew


def fee_sol(js, sol):
    out = np.zeros(len(sol))
    for i, (s, v) in enumerate(zip(js, sol)):
        if s is None or s == '[]':
            continue
        cap = 0.5 * v * 1e9
        out[i] = sum(x for x in (int(t['lamports']) for t in json.loads(s)) if x < cap) / 1e9
    return out


def routing(t, progs, pre, f):
    b = t[t.buy]
    vol = b.groupby('mint').sol.sum()
    prog = b.parent_program.fillna('NULL')
    f[f'q_{pre}_direct'] = b.sol.where(b.parent_program.isna(), 0.0).groupby(b.mint).sum() / vol.where(vol > 0)
    for i, p in enumerate(progs, 1):
        f[f'q_{pre}_prog{i}'] = b.sol.where(prog == p, 0.0).groupby(b.mint).sum() / vol.where(vol > 0)
    f[f'q_{pre}_nprog'] = t.groupby('mint').parent_program.nunique()
    pv = b.groupby([b.mint, prog]).sol.sum()
    f[f'q_{pre}_hhi'] = (pv ** 2).groupby(level=0).sum() / vol.where(vol > 0) ** 2


def q_features(day, mints, progs):
    a, c, rew = read_day(day, mints)
    f = pd.DataFrame(index=pd.Index(sorted(mints), name='mint'))
    routing(a, progs, 'p', f)
    routing(c, progs, 'c', f)
    # B. order type and urgency
    ab = a[a.buy]
    f['q_p_exact'] = ab.is_exact_quote.groupby(ab.mint).mean()
    q, lim = a.quote_token_amount.astype(float), a.quote_token_amount_limit.astype(float)
    tol = np.where(a.raw_buy, lim / q - 1, 1 - lim / q)
    a['tol'] = np.clip(pd.Series(tol).replace([np.inf, -np.inf], np.nan), 0, 10)
    ab, asl = a[a.buy], a[~a.buy]
    f['q_p_tol_buy'] = ab.groupby('mint').tol.median()
    f['q_p_tol_big'] = (ab.tol > 0.10).groupby(ab.mint).mean()
    f['q_p_tol_sell'] = asl.groupby('mint').tol.median()
    cb = c[c.buy]
    mx = cb.max_amount_in.astype(float)
    unset = mx.isna() | (mx == 0)
    f['q_c_unset'] = unset.groupby(cb.mint).mean()
    ct = (mx / cb.quote_coin_amount.astype(float) - 1).replace([np.inf, -np.inf], np.nan)
    f['q_c_tol_buy'] = ct[~unset].groupby(cb.mint[~unset]).median()
    f['q_c_legacy'] = (c.transaction_version == -1).groupby(c.mint).mean()
    f['q_c_lut'] = c.lookup_tables.notna().groupby(c.mint).mean()
    f['q_rewards'] = rew.reindex(f.index).fillna(False).astype(float)
    # C. fee spend
    for pre, t in (('p', ab), ('c', cb)):
        fs = fee_sol(t.top_level_transfers_json.tolist(), t.sol.astype(float).values)
        sh = pd.Series(fs / np.where(t.sol.values > 0, t.sol.values, np.nan), index=t.index)
        f[f'q_{pre}_fee_med'] = sh.groupby(t.mint).median()
        f[f'q_{pre}_fee_big'] = (sh > 0.01).groupby(t.mint).mean()
        f[f'q_{pre}_fee_sum'] = np.log1p(pd.Series(fs, index=t.index).groupby(t.mint).sum())
    return f.replace([np.inf, -np.inf], np.nan)


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[(L.day >= EARLIEST) & (L.day <= LAST)].sort_values(['mt', 'mint'], kind='stable')

pf = f'{OUT}/programs.json'
if os.path.exists(pf):
    PROGS = json.load(open(pf))
else:
    cnt = pd.Series(dtype=float)
    for d, g in L[(L.day >= FREEZE_LO) & (L.day <= FREEZE_HI)].groupby('day'):
        a, c, _ = read_day(d, set(g.mint))
        cnt = cnt.add(pd.concat([a.parent_program, c.parent_program]).dropna().value_counts(), fill_value=0)
    PROGS = cnt.sort_values(ascending=False).index[:6].tolist()
    json.dump(PROGS, open(pf, 'w'))
print('frozen programs:', PROGS, flush=True)

qc = f'{OUT}/feat_q_{EARLIEST[5:]}_{LAST[5:]}.parquet'
if os.path.exists(qc):
    QF = pd.read_parquet(qc)
else:
    QF = pd.concat([q_features(d, set(g.mint), PROGS) for d, g in L.groupby('day')])
    QF.to_parquet(qc)
Q_COLS = list(QF.columns)
assert len(Q_COLS) == 33, len(Q_COLS)

_, _, cre = S.load()
feat = pd.read_parquet('cache/feat_0831_1011_1016tapes.parquet')
A = S.prep(L, cre, feat)
for col in Q_COLS:
    A[col] = A.mint.map(QF[col]).values
P = S.wallet_participation(lo=EARLIEST, hi=LAST)
C = S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = [c for c in S.feature_columns(A) if c not in Q_COLS]
ARMS = {'base': BASE, 'q': BASE + Q_COLS}
print(f'labels {A.day.min()}..{A.day.max()}, {len(A)} tokens, base {len(BASE)}, q {len(BASE) + len(Q_COLS)}', flush=True)
print(A[Q_COLS].describe().T[['count', 'mean', '50%', 'max']].round(4).to_string(), flush=True)


def fold(day):                                             # identical to scratch33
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
    return pd.concat([pd.read_parquet(f'{OUT}/{arm}_{d}.parquet') for d in days], ignore_index=True)


def v10_tp(R):
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


Ra, Rb = load_arm('base'), load_arm('q')
dd = Ra.day.values
ud = sorted(set(dd))
assert (Ra.mint.values == Rb.mint.values).all()
auc = {nm: np.array([[roc_auc_score((R.max_x.values[dd == d] >= k).astype(int), R[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
       for nm, R in (('base', Ra), ('q', Rb))}
diff = (auc['q'] - auc['base']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\nper-level mean per-day AUC:', ' '.join(f'tp{k} {auc["base"][:, i].mean():.4f}->{auc["q"][:, i].mean():.4f}' for i, k in enumerate(LEVELS)))
print(f'mean per-day AUC gain {diff.mean():+.4f}  90% [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
old = dd < '2026-10-04'
pp = {}
for nm, R in (('base', Ra), ('q', Rb)):
    tp = v10_tp(R)
    p = S.pnl(tp, R.max_x.values, R.final_x.values)
    pp[nm] = pd.Series(p).groupby(dd).sum().values
    buy = tp > 0
    print(f'{nm:<5} trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  pnl 09-20..10-03 {p[old].sum():+6.1f}  '
          f'10-04..10-11 {p[~old].sum():+6.1f}  all {p.sum():+6.1f}  days>0 {(pp[nm] > 0).sum()}/{len(ud)}')
dpb = [(pp['q'] - pp['base'])[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
print(f'pnl difference {pp["q"].sum() - pp["base"].sum():+.1f}  90% [{np.percentile(dpb, 5):+.1f}, {np.percentile(dpb, 95):+.1f}]')
