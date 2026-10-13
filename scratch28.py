"""4bt (research.md): v9 vs v9 + launch-metadata features, bot-like folds 09-20..10-11.
Baseline = cached v9 P/H from scratch27 (same fold construction)."""
import glob, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
DOMAINS = ['ipfs.io', 'metadata.j7tracker.io', 'meta.uxento.io', 'm.rapidlaunch.io', 'usepaid.app',
           'pump.mypinata.cloud', 'md.sdfgsdfsdf.uk', 'www.agencypad.fun']
L_COLS = ['l_url_ipfs', 'l_url_code', 'l_gas_used', 'l_n_instr', 'l_lookup_r', 'l_lookup_w', 'l_creation_ix', 'l_cashback',
          'l_token2022', 'l_gp_max', 'l_tip_sum', 'l_n_tx', 'l_sym_mig24h', 'l_name_mig24h', 'l_sym_len', 'l_name_len']


def launch_features(mints, mt):
    """mints: tokens needing features; mt: Series mint -> migration time. Creation-row fields plus copycat counts
    over tokens that migrated in [mt_i - 24 h, mt_i - 60 s] (migration time, not creation time: no future knowledge)."""
    cre = pd.read_csv(f'{S.DATA}/pumpfun_token_creation.csv',
                      usecols=['mint', 'name', 'symbol', 'url', 'gas_used', 'amount_of_instructions', 'amount_of_lookup_reads',
                               'amount_of_lookup_writes', 'creation_ix_index', 'is_cashback_enabled', 'token_program',
                               'bundle_structure']).drop_duplicates('mint').set_index('mint')
    mig = pd.read_csv(f'{S.DATA}/pfamm_migrations.csv', usecols=['mint', 'mt']).sort_values('mt').drop_duplicates('mint')
    c = cre.reindex(mints)
    dom = c.url.astype(str).str.extract(r'https?://([^/]+)')[0]
    code = dom.map({d: i for i, d in enumerate(DOMAINS)})
    out = pd.DataFrame(index=c.index)
    out['l_url_ipfs'] = (dom == 'ipfs.io').astype(float)
    out['l_url_code'] = code.fillna(8).where(c.url.notna(), 9).astype(float)
    out['l_gas_used'] = c.gas_used.astype(float)
    out['l_n_instr'] = c.amount_of_instructions.astype(float)
    out['l_lookup_r'] = c.amount_of_lookup_reads.astype(float)
    out['l_lookup_w'] = c.amount_of_lookup_writes.astype(float)
    out['l_creation_ix'] = c.creation_ix_index.astype(float)
    out['l_cashback'] = c.is_cashback_enabled.astype(float)
    out['l_token2022'] = c.token_program.astype(str).str.startswith('Tokenz').astype(float)
    bs = c.bundle_structure.fillna('').astype(str)
    out['l_gp_max'] = bs.apply(lambda x: max([int(v) for v in re.findall(r'GP:(\d+)', x)], default=0)).astype(float)
    out['l_tip_sum'] = bs.apply(lambda x: sum(int(v) for v in re.findall(r'T:[^:\s]+:(\d+)', x))).astype(float)
    out['l_n_tx'] = bs.apply(lambda x: len(set(re.findall(r'(?:^|\s)(\d+)(?:GP|GL|C\d|ATA|B:|T:)', x)))).astype(float)
    norm = lambda s: s.astype(str).str.upper().str.strip()
    out['l_sym_len'] = c.symbol.astype(str).str.len().astype(float)
    out['l_name_len'] = c.name.astype(str).str.len().astype(float)
    mig = mig.join(cre[['symbol', 'name']], on='mint')
    t_i = mt.reindex(c.index).values.astype(float)
    for col, name in (('symbol', 'l_sym_mig24h'), ('name', 'l_name_mig24h')):
        key_all = norm(mig[col].fillna(''))
        groups = {k: v for k, v in mig.mt.astype(float).groupby(key_all.values)}
        key_i = norm(c[col].fillna(''))
        res = []
        for k, t, m in zip(key_i.values, t_i, c.index):
            arr = groups.get(k)
            if arr is None or k == '' or np.isnan(t):
                res.append(0.0); continue
            a = arr.values
            n = np.searchsorted(a, t - 60, side='right') - np.searchsorted(a, t - 86400, side='left')
            res.append(float(n))
        out[name] = res
    return out


FILES = [f for f in sorted(glob.glob('data_archive/*.csv')) if f <= 'data_archive/train_window_2026-09-12_to_10-11.csv']
L = pd.concat([pd.read_csv(f) for f in FILES]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[L.day <= LAST].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
LF = launch_features(A.mint.values, A.set_index('mint').mt)
for c in L_COLS:
    A[c] = A.mint.map(LF[c]).values
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
BASE = S.feature_columns(A)
CAND = BASE + L_COLS
print(f'labels {lo_all}..{hi_all}, base {len(BASE)}, candidate {len(CAND)}', flush=True)
print(A[L_COLS].describe().T[['mean', '50%', 'max']].round(3).to_string(), flush=True)
Bc = pd.read_parquet('cache/oof_v9_PH_0920_1011.parquet')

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
    b = Bc[Bc.day == day].set_index('mint').loc[val.mint]
    if day == FIRST:
        print('cached v9 reproduced:', np.allclose(S.fit_level(trn, val, BASE, 3), b.P3.values), flush=True)
    o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
    for k in LEVELS:
        o[f'b{k}'], o[f'bH{k}'] = b[f'P{k}'].values, b[f'H{k}'].values
        o[f'n{k}'] = S.fit_level(trn, val, CAND, k)
        o[f'nH{k}'] = S.fit_miss(trn, val, CAND, k)
        o[f'base{k}'] = b[f'base{k}'].values
    rows.append(o)
    print(day, 'done', flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/oof_launch_0920_1011.parquet')

days = R.day.values
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud]) for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'  tp {k}: v9 {roc_auc_score(y, R[f"b{k}"]):.4f}  +launch {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
lv = np.array(LEVELS, float)
old = days < '2026-10-04'
for t, name in (('b', 'v9'), ('n', '+launch')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    Hk = R[[f'{t}H{k}' if t == 'n' else f'bH{k}' for k in LEVELS]].values
    tp = S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hk)
    pnl = S.pnl(tp, R.max_x.values, R.final_x.values)
    buy = tp > 0
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<8} trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  pnl old {pnl[old].sum():+7.1f}  fresh {pnl[~old].sum():+7.1f}  all {pnl.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}')
