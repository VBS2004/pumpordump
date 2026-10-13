"""4by (research.md): v9 vs v9 + first-minute seller track-record features, bot-like folds 09-20..10-11.
Baseline = cached v9 P/H from scratch27 (same fold construction)."""
import glob, re, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
DOMAINS = ['ipfs.io', 'metadata.j7tracker.io', 'meta.uxento.io', 'm.rapidlaunch.io', 'usepaid.app',
           'pump.mypinata.cloud', 'md.sdfgsdfsdf.uk', 'www.agencypad.fun']
L_COLS = ['sw_rep_mean', 'sw_smart_share', 'sw_cold_share', 'sw_sell_share_known']


def seller_participation(lo, hi):
    """Per (token, wallet): SOL sold on the pool in the token's first 60 s. Window days only."""
    parts = []
    for day in S.pool_tape_days():
        if day < lo or day > hi:
            continue
        a = pd.read_parquet(S.tape(day, 'pumpswap_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'base_token', 'sol', 'ts_rel'])
        a = a[a.ts_rel.between(0, 60)]
        raw = a.direction.str.upper().str.startswith('B')
        a = a[~np.where(a.base_token == S.WSOL, ~raw, raw)]
        g = a.groupby(['mint', 'signing_wallet']).sol.sum().reset_index()
        g.columns = ['mint', 'w', 'bsol']
        g['day'] = day
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def seller_features(Sp, H, tokens, at_time=None):
    o = S.wallet_outcome(Sp, H, tokens, at_time=at_time)
    q = Sp[Sp.mint.isin(tokens.mint)].merge(tokens[['mint', 'mt']], on='mint')
    q['t'] = (q.mt if at_time is None else pd.Series(at_time, index=q.index)).astype(float)
    q = pd.merge_asof(q.sort_values('t'), H.sort_values('r'), left_on='t', right_on='r', by='w', allow_exact_matches=True)
    known = q.bsol.where(q.cum_n.fillna(0) >= 1, 0).groupby(q.mint).sum() / q.groupby('mint').bsol.sum()
    return pd.DataFrame({'sw_rep_mean': o.w_rep_mean, 'sw_smart_share': o.w_smart_share, 'sw_cold_share': o.w_cold_share,
                         'sw_sell_share_known': known})


FILES = [f for f in sorted(glob.glob('data_archive/*.csv')) if f <= 'data_archive/train_window_2026-09-12_to_10-11.csv']
L = pd.concat([pd.read_csv(f) for f in FILES]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L[L.day <= LAST].sort_values(['mt', 'mint'], kind='stable')
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
Sp = seller_participation(lo_all, hi_all)
codes = pd.factorize(pd.concat([P.w, C.w, Sp.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'], Sp['w'] = codes[:len(P)], codes[len(P):len(P) + len(C)], codes[len(P) + len(C):]
BASE = S.feature_columns(A)
CAND = BASE + L_COLS
print(f'labels {lo_all}..{hi_all}, base {len(BASE)}, candidate {len(CAND)}', flush=True)
print('seller pairs', len(Sp), flush=True)
Bc = pd.read_parquet('cache/oof_v9_PH_0920_1011.parquet')

rows = []
for day in sorted(d for d in A.day.unique() if d >= FIRST):
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d'), lo_all)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    Sf = Sp[(Sp.day >= lo) & (Sp.day <= day)]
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
        sf = seller_features(Sf, H, d[['mint', 'mt']], at_time=at)
        for c in L_COLS:
            d[c] = d.mint.map(sf[c]).values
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
R.to_parquet('cache/oof_sellers_0920_1011.parquet')

days = R.day.values
ud = sorted(set(days))
auc = {t: np.array([[roc_auc_score((R.max_x.values[days == dd] >= k).astype(int), R[f'{t}{k}'].values[days == dd]) for k in LEVELS] for dd in ud]) for t in 'bn'}
diff = (auc['n'] - auc['b']).mean(axis=1)
rng = np.random.default_rng(0)
boot = [diff[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
print('\npooled AUC per level:')
for k in LEVELS:
    y = (R.max_x.values >= k).astype(int)
    print(f'  tp {k}: v9 {roc_auc_score(y, R[f"b{k}"]):.4f}  +sellers {roc_auc_score(y, R[f"n{k}"]):.4f}')
print(f'mean per-day AUC gain: {diff.mean():+.4f}  90% day-bootstrap [{np.percentile(boot, 5):+.4f}, {np.percentile(boot, 95):+.4f}]  days with gain {(diff > 0).sum()}/{len(ud)}')
lv = np.array(LEVELS, float)
old = days < '2026-10-04'
for t, name in (('b', 'v9'), ('n', '+sellers')):
    Pm = np.minimum.accumulate(R[[f'{t}{k}' for k in LEVELS]].values, axis=1)
    Hk = R[[f'{t}H{k}' if t == 'n' else f'bH{k}' for k in LEVELS]].values
    tp = S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hk)
    pnl = S.pnl(tp, R.max_x.values, R.final_x.values)
    buy = tp > 0
    dp = pd.Series(pnl).groupby(days).sum()
    print(f'{name:<8} trades {buy.sum():4d}  hit {(R.max_x.values[buy] >= tp[buy]).mean():.3f}  pnl old {pnl[old].sum():+7.1f}  fresh {pnl[~old].sum():+7.1f}  all {pnl.sum():+7.1f}  days>0 {(dp > 0).sum()}/{len(ud)}')
