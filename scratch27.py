"""4bq (research.md): v9 P and H over bot-like folds 09-20..10-11, then three exit-level rules vs v9 on the same predictions."""
import glob, os, numpy as np, pandas as pd
import solution as S

FIRST, LAST, LEVELS, COST = '2026-09-20', '2026-10-11', S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
OUT = 'cache/oof_v9_PH_0920_1011.parquet'

if not os.path.exists(OUT):
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
    L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
    L = L[L.day <= LAST].sort_values(['mt', 'mint'], kind='stable')
    _, _, cre = S.load()
    feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
    A = S.prep(L, cre, feat)
    lo_all, hi_all = A.day.min(), A.day.max()
    P = S.wallet_participation(lo=lo_all, hi=hi_all)
    C = S.curve_participation(lo=lo_all, hi=hi_all)
    codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
    P['w'], C['w'] = codes[:len(P)], codes[len(P):]
    COLS = S.feature_columns(A)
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
        o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
        for k in LEVELS:
            o[f'P{k}'] = S.fit_level(trn, val, COLS, k)
            o[f'H{k}'] = S.fit_miss(trn, val, COLS, k)
            o[f'base{k}'] = (trn.max_x >= k).mean()
        rows.append(o)
        print(day, 'done', flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT)

R = pd.read_parquet(OUT)
lv = np.array(LEVELS, float)
Praw = R[[f'P{k}' for k in LEVELS]].values
Hk = R[[f'H{k}' for k in LEVELS]].values
base = R[[f'base{k}' for k in LEVELS]].values


def decide_v9(Pk):
    Pm = np.minimum.accumulate(Pk, axis=1)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * Hk)


def rule_a():
    Pm = np.minimum.accumulate(Praw, axis=1)
    ev3 = Pm[:, 0] * (3 - 1 - COST) + (1 - Pm[:, 0]) * Hk[:, 0]
    return np.where(ev3 > 0.2, 3.0, 0.0)


def rule_b():
    Ps = Praw.copy()
    Ps[:, 1:] = 0.7 * Praw[:, 1:] + 0.3 * base[:, 1:]
    return decide_v9(Ps)


def rule_c():
    Pm = np.minimum.accumulate(Praw, axis=1)
    ev = Pm * (lv - 1 - COST) + (1 - Pm) * Hk
    margin = np.array([0.2, 0.4, 0.4, 0.4])
    ok = ev > margin
    evm = np.where(ok, ev, -np.inf)
    return np.where(ok.any(axis=1), lv[evm.argmax(axis=1)], 0.0)


days = R.day.values
old, fresh = days < '2026-10-04', days >= '2026-10-04'
rules = {'v9': decide_v9(Praw), '(a) tp3 only': rule_a(), '(b) shrink k>=4': rule_b(), '(c) margin 0.4 k>=4': rule_c()}
pn = {n: S.pnl(tp, R.max_x.values, R.final_x.values) for n, tp in rules.items()}
dp = {n: pd.Series(p).groupby(days).sum() for n, p in pn.items()}
print(f'\n{"rule":<22}{"trades":>7}{"hit":>7}{"pnl old":>9}{"pnl fresh":>10}{"pnl all":>9}  {"vs v9 all, 90% day-bootstrap":>30}  days>0')
rng = np.random.default_rng(0)
for n, tp in rules.items():
    b = tp > 0
    hit = (R.max_x.values[b] >= tp[b]).mean()
    d = (dp[n] - dp['v9']).values
    boot = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(2000)]
    ci = '' if n == 'v9' else f'{d.sum():+6.1f} [{np.percentile(boot, 5):+6.1f}, {np.percentile(boot, 95):+6.1f}]'
    print(f'{n:<22}{b.sum():>7}{hit:>7.3f}{pn[n][old].sum():>+9.1f}{pn[n][fresh].sum():>+10.1f}{pn[n].sum():>+9.1f}  {ci:>30}  {(dp[n] > 0).sum()}/{len(dp[n])}')
print('\nper day:')
print(pd.DataFrame(dp).round(1).T.to_string())
