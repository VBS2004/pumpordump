"""Extended walk-forward, v6 vs v7, test days 09-10 to 10-03 on all archived labels (research.md 4at).
Each fold mimics the bot: training = labelled tokens of at most the 30 days before the test day, minus the last 2 hours;
wallet tapes, wallet records and label-free stats only from the fold's first training day to the test day."""
import glob, numpy as np, pandas as pd
import solution as S

FIRST, LEVELS = '2026-09-10', S.LEVELS
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
A = S.prep(L, cre, feat)
lo_all, hi_all = A.day.min(), A.day.max()
P = S.wallet_participation(lo=lo_all, hi=hi_all)
C = S.curve_participation(lo=lo_all, hi=hi_all)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
print(f'labels {lo_all}..{hi_all}: {len(A)} tokens | pool pairs {len(P):,} | curve pairs {len(C):,}', flush=True)

V7 = S.feature_columns(A)                                                   # 79
V6 = [c for c in V7 if c not in S.CW_COLS] + ['hour', 'dow']                # 78 (v6 set; order of v6 not needed for a fair comparison)
rows = []
for day in sorted(d for d in A.day.unique() if d >= FIRST):
    start = pd.Timestamp(day).timestamp()
    lo = (pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    lo = max(lo, lo_all)
    trn = A[(A.day >= lo) & (A.mt <= start - 7200)].copy()
    val = A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lab = trn[['mint', 'mt', 'max_x']]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    Hp = S.wallet_history(Pf, lab)                                                      # v6: pool-only records
    U = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    Hu = S.wallet_history(U, lab)                                                       # v7: pool + curve records
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        op = S.wallet_outcome(Pf, Hp, d[['mint', 'mt']], at_time=at)
        ou = S.wallet_outcome(Pf, Hu, d[['mint', 'mt']], at_time=at)
        oc = S.wallet_outcome(Cf, Hu, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d['p6_' + c] = d.mint.map(op[c]).values
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
    v6cols = [('p6_' + c if c in OUTC else c) for c in V6]
    o = pd.DataFrame({'day': day, 'ntrain_days': trn.day.nunique(), 'mint': val.mint.values,
                      'max_x': val.max_x.values, 'final_x': val.final_x.values})
    for t, cols in (('v6', v6cols), ('v7', V7)):
        ev, Pm = S.expected_profit(trn, val, cols)
        o[f'{t}_tp'] = S.decide(ev)
        o[f'{t}_pnl'] = S.pnl(o[f'{t}_tp'].values, o.max_x.values, o.final_x.values)
    rows.append(o)
    g = o
    print(f"{day} train days {trn.day.nunique():2d} | v6 {int((g.v6_tp > 0).sum()):3d} trades {g.v6_pnl.sum():+7.2f} | "
          f"v7 {int((g.v7_tp > 0).sum()):3d} trades {g.v7_pnl.sum():+7.2f}", flush=True)
R = pd.concat(rows, ignore_index=True)
R.to_parquet('cache/wf_extended_v6_v7.parquet')

T = R.groupby('day').agg(v6_trades=('v6_tp', lambda x: int((x > 0).sum())), v6=('v6_pnl', 'sum'),
                         v7_trades=('v7_tp', lambda x: int((x > 0).sum())), v7=('v7_pnl', 'sum'))
T['v6_cum'], T['v7_cum'] = T.v6.cumsum(), T.v7.cumsum()
print('\n' + T.round(2).to_string())
for name, m in (('09-10..09-19 (never used for decisions)', T.index < '2026-09-20'), ('09-20..10-03', T.index >= '2026-09-20'), ('all', T.index >= '')):
    t = T[m]
    diff = (t.v7 - t.v6).values
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(2000)]
    print(f'{name:<42} days {len(t):2d} | v6 {t.v6.sum():+7.1f} ({(t.v6 > 0).sum()} days >0) | v7 {t.v7.sum():+7.1f} ({(t.v7 > 0).sum()} days >0) '
          f'| v7-v6 {diff.sum():+6.1f}, 90% day-bootstrap [{np.percentile(boot, 5):+.1f}, {np.percentile(boot, 95):+.1f}]')
