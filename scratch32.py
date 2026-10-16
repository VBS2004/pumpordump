"""Exploration (not a test), 4cj: decision-layer ideas from public notebooks on top of v10, cached v9 components 09-20..10-11.
A: ensemble-disagreement penalty EV_k - u * std_k(lgb, et, cb) * (k - 1.3).  B: P3 gate (no buy if P3 < g)."""
import numpy as np, pandas as pd
import solution as S
A = pd.read_parquet('cache/oof_v9_PH_0920_1011.parquet')
B = pd.read_parquet('cache/oof_components_0920_1011.parquet').set_index(['day', 'mint']).loc[list(zip(A.day, A.mint))].reset_index()
lv = np.array(S.LEVELS, float)
P = A[[f'P{k}' for k in S.LEVELS]].values
print('P = mean(lgb, et, cb0)?', np.allclose(P[:, 0], (B.lgb3 + B.et3 + B.cb0_3).values / 3, atol=1e-6))
SD = np.column_stack([np.std(B[[f'lgb{k}', f'et{k}', f'cb0_{k}']].values, axis=1) for k in S.LEVELS])
H = A[[f'H{k}' for k in S.LEVELS]].values
base = A[[f'base{k}' for k in S.LEVELS]].values
Ps = P.copy(); Ps[:, 1:] = S.SHRINK * Ps[:, 1:] + (1 - S.SHRINK) * base[:, 1:]; Ps = np.minimum.accumulate(Ps, axis=1)
EV = Ps * (lv - 1.3) + (1 - Ps) * H
days = A.day.values; old = days < '2026-10-04'
def show(name, tp):
    p = S.pnl(tp, A.max_x.values, A.final_x.values); b = tp > 0; dp = pd.Series(p).groupby(days).sum()
    print(f'{name:<22} trades {b.sum():4d} hit {(A.max_x.values[b] >= tp[b]).mean():.3f}  pnl 09-20..10-03 {p[old].sum():+6.1f}  10-04..10-11 {p[~old].sum():+6.1f}  all {p.sum():+6.1f}  days>0 {(dp>0).sum()}/22  by tp',
          {int(k): round(p[tp == k].sum(), 1) for k in lv if (tp == k).any()})
show('v10', S.decide(EV))
for u in (0.5, 1, 2, 3):
    show(f'A disagreement u={u}', S.decide(EV - u * SD * (lv - 1.3)))
for g in (0.25, 0.30, 0.35, 0.40):
    show(f'B P3 gate g={g}', np.where(P[:, 0] >= g, S.decide(EV), 0.0))
