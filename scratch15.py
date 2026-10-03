"""Margin re-test on v5 out-of-fold predictions (research.md 4ag.1)."""
import numpy as np, pandas as pd

COST, LEVELS, BASE_M = 0.3, [3, 4, 5, 7], 0.2
R = pd.read_parquet('cache/oof_ensemble.parquet')
days, m_, f_ = R.day.values, R.max_x.values, R.final_x.values
lv = np.array(LEVELS, float)
P = np.minimum.accumulate(R[[f'e{k}' for k in LEVELS]].values, axis=1)
H = R[[f'H{k}' for k in LEVELS]].values
ev = P * (lv - 1 - COST) + (1 - P) * H
best = ev.argmax(1)


def daily(margin):
    tp = np.where(ev.max(1) > margin, lv[best], 0.0)
    pnl = np.where(tp <= 0, 0.0, np.where(m_ >= tp, tp - 1 - COST, np.maximum(f_ - 1 - COST, -1.0)))
    return pd.Series(pnl).groupby(days).sum(), int((tp > 0).sum()), tp


base, nb, tpb = daily(BASE_M)
rng = np.random.default_rng(0)
ud = base.index.values
idx = [rng.integers(0, len(ud), len(ud)) for _ in range(2000)]
print(f'{"margin":>6}{"trades":>7}{"pnl":>8}{"days>0":>8}{"pnl - pnl@0.2":>15}{"90% interval":>22}{"realized/trade":>16}')
for m in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3):
    dp, n, tp = daily(m)
    d = (dp - base).values
    lo, hi = np.percentile([d[i].sum() for i in idx], [5, 95])
    buy = tp > 0
    real = (dp.sum() / n) if n else 0
    print(f'{m:6.2f}{n:7d}{dp.sum():8.1f}{int((dp > 0).sum()):>5}/14{d.sum():15.1f}{f"[{lo:+.1f}, {hi:+.1f}]":>22}{real:16.3f}')
