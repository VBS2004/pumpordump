"""4ee: B (mean of U1's and viktorparamonov's calibrated P) vs U1 on test days 11-13 onward.
Inputs: runs/kexp/b_out/U30_<day>.parquet (build_kexp.py --u, ONLY30) and vp_<day>.parquet (build_krep.py vp).
Usage: .venv/bin/python score_b.py"""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT, LV, COST, SHRINK = 'runs/kexp/b_out', [3, 4, 5, 7], 1.3, 0.7
days = sorted(os.path.basename(f)[4:14] for f in glob.glob(f'{OUT}/U30_*.parquet') if os.path.exists(f'{OUT}/vp_{os.path.basename(f)[4:14]}.parquet'))
days = [d for d in days if d >= '2026-11-13']
pay = lambda tp, mx, fx: np.where(tp <= 0, 0.0, np.where(mx >= tp, tp - COST, np.maximum(fx - COST, -1.0)))


def rule(P, base, H, margin):                                  # v10 rule
    P = P.copy()
    P[:, 1:] = SHRINK * P[:, 1:] + (1 - SHRINK) * base[:, 1:]
    P = np.minimum.accumulate(P, axis=1)
    ev = P * (np.array(LV) - COST) + (1 - P) * H
    return np.where(ev.max(1) > margin, np.array(LV, float)[ev.argmax(1)], 0.0)


rows, auc = [], {'U1': [], 'B': []}
for d in days:
    u = pd.read_parquet(f'{OUT}/U30_{d}.parquet')
    v = pd.read_parquet(f'{OUT}/vp_{d}.parquet').set_index('mint').reindex(u.mint)
    assert v.P3.notna().all(), d
    assert np.allclose(v.max_x.values, u.max_x.values)
    Pu = np.column_stack([(u[f'lgb{k}'] + u[f'et{k}'] + u[[f'cb{s}_{k}' for s in range(3)]].mean(axis=1)) / 3 for k in LV])
    Pb = (Pu + v[[f'P{k}' for k in LV]].to_numpy()) / 2
    base, H = u[[f'base{k}' for k in LV]].to_numpy(), u[[f'H{k}' for k in LV]].to_numpy()
    mx, fx = u.max_x.values, u.final_x.values
    r = dict(day=d, n=len(u), base3=(mx >= 3).mean())
    for nm, P in (('U1', Pu), ('B', Pb)):
        auc[nm].append([roc_auc_score(mx >= k, P[:, j]) for j, k in enumerate(LV)])
        for mg in (0.2, 0.1):
            tp = rule(P, base, H, mg)
            r[f'{nm}_m{mg}_n'], r[f'{nm}_m{mg}_pnl'] = int((tp > 0).sum()), pay(tp, mx, fx).sum()
        top = np.argsort(-P[:, 0], kind='stable')[:5]
        r[f'{nm}_top5_hit3'] = (mx[top] >= 3).mean()
    r['vp_asrun_n'], r['vp_asrun_pnl'] = int((v.tp > 0).sum()), pay(v.tp.values, mx, fx).sum()
    rows.append(r)
R = pd.DataFrame(rows).set_index('day')
R.loc['TOTAL'] = R.sum(numeric_only=True)
print(R.round(3).to_string())
A = {k: np.array(x) for k, x in auc.items()}
print('mean AUC per level  U1', A['U1'].mean(0).round(4), ' B', A['B'].mean(0).round(4))
g = (A['B'] - A['U1']).mean(1)
rng = np.random.default_rng(0)
bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
lo, hi = np.percentile(bs, [5, 95])
dp = R.loc['TOTAL', 'B_m0.2_pnl'] - R.loc['TOTAL', 'U1_m0.2_pnl']
print(f'{len(days)} days {days[:1]}..{days[-1:]} | B vs U1 per-day AUC gain {g.mean():+.4f} 90% [{lo:+.4f}, {hi:+.4f}] ({(g > 0).sum()}/{len(g)} days)'
      f' | pnl B - U1 (margin 0.2) {dp:+.2f}')
print('RULE (4ee):', 'PASS' if (lo > 0 and dp >= -5 and len(days) >= 6) else 'not passed' + (' (fewer than 6 days)' if len(days) < 6 else ''))
