"""Score the Kaggle window dose-response (research.md 4dr): each longer window vs W30, outputs in runs/kexp/out/.
Usage: .venv/bin/python score_kexp.py"""
import glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

OUT, LEVELS, COST = 'runs/kexp/out', S.LEVELS, S.COST
ARMS = ['W30', 'W45', 'W60', 'WALL']
days = sorted(set.intersection(*(set(os.path.basename(f)[len(a) + 1:-8] for f in glob.glob(f'{OUT}/{a}_*.parquet')) for a in ARMS)))
print(f'{len(days)} days with all arms: {days[:1]}..{days[-1:]}')


def load(arm):
    r = pd.concat([pd.read_parquet(f'{OUT}/{arm}_{d}.parquet') for d in days], ignore_index=True)
    for k in LEVELS:
        r[f'P{k}'] = (r[f'lgb{k}'] + r[f'et{k}'] + r[[f'cb{s}_{k}' for s in range(3)]].mean(axis=1)) / 3
    return r


def v10_tp(R):                                             # as in scratch40/41
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


UARMS = [u for u in ('U30', 'U45', 'U60', 'UALL') if all(os.path.exists(f'{OUT}/{u}_{d}.parquet') for d in days)]   # 4du
R = {a: load(a) for a in ARMS + UARMS}
dd = R['W30'].day.values
ud = sorted(set(dd))
auc, pp = {}, {}
for a, r in R.items():
    assert (r.mint.values == R['W30'].mint.values).all()
    auc[a] = np.array([[roc_auc_score((r.max_x.values[dd == d] >= k).astype(int), r[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
    tp = v10_tp(r)
    p = S.pnl(tp, r.max_x.values, r.final_x.values)
    pp[a] = pd.Series(p).groupby(dd).sum().reindex(ud).values
    buy = tp > 0
    print(f'{a:<5} AUC ' + ' '.join(f'tp{k} {auc[a][:, i].mean():.4f}' for i, k in enumerate(LEVELS)) +
          f' | trades {buy.sum():3d} hit {(r.max_x.values[buy] >= tp[buy]).mean() if buy.any() else float("nan"):.3f} pnl {p.sum():+6.2f} days>0 {(pp[a] > 0).sum()}/{len(ud)}')
rng = np.random.default_rng(0)
COMP = [('W45', 'W30'), ('W60', 'W30'), ('WALL', 'W30'), ('W60', 'W45'), ('WALL', 'W60')]
COMP += [(u, 'W30') for u in UARMS] + [(u, 'W' + u[1:]) for u in UARMS if u != 'U30']
for a, b in COMP:
    g = (auc[a] - auc[b]).mean(axis=1)
    gb = [g[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
    x = pp[a] - pp[b]
    db = [x[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
    glo = np.percentile(gb, 5)
    print(f'{a} vs {b}: mean per-day AUC gain {g.mean():+.4f} 90% [{glo:+.4f}, {np.percentile(gb, 95):+.4f}] ({(g > 0).sum()}/{len(ud)} days)'
          f' | per level ' + ' '.join(f'{v:+.4f}' for v in (auc[a] - auc[b]).mean(axis=0)) +
          f' | pnl diff {x.sum():+.2f} [{np.percentile(db, 5):+.2f}, {np.percentile(db, 95):+.2f}]' +
          (f' -> {"PASS" if glo > 0 and x.sum() >= -5 else "FAIL"}' if b == 'W30' else ''))
