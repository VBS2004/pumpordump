"""Predict the current test day with every live version right after a pull (4dj): the tapes are then as the bot sees them.
Writes runs/auto_pred/<test day>_<tag>.csv with mint, tp, best EV. Tags: v9, v10, v10m015 (v10 EVs, margin 0.15 = C6), v11.
Usage: .venv/bin/python predict_all.py"""
import importlib.util, os, sys, numpy as np, pandas as pd

OUT = 'runs/auto_pred'
os.makedirs(OUT, exist_ok=True)
td = pd.to_datetime(pd.read_csv('data/test.csv').mt.min(), unit='s').strftime('%Y-%m-%d')


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


for tag, path in (('v10', 'solution.py'), ('v9', 'versions/solution_v9.py'), ('v11', 'solution_v11.py')):
    if os.path.exists(f'{OUT}/{td}_{tag}.csv'):
        continue
    m = load(path)
    sub, TE, ev, P = m.main(out=f'{OUT}/{td}_{tag}_sub.csv')
    ev = np.asarray(ev)
    best = pd.Series(ev.max(axis=1), index=TE.mint.values)
    o = sub.assign(ev=sub.mint.map(best))
    o.to_csv(f'{OUT}/{td}_{tag}.csv', index=False)
    print(f'{td} {tag}: {(o.tp > 0).sum()} takes', flush=True)
    if tag == 'v10':                                     # C6: same EVs, margin 0.15
        tp = m.decide(ev, m.LEVELS, 0.15)
        c6 = pd.DataFrame({'mint': TE.mint.values, 'tp': tp})
        c6 = sub[['mint']].merge(c6, on='mint', how='left').fillna({'tp': 0.0}).assign(ev=lambda d: d.mint.map(best))
        c6.to_csv(f'{OUT}/{td}_v10m015.csv', index=False)
        print(f'{td} v10m015: {(c6.tp > 0).sum()} takes', flush=True)
    os.remove(f'{OUT}/{td}_{tag}_sub.csv')
