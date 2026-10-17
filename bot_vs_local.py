"""Token-level match of the bot's official submissions (/takes) against local rebuilds with and without CatBoost."""
import os, glob, pandas as pd
VER = {d: 'v9' for d in ['2026-10-09', '2026-10-10', '2026-10-11', '2026-10-12', '2026-10-13', '2026-10-14']}
VER.update({'2026-10-15': 'v10', '2026-10-16': 'v10'})
LOC = {('v9', 'cb'): 'runs/av_solution_v9_{d}/sub.csv', ('v9', 'nocb'): 'runs/nocb_v9_{d}/sub.csv',
       ('v10', 'cb'): 'runs/sub_v10_{d}.csv', ('v10', 'nocb'): 'runs/nocb_v10_{d}/sub.csv'}
EXTRA = {('2026-10-16', 'nocb'): 'runs/ev_v10nocb_2026-10-16.parquet.sub.csv'}
def picks(f):
    s = pd.read_csv(f); return dict(zip(s.mint[s.tp > 0], s.tp[s.tp > 0]))
for f in sorted(glob.glob('data/bot_takes/takes_*.csv')):
    d = f[-14:-4]; b = picks(f); line = [f'{d} {VER[d]:>3} bot {len(b):2d} takes']
    for arm in ('cb', 'nocb'):
        p = EXTRA.get((d, arm), LOC[(VER[d], arm)].format(d=d))
        if not os.path.exists(p):
            line.append(f'{arm}: (not run yet)'); continue
        l = picks(p); same = set(b) & set(l)
        line.append(f'{arm}: {len(l):2d} takes, shared {len(same):2d}, same tp {sum(b[m] == l[m] for m in same):2d}')
    print(' | '.join(line))
