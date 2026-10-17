"""Place each version's rebuilt day pnl (runs/allver.log) in the real standings table of that day (ours removed)."""
import re, glob, pandas as pd
R = {}
for line in open('runs/allver.log'):
    m = re.match(r'RESULT (\S+) (\S+)\.py .* takes=(\d+) hits=(\d+) pnl=(\S+)', line)
    if m:
        d, v = m.group(1), {'solution': 'v10', 'solution_v11': 'v11'}.get(m.group(2), m.group(2).replace('solution_', ''))
        R[(v, d)] = (float(m.group(5)), int(m.group(3)))
S = {}
H = pd.read_csv('data/ranking_history.csv')                       # official table per test day (one day behind the page)
for d, g in H.groupby('test_day'):
    S[d] = g.set_index('participant').pnl_day
for f in sorted(glob.glob('standings/*.md')):                      # days the history does not have yet
    if f[10:20] not in S:
        rows = [l.split('|') for l in open(f) if re.match(r'\| \d', l)]
        S[f[10:20]] = pd.Series({r[2].strip(): float(r[3]) for r in rows})
days = sorted({d for _, d in R if d in S})
vers = sorted({v for v, _ in R}, key=lambda s: int(s[1:]))
print('day: place of each version (pnl, takes) among the day\'s entrants, our bot row removed')
for d in days:
    o = S[d].drop('dataarthur', errors='ignore')
    cells = [f'{v} {R[(v, d)][0]:+.2f}/{R[(v, d)][1]} #{1 + (o > R[(v, d)][0]).sum()}' for v in vers if (v, d) in R]
    bot = S[d].get('dataarthur')
    print(f'{d} ({len(o) + 1} entrants, bot actual {bot:+.2f}):  ' + ' | '.join(cells))
common = set.intersection(*(set(S[d].index) for d in days)) - {'dataarthur'}
tot = pd.concat([S[d][list(common)] for d in days], axis=1).sum(axis=1).sort_values(ascending=False)
print(f'\ncumulative over {len(days)} days among {len(common)} entrants present on all of them (best {tot.iloc[0]:+.2f}, median {tot.median():+.2f}):')
for v in vers:
    if all((v, d) in R for d in days):
        s = sum(R[(v, d)][0] for d in days)
        print(f'  {v}: {s:+.2f}  -> #{1 + (tot > s).sum()} of {len(common) + 1}')
if all(d in S and 'dataarthur' in S[d] for d in days):
    s = sum(S[d]['dataarthur'] for d in days)
    print(f'  actual bot record: {s:+.2f} -> #{1 + (tot > s).sum()}')
