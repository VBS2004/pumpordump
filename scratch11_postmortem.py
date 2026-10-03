"""Post-mortem of test day 2026-10-01 (research.md 4u): 21 bot buys across v1-v3, no hits.
Needs the refreshed train.csv, where 10-01 is a labelled training day (tokens from 22:00 UTC are still excluded)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import solution as S

D = '2026-10-01'
PM = 'runs/pm1001'
tr = pd.read_csv('data/train.csv')
tr['day'] = pd.to_datetime(tr.mt, unit='s').dt.strftime('%Y-%m-%d')
test = pd.read_csv(f'{PM}/test_2026-10-01.csv')
lab = test.merge(tr[['mint', 'max_x', 'final_x']], on='mint', how='left')
print(f'10-01 tokens {len(test)}, labelled now {lab.max_x.notna().sum()} '
      f'(unlabelled: migrated from {pd.to_datetime(lab[lab.max_x.isna()].mt.min(), unit="s")} UTC)')

print('\n== 1. Was 10-01 a cold day? share of tokens reaching each level ==')
prev = tr[(tr.day < D)]
rows = []
for name, g in (('previous 30 days', prev), ('worst 5 of them', None), ('10-01 (labelled part)', lab.dropna())):
    if g is None:
        continue
    rows.append({'set': name, 'tokens': len(g), **{f'{k}x': (g.max_x >= k).mean() for k in (2, 3, 5, 7)},
                 'median final_x': g.final_x.median()})
daily = prev.groupby('day').max_x.agg(lambda s: (s >= 3).mean())
print(pd.DataFrame(rows).round(3).to_string(index=False))
r3 = (lab.dropna().max_x >= 3).mean()
print(f'reach-3x share per day over the previous 30 days: min {daily.min():.3f}, median {daily.median():.3f}, max {daily.max():.3f}; '
      f'10-01 = {r3:.3f} (rank {int((daily < r3).sum()) + 1} of 31 from the bottom)')

print('\n== 2. Our buys on 10-01 ==')
for v in ('v1', 'v2', 'v3'):
    pk = pd.read_csv(f'{PM}/picks_{v}.csv')
    pr = pd.read_parquet(f'{PM}/pred_{v}.parquet')
    b = pk[pk.tp > 0].merge(pr, on='mint').merge(lab, on='mint')
    b['p_at_tp'] = [r[f'p{int(r.tp)}'] for _, r in b.iterrows()]
    b['ev_at_tp'] = [r[f'ev{int(r.tp)}'] for _, r in b.iterrows()]
    b['time'] = pd.to_datetime(b.mt, unit='s').dt.strftime('%H:%M')
    b['reached'] = b.max_x / b.tp
    print(f'\n{v}: {len(b)} buys')
    print(b[['time', 'tp', 'p_at_tp', 'ev_at_tp', 'max_x', 'final_x', 'reached']].round(3).to_string(index=False))

print('\n== 3. Did the model rank 10-01 tokens worse than usual? (v3, labelled part) ==')
pr = pd.read_parquet(f'{PM}/pred_v3.parquet').merge(lab.dropna(), on='mint')
for k in (3, 4, 5, 7):
    y = (pr.max_x >= k).astype(int)
    top = pr[pr[f'p{k}'] >= pr[f'p{k}'].quantile(0.9)]
    print(f'tp {k}: AUC {roc_auc_score(y, pr[f"p{k}"]):.3f} (14-fold walk-forward with holdings: '
          f'{ {3: 0.666, 4: 0.664, 5: 0.669, 7: 0.679}[k]:.3f}) | top 10%: predicted {top[f"p{k}"].mean():.3f}, realized {(top.max_x >= k).mean():.3f}')

print('\n== 4. Did 10-01 look different going in? (features of all 10-01 tokens vs previous 30 days) ==')
train, testx, cre = S.load()
cols = ['p_ret_open', 'p_depth', 'p_hhi', 'p_buy_share', 'p_mom', 'c_slot_share', 'h_creator', 'h_early', 'h_top10']
feat = pd.read_parquet('cache/feat_v1.parquet').merge(pd.read_parquet('cache/feat_hold.parquet'), on='mint', how='outer')
x = pd.concat([tr[['mint', 'day']], test.assign(day=D)[['mint', 'day']]]).drop_duplicates('mint').merge(feat, on='mint', how='left')
cur, past = x[x.day == D], x[(x.day < D) & (x.day >= '2026-09-01')]
print(f'tokens per day: 10-01 {len(cur)}, previous 30 days median {past.groupby("day").size().median():.0f}')
print(pd.DataFrame({'past median': past[cols].median(), '10-01 median': cur[cols].median(),
                    '10-01 percentile of past daily medians': [
                        (past.groupby('day')[c].median() < cur[c].median()).mean() for c in cols]}).round(3).to_string())
