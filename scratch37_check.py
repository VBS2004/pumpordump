# their in-window backtest, on the real data/ files, using scratch37's copied functions (no re-definition)
import sys, numpy as np, pandas as pd
sys.argv = ['x']
src = open('scratch37.py').read()
exec(src[:src.index('L = pd.concat')])          # imports + copied functions + tape_rows only
import glob, os
TRAIN, TEST = pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv')
ARCHIVE = pd.read_csv('data/train_archive.csv')
labels = pd.concat([TRAIN, ARCHIVE], ignore_index=True)[['mint', 'max_x', 'final_x']].drop_duplicates('mint')
mig = pd.read_csv('data/pfamm_migrations.csv', usecols=['mint', 'mt']).drop_duplicates('mint')
day = lambda mt: pd.to_datetime(mt, unit='s', utc=True).dt.strftime('%Y-%m-%d')
TRAIN['day'] = day(TRAIN.mt)
tds = sorted(TRAIN.day.unique())
TAPES = sorted(os.path.basename(p)[4:14] for p in glob.glob('data/day_*_pumpfun_all_swaps.parquet'))
needed = [d for d in TAPES if d < tds[0]][-10:] + [d for d in tds if d in TAPES]
rows = pd.concat([tape_rows(d).assign(day=d) for d in needed], ignore_index=True)
f = TRAIN.merge(wallet_features(rows, labels, mig), on='mint', how='left')
print('window', tds[0], tds[-1], 'tokens', len(f), '| score NaN', f.w_rate3_mean.isna().sum(), '| migrations rows', len(mig), 'min mt day', day(mig.mt).min())
cm, cw = f.w_rate3_mean.quantile(0.985), f.w_rate3_wmean.quantile(0.985)
for nm, m in (('mean', f.w_rate3_mean > cm), ('wmean', f.w_rate3_wmean > cw), ('union', (f.w_rate3_mean > cm) | (f.w_rate3_wmean > cw))):
    s = f[m]; p = np.where(s.max_x >= 4, 2.7, np.maximum(s.final_x - 1.3, -1))
    print(f'{nm:<6} n={m.sum():4d} pnl={p.sum():+7.1f} hit4={(s.max_x >= 4).mean():.3f} | by day first/last: {s.groupby("day").size().head(3).to_dict()}')
print('reach-4 rate all tokens', (f.max_x >= 4).mean().round(3))
from sklearn.metrics import roc_auc_score
for c in ('w_rate3_mean', 'w_rate3_wmean'):
    print(c, 'AUC reach-3', round(roc_auc_score(f.max_x >= 3, f[c]), 4), 'reach-4', round(roc_auc_score(f.max_x >= 4, f[c]), 4))
f['q'] = pd.qcut(f.w_rate3_mean.rank(method='first'), 20, labels=False)
print(f.groupby('q').agg(n=('mint', 'size'), score=('w_rate3_mean', 'mean'), reach4=('max_x', lambda s: (s >= 4).mean())).round(3).tail(6).to_string())
