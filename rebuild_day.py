"""Rebuild a past bot rotation (training window + test day) in a scratch data dir and run one version on it.
Training = the archived train.csv of that rotation if we have it, else the documented rule (30 days, minus the
last 2 hours before the test day). Test = every labelled token of the day (the newest labelled day stops at 22:00).
Usage: .venv/bin/python rebuild_day.py <version .py> <test day YYYY-MM-DD> <scratch dir>"""
import sys, os, glob, importlib.util
import numpy as np, pandas as pd

ver_path, day, SPD = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(SPD, exist_ok=True)
for f in glob.glob('data/day_*.parquet') + ['data/pumpfun_token_creation.csv', 'data/pfamm_migrations.csv']:
    dst = f'{SPD}/{os.path.basename(f)}'
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f), dst)
L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
start = pd.Timestamp(day).timestamp()
prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime('%m-%d')
arch = [f for f in glob.glob('data_archive/*.csv') if f.endswith(f'_to_{prev}.csv')]
if arch:
    tr, src = pd.read_csv(arch[0]), arch[0]
else:
    lo = (pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
    tr, src = L[(L.day >= lo) & (L.mt <= start - 7200)][['mint', 'mt', 'max_x', 'final_x']], 'rebuilt from labels'
tr.to_csv(f'{SPD}/train.csv', index=False)
# train_archive.csv as Kaggle ships it: every labelled token before the window (local labels start 08-31)
L[L.mt < tr.mt.min()][['mint', 'mt', 'max_x', 'final_x']].to_csv(f'{SPD}/train_archive.csv', index=False)
te = L[L.day == day][['mint', 'mt']].sort_values('mt', kind='stable')
te.to_csv(f'{SPD}/test.csv', index=False)
te[['mint']].assign(tp=0.0).to_csv(f'{SPD}/sample_submission.csv', index=False)
spec = importlib.util.spec_from_file_location('ver', ver_path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.DATA = SPD
if os.environ.get("NOCB"):
    m.CatBoostClassifier = None                           # simulate an image without catboost (bot check)
sub, TE, ev, P = m.main(out=f'{SPD}/sub.csv')
b = sub[sub.tp > 0].merge(L, on='mint')
pnl = np.where(b.max_x >= b.tp, b.tp - 1.3, np.maximum(b.final_x - 1.3, -1.0))
print(f'RESULT {day} {os.path.basename(ver_path)} train={src} test={len(te)} takes={len(b)} hits={(b.max_x >= b.tp).sum()} pnl={pnl.sum():+.2f}')
