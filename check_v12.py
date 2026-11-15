"""Check solution_v12.py on the bot-like fold of 2026-11-12: (1) its 12 new columns equal scratch41_feats.u_features, (2) end-to-end run.
Usage: .venv/bin/python check_v12.py   (from the project root)"""
import os, glob, time, importlib.util
import numpy as np, pandas as pd

DAY, SPD = '2026-11-12', 'runs/check_v12'
# scratch data dir, same recipe as rebuild_day.py (training = 30 days before the test day minus the last 2 h)
os.makedirs(SPD, exist_ok=True)
for f in glob.glob('data/day_*.parquet') + ['data/pumpfun_token_creation.csv', 'data/pfamm_migrations.csv']:
    dst = f'{SPD}/{os.path.basename(f)}'
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f), dst)
L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
start = pd.Timestamp(DAY).timestamp()
lo = (pd.Timestamp(DAY) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
tr = L[(L.day >= lo) & (L.mt <= start - 7200)][['mint', 'mt', 'max_x', 'final_x']]
tr.to_csv(f'{SPD}/train.csv', index=False)
L[L.mt < tr.mt.min()][['mint', 'mt', 'max_x', 'final_x']].to_csv(f'{SPD}/train_archive.csv', index=False)
te = L[L.day == DAY][['mint', 'mt']].sort_values('mt', kind='stable')
te.to_csv(f'{SPD}/test.csv', index=False)
te[['mint']].assign(tp=0.0).to_csv(f'{SPD}/sample_submission.csv', index=False)

spec = importlib.util.spec_from_file_location('solution_v12', 'solution_v12.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.DATA, m.WINDOW_DAYS = SPD, 30

# 1. feature equality against the reference implementation
import scratch41_feats as U
t0 = time.time()
TR, TE, cols = m.tables()
assert len(cols) == 91 and len(set(cols)) == 91 and cols[-12:] == m.A_COLS + m.C_COLS, len(cols)
first = TR.day.min()
parts = []
for d in U.S.pool_tape_days():                           # PAIRS_ref as load_tables builds it, without the heavy fingerprint table
    if first <= d <= DAY:
        U.build_day(d)
        parts.append(pd.read_parquet(U._p('pairs', d)).assign(day=d))
PR = pd.concat(parts, ignore_index=True)
PR['w'] = pd.factorize(PR.w)[0].astype(np.int32)
tok = pd.concat([TR, TE])[['mint', 'mt']]
# the fingerprint table is heavy and only feeds the B columns, which are not compared: a one-row-per-token stub keeps u_features running
FP0 = pd.concat([pd.DataFrame({'mint': tok.mint.values, 'comp': k, 'val': 'a', 'sol': 1.0}) for k in U.COMPS], ignore_index=True)
ref = U.u_features(tok, TR[['mint', 'mt', 'max_x']], PR, FP0)
for name, d in (('TR', TR), ('TE', TE)):
    r = ref.reindex(d.mint.values)
    for c in m.A_COLS + m.C_COLS:
        x, y = d[c].to_numpy(float), r[c].to_numpy(float)
        np.testing.assert_allclose(x, y, rtol=1e-9, equal_nan=True, err_msg=f'{name}.{c}')
        print(f'{name} {c:16s} max abs diff {np.nanmax(np.abs(x - y)) if np.isfinite(x - y).any() else 0.0:.3g}  nan {int(np.isnan(x).sum())}/{len(x)}')
print(f'feature equality passed ({len(TR)} train + {len(TE)} test tokens, {time.time() - t0:.0f}s)')
del TR, TE, ref, PR

# 2. end to end
t0 = time.time()
sub, TE, ev, P = m.main(out=f'{SPD}/sub.csv')
print(f'take count {int((sub.tp > 0).sum())}, tp counts {sub.tp[sub.tp > 0].value_counts().sort_index().to_dict()}, '
      f'feature columns {len(m.feature_columns(TE))}, wall time {time.time() - t0:.0f}s')
