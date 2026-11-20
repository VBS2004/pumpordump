"""Build a private Kaggle script kernel that replays a released public notebook (vp or emo) as the league bot would, on past test days.
Usage: .venv/bin/python build_krep.py <nb> <suffix> <day> [day ...]      (nb = vp | emo; days YYYY-MM-DD)
Output folder runs/kexp/rep_<nb>_<suffix>/ (not committed). The notebook's code cells are embedded so the kernel is one file."""
import glob, json, os, sys

nb, suffix, days = sys.argv[1], sys.argv[2], sys.argv[3:]
assert nb in ('vp', 'vpw', 'emo') and days                # vpw: vp with only the last 31 days of tapes mounted (run-time check, 4eg)
P0 = 'public_nbs/new_1115/'
path = {'vpw': P0 + 'parrotexplorator_pump-or-dump-solution-by-viktorparamonov-v11/pump-or-dump-solution-by-viktorparamonov-v11.ipynb',
        'vp': P0 + 'parrotexplorator_pump-or-dump-solution-by-viktorparamonov-v11/pump-or-dump-solution-by-viktorparamonov-v11.ipynb',
        'emo': (glob.glob(P0 + 'parrotexplorator_pump-or-dump-solution-by-emoslut-league-v6/*.ipynb') + [None])[0]}[nb]
assert path and len(glob.glob(os.path.dirname(path) + '/*.ipynb')) == 1
cells = [''.join(c['source']) for c in json.load(open(path))['cells'] if c['cell_type'] == 'code']
OLD = "DATA = next(p for p in ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data'] if os.path.exists(p))"
if nb == 'emo':
    assert cells[0].count(OLD) == 1, 'emo DATA line not found exactly once'
for i, c in enumerate(cells):
    compile(c, f'cell{i}', 'exec')
out = f'runs/kexp/rep_{nb}_{suffix}'
os.makedirs(out, exist_ok=True)

KERNEL = r'''
"""Replay of public notebook __NB__ as the league bot runs it: 30-day train, last 2h cut, tapes up to the test day. Saves per-token outputs."""
import glob, gc, os, shutil, sys, time, numpy as np, pandas as pd
T0 = time.time()
NB, DAYS, CELLS = __NB__, __DAYS__, __CELLS__
OLD = __OLD__
DRY, WORK = bool(os.environ.get('KREP_DRY')), os.environ.get('KREP_WORK', '/kaggle/working')
SRC = os.environ.get('KREP_SRC')
if not SRC:
    c = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)
                if os.path.exists(os.path.dirname(p) + '/test.csv') and os.path.exists(os.path.dirname(p) + '/pfamm_migrations.csv')})
    assert len(c) == 1, c
    SRC = c[0]
import lightgbm as lgb, sklearn, catboost
print('data', SRC, 'cpus', os.cpu_count(), {m.__name__: m.__version__ for m in (pd, np, lgb, sklearn, catboost)}, flush=True)
os.makedirs(WORK, exist_ok=True)

LV0 = ['mint', 'mt', 'max_x', 'final_x']
rd = lambda f: pd.read_csv(f'{SRC}/{f}').rename(columns={'finalx': 'final_x'})[LV0]
L = pd.concat([rd('train_archive.csv'), rd('train.csv')]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
L = L.sort_values(['mt', 'mint'], kind='stable').reset_index(drop=True)
HDR = list(pd.read_csv(f'{SRC}/train.csv', nrows=0).columns)
tapes = sorted(os.path.basename(f)[4:14] for f in glob.glob(f'{SRC}/day_*_pumpfun_all_swaps.parquet'))
print('labels', L.day.min(), L.day.max(), L.day.nunique(), 'days | tapes', tapes[0], tapes[-1], len(tapes), 'days', flush=True)
Lm = L.set_index('mint')
pnl = lambda tp, mx, fx: np.where(tp <= 0, 0.0, np.where(mx >= tp, tp - 1.3, np.maximum(fx - 1.3, -1.0)))


def make_fold(day, fold):
    start = pd.Timestamp(day, tz='UTC').timestamp()
    train = L[(L.mt >= start - 30 * 86400) & (L.mt <= start - 7200)]
    test = L[L.day == day]
    assert len(test) > 0 and len(train) >= 3000, (len(test), len(train))
    shutil.rmtree(fold, ignore_errors=True)
    os.makedirs(fold)
    fcol = [c for c in HDR if c in ('final_x', 'finalx')][0]
    assert set(HDR) <= set(LV0) | {'finalx'}
    train.rename(columns={'final_x': fcol})[HDR].to_csv(f'{fold}/train.csv', index=False)
    test[['mint', 'mt']].to_csv(f'{fold}/test.csv', index=False)
    pd.DataFrame({'mint': test.mint.values, 'tp': 0.0}).to_csv(f'{fold}/sample_submission.csv', index=False)
    for f in ('pfamm_migrations.csv', 'pumpfun_token_creation.csv'):
        os.symlink(f'{SRC}/{f}', f'{fold}/{f}')
    lo = '' if NB == 'vp' else (pd.Timestamp(day) - pd.Timedelta(days=31 if NB == 'vpw' else 45)).strftime('%Y-%m-%d')
    use = [d for d in tapes if lo <= d <= day]
    assert day in tapes and set(train.day) <= set(tapes), ('missing tapes', sorted(({day} | set(train.day)) - set(tapes)))
    for d in use:
        for k in ('pumpfun', 'pumpswap'):
            f = f'day_{d}_{k}_all_swaps.parquet'
            if os.path.exists(f'{SRC}/{f}'):
                os.symlink(f'{SRC}/{f}', f'{fold}/{f}')
    print(f'{day} train {len(train)} rows {train.day.min()}..{train.day.max()} | test {len(test)} | tape days linked {len(use)}', flush=True)


for day in DAYS:
    if time.time() - T0 > 10.3 * 3600:                     # outputs are kept only if the kernel ends normally
        print('time guard: stopping before', day, flush=True)
        break
    t1 = time.time()
    fold, run = f'{WORK}/fold', f'{WORK}/run_{day}'
    make_fold(day, fold)
    if DRY:
        continue
    shutil.rmtree(run, ignore_errors=True)
    os.makedirs(run)
    os.chdir(run)
    ns = {'__name__': '__main__'}
    if NB in ('vp', 'vpw'):
        os.environ['PUMP_DATA_DIR'] = fold
        for i, src in enumerate(CELLS[:-1]):
            exec(compile(src, f'cell{i}', 'exec'), ns)
        REC, orig = [], ns['rl_fit_predict']
        def wrap(tr, te, cols):                            # record every fit_predict call (OOF folds first, then the test day)
            P = orig(tr, te, cols)
            REC.append((te.mint.to_numpy().copy(), np.asarray(P).copy()))
            return P
        ns['rl_fit_predict'] = wrap
        exec(compile(CELLS[-1], f'cell{len(CELLS) - 1}', 'exec'), ns)
        LV = [3, 4, 5, 7, 10]
        assert list(ns['RL_LEVELS']) == LV, ns['RL_LEVELS']
        te, info = ns['test'], ns['run_info']
        assert (REC[-1][0] == te.mint.to_numpy()).all()
        o = pd.DataFrame({'day': day, 'mint': te.mint.values})
        o[['mt', 'max_x', 'final_x']] = Lm.loc[o.mint, ['mt', 'max_x', 'final_x']].values
        o['ev'] = np.asarray(info['EV']).max(axis=1)
        for nm, M in (('raw', REC[-1][1]), ('P', info['P']), ('EV', info['EV'])):
            for j, k in enumerate(LV):
                o[f'{nm}{k}'] = np.asarray(M)[:, j]
        for j, k in enumerate(LV):
            o[f'miss{k}'] = float(np.asarray(info['miss'])[j])
        oof = pd.concat([pd.DataFrame(P, columns=[f'raw{k}' for k in LV]).assign(mint=m) for m, P in REC[:-1]], ignore_index=True)
        oof[['mt', 'max_x', 'final_x']] = Lm.loc[oof.mint, ['mt', 'max_x', 'final_x']].values
        oof['fold_day'] = day
        oof.to_parquet(f'{WORK}/vpoof_{day}.parquet')
    else:
        c0 = CELLS[0]
        assert c0.count(OLD) == 1
        for i, src in enumerate([c0.replace(OLD, f'DATA = {fold!r}')] + CELLS[1:]):
            exec(compile(src, f'cell{i}', 'exec'), ns)
        LV = [3, 4, 5, 6, 8]
        if 'fits' in ns and ns.get('TE') is not None:
            LVe = ns['LV']
            assert list(LVe) == LV, LVe
            Pm = np.mean([ns['predict_levels'](f, ns['TE'], c) for f, c in ns['fits']], axis=0)
            miss = np.mean([f[1] for f, _ in ns['fits']], axis=0)
            EV = np.asarray(ns['ev_matrix'](Pm, miss, LVe))
            mints, nfit = ns['TE'].mint.values, len(ns['fits'])
        else:
            print('WARNING emo run produced no fits', flush=True)
            mints, nfit = pd.read_csv(f'{fold}/test.csv').mint.values, 0
            Pm = EV = np.full((len(mints), 5), np.nan)
            miss = np.full(5, np.nan)
        o = pd.DataFrame({'day': day, 'mint': mints})
        o[['mt', 'max_x', 'final_x']] = Lm.loc[o.mint, ['mt', 'max_x', 'final_x']].values
        o['ev'] = np.nanmax(EV, axis=1) if nfit else np.nan
        for nm, M in (('P', np.asarray(Pm)), ('EV', EV), ('miss', np.tile(np.asarray(miss, float), (len(o), 1)))):
            for j, k in enumerate(LV):
                o[f'{nm}{k}'] = M[:, j]
        o['n_fits'] = nfit
    sub = pd.read_csv(f'{run}/submission.csv')            # tp from the run's own submission file
    tpm = sub.drop_duplicates('mint').set_index('mint').tp
    assert o.mint.isin(tpm.index).all()
    o.insert(o.columns.get_loc('ev'), 'tp', o.mint.map(tpm).values.astype(float))
    if NB in ('vp', 'vpw'):
        assert np.allclose(o.tp.values, np.asarray(ns['tp'], float))
    o.to_parquet(f'{WORK}/{NB}_{day}.parquet')
    tp = o.tp.values
    print(f'{day} {NB} test {len(o)} takes {int((tp > 0).sum())} tp_counts {pd.Series(tp[tp > 0]).value_counts().sort_index().to_dict()} '
          f'pnl {pnl(tp, o.max_x.values, o.final_x.values).sum():+.2f} | {time.time() - t1:.0f}s | total {time.time() - T0:.0f}s', flush=True)
    os.chdir(WORK)                                         # cleanup: only the parquet files stay
    shutil.rmtree(fold, ignore_errors=True)
    shutil.rmtree(run, ignore_errors=True)
    del ns
    gc.collect()
print('done', f'{time.time() - T0:.0f}s', flush=True)
'''

code = (KERNEL.replace('__NB__', repr(nb)).replace('__DAYS__', repr(days)).replace('__OLD__', repr(OLD)).replace('__CELLS__', repr(cells)))
open(f'{out}/krep.py', 'w').write(code)
kid = f'pod-rep-{nb}-{suffix}'
meta = {'id': f'dataarthur/{kid}', 'title': kid.replace('-', ' '), 'code_file': 'krep.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'false', 'enable_internet': 'false',
        'dataset_sources': [], 'competition_sources': ['memecoins-pump-or-dump'], 'kernel_sources': []}
json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
compile(code, 'krep.py', 'exec')
print(f'{out}: {len(code)} chars, {len(cells)} cells, days {days}\npush: .venv/bin/kaggle kernels push -p {out}')
