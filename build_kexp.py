"""Build a private Kaggle script kernel for the window dose-response (research.md 4dr) and print the push command.
Usage: .venv/bin/python build_kexp.py <suffix> <day> [day ...]      (suffix 'smoke' = tiny run that checks paths and versions)
The kernel folder goes to runs/kexp/<suffix>/ (not committed). solution.py is embedded so the kernel is one file."""
import json, os, sys

UARM = sys.argv[1] == '--u'  # env ONLY30=1: the 30-day arm only (4ee)                              # --u: arms with the 12 U1 wallet features (solution_v12.py embedded), 4du
suffix, days = sys.argv[1 + UARM], sys.argv[2 + UARM:]
out = f'runs/kexp/{"u" if UARM else ""}{suffix}'
os.makedirs(out, exist_ok=True)

KERNEL = r'''
"""4dr: window dose-response with every tape since 08-21. Bot-like folds; arms by window length; v10 settings, 3 CatBoost seeds."""
import glob, gc, os, sys, time, numpy as np, pandas as pd
T0 = time.time()
SMOKE, DAYS, UARM = __SMOKE__, __DAYS__, __UARM__
cand = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)})
print('data dirs', cand, 'cpus', os.cpu_count(), flush=True)
SRC = __SRC__
old = "CANDIDATES = ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data']"
assert old in SRC
open('solution.py', 'w').write(SRC.replace(old, f'CANDIDATES = {cand + ["data"]!r}'))
sys.path.insert(0, os.getcwd())
import solution as S
import lightgbm as lgb, sklearn, catboost
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
print('versions', {m.__name__: m.__version__ for m in (pd, np, lgb, sklearn, catboost)}, 'DATA', S.DATA, flush=True)

LEVELS, NT = S.LEVELS, 4
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
WINS = {'W30': 30} if SMOKE or __ONLY30__ else {'W30': 30, 'W45': 45, 'W60': 60, 'WALL': 999}
if UARM:
    WINS = {'U' + a[1:]: w for a, w in WINS.items()}
rd = lambda f: pd.read_csv(f'{S.DATA}/{f}').rename(columns={'finalx': 'final_x'})[['mint', 'mt', 'max_x', 'final_x']]
L = pd.concat([rd('train_archive.csv'), rd('train.csv')]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
tapes = S.pool_tape_days()
print('tape days', tapes[0], tapes[-1], len(tapes), '| labels', L.day.min(), L.day.max(), len(L), flush=True)
L = L[L.day.isin(set(tapes))].sort_values(['mt', 'mint'], kind='stable')
LAST = L.day.max()
if SMOKE:
    keep = sorted(L.day.unique())[-5:]
    L, DAYS = L[L.day.isin(keep)], [keep[-2]]
EARLIEST = L.day.min()
_, _, cre = S.load()
feat = S.build_features(L[['mint', 'mt', 'day']], cre.set_index('mint').creator)
print(f'features {feat.shape} {time.time() - T0:.0f}s', flush=True)
A = S.prep(L, cre, feat)
UCOLS = (S.A_COLS + S.C_COLS) if UARM else []
BASE = [c for c in S.feature_columns(A) if c not in UCOLS] + UCOLS     # same order as scratch41's U1 arm
PAIRS = S.buy_pairs(EARLIEST, LAST) if UARM else None
P, C = S.wallet_participation(lo=EARLIEST, hi=LAST), S.curve_participation(lo=EARLIEST, hi=LAST)
codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
P['w'], C['w'] = codes[:len(P)], codes[len(P):]
print(f'tokens {len(A)}, base {len(BASE)}, P {len(P)}, C {len(C)}, setup {time.time() - T0:.0f}s', flush=True)


def fold(day, win):                                        # as scratch41.fold (base arm only)
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=win)).strftime('%Y-%m-%d'), EARLIEST)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    U = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = S.wallet_history(U, trn[['mint', 'mt', 'max_x']])
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        ou, oc = S.wallet_outcome(Pf, H, d[['mint', 'mt']], at_time=at), S.wallet_outcome(Cf, H, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
    if UARM:                                               # a token's pairs come from its own day's tape, so the mint filter inside is the window
        UF = S.u1_features(pd.concat([trn, val])[['mint', 'mt']], trn[['mint', 'mt', 'max_x']], PAIRS)
        for d in (trn, val):
            for c in UCOLS:
                d[c] = d.mint.map(UF[c]).values
    return trn, val


def components(trn, val, cols, k, ncb=3):                  # as scratch41.components
    y = (trn.max_x.values >= k).astype(int)
    X, Xv = trn[cols].astype(float), val[cols].astype(float)
    mcs = 150 if k <= 5 else 80
    o = {f'lgb{k}': np.mean([lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs,
                                                colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                                                random_state=s, verbose=-1, n_jobs=NT).fit(X, y).predict_proba(Xv)[:, 1]
                             for s in range(S.SEEDS)], axis=0)}
    et = ExtraTreesClassifier(n_estimators=S.ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=NT, random_state=0)
    o[f'et{k}'] = et.fit(S.slog(trn[cols]), y).predict_proba(S.slog(val[cols]))[:, 1]
    for s in range(ncb):
        cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=s, thread_count=NT,
                                verbose=0, allow_writing_files=False)
        o[f'cb{s}_{k}'] = cb.fit(X, y).predict_proba(Xv)[:, 1]
    return o


for day in DAYS:
    if time.time() - T0 > 10.3 * 3600:                     # outputs are kept only if the kernel ends normally
        print('time guard: stopping before', day, flush=True)
        break
    for arm, win in WINS.items():
        t1 = time.time()
        trn, val = fold(day, win)
        o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
        for k in LEVELS:
            for name, v in components(trn, val, BASE, k).items():
                o[name] = v
            o[f'H{k}'] = S.fit_miss(trn, val, BASE, k)
            o[f'base{k}'] = (trn.max_x.values >= k).mean()
        o.to_parquet(f'{arm}_{day}.parquet')
        print(f'{day} {arm} trn {len(trn)} from {trn.day.min()} val {len(val)} | {time.time() - t1:.0f}s | total {time.time() - T0:.0f}s', flush=True)
        del trn, val
        gc.collect()
os.remove('solution.py')
print('done', f'{time.time() - T0:.0f}s')
'''

code = (KERNEL.replace('__SMOKE__', str(suffix == 'smoke')).replace('__DAYS__', repr(days)).replace('__UARM__', str(UARM)).replace('__ONLY30__', str(bool(os.environ.get('ONLY30'))))
        .replace('__SRC__', repr(open('solution_v12.py' if UARM else 'solution.py').read())))
open(f'{out}/kexp_window.py', 'w').write(code)
kid = f'pod-exp-window{"u" if UARM else ""}-{suffix}'
meta = {'id': f'dataarthur/{kid}', 'title': kid.replace('-', ' '), 'code_file': 'kexp_window.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'false', 'enable_internet': 'false',
        'dataset_sources': [], 'competition_sources': ['memecoins-pump-or-dump'], 'kernel_sources': []}
json.dump(meta, open(f'{out}/kernel-metadata.json', 'w'), indent=1)
compile(code, 'kexp_window.py', 'exec')
print(f'{out}: {len(code)} chars, days {days}\npush: .venv/bin/kaggle kernels push -p {out}')
