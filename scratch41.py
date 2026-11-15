"""4do (research.md): S = CatBoost 10 seeds vs 1 seed; F = training wallet track records recomputed as of the token's own day start - 3600
(same record cut a test-day token gets); U1/U2 = released-notebook features (scratch41_feats.py). Bot-like folds, 30-day window, 3-seed CatBoost.
`python scratch41.py fit [day ...]` fits missing arm/day files (cache/u/fit); `score` compares; `leakcheck <day>` checks F and U2 columns, no fits."""
import fcntl, gc, glob, os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
import solution as S

EARLIEST, FIRST = '2026-09-26', '2026-10-30'
LEVELS, COST = S.LEVELS, S.COST
OUTC = ['w_rep_mean', 'w_smart_share', 'w_cold_share']
NT = int(os.environ.get('NT', '6'))
FIT = os.environ.get('FITDIR', 'cache/u/fit')
FEAT = 'cache/u/feat_base.parquet'
ARM_NAMES = ['base', 'F', 'U1', 'U2']
os.makedirs('cache/u', exist_ok=True)
os.makedirs(FIT, exist_ok=True)


def atomic(df, path):                                      # write to a temp name, then rename (two processes may run)
    tmp = f'{path}.{os.getpid()}.tmp'
    df.to_parquet(tmp)
    os.replace(tmp, path)


def load_feat(L, cre):
    """Cached base features; tokens of newly labelled days are built for the missing days only and appended."""
    with open('cache/u/.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        feat = pd.read_parquet(FEAT) if os.path.exists(FEAT) else None
        miss = L if feat is None else L[~L.mint.isin(set(feat.mint))]
        if feat is not None and len(miss):                 # older gaps = tokens without features; only the newest cached day onward is rebuilt
            miss = miss[miss.day >= L[L.mint.isin(set(feat.mint))].day.max()]
        if len(miss):
            print(f'building features for {len(miss)} tokens, days {miss.day.min()}..{miss.day.max()}', flush=True)
            new = S.build_features(miss[['mint', 'mt', 'day']], cre.set_index('mint').creator)
            feat = new if feat is None else pd.concat([feat, new], ignore_index=True)
            atomic(feat, FEAT)
    return feat


def by_day(T):                                             # sorted by day once, so a fold window is a slice (no copy)
    return T if T.day.is_monotonic_increasing else T.sort_values('day', kind='stable', ignore_index=True)


def window(T, lo, hi):
    d = T.day.values
    return T.iloc[d.searchsorted(lo, 'left'):d.searchsorted(hi, 'right')]


def setup(load_u=True):
    import scratch41_feats as U
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
    L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
    L = L[L.day >= EARLIEST].sort_values(['mt', 'mint'], kind='stable')
    LAST = L.day.max()
    _, _, cre = S.load()
    feat = load_feat(L, cre)
    A = S.prep(L, cre, feat)
    BASE = S.feature_columns(A)                            # before any extra column is added
    P = S.wallet_participation(lo=EARLIEST, hi=LAST)
    C = S.curve_participation(lo=EARLIEST, hi=LAST)
    codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)
    P['w'], C['w'] = codes[:len(P)], codes[len(P):]
    if not load_u:                                         # fitwl: base columns only, so the big U tables stay unloaded (memory)
        print(f'labels {A.day.min()}..{LAST}, {len(A)} tokens, base {len(BASE)}, no U tables', flush=True)
        return dict(A=A, P=P, C=C, PAIRS=None, FP=None, FAIL=None, BASE=BASE, U=U, LAST=LAST)
    PAIRS, FP, FAIL = U.load_tables(EARLIEST, LAST)
    PAIRS, FP = by_day(PAIRS), by_day(FP)
    assert not set(U.A_COLS + U.C_COLS + U.B_COLS + U.FAIL_COLS) & set(A.columns), 'U column names clash with the base table'
    print(f'labels {A.day.min()}..{LAST}, {len(A)} tokens, base {len(BASE)}, A {len(U.A_COLS)} C {len(U.C_COLS)} B {len(U.B_COLS)} fail {len(U.FAIL_COLS)}', flush=True)
    return dict(A=A, P=P, C=C, PAIRS=PAIRS, FP=FP, FAIL=FAIL, BASE=BASE, U=U, LAST=LAST)


def fold(day, D, win=30):
    """Bot-like fold: trn (base + U + FAIL columns), val, trnF (BASE columns, six wallet record columns as of the token's own day start - 3600)."""
    A, P, C, U, BASE = D['A'], D['P'], D['C'], D['U'], D['BASE']
    start = pd.Timestamp(day).timestamp()
    lo = max((pd.Timestamp(day) - pd.Timedelta(days=win)).strftime('%Y-%m-%d'), EARLIEST)
    trn, val = A[(A.day >= lo) & (A.mt <= start - 7200)].copy(), A[A.day == day].copy()
    Pf, Cf = P[(P.day >= lo) & (P.day <= day)], C[(C.day >= lo) & (C.day <= day)]
    lf = S.wallet_label_free(Pf, pd.concat([trn.set_index('mint').day, val.set_index('mint').day]))
    UW = pd.concat([Pf[['mint', 'w']], Cf[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = S.wallet_history(UW, trn[['mint', 'mt', 'max_x']])
    for d, at in ((trn, None), (val, start - 3600)):
        for c in lf.columns:
            d[c] = d.mint.map(lf[c]).values
        ou, oc = S.wallet_outcome(Pf, H, d[['mint', 'mt']], at_time=at), S.wallet_outcome(Cf, H, d[['mint', 'mt']], at_time=at)
        for c in OUTC:
            d[c] = d.mint.map(ou[c]).values
        for c, src in zip(S.CW_COLS, OUTC):
            d[c] = d.mint.map(oc[src]).values
    # F: training tokens see records resolved by their own day start - 3600 (mt_j <= day start - 7200), like a test-day token
    tk = trn[['mint', 'mt']].assign(mt=(trn.mt // 86400) * 86400 - 3600)
    ou, oc = S.wallet_outcome(Pf, H, tk), S.wallet_outcome(Cf, H, tk)
    trnF = trn[BASE + ['mint', 'mt', 'day', 'max_x', 'final_x']].copy()
    for c in OUTC:
        trnF[c] = trnF.mint.map(ou[c]).values
    for c, src in zip(S.CW_COLS, OUTC):
        trnF[c] = trnF.mint.map(oc[src]).values
    del H, UW, ou, oc, tk
    if D['PAIRS'] is None:
        return trn, val, trnF
    # U features: tapes inside the fold window only
    UF = U.u_features(pd.concat([trn, val])[['mint', 'mt']], trn[['mint', 'mt', 'max_x']], window(D['PAIRS'], lo, day), window(D['FP'], lo, day))
    for d in (trn, val):
        for c in U.A_COLS + U.C_COLS + U.B_COLS:
            d[c] = d.mint.map(UF[c]).values
        for c in U.FAIL_COLS:
            d[c] = d.mint.map(D['FAIL'][c]).values
    return trn, val, trnF


def components(trn, val, cols, k, ncb):
    """The parts of S.fit_level kept separate: LightGBM mean over seeds, ExtraTrees, CatBoost per seed."""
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


def fit_days(days, D):
    BASE, U = D['BASE'], D['U']
    U1 = BASE + U.A_COLS + U.C_COLS
    U2 = U1 + U.B_COLS + U.FAIL_COLS
    arms = {'base': (BASE, False, 10), 'F': (BASE, True, 3), 'U1': (U1, False, 3), 'U2': (U2, False, 3)}
    for day in days:
        todo = [a for a in arms if not os.path.exists(f'{FIT}/{a}_{day}.parquet')]
        if not todo:
            continue
        t0 = time.time()
        trn, val, trnF = fold(day, D)
        print(f'{day} fold {time.time() - t0:.0f}s, trn {len(trn)} val {len(val)}, todo {todo}', flush=True)
        for arm in todo:
            t1 = time.time()
            cols, useF, ncb = arms[arm]
            tr = trnF if useF else trn
            o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
            for k in LEVELS:
                for name, v in components(tr, val, cols, k, ncb).items():
                    o[name] = v
                o[f'H{k}'] = S.fit_miss(tr, val, cols, k)
                o[f'base{k}'] = (tr.max_x.values >= k).mean()
            atomic(o, f'{FIT}/{arm}_{day}.parquet')
            print(f'{day} {arm} done {time.time() - t1:.0f}s', flush=True)
        del trn, val, trnF
        gc.collect()
        print(f'{day} all done {time.time() - t0:.0f}s', flush=True)


def fit_wl(days, D):
    """4dq: arm WL = base columns and settings, window up to 60 days (as far back as the local tapes go)."""
    for day in days:
        path = f'{FIT}/WL_{day}.parquet'
        if os.path.exists(path):
            continue
        t0 = time.time()
        trn, val, _ = fold(day, D, win=60)
        o = pd.DataFrame({'day': day, 'mint': val.mint.values, 'max_x': val.max_x.values, 'final_x': val.final_x.values})
        for k in LEVELS:
            for name, v in components(trn, val, D['BASE'], k, 3).items():
                o[name] = v
            o[f'H{k}'] = S.fit_miss(trn, val, D['BASE'], k)
            o[f'base{k}'] = (trn.max_x.values >= k).mean()
        atomic(o, path)
        print(f'{day} WL done {time.time() - t0:.0f}s, trn {len(trn)} rows from {trn.day.min()}', flush=True)
        del trn, val
        gc.collect()


def leakcheck(day, D):
    """Fold built with and without the later half (by mt) of the test-day tokens: F and U2 columns of everything that remains must not change."""
    U = D['U']
    full = fold(day, D)
    v = D['A'][D['A'].day == day]
    drop = set(v.mint[v.mt > v.mt.median()])
    keep = set(v.mint) - drop
    print(f'{day}: {len(v)} test tokens, removing {len(drop)}', flush=True)
    D2 = dict(D, A=D['A'][~D['A'].mint.isin(drop)], P=D['P'][~D['P'].mint.isin(drop)], C=D['C'][~D['C'].mint.isin(drop)])
    for t in ('PAIRS', 'FP'):
        D2[t] = D[t][~D[t].mint.isin(drop)] if 'mint' in D[t].columns else D[t]
    half = fold(day, D2)
    u2 = D['BASE'] + U.A_COLS + U.C_COLS + U.B_COLS + U.FAIL_COLS
    for name, i, cols in (('trn', 0, u2), ('val', 1, u2), ('trnF', 2, D['BASE'])):
        a, b = full[i], half[i]
        if name == 'val':
            a, b = a[a.mint.isin(keep)], b[b.mint.isin(keep)]
        a, b = (x.sort_values('mint').set_index('mint')[cols] for x in (a, b))
        pd.testing.assert_frame_equal(a, b)
        print(f'  {name}: {len(a)} rows x {len(cols)} columns identical', flush=True)
    print('leak check passed')


def v10_tp(R):                                             # same as v10_tp in scratch40
    Pm = R[[f'P{k}' for k in LEVELS]].values.copy()
    base = R[[f'base{k}' for k in LEVELS]].values
    Pm[:, 1:] = S.SHRINK * Pm[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    Pm = np.minimum.accumulate(Pm, axis=1)
    lv = np.array(LEVELS, float)
    return S.decide(Pm * (lv - 1 - COST) + (1 - Pm) * R[[f'H{k}' for k in LEVELS]].values)


def with_P(r, cbs):                                        # P_k = (lgb + et + mean of the chosen CatBoost seeds) / 3
    o = r[['day', 'mint', 'max_x', 'final_x'] + [f'H{k}' for k in LEVELS] + [f'base{k}' for k in LEVELS]].copy()
    for k in LEVELS:
        o[f'P{k}'] = ((r[f'lgb{k}'] + r[f'et{k}'] + r[[f'cb{s}_{k}' for s in cbs]].mean(axis=1)) / 3).values
    return o


def score():
    days = sorted(set.intersection(*(set(os.path.basename(f)[len(a) + 1:-8] for f in glob.glob(f'{FIT}/{a}_*.parquet') if not f.endswith('.tmp'))
                                     for a in ARM_NAMES)))
    days = [d for d in days if all(os.path.exists(f'{FIT}/{a}_{d}.parquet') for a in ARM_NAMES)]
    print(f'{len(days)} days with all four arms: {days[0] if days else "-"}..{days[-1] if days else "-"}')
    if not days:
        return
    raw = {a: pd.concat([pd.read_parquet(f'{FIT}/{a}_{d}.parquet') for d in days], ignore_index=True) for a in ARM_NAMES}
    # variant name: (arm file, CatBoost seeds)
    VAR = {'base10': ('base', range(10)), 'base1': ('base', [0]), 'base3': ('base', range(3)),
           'F': ('F', range(3)), 'U1': ('U1', range(3)), 'U2': ('U2', range(3))}
    COMP = [('S  (cb 10 seeds vs cb0)', 'base10', 'base1'), ('F  vs base', 'F', 'base3'), ('U1 vs base', 'U1', 'base3'), ('U2 vs base', 'U2', 'base3')]
    if all(os.path.exists(f'{FIT}/WL_{d}.parquet') for d in days):          # 4dq
        raw['WL'] = pd.concat([pd.read_parquet(f'{FIT}/WL_{d}.parquet') for d in days], ignore_index=True)
        VAR['WL'] = ('WL', range(3))
        COMP.append(('WL vs base', 'WL', 'base3'))
    R = {v: with_P(raw[a], cbs) for v, (a, cbs) in VAR.items()}
    dd = R['base3'].day.values
    ud = sorted(set(dd))
    for v, r in R.items():
        assert (r.mint.values == R['base3'].mint.values).all() and (r.day.values == dd).all(), f'{v}: rows differ from base'
    auc = {v: np.array([[roc_auc_score((r.max_x.values[dd == d] >= k).astype(int), r[f'P{k}'].values[dd == d]) for k in LEVELS] for d in ud])
                        for v, r in R.items()}
    pp = {}
    for v, r in R.items():
        tp = v10_tp(r)
        p = S.pnl(tp, r.max_x.values, r.final_x.values)
        pp[v] = pd.Series(p).groupby(dd).sum().reindex(ud).values
        buy = tp > 0
        print(f'{v:<7} AUC ' + ' '.join(f'tp{k} {auc[v][:, i].mean():.4f}' for i, k in enumerate(LEVELS)) +
              f' | trades {buy.sum():3d} hit {(r.max_x.values[buy] >= tp[buy]).mean() if buy.any() else float("nan"):.3f} '
              f'pnl {p.sum():+6.2f} days>0 {(pp[v] > 0).sum()}/{len(ud)}')
    rng = np.random.default_rng(0)
    for name, a, b in COMP:
        g = (auc[a] - auc[b]).mean(axis=1)
        gb = [g[rng.integers(0, len(ud), len(ud))].mean() for _ in range(2000)]
        x = pp[a] - pp[b]
        db = [x[rng.integers(0, len(ud), len(ud))].sum() for _ in range(2000)]
        glo = np.percentile(gb, 5)
        print(f'{name}: mean per-day AUC gain {g.mean():+.4f} 90% [{glo:+.4f}, {np.percentile(gb, 95):+.4f}] ({(g > 0).sum()}/{len(ud)} days)'
              f' | pnl diff {x.sum():+.2f} [{np.percentile(db, 5):+.2f}, {np.percentile(db, 95):+.2f}]')
        print(f'  -> {"PASS" if glo > 0 and x.sum() >= -5 else "FAIL"}')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'score'
    if mode == 'score':
        score()
    else:
        D = setup(load_u=mode != 'fitwl')
        if mode == 'fit':
            days = sys.argv[2:] or sorted(d for d in D['A'].day.unique() if FIRST <= d < D['LAST'])
            fit_days(days, D)
        elif mode == 'fitwl':
            fit_wl(sys.argv[2:] or sorted(d for d in D['A'].day.unique() if FIRST <= d < D['LAST']), D)
        elif mode == 'leakcheck':
            leakcheck(sys.argv[2], D)
        else:
            sys.exit(f'unknown mode {mode}')
