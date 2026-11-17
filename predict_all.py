"""Predict the current test day with every candidate right after a pull (4dj, 4dk): the tapes are then as the bot sees them.
Writes runs/auto_pred/<test day>_<tag>.csv with mint, tp, best EV. Candidates:
  full runs   v10 (ranked), v9, v11 (45-day window), v8, v7, v6, v10nw (v10 without wallet/curve-wallet features),
              v12 (v10 + 12 wallet features + 10 CatBoost seeds, 4dt)
  from v10's run, no refit:  v10m010/m015/m025/m030 (margin), v10lgb/v10et/v10cb (one model family alone, margin 0.2)
Usage: .venv/bin/python predict_all.py"""
import importlib.util, os, numpy as np, pandas as pd

OUT = 'runs/auto_pred'
os.makedirs(OUT, exist_ok=True)
td = pd.to_datetime(pd.read_csv('data/test.csv').mt.min(), unit='s').strftime('%Y-%m-%d')


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(tag, sub, mints, tp, best):
    o = sub[['mint']].merge(pd.DataFrame({'mint': mints, 'tp': tp}), on='mint', how='left').fillna({'tp': 0.0})
    o['ev'] = o.mint.map(best)
    o.to_csv(f'{OUT}/{td}_{tag}.csv', index=False)
    print(f'{td} {tag}: {(o.tp > 0).sum()} takes', flush=True)


def hook_families(m):
    """Wrap v10's fit_level/fit_miss so one run also yields each family's P, the training base rates and H."""
    rec = {'lgb': [], 'et': [], 'cb': [], 'base': [], 'H': []}

    def fit_level(trn, val, cols, k):
        y = (trn.max_x.values >= k).astype(int)
        mcs = 150 if k <= 5 else 80
        p = 0
        for seed in range(m.SEEDS):
            g = m.lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs,
                                     colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                                     random_state=seed, verbose=-1, n_jobs=4)
            p = p + g.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
        et = m.ExtraTreesClassifier(n_estimators=m.ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
        p_et = et.fit(m.slog(trn[cols]), y).predict_proba(m.slog(val[cols]))[:, 1]
        cb = m.CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=0, thread_count=4, verbose=0)
        p_cb = cb.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
        rec['lgb'].append(p / m.SEEDS); rec['et'].append(p_et); rec['cb'].append(p_cb); rec['base'].append(y.mean())
        return (p / m.SEEDS + p_et + p_cb) / 3

    orig_miss = m.fit_miss

    def fit_miss(trn, val, cols, k):
        h = orig_miss(trn, val, cols, k)
        rec['H'].append(h)
        return h

    m.fit_level, m.fit_miss = fit_level, fit_miss
    return rec


def family_ev(m, Pf, base, H):
    P = Pf.copy()
    P[:, 1:] = m.SHRINK * P[:, 1:] + (1 - m.SHRINK) * base[1:]
    P = np.minimum.accumulate(P, axis=1)
    return P * (np.array(m.LEVELS) - 1 - m.COST) + (1 - P) * H


RUNS = (('v10', 'solution.py'), ('v12', 'solution_v12.py'), ('v11', 'solution_v11.py'), ('v9', 'versions/solution_v9.py'),   # v12 and v11 first: the job is sometimes cut short
        ('v8', 'versions/solution_v8.py'), ('v7', 'versions/solution_v7.py'), ('v6', 'versions/solution_v6.py'), ('v10nw', 'solution.py'))
for tag, path in RUNS:
    if os.path.exists(f'{OUT}/{td}_{tag}.csv'):
        continue
    m = load(path)
    rec = hook_families(m) if tag == 'v10' else None
    if tag == 'v10nw':                                   # no buyer track records: least dependent on how complete the tapes are
        fc = m.feature_columns
        m.feature_columns = lambda d: [c for c in fc(d) if c not in m.W_COLS + m.CW_COLS]
    sub, TE, ev, P = m.main(out=f'{OUT}/{td}_{tag}_sub.csv')
    os.remove(f'{OUT}/{td}_{tag}_sub.csv')
    ev, mints = np.asarray(ev), TE.mint.values
    best = pd.Series(ev.max(axis=1), index=mints)
    save(tag, sub, mints, m.decide(ev, m.LEVELS, m.MARGIN), best)
    if rec is not None:
        for mg in (0.10, 0.15, 0.25, 0.30):
            save(f'v10m{int(round(mg * 100)):03d}', sub, mints, m.decide(ev, m.LEVELS, mg), best)
        n = len(m.LEVELS)
        H, base = np.column_stack(rec['H'][:n]), np.array(rec['base'][:n])
        for fam in ('lgb', 'et', 'cb'):
            e = family_ev(m, np.column_stack(rec[fam][:n]), base, H)
            save(f'v10{fam}', sub, mints, m.decide(e, m.LEVELS, m.MARGIN), pd.Series(e.max(axis=1), index=mints))
