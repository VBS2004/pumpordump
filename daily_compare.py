"""Daily routine after ./pull_day.sh:
1. score every saved runs/sub_<version>_<day>.csv whose day now has labels (train.csv + archived windows);
2. run each version on the current test day and save runs/sub_<version>_<test day>.csv.
Usage: .venv/bin/python daily_compare.py [v7 v8 ...]   (default: all versions below)"""
import sys, glob, os, re, importlib.util
import numpy as np, pandas as pd

VERSIONS = {'v6': 'versions/solution_v6.py', 'v7': 'versions/solution_v7.py', 'v8': 'versions/solution_v8.py', 'v9': 'versions/solution_v9.py', 'v10': 'solution.py', 'v11': 'solution_v11.py'}


def labels():
    files = sorted(glob.glob('data_archive/*.csv')) + ['data/train.csv']
    L = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates('mint', keep='last')
    L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
    return L


def score_saved(L):
    rows = []
    for f in sorted(glob.glob('runs/sub_v*_????-??-??.csv')):
        ver, day = re.match(r'runs/sub_(v\w+)_(\d{4}-\d\d-\d\d)\.csv', f).groups()
        s = pd.read_csv(f)
        b = s[s.tp > 0].merge(L[['mint', 'max_x', 'final_x']], on='mint', how='left')
        if not (L.day == day).any():
            continue
        lab = b.max_x.notna()
        pnl = np.where(b.max_x >= b.tp, b.tp - 1.3, np.maximum(b.final_x - 1.3, -1.0))
        rows.append({'day': day, 'version': ver, 'takes': len(b), 'labelled': int(lab.sum()),
                     'hits': int((b.max_x >= b.tp).sum()), 'pnl_labelled': round(float(np.nansum(pnl[lab])), 2)})
    return pd.DataFrame(rows)


def run_version(ver, path, test_day):
    spec = importlib.util.spec_from_file_location(f'sol_{ver}', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = f'runs/sub_{ver}_{test_day}.csv'
    m.main(out=out)
    s = pd.read_csv(out)
    return {'version': ver, 'takes': int((s.tp > 0).sum()), 'tp': s.tp[s.tp > 0].value_counts().sort_index().to_dict()}


if __name__ == '__main__':
    vers = sys.argv[1:] or list(VERSIONS)
    L = labels()
    sc = score_saved(L)
    if len(sc):
        print('Saved picks scored on labels (pnl over labelled buys; buys after 22:00 UTC of the newest day have no label yet):')
        print(sc.pivot_table(index='day', columns='version', values='pnl_labelled').round(2).to_string())
        print(sc.to_string(index=False))
    test_day = pd.to_datetime(pd.read_csv('data/test.csv').mt, unit='s').dt.strftime('%Y-%m-%d').iloc[0]
    print(f'\nPredictions for test day {test_day}:')
    preds = [run_version(v, VERSIONS[v], test_day) for v in vers]
    print(pd.DataFrame(preds).to_string(index=False))
    subs = {v: pd.read_csv(f'runs/sub_{v}_{test_day}.csv') for v in vers}
    for a in vers:
        for b in vers:
            if a < b:
                A, B = set(subs[a].mint[subs[a].tp > 0]), set(subs[b].mint[subs[b].tp > 0])
                print(f'  shared picks {a}/{b}: {len(A & B)} of {len(A | B)}')
