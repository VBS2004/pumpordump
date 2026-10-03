"""Holdings at the snapshot (research.md 4s): who still holds what at migration + 60 s.
Net position per wallet = curve buys - curve sells (executed) + pool buys - pool sells (ts_rel <= 60)."""
import os, numpy as np, pandas as pd

DATA = 'data'
WSOL = 'So11111111111111111111111111111111111111112'
SUPPLY = 1e9
CACHE = 'cache/feat_hold.parquet'


def tape(day, table):
    for path in (f'{DATA}/trades/day={day}/{table}.parquet', f'{DATA}/day_{day}_{table}.parquet'):
        if os.path.exists(path):
            return path
    return None


def hold_features(day, mints, creator):
    c = pd.read_parquet(tape(day, 'pumpfun_all_swaps'), columns=['mint', 'wallet', 'direction', 'failed', 'tok', 'ts'])
    c = c[c.mint.isin(mints) & (c.failed == 0)]
    cbuy = c.direction.str.lower().str.startswith('b')
    c = c.assign(signed=np.where(cbuy, c.tok, -c.tok), bought=np.where(cbuy, c.tok, 0.0), sold=np.where(cbuy, 0.0, c.tok))
    a = pd.read_parquet(tape(day, 'pumpswap_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'base_token', 'tok', 'ts_rel'])
    a = a[a.mint.isin(mints) & a.ts_rel.between(0, 60)]
    raw = a.direction.str.upper().str.startswith('B')
    abuy = np.where(a.base_token == WSOL, ~raw, raw)
    a = a.assign(signed=np.where(abuy, a.tok, -a.tok), bought=np.where(abuy, a.tok, 0.0), sold=np.where(abuy, 0.0, a.tok))

    pos = pd.concat([c.rename(columns={'wallet': 'w'})[['mint', 'w', 'signed', 'bought', 'sold']],
                     a.rename(columns={'signing_wallet': 'w'})[['mint', 'w', 'signed', 'bought', 'sold']]])
    pw = pos.groupby(['mint', 'w'])[['signed', 'bought', 'sold']].sum()
    hold = pw.signed.clip(lower=0)

    f = pd.DataFrame(index=sorted(mints))
    srt = hold.sort_values(ascending=False).groupby(level='mint')
    for n in (1, 5, 10):
        f[f'h_top{n}'] = srt.head(n).groupby(level='mint').sum() / SUPPLY
    f['h_float'] = hold.groupby(level='mint').sum() / SUPPLY - f.h_top10
    f['h_holders'] = (hold > 0.001 * SUPPLY).groupby(level='mint').sum()

    key = pd.MultiIndex.from_arrays([f.index, f.index.map(creator)])
    cr = pw.reindex(key)
    f['h_creator'] = cr.signed.clip(lower=0).values / SUPPLY
    f['h_creator_sold'] = (cr.sold / cr.bought.where(cr.bought > 0)).values

    cb = c.groupby(['mint', 'wallet'])[['bought', 'sold']].sum()
    top_buyers = cb.bought.sort_values(ascending=False).groupby(level='mint').head(10).index
    tb = pw.reindex(top_buyers)
    f['h_top10buyers_sold'] = (tb.sold.groupby(level='mint').sum() / tb.bought.groupby(level='mint').sum())

    first = c.groupby('mint').ts.min()
    fb = c[cbuy.values].groupby(['mint', 'wallet']).ts.min()
    early = fb[fb.values <= first.reindex(fb.index.get_level_values('mint')).values + 5].index
    f['h_early'] = hold.reindex(early).fillna(0).groupby(level='mint').sum() / SUPPLY
    return f.reindex(columns=['h_top1', 'h_top5', 'h_top10', 'h_float', 'h_holders', 'h_creator', 'h_creator_sold',
                              'h_top10buyers_sold', 'h_early'])


def build(force=False):
    if os.path.exists(CACHE) and not force:
        cached = pd.read_parquet(CACHE)
        need = set(pd.read_csv(f'{DATA}/train.csv', usecols=['mint']).mint) | set(pd.read_csv(f'{DATA}/test.csv', usecols=['mint']).mint)
        if need <= set(cached.mint):
            return cached
        print(f'{CACHE} is stale ({len(need - set(cached.mint))} mints missing), rebuilding', flush=True)
    tr = pd.read_csv(f'{DATA}/train.csv', usecols=['mint', 'mt'])
    te = pd.read_csv(f'{DATA}/test.csv', usecols=['mint', 'mt'])
    uni = pd.concat([tr, te]).drop_duplicates('mint')
    uni['day'] = pd.to_datetime(uni.mt, unit='s').dt.strftime('%Y-%m-%d')
    cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv', usecols=['mint', 'creator']).drop_duplicates('mint').set_index('mint').creator
    parts = []
    for day, u in uni.groupby('day'):
        parts.append(hold_features(day, set(u.mint), cre))
        print(day, len(parts[-1]), flush=True)
    out = pd.concat(parts).rename_axis('mint').reset_index()
    out.to_parquet(CACHE)
    return out


if __name__ == '__main__':
    build(force=True)
