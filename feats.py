"""Per-token features from the tapes, built one day at a time.

Everything uses only information at or before migration + 60 s:
  pool tape rows have ts_rel in [0, 60]; curve tape rows are all before migration.
No feature looks at other tokens' outcomes.
"""
import os, numpy as np, pandas as pd

DATA = 'data'
WSOL = 'So11111111111111111111111111111111111111112'
CACHE = 'cache/feat_v1.parquet'


def _safe_div(a, b):
    return a / b.where(b > 0)


def pool_features(day, mints):
    cols = ['mint', 'ts', 'ts_rel', 'slot', 'tx_idx', 'signing_wallet', 'fee_payer', 'direction', 'base_token',
            'sol', 'tok', 'new_price', 'pool_base_token_reserves_before', 'pool_quote_token_reserves_before',
            'pool_base_token_reserves_after', 'pool_quote_token_reserves_after', 'coin_creator']
    a = pd.read_parquet(f'{DATA}/day_{day}_pumpswap_all_swaps.parquet', columns=cols)
    a = a[a.mint.isin(mints)].sort_values(['mint', 'ts', 'slot', 'tx_idx'], kind='stable').reset_index(drop=True)
    assert a.ts_rel.between(0, 60).all()

    raw_buy = a.direction.str.upper().str.startswith('B')
    a['buy'] = np.where(a.base_token == WSOL, ~raw_buy, raw_buy)          # buy of the memecoin
    a['bsol'] = a.sol.where(a.buy, 0.0)
    a['ssol'] = a.sol.where(~a.buy, 0.0)
    a['net'] = a.bsol - a.ssol
    a['win'] = np.select([a.ts_rel < 15, a.ts_rel < 30], [0, 1], 2)
    # price before the first trade, on the same scale as new_price
    scale = a.new_price / (a.pool_quote_token_reserves_after / a.pool_base_token_reserves_after)
    a['price_before'] = (a.pool_quote_token_reserves_before / a.pool_base_token_reserves_before) * scale

    g = a.groupby('mint')
    f = pd.DataFrame(index=g.size().index)
    vol = g.sol.sum()
    f['p_vol'] = vol
    f['p_buy_share'] = g.bsol.sum() / vol
    f['p_buy_cnt_share'] = g.buy.mean()
    f['p_net_frac'] = g.net.sum() / vol
    f['p_max_buy'] = g.bsol.max()
    f['p_max_buy_frac'] = f.p_max_buy / vol
    f['p_max_sell_frac'] = g.ssol.max() / vol

    w = a.groupby(['mint', 'win'])
    wv = w.sol.sum().unstack(fill_value=0.0).reindex(columns=[0, 1, 2], fill_value=0.0)
    wb = w.bsol.sum().unstack(fill_value=0.0).reindex(columns=[0, 1, 2], fill_value=0.0)
    wp = w.new_price.last().unstack().reindex(columns=[0, 1, 2])
    for i in range(3):
        f[f'p_vol_w{i}'] = wv[i]
        f[f'p_bs_w{i}'] = _safe_div(wb[i], wv[i])
    f['p_mom'] = np.log((wv[2] / 30 + 0.01) / (wv[0] / 15 + 0.01))
    f['p_mom_mid'] = np.log((wv[1] / 15 + 0.01) / (wv[0] / 15 + 0.01))
    late = a[a.ts_rel >= 45]
    f['p_net_last15_frac'] = (late.groupby('mint').net.sum() / vol).reindex(f.index).fillna(0.0)
    f['p_vol_first5_frac'] = (a[a.ts_rel < 5].groupby('mint').sol.sum() / vol).reindex(f.index).fillna(0.0)
    f['p_first_t'] = g.ts_rel.min()
    f['p_last_t'] = g.ts_rel.max()

    # wallets
    pw = a.groupby(['mint', 'signing_wallet'])
    pv = pw.sol.sum()
    f['p_nwallet'] = pv.groupby('mint').size()
    f['p_tpw'] = g.size() / f.p_nwallet
    f['p_top_share'] = pv.groupby('mint').max() / vol
    f['p_hhi'] = (pv ** 2).groupby('mint').sum() / vol ** 2
    pb, ps = pw.bsol.sum(), pw.ssol.sum()
    both = (pb > 0) & (ps > 0)
    f['p_rt_share'] = ((pb + ps)[both].groupby('mint').sum() / vol).reindex(f.index).fillna(0.0)
    cre_sell = a[(a.signing_wallet == a.coin_creator) & ~a.buy]
    f['p_creator_sell_frac'] = (cre_sell.groupby('mint').sol.sum() / vol).reindex(f.index).fillna(0.0)

    # price path
    p0 = g.new_price.first()
    pl = g.new_price.last()
    pmax, pmin = g.new_price.max(), g.new_price.min()
    pb0 = g.price_before.first()
    f['p_ret_open'] = pl / pb0
    f['p_ret'] = pl / p0
    f['p_peak'] = pmax / pb0
    f['p_dd'] = pl / pmax
    f['p_low'] = pmin / pb0
    f['p_r1'] = wp[0] / pb0
    f['p_r2'] = wp[1] / wp[0]
    f['p_r3'] = wp[2] / wp[1]
    # depth
    q_last = g.pool_quote_token_reserves_after.last() / 1e9
    q_open = g.pool_quote_token_reserves_before.first() / 1e9
    f['p_depth'] = q_last
    f['p_depth_growth'] = q_last / q_open
    # bots: trades sharing a slot, someone else paying the fee
    a['slot_n'] = a.groupby(['mint', 'slot']).sol.transform('size')
    f['p_slot_share'] = (a.sol.where(a.slot_n >= 2, 0.0).groupby(a.mint).sum() / vol)
    f['p_nslots'] = a.groupby('mint').slot.nunique()
    f['p_fp_diff'] = (a.fee_payer != a.signing_wallet).groupby(a.mint).mean()

    # (mint, wallet) tables for the cross features
    pool_buy = pb[pb > 0]
    pool_sell = ps[ps > 0]
    return f.replace([np.inf, -np.inf], np.nan), pool_buy, pool_sell


def curve_features(day, mints, mt):
    cols = ['mint', 'wallet', 'direction', 'failed', 'sol', 'ts', 'fee_payer', 'signing_wallet', 'slot']
    c = pd.read_parquet(f'{DATA}/day_{day}_pumpfun_all_swaps.parquet', columns=cols)
    c = c[c.mint.isin(mints)]
    ok = c[c.failed == 0].copy()
    ok['buy'] = ok.direction.str.lower().str.startswith('b')
    ok['bsol'] = ok.sol.where(ok.buy, 0.0)
    ok['ssol'] = ok.sol.where(~ok.buy, 0.0)
    ok['mt'] = ok.mint.map(mt)
    ok['before'] = ok.mt - ok.ts                                              # seconds before migration
    g = ok.groupby('mint')
    f = pd.DataFrame(index=g.size().index)
    vol = g.sol.sum()
    bvol = g.bsol.sum()
    f['c_vol'] = vol
    f['c_sell_share'] = g.ssol.sum() / vol
    f['c_max_buy_frac'] = g.bsol.max() / bvol
    f['c_dur'] = g.before.max()
    f['c_last10_frac'] = ok[ok.before <= 600].groupby('mint').sol.sum().reindex(f.index).fillna(0.0) / vol
    f['c_last60_frac'] = ok[ok.before <= 60].groupby('mint').sol.sum().reindex(f.index).fillna(0.0) / vol
    cw = ok.groupby(['mint', 'wallet'])
    cb, cs = cw.bsol.sum(), cw.ssol.sum()
    f['c_nwallet'] = (cb + cs).groupby('mint').size()
    f['c_top_buy_share'] = cb.groupby('mint').max() / bvol
    f['c_hhi'] = (cb ** 2).groupby('mint').sum() / bvol ** 2
    both = (cb > 0) & (cs > 0)
    f['c_rt_share'] = ((cb + cs)[both].groupby('mint').sum() / vol).reindex(f.index).fillna(0.0)
    f['c_fp_diff'] = (ok.fee_payer != ok.signing_wallet).groupby(ok.mint).mean()
    ok['slot_n'] = ok.groupby(['mint', 'slot']).sol.transform('size')
    f['c_slot_share'] = ok.sol.where(ok.slot_n >= 2, 0.0).groupby(ok.mint).sum() / vol
    nf = c[c.failed != 0].groupby('mint').size().reindex(f.index).fillna(0.0)
    f['c_fail_share'] = nf / (nf + g.size())
    return f.replace([np.inf, -np.inf], np.nan), cb[cb > 0], cs[cs > 0]


def cross_features(f_index, pool_buy, pool_sell, curve_buy, curve_sell):
    """How much of the first minute on the pool comes from wallets that were already on the curve."""
    out = pd.DataFrame(index=f_index)
    cb_idx = curve_buy.index
    cs_idx = curve_sell.index
    pbm = pool_buy.index.isin(cb_idx)
    out['x_buy_from_curve_buyers'] = (pool_buy[pbm].groupby('mint').sum() / pool_buy.groupby('mint').sum()).reindex(f_index)
    psm = pool_sell.index.isin(cb_idx)
    out['x_sell_from_curve_buyers'] = (pool_sell[psm].groupby('mint').sum() / pool_sell.groupby('mint').sum()).reindex(f_index)
    pss = pool_sell.index.isin(cs_idx)
    out['x_sell_from_curve_sellers'] = (pool_sell[pss].groupby('mint').sum() / pool_sell.groupby('mint').sum()).reindex(f_index)
    return out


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
    parts = []
    for day, u in uni.groupby('day'):
        mints = set(u.mint)
        mt = u.set_index('mint').mt
        pf, pbuy, psell = pool_features(day, mints)
        cf, cbuy, csell = curve_features(day, mints, mt)
        xf = cross_features(pf.index, pbuy, psell, cbuy, csell)
        parts.append(pf.join(cf, how='left').join(xf, how='left'))
        print(day, len(parts[-1]), flush=True)
    feat = pd.concat(parts).rename_axis('mint').reset_index()
    os.makedirs('cache', exist_ok=True)
    feat.to_parquet(CACHE)
    return feat


if __name__ == '__main__':
    build(force=True)
