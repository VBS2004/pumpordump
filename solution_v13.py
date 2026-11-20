# %% [markdown]
# # Pump or Dump: first-minute pool features, one model per exit level, expected-profit rule
#
# Each rotation this notebook trains from scratch on the labelled window and decides the day's tokens.
#
# 1. Features per token from the tapes: the first 60 s on the pool, the bonding curve, launch data,
#    who still holds the supply at the snapshot, and the track records of the token's first-minute pool buyers
#    and of its bonding-curve buyers (records built from both kinds of buys), plus a label-lagged reputation of its first-minute
#    buyers (outcome vs the trailing base rate, bad/good wallet lists; v12).
#    Every feature uses only information at or before migration + 60 s.
# 2. Per exit level k in LEVELS, P(max_x >= k) = equal average of LightGBM (ten seeds), ExtraTrees (1000 trees) and CatBoost (ten seeds).
# 3. For each token, expected profit at level k is `P_k * (k - 1.3) + (1 - P_k) * H_k`, where `H_k` is the
#    token's predicted held outcome if it misses k (a regressor trained on the window's misses). Buy at the level with the best
#    expected profit if it clears MARGIN, otherwise skip (`tp = 0`). Each token is decided on its own.
#    For levels above 3, P is first shrunk 30% toward the training base rate (the max over levels is optimistic).
# v11: the labelled window is extended to WINDOW_DAYS days with `train_archive.csv` (older labels the rotation mounts but
#    does not load by default). Only days whose two tapes are mounted are used, so features exist for every training token.
# v12: twelve wallet features from the public-notebook idea (A/C parts, adapted) and CatBoost averaged over ten seeds (4do/4dt).
# v13: v12 + on the test day, each level's P is the mean of ours and the calibrated P of the released notebook "solution by viktorparamonov v11"
#    (run unmodified in its own namespace, trained on the same labelled window); shrink, monotone step, miss model and decision rule are unchanged (4ed/4ee).

# %%
import os, gc, glob, traceback, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
try:
    from catboost import CatBoostClassifier          # in the Kaggle image; without it the run falls back to two families
except ImportError:
    CatBoostClassifier = None

CANDIDATES = ['/kaggle/input/competitions/memecoins-pump-or-dump', 'data']
DATA = next(p for p in CANDIDATES if os.path.exists(p))
OUT_DIR = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'

COST = 0.3
LEVELS = [3, 4, 5, 7]
MARGIN = 0.2
WINDOW_DAYS = 30            # v12: 30 days (longer windows did not pass on cold days, 4dw); the archive loader is kept from v11
SHRINK = 0.7                # v10: P_k for k >= 4 is pulled toward the training base rate (winner's curse across levels, 4bp/4bq)
SEEDS = 10                  # LightGBM seeds per model (4av: 3 -> 10 halves the run-to-run noise)
ET_TREES = 1000             # ExtraTrees trees per model (4av: 300 -> 1000)
CB_SEEDS = 10               # v12: CatBoost averaged over 10 seeds (4do/4dt)
VP_BLEND = True             # v13: mean of our P and viktorparamonov v11's calibrated P on the test day (4ed/4ee)
WSOL = 'So11111111111111111111111111111111111111112'
HOLD_COLS = ['h_top1', 'h_top5', 'h_top10', 'h_float', 'h_holders', 'h_creator', 'h_creator_sold',
             'h_top10buyers_sold', 'h_early']
W_COLS = ['w_snipe_share', 'w_repeat_share', 'w_rep_mean', 'w_smart_share', 'w_cold_share']
CW_COLS = ['cw_rep_mean', 'cw_smart_share', 'cw_cold_share']
A_COLS = ['a_xt_all', 'a_xtn_all', 'a_known_all', 'a_known_n_all', 'a_xt_72h', 'a_xtn_72h', 'a_known_72h', 'a_known_n_72h']
C_COLS = ['c_bad_n', 'c_bad_sol', 'c_good_n', 'c_good_sol']
DAY, GAP = 86400, 7200


def tape(day, table):
    """Path of one day's tape: folders locally or on the bot, flat file names on Kaggle."""
    for path in (f'{DATA}/trades/day={day}/{table}.parquet', f'{DATA}/day_{day}_{table}.parquet'):
        if os.path.exists(path):
            return path
    return None


# %% [markdown]
# ## Features
# Pool tape rows have `ts_rel` between 0 and 60 s; curve tape rows are all before migration.
# Direction on the pool is relative to `base_token`, so it is normalised against WSOL.

# %%
def _div(a, b):
    return a / b.where(b > 0)


def pool_features(day, mints):
    path = tape(day, 'pumpswap_all_swaps')
    if path is None:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float)
    cols = ['mint', 'ts', 'ts_rel', 'slot', 'tx_idx', 'signing_wallet', 'fee_payer', 'direction', 'base_token',
            'sol', 'new_price', 'pool_base_token_reserves_before', 'pool_quote_token_reserves_before',
            'pool_base_token_reserves_after', 'pool_quote_token_reserves_after', 'coin_creator']
    a = pd.read_parquet(path, columns=cols)
    a = a[a.mint.isin(mints) & a.ts_rel.between(0, 60)]
    a = a.sort_values(['mint', 'ts', 'slot', 'tx_idx'], kind='stable').reset_index(drop=True)

    raw_buy = a.direction.str.upper().str.startswith('B')
    a['buy'] = np.where(a.base_token == WSOL, ~raw_buy, raw_buy)          # buy of the memecoin
    a['bsol'] = a.sol.where(a.buy, 0.0)
    a['ssol'] = a.sol.where(~a.buy, 0.0)
    a['net'] = a.bsol - a.ssol
    a['win'] = np.select([a.ts_rel < 15, a.ts_rel < 30], [0, 1], 2)
    scale = a.new_price / (a.pool_quote_token_reserves_after / a.pool_base_token_reserves_after)
    a['price_before'] = (a.pool_quote_token_reserves_before / a.pool_base_token_reserves_before) * scale

    g = a.groupby('mint')
    f = pd.DataFrame(index=g.size().index)
    f['n_pool'] = g.size()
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
        f[f'p_bs_w{i}'] = _div(wb[i], wv[i])
    f['p_mom'] = np.log((wv[2] / 30 + 0.01) / (wv[0] / 15 + 0.01))
    f['p_mom_mid'] = np.log((wv[1] / 15 + 0.01) / (wv[0] / 15 + 0.01))
    f['p_net_last15_frac'] = (a[a.ts_rel >= 45].groupby('mint').net.sum() / vol).reindex(f.index).fillna(0.0)
    f['p_vol_first5_frac'] = (a[a.ts_rel < 5].groupby('mint').sol.sum() / vol).reindex(f.index).fillna(0.0)
    f['p_first_t'] = g.ts_rel.min()
    f['p_last_t'] = g.ts_rel.max()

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

    p0, pl = g.new_price.first(), g.new_price.last()
    pmax, pmin, pb0 = g.new_price.max(), g.new_price.min(), g.price_before.first()
    f['p_ret_open'] = pl / pb0
    f['p_ret'] = pl / p0
    f['p_peak'] = pmax / pb0
    f['p_dd'] = pl / pmax
    f['p_low'] = pmin / pb0
    f['p_r1'] = wp[0] / pb0
    f['p_r2'] = wp[1] / wp[0]
    f['p_r3'] = wp[2] / wp[1]
    q_last = g.pool_quote_token_reserves_after.last() / 1e9
    q_open = g.pool_quote_token_reserves_before.first() / 1e9
    f['p_depth'] = q_last
    f['p_depth_growth'] = q_last / q_open
    a['slot_n'] = a.groupby(['mint', 'slot']).sol.transform('size')
    f['p_slot_share'] = a.sol.where(a.slot_n >= 2, 0.0).groupby(a.mint).sum() / vol
    f['p_nslots'] = g.slot.nunique()
    f['p_fp_diff'] = (a.fee_payer != a.signing_wallet).groupby(a.mint).mean()
    return f.replace([np.inf, -np.inf], np.nan), pb[pb > 0], ps[ps > 0]


def curve_features(day, mints, mt):
    path = tape(day, 'pumpfun_all_swaps')
    if path is None:
        return pd.DataFrame(), pd.Series(dtype=float), pd.Series(dtype=float)
    cols = ['mint', 'wallet', 'direction', 'failed', 'sol', 'ts', 'fee_payer', 'signing_wallet', 'slot']
    c = pd.read_parquet(path, columns=cols)
    c = c[c.mint.isin(mints)]
    ok = c[c.failed == 0].copy()                                           # failed = 1 rows are reverted attempts
    ok['buy'] = ok.direction.str.lower().str.startswith('b')
    ok['bsol'] = ok.sol.where(ok.buy, 0.0)
    ok['ssol'] = ok.sol.where(~ok.buy, 0.0)
    ok['before'] = ok.mint.map(mt) - ok.ts                                 # seconds before migration
    g = ok.groupby('mint')
    f = pd.DataFrame(index=g.size().index)
    f['n_curve'] = g.size()
    vol, bvol = g.sol.sum(), g.bsol.sum()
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
    f['n_failed'] = nf
    f['c_fail_share'] = nf / (nf + g.size())
    return f.replace([np.inf, -np.inf], np.nan), cb[cb > 0], cs[cs > 0]


def cross_features(index, pool_buy, pool_sell, curve_buy, curve_sell):
    """Share of the first minute on the pool done by wallets that were already on the curve."""
    out = pd.DataFrame(index=index)
    if len(pool_buy) == 0 or len(curve_buy) == 0:
        return out
    tot_b, tot_s = pool_buy.groupby('mint').sum(), pool_sell.groupby('mint').sum()
    out['x_buy_from_curve_buyers'] = (pool_buy[pool_buy.index.isin(curve_buy.index)].groupby('mint').sum() / tot_b).reindex(index)
    out['x_sell_from_curve_buyers'] = (pool_sell[pool_sell.index.isin(curve_buy.index)].groupby('mint').sum() / tot_s).reindex(index)
    out['x_sell_from_curve_sellers'] = (pool_sell[pool_sell.index.isin(curve_sell.index)].groupby('mint').sum() / tot_s).reindex(index)
    return out


def hold_features(day, mints, creator):
    """Holdings at the snapshot: net tokens per wallet = curve buys - curve sells + pool buys - pool sells (first 60 s).
    The curve always sells 793.1M of the 1B supply, so a wallet that bought the whole curve holds 79%."""
    cpath, ppath = tape(day, 'pumpfun_all_swaps'), tape(day, 'pumpswap_all_swaps')
    if cpath is None or ppath is None:
        return pd.DataFrame()
    c = pd.read_parquet(cpath, columns=['mint', 'wallet', 'direction', 'failed', 'tok', 'ts'])
    c = c[c.mint.isin(mints) & (c.failed == 0)]
    cbuy = c.direction.str.lower().str.startswith('b')
    c = c.assign(signed=np.where(cbuy, c.tok, -c.tok), bought=np.where(cbuy, c.tok, 0.0), sold=np.where(cbuy, 0.0, c.tok))
    a = pd.read_parquet(ppath, columns=['mint', 'signing_wallet', 'direction', 'base_token', 'tok', 'ts_rel'])
    a = a[a.mint.isin(mints) & a.ts_rel.between(0, 60)]
    raw = a.direction.str.upper().str.startswith('B')
    abuy = np.where(a.base_token == WSOL, ~raw, raw)
    a = a.assign(signed=np.where(abuy, a.tok, -a.tok), bought=np.where(abuy, a.tok, 0.0), sold=np.where(abuy, 0.0, a.tok))

    pos = pd.concat([c.rename(columns={'wallet': 'w'})[['mint', 'w', 'signed', 'bought', 'sold']],
                     a.rename(columns={'signing_wallet': 'w'})[['mint', 'w', 'signed', 'bought', 'sold']]])
    pw = pos.groupby(['mint', 'w'])[['signed', 'bought', 'sold']].sum()
    hold = pw.signed.clip(lower=0)
    supply = 1e9

    f = pd.DataFrame(index=sorted(mints))
    srt = hold.sort_values(ascending=False).groupby(level='mint')
    for n in (1, 5, 10):
        f[f'h_top{n}'] = srt.head(n).groupby(level='mint').sum() / supply
    f['h_float'] = hold.groupby(level='mint').sum() / supply - f.h_top10
    f['h_holders'] = (hold > 0.001 * supply).groupby(level='mint').sum()
    key = pd.MultiIndex.from_arrays([f.index, f.index.map(creator)])
    cr = pw.reindex(key)
    f['h_creator'] = cr.signed.clip(lower=0).values / supply
    f['h_creator_sold'] = (cr.sold / cr.bought.where(cr.bought > 0)).values
    cb = c.groupby(['mint', 'wallet'])[['bought', 'sold']].sum()
    tb = pw.reindex(cb.bought.sort_values(ascending=False).groupby(level='mint').head(10).index)
    f['h_top10buyers_sold'] = tb.sold.groupby(level='mint').sum() / tb.bought.groupby(level='mint').sum()
    first = c.groupby('mint').ts.min()
    fb = c[cbuy.values].groupby(['mint', 'wallet']).ts.min()
    early = fb[fb.values <= first.reindex(fb.index.get_level_values('mint')).values + 5].index
    f['h_early'] = hold.reindex(early).fillna(0).groupby(level='mint').sum() / supply
    return f.reindex(columns=HOLD_COLS)


def build_features(tokens, creator):
    """tokens: DataFrame with mint, mt, day; creator: Series mint -> creator wallet.
    One day of tapes at a time, only the columns needed."""
    parts = []
    for day, u in tokens.groupby('day'):
        mints, mt = set(u.mint), u.set_index('mint').mt
        pf, pbuy, psell = pool_features(day, mints)
        cf, cbuy, csell = curve_features(day, mints, mt)
        if len(pf) == 0:
            continue
        hf = hold_features(day, mints, creator)
        parts.append(pf.join(cf, how='left').join(cross_features(pf.index, pbuy, psell, cbuy, csell), how='left')
                     .join(hf, how='left'))
    return pd.concat(parts).rename_axis('mint').reset_index()


# %% [markdown]
# ## Wallet features
# A participation is a (token, wallet) pair: SOL the wallet bought in the token's first 60 s on the pool, and when.
# Curve participation: SOL the wallet bought on the token's bonding curve before migration (successful buys only).
# Label-free: how often a buyer sniped (bought in the first 5 s) other tokens in the previous 14 days of tapes
# (tapes inside the labelled window only, so the run does not depend on which older tapes are mounted).
# Track record: share of a wallet's earlier tokens (pool or curve buys) that reached 3x, shrunk toward 14% with 5 pseudo-tokens.
# One-hour rule: a training token sees only tokens with mt_j + 3600 <= mt_i; a test-day token sees only the
# labelled window (as of test day start - 3600, i.e. mt_j <= start - 7200).

# %%
def pool_tape_days():
    days = [os.path.basename(p)[4:14] for p in glob.glob(f'{DATA}/day_*_pumpswap_all_swaps.parquet')]
    days += [os.path.basename(os.path.dirname(p))[4:14] for p in glob.glob(f'{DATA}/trades/day=*/pumpswap_all_swaps.parquet')]
    return sorted(set(days))


def curve_tape_days():
    days = [os.path.basename(p)[4:14] for p in glob.glob(f'{DATA}/day_*_pumpfun_all_swaps.parquet')]
    days += [os.path.basename(os.path.dirname(p))[4:14] for p in glob.glob(f'{DATA}/trades/day=*/pumpfun_all_swaps.parquet')]
    return sorted(set(days))


def wallet_participation(lo=None, hi=None):
    """Only tape days in [lo, hi] are read, so the result does not depend on which other days are mounted."""
    parts = []
    for day in pool_tape_days():
        if (lo and day < lo) or (hi and day > hi):
            continue
        a = pd.read_parquet(tape(day, 'pumpswap_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'base_token', 'sol', 'ts_rel'])
        a = a[a.ts_rel.between(0, 60)]
        raw = a.direction.str.upper().str.startswith('B')
        a = a[np.where(a.base_token == WSOL, ~raw, raw)]
        g = a.groupby(['mint', 'signing_wallet']).agg(bsol=('sol', 'sum'), t_first=('ts_rel', 'min')).reset_index()
        g['day'] = day
        parts.append(g.rename(columns={'signing_wallet': 'w'}))
    return pd.concat(parts, ignore_index=True)


def curve_participation(lo=None, hi=None):
    """Per (token, wallet): SOL bought in successful curve buys before migration. Window days only, like the pool table."""
    parts = []
    for day in pool_tape_days():
        if (lo and day < lo) or (hi and day > hi):
            continue
        c = pd.read_parquet(tape(day, 'pumpfun_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'sol', 'failed', 'ts_rel'])
        c = c[(c.failed == 0) & (c.direction == 'buy') & (c.ts_rel <= 0)]
        g = c.groupby(['mint', 'signing_wallet']).sol.sum().reset_index()
        g.columns = ['mint', 'w', 'bsol']
        g['day'] = day
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def wallet_label_free(P, token_days, lookback=14, snipe_s=5, snipe_n=5):
    daily = P.assign(snipe=P.t_first <= snipe_s).groupby(['w', 'day']).agg(n_tok=('mint', 'nunique'), n_snipe=('snipe', 'sum')).reset_index()
    daily['d'] = pd.to_datetime(daily.day)
    out = []
    for day, mints in token_days.groupby(token_days).groups.items():
        D = pd.Timestamp(day)
        hist = daily[(daily.d < D) & (daily.d >= D - pd.Timedelta(days=lookback))].groupby('w')[['n_tok', 'n_snipe']].sum()
        q = P[P.mint.isin(mints) & (P.day == day)].merge(hist, left_on='w', right_index=True, how='left').fillna({'n_tok': 0, 'n_snipe': 0})
        tot = q.groupby('mint').bsol.sum()
        out.append(pd.DataFrame({'w_snipe_share': q.bsol.where(q.n_snipe >= snipe_n, 0).groupby(q.mint).sum() / tot,
                                 'w_repeat_share': q.bsol.where(q.n_tok >= 1, 0).groupby(q.mint).sum() / tot}))
    return pd.concat(out)


def wallet_history(P, labels):
    H = P.merge(labels[['mint', 'mt', 'max_x']], on='mint')
    H = H.assign(r=(H.mt + 3600).astype(float), y=(H.max_x >= 3).astype(float)).sort_values(['r'], kind='stable')
    H['cum_n'] = H.groupby('w').cumcount() + 1
    H['cum_y'] = H.groupby('w').y.cumsum()
    return H[['w', 'r', 'cum_n', 'cum_y']]


def wallet_outcome(P, H, tokens, at_time=None, prior=0.14, a=5.0, smart=0.25, cold=0.08, min_n=5):
    q = P[P.mint.isin(tokens.mint)].merge(tokens[['mint', 'mt']], on='mint')
    q['t'] = (q.mt if at_time is None else pd.Series(at_time, index=q.index)).astype(float)
    q = pd.merge_asof(q.sort_values('t'), H.sort_values('r'), left_on='t', right_on='r', by='w', allow_exact_matches=True)
    n, y = q.cum_n.fillna(0), q.cum_y.fillna(0)
    q['rep'] = (y + a * prior) / (n + a)
    tot = q.groupby('mint').bsol.sum()
    return pd.DataFrame({'w_rep_mean': (q.bsol * q.rep).groupby(q.mint).sum() / tot,
                         'w_smart_share': q.bsol.where((n >= min_n) & (q.rep >= smart), 0).groupby(q.mint).sum() / tot,
                         'w_cold_share': q.bsol.where((n >= min_n) & (q.rep <= cold), 0).groupby(q.mint).sum() / tot})


def add_wallet_features(TR, TE):
    # window only: first training day to the test day (the bot is guaranteed to mount these tapes)
    lo, hi = TR.day.min(), TE.day.iloc[0]
    P, C = wallet_participation(lo=lo, hi=hi), curve_participation(lo=lo, hi=hi)
    codes = pd.factorize(pd.concat([P.w, C.w], ignore_index=True))[0].astype(np.int32)   # integer wallet ids (memory)
    P['w'], C['w'] = codes[:len(P)], codes[len(P):]
    lf = wallet_label_free(P, pd.concat([TR.set_index('mint').day, TE.set_index('mint').day]))
    U = pd.concat([P[['mint', 'w']], C[['mint', 'w']]]).drop_duplicates(ignore_index=True)
    H = wallet_history(U, TR[['mint', 'mt', 'max_x']])          # one record per wallet from pool and curve buys
    test_start = pd.Timestamp(TE.day.iloc[0]).timestamp()
    oc = pd.concat([wallet_outcome(P, H, TR[['mint', 'mt']]),
                    wallet_outcome(P, H, TE[['mint', 'mt']], at_time=test_start - 3600)])
    cw = pd.concat([wallet_outcome(C, H, TR[['mint', 'mt']]),
                    wallet_outcome(C, H, TE[['mint', 'mt']], at_time=test_start - 3600)])
    cw.columns = CW_COLS
    for d in (TR, TE):
        for c in W_COLS:
            src = lf if c in lf.columns else oc
            d[c] = d.mint.map(src[c]).values
        for c in CW_COLS:
            d[c] = d.mint.map(cw[c]).values
    return TR, TE


# %% [markdown]
# ## Wallet reputation and bad/good wallet lists (v12)
# Twelve features per token from its first-minute buyers (curve and pool buys up to migration + 60 s, SOL per wallet).
# A (8): each wallet's labelled outcome (reached 3x minus the trailing 24 h base rate), summed over its earlier tokens, raw and divided by
# (n + 5), the share of the token's SOL from wallets with a record, and their count, over all labelled history and over the last 72 h.
# C (4): count and SOL share of buyers on a bad list (>= 2 misses, no hit, rare) or good list (>= 2 hits, more hits than misses), built from the last 3 days.
# A token of day D only sees labelled tokens with `mt < D start - 2 h`. Adapted from the public notebook "solution by viktorparamonov v11" published by the organisers.

# %%
def buy_pairs(lo, hi):
    """SOL bought per (token, wallet) up to migration + 60 s, curve and pool buys together; tape days in [lo, hi] only."""
    parts = []
    for day in pool_tape_days():
        if day < lo or day > hi:
            continue
        flt = [('ts_rel', '<=', 60)]
        c = pd.read_parquet(tape(day, 'pumpfun_all_swaps'), columns=['mint', 'wallet', 'direction', 'sol', 'ts_rel', 'failed'], filters=flt)
        c = c[(c.failed == 0) & (c.direction == 'buy') & (c.sol > 0)][['mint', 'wallet', 'sol']]
        a = pd.read_parquet(tape(day, 'pumpswap_all_swaps'), columns=['mint', 'signing_wallet', 'direction', 'base_token', 'sol', 'ts_rel'], filters=flt)
        raw = a.direction.str.upper().str.startswith('B')
        a = a[np.where(a.base_token == WSOL, ~raw, raw) & (a.sol > 0)].rename(columns={'signing_wallet': 'wallet'})[['mint', 'wallet', 'sol']]
        x = pd.concat([c, a], ignore_index=True)
        parts.append(x.groupby(['mint', 'wallet'], sort=False).sol.sum().rename_axis(['mint', 'w']).reset_index())
    P = pd.concat(parts, ignore_index=True)
    P['w'] = pd.factorize(P.w)[0].astype(np.int32)
    return P


def u1_features(tok, lab, PAIRS):
    """tok: mint, mt of every token to describe; lab: mint, mt, max_x of the labelled tokens; PAIRS from buy_pairs."""
    tok = tok.drop_duplicates('mint')
    lab = lab.drop_duplicates('mint').sort_values(['mt', 'mint'], kind='stable').reset_index(drop=True)
    # labelled outcome relative to the trailing 24 h base rate
    mts, g = lab.mt.to_numpy(), (lab.max_x >= 3).astype(float).to_numpy()
    cs, i = np.concatenate([[0], np.cumsum(g)]), np.arange(len(lab))
    lo = np.searchsorted(mts, mts - DAY)
    n = i - lo
    base = pd.Series(g).expanding().mean().shift().fillna(0.15).to_numpy()
    e = np.where(n >= 50, (cs[i] - cs[lo]) / np.maximum(n, 1), base)
    lab['good'], lab['x'] = g, g - e
    LX = lab.set_index('mint')[['mt', 'good', 'x']]
    Pk = PAIRS[PAIRS.mint.isin(set(tok.mint) | set(lab.mint))][['mint', 'w', 'sol']]
    PH = Pk.join(LX, on='mint', how='inner').sort_values('mt', kind='stable')            # labelled history, sorted by mt
    ds = ((tok.set_index('mint').mt // DAY) * DAY).astype(np.int64)
    PC = Pk.join(ds.rename('ds'), on='mint', how='inner').sort_values('ds', kind='stable')   # current tokens, sorted by day start
    phm, pcd = PH.mt.to_numpy(), PC.ds.to_numpy()
    out = []
    for d in np.sort(ds.unique()):
        cut = d - GAP
        f = pd.DataFrame(index=pd.Index(ds.index[ds.to_numpy() == d], name='mint'), columns=A_COLS + C_COLS, dtype=float)
        Pc = PC.iloc[np.searchsorted(pcd, d):np.searchsorted(pcd, d, 'right')]
        Ph = PH.iloc[:np.searchsorted(phm, cut)]            # labelled tokens with mt < cut only
        ph3 = Ph.iloc[np.searchsorted(Ph.mt.to_numpy(), cut - 3 * DAY):]
        sw = Pc.groupby('mint').sol.sum()
        wc = pd.Index(Pc.w.unique())
        for nm, H in (('all', Ph), ('72h', ph3)):
            gw = H[H.w.isin(wc)].groupby('w').x.agg(xs='sum', n='size')
            q = Pc[['mint', 'w', 'sol']].join(gw, on='w')
            q['n'], q['xs'] = q['n'].fillna(0), q['xs'].fillna(0)
            q['xn'], q['kn'] = q['xs'] / (q['n'] + 5), (q['n'] > 0).astype(float)
            for col, src in (('xt', 'xs'), ('xtn', 'xn'), ('known', 'kn')):
                f[f'a_{col}_{nm}'] = ((q[src] * q.sol).groupby(q.mint).sum() / sw).reindex(f.index)
            f[f'a_known_n_{nm}'] = q.groupby('mint').kn.sum().reindex(f.index)
        # bad / good wallet lists from the last 3 days of labelled pairs
        ntok = ph3.mint.nunique()
        H3 = ph3[ph3.w.isin(wc)]
        gw = H3.assign(bd=1.0 - H3.good).groupby('w').agg(nb=('bd', 'sum'), ng=('good', 'sum'), n=('good', 'size'))
        lists = {'bad': gw.index[(gw.nb >= 2) & (gw.ng == 0) & (gw.n <= 0.05 * max(ntok, 1))],
                 'good': gw.index[(gw.ng >= 2) & (gw.ng > gw.nb)]}
        for nm, ws in lists.items():
            m = Pc.w.isin(ws)
            f[f'c_{nm}_n'] = m.groupby(Pc.mint).sum().reindex(f.index)
            f[f'c_{nm}_sol'] = ((Pc.sol * m).groupby(Pc.mint).sum() / sw).reindex(f.index)
        out.append(f)
    return pd.concat(out).reindex(tok.mint.values)[A_COLS + C_COLS].astype(float)


def add_u1_features(TR, TE):
    lo, hi = TR.day.min(), TE.day.iloc[0]
    UF = u1_features(pd.concat([TR, TE])[['mint', 'mt']], TR[['mint', 'mt', 'max_x']], buy_pairs(lo, hi))
    for d in (TR, TE):
        for c in A_COLS + C_COLS:
            d[c] = d.mint.map(UF[c]).values
    return TR, TE


# %% [markdown]
# ## Data and the decision rule

# %%
def load():
    train = pd.read_csv(f'{DATA}/train.csv').rename(columns={'finalx': 'final_x'})
    test = pd.read_csv(f'{DATA}/test.csv')
    if os.path.exists(f'{DATA}/train_archive.csv'):
        arch = pd.read_csv(f'{DATA}/train_archive.csv').rename(columns={'finalx': 'final_x'})[['mint', 'mt', 'max_x', 'final_x']]
        arch = arch[~arch.mint.isin(train.mint) & ~arch.mint.isin(test.mint)]
        train = pd.concat([arch, train[['mint', 'mt', 'max_x', 'final_x']]], ignore_index=True)
    cre = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv',
                      usecols=['mint', 'creator', 'created_ts', 'dev_balance', 'bundled_buys', 'bundle_size', 'bundled_buys_count']
                      ).drop_duplicates('mint')
    for d in (train, test):
        d['day'] = pd.to_datetime(d.mt, unit='s').dt.strftime('%Y-%m-%d')
    test_day = pd.Timestamp(test.day.min())
    lo = (test_day - pd.Timedelta(days=WINDOW_DAYS)).strftime('%Y-%m-%d')
    have = set(pool_tape_days()) & set(curve_tape_days())
    train = train[(train.day >= lo) & train.day.isin(have)].reset_index(drop=True)   # archive rows precede train.csv rows: chronological
    print(f'training labels {train.day.min()}..{train.day.max()} ({train.day.nunique()} days, {len(train)} tokens)')
    return train, test, cre


def prep(df, cre, feat):
    d = df.merge(cre, on='mint', how='left').merge(feat, on='mint', how='left')
    d['age_s'] = d.mt - d.created_ts
    d['hour'] = pd.to_datetime(d.mt, unit='s').dt.hour
    d['dow'] = pd.to_datetime(d.mt, unit='s').dt.dayofweek
    return d.sort_values('mt', kind='stable').reset_index(drop=True)


def feature_columns(d):
    base = ['n_curve', 'n_failed', 'n_pool', 'age_s', 'dev_balance', 'bundled_buys']
    other = [c for c in d.columns if c[:2] in ('p_', 'c_', 'x_') and c not in C_COLS]   # C_COLS start with c_ but go last
    return base + other + ['bundle_size', 'bundled_buys_count'] + HOLD_COLS + W_COLS + CW_COLS + A_COLS + C_COLS   # no calendar features (4ap)


def slog(X):
    """Signed log for ExtraTrees: its random split points are drawn between min and max, so heavy tails matter."""
    X = np.asarray(X, float)
    return np.nan_to_num(np.sign(X) * np.log1p(np.abs(X)), nan=-50.0, posinf=50.0, neginf=-50.0)


def fit_level(trn, val, cols, k):
    """P(max_x >= k): equal average of LightGBM (SEEDS seeds), ExtraTrees and CatBoost (CB_SEEDS seeds). Different model types average out
    part of the estimation noise that makes the top-scored tokens look better than they are; CatBoost adds ranking signal (4be)."""
    y = (trn.max_x.values >= k).astype(int)
    mcs = 150 if k <= 5 else 80
    p = 0
    for seed in range(SEEDS):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=mcs,
                               colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
                               random_state=seed, verbose=-1, n_jobs=4)
        p = p + m.fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
    et = ExtraTreesClassifier(n_estimators=ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    p_et = et.fit(slog(trn[cols]), y).predict_proba(slog(val[cols]))[:, 1]
    if CatBoostClassifier is None:
        return 0.5 * p / SEEDS + 0.5 * p_et
    p_cb = np.mean([CatBoostClassifier(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=5, random_seed=s, thread_count=4,
                                       verbose=0, allow_writing_files=False).fit(trn[cols].astype(float), y).predict_proba(val[cols].astype(float))[:, 1]
                    for s in range(CB_SEEDS)], axis=0)
    return (p / SEEDS + p_et + p_cb) / 3


def fit_miss(trn, val, cols, k):
    """Held outcome max(final_x - 1.3, -1) of a token that misses k, predicted per token from the
    training window's misses: average of LightGBM (Huber loss, 3 seeds) and ExtraTrees."""
    miss = trn.max_x.values < k
    X, Xv = trn[cols][miss], val[cols]
    y = np.maximum(trn.final_x.values[miss] - 1 - COST, -1.0)
    p = np.mean([lgb.LGBMRegressor(objective='huber', n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=150,
                                   colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=s,
                                   verbose=-1, n_jobs=4).fit(X.astype(float), y).predict(Xv.astype(float)) for s in range(SEEDS)], axis=0)
    et = ExtraTreesRegressor(n_estimators=ET_TREES, min_samples_leaf=80, max_features=0.5, n_jobs=4, random_state=0)
    return 0.5 * p + 0.5 * et.fit(slog(X), y).predict(slog(Xv))


def expected_profit(trn, val, cols, levels=LEVELS, vp=None):
    """Per token and level: expected profit of buying at that level, P_k * (k - 1.3) + (1 - P_k) * H_k(token).
    vp (v13): table indexed by mint with one calibrated-P column per level; the test-day P is the mean of ours and vp's."""
    P = np.column_stack([fit_level(trn, val, cols, k) for k in levels])
    if vp is not None:
        Q = vp.reindex(val.mint.values)[list(levels)].to_numpy(float)
        ok = np.isfinite(Q).all(axis=1)
        print(f'vp blend: {int(ok.sum())} of {len(val)} tokens blended')
        if ok.mean() < 0.95:
            print('WARNING: fewer than 95% of the test tokens have vp probabilities -> v12 probabilities alone')
        else:
            P[ok] = (P[ok] + Q[ok]) / 2
    # Picking the level with the best EV favours levels whose P is overestimated; above the lowest level, shrink P toward the
    # training window's base rate so a higher target has to earn its pick (tp 3 picks were honest, tp 4-7 picks ~60%).
    base = np.array([(trn.max_x.values >= k).mean() for k in levels])
    P[:, 1:] = SHRINK * P[:, 1:] + (1 - SHRINK) * base[1:]
    P = np.minimum.accumulate(P, axis=1)                      # reaching more cannot be likelier than reaching less
    H = np.column_stack([fit_miss(trn, val, cols, k) for k in levels])
    return P * (np.array(levels) - 1 - COST) + (1 - P) * H, P


def decide(ev, levels=LEVELS, margin=MARGIN, fixed=None):
    """tp = the level with the best expected profit if it clears the margin, else 0. Token by token."""
    if fixed is not None:
        return np.where(ev[:, list(levels).index(fixed)] > margin, float(fixed), 0.0)
    return np.where(ev.max(axis=1) > margin, np.array(levels, float)[ev.argmax(axis=1)], 0.0)


def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    held = np.maximum(final_x - 1 - COST, -1.0)
    return np.where(tp <= 0, 0.0, np.where(max_x >= tp, tp - 1 - COST, held))


# %% [markdown]
# ## v13: the released notebook's probabilities
# The organisers released the notebook "solution by viktorparamonov v11" (Kaggle `parrotexplorator/pump-or-dump-solution-by-viktorparamonov-v11`).
# Its code is embedded below unmodified (without its final run cell) and executed in its own namespace, so its names do not touch ours.
# It builds its own tables from the competition files, trains on the labelled window and returns calibrated P(max_x >= k) for the test tokens.
# On the test day our P at each level is averaged with its P before the shrink and monotone steps. It writes nothing to disk (we never call its `save_submission`).
# If anything in it fails, the run prints `VP FAILED` and continues with our own probabilities.

# %%
# viktorparamonov v11, released by the organisers on 2026-11-08 (Kaggle notebook parrotexplorator/pump-or-dump-solution-by-viktorparamonov-v11)
VP_SRC = r'''import os,re,glob,time,gc,io
from pathlib import Path
import numpy as np,pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

def official_data_dir():
    supplied=os.environ.get('PUMP_DATA_DIR')
    candidates=[Path(supplied)] if supplied else [Path('/kaggle/input/competitions/memecoins-pump-or-dump'),Path('/kaggle/input/memecoins-pump-or-dump'),Path('data')]
    hits=[p for p in candidates if (p/'train.csv').is_file() and (p/'test.csv').is_file()]
    if not hits and not supplied and Path('/kaggle/input').exists():
        hits=[p.parent for p in Path('/kaggle/input').rglob('train.csv') if 'memecoins-pump-or-dump' in str(p.parent) and (p.parent/'test.csv').is_file()]
    assert len(hits)==1, 'Official competition input is missing or ambiguous'
    return str(hits[0])
DATA=official_data_dir()
COST=0.3
GAP=7200
OUTER_GAP=3600+GAP
HALF_LIFE_DAYS=4
CALIB_DAYS=12
MARGIN=0.2
LEVELS=[3.,4.,5.,7.,10.,15.]
LGB={'n_estimators':300,'learning_rate':.03,'num_leaves':15,'min_child_samples':60,'subsample':.8,'subsample_freq':1,'colsample_bytree':.6,'reg_lambda':5.,'verbose':-1,'n_jobs':4}
SOL='So11111111111111111111111111111111111111112'
CURVE_COLS=['failed','mint','ts_rel','slot','tx_idx','ix_idx','signature','direction','sol','tok','wallet','new_price','provided_gas_fee','tip_index']
AMM_COLS=['mint','ts_rel','slot','tx_idx','signature','direction','base_token','sol','tok','new_price','signing_wallet','pool_base_token_reserves_after','pool_quote_token_reserves_after','pool']
class Config:
    SEED=20261002
    N_JOBS=4
    N_ESTIMATORS=220
    LEVELS=tuple(LEVELS)
    COST=COST
    OOF_DAYS=7
    MIN_TRAIN_ROWS=3000
    FINAL_SEEDS=(0,17)
CFG=Config()
HAS_LGB=True


def day_files(data):
    if os.path.exists(f'{data}/trades'):
        return [(d.split('=')[-1], f'{d}/pumpfun_all_swaps.parquet', f'{d}/pumpswap_all_swaps.parquet')
                for d in sorted(glob.glob(f'{data}/trades/day=*'))]
    return [(os.path.basename(f)[4:14], f, f.replace('pumpfun_all_swaps', 'pumpswap_all_swaps'))
            for f in sorted(glob.glob(f'{data}/day_*_pumpfun_all_swaps.parquet'))]

def _share(num, den):
    return num / den.replace(0, np.nan)

def curve_features(c):
    c = c.drop_duplicates(['signature', 'tx_idx', 'ix_idx'])
    c['is_buy'] = c.direction.str.lower().str.startswith('b')
    ok = c[c.failed == 0].sort_values(['mint', 'slot', 'tx_idx', 'ix_idx'],kind='stable')
    bad = c[c.failed != 0]
    g = ok.groupby('mint')
    F = pd.DataFrame(index=pd.Index(c.mint.unique(), name='mint'))
    F['curve_n'] = g.size()
    F['curve_sol'] = g.sol.sum()
    F['curve_uw'] = g.wallet.nunique()
    F['curve_dur'] = -g.ts_rel.min()
    buys = ok[ok.is_buy]
    F['curve_buy_share'] = _share(buys.groupby('mint').sol.sum(), F.curve_sol)
    F['curve_buy_max'] = buys.groupby('mint').sol.max()
    ws = buys.groupby(['mint', 'wallet']).sol.sum()
    F['curve_top1'] = _share(ws.groupby('mint').max(), ws.groupby('mint').sum())
    F['curve_top5'] = _share(ws.groupby('mint').nlargest(5).groupby('mint').sum(), ws.groupby('mint').sum())
    pre = ok[ok.ts_rel < 0]
    for w in (60, 300):
        last = pre[pre.ts_rel >= -w]
        F[f'curve_last{w}_sol'] = last.groupby('mint').sol.sum()
        F[f'curve_last{w}_uw'] = last.groupby('mint').wallet.nunique()
    F['curve_last300_share'] = _share(F.curve_last300_sol, F.curve_sol)
    # reverted transactions = unfilled demand
    F['curve_failed'] = bad.groupby('mint').size()
    F['fail_buy'] = bad[bad.is_buy].groupby('mint').size()
    F['fail_uw'] = bad.groupby('mint').wallet.nunique()
    F['fail_post'] = bad[bad.ts_rel >= 0].groupby('mint').size()          # tried to buy a completed curve
    F['fail_last60'] = bad[(bad.ts_rel < 0) & (bad.ts_rel >= -60)].groupby('mint').size()
    F['fail_last300'] = bad[(bad.ts_rel < 0) & (bad.ts_rel >= -300)].groupby('mint').size()
    F['fail_share'] = F.curve_failed.fillna(0) / (F.curve_failed.fillna(0) + F.curve_n.fillna(0))
    F['fail_uw_over_uw'] = _share(F.fail_uw, F.curve_uw)
    # priority fees / jito tips of the last 5 minutes (competition for inclusion)
    rec = c[(c.ts_rel >= -300)]
    F['gas_med300'] = np.log1p(rec.groupby('mint').provided_gas_fee.median())
    F['gas_p90_300'] = np.log1p(rec.groupby('mint').provided_gas_fee.quantile(0.9))
    F['tip_share300'] = rec.assign(t=rec.tip_index >= 0).groupby('mint').t.mean()
    F['curve_last_price'] = pre.groupby('mint').new_price.last()
    fill = ['curve_failed', 'fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300',
            'curve_last60_sol', 'curve_last300_sol', 'curve_last60_uw', 'curve_last300_uw']
    F[fill] = F[fill].fillna(0)
    return F

def amm_prepare(a):
    a = a.drop_duplicates(['signature', 'tx_idx']).rename(columns={'signing_wallet': 'wallet'})
    sol_base = a.base_token == SOL
    raw_b = a.direction.str.upper().str.startswith('B')
    a['is_buy'] = np.where(sol_base, ~raw_b, raw_b)
    a['pool_sol'] = np.where(sol_base, a.pool_base_token_reserves_after,
                             a.pool_quote_token_reserves_after) / 1e9
    a['signed'] = np.where(a.is_buy, a.sol, -a.sol)
    return a.sort_values(['mint', 'slot', 'tx_idx'],kind='stable')

def amm_features(a):
    g = a.groupby('mint')
    F = pd.DataFrame(index=pd.Index(a.mint.unique(), name='mint'))
    F['amm_n'] = g.size()
    F['amm_sol'] = g.sol.sum()
    F['amm_uw'] = g.wallet.nunique()
    F['amm_net'] = g.signed.sum()
    F['amm_buy_share'] = _share(a[a.is_buy].groupby('mint').sol.sum(), F.amm_sol)
    F['trades_per_wallet'] = _share(F.amm_n, F.amm_uw)
    ws = a.groupby(['mint', 'wallet']).sol.sum()
    F['amm_top1'] = _share(ws.groupby('mint').max(), ws.groupby('mint').sum())
    early, mid, late = a[a.ts_rel < 15], a[(a.ts_rel >= 15) & (a.ts_rel < 45)], a[a.ts_rel >= 45]
    for nm, part in (('early', early), ('mid', mid), ('late', late)):
        pg = part.groupby('mint')
        F[f'{nm}_sol'] = pg.sol.sum()
        F[f'{nm}_net'] = pg.signed.sum()
        F[f'{nm}_uw'] = pg.wallet.nunique()
    F['late_over_early'] = _share(F.late_sol, F.early_sol)
    F['late_buyshare'] = _share(late[late.is_buy].groupby('mint').sol.sum(), F.late_sol)
    seen = early.groupby('mint').wallet.apply(set)
    F['fresh_wallets'] = late.groupby('mint').wallet.apply(lambda s: len(set(s) - seen.get(s.name, set())))
    buyers = a[(a.ts_rel <= 15) & a.is_buy].groupby('mint').wallet.apply(set)
    sellers = a[~a.is_buy].groupby('mint').wallet.apply(set)
    F['flip_rate'] = pd.Series({m: len(s & sellers.get(m, set())) / max(len(s), 1) for m, s in buyers.items()})
    F['buy_max'] = a[a.is_buy].groupby('mint').sol.max()
    F['sell_max'] = a[~a.is_buy].groupby('mint').sol.max()
    F['whale_buys'] = a[a.is_buy & (a.sol >= 5)].groupby('mint').size()
    # price path from pool reserves
    p = a[a.new_price > 0]
    pg = p.groupby('mint').new_price
    F['p_first'], F['p_last'], F['p_max'], F['p_min'] = pg.first(), pg.last(), pg.max(), pg.min()
    F['ret60'] = _share(F.p_last, F.p_first)
    F['runup'] = _share(F.p_max, F.p_first)
    F['at_high'] = _share(F.p_last, F.p_max)
    F['off_low'] = _share(F.p_last, F.p_min)
    lp = np.log(p.new_price)
    F['vol'] = lp.groupby(p.mint).diff().groupby(p.mint).std()
    p30 = p[p.ts_rel <= 30].groupby('mint').new_price.last()
    F['ret_last30'] = _share(F.p_last, p30)
    F['pool_sol_last'] = g.pool_sol.last()
    F['pool_sol_first'] = g.pool_sol.first()
    F['pool_growth'] = _share(F.pool_sol_last, F.pool_sol_first)
    F[['whale_buys', 'late_sol', 'early_sol', 'mid_sol', 'late_uw']] = \
        F[['whale_buys', 'late_sol', 'early_sol', 'mid_sol', 'late_uw']].fillna(0)
    return F

def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    hit = (max_x >= tp) & (tp > 0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - COST, np.maximum(final_x - 1 - COST, -1.0)))

def day_start(day):
    return pd.Timestamp(day, tz='UTC').timestamp()

def launch_features(cre):
    name = cre.name.fillna('').astype(str); sym = cre.symbol.fillna('').astype(str)
    bs = cre.bundle_structure.fillna('').astype(str)
    M = pd.DataFrame({'mint': cre.mint.values, 'creator': cre.creator.values, 'created_ts': cre.created_ts.values})
    M['name_len'] = name.str.len().values
    M['bs_ops'] = bs.str.split().str.len().values
    M['bs_buys'] = bs.apply(lambda s: len(re.findall(r'\dB\d', s))).values
    amt = bs.apply(lambda s: [int(x) for x in re.findall(r':(\d{6,})', s)])
    M['bs_amt_sum'] = amt.apply(lambda v: float(np.sum(v)) if v else 0.0).values
    for c in ['gas_used', 'amount_of_instructions', 'bundle_size', 'bundled_buys', 'bundled_buys_count',
              'dev_balance', 'direct_pf_invocation', 'is_cashback_enabled']:
        M[c] = pd.to_numeric(cre[c], errors='coerce').values
    M['token2022'] = (~cre.token_program.fillna('').astype(str).str.startswith('Tokenkeg')).astype(int).values
    return M

def fit_H(X, y, w, Xv):
    """Expected held payoff given a miss; Huber loss keeps rare big finishes from inflating it."""
    return np.mean([lgb.LGBMRegressor(random_state=s, objective='huber', alpha=0.5, **{**LGB, 'n_estimators': 150}).fit(
        X, y, sample_weight=w).predict(Xv) for s in range(3)], axis=0)

P_COLS=['pre_failed', 'curve_n', 'curve_sol', 'curve_uw', 'curve_dur', 'curve_buy_share', 'curve_buy_max', 'curve_top1', 'curve_top5', 'curve_last60_sol', 'curve_last60_uw', 'curve_last300_sol', 'curve_last300_uw', 'curve_last300_share', 'curve_failed', 'fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300', 'fail_share', 'fail_uw_over_uw', 'gas_med300', 'gas_p90_300', 'tip_share300', 'name_len', 'bs_ops', 'bs_buys', 'bs_amt_sum', 'gas_used', 'amount_of_instructions', 'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance', 'direct_pf_invocation', 'is_cashback_enabled', 'token2022', 'age_s', 'log_mcap', 'entry_vs_curve', 'tx_n', 'tx_gross_sol', 'tx_net_sol', 'tx_abs_net_sol', 'tx_net_buy_share', 'tx_two_sided_share', 'tx_mixed_gross_share', 'tx_multi_event_share', 'tx_multi_signer_gross_share', 'tx_buy_events', 'tx_sell_events', 'tx_buy_max', 'tx_sell_max', 'tx_largest_abs_net_share', 'tx_buy_signers', 'tx_sell_signers', 'tx_participants', 'tx_pool_median', 'tx_gross_over_pool', 'tx_abs_net_over_pool', 'tx_price_envelope_ratio', 'tx_signer_buy_sol', 'tx_signer_sell_sol', 'tx_buy_hhi', 'tx_sell_hhi', 'tx_buy_top1_share', 'tx_sell_top1_share', 'tx_prior_buyer_later_sell_share']
assert len(P_COLS)==len(set(P_COLS))==69


"""Snapshot-only transaction and ordered-window views of the official AMM.

Netting is a pool-flow statistic, not attribution to a beneficial owner.
Prices/liquidity are observed medians, not inferred last instruction states.
"""
import numpy as np
import pandas as pd

SOL='So11111111111111111111111111111111111111112'
KEY=['mint','signature','tx_idx']
TX_FIELDS=['n','gross_sol','net_sol','abs_net_sol','net_buy_share','two_sided_share',
           'mixed_gross_share','multi_event_share','multi_signer_gross_share',
           'buy_events','sell_events','buy_max','sell_max','largest_abs_net_share',
           'buy_signers','sell_signers','participants','pool_median','gross_over_pool',
           'abs_net_over_pool','price_envelope_ratio','signer_buy_sol','signer_sell_sol',
           'buy_hhi','sell_hhi','buy_top1_share','sell_top1_share','prior_buyer_later_sell_share']
BIN_FIELDS=['n','buy_sol','sell_sol','two_sided_sol','buy_signers','sell_signers',
            'new_buy_signers','repeat_buy_share','net_over_pool','pool_sol','pool_ratio',
            'price_ratio','sell_not_rebought_over_pool','buy_over_pool','sell_over_pool',
            'pool_change','price_change','prior_buyer_sell_share']
TX_COLS=['tx_'+x for x in TX_FIELDS]
SEQ_COLS=[f'seq_{i}_{x}' for i in range(6) for x in BIN_FIELDS]

def ratio(a,b):
    return a/b.where(b>0)

def extract_views(raw,mints,mig_pool):
    a=raw[raw.mint.isin(mints)&raw.ts_rel.between(0,60)].copy()
    assert pd.Series(mints).map(mig_pool).notna().all(), 'Missing primary pool for requested mint'
    mp=a.mint.map(mig_pool);a=a[mp.notna()&a.pool.eq(mp)]
    before=len(a);a=a.drop_duplicates();exact_dups=before-len(a)  # Full payload, before field projection.
    failed_rows=int(a.failed.ne(0).sum()) if 'failed' in a else 0
    if 'failed' in a:a=a[a.failed.eq(0)].copy()
    orientation=(a.base_token.eq(SOL)&a.quote_token.eq(a.mint))|(a.quote_token.eq(SOL)&a.base_token.eq(a.mint))
    direction=a.direction.str.upper().str.strip()
    valid=orientation&direction.str.startswith(('B','S'))&a.sol.gt(0)&np.isfinite(a.sol)&a.signature.notna()&a.signature.ne('')&a.tx_idx.notna()
    invalid=int((~valid).sum());a=a.loc[valid].copy()
    a['signing_wallet']=a.signing_wallet.where(a.signing_wallet.notna()&a.signing_wallet.ne(''))
    a['buy']=np.where(a.base_token.eq(SOL),~direction.loc[a.index].str.startswith('B'),direction.loc[a.index].str.startswith('B'))
    a['signed']=np.where(a.buy,a.sol,-a.sol)
    a['pool_sol']=np.where(a.base_token.eq(SOL),a.pool_base_token_reserves_after,a.pool_quote_token_reserves_after)/1e9
    a['price']=a.new_price.where(a.new_price.gt(0)&np.isfinite(a.new_price))
    a['pool_sol']=a.pool_sol.where(a.pool_sol.gt(0)&np.isfinite(a.pool_sol))
    grouped=a.groupby(KEY,sort=True,dropna=False)
    T=grouped.agg(n=('sol','size'),gross=('sol','sum'),net=('signed','sum'),
        directions=('buy','nunique'),signers=('signing_wallet','nunique'),
        t=('ts_rel','min'),t_last=('ts_rel','max'),slot_n=('slot','nunique'),
        pool=('pool_sol','median'),price=('price','median')).reset_index()
    assert T.t.eq(T.t_last).all() and T.slot_n.eq(1).all(), 'One transaction must have one timestamp/slot'
    T['bucket']=np.minimum((T.t//10).astype(int),5)
    T['positive']=T.net.clip(lower=0);T['negative']=(-T.net).clip(lower=0)
    T['abs_net']=T.net.abs();T['two_sided']=(T.gross-T.abs_net).clip(lower=0)
    T['mixed_gross']=T.gross.where(T.directions.gt(1),0)
    T['multi']=T.n.gt(1).astype(int);T['multi_signer_gross']=T.gross.where(T.signers.gt(1),0)
    # Keep signers individually. A transaction's net is never assigned to its first signer.
    P=a[a.signing_wallet.notna()].groupby(KEY+['signing_wallet'],sort=True).signed.sum().rename('net').reset_index()
    P=P.merge(T[KEY+['bucket']],on=KEY,how='left',validate='many_to_one')
    P['positive']=P.net.clip(lower=0);P['negative']=(-P.net).clip(lower=0)
    buyers=P[P.positive.gt(0)];sellers=P[P.negative.gt(0)]
    idx=pd.Index(mints,name='mint');F=pd.DataFrame(index=idx)
    g=T.groupby('mint')
    F['tx_n']=g.size();F['tx_gross_sol']=g.gross.sum();F['tx_net_sol']=g.net.sum();F['tx_abs_net_sol']=g.abs_net.sum()
    F['tx_net_buy_share']=ratio(g.positive.sum(),F.tx_abs_net_sol)
    F['tx_two_sided_share']=ratio(g.two_sided.sum(),F.tx_gross_sol)
    F['tx_mixed_gross_share']=ratio(g.mixed_gross.sum(),F.tx_gross_sol)
    F['tx_multi_event_share']=ratio(g.multi.sum(),F.tx_n)
    F['tx_multi_signer_gross_share']=ratio(g.multi_signer_gross.sum(),F.tx_gross_sol)
    F['tx_buy_events']=T[T.net.gt(0)].groupby('mint').size();F['tx_sell_events']=T[T.net.lt(0)].groupby('mint').size()
    F['tx_buy_max']=g.positive.max();F['tx_sell_max']=g.negative.max()
    F['tx_largest_abs_net_share']=ratio(g.abs_net.max(),F.tx_abs_net_sol)
    F['tx_buy_signers']=buyers.groupby('mint').signing_wallet.nunique();F['tx_sell_signers']=sellers.groupby('mint').signing_wallet.nunique()
    F['tx_participants']=P.groupby('mint').signing_wallet.nunique();F['tx_pool_median']=g.pool.median()
    F['tx_gross_over_pool']=ratio(F.tx_gross_sol,F.tx_pool_median);F['tx_abs_net_over_pool']=ratio(F.tx_abs_net_sol,F.tx_pool_median)
    prices=a.groupby('mint').price
    F['tx_price_envelope_ratio']=ratio(prices.max(),prices.min())
    F['tx_signer_buy_sol']=buyers.groupby('mint').positive.sum();F['tx_signer_sell_sol']=sellers.groupby('mint').negative.sum()
    for side,part,col in [('buy',buyers,'positive'),('sell',sellers,'negative')]:
        amounts=part.groupby(['mint','signing_wallet'])[col].sum()
        shares=amounts/amounts.groupby('mint').transform('sum')
        F[f'tx_{side}_hhi']=shares.pow(2).groupby('mint').sum()
        F[f'tx_{side}_top1_share']=shares.groupby('mint').max()
    count_flow=['n','gross_sol','net_sol','abs_net_sol','buy_events','sell_events','buy_max','sell_max','buy_signers','sell_signers','participants','signer_buy_sol','signer_sell_sol']
    F[['tx_'+x for x in count_flow]]=F[['tx_'+x for x in count_flow]].fillna(0)
    first=buyers.groupby(['mint','signing_wallet']).bucket.min().rename('first_bucket')
    buyers=buyers.join(first,on=['mint','signing_wallet'])
    sellers=sellers.join(first,on=['mint','signing_wallet'])
    later_sellers=sellers[sellers.bucket.gt(sellers.first_bucket)]
    F['tx_prior_buyer_later_sell_share']=ratio(later_sellers.groupby('mint').negative.sum().reindex(idx).fillna(0),F.tx_signer_sell_sol)
    bases=T.groupby(['mint','bucket']).agg(pool=('pool','median'),price=('price','median')).reset_index().sort_values(['mint','bucket'])
    baseline=bases.groupby('mint')[['pool','price']].first()
    sell_debt=pd.Series(0.,index=idx)
    previous_pool=pd.Series(np.nan,index=idx);previous_price=pd.Series(np.nan,index=idx);sequence_parts=[]
    for i in range(6):
        part=T[T.bucket.eq(i)];pg=part.groupby('mint');bb=buyers[buyers.bucket.eq(i)];ss=sellers[sellers.bucket.eq(i)]
        S=pd.DataFrame(index=idx);S['n']=pg.size();S['buy_sol']=pg.positive.sum();S['sell_sol']=pg.negative.sum();S['two_sided_sol']=pg.two_sided.sum()
        S['buy_signers']=bb.groupby('mint').signing_wallet.nunique();S['sell_signers']=ss.groupby('mint').signing_wallet.nunique()
        S['new_buy_signers']=bb[bb.first_bucket.eq(i)].groupby('mint').signing_wallet.nunique()
        flow_cols=['n','buy_sol','sell_sol','two_sided_sol','buy_signers','sell_signers','new_buy_signers'];S[flow_cols]=S[flow_cols].fillna(0)
        repeated=bb[bb.first_bucket.lt(i)].groupby('mint').positive.sum()
        S['repeat_buy_share']=ratio(repeated.reindex(idx).fillna(0),bb.groupby('mint').positive.sum().reindex(idx))
        pool=pg.pool.median().reindex(idx);price=pg.price.median().reindex(idx)
        S['pool_sol']=pool
        S['net_over_pool']=ratio(S.buy_sol-S.sell_sol,pool)
        S['buy_over_pool']=ratio(S.buy_sol,pool);S['sell_over_pool']=ratio(S.sell_sol,pool)
        S['pool_ratio']=ratio(pool,baseline.pool.reindex(idx));S['price_ratio']=ratio(price,baseline.price.reindex(idx))
        # Causal bucket-prefix shortfall of sell flow versus buy flow; no inventory claim.
        sell_debt=(sell_debt+S.sell_sol-S.buy_sol).clip(lower=0)
        S['sell_not_rebought_over_pool']=ratio(sell_debt,pool)
        S['pool_change']=ratio(pool,previous_pool)-1;S['price_change']=ratio(price,previous_price)-1
        S['prior_buyer_sell_share']=ratio(ss[ss.bucket.gt(ss.first_bucket)].groupby('mint').negative.sum().reindex(idx).fillna(0),ss.groupby('mint').negative.sum().reindex(idx))
        previous_pool=pool.combine_first(previous_pool);previous_price=price.combine_first(previous_price)
        sequence_parts.append(S[BIN_FIELDS].rename(columns={col:f'seq_{i}_{col}' for col in BIN_FIELDS}))
    F=pd.concat([F]+sequence_parts,axis=1)[TX_COLS+SEQ_COLS].astype(float).copy()
    assert not np.isinf(F.to_numpy(float)).any()
    receipt=dict(input_rows=before,exact_duplicate_rows=exact_dups,failed_rows=failed_rows,
        invalid_rows=invalid,used_swaps=len(a),transactions=len(T),multi_transactions=int(T.multi.sum()),multi_signer_transactions=int(T.signers.gt(1).sum()),
        mixed_transactions=int(T.directions.gt(1).sum()),unknown_signer_rows=int(a.signing_wallet.isna().sum()),
        semantics='Net pool SOL flows, not owner intent. Per-signer net retained separately. Medians/envelopes observed; no inferred terminal AMM instruction. Six10s bins; ts_rel60 included in last. New signer means first observed positive signer-flow bucket within this snapshot.')
    return F.reset_index(),receipt


"""Official token-local table; H legacy79 and P frozen shared41+TX28."""
import io,gc

def _entry_roundtrip(x):
    for _ in range(2):x=pd.read_csv(io.StringIO(pd.DataFrame({'v':x}).to_csv(index=False))).v
    return x.to_numpy()

def transaction_table(only_mints=None):
    train=pd.read_csv(f'{DATA}/train.csv').rename(columns={'final_x':'finalx'})
    test=pd.read_csv(f'{DATA}/test.csv')
    assert {'mint','mt','max_x','finalx'}<=set(train) and {'mint','mt'}<=set(test)
    assert train.mint.is_unique and test.mint.is_unique and set(train.mint).isdisjoint(test.mint)
    # Train rows sorted independently: later test rows never affect subsampling order.
    train=train[['mint','mt','max_x','finalx']].sort_values('mt',kind='stable')
    for label in ['max_x','finalx']:
        train[label]=pd.to_numeric(train[label],errors='raise').clip(0,1000).astype(np.float32)
    assert train[['max_x','finalx']].notna().all().all() and np.isfinite(train[['max_x','finalx']]).all().all()
    test=test[['mint','mt']].copy()
    tok=pd.concat([train.assign(is_test=0),test.assign(is_test=1)],ignore_index=True)
    if only_mints is not None:tok=tok[tok.mint.isin(set(only_mints))].copy()
    tok['day']=pd.to_datetime(tok.mt,unit='s').dt.strftime('%Y-%m-%d')
    mig=pd.read_csv(f'{DATA}/pfamm_migrations.csv')
    mig_pool=mig.sort_values('mt',kind='stable').drop_duplicates('mint',keep='last').set_index('mint').pool
    launch=launch_features(pd.read_csv(f'{DATA}/pumpfun_token_creation.csv').drop_duplicates('mint'))
    parts=[];done=set()
    for day,cp,ap in day_files(DATA):
        if day not in set(tok.day):continue
        rows=tok[tok.day.eq(day)].copy();mints=rows.mint.tolist()
        c=pd.read_parquet(cp,columns=CURVE_COLS);raw=pd.read_parquet(ap)
        c=c[c.mint.isin(mints)].copy();raw=raw[raw.mint.isin(mints)].copy()
        assert raw.ts_rel.between(0,60).all()
        stats=c[c.failed.eq(0)].groupby('mint').size();bad=c[c.failed.ne(0)].groupby('mint').size()
        physical=raw[raw.ts_rel.between(0,60)&raw.new_price.gt(0)].groupby('mint')
        rows['pre_total']=(rows.mint.map(stats).fillna(0)+rows.mint.map(physical.size()).fillna(0)).astype('int64')
        rows['pre_failed']=rows.mint.map(bad).fillna(0).astype('int64')
        rows['entry']=_entry_roundtrip(rows.mint.map(physical.new_price.last()/1000))
        mp=raw.mint.map(mig_pool);assert mp.notna().all()
        a=amm_prepare(raw[raw.pool.eq(mp)][AMM_COLS].copy())
        F=curve_features(c).join(amm_features(a),how='outer')
        F['migration_pop']=_share(F.p_first,F.curve_last_price);F['entry_over_curve']=_share(F.p_last,F.curve_last_price);F['max_over_curve']=_share(F.p_max,F.curve_last_price);F['p_max_raw']=F.p_max
        F=F.drop(columns=['p_first','p_max','p_min']).reset_index()
        T=rows.merge(F,on='mint',how='left').merge(launch,on='mint',how='left')
        px=T.entry*1000;T['log_mcap']=np.log(T.entry);T['entry_vs_curve']=px/T.curve_last_price;T['entry_vs_max']=px/T.p_max_raw;T['max_vs_curve']=T.p_max_raw/T.curve_last_price;T['age_s']=T.mt-T.created_ts
        T=T.drop(columns=['p_last','p_max_raw','curve_last_price'])
        E,_=extract_views(raw,mints,mig_pool);T=T.merge(E[['mint']+TX_COLS],on='mint',validate='one_to_one',sort=False)
        parts.append(T);done.add(day);print(day,len(T),flush=True)
        del c,raw,a,F,T,E;gc.collect()
    assert done==set(tok.day), 'Missing daily tapes'
    T=pd.concat(parts,ignore_index=True)
    assert T.mint.is_unique and set(T.mint)==set(tok.mint)
    # Restore independent input order; stable train order and original submission token order.
    return tok[['mint']].merge(T,on='mint',how='left',validate='one_to_one',sort=False)


def make_classifier(seed, level):
    """Gradient-boosted classifier. Higher levels have fewer positives -> simpler trees."""
    high = level >= 10
    if HAS_LGB:
        return lgb.LGBMClassifier(
            objective="binary", n_estimators=CFG.N_ESTIMATORS, learning_rate=0.04,
            num_leaves=7 if high else 15, min_child_samples=40 if high else 60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=6.0, max_bin=127, n_jobs=CFG.N_JOBS,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True,
        )
    return HistGradientBoostingClassifier(
        max_iter=min(CFG.N_ESTIMATORS, 160), learning_rate=0.06, max_leaf_nodes=7 if high else 15,
        min_samples_leaf=40 if high else 60, l2_regularization=6.0, max_bins=127, random_state=seed,
    )

def level_labels(max_x, levels=CFG.LEVELS):
    return {lv: (max_x >= lv).astype(np.uint8) for lv in levels}

def fit_level_models(X, max_x, seed):
    """One classifier per take-profit level. Returns {level: model or constant probability}."""
    models = {}
    labels = level_labels(max_x)
    for j, lv in enumerate(CFG.LEVELS):
        y = labels[lv]
        if y.sum() < 10 or y.sum() == len(y):
            models[lv] = float(y.mean())  # too few positives for a stable model
            continue
        m = make_classifier(seed + j, lv)
        m.fit(X, y)
        models[lv] = m
    return models

def predict_levels(models, X):
    """Raw probabilities of reaching each level, shape (n, n_levels), forced non-increasing."""
    p = np.zeros((len(X), len(CFG.LEVELS)), dtype=np.float64)
    for j, lv in enumerate(CFG.LEVELS):
        m = models[lv]
        p[:, j] = m if isinstance(m, float) else m.predict_proba(X)[:, 1]
    return np.minimum.accumulate(p, axis=1)

def fit_calibrators(p_oof, max_x_oof):
    """Platt scaling per level on pooled out-of-fold predictions."""
    cals = []
    for j, lv in enumerate(CFG.LEVELS):
        y = (max_x_oof >= lv).astype(np.uint8)
        if y.sum() < 25 or y.sum() == len(y):
            cals.append(None)
            continue
        z = np.log(np.clip(p_oof[:, j], 1e-5, 1 - 1e-5) / (1 - np.clip(p_oof[:, j], 1e-5, 1 - 1e-5)))[:, None]
        cals.append(LogisticRegression(C=1.0, max_iter=500).fit(z, y))
    return cals

def apply_calibrators(cals, p):
    out = p.copy()
    for j, cal in enumerate(cals):
        if cal is None:
            continue
        q = np.clip(p[:, j], 1e-5, 1 - 1e-5)
        out[:, j] = cal.predict_proba(np.log(q / (1 - q))[:, None])[:, 1]
    return np.minimum.accumulate(out, axis=1)

def held_payoff_by_level(max_x, final_x):
    """Average payoff when the take-profit does not trigger (position held to the end of the hour)."""
    held = np.maximum(final_x - 1 - CFG.COST, -1.0)
    res = []
    for lv in CFG.LEVELS:
        miss = max_x < lv
        res.append(float(held[miss].mean()) if miss.any() else -0.95)
    return np.array(res)

def calibrate_H(T, cols, n_days=CALIB_DAYS):
    """Per level: isotonic map raw H -> realised held payoff, fit on misses of the last n_days, each day
    predicted by a regressor trained only on tokens resolved 2h before that day (as on the test day)."""
    days = sorted(T[T.is_test == 0].day.astype(str).unique())[-n_days:]
    rows = []
    for d in days:
        ds = day_start(d); val = T[(T.is_test == 0) & (T.day.astype(str) == d)]
        trn = T[(T.is_test == 0) & (T.mt <= ds - GAP)]
        w = 0.5 ** (((ds - trn.mt.values) / 86400) / HALF_LIFE_DAYS)
        X, Xv = trn[cols].astype(float), val[cols].astype(float)
        held = np.maximum(trn.finalx.values - 1 - COST, -1.0); mx = trn.max_x.values
        for L in LEVELS:
            miss = mx < L
            h = fit_H(X[miss], held[miss], w[miss], Xv)
            m = val.max_x.values < L
            rows.append(pd.DataFrame({'L': L, 'h': np.clip(h[m], -1, None),
                                      'y': np.maximum(val.finalx.values[m] - 1 - COST, -1.0)}))
    R = pd.concat(rows)
    return {L: IsotonicRegression(out_of_bounds='clip').fit(g.h, g.y) for L, g in R.groupby('L')}


def probability_fit(train,test):
    assert train.mint.is_unique and test.mint.is_unique and set(train.mint).isdisjoint(test.mint)
    assert len(train)>=CFG.MIN_TRAIN_ROWS, 'Too little official history for this recipe'
    X=train[P_COLS].to_numpy(dtype=np.float32);XV=test[P_COLS].to_numpy(dtype=np.float32)
    assert not np.isinf(X).any() and not np.isinf(XV).any()
    days=sorted(train.day.unique());nval=int(min(CFG.OOF_DAYS,max(2,len(days)//4)))
    parts=[]
    for k,d in enumerate(days[-nval:]):
        start=int(day_start(d));fit=train.mt.to_numpy()+OUTER_GAP<=start;val=train.day.eq(d).to_numpy()
        if fit.sum()<CFG.MIN_TRAIN_ROWS or not val.any():continue
        model=fit_level_models(X[fit],train.max_x.to_numpy()[fit],CFG.SEED+k)
        pp=predict_levels(model,X[val]);parts.append((pp,train.max_x.to_numpy()[val],train.mt.to_numpy()[val]))
        print('OOF',d,'train',int(fit.sum()),'validation',int(val.sum()),flush=True)
        del model;gc.collect()
    assert len(parts)>=2,'Not enough past-only OOF folds for Platt calibration'
    op=np.vstack([q[0] for q in parts]);mx=np.concatenate([q[1] for q in parts]);mt=np.concatenate([q[2] for q in parts])
    test_start=int(day_start(test.day.iloc[0]));mature=mt+OUTER_GAP<=test_start
    assert mature.any();cals=fit_calibrators(op[mature],mx[mature])
    models=[];raw=[]
    for seed in CFG.FINAL_SEEDS:
        model=fit_level_models(X,train.max_x.to_numpy(),CFG.SEED+1000+seed)
        models.append(model);raw.append(predict_levels(model,XV))
    raw=np.mean(raw,axis=0);P=apply_calibrators(cals,raw)
    return P,models,cals

def select_actions(P,H,allowed):
    idx=np.flatnonzero(np.isin(np.array(LEVELS),allowed));lv=np.array(LEVELS)[idx]
    pp=P[:,idx];hh=np.broadcast_to(H,P.shape)[:,idx]
    ev=pp*(lv-1.3)+(1-pp)*hh;j=ev.argmax(1);best=ev[np.arange(len(ev)),j]
    return np.where(best>=MARGIN,lv[j],0.),best

def huber_fit(train,test):
    # Exact legacy calibration: all rows are past outer-train rows; daily models
    # use the original 2h gap. Final outer train retains the original 2h gap; all labels resolve before test day.
    iso=calibrate_H(train,P_COLS)
    start=day_start(test.day.iloc[0]);w=.5**((start-train.mt.to_numpy())/86400/4)
    held=np.maximum(train.finalx.to_numpy()-1.3,-1)
    H=np.column_stack([iso[l].predict(np.maximum(fit_H(train.loc[train.max_x.lt(l),P_COLS].astype(float),held[train.max_x.lt(l)],w[train.max_x.lt(l)],test[P_COLS].astype(float)),-1)) for l in LEVELS])
    assert np.isfinite(H).all() and (H>=-1).all()
    return H

def fit_predict_table(T,mode):
    train=T[T.is_test.eq(0)].copy();test=T[T.is_test.eq(1)].copy()
    assert len(test)>0 and test.day.nunique()==1,'Expected one test day'
    start=day_start(test.day.iloc[0]);train=train[train.mt+GAP<=start].copy()
    assert len(train)>0 and train.mt.max()+GAP<=start
    P,models,cals=probability_fit(train,test)
    H=held_payoff_by_level(train.max_x.to_numpy(),train.finalx.to_numpy()) if mode=='mean' else huber_fit(train,test)
    allowed=LEVELS if mode=='mean' else [3.,4.]
    tp,ev=select_actions(P,H,allowed)
    print('TRAIN',len(train),train.day.min(),train.day.max(),'TEST',len(test),test.day.iloc[0],'TAKES',int((tp>0).sum()),flush=True)
    print('TP',pd.Series(tp[tp>0]).value_counts().sort_index().to_dict(),flush=True)
    return test,tp,{'P':P,'H':H,'ev':ev,'models':models,'calibrators':cals,'train':train,'allowed':allowed}

def save_submission(test,tp,path='submission.csv'):
    sub=pd.DataFrame({'mint':test.mint.to_numpy(),'tp':np.asarray(tp,dtype=float)})
    expected=pd.read_csv(f'{DATA}/test.csv',usecols=['mint']).mint
    assert sub.mint.is_unique and len(sub)==len(expected) and set(sub.mint)==set(expected)
    assert np.isfinite(sub.tp).all() and sub.tp.ge(0).all()
    sub=expected.to_frame().merge(sub,on='mint',validate='one_to_one',sort=False)
    sample=Path(DATA)/'sample_submission.csv'
    if sample.exists():
        template=pd.read_csv(sample)
        assert list(template.columns)==['mint','tp'] and template.mint.is_unique and set(expected).issubset(set(template.mint))
        template=template[template.mint.isin(expected)]
        sub=template[['mint']].merge(sub,on='mint',validate='one_to_one',sort=False)
    assert sub.notna().all().all();sub.to_csv(path,index=False)
    print('Saved',path,len(sub),'rows',flush=True)
    return sub


REP_DAY = 86400
def reputation_features():
    t0 = time.time()
    mig = pd.read_csv(f'{DATA}/pfamm_migrations.csv', usecols=['mint', 'mt']).drop_duplicates('mint').set_index('mint').mt
    tr = pd.read_csv(f'{DATA}/train.csv')[['mint', 'mt', 'max_x']]
    te = pd.read_csv(f'{DATA}/test.csv')[['mint', 'mt']]
    U = pd.concat([tr, te]).reset_index(drop=True)
    U['good'] = (U.max_x >= 3).astype(float).where(U.max_x.notna())
    univ = set(U.mint)
    cr = pd.read_csv(f'{DATA}/pumpfun_token_creation.csv', usecols=['mint', 'creator']).drop_duplicates('mint').set_index('mint').creator
    wid, first_seen = {}, {}
    def ids(s):
        for w in pd.unique(s):
            if w not in wid: wid[w] = len(wid)
        return s.map(wid).astype(np.int64)
    CC = ['ts', 'mint', 'wallet', 'direction', 'sol', 'tok', 'provided_gas_fee', 'provided_gas_limit', 'transaction_version',
          'tip_index', 'num_signatures', 'parent_program', 'lookup_tables', 'failed']
    AC = ['ts', 'mint', 'signing_wallet', 'direction', 'sol', 'tok', 'provided_gas_fee', 'provided_gas_limit', 'parent_program']
    last_day = pd.to_datetime(U.mt.max(), unit='s').strftime('%Y-%m-%d')
    ev = []
    for day, cp, ap in day_files(DATA):
        if day > last_day: continue
        c = pd.read_parquet(cp, columns=CC); c = c[c.failed == 0].drop(columns='failed')
        c['buy'] = c.direction.eq('buy')
        a = pd.read_parquet(ap, columns=AC).rename(columns={'signing_wallet': 'wallet'}); a['buy'] = a.direction.eq('B')
        a['transaction_version'] = -9; a['tip_index'] = -9; a['num_signatures'] = -9; a['lookup_tables'] = None
        x = pd.concat([c, a], ignore_index=True).drop(columns='direction')
        x['mt'] = x.mint.map(mig); x = x[x.mt.notna() & (x.ts <= x.mt + 60)]
        x['w'] = ids(x.wallet)
        # first_seen as of token T: earlier days plus same-day tokens that migrated no later than T (no dependence on later tokens)
        tm = x.groupby(['w', 'mint'], sort=False).agg(t=('ts', 'min'), mt=('mt', 'first')).reset_index().sort_values(['mt', 'mint'], kind='stable')
        tm['fs'] = tm.groupby('w').t.cummin()
        prev = tm.w.map(first_seen)
        tm['fs'] = np.where(prev.notna(), np.minimum(tm.fs, prev.fillna(0)), tm.fs)
        for w, t in tm.groupby('w').t.min().items():
            if w not in first_seen or t < first_seen[w]: first_seen[w] = t
        x = x[x.mint.isin(univ)].copy()
        x = x.merge(tm[['w', 'mint', 'fs']], on=['w', 'mint'], how='left')
        x['fresh'] = (x.ts - x.fs) < 3600; x = x.drop(columns='fs')
        x['term'] = x.parent_program.fillna('none'); x['lut'] = x.lookup_tables.notna()
        ev.append(x[['mint', 'ts', 'w', 'buy', 'sol', 'tok', 'provided_gas_fee', 'provided_gas_limit', 'transaction_version',
                     'tip_index', 'num_signatures', 'term', 'lut', 'fresh']])
        del c, a, x; gc.collect()
    E = pd.concat(ev, ignore_index=True); del ev; gc.collect()
    mt_u = U.set_index('mint').mt; E['mt'] = E.mint.map(mt_u)
    L = U[U.good.notna()].sort_values('mt').reset_index(drop=True)
    mts, gs = L.mt.values, L.good.values
    csum = np.concatenate([[0], np.cumsum(gs)])
    lo = np.searchsorted(mts, mts - REP_DAY); n = np.arange(len(L)) - lo
    e = np.where(n >= 50, (csum[np.arange(len(L))] - csum[lo]) / np.maximum(n, 1), np.nan)
    L['e'] = pd.Series(e).fillna(pd.Series(gs).expanding().mean().shift().fillna(0.15)).values
    L['x'] = L.good - L.e
    lab = L.set_index('mint')[['mt', 'good', 'x']]
    B = E[E.buy & (E.sol > 0)].copy()
    B['prio'] = B.provided_gas_fee.astype(str)
    B['combo'] = (B.term.astype(str) + '|' + B.provided_gas_limit.astype(str) + '|' + B.prio + '|' +
                  B.num_signatures.astype(str) + '|' + (B.tip_index >= 0).astype(str))
    P = B.groupby(['mint', 'w']).sol.sum().reset_index().join(lab, on='mint', how='left')
    P['mt'] = P.mint.map(mt_u)
    U['ds'] = (U.mt // REP_DAY) * REP_DAY
    out = []
    for ds in sorted(U.ds.unique()):
        cut = ds - GAP
        cur = U[U.ds == ds].mint
        Pc = P[P.mint.isin(cur)]; Bc = B[B.mint.isin(cur)]
        Ph = P[P.good.notna() & (P.mt < cut)]
        f = pd.DataFrame(index=pd.Index(cur, name='mint'))
        for nm, H in (('all', Ph), ('72h', Ph[Ph.mt >= cut - 3 * REP_DAY])):
            g = H.groupby('w').agg(xs=('x', 'sum'), n=('x', 'size'))
            q = Pc.join(g, on='w'); q['n'] = q['n'].fillna(0); q['xs'] = q['xs'].fillna(0)
            q['xn'] = q['xs'] / (q['n'] + 5); q['kn'] = (q['n'] > 0).astype(float)
            sw = q.groupby('mint').sol.sum()
            for col, src in (('xt', 'xs'), ('xtn', 'xn'), ('known', 'kn')):
                f[f'a_{col}_{nm}'] = (q[src] * q.sol).groupby(q.mint).sum() / sw
            f[f'a_known_n_{nm}'] = q.groupby('mint').kn.sum()
        Bh = B[(B.mt < cut) & (B.mt >= cut - 7 * REP_DAY) & B.mint.isin(lab.index)]
        for comp in ('term', 'provided_gas_limit', 'prio', 'num_signatures', 'tip_index', 'transaction_version', 'lut', 'fresh', 'combo'):
            kk = Bh[[comp, 'mint']].drop_duplicates(); kk['x'] = kk.mint.map(lab.x)
            r = kk.groupby(comp, observed=True).x.agg(['sum', 'size'])
            rep = r['sum'] / (r['size'] + 10)
            v = Bc[comp].map(rep).astype(float).fillna(0) * Bc.sol
            f[f'b_{comp}'] = v.groupby(Bc.mint).sum() / Bc.groupby('mint').sol.sum()
        cs_ = Bc.groupby(['mint', 'combo']).sol.sum()
        f['b_conc'] = cs_.groupby(level=0).max() / cs_.groupby(level=0).sum()
        f['b_ncombo'] = cs_.groupby(level=0).size()
        f['b_fresh_share'] = (Bc.sol * Bc.fresh).groupby(Bc.mint).sum() / Bc.groupby('mint').sol.sum()
        H3 = Ph[Ph.mt >= cut - 3 * REP_DAY]; ntok = H3.mint.nunique()
        H3 = H3.assign(bd=(H3.good == 0).astype(float))
        g = H3.groupby('w').agg(nb=('bd', 'sum'), ng=('good', 'sum'), n=('good', 'size'))
        bad = g[(g.nb >= 2) & (g.ng == 0) & (g.n <= 0.05 * max(ntok, 1))].index
        gd = g[(g.ng >= 2) & (g.ng > g.nb)].index
        sw = Pc.groupby('mint').sol.sum()
        for nm, S in (('bad', bad), ('good', gd)):
            m = Pc.w.isin(S)
            f[f'c_{nm}_n'] = m.groupby(Pc.mint).sum()
            f[f'c_{nm}_sol'] = (Pc.sol * m).groupby(Pc.mint).sum() / sw
        out.append(f)
    F = pd.concat(out)
    E['stok'] = np.where(E.buy, E.tok, -E.tok)
    h = E.groupby(['mint', 'w']).agg(net=('stok', 'sum'), first=('ts', 'min'))
    h['bought'] = E[E.buy].groupby(['mint', 'w']).tok.sum().reindex(h.index).fillna(0)
    h = h.reset_index()
    h['early'] = h['first'] <= h.mint.map(E.groupby('mint').ts.min()) + 5
    h['sh'] = h.net.clip(lower=0) / 1e9
    crw = cr.map(wid)
    rows = []
    for m, g in h.groupby('mint', sort=False):
        s = np.sort(g.sh.values)[::-1]; s = s[s > 0]
        r = {'mint': m, 'd_n_hold': int((s >= 0.001).sum()), 'd_top1': s[:1].sum(), 'd_top10': s[:10].sum(), 'd_hhi': (s ** 2).sum()}
        c = crw.get(m)
        r['d_creator'] = g.sh[g.w == c].sum() if c is not None and not pd.isna(c) else 0.0
        big = s[s >= 0.005]; best_n, best_sh = 0, 0.0; j = 0
        for i in range(len(big)):
            j = max(j, i)
            while j + 1 < len(big) and big[i] / big[j + 1] <= 1.1: j += 1
            if j - i + 1 > best_n: best_n, best_sh = j - i + 1, big[i:j + 1].sum()
        r['d_eq_n'] = best_n if best_n >= 2 else 0; r['d_eq_sh'] = best_sh if best_n >= 2 else 0.0
        b = g[g.bought > 0]
        r['d_sold_frac'] = float((b.net < 0.1 * b.bought).mean()) if len(b) else np.nan
        r['d_early_sh'] = g.sh[g.early].sum()
        rows.append(r)
    F = F.join(pd.DataFrame(rows).set_index('mint'), how='left').reset_index()
    del E, B, P, h; gc.collect()
    print('reputation features', F.shape, f'{time.time()-t0:.0f}s', flush=True)
    return F

TX69 = ['tx_n', 'tx_gross_sol', 'tx_net_sol', 'tx_abs_net_sol', 'tx_net_buy_share', 'tx_two_sided_share', 'tx_mixed_gross_share',
        'tx_multi_event_share', 'tx_multi_signer_gross_share', 'tx_buy_events', 'tx_sell_events', 'tx_buy_max', 'tx_sell_max',
        'tx_largest_abs_net_share', 'tx_buy_signers', 'tx_sell_signers', 'tx_participants', 'tx_pool_median', 'tx_gross_over_pool',
        'tx_abs_net_over_pool', 'tx_price_envelope_ratio', 'tx_signer_buy_sol', 'tx_signer_sell_sol', 'tx_buy_hhi', 'tx_sell_hhi',
        'tx_buy_top1_share', 'tx_sell_top1_share', 'tx_prior_buyer_later_sell_share',
        'pre_failed', 'curve_n', 'curve_sol', 'curve_uw', 'curve_dur', 'curve_buy_share', 'curve_buy_max', 'curve_top1', 'curve_top5',
        'curve_last60_sol', 'curve_last60_uw', 'curve_last300_sol', 'curve_last300_uw', 'curve_last300_share', 'curve_failed',
        'fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300', 'fail_share', 'fail_uw_over_uw', 'gas_med300',
        'gas_p90_300', 'tip_share300', 'name_len', 'bs_ops', 'bs_buys', 'bs_amt_sum', 'gas_used', 'amount_of_instructions',
        'bundle_size', 'bundled_buys', 'bundled_buys_count', 'dev_balance', 'direct_pf_invocation', 'is_cashback_enabled',
        'token2022', 'age_s', 'log_mcap', 'entry_vs_curve']
RL_LEVELS = [3., 4., 5., 7., 10.]
RL_SEEDS = (0, 1, 2)
RL_OOF_DAYS = 14          # calibration: out-of-sample predictions of the last 14 training days
RL_WINDOW = 30 * 86400
RL_EV_MIN = 0.1
RL_LGB = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_child_samples=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)

from catboost import CatBoostClassifier

def rl_fit_predict(tr, te, cols):  # v2: mean of LightGBM (3 seeds) and CatBoost per level
    P = np.zeros((len(te), len(RL_LEVELS)))
    for j, lv in enumerate(RL_LEVELS):
        y = (tr.max_x.to_numpy() >= lv).astype(int)
        for s in RL_SEEDS:
            m = lgb.train({**RL_LGB, 'seed': s}, lgb.Dataset(tr[cols], y), 400)
            P[:, j] += m.predict(te[cols]) / len(RL_SEEDS) / 2
        cb = CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=3, thread_count=4, random_seed=0, verbose=0, allow_writing_files=False)
        P[:, j] += cb.fit(tr[cols], y).predict_proba(te[cols])[:, 1] / 2
    return P

def rl_logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def rl_run(T, R):
    X = T.merge(R, on='mint', how='left', validate='one_to_one')
    cols = TX69 + [c for c in R.columns if c[:2] in ('a_', 'b_', 'c_', 'd_')]
    train = X[X.is_test.eq(0)].copy(); test = X[X.is_test.eq(1)].copy()
    assert test.day.nunique() == 1, 'Expected one test day'
    start = day_start(test.day.iloc[0])
    train = train[(train.mt + GAP <= start) & (train.mt >= start - RL_WINDOW)].sort_values('mt', kind='stable')
    # out-of-sample predictions for calibration: each of the last RL_OOF_DAYS days predicted by a model trained before it
    oof = []
    for k in range(RL_OOF_DAYS, 0, -1):
        e = start - k * 86400
        tr = train[(train.mt < e - GAP) & (train.mt >= e - RL_WINDOW)]; te = train[(train.mt >= e) & (train.mt < e + 86400)]
        if len(te) == 0 or len(tr) < 3000: continue
        oof.append((te, rl_fit_predict(tr, te, cols)))
        print('oof', pd.to_datetime(e, unit='s').date(), len(tr), len(te), flush=True)
    Oy = pd.concat([o[0] for o in oof]); Op = np.vstack([o[1] for o in oof])
    Pt = rl_fit_predict(train, test, cols)
    Pc = np.zeros_like(Pt)
    for j, lv in enumerate(RL_LEVELS):
        cal = LogisticRegression(C=1e6).fit(rl_logit(Op[:, j]).reshape(-1, 1), (Oy.max_x.to_numpy() >= lv).astype(int))
        Pc[:, j] = cal.predict_proba(rl_logit(Pt[:, j]).reshape(-1, 1))[:, 1]
    Pc = np.minimum.accumulate(Pc, axis=1)
    miss = np.array([np.maximum(train.finalx[train.max_x < lv] - 1.3, -1).mean() for lv in RL_LEVELS])
    EV = Pc * (np.array(RL_LEVELS) - 1.3) + (1 - Pc) * miss
    best = EV.argmax(1); bev = EV.max(1)
    tp = np.where(bev > RL_EV_MIN, np.array(RL_LEVELS)[best], 0.0)
    print('TRAIN', len(train), 'OOF', len(Oy), 'TEST', len(test), test.day.iloc[0], 'BUYS', int((tp > 0).sum()),
          'TP', pd.Series(tp[tp > 0]).value_counts().sort_index().to_dict(), flush=True)
    return test, tp, {'P': Pc, 'EV': EV, 'miss': miss}'''


def vp_probabilities(levels=LEVELS):
    """Calibrated P(max_x >= k) of the embedded notebook for the test tokens: DataFrame indexed by mint, one column per level."""
    import time
    t0 = time.time()
    os.environ['PUMP_DATA_DIR'] = DATA
    ns = {'__name__': 'vp'}
    exec(compile(VP_SRC, 'vp_v11', 'exec'), ns)
    T = ns['transaction_table']()
    R = ns['reputation_features']()
    test, tp, info = ns['rl_run'](T, R)
    rl = [float(k) for k in ns['RL_LEVELS']]
    assert rl[:4] == [3.0, 4.0, 5.0, 7.0], rl
    assert all(float(k) in rl for k in levels), (levels, rl)
    out = pd.DataFrame(np.asarray(info['P'], float)[:, [rl.index(float(k)) for k in levels]], index=pd.Index(test.mint.values, name='mint'),
                       columns=list(levels))
    out = out[~out.index.duplicated()]
    del ns, T, R, test, tp, info
    gc.collect()
    print(f'vp probabilities: {out.shape} in {time.time() - t0:.0f} s')
    return out


# %% [markdown]
# ## Run: train on the whole labelled window, decide the test day, write the file

# %%
def tables():
    """Training table, test table and the feature columns."""
    train, test, cre = load()
    feat = build_features(pd.concat([train[['mint', 'mt', 'day']], test[['mint', 'mt', 'day']]]), cre.set_index('mint').creator)
    TR, TE = add_wallet_features(prep(train, cre, feat), prep(test, cre, feat))
    TR, TE = add_u1_features(TR, TE)
    return TR, TE, feature_columns(TR)


def main(levels=LEVELS, margin=MARGIN, fixed=None, out=None):
    vp = None
    if VP_BLEND:
        try:                                     # first, so the memory of the two pipelines does not overlap; a failure must not stop the run
            vp = vp_probabilities(levels)
        except Exception:
            print('VP FAILED -> v12 probabilities alone')
            traceback.print_exc()
            vp = None
        gc.collect()
    TR, TE, cols = tables()
    ev, P = expected_profit(TR, TE, cols, levels, vp=vp)
    tp = decide(ev, levels, margin, fixed)
    sub = pd.DataFrame({'mint': TE.mint, 'tp': tp})
    sample = pd.read_csv(f'{DATA}/sample_submission.csv', usecols=['mint'])
    sub = sample.merge(sub, on='mint', how='left').fillna({'tp': 0.0})
    assert len(sub) == len(sample) and sub.mint.is_unique
    assert ((sub.tp == 0) | sub.tp.between(3, 100)).all()
    path = out or f'{OUT_DIR}/submission.csv'
    sub.to_csv(path, index=False)
    print(f'{path}: {len(sub)} rows, {int((sub.tp > 0).sum())} bought; tp counts {sub.tp[sub.tp > 0].value_counts().sort_index().to_dict()}')
    return sub, TE, ev, P


if __name__ == '__main__':
    main()
