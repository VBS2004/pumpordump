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

# %%
import os, glob, numpy as np, pandas as pd, lightgbm as lgb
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
WINDOW_DAYS = 45            # v11: training labels from train.csv + train_archive.csv, last 45 days before the test day (4cf/4cg)
SHRINK = 0.7                # v10: P_k for k >= 4 is pulled toward the training base rate (winner's curse across levels, 4bp/4bq)
SEEDS = 10                  # LightGBM seeds per model (4av: 3 -> 10 halves the run-to-run noise)
ET_TREES = 1000             # ExtraTrees trees per model (4av: 300 -> 1000)
CB_SEEDS = 10               # v12: CatBoost averaged over 10 seeds (4do/4dt)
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


def expected_profit(trn, val, cols, levels=LEVELS):
    """Per token and level: expected profit of buying at that level, P_k * (k - 1.3) + (1 - P_k) * H_k(token)."""
    P = np.column_stack([fit_level(trn, val, cols, k) for k in levels])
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
    TR, TE, cols = tables()
    ev, P = expected_profit(TR, TE, cols, levels)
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
