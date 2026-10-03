"""Wallet features (research.md 4w).
Participation = (token, wallet) with SOL bought in the token's first 60 s on the pool and the time of the first buy.
Label-free features use only days before the token's day. Outcome features follow the one-hour rule via an as-of join."""
import os, glob, numpy as np, pandas as pd

DATA = 'data'
WSOL = 'So11111111111111111111111111111111111111112'
LOOKBACK, SNIPE_S, SNIPE_N = 14, 5, 5
PRIOR, A = 0.14, 5.0                 # base rate from the competition page ("about 14% reach 3x"), 5 pseudo-tokens
SMART, COLD, MIN_N = 0.25, 0.08, 5
CACHE = 'cache/wallet_part.parquet'
W_COLS = ['w_snipe_share', 'w_repeat_share', 'w_rep_mean', 'w_smart_share', 'w_cold_share']


def tape_days():
    return sorted(os.path.basename(p)[4:14] for p in glob.glob(f'{DATA}/day_*_pumpswap_all_swaps.parquet'))


def participation(force=False):
    if os.path.exists(CACHE) and not force:
        cached = pd.read_parquet(CACHE)
        if set(tape_days()) <= set(cached.day):
            return cached
        print(f'{CACHE} is stale (new tape days), rebuilding', flush=True)
    parts = []
    for day in tape_days():
        a = pd.read_parquet(f'{DATA}/day_{day}_pumpswap_all_swaps.parquet',
                            columns=['mint', 'signing_wallet', 'direction', 'base_token', 'sol', 'ts_rel'])
        a = a[a.ts_rel.between(0, 60)]
        raw = a.direction.str.upper().str.startswith('B')
        a = a[np.where(a.base_token == WSOL, ~raw, raw)]
        g = a.groupby(['mint', 'signing_wallet']).agg(bsol=('sol', 'sum'), t_first=('ts_rel', 'min')).reset_index()
        g['day'] = day
        parts.append(g.rename(columns={'signing_wallet': 'w'}))
    P = pd.concat(parts, ignore_index=True)
    os.makedirs('cache', exist_ok=True)
    P.to_parquet(CACHE)
    return P


def label_free(P, token_days):
    """token_days: Series mint -> day for the tokens that need features."""
    daily = P.assign(snipe=P.t_first <= SNIPE_S).groupby(['w', 'day']).agg(n_tok=('mint', 'nunique'), n_snipe=('snipe', 'sum')).reset_index()
    daily['d'] = pd.to_datetime(daily.day)
    out = []
    for day, mints in token_days.groupby(token_days).groups.items():
        D = pd.Timestamp(day)
        hist = daily[(daily.d < D) & (daily.d >= D - pd.Timedelta(days=LOOKBACK))].groupby('w')[['n_tok', 'n_snipe']].sum()
        q = P[P.mint.isin(mints) & (P.day == day)].merge(hist, left_on='w', right_index=True, how='left').fillna({'n_tok': 0, 'n_snipe': 0})
        tot = q.groupby('mint').bsol.sum()
        out.append(pd.DataFrame({
            'w_snipe_share': q.bsol.where(q.n_snipe >= SNIPE_N, 0).groupby(q.mint).sum() / tot,
            'w_repeat_share': q.bsol.where(q.n_tok >= 1, 0).groupby(q.mint).sum() / tot}))
    return pd.concat(out)


def history(P, labels):
    """labels: DataFrame mint, mt, max_x (resolved tokens). One row per participation, ordered by resolution time."""
    H = P.merge(labels[['mint', 'mt', 'max_x']], on='mint')
    H = H.assign(r=(H.mt + 3600).astype(float), y=(H.max_x >= 3).astype(float)).sort_values(['r'], kind='stable')
    H['cum_n'] = H.groupby('w').cumcount() + 1
    H['cum_y'] = H.groupby('w').y.cumsum()
    return H[['w', 'r', 'cum_n', 'cum_y']]


def outcome(P, H, tokens, at_time=None):
    """tokens: DataFrame mint, mt. Wallet records as of mt (training rows: only tokens resolved before mt)
    or as of a fixed at_time (test day: only tokens resolved by then)."""
    q = P[P.mint.isin(tokens.mint)].merge(tokens[['mint', 'mt']], on='mint')
    q['t'] = (q.mt if at_time is None else pd.Series(at_time, index=q.index)).astype(float)
    q = pd.merge_asof(q.sort_values('t'), H.sort_values('r'), left_on='t', right_on='r', by='w', allow_exact_matches=True)
    n, y = q.cum_n.fillna(0), q.cum_y.fillna(0)
    q['rep'] = (y + A * PRIOR) / (n + A)
    tot = q.groupby('mint').bsol.sum()
    return pd.DataFrame({
        'w_rep_mean': (q.bsol * q.rep).groupby(q.mint).sum() / tot,
        'w_smart_share': q.bsol.where((n >= MIN_N) & (q.rep >= SMART), 0).groupby(q.mint).sum() / tot,
        'w_cold_share': q.bsol.where((n >= MIN_N) & (q.rep <= COLD), 0).groupby(q.mint).sum() / tot})
