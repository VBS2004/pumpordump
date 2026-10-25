"""4cw (research.md): the public wallet-sniper rule (shafiquatalishah/memecoins-wallet-sniper) per bot-like test day,
alone (SN) and as an add-on to v10 (V+S). Notebook functions copied unchanged; per-tape-day wallet rows cached in cache/sniper/."""
import glob, os, sys, numpy as np, pandas as pd
import solution as S

WSOL = "So11111111111111111111111111111111111111112"
OUT = 'cache/sniper'
os.makedirs(OUT, exist_ok=True)


# ---------------- copied from the notebook (cells 4 and 6), unchanged ----------------
def day_wallets(paths):
    """Per-(mint, wallet) SOL volume from the curve and the first 60s of AMM."""
    curve = pd.read_parquet(
        paths[0], columns=["mint", "ts_rel", "direction", "sol", "wallet", "failed"]
    )
    curve = curve[(curve["ts_rel"] < 0) & (curve["failed"] == 0)]
    curve = curve.assign(
        buy=np.where(curve["direction"].eq("buy"), curve["sol"], 0.0),
        sell=np.where(curve["direction"].eq("buy"), 0.0, curve["sol"]),
    )
    cg = curve.groupby(["mint", "wallet"], observed=True).agg(
        c_sol=("sol", "sum"), c_buy=("buy", "sum"),
        c_sell=("sell", "sum"), c_n=("sol", "size"),
    )

    amm = pd.read_parquet(
        paths[1],
        columns=["mint", "ts_rel", "direction", "base_token", "sol", "signing_wallet"],
    )
    amm = amm[(amm["ts_rel"] >= 0) & (amm["ts_rel"] <= 60)]
    raw_buy = amm["direction"].astype(str).str.upper().str.startswith("B")
    tok_buy = np.where(amm["base_token"].eq(WSOL), ~raw_buy, raw_buy)
    amm = amm.assign(
        buy=np.where(tok_buy, amm["sol"], 0.0),
        sell=np.where(tok_buy, 0.0, amm["sol"]),
    )
    ag = amm.groupby(["mint", "signing_wallet"], observed=True).agg(
        a_sol=("sol", "sum"), a_buy=("buy", "sum"),
        a_sell=("sell", "sum"), a_n=("sol", "size"),
    )
    ag.index = ag.index.set_names(["mint", "wallet"])

    out = cg.join(ag, how="outer").fillna(0.0).reset_index()
    out["sol"] = out["c_sol"] + out["a_sol"]
    out["buy"] = out["c_buy"] + out["a_buy"]
    out["sell"] = out["c_sell"] + out["a_sell"]
    out["n"] = out["c_n"] + out["a_n"]
    return out[["mint", "wallet", "sol", "buy", "sell", "n"]]


def wallet_features(rows, labels, migrations, alpha=5.0):
    """rows: mint, wallet, day, sol, buy, sell, n (unique per mint/wallet)."""
    w = rows.merge(migrations[["mint", "mt"]], on="mint", how="left")
    w = w.merge(labels[["mint", "max_x"]], on="mint", how="left")

    base3 = float((labels["max_x"] >= 3).mean())

    day_start = pd.to_datetime(w["day"], utc=True).astype("int64").to_numpy() // 10**9
    mt = pd.to_numeric(w["mt"], errors="coerce").to_numpy(dtype=float)
    late = np.nan_to_num(mt, nan=0.0) > (day_start + 86400 - 7200)
    known = (w["max_x"].notna().to_numpy() & ~late).astype(np.float64)

    wi, wu = pd.factorize(w["wallet"])
    day_cat = pd.Categorical(w["day"], categories=sorted(w["day"].unique()))
    di = day_cat.codes
    mi, mu = pd.factorize(w["mint"])
    n_w, n_d, n_m = len(wu), len(day_cat.categories), len(mu)

    win3 = (w["max_x"] >= 3).to_numpy(dtype=np.float64) * known
    key = wi.astype(np.int64) * n_d + di
    size = n_w * n_d

    def cum_prev(v):
        grid = np.bincount(key, weights=v, minlength=size).reshape(n_w, n_d)
        grid = np.cumsum(grid, axis=1)
        prev = np.zeros_like(grid)
        prev[:, 1:] = grid[:, :-1]
        return prev.ravel()[key]

    prior_n = cum_prev(known)
    r3 = (cum_prev(win3) + alpha * base3) / (prior_n + alpha)
    weight = w["sol"].clip(lower=1e-6).to_numpy()

    def gsum(v):
        return np.bincount(mi, weights=v, minlength=n_m)

    cnt = gsum(np.ones(len(w)))
    out = pd.DataFrame({"mint": mu})
    out["w_rate3_mean"] = gsum(r3) / cnt
    out["w_rate3_wmean"] = gsum(weight * r3) / gsum(weight)
    return out
# (only the two columns the rule uses are kept from wallet_features; the rest of the function only adds unused columns)


def tape_rows(d):
    p = f'{OUT}/rows_{d}.parquet'
    if not os.path.exists(p):
        r = day_wallets((f'data/day_{d}_pumpfun_all_swaps.parquet', f'data/day_{d}_pumpswap_all_swaps.parquet'))
        r['wallet'] = r['wallet'].astype(str)
        r.to_parquet(p)
    return pd.read_parquet(p)


L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
MIG = pd.read_csv('data/pfamm_migrations.csv', usecols=['mint', 'mt']).drop_duplicates('mint')
TAPES = sorted(os.path.basename(p)[4:14] for p in glob.glob('data/day_*_pumpfun_all_swaps.parquet')
               if os.path.exists(p.replace('pumpfun', 'pumpswap')))


def window(day):                                   # as rebuild_day.py: archived train.csv of the rotation, else the 30-day rule
    start = pd.Timestamp(day).timestamp()
    prev = (pd.Timestamp(day) - pd.Timedelta(days=1)).strftime('%m-%d')
    arch = [f for f in glob.glob('data_archive/*.csv') if f.endswith(f'_to_{prev}.csv')]
    if arch:
        tr = pd.read_csv(arch[0])
    else:
        lo = (pd.Timestamp(day) - pd.Timedelta(days=30)).strftime('%Y-%m-%d')
        tr = L[(L.day >= lo) & (L.mt <= start - 7200)][['mint', 'mt', 'max_x', 'final_x']]
    tr['day'] = pd.to_datetime(tr.mt, unit='s').dt.strftime('%Y-%m-%d')
    return tr


def sniper_day(day):
    TRAIN = window(day)
    ARCHIVE = L[L.mt < TRAIN.mt.min()][['mint', 'mt', 'max_x', 'final_x']]
    TEST = L[L.day == day][['mint', 'mt']].copy()
    labels = pd.concat([TRAIN, ARCHIVE], ignore_index=True)[['mint', 'max_x', 'final_x']].drop_duplicates('mint')
    train_days = sorted(TRAIN.day.unique())
    history = [d for d in TAPES if d < train_days[0]][-10:]
    needed = history + [d for d in train_days if d in TAPES] + ([day] if day in TAPES else [])
    rows = pd.concat([tape_rows(d).assign(day=d) for d in needed], ignore_index=True)
    feats = wallet_features(rows, labels, MIG)
    train_f, test_f = TRAIN.merge(feats, on='mint', how='left'), TEST.merge(feats, on='mint', how='left')
    cm, cw = float(train_f.w_rate3_mean.quantile(0.985)), float(train_f.w_rate3_wmean.quantile(0.985))
    pick = ((test_f.w_rate3_mean > cm) | (test_f.w_rate3_wmean > cw)).to_numpy()
    return pd.DataFrame({'day': day, 'mint': test_f.mint.values, 'tp_sn': np.where(pick, 4.0, 0.0)})


def v10_tp(R):
    lv = np.array(S.LEVELS, float)
    P = R[[f'P{k}' for k in S.LEVELS]].values.copy()
    base = R[[f'base{k}' for k in S.LEVELS]].values
    P[:, 1:] = S.SHRINK * P[:, 1:] + (1 - S.SHRINK) * base[:, 1:]
    P = np.minimum.accumulate(P, axis=1)
    return S.decide(P * (lv - 1 - S.COST) + (1 - P) * R[[f'H{k}' for k in S.LEVELS]].values)


# v10 reference picks: cached bot-like folds 09-20..10-11, fresh-day components from 10-12
B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('cache/newcols/base_*.parquet'))], ignore_index=True)
F = pd.read_parquet('cache/fresh_components.parquet')
for k in S.LEVELS:
    F[f'P{k}'] = (F[f'lgb{k}'] + F[f'et{k}'] + F[f'cb0_{k}']) / 3
V = pd.concat([B.assign(tp_v10=v10_tp(B))[['day', 'mint', 'tp_v10']], F.assign(tp_v10=v10_tp(F))[['day', 'mint', 'tp_v10']]], ignore_index=True)
V = V.drop_duplicates('mint', keep='last')

days = sorted(d for d in L.day.unique() if '2026-09-20' <= d and d in TAPES and (L.day == d).sum() > 100)
res = []
for day in days:
    p = f'{OUT}/sub_{day}.parquet'
    if not os.path.exists(p):
        sniper_day(day).to_parquet(p)
        print(day, 'done', flush=True)
    res.append(pd.read_parquet(p))
R = pd.concat(res, ignore_index=True).merge(L[['mint', 'max_x', 'final_x']], on='mint').merge(V[['mint', 'tp_v10']], on='mint', how='left')
R['has_v10'] = R.tp_v10.notna()
R['tp_v10'] = R.tp_v10.fillna(0.0)
R['tp_vs'] = np.where(R.tp_v10 > 0, R.tp_v10, R.tp_sn)
for c in ('sn', 'v10', 'vs'):
    R[f'p_{c}'] = S.pnl(R[f'tp_{c}'].values, R.max_x.values, R.final_x.values)
D = R.groupby('day').agg(n=('mint', 'size'), v10_ok=('has_v10', 'all'), b_sn=('tp_sn', lambda s: (s > 0).sum()), sn=('p_sn', 'sum'),
                         b_v10=('tp_v10', lambda s: (s > 0).sum()), v10=('p_v10', 'sum'), vs=('p_vs', 'sum'))
print(D.round(2).to_string())
rng = np.random.default_rng(0)
for nm, m in (('sanity 09-20..10-21 (in-sample for the rule)', (D.index <= '2026-10-21') & D.v10_ok), ('DECISION 10-22+', (D.index >= '2026-10-22') & D.v10_ok)):
    d = D[m]
    if len(d) == 0:
        print(f'{nm}: no days with v10 reference yet'); continue
    print(f'\n{nm}: {len(d)} days | v10 {d.v10.sum():+.2f} ({d.b_v10.sum()} buys) | SN {d.sn.sum():+.2f} ({d.b_sn.sum()} buys) | V+S {d.vs.sum():+.2f}')
    for c in ('sn', 'vs'):
        x = (d[c] - d.v10).values
        bt = [x[rng.integers(0, len(x), len(x))].sum() for _ in range(2000)]
        print(f'   {c} - v10: {x.sum():+.2f} 90% [{np.percentile(bt, 5):+.2f}, {np.percentile(bt, 95):+.2f}], ahead on {(x > 0).sum()} of {(x != 0).sum()} differing days')
