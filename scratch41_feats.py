"""Experiment U features (released-notebook ideas): wallet reputation (A), bad/good wallet lists (C), fingerprint reputation (B),
reverted-transaction counts (FAIL). Per-day tables cached in cache/u/; fold-level features in u_features(). Leakage rule: a token
of day D only sees labelled tokens with mt < D - 2h."""
import glob, os, time, numpy as np, pandas as pd
import solution as S

OUT = 'cache/u'
A_COLS = ['a_xt_all', 'a_xtn_all', 'a_known_all', 'a_known_n_all', 'a_xt_72h', 'a_xtn_72h', 'a_known_72h', 'a_known_n_72h']
C_COLS = ['c_bad_n', 'c_bad_sol', 'c_good_n', 'c_good_sol']
COMPS = ['term', 'provided_gas_limit', 'prio', 'num_signatures', 'tip', 'transaction_version', 'lut', 'combo']
B_COLS = ['b_' + c for c in COMPS] + ['b_conc', 'b_ncombo']
FAIL_COLS = ['fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300', 'fail_share', 'fail_uw_over_uw']
DAY, GAP = 86400, 7200
CC = ['mint', 'wallet', 'direction', 'sol', 'ts_rel', 'failed', 'provided_gas_fee', 'provided_gas_limit', 'transaction_version',
      'tip_index', 'num_signatures', 'parent_program', 'lookup_tables']
AC = ['mint', 'signing_wallet', 'direction', 'base_token', 'sol', 'ts_rel', 'provided_gas_fee', 'provided_gas_limit', 'parent_program']
FLT = [('ts_rel', '<=', 60)]


def _p(kind, day):
    return f'{OUT}/{kind}2_{day}.parquet'                  # '2': numeric fingerprint values formatted as floats


def build_day(day):
    os.makedirs(OUT, exist_ok=True)
    if all(os.path.exists(_p(k, day)) for k in ('pairs', 'fp', 'fail')):
        return
    c = pd.read_parquet(S.tape(day, 'pumpfun_all_swaps'), columns=CC, filters=FLT)
    # reverted rows -> FAIL table
    bad, ok = c.failed != 0, c.failed == 0
    b = c[bad]
    f = pd.DataFrame(index=pd.Index(c.mint.unique(), name='mint'))
    f['fail_buy'] = b[b.direction == 'buy'].groupby('mint').size()
    f['fail_uw'] = b.groupby('mint').wallet.nunique()
    f['fail_post'] = b[b.ts_rel >= 0].groupby('mint').size()
    f['fail_last60'] = b[(b.ts_rel < 0) & (b.ts_rel >= -60)].groupby('mint').size()
    f['fail_last300'] = b[(b.ts_rel < 0) & (b.ts_rel >= -300)].groupby('mint').size()
    nb, no = bad.groupby(c.mint).sum(), ok.groupby(c.mint).sum()
    f['fail_share'] = (nb / (nb + no)).reindex(f.index)
    f[['fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300']] = f[['fail_buy', 'fail_uw', 'fail_post', 'fail_last60', 'fail_last300']].fillna(0).astype(int)
    uw_ok = c[ok].groupby('mint').wallet.nunique().reindex(f.index)
    f['fail_uw_over_uw'] = f.fail_uw / uw_ok.where(uw_ok > 0)
    f[FAIL_COLS].to_parquet(_p('fail', day))
    # executed buys of the curve and of the pool
    c = c[ok & (c.direction == 'buy') & (c.sol > 0)].drop(columns=['failed', 'direction'])
    a = pd.read_parquet(S.tape(day, 'pumpswap_all_swaps'), columns=AC, filters=FLT)
    raw = a.direction.str.upper().str.startswith('B')
    a = a[np.where(a.base_token == S.WSOL, ~raw, raw) & (a.sol > 0)].rename(columns={'signing_wallet': 'wallet'}).drop(columns=['direction', 'base_token'])
    a['num_signatures'], a['tip_index'], a['transaction_version'], a['lookup_tables'] = -9, -9, -9, np.nan
    x = pd.concat([c, a], ignore_index=True)
    n_curve = len(c)
    x['pool'] = np.arange(len(x)) >= n_curve
    x.groupby(['mint', 'wallet'], sort=False).sol.sum().rename_axis(['mint', 'w']).reset_index().to_parquet(_p('pairs', day))
    # fingerprint components (pool rows: no tip / version / lut info)
    v = pd.DataFrame({'mint': x.mint.values, 'sol': x.sol.values})
    v['term'] = x.parent_program.fillna('none').values
    num = lambda col: pd.to_numeric(col, errors='coerce').astype('float64').astype(str).values   # one string format on every day
    v['provided_gas_limit'] = num(x.provided_gas_limit)
    v['prio'] = num(x.provided_gas_fee)
    v['num_signatures'] = num(x.num_signatures.where(~x.pool, -9))
    v['tip'] = np.where(x.pool, '-9', (x.tip_index >= 0).astype(str))
    v['transaction_version'] = num(x.transaction_version.where(~x.pool, -9))
    v['lut'] = (x.lookup_tables.notna() & ~x.pool).astype(str).values
    v['combo'] = v.term + '|' + v.provided_gas_limit + '|' + v.prio + '|' + v.num_signatures + '|' + v.tip
    del x
    fp = pd.concat([v.groupby(['mint', k], sort=False).sol.sum().rename_axis(['mint', 'val']).reset_index().assign(comp=k)
                    for k in COMPS], ignore_index=True)[['mint', 'comp', 'val', 'sol']]
    fp.to_parquet(_p('fp', day))


def load_tables(lo, hi):
    days = [d for d in S.pool_tape_days() if lo <= d <= hi]
    P, F, X = [], [], []
    for d in days:
        build_day(d)
        P.append(pd.read_parquet(_p('pairs', d)).assign(day=d))
        F.append(pd.read_parquet(_p('fp', d)).assign(day=d))
        X.append(pd.read_parquet(_p('fail', d)))
    P = pd.concat(P, ignore_index=True)
    P['w'] = pd.factorize(P.w)[0].astype(np.int32)
    return P, pd.concat(F, ignore_index=True), pd.concat(X)


def _share(num, den, idx):
    return (num / den).reindex(idx)


def u_features(tok, lab, PAIRS, FP):
    tok = tok.drop_duplicates('mint')
    lab = lab.drop_duplicates('mint').sort_values(['mt', 'mint'], kind='stable').reset_index(drop=True)
    # labelled outcome relative to the trailing 24h base rate
    mts, g = lab.mt.to_numpy(), (lab.max_x >= 3).astype(float).to_numpy()
    cs, i = np.concatenate([[0], np.cumsum(g)]), np.arange(len(lab))
    lo = np.searchsorted(mts, mts - DAY)
    n = i - lo
    base = pd.Series(g).expanding().mean().shift().fillna(0.15).to_numpy()
    e = np.where(n >= 50, (cs[i] - cs[lo]) / np.maximum(n, 1), base)
    lab['good'], lab['x'] = g, g - e
    LX = lab.set_index('mint')[['mt', 'good', 'x']]
    keep = set(tok.mint) | set(lab.mint)
    # labelled history pairs / fingerprint rows (sorted by mt), current-token pairs / rows (sorted by day start)
    Pk = PAIRS[PAIRS.mint.isin(keep)][['mint', 'w', 'sol']]
    Fk = FP[FP.mint.isin(keep)][['mint', 'comp', 'val', 'sol']]
    PH = Pk.join(LX, on='mint', how='inner').sort_values('mt', kind='stable')
    FH = Fk.join(LX, on='mint', how='inner').sort_values('mt', kind='stable')
    ds = ((tok.set_index('mint').mt // DAY) * DAY).astype(np.int64)
    PC = Pk.join(ds.rename('ds'), on='mint', how='inner').sort_values('ds', kind='stable')
    FC = Fk.join(ds.rename('ds'), on='mint', how='inner').sort_values('ds', kind='stable')
    phm, fhm, pcd, fcd = PH.mt.to_numpy(), FH.mt.to_numpy(), PC.ds.to_numpy(), FC.ds.to_numpy()
    out = []
    for d in np.sort(ds.unique()):
        cut = d - GAP
        cur = ds.index[ds.to_numpy() == d]
        f = pd.DataFrame(index=pd.Index(cur, name='mint'), columns=A_COLS + C_COLS + B_COLS, dtype=float)
        Pc = PC.iloc[np.searchsorted(pcd, d):np.searchsorted(pcd, d, 'right')]
        Fc = FC.iloc[np.searchsorted(fcd, d):np.searchsorted(fcd, d, 'right')]
        Ph = PH.iloc[:np.searchsorted(phm, cut)]            # labelled tokens with mt < cut only
        ph3 = Ph.iloc[np.searchsorted(Ph.mt.to_numpy(), cut - 3 * DAY):]
        sw = Pc.groupby('mint').sol.sum()
        wc = pd.Index(Pc.w.unique())
        for nm, H in (('all', Ph), ('72h', ph3)):
            H = H[H.w.isin(wc)]
            gw = H.groupby('w').x.agg(xs='sum', n='size')
            q = Pc[['mint', 'w', 'sol']].join(gw, on='w')
            q['n'], q['xs'] = q['n'].fillna(0), q['xs'].fillna(0)
            q['xn'], q['kn'] = q['xs'] / (q['n'] + 5), (q['n'] > 0).astype(float)
            for col, src in (('xt', 'xs'), ('xtn', 'xn'), ('known', 'kn')):
                f[f'a_{col}_{nm}'] = _share((q[src] * q.sol).groupby(q.mint).sum(), sw, f.index)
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
            f[f'c_{nm}_sol'] = _share((Pc.sol * m).groupby(Pc.mint).sum(), sw, f.index)
        # fingerprint reputation from the 7 days before the cut
        Bh = FH.iloc[np.searchsorted(fhm, cut - 7 * DAY):np.searchsorted(fhm, cut)]
        r = Bh.groupby(['comp', 'val']).x.agg(['sum', 'size'])
        rep = (r['sum'] / (r['size'] + 10)).rename('rep')
        Fc = Fc.join(rep, on=['comp', 'val'])
        Fc = Fc.assign(rs=Fc.rep.fillna(0) * Fc.sol)
        s = Fc.groupby(['comp', 'mint'])[['rs', 'sol']].sum()
        bw = (s.rs / s.sol).unstack('comp')
        for k in COMPS:
            if k in bw:
                f['b_' + k] = bw[k].reindex(f.index)
        cm = Fc[Fc.comp == 'combo'].groupby('mint').sol
        f['b_conc'] = (cm.max() / cm.sum()).reindex(f.index)
        f['b_ncombo'] = cm.size().reindex(f.index).astype(float)
        out.append(f)
    return pd.concat(out).reindex(tok.mint.values)[A_COLS + C_COLS + B_COLS].astype(float)


if __name__ == '__main__':
    L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
    L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
    have = set(L.day)
    days = [d for d in S.pool_tape_days() if d in have][-3:]
    print('days', days)
    for d in days:
        for k in ('pairs', 'fp', 'fail'):
            if os.path.exists(_p(k, d)):
                os.remove(_p(k, d))                     # time a cold build (only these three test-day files)
        t = time.time(); build_day(d); print(f'build_day {d}: {time.time()-t:.1f}s')
    t = time.time(); PAIRS, FP, FAIL = load_tables(days[0], days[2]); print(f'load_tables {time.time()-t:.1f}s')
    print('PAIRS', PAIRS.shape, PAIRS.dtypes.to_dict(), '\nFP', FP.shape, '\nFAIL', FAIL.shape)
    print(FAIL.describe().T)
    d3 = pd.Timestamp(days[2], tz='UTC').timestamp()
    tok = L[L.day.isin(days)][['mint', 'mt']].sort_values(['mt', 'mint']).reset_index(drop=True)
    lab = L[L.day.isin(days[:2])][['mint', 'mt', 'max_x']]            # includes the last 2h before day 3: must be ignored
    cut = d3 - GAP
    print('tokens', len(tok), 'labelled', len(lab), 'test day', (tok.mt >= d3).sum())
    t = time.time(); U = u_features(tok, lab, PAIRS, FP); print(f'u_features {time.time()-t:.1f}s')
    print(U.shape); print(U.describe().T.to_string())
    te = tok[tok.mt >= d3]
    Ut = u_features(tok, lab[lab.mt <= cut], PAIRS, FP)          # truncated labels give the same day-3 features
    pd.testing.assert_frame_equal(U.loc[te.mint], Ut.loc[te.mint])
    # leak check 1: later half of day-3 tokens removed
    keepm = te.mt.sort_values().iloc[:len(te) // 2].index
    tok2 = pd.concat([tok[tok.mt < d3], te.loc[keepm]])
    U2 = u_features(tok2, lab, PAIRS, FP)
    pd.testing.assert_frame_equal(U.loc[tok2.mint], U2.loc[tok2.mint])
    # leak check 2: alter max_x of labelled tokens with mt >= cut
    lab3 = lab.copy(); lab3.loc[lab3.mt >= cut, 'max_x'] = 1000.0
    print('altered labels', (lab.mt >= cut).sum())
    U3 = u_features(tok, lab3, PAIRS, FP)
    pd.testing.assert_frame_equal(U.loc[te.mint], U3.loc[te.mint])
    # and altering max_x before the cut must change something (sanity)
    lab4 = lab.copy(); lab4.loc[lab4.mt < cut, 'max_x'] = 1000.0
    assert not U.loc[te.mint].equals(u_features(tok, lab4, PAIRS, FP).loc[te.mint])
    print('leak checks passed')
