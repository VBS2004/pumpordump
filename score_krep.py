"""Descriptive comparison of replayed public notebooks (vp, emo) against our U1/base fits.
Reads runs/kexp/rep_out (override with env KREP_OUT). No training; prints sections A-F."""
import glob, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("KREP_OUT", os.path.join(ROOT, "runs/kexp/rep_out"))
FIT = os.path.join(ROOT, "cache/u/fit")
LV4, LVV, LVE = [3, 4, 5, 7], [3, 4, 5, 7, 10], [3, 4, 5, 6, 8]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
fmt = lambda df: print(df.to_string(float_format=lambda x: f"{x:.3f}"))
def head(t): print("\n" + "=" * 8, t, "=" * 8)

def payoff(tp, mx, fx):
    tp = np.nan_to_num(np.asarray(tp, float))
    return np.where(tp <= 0, 0.0, np.where(mx >= tp, tp - 1.3, np.maximum(fx - 1.3, -1.0)))

def mat(df, pre, lv): return df[[f"{pre}{k}" for k in lv]].to_numpy(float)

def dec(P, miss, lv, margin):
    """non-increasing P (n x L) -> EV, tp (0 below margin), max EV, argmax level."""
    P = np.minimum.accumulate(P, axis=1)
    ev = P * (np.array(lv) - 1.3) + (1 - P) * miss
    am = ev.argmax(1); mx = ev.max(1)
    best = np.array(lv)[am]
    return np.where(mx > margin, best, 0), mx, best

def ourP(u, shrink=True):
    P = np.column_stack([(u[f"lgb{k}"] + u[f"et{k}"] + u[[f"cb{i}_{k}" for i in range(3)]].mean(axis=1)) / 3 for k in LV4])
    return P if not shrink else np.column_stack([P[:, 0]] + [0.7 * P[:, j] + 0.3 * u[f"base{k}"] for j, k in enumerate(LV4) if j])

def ours(u, margin=0.2, shrink=True, miss=None):
    return dec(ourP(u, shrink), mat(u, "H", LV4) if miss is None else miss, LV4, margin)

# ---------------------------------------------------------------- loading
def load():
    vp_days = sorted(re.search(r"vp_(.*)\.parquet", f).group(1) for f in glob.glob(f"{OUT}/vp_*.parquet"))
    D = {}
    for day in vp_days:
        vp = pd.read_parquet(f"{OUT}/vp_{day}.parquet")
        up, bp = f"{FIT}/U1_{day}.parquet", f"{FIT}/base_{day}.parquet"
        if not os.path.exists(up): print(f"{day}: no U1 fit file, day skipped"); continue
        u = pd.read_parquet(up); b = pd.read_parquet(bp).set_index("mint") if os.path.exists(bp) else None
        ep = f"{OUT}/emo_{day}.parquet"; emo = pd.read_parquet(ep) if os.path.exists(ep) else None
        common = set(vp.mint) & set(u.mint)
        if set(vp.mint) != set(u.mint):
            print(f"WARNING {day}: vp {len(vp)} tokens, U1 {len(u)}, intersection {len(common)}")
        vp = vp[vp.mint.isin(common)].sort_values(["mt", "mint"]).reset_index(drop=True)
        u = u.set_index("mint").loc[vp.mint].reset_index()
        for name, o in (("U1", u), ("base", b), ("emo", emo)):
            if o is None: continue
            oo = o.set_index("mint") if "mint" in o.columns else o
            s = oo.index.intersection(pd.Index(vp.mint))
            assert np.allclose(oo.loc[s, "max_x"], vp.set_index("mint").loc[s, "max_x"]), f"{day}: max_x differs {name}"
        bb = None if b is None else b.reindex(vp.mint).reset_index()
        ee = None if emo is None else emo.set_index("mint").reindex(vp.mint).reset_index()
        D[day] = dict(u=u, b=bb, vp=vp, emo=emo, e=ee, mx=u.max_x.to_numpy(), fx=u.final_x.to_numpy())
    print("arms per day: " + "; ".join(f"{d}: U1{' base' if v['b'] is not None else ''} vp{' emo' if v['emo'] is not None else ''}" for d, v in D.items()))
    return D

# ---------------------------------------------------------------- A
def sec_A(D, rh):
    head("A. Reproduction (replay vs bot)")
    def bot(p, d, c):
        r = rh[(rh.participant == p) & (rh.test_day == d)]
        return r[c].iloc[0] if len(r) else np.nan
    rows = []
    for d, v in D.items():
        vp, em = v["vp"], v["emo"]
        r = dict(day=d, tokens=len(vp), vp_take=(vp.tp > 0).sum(), vp_pnl=payoff(vp.tp, vp.max_x, vp.final_x).sum(),
                 vik_take=bot("viktorparamonov", d, "takes"), vik_pnl=bot("viktorparamonov", d, "pnl_day"))
        r.update(emo_take=np.nan, emo_pnl=np.nan)
        if em is not None: r.update(emo_take=(em.tp.fillna(0) > 0).sum(), emo_pnl=payoff(em.tp, em.max_x, em.final_x).sum())
        r.update(emoslut_take=bot("emoslut", d, "takes"), emoslut_pnl=bot("emoslut", d, "pnl_day"),
                 ours_take=bot("dataarthur", d, "takes"), ours_pnl=bot("dataarthur", d, "pnl_day"))
        rows.append(r)
    t = pd.DataFrame(rows).set_index("day"); t.loc["TOTAL"] = t.sum(min_count=1)
    fmt(t)

# ---------------------------------------------------------------- B
def auc(y, p):
    m = np.isfinite(p)
    y, p = y[m], p[m]
    return roc_auc_score(y, p) if y.sum() >= 2 and (~y).sum() >= 1 else np.nan

def model_P(v, name):
    u, vp, e, b = v["u"], v["vp"], v["e"], v["b"]
    Pu = {k: ourP(u, False)[:, j] for j, k in enumerate(LV4)}
    vr = {k: vp[f"raw{k}"].to_numpy() for k in LV4}; vc = {k: vp[f"P{k}"].to_numpy() for k in LV4}
    pr = lambda x: pd.Series(x).rank(pct=True).to_numpy()
    if name == "U1": return Pu
    if name == "base": return None if b is None else {k: ourP(b, False)[:, j] for j, k in enumerate(LV4)}
    if name == "vp": return vr
    if name == "emo": return None if e is None else {k: e[f"P{k}"].to_numpy() for k in (3, 4, 5)}
    if name == "U1+vp": return {k: (Pu[k] + vc[k]) / 2 for k in LV4}
    if name == "U1+vp rank": return {k: (pr(Pu[k]) + pr(vc[k])) / 2 for k in LV4}
    if name == "U1+vp+emo": return None if e is None else {k: (Pu[k] + vc[k] + e[f"P{k}"].to_numpy()) / 3 for k in (3, 4, 5)}

def sec_B(D):
    head("B. Signal: per-day AUC of P(max_x >= k)")
    models = ["base", "U1", "vp", "emo", "U1+vp", "U1+vp rank", "U1+vp+emo"]
    A = {m: {} for m in models}
    for d, v in D.items():
        for m in models:
            P = model_P(v, m)
            if P is None: continue
            A[m][d] = {k: auc(v["mx"] >= k, P[k]) for k in P}
    tab = pd.DataFrame({m: pd.DataFrame(A[m]).T.mean() if A[m] else pd.Series(dtype=float) for m in models}).T
    tab["days"] = [pd.DataFrame(A[m]).T.dropna(how="all").shape[0] if A[m] else 0 for m in models]
    fmt(tab.reindex(columns=[3, 4, 5, 7, "days"]))
    print("\nMean per-day AUC gain vs U1 (levels both have), 90% day-bootstrap")
    rows = []
    for m in ["base", "vp", "emo", "U1+vp", "U1+vp rank", "U1+vp+emo"]:
        g = []
        for d in A[m]:
            diff = [A[m][d][k] - A["U1"][d][k] for k in A[m][d] if k in A["U1"].get(d, {})]
            diff = [x for x in diff if np.isfinite(x)]
            if diff: g.append(np.mean(diff))
        if not g: continue
        g = np.array(g); rng = np.random.default_rng(0)
        bs = np.array([rng.choice(g, len(g)).mean() for _ in range(2000)])
        rows.append(dict(model=m, gain=g.mean(), lo90=np.percentile(bs, 5), hi90=np.percentile(bs, 95), days_gt0=f"{(g > 0).sum()}/{len(g)}"))
    fmt(pd.DataFrame(rows).set_index("model")) if rows else print("no models")

# ---------------------------------------------------------------- C
def scores(v, m):
    """(score, tp choice, max_x, final_x) per token for model m, or None."""
    if m in ("U1", "base"):
        df = v["u"] if m == "U1" else v["b"]
        if df is None: return None
        _, ev, best = ours(df); return ev, best, v["mx"], v["fx"]
    if m == "vp":
        vp = v["vp"]; _, _, best = dec(mat(vp, "P", LVV), mat(vp, "miss", LVV), LVV, 0.1)
        return vp.ev.to_numpy(), best, v["mx"], v["fx"]
    em = v["emo"]
    if em is None or em.ev.notna().sum() == 0: return None
    ok = em.ev.notna().to_numpy()
    return em.ev.to_numpy()[ok], np.full(ok.sum(), 7), em.max_x.to_numpy()[ok], em.final_x.to_numpy()[ok]

def sec_C(D):
    head("C. Top of the ranking (each model's own score and tp choice)")
    models = ["U1", "base", "vp", "emo"]; rows = []; per = {}
    for N in (5, 10, 20):
        for m in models:
            hits, pay, n = [], [], 0
            for d, v in D.items():
                s = scores(v, m)
                if s is None: continue
                sc, tp, mx, fx = s; top = np.argsort(-sc, kind="stable")[:N]
                hits.append(mx[top] >= 3); pay.append(payoff(tp[top], mx[top], fx[top]))
                if N == 10: per.setdefault(d, {})[m] = (mx[top] >= 3).mean()
                n += 1
            if hits:
                h, p = np.concatenate(hits), np.concatenate(pay)
                rows.append(dict(N=N, model=m, days=n, tokens=len(h), hit3=h.mean(), pay_mean=p.mean(), pay_total=p.sum()))
    fmt(pd.DataFrame(rows).set_index(["N", "model"]))
    print("\nPer-day top-10 hit-3x share")
    t = pd.DataFrame(per).T.reindex(columns=["U1", "vp", "emo"])
    t["base_rate3"] = [(v["mx"] >= 3).mean() for v in D.values()]
    fmt(t)

# ---------------------------------------------------------------- D
def variants(D):
    def vm(v, lv): return mat(v["vp"], "miss", lv)
    def blend(v): return np.minimum.accumulate((ourP(v["u"], False) + mat(v["vp"], "P", LV4)) / 2, axis=1)
    V = {}  # name -> (starred, fn(v) -> (tp, mx, fx) | None)
    lab = lambda v: (v["mx"], v["fx"])
    def add(name, fn, star=False): V[name] = (star, fn)
    for sh, sn in ((True, "v10"), (False, "noshrink")):
        for ms, mn in ((None, "H"), ("vp", "vpmiss")):
            for mg in (0.2, 0.1):
                add(f"U1 {sn} {mn} m{mg}", (lambda v, sh=sh, ms=ms, mg=mg: (ours(v["u"], mg, sh, None if ms is None else vm(v, LV4))[0], *lab(v))),
                    star=(sn == "v10" and mn == "H" and mg == 0.2))
    add("vp as run", lambda v: (v["vp"].tp.to_numpy(), *lab(v)), True)
    add("vp recomp cal m0.2", lambda v: (dec(mat(v["vp"], "P", LVV), vm(v, LVV), LVV, 0.2)[0], *lab(v)))
    add("vp cal m0.1 no10", lambda v: (dec(mat(v["vp"], "P", LV4), vm(v, LV4), LV4, 0.1)[0], *lab(v)))
    for mg in (0.1, 0.2):
        add(f"vp raw m{mg}", lambda v, mg=mg: (dec(mat(v["vp"], "raw", LVV), vm(v, LVV), LVV, mg)[0], *lab(v)))
    add("emo as run", lambda v: None if v["emo"] is None else (v["emo"].tp.fillna(0).to_numpy(), v["emo"].max_x.to_numpy(), v["emo"].final_x.to_numpy()), True)
    for mn, ms in (("vpmiss", lambda v: vm(v, LV4)), ("H", lambda v: mat(v["u"], "H", LV4))):
        for mg in (0.1, 0.2):
            add(f"blend {mn} m{mg}", lambda v, ms=ms, mg=mg: (dec(blend(v), ms(v), LV4, mg)[0], *lab(v)))
    return V

def sec_D(D):
    head("D. Decision variants")
    V = variants(D)
    mism = sum(int((dec(mat(v["vp"], "P", LVV), mat(v["vp"], "miss", LVV), LVV, 0.1)[0] != v["vp"].tp.to_numpy()).sum()) for v in D.values())
    print(f"vp recompute check (calibrated, levels 3-10, margin 0.1) vs column tp: {mism} mismatching tokens")
    tot, per = [], {}
    for name, (star, fn) in V.items():
        tk = hit = n = pnl = dpos = days = 0
        for d, v in D.items():
            r = fn(v)
            if r is None: continue
            tp, mx, fx = r; take = np.nan_to_num(tp) > 0; p = payoff(tp, mx, fx).sum()
            tk += take.sum(); hit += (mx[take] >= tp[take]).sum(); pnl += p; dpos += p > 0; days += 1
            if star: per.setdefault(d, {})[f"{name}|takes"] = take.sum(); per[d][f"{name}|pnl"] = p
        if days: tot.append(dict(variant=name, days=days, takes=tk, hit_rate=hit / tk if tk else np.nan, pnl=pnl, pnl_per_take=pnl / tk if tk else np.nan, days_pos=dpos))
    print("\nPer-day (starred variants)"); t = pd.DataFrame(per).T; t.loc["TOTAL"] = t.sum(); fmt(t)
    print("\nTotals"); fmt(pd.DataFrame(tot).set_index("variant"))

# ---------------------------------------------------------------- E
def sec_E(D):
    head("E. Calibration and day level")
    rows, src = [], {k: [] for k in ("vp raw3", "vp P3", "U1 raw P3", "emo P3")}
    for d, v in D.items():
        vp, u = v["vp"], v["u"]; y = v["mx"] >= 3; pu = ourP(u, False)[:, 0]
        rows.append(dict(day=d, base_rate3=y.mean(), vp_raw3=vp.raw3.mean(), vp_P3=vp.P3.mean(), vp_ev_gt_0p1=(vp.ev > 0.1).sum(),
                         U1_P3=pu.mean(), U1_ev_gt_0p2=(ours(u, 0.2)[1] > 0.2).sum(), U1_ev_gt_0p1=(ours(u, 0.1)[1] > 0.1).sum()))
        src["vp raw3"].append((vp.raw3.to_numpy(), y)); src["vp P3"].append((vp.P3.to_numpy(), y)); src["U1 raw P3"].append((pu, y))
        if v["emo"] is not None: src["emo P3"].append((v["emo"].P3.to_numpy(), v["emo"].max_x.to_numpy() >= 3))
    fmt(pd.DataFrame(rows).set_index("day"))
    bins = [0, .1, .15, .2, .25, .3, .35, .4, .5, 1]
    for name, L in src.items():
        if not L: print(f"\n{name}: no emo files"); continue
        p, y = np.concatenate([a for a, _ in L]), np.concatenate([b for _, b in L]); m = np.isfinite(p)
        g = pd.DataFrame(dict(p=p[m], y=y[m], bin=pd.cut(p[m], bins, include_lowest=True, labels=False)))
        print(f"\nCalibration {name}"); t = g.groupby("bin").agg(count=("p", "size"), mean_pred=("p", "mean"), realised=("y", "mean"))
        t.index = [f"({bins[int(i)]}, {bins[int(i) + 1]}]" for i in t.index]; fmt(t)

# ---------------------------------------------------------------- F
def sec_F(D):
    head("F. Overlap of picks")
    rows = []
    for d, v in D.items():
        vt = set(v["vp"].mint[v["vp"].tp > 0]); mints = v["u"].mint.to_numpy()
        r = dict(day=d, vp=len(vt))
        for mg in (0.2, 0.1):
            t = set(mints[ours(v["u"], mg)[0] > 0]); r[f"U1_m{mg}"] = len(t); r[f"shared_m{mg}"] = len(t & vt)
        if v["emo"] is not None:
            et = set(v["emo"].mint[v["emo"].tp.fillna(0) > 0]); r.update(emo=len(et), emo_shared_vp=len(et & vt))
        else: r.update(emo=np.nan, emo_shared_vp=np.nan)
        rows.append(r)
    fmt(pd.DataFrame(rows).set_index("day"))

def main():
    D = load()
    if not D: print("no vp files in", OUT); return
    if all(v["emo"] is None for v in D.values()): print("no emo files")
    rh = pd.read_csv(os.path.join(ROOT, "data/ranking_history.csv"))
    for f in (lambda: sec_A(D, rh), lambda: sec_B(D), lambda: sec_C(D), lambda: sec_D(D), lambda: sec_E(D), lambda: sec_F(D)): f()

if __name__ == "__main__":
    main()
