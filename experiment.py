"""Experiment harness for the tennis win predictor. No network, does not touch predictor.py.

Run: python experiment.py            (full protocol: step-0 gate, stages 1-5, writes experiments.csv)
     python experiment.py --selftest (antisymmetry + baseline-equivalence checks on real cached data)
"""
import csv, json, math, os, sys, time
from collections import defaultdict, deque
from datetime import date

import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import predictor as P

HERE = os.path.dirname(os.path.abspath(__file__))
TODAY = date(2026, 11, 28)
CSV = os.path.join(HERE, "experiments.csv")
D_TRAIN0, D_VAL0, D_TEST0, D_BURN_END = "2024-01-01", "2025-06-01", "2025-11-28", "2024-01-01"


def say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ data (cache only)
def load_cached_events():
    events = {}
    for tour in P.TOURS:
        d = os.path.join(P.CACHE, "espn", tour)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".json"):
                with open(os.path.join(d, fn), encoding="utf-8") as f:
                    data = json.load(f)
                for ev in data.get("events", []):
                    events[(tour, ev["id"])] = (tour, ev)
    return list(events.values())


def load_all():
    P.get_json = lambda url, cache_file=None, max_age_h=None: (
        json.load(open(cache_file, encoding="utf-8")) if cache_file and os.path.exists(cache_file) else None)
    P.time.sleep = lambda s: None
    done, upcoming = P.parse_matches(load_cached_events())
    cities = {m["city"] for m in done + upcoming if m["city"] and not m["indoor"]}
    wx = P.weather_table(cities, TODAY)
    whens = [P.when_of(m) for m in done]
    wxs = [P.wx_of(m, wx) for m in done]
    rng = np.random.default_rng(7)
    sides, y = [], []
    for m in done:
        a, b = m["p"][0]["id"], m["p"][1]["id"]
        if rng.random() < 0.5:
            a, b = b, a
        sides.append((a, b))
        y.append(int(m["p"][0]["winner"] == (m["p"][0]["id"] == a)))
    return done, whens, wxs, sides, np.array(y)


# ------------------------------------------------------------------ Engine2
DEFAULT = dict(K0=250, shape=0.4, blend=0.5, mov=0.0, skip=False, extras=False)
EXTRA = ["gs20", "gs20_adj", "adjform10", "straight", "elo_bo5", "elo_wta", "elo_rust", "peak_elo", "surf_elo_reg"]
NB = len(P.Engine.FEATURES)  # 19
IDX = {n: NB + i for i, n in enumerate(EXTRA)}


class Engine2(P.Engine):
    FEATURES = P.Engine.FEATURES + EXTRA

    def __init__(self, **params):
        super().__init__()
        self.prm = {**DEFAULT, **params}
        self.gsd = defaultdict(lambda: deque(maxlen=20))  # (share-0.5, share-expected share)
        self.afd = defaultdict(lambda: deque(maxlen=10))  # actual - expected (overall Elo)
        self.stw = defaultdict(lambda: [0, 0])  # straight-set wins, matches

    def k(self, n):
        return self.prm["K0"] / (n + 5) ** self.prm["shape"]

    def features(self, m, a, b, wx, when):
        f = super().features(m, a, b, wx, when)
        if not self.prm["extras"]:
            return f
        A, B = self.pl[a], self.pl[b]
        s = m["surface"]

        def gs(pid, i):
            dq = self.gsd.get(pid, ())
            return 10 * P.shrunk(sum(x[i] for x in dq), len(dq))

        def af(pid):
            dq = self.afd.get(pid, ())
            return sum(dq) / 10

        def st(pid):
            v = self.stw.get(pid, (0, 0))
            return 5 * P.shrunk(v[0] - 0.33 * v[1], v[1])

        def rust(Pl):
            return 1.0 if not Pl.history else min((when - Pl.history[-1][0]).days, 60) / 60

        def peak(Pl):
            return max((e for _, e in Pl.elo_log), default=1500.0)

        def seff(Pl):
            return Pl.elo + (Pl.selo[s] - Pl.elo) * min(1.0, Pl.sn[s] / 15)

        e = f[0]
        return f + [gs(a, 0) - gs(b, 0), gs(a, 1) - gs(b, 1), af(a) - af(b), st(a) - st(b),
                    e * (m["best_of"] == 5), e * (m["tour"] == "wta"), e * max(rust(A), rust(B)),
                    (peak(A) - peak(B)) / 100, (seff(A) - seff(B)) / 100]

    def update(self, m, wx, when):  # copy of Engine.update + walkover skip, MOV multiplier, extra state
        w = m["p"][0] if m["p"][0]["winner"] else m["p"][1]
        l = m["p"][1] if w is m["p"][0] else m["p"][0]
        if self.prm["skip"] and (not w["sets"] or not l["sets"]):
            return  # walkover
        W, L = self.pl[w["id"]], self.pl[l["id"]]
        s = m["surface"]
        exp = 1 / (1 + 10 ** ((L.elo - W.elo) / 400))
        sexp = 1 / (1 + 10 ** ((L.selo[s] - W.selo[s]) / 400))
        bw = self.prm["blend"]
        blend = bw * exp + (1 - bw) * sexp
        gw, gl = sum(w["sets"]), sum(l["sets"])
        tot = gw + gl
        need = math.ceil(m["best_of"] / 2)
        setsw = sum(1 for x, y in zip(w["sets"], l["sets"]) if x > y)
        mult = 1.0
        if self.prm["mov"] and tot > 0 and setsw >= need:  # retirements keep 1
            mult = min(1.6, max(0.6, 1 + self.prm["mov"] * (gw / tot - 0.57)))
        kw, kl = self.k(W.n) * mult, self.k(L.n) * mult
        W.elo += kw * (1 - exp); L.elo -= kl * (1 - exp)
        ksw, ksl = self.k(W.sn[s]) * mult, self.k(L.sn[s]) * mult
        W.selo[s] += ksw * (1 - sexp); L.selo[s] -= ksl * (1 - sexp)
        for c in self.contexts(m, wx):
            W.res[c][0] += 1 - blend; W.res[c][1] += 1
            L.res[c][0] -= 1 - blend; L.res[c][1] += 1
        nsets = len(w["sets"])
        for i in range(nsets):
            if w["tb"][i] is not None or (i < len(l["tb"]) and l["tb"][i] is not None):
                won = w["sets"][i] > l["sets"][i]
                W.tb[0] += won; W.tb[1] += 1; L.tb[0] += not won; L.tb[1] += 1
        if nsets == m["best_of"]:
            W.decider[0] += 1; W.decider[1] += 1; L.decider[1] += 1
        for Pl, res in ((W, 1), (L, 0)):
            Pl.n += 1; Pl.sn[s] += 1; Pl.recent.append(res)
            Pl.history.append((when, nsets)); Pl.elo_log.append((when, Pl.elo))
        key = tuple(sorted((w["id"], l["id"])))
        i = 0 if w["id"] == key[0] else 1
        self.h2h[key][i] += 1; self.h2hs[(key, s)][i] += 1
        if self.prm["extras"]:
            if tot > 0:
                sh = gw / tot
                es = 0.5 + 0.35 * (exp - 0.5)  # win prob .9 -> ~.64 games share
                self.gsd[w["id"]].append((sh - 0.5, sh - es))
                self.gsd[l["id"]].append((0.5 - sh, es - sh))
            self.afd[w["id"]].append(1 - exp)
            self.afd[l["id"]].append(-(1 - exp))
            sw_ = 1 if (setsw >= need and setsw == len(w["sets"]) and sum(1 for x, y in zip(w["sets"], l["sets"]) if y > x) == 0) else 0
            self.stw[w["id"]][0] += sw_; self.stw[w["id"]][1] += 1
            self.stw[l["id"]][1] += 1


def walk(D, prm, base_class=None):
    done, whens, wxs, sides, _ = D
    eng = (base_class or Engine2)(**prm) if base_class is None else base_class()
    rows = []
    for m, when, w, (a, b) in zip(done, whens, wxs, sides):
        rows.append(eng.features(m, a, b, w, when))
        eng.update(m, w, when)
    return np.array(rows), eng


def cols_of(opts):
    c = list(range(NB))
    if "adjform10" in opts:
        c[2] = IDX["adjform10"]
    if "surf_elo_reg" in opts:
        c[1] = IDX["surf_elo_reg"]
    return c + [IDX[o] for o in opts if o not in ("adjform10", "surf_elo_reg")]


# ------------------------------------------------------------------ models
def _lr(C, Xtr, ytr, Xte):
    return LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def _hgb(Xtr, ytr, Xte):
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1,
                                       early_stopping=False, random_state=0)
    m.fit(np.vstack([Xtr, -Xtr]), np.concatenate([ytr, 1 - ytr]))
    return (m.predict_proba(Xte)[:, 1] + 1 - m.predict_proba(-Xte)[:, 1]) / 2


def predict(spec, Xtr, ytr, ttr, Xte, tte):
    k = spec["kind"]
    if k == "lr":
        p = _lr(spec["C"], Xtr, ytr, Xte)
    elif k == "lr_tour":
        p = np.zeros(len(Xte))
        for t in ("atp", "wta"):
            a, b = ttr == t, tte == t
            p[b] = _lr(spec["C"], Xtr[a], ytr[a], Xte[b])
    elif k == "hgb":
        p = _hgb(Xtr, ytr, Xte)
    elif k == "blend":
        pl, ph = _lr(spec["C"], Xtr, ytr, Xte), _hgb(Xtr, ytr, Xte)
        p = expit((logit(np.clip(pl, 1e-6, 1 - 1e-6)) + logit(np.clip(ph, 1e-6, 1 - 1e-6))) / 2)
    else:
        raise ValueError(k)
    if spec.get("iso"):  # isotonic fitted on 5-fold contiguous out-of-fold train predictions
        base = {**spec, "iso": False}
        folds = np.array_split(np.arange(len(Xtr)), 5)
        oof = np.zeros(len(Xtr))
        for f in folds:
            msk = np.ones(len(Xtr), bool); msk[f] = False
            oof[f] = predict(base, Xtr[msk], ytr[msk], ttr[msk], Xtr[f], ttr[f])
        p = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip").fit(oof, ytr).predict(p)
    return p


# ------------------------------------------------------------------ metrics
def metrics(p, y, tour, x0):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll_i = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    corr = (p > 0.5) == y
    conf = np.maximum(p, 1 - p)
    r = dict(n=len(y), acc=corr.mean(), brier=((p - y) ** 2).mean(), ll=ll_i.mean(),
             elo_acc=((1 / (1 + 10 ** (-x0 / 4)) > 0.5) == y).mean())
    s = (conf >= 0.5) & (conf < 0.6)
    r.update(b50_share=s.mean(), b50_acc=corr[s].mean() if s.any() else float("nan"),
             b50_conf=conf[s].mean() if s.any() else float("nan"))
    h = conf >= 0.8
    r.update(b80_share=h.mean(), b80_hit=corr[h].mean() if h.any() else float("nan"))
    bins = np.minimum((p * 10).astype(int), 9)
    gaps, gaps30 = [], []
    for b in range(10):
        s = bins == b
        if s.any():
            g = abs(p[s].mean() - y[s].mean())
            gaps.append(g)
            if s.sum() >= 30:
                gaps30.append(g)
    r.update(rel_gap=max(gaps30) if gaps30 else float("nan"), rel_gap_any=max(gaps))
    for t in ("atp", "wta"):
        s = tour == t
        r[t + "_n"], r[t + "_acc"], r[t + "_ll"] = int(s.sum()), corr[s].mean(), ll_i[s].mean()
    r["_ll_i"], r["_corr"] = ll_i, corr.astype(float)
    return r


def boot(new, base, n_boot=2000, seed=123):
    n = len(new["_ll_i"])
    rng = np.random.default_rng(seed)
    dl, da = [], []
    for _ in range(n_boot // 200):
        idx = rng.integers(0, n, (200, n))
        dl.append((base["_ll_i"][idx] - new["_ll_i"][idx]).mean(1))  # positive = new better
        da.append((new["_corr"][idx] - base["_corr"][idx]).mean(1))
    dl, da = np.concatenate(dl), np.concatenate(da)
    return dict(d_ll=float((base["_ll_i"] - new["_ll_i"]).mean()), d_ll_lo=float(np.percentile(dl, 2.5)),
                d_ll_hi=float(np.percentile(dl, 97.5)), d_acc=float((new["_corr"] - base["_corr"]).mean()),
                d_acc_lo=float(np.percentile(da, 2.5)), d_acc_hi=float(np.percentile(da, 97.5)))


COLS = ["run", "stage", "split", "params", "model", "n", "acc", "brier", "ll", "elo_acc", "b50_share", "b50_acc",
        "b50_conf", "b80_share", "b80_hit", "rel_gap", "rel_gap_any", "atp_n", "atp_acc", "atp_ll", "wta_n",
        "wta_acc", "wta_ll", "d_ll", "d_ll_lo", "d_ll_hi", "d_acc", "d_acc_lo", "d_acc_hi"]
_run = [0]


def log_run(stage, split, params, model, r, bt=None):
    _run[0] += 1
    row = {"run": _run[0], "stage": stage, "split": split, "params": json.dumps(params, sort_keys=True),
           "model": json.dumps(model, sort_keys=True), **{k: v for k, v in r.items() if not k.startswith("_")}, **(bt or {})}
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items() if k in COLS})


# ------------------------------------------------------------------ selftest
def selftest():
    D = load_all()
    done, whens, wxs, sides, _ = D
    N = 3000
    eng = Engine2(extras=True, mov=2, skip=True)
    base = P.Engine()
    for i in range(N):
        m, when, w, (a, b) = done[i], whens[i], wxs[i], sides[i]
        if i % 25 == 0 and i > 100:
            f1, f2 = np.array(eng.features(m, a, b, w, when)), np.array(eng.features(m, b, a, w, when))
            assert len(f1) == len(Engine2.FEATURES) == 28
            bad = [Engine2.FEATURES[j] for j in np.flatnonzero(np.abs(f1 + f2) > 1e-9)]
            assert not bad, f"not antisymmetric: {bad}"
        eng.update(m, w, when)
    # default Engine2 (no extras/skip/mov) must equal predictor.Engine exactly
    e2 = Engine2()
    for i in range(N):
        m, when, w, (a, b) = done[i], whens[i], wxs[i], sides[i]
        assert e2.features(m, a, b, w, when) == base.features(m, a, b, w, when), f"diverged at {i}"
        e2.update(m, w, when); base.update(m, w, when)
    say("experiment selftest ok")


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    D = load_all()
    done, whens, wxs, sides, y = D
    dates = np.array([m["date"][:10] for m in done])
    tour = np.array([m["tour"] for m in done])
    say(f"loaded {len(done)} matches in {time.time()-t0:.0f}s")
    live_cut = (TODAY.replace(year=2025, month=11, day=28)).isoformat()  # today - 365d
    assert live_cut == (date(2026, 11, 28) - __import__("datetime").timedelta(days=365)).isoformat()
    burn_ok = dates >= D_BURN_END
    live_tr, live_te = burn_ok & (dates < live_cut), dates >= live_cut
    tr = burn_ok & (dates < D_VAL0)
    va = (dates >= D_VAL0) & (dates < D_TEST0)
    te = dates >= D_TEST0
    trva = burn_ok & (dates < D_TEST0)
    assert (trva == live_tr).all() and (te == live_te).all()

    # ---------- step 0: reproduce the live baseline (predictor.Engine, live loop, live split)
    t = time.time()
    Xb, _eng = walk(D, {}, base_class=P.Engine)
    say(f"baseline walk {time.time()-t:.0f}s")
    spec_lr1 = {"kind": "lr", "C": 1.0}
    p0 = predict(spec_lr1, Xb[live_tr], y[live_tr], tour[live_tr], Xb[live_te], tour[live_te])
    b_test = metrics(p0, y[live_te], tour[live_te], Xb[live_te, 0])
    say(f"STEP0 gate: n={b_test['n']} acc={b_test['acc']*100:.2f}% brier={b_test['brier']:.4f} ll={b_test['ll']:.4f} "
        f"elo_only={b_test['elo_acc']*100:.2f}% b80_share={b_test['b80_share']*100:.1f}% b80_hit={b_test['b80_hit']*100:.1f}%")
    ok = b_test["n"] == 10088 and round(b_test["acc"] * 100, 1) == 65.4 and round(b_test["brier"], 4) == 0.2138
    say("STEP0 PASS" if ok else "STEP0 FAIL")
    if not ok:
        sys.exit(2)
    log_run("0-baseline", "test", {"engine": "predictor.Engine"}, spec_lr1, b_test)
    ntest = [1]
    # baseline on validation (train -> val)
    pbv = predict(spec_lr1, Xb[tr], y[tr], tour[tr], Xb[va], tour[va])
    b_val = metrics(pbv, y[va], tour[va], Xb[va, 0])
    log_run("0-baseline", "val", {"engine": "predictor.Engine"}, spec_lr1, b_val, boot(b_val, b_val))
    say(f"baseline val: n={b_val['n']} ll={b_val['ll']:.4f} acc={b_val['acc']*100:.2f}%")

    def val_eval(stage, prm, X, cols, spec):
        p = predict(spec, X[tr][:, cols], y[tr], tour[tr], X[va][:, cols], tour[va])
        r = metrics(p, y[va], tour[va], X[va, 0])
        log_run(stage, "val", prm, {**spec, "cols": cols}, r, boot(r, b_val))
        return r

    def test_eval(stage, prm, X, cols, spec):
        assert ntest[0] < 6, "test budget"
        ntest[0] += 1
        p = predict(spec, X[trva][:, cols], y[trva], tour[trva], X[te][:, cols], tour[te])
        r = metrics(p, y[te], tour[te], X[te, 0])
        bt = boot(r, b_test)
        log_run(stage, "test", prm, {**spec, "cols": cols}, r, bt)
        return r, bt

    stages = []  # (name, params, X, cols, spec, val metrics)
    cols19 = list(range(NB))

    # ---------- stage 1: Elo tuning (walkovers skipped)
    say("STAGE 1: Elo grid")
    r = val_eval("1-skip-only", {**DEFAULT, "skip": True}, walk(D, {**DEFAULT, "skip": True})[0], cols19, spec_lr1)
    say(f"  default Elo, skip walkovers: val ll {r['ll']:.4f} (live Elo val ll {b_val['ll']:.4f})")
    best = None
    for K0 in (150, 200, 250, 300):
        for shape in (0.3, 0.4, 0.5):
            for bl in (0.3, 0.5, 0.7):
                prm = {**DEFAULT, "K0": K0, "shape": shape, "blend": bl, "skip": True}
                X, _ = walk(D, prm)
                r = val_eval("1-elo-grid", prm, X, cols19, spec_lr1)
                say(f"  K0={K0} shape={shape} blend={bl}: val ll {r['ll']:.4f} acc {r['acc']*100:.2f}%")
                if best is None or r["ll"] < best[0]["ll"]:
                    best = (r, prm, X)
    r1, prm1, X1 = best
    say(f"  best stage1: {prm1} val ll {r1['ll']:.4f}")
    cur = dict(name="1-elo", prm=prm1, X=X1, cols=cols19, spec=spec_lr1, r=r1)
    stages.append(cur)

    # ---------- stage 2: margin of victory
    say("STAGE 2: MOV Elo")
    best2 = cur
    for a in (2, 4):
        prm = {**prm1, "mov": float(a)}
        X, _ = walk(D, prm)
        r = val_eval("2-mov", prm, X, cols19, spec_lr1)
        say(f"  mov a={a}: val ll {r['ll']:.4f} acc {r['acc']*100:.2f}%")
        if r["ll"] < best2["r"]["ll"]:
            best2 = dict(name="2-mov", prm=prm, X=X, cols=cols19, spec=spec_lr1, r=r)
    cur = best2
    if cur["name"] == "2-mov":
        stages.append(cur)
    say(f"  stage2 winner mov={cur['prm']['mov']}")

    # ---------- stage 3: new features (one walk with all extras, greedy forward selection)
    say("STAGE 3: new features")
    prm3 = {**cur["prm"], "extras": True}
    Xf, _ = walk(D, prm3)
    assert np.allclose(Xf[:, :NB], cur["X"]), "extras walk changed base columns"
    opts = []
    curr = cur["r"]
    for o in ("gs20", "gs20_adj", "adjform10", "straight", "elo_bo5", "elo_wta", "elo_rust"):
        r = val_eval("3-feature", prm3, Xf, cols_of(opts + [o]), spec_lr1)
        keep = r["ll"] < curr["ll"]
        say(f"  +{o}: val ll {r['ll']:.4f} vs {curr['ll']:.4f} -> {'KEEP' if keep else 'drop'}")
        if keep:
            opts.append(o); curr = r
    s3 = dict(name="3-features", prm=prm3, X=Xf, cols=cols_of(opts), spec=spec_lr1, r=curr, opts=list(opts))
    if opts:
        stages.append(s3)
    cur = s3 if opts else dict(cur, prm=prm3, X=Xf, cols=cols_of([]), opts=[])

    # ---------- stage 4: peak Elo, surface Elo regression
    say("STAGE 4: peak Elo / surface regression")
    n4 = list(cur["opts"])
    for o in ("peak_elo", "surf_elo_reg"):
        r = val_eval("4-feature", prm3, Xf, cols_of(n4 + [o]), spec_lr1)
        keep = r["ll"] < curr["ll"]
        say(f"  +{o}: val ll {r['ll']:.4f} vs {curr['ll']:.4f} -> {'KEEP' if keep else 'drop'}")
        if keep:
            n4.append(o); curr = r
    if n4 != cur["opts"]:
        cur = dict(name="4-extra", prm=prm3, X=Xf, cols=cols_of(n4), spec=spec_lr1, r=curr, opts=n4)
        stages.append(cur)

    # ---------- stage 5: model class
    say("STAGE 5: models")
    Xc, cols5 = cur["X"], cur["cols"]
    best_lr = None
    for C in (0.03, 0.1, 0.3, 1.0):
        sp = {"kind": "lr", "C": C}
        r = val_eval("5-model", cur["prm"], Xc, cols5, sp)
        say(f"  lr C={C}: val ll {r['ll']:.4f} acc {r['acc']*100:.2f}%")
        if best_lr is None or r["ll"] < best_lr[1]["ll"] - 1e-12 or (C == 1.0 and r["ll"] <= best_lr[1]["ll"]):
            best_lr = (sp, r)
    win = (best_lr[0], best_lr[1])
    cand = {"kind": "lr_tour", "C": best_lr[0]["C"]}
    r = val_eval("5-model", cur["prm"], Xc, cols5, cand)
    say(f"  per-tour lr: val ll {r['ll']:.4f}")
    if r["ll"] < win[1]["ll"]:
        win = (cand, r)
    hg = val_eval("5-model", cur["prm"], Xc, cols5, {"kind": "hgb"})
    say(f"  hgb: val ll {hg['ll']:.4f}")
    bl = val_eval("5-model", cur["prm"], Xc, cols5, {"kind": "blend", "C": best_lr[0]["C"]})
    say(f"  lr+hgb logit blend: val ll {bl['ll']:.4f}")
    for sp, rr in (({"kind": "hgb"}, hg), ({"kind": "blend", "C": best_lr[0]["C"]}, bl)):
        if rr["ll"] <= best_lr[1]["ll"] - 0.002 and rr["ll"] < win[1]["ll"]:
            win = (sp, rr)
    say(f"  stage5 pick: {win[0]} val ll {win[1]['ll']:.4f} rel_gap {win[1]['rel_gap']*100:.2f}pp")
    if win[1]["rel_gap"] > 0.02:
        sp = {**win[0], "iso": True}
        r = val_eval("5-model", cur["prm"], Xc, cols5, sp)
        say(f"  isotonic: val ll {r['ll']:.4f} gap {r['rel_gap']*100:.2f}pp")
        if r["ll"] < win[1]["ll"]:
            win = (sp, r)
    if win[0] != spec_lr1 or True:
        stages.append(dict(name="5-model", prm=cur["prm"], X=Xc, cols=cols5, spec=win[0], r=win[1], opts=cur.get("opts", [])))

    # ---------- test: one evaluation per distinct stage winner (budget: baseline + 5)
    say("TEST (refit on train+val, scored once per stage winner)")
    results = []
    for s in stages:
        rt, bt = test_eval(s["name"], s["prm"], s["X"], s["cols"], s["spec"])
        results.append((s, rt, bt))
        say(f"  {s['name']}: val ll {s['r']['ll']:.4f} acc {s['r']['acc']*100:.2f} | test n={rt['n']} acc {rt['acc']*100:.2f} "
            f"brier {rt['brier']:.4f} ll {rt['ll']:.4f} elo {rt['elo_acc']*100:.2f} | b50 {rt['b50_share']*100:.1f}%/"
            f"{rt['b50_acc']*100:.1f}%/conf {rt['b50_conf']*100:.1f}% | b80 {rt['b80_share']*100:.1f}%/{rt['b80_hit']*100:.1f}% "
            f"| gap {rt['rel_gap']*100:.2f}pp (any {rt['rel_gap_any']*100:.2f}) | ATP ll {rt['atp_ll']:.4f} WTA ll {rt['wta_ll']:.4f}")
        say(f"     d_ll {bt['d_ll']:+.4f} [{bt['d_ll_lo']:+.4f},{bt['d_ll_hi']:+.4f}]  d_acc {bt['d_acc']*100:+.2f}pp "
            f"[{bt['d_acc_lo']*100:+.2f},{bt['d_acc_hi']*100:+.2f}]")
    s, rt, bt = results[-1]
    say("FINAL", json.dumps({"params": s["prm"], "opts": s.get("opts"), "cols": s["cols"], "model": s["spec"]}))
    bb = b_test
    say("SHIP RULE vs baseline (test):")
    checks = {
        "ll gain>=0.003 and CI excludes 0": bt["d_ll"] >= 0.003 and bt["d_ll_lo"] > 0,
        "acc +>=0.5pp": bt["d_acc"] >= 0.005,
        "rel gap <=3pp": rt["rel_gap"] <= 0.03,
        "80+ hit>=84% and share not lower": rt["b80_hit"] >= 0.84 and rt["b80_share"] >= bb["b80_share"],
        "neither tour worse ll": rt["atp_ll"] <= bb["atp_ll"] and rt["wta_ll"] <= bb["wta_ll"],
    }
    for k, v in checks.items():
        say(f"  {'PASS' if v else 'FAIL'}: {k}")
    say(f"  baseline test: acc {bb['acc']*100:.2f} ll {bb['ll']:.4f} b50 {bb['b50_share']*100:.1f}%/{bb['b50_acc']*100:.1f}%/"
        f"{bb['b50_conf']*100:.1f}% b80 {bb['b80_share']*100:.1f}%/{bb['b80_hit']*100:.1f}% gap {bb['rel_gap']*100:.2f} "
        f"ATP ll {bb['atp_ll']:.4f} WTA ll {bb['wta_ll']:.4f}")
    say(f"test evaluations used: {ntest[0]} ; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
