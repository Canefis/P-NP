#!/usr/bin/env python3
"""Final hybrid pipeline: spectral / polarity start  ->  micro-M1  ->  chain reconnection (greedy or GNN-guided).

Stages (every stage only applies moves with exact dQ < 0 or a ground-state-preserving start, so the
soundness of the final answer never depends on the heuristics):

  1. start      random | spectral (q lowest eigenvectors of L by Lanczos, mixture sign) | polw (O(m) polarity)
  2. M1         micro cluster surgery (CMAX_MICRO), `reconnection_solver.run_m1`
  3. chains     `chain_LN` (greedy), `nc_first` (GNN bias on the first check), `nc_guided` (GNN bias at every step)

Configurations (names as in RESULTS.md §15):
  spec_LN       spectral start (q = 4, tau = 4) + M1 + chain_LN
  polw_LN       polw start + M1 + chain_LN
  spec_ncfirst  spectral start + M1 + nc_first
  spec_ncguided spectral start + M1 + nc_guided
Controls on the same instances / the same random starts: m1, chain_LN, nc_guided (random start, no spectral part).

`work` is the honest per-start cost (1 MAC = 1 unit) of §10-14 and **includes the one-off Lanczos cost** divided by R.

  python3 experiments/hybrid_vortex_solver.py run --Ns 20,30 --it0 0 --it1 60 --out hy
  python3 experiments/hybrid_vortex_solver.py agg --out hy --Ns 20,30,50,70,100
  python3 experiments/hybrid_vortex_solver.py fit --src 20:hy,30:hy,...
  python3 experiments/hybrid_vortex_solver.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_reconnection import CMAX_MICRO, Inst  # noqa: E402
from euler_vortex import round_state  # noqa: E402
from fractal_vortex import _fit_window, make_formula  # noqa: E402
from neural_chain import gnn_macs, load_weights, run_nchain  # noqa: E402
from reconnection_solver import OUT, run_m1  # noqa: E402

SEED = 4000
ALPHA = 4.26
R_DEFAULT = 100
LAM = 2.0

CONFIGS = {
    "spec_LN": dict(start="spectral", policy="chain_LN"),
    "polw_LN": dict(start="polw", policy="chain_LN"),
    "spec_ncfirst": dict(start="spectral", policy="nc_first"),
    "spec_ncguided": dict(start="spectral", policy="nc_guided"),
}
CONTROLS = {
    "chain_LN": dict(start="random", policy="chain_LN"),
    "nc_guided": dict(start="random", policy="nc_guided"),
}
ALL = {**CONTROLS, **CONFIGS}


def q_of(S, F):
    return (S * F).sum(1)


# --------------------------------------------------------------------------
# stage 1: starting states
# --------------------------------------------------------------------------


def lanczos_lowest(inst, q, rng):
    """q lowest eigenpairs of the sparse link matrix; returns (lam, V, macs). Sign: largest component > 0."""
    Ls = sp.csr_matrix(inst.L)
    calls = [0]

    def mv(v):
        calls[0] += 1
        return Ls @ v

    op = LinearOperator(Ls.shape, matvec=mv, dtype=float)
    lam, V = eigsh(op, k=q, which="SA", tol=1e-8, v0=rng.standard_normal(inst.K))
    o = np.argsort(lam)
    lam, V = lam[o], V[:, o]
    V = V * np.where(V[np.argmax(np.abs(V), axis=0), np.arange(q)] < 0, -1.0, 1.0)
    ncv = min(inst.K, max(2 * q + 1, 20))
    macs = calls[0] * (Ls.nnz + ncv * inst.K)
    return lam, V, float(macs)


def spectral_start(inst, R, rng, q=4, tau=4.0):
    """Mixture of the q lowest eigenvectors (weights exp(-(lam - lam_min)/tau)); sign -> +-1 start.
    Returns (S, per-start MACs, one-off MACs)."""
    lam, V, oneoff = lanczos_lowest(inst, q, rng)
    wts = np.exp(-(lam - lam.min()) / tau)
    G = rng.standard_normal((R, q)) * wts[None]
    Vs = G @ V.T
    return np.where(Vs >= 0, 1.0, -1.0), float(q * inst.K), oneoff


def polw_start(inst, R, rng, beta=2.0, y0=1000.0):
    """O(m) heuristic: majority polarity + logistic noise for the variables; every ancilla best-responds to the
    fixed vector (reference ring y0, variables = polarity) -> identical across starts."""
    pol = np.zeros(inst.n)
    np.add.at(pol, (inst.var - 1).ravel(), inst.sg.ravel())
    u = rng.random((R, inst.n))
    noise = np.log(u / (1 - u)) / max(beta, 1e-9)
    S = round_state(pol[None, :] + noise, inst, np.ones((R, inst.n)))
    y = np.zeros(inst.K)
    y[0] = y0
    y[1 : 1 + inst.n] = pol
    h = inst.L[inst.anc] @ y
    S[:, inst.anc] = np.where(h > 0, -1.0, 1.0)[None, :]
    return S, float(3 * inst.m), 0.0


# --------------------------------------------------------------------------
# stages 2-3
# --------------------------------------------------------------------------


def run_pipeline(S, inst, policy, W, rng_m1, rng_chain, lam=LAM):
    """In-place M1 + chain stage.  Returns (Q, MACs of the M1/chain stage, GNN MACs) as totals over the batch."""
    F = S @ inst.L
    cnt = [float(len(S) * inst.nnz)]
    run_m1(S, F, inst.L, rng_m1, cmax=CMAX_MICRO, counter=cnt)
    sc, gc = [0.0], [0.0]
    run_nchain(S, F, inst, rng_chain, policy, W, cnt, sc, gc, lam=lam if "nc_" in policy else None)
    return q_of(S, F), cnt[0], gc[0]


def decode(S_row, inst):
    """Assignment of a ground state: x_v = s_v * s_0 (gauge), literal true iff sg * x = +1."""
    return S_row[1 : 1 + inst.n] * S_row[0]


def satisfies(S_row, inst):
    x = decode(S_row, inst)
    lit = inst.sg * x[inst.var - 1]
    return bool((lit.max(axis=1) > 0).all())


def bench_instance(N, it, R, configs, W, lam=LAM, check=True):
    f, rng_inst = make_formula("uniform", SEED, N, it, ALPHA)
    inst = Inst(f)
    inst.nnz = float((inst.L != 0).sum())
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    ground = inst.ground
    rec = {}
    t0 = time.time()
    S1 = S0.copy()
    F1 = S1 @ inst.L
    cnt1 = [0.0]
    run_m1(S1, F1, inst.L, np.random.default_rng([SEED, N, it, 1]), cmax=CMAX_MICRO, counter=cnt1)
    rec["m1"] = dict(p=float((q_of(S1, F1) == ground).mean()), work=cnt1[0] / R, t=time.time() - t0)
    for name in configs:
        cfg = ALL[name]
        t0 = time.time()
        if cfg["start"] == "random":
            S, c_start, oneoff = S0.copy(), 0.0, 0.0
            rng_m1 = np.random.default_rng([SEED, N, it, 1])
        else:
            rng_e = np.random.default_rng([SEED, N, it, 7])
            S, c_start, oneoff = (spectral_start(inst, R, rng_e) if cfg["start"] == "spectral" else polw_start(inst, R, rng_e))
            rng_m1 = np.random.default_rng([SEED, N, it, 8])
        Q, c_stage, c_gnn = run_pipeline(S, inst, cfg["policy"], W, rng_m1, np.random.default_rng([SEED, N, it, 2]), lam)
        ok = Q == ground
        if check:
            assert np.all(Q >= ground - 1e-9)
            assert all(satisfies(S[r], inst) for r in np.nonzero(ok)[0])
        work = (c_stage + c_gnn) / R + c_start + oneoff / R
        rec[name] = dict(p=float(ok.mean()), work=work, w_start=c_start + oneoff / R, w_stage=c_stage / R, w_gnn=c_gnn / R,
                         oneoff=oneoff, t=time.time() - t0)
    return rec


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def cmd_run(args):
    W = load_weights()
    configs = [c for c in args.configs.split(",") if c]
    os.makedirs(OUT, exist_ok=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"hybrid_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        t0 = time.time()
        for it in range(args.it0, args.it1):
            recs.append(bench_instance(N, it, args.R, configs, W, lam=args.lam))
            with open(path, "w") as fh:
                json.dump(dict(N=N, R=args.R, it0=args.it0, lam=args.lam, configs=configs, recs=recs), fh)
            if it == args.it0 or (it + 1) % 5 == 0:
                print(N, it, f"{time.time() - t0:.0f}s", {k: round(v["p"], 3) for k, v in recs[-1].items()}, flush=True)


def load_records(prefix, N):
    recs = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"hybrid_{prefix}_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                recs += json.load(fh)["recs"]
    return recs


def restart_p(Pb, Wb, W):
    """P of restarting a baseline (per-start success Pb, per-start work Wb) up to work W; k = max(1, W / Wb)."""
    k = np.maximum(1.0, W / Wb)
    return 1 - (1 - Pb) ** k


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_records(args.out, N)
        if not recs:
            continue
        row = dict(N=N, inst=len(recs))
        P = {k: np.array([r[k]["p"] for r in recs]) for k in recs[0]}
        Wk = {k: np.array([r[k]["work"] for r in recs]) for k in recs[0]}
        for k in recs[0]:
            d = dict(p=float(P[k].mean()), p_sem=float(P[k].std() / np.sqrt(len(recs))), work=float(Wk[k].mean()),
                     work_per_success=float(Wk[k].mean() / max(P[k].mean(), 1e-12)),
                     frac_solved=float((P[k] > 0).mean()), median_p=float(np.median(P[k])))
            if k in CONFIGS:
                for base in ("chain_LN", "nc_guided", "spec_LN"):
                    if base in P and base != k:
                        pr = restart_p(P[base], Wk[base], Wk[k])
                        diff = P[k] - pr
                        d[f"gain_vs_{base}"] = float(diff.mean())
                        d[f"gain_vs_{base}_sem"] = float(diff.std() / np.sqrt(len(recs)))
                        d[f"p_restart_{base}"] = float(pr.mean())
                d["oneoff"] = float(np.mean([r[k]["oneoff"] for r in recs]))
                d["w_gnn_share"] = float(np.mean([r[k]["w_gnn"] for r in recs]) / d["work"])
            row[k] = d
        if "chain_LN" in P and "nc_guided" in P and "spec_ncguided" in P and "spec_LN" in P:
            rng = np.random.default_rng(3)
            n = len(recs)

            def mult(idx):
                pl, ps, pn, pb = (P["chain_LN"][idx].mean(), P["spec_LN"][idx].mean(), P["nc_guided"][idx].mean(),
                                  P["spec_ncguided"][idx].mean())
                wl, ws, wn, wb = (Wk["chain_LN"][idx].mean(), Wk["spec_LN"][idx].mean(), Wk["nc_guided"][idx].mean(),
                                  Wk["spec_ncguided"][idx].mean())
                cl, cs, cn, cb = wl / pl, ws / ps, wn / pn, wb / pb
                return dict(P=(pb / pl) / ((ps / pl) * (pn / pl)), cost=(cl / cb) / ((cl / cs) * (cl / cn)),
                            g_spec=ps / pl, g_nc=pn / pl, g_both=pb / pl, c_spec=cl / cs, c_nc=cl / cn, c_both=cl / cb)

            try:
                est = mult(np.arange(n))
                bs = [mult(rng.integers(0, n, n)) for _ in range(300)]
                row["mult"] = {k: dict(v=float(v), lo=float(np.nanpercentile([b[k] for b in bs], 16)),
                                       hi=float(np.nanpercentile([b[k] for b in bs], 84))) for k, v in est.items()}
            except Exception as e:  # zero successes somewhere
                row["mult"] = dict(error=str(e))
        rows.append(row)
        print(N, len(recs), {k: (round(v["p"], 4), "%.2e" % v["work"], "%.2e" % v["work_per_success"],
                                  round(v.get("gain_vs_chain_LN", 0), 4)) for k, v in row.items() if isinstance(v, dict) and "p" in v})
        if "mult" in row:
            print("   mult", {k: (round(v["v"], 2), round(v["lo"], 2), round(v["hi"], 2)) for k, v in row["mult"].items()
                              if isinstance(v, dict)})
    with open(os.path.join(OUT, f"hybrid_{args.out}_agg.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def cmd_fit(args):
    src = dict((int(a), b) for a, b in (x.split(":") for x in args.src.split(",")))
    data = {N: load_records(pref, N) for N, pref in src.items()}
    Ns = sorted(data)
    methods = [k for k in data[Ns[-1]][0] if all(k in data[N][0] for N in Ns)]
    rng = np.random.default_rng(1)
    out = {}
    for meth in methods:
        out[meth] = {}
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in Ns if lo <= N <= hi]
            if len(sel) < 3:
                continue

            def est(idx):
                Pm = np.array([np.mean([data[N][i][meth]["p"] for i in idx[N]]) for N in sel])
                wts = np.array([max(Pm[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), Pm, wts)

            xi, g, _, _ = est({N: np.arange(len(data[N])) for N in sel})
            bs = np.array([est({N: rng.integers(0, len(data[N]), len(data[N])) for N in sel})[:2] for _ in range(300)])
            bx = np.minimum(bs[:, 0], 1e3)
            out[meth][f"{lo}-{hi}"] = dict(xi=float(xi), xi_lo=float(np.percentile(bx, 16)), xi_hi=float(np.percentile(bx, 84)),
                                         gamma=float(g))
        Pm = {N: float(np.mean([r[meth]["p"] for r in data[N]])) for N in Ns}
        Wm = {N: float(np.mean([r[meth]["work"] for r in data[N]])) for N in Ns}
        out[meth]["P"] = Pm
        out[meth]["work_per_success"] = {N: Wm[N] / max(Pm[N], 1e-12) for N in Ns}
        out[meth]["local"] = {f"{a}-{b}": (b - a) / np.log(Pm[a] / Pm[b]) for a, b in zip(Ns[:-1], Ns[1:])
                              if Pm[a] > 0 and Pm[b] > 0 and Pm[a] != Pm[b]}
        # cost-growth rate: slope of ln(work / P) in N over the window
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in Ns if lo <= N <= hi and Pm[N] > 0]
            if len(sel) >= 3:
                out[meth][f"cost_slope_{lo}-{hi}"] = float(np.polyfit(sel, [np.log(out[meth]["work_per_success"][N]) for N in sel], 1)[0])
    with open(os.path.join(OUT, f"hybrid_{args.tag}_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for meth, d in out.items():
        print(meth)
        for k, v in d.items():
            print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)


def cmd_selftest(args):
    W = load_weights()
    rec = bench_instance(20, 0, 20, list(ALL), W)
    assert all(0.0 <= v["p"] <= 1.0 for v in rec.values())
    inst = Inst(make_formula("uniform", SEED, 20, 0, ALPHA)[0])
    lam, V, macs = lanczos_lowest(inst, 4, np.random.default_rng(0))
    w, U = np.linalg.eigh(inst.L)
    assert np.allclose(lam, w[:4], atol=1e-6) and np.linalg.svd(V.T @ U[:, :4], compute_uv=False).min() > 1 - 1e-9
    print("selftest OK", {k: round(v["p"], 2) for k, v in rec.items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--Ns", default="20,30")
    r.add_argument("--it0", type=int, default=0)
    r.add_argument("--it1", type=int, default=60)
    r.add_argument("--R", type=int, default=R_DEFAULT)
    r.add_argument("--lam", type=float, default=LAM)
    r.add_argument("--configs", default="chain_LN,nc_guided,spec_LN,polw_LN,spec_ncfirst,spec_ncguided")
    r.add_argument("--out", default="hy")
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("agg")
    a.add_argument("--Ns", default="20,30,50,70,100")
    a.add_argument("--out", default="hy")
    a.set_defaults(fn=cmd_agg)
    f = sub.add_parser("fit")
    f.add_argument("--src", default="20:hy,30:hy,50:hy,70:hy,100:hy")
    f.add_argument("--windows", default="30-100,50-100")
    f.add_argument("--tag", default="hy")
    f.set_defaults(fn=cmd_fit)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
