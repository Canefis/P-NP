#!/usr/bin/env python3
"""Fractal (self-similar) decomposition of the vortex-link graph, boundary dimension, M1_Fractal and
scaling to N = 100 (SAT instances generated with a CDCL solver).

Sub-commands:
  calib      clause-type statistics of typical solutions of uniform satisfiable formulas (N = 18)
  run        benchmark; families: uniform (CDCL-filtered, = RESULTS.md 10/12 instances for N <= 50),
             pl_std | pl_bal | pl_mid | planted (planted 3-SAT); per-instance records -> results/fractal_<out>_N*.json
  agg        merge per-instance files, means, equal-work restarts
  fit        ln P = a - N/xi and ln P = c - gamma ln N over windows, local xi, work/P (bootstrap over instances)
  geom       geometry vs difficulty (Spearman + permutation test) from the per-instance records
  geomstats  geometry statistics (Rent exponent, d_f, cut ratio, mean distance) with a random-module null model
  selftest

Cost unit `work` = elementary candidate evaluations (see chain_reconnection.py); network inference is added in
MACs (1 MAC = 1 unit), reported separately as `work_gnn`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_reconnection import CMAX_MICRO, Inst, apply_chain, chain_search  # noqa: E402
from neural_chain import (  # noqa: E402
    FC, FV, HID, LAYERS, all_solutions, dq1, features, forward_np, load_weights,
)
from reconnection_solver import OUT, fit_model, random_sat_formula, residual, run_m1  # noqa: E402
from vortex_sat import Formula  # noqa: E402

# --------------------------------------------------------------------------
# planted formulas
# --------------------------------------------------------------------------

DEFAULT_P = (0.25, 0.5, 0.25)  # overwritten by results/fractal_calib.json when present


def planted_formula(n, alpha, rng, p=None):
    """Planted 3-SAT: a hidden assignment x*, every clause has t true literals with probability p[t-1]."""
    p = np.array(p if p is not None else load_p(), dtype=float)
    m = int(round(alpha * n))
    x = rng.choice([-1, 1], size=n)
    cl = []
    for _ in range(m):
        vs = rng.choice(n, size=3, replace=False)
        t = int(rng.choice([1, 2, 3], p=p / p.sum()))
        tm = np.zeros(3, dtype=bool)
        tm[rng.choice(3, size=t, replace=False)] = True
        cl.append(tuple((int(v), int(x[v]) if k else -int(x[v])) for v, k in zip(vs, tm)))
    return Formula(n, cl)


PLANTED_FAMILIES = {"pl_std": (3 / 7, 3 / 7, 1 / 7), "pl_bal": (0.5, 0.5, 0.0), "pl_mid": (0.25, 0.5, 0.25)}


def load_p():
    path = os.path.join(OUT, "fractal_calib.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)["p"]
    return DEFAULT_P


def clause_type_counts(f, sols):
    var = np.array([[v for v, _ in cl] for cl in f.clauses])
    sg = np.array([[s for _, s in cl] for cl in f.clauses])
    cnt = np.zeros(4)
    for x in sols:
        t = ((sg * x[var]) == 1).sum(1)
        cnt += np.bincount(t, minlength=4)
    return cnt


def cmd_calib(args):
    n = args.n
    pooled = np.zeros(4)
    nsol = []
    for it in range(args.inst):
        rng = np.random.default_rng([9100, n, it])
        f = random_sat_formula(n, 4.26, rng)
        sols = all_solutions(f)
        nsol.append(len(sols))
        pooled += clause_type_counts(f, sols)
    p = pooled[1:] / pooled[1:].sum()
    out = dict(n=n, inst=args.inst, p=p.tolist(), mean_solutions=float(np.mean(nsol)),
               true_literal_fraction=float((p * np.array([1, 2, 3])).sum() / 3))
    print(json.dumps(out))
    with open(os.path.join(OUT, "fractal_calib.json"), "w") as fh:
        json.dump(out, fh)


# --------------------------------------------------------------------------
# fractal tree
# --------------------------------------------------------------------------


class Tree:
    """Recursive spectral bisection of the variable co-occurrence graph."""

    def __init__(self, inst, leaf=4):
        n = inst.n
        W = (inst.Inc.T @ inst.Inc)
        np.fill_diagonal(W, 0.0)
        self.W, self.n = W, n
        self.vars, self.parent, self.children, self.depth = [np.arange(n)], [-1], [[]], [0]
        stack = [0]
        while stack:
            i = stack.pop()
            v = self.vars[i]
            if len(v) <= leaf:
                continue
            sub = W[np.ix_(v, v)]
            lap = np.diag(sub.sum(1)) - sub
            _, vec = np.linalg.eigh(lap)
            order = np.argsort(vec[:, 1], kind="stable")
            h = len(v) // 2
            for part in (v[order[:h]], v[order[h:]]):
                k = len(self.vars)
                self.vars.append(np.sort(part))
                self.parent.append(i)
                self.children.append([])
                self.depth.append(self.depth[i] + 1)
                self.children[i].append(k)
                stack.append(k)
        self.size = np.array([len(v) for v in self.vars])
        self.inc = inst.Inc
        self.max_depth = max(self.depth)

    def boundary(self, i):
        """Number of clauses with variables both inside and outside module i."""
        c = self.inc[:, self.vars[i]].sum(1)
        return int(((c > 0) & (c < 3)).sum())

    def units(self, u):
        """Maximal modules of at most u variables, with the variables of their parent (junction)."""
        out = []
        for i in range(len(self.vars)):
            if self.size[i] <= u and (self.parent[i] < 0 or self.size[self.parent[i]] > u):
                par = self.parent[i] if self.parent[i] >= 0 else i
                out.append((i, self.vars[par]))
        return out


def rent_fit(tree, smin=4):
    """B = t s^p over all non-root modules; boundary dimension d_f = 1 / (1 - p)."""
    s, b = [], []
    for i in range(1, len(tree.vars)):
        if tree.size[i] >= smin:
            s.append(tree.size[i])
            b.append(max(tree.boundary(i), 1))
    ls, lb = np.log(s), np.log(b)
    A = np.vstack([ls, np.ones_like(ls)]).T
    p, c = np.linalg.lstsq(A, lb, rcond=None)[0]
    return float(p), float(np.exp(c)), (float(1 / (1 - p)) if p < 0.98 else float("inf"))


def random_bisection_cut(inst, tree, rng):
    """Ratio: boundary of the tree modules / boundary of random modules of the same sizes."""
    num = den = 0.0
    for i in range(1, len(tree.vars)):
        if tree.size[i] >= 4:
            num += tree.boundary(i)
            r = rng.choice(inst.n, size=tree.size[i], replace=False)
            c = inst.Inc[:, r].sum(1)
            den += ((c > 0) & (c < 3)).sum()
    return num / den


def ball_growth(inst, rmax=4):
    A = inst.VA.astype(float)
    reach = np.eye(inst.n)
    sizes = []
    for _ in range(rmax):
        reach = ((reach + reach @ A) > 0).astype(float)
        sizes.append(reach.sum(1).mean())
    r = np.arange(1, rmax + 1)
    slope = np.polyfit(np.log(r[:3]), np.log(sizes[:3]), 1)[0]
    growth = float(np.log(sizes[2] / sizes[1]))
    return [float(x) for x in sizes], float(slope), growth


def rent_random(inst, tree, rng, smin=4):
    """Rent exponent of random modules of the same sizes as the tree modules (null model)."""
    s, b = [], []
    for i in range(1, len(tree.vars)):
        if tree.size[i] >= smin:
            r = rng.choice(inst.n, size=tree.size[i], replace=False)
            c = inst.Inc[:, r].sum(1)
            s.append(tree.size[i])
            b.append(max(int(((c > 0) & (c < 3)).sum()), 1))
    return float(np.polyfit(np.log(s), np.log(b), 1)[0])


def mean_distance(inst):
    A = inst.VA.astype(float)
    reach = np.eye(inst.n)
    total, pairs, d = 0.0, inst.n * (inst.n - 1), 0
    while True:
        d += 1
        new = ((reach + reach @ A) > 0).astype(float)
        gain = new.sum() - reach.sum()
        if gain == 0:
            break
        total += d * gain
        reach = new
    return total / pairs


def geometry(inst, tree, rng):
    p, t, df = rent_fit(tree)
    sizes, slope, growth = ball_growth(inst)
    return dict(rent_p=p, rent_t=t, d_f=df, cut_ratio=float(random_bisection_cut(inst, tree, rng)),
                ball_slope=slope, ball_growth=growth, depth=int(tree.max_depth),
                rent_p_random=rent_random(inst, tree, rng), mean_dist=float(mean_distance(inst)))


def cmd_geomstats(args):
    out = {}
    for N in [int(x) for x in args.Ns.split(",")]:
        g = {}
        for it in range(args.inst):
            f, _ = make_formula(args.family, args.seed, N, it, args.alpha)
            inst = Inst(f)
            geo = geometry(inst, Tree(inst), np.random.default_rng(it))
            for k, v in geo.items():
                g.setdefault(k, []).append(v)
        out[N] = {k: (float(np.mean([x for x in v if np.isfinite(x)])), float(np.std([x for x in v if np.isfinite(x)])))
                  for k, v in g.items()}
        print(N, {k: (round(a, 2), round(b, 2)) for k, (a, b) in out[N].items()}, flush=True)
    with open(os.path.join(OUT, f"fractal_geomstats_{args.family}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


# --------------------------------------------------------------------------
# M1_Fractal and controls
# --------------------------------------------------------------------------


def sub_macs(nS, mS):
    H = HID
    return nS * FV * H + mS * FC * H + LAYERS * ((nS + mS) * 3 * H * H + 12 * mS * H) + nS * (H * H + H)


class FractalCtx:
    def __init__(self, inst, tree, u):
        self.inst, self.tree, self.u = inst, tree, u
        un = tree.units(u)
        self.unit_nodes = [i for i, _ in un]
        self.seed_sets = [np.sort(p) for _, p in un]
        self.nu = len(un)
        self.smax = max(len(s) for s in self.seed_sets)
        self.pad = np.zeros((self.nu, self.smax), dtype=np.int64)
        self.valid = np.zeros((self.nu, self.smax), dtype=bool)
        for k, s in enumerate(self.seed_sets):
            self.pad[k, : len(s)] = s
            self.pad[k, len(s):] = s[0]
            self.valid[k, : len(s)] = True
        self.Mem = np.zeros((self.nu, inst.n))
        for k, i in enumerate(self.unit_nodes):
            self.Mem[k, tree.vars[i]] = 1.0
        self.msize = self.Mem.sum(1)
        self.mean_seeds = float(np.mean([len(s) for s in self.seed_sets]))
        n = inst.n
        D = np.full((n, n), 1e9)
        np.fill_diagonal(D, 0.0)
        reach = np.eye(n, dtype=bool)
        for d in range(1, n):
            new = (reach.astype(float) @ inst.VA.astype(float) > 0) & ~reach
            if not new.any():
                break
            D[new] = d
            reach |= new
        self.Dist = D

    def tension(self, Sa, stress, beta):
        inst = self.inst
        tv = stress @ inst.Inc
        tU = tv @ self.Mem.T
        if beta:
            sv = Sa[:, 1 : 1 + inst.n]
            Lvv = inst.L[1 : 1 + inst.n, 1 : 1 + inst.n]
            Lsv = sv @ Lvv
            first = (sv * Lsv) @ self.Mem.T
            x = sv[:, None, :] * self.Mem[None]
            second = ((x @ Lvv) * x).sum(-1)
            cut = first - second
            tU = tU + beta * cut / (4.0 * self.msize[None])
        return tU


def run_fractal(S, F, inst, ctx, rng, cfg, cnt, seedcnt, gcost, W=None):
    L, n = inst.L, inst.n
    U, beta, mode = cfg["U"], cfg.get("beta", 0.5), cfg["mode"]
    lam = cfg.get("lam", 0.0)
    Lmax = cfg.get("Lmax") or n
    ops = np.zeros(len(S), dtype=np.int64)
    flips = np.zeros(len(S), dtype=np.int64)
    active = np.nonzero((S * F).sum(1) != inst.ground)[0]
    depth = ctx.tree.max_depth
    while len(active):
        Sa, Fa = S[active], F[active]
        stress = (inst.clause_Q(Sa) + 4) / 4
        cnt[0] += float(len(active) * (inst.m + n * (1 + (depth if beta else 0))))
        if mode in ("fractal", "nc"):
            order = np.argsort(-ctx.tension(Sa, stress, beta), axis=1)
        elif mode == "rand":
            order = np.argsort(rng.random((len(active), ctx.nu)), axis=1)
        else:
            dm = (stress > 0.5).astype(float) @ inst.Inc > 0
            dd = np.where(dm[:, :, None], ctx.Dist[None], 1e9).min(1) + 1e-3 * rng.random((len(active), n))
            vorder = np.argsort(dd, axis=1)
            B = int(round(ctx.mean_seeds))
        if mode == "nc":
            vf, cf, Mp, Mn = features(Sa, Fa, inst)
        picks = []
        pend = np.arange(len(active))
        for t in range(U if mode == "ball" else min(U, ctx.nu)):
            if not len(pend):
                break
            if mode == "ball":
                seeds = vorder[pend, t * B : (t + 1) * B]
                valid = np.ones(seeds.shape, dtype=bool)
                if seeds.shape[1] == 0:
                    break
            else:
                ui = order[pend, t]
                seeds, valid = ctx.pad[ui], ctx.valid[ui]
            bias = None
            if mode == "nc":
                bias = np.zeros((len(pend), n))
                for q, r in enumerate(pend):
                    M = ctx.Mem[ui[q]] > 0
                    par = ctx.seed_sets[ui[q]]
                    inM = np.zeros(n, dtype=bool)
                    inM[par] = True
                    cl = np.nonzero(inM[inst.var - 1].sum(1) >= 2)[0]
                    if not len(cl):
                        continue
                    vs = np.unique(inst.var[cl] - 1)
                    z = forward_np(W, vf[r][None][:, vs], cf[r][None][:, cl], Mp[r][cl][:, vs][None], Mn[r][cl][:, vs][None])[0]
                    bias[q, vs] = 4 * lam * z
                    gcost[0] += sub_macs(len(vs), len(cl)) + len(vs) * inst.deg.mean()
            bdq, chains, lens = chain_search(S, F, inst, active[pend], Lmax, "all", cnt, seeds=seeds, valid=valid,
                                             bias=bias, seedcnt=seedcnt)
            good = bdq < 0
            for q in np.nonzero(good)[0]:
                picks.append((active[pend[q]], bdq[q], chains[q], lens[q]))
            pend = pend[~good]
        improved = []
        for r, dq, ch, ln in picks:
            s_new = apply_chain(S[r], inst, ch[:ln])
            flips[r] += int(np.sum(s_new != S[r]))
            S[r] = s_new
            F[r] = s_new @ L
            ops[r] += 1
            improved.append(r)
        if not improved:
            break
        improved = np.array(improved)
        Ss, Fs = S[improved].copy(), F[improved].copy()
        o, fl, _ = run_m1(Ss, Fs, L, rng, cmax=CMAX_MICRO, counter=cnt)
        S[improved], F[improved] = Ss, Fs
        ops[improved] += o
        flips[improved] += fl
        active = improved
    return ops, flips


VARIANTS = {
    "chain_LN": dict(mode="LN"),
    "nc_guided": dict(mode="LN", method="nc_guided"),
    "fractal_U1": dict(mode="fractal", U=1, u=8, beta=0.5),
    "fractal_U3": dict(mode="fractal", U=3, u=8, beta=0.5),
    "fractal_U6": dict(mode="fractal", U=6, u=8, beta=0.5),
    "fractal_U3_nocut": dict(mode="fractal", U=3, u=8, beta=0.0),
    "rand_U3": dict(mode="rand", U=3, u=8),
    "ball_U3": dict(mode="ball", U=3, u=8),
    "ncfrac_U3": dict(mode="nc", U=3, u=8, beta=0.5, lam=2.0),
}


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------


def cdcl_sat_formula(n, alpha, rng, max_tries=100000):
    """Uniform random 3-SAT conditioned on satisfiability: same draw stream as `random_sat_formula`
    (hence the same instances for N <= 50), but decided by a CDCL solver instead of DPLL."""
    from pysat.solvers import Minisat22

    from vortex_sat import random_formula

    m = int(round(alpha * n))
    for _ in range(max_tries):
        f = random_formula(n, m, rng)
        with Minisat22(bootstrap_with=[[(v + 1) * sg for v, sg in cl] for cl in f.clauses]) as s:
            if s.solve():
                return f
    raise RuntimeError("no satisfiable instance found")


def make_formula(family, seed, N, it, alpha):
    rng = np.random.default_rng([seed, N, it])
    if family == "uniform":
        return cdcl_sat_formula(N, alpha, rng), rng
    if family == "planted":
        return planted_formula(N, alpha, rng), rng
    return planted_formula(N, alpha, rng, p=PLANTED_FAMILIES[family]), rng


def bench_instance(family, seed, N, it, R, alpha, variants, W):
    f, rng_inst = make_formula(family, seed, N, it, alpha)
    inst = Inst(f)
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    rng_alg = np.random.default_rng([seed, N, it, 1])
    L, ground = inst.L, inst.ground
    tree = Tree(inst)
    geo = geometry(inst, tree, np.random.default_rng([seed, N, it, 3]))
    S1, F1 = S0.copy(), S0 @ L
    cnt1 = [0.0]
    t0 = time.time()
    run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO, counter=cnt1)
    Q1 = (S1 * F1).sum(1)
    rec = dict(geo=geo, m1=dict(p=float((Q1 == ground).mean()), resid=residual(Q1, ground), work=cnt1[0] / R,
                                work_gnn=0.0, seeds=0.0, t=time.time() - t0))
    w1 = cnt1[0] / R
    ctxs = {}
    for v in variants:
        cfg = VARIANTS[v]
        S, F = S1.copy(), F1.copy()
        cnt, sc, gc = [0.0], [0.0], [0.0]
        t0 = time.time()
        if cfg["mode"] == "LN":
            from neural_chain import run_nchain

            run_nchain(S, F, inst, np.random.default_rng([seed, N, it, 2]), cfg.get("method", "chain_LN"), W, cnt, sc, gc)
        else:
            u = cfg["u"]
            if u not in ctxs:
                ctxs[u] = FractalCtx(inst, tree, u)
            run_fractal(S, F, inst, ctxs[u], np.random.default_rng([seed, N, it, 2]), cfg, cnt, sc, gc, W)
        Q = (S * F).sum(1)
        assert np.all(Q >= ground - 1e-9) and np.all(Q <= Q1 + 1e-9)
        work = w1 + (cnt[0] + gc[0]) / R
        rec[v] = dict(p=float((Q == ground).mean()), resid=residual(Q, ground), work=work, work_gnn=gc[0] / R,
                      seeds=sc[0] / R, t=time.time() - t0)
    return rec


def cmd_run(args):
    W = load_weights()
    variants = [v for v in args.variants.split(",") if v and v != "none"]
    os.makedirs(OUT, exist_ok=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"fractal_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        t0 = time.time()
        for it in range(args.it0, args.it1):
            recs.append(bench_instance(args.family, args.seed, N, it, args.R, args.alpha, variants, W))
            with open(path, "w") as fh:
                json.dump(dict(N=N, family=args.family, R=args.R, it0=args.it0, recs=recs), fh)
            if it == args.it0 or (it + 1) % 10 == 0:
                last = recs[-1]
                print(N, it, f"{time.time() - t0:.0f}s", {k: round(v["p"], 3) for k, v in last.items() if k != "geo"}, flush=True)


def load_records(prefix, N):
    recs = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"fractal_{prefix}_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                recs += json.load(fh)["recs"]
    return recs


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_records(args.out, N)
        if not recs:
            continue
        keys = [k for k in recs[0] if k != "geo"]
        row = dict(N=N, inst=len(recs))
        for k in keys:
            d = {kk: float(np.mean([r[k][kk] for r in recs])) for kk in recs[0][k] if kk != "t"}
            d["p_sem"] = float(np.std([r[k]["p"] for r in recs]) / np.sqrt(len(recs)))
            d["t"] = float(np.mean([r[k]["t"] for r in recs]))
            if k != "m1":
                kk = np.mean([max(1.0, r[k]["work"] / r["m1"]["work"]) for r in recs])
                d["k_work"] = float(kk)
                d["p_restart"] = float(np.mean([1 - (1 - r["m1"]["p"]) ** max(1.0, r[k]["work"] / r["m1"]["work"]) for r in recs]))
                if "chain_LN" in keys:
                    d["p_restart_LN"] = float(np.mean([1 - (1 - r["chain_LN"]["p"]) ** max(1.0, r[k]["work"] / r["chain_LN"]["work"]) for r in recs]))
            row[k] = d
        row["geo"] = {kk: float(np.mean([r["geo"][kk] for r in recs if np.isfinite(r["geo"][kk])])) for kk in recs[0]["geo"]}
        rows.append(row)
        print(N, len(recs), {k: (round(v["p"], 4), round(v["work"])) for k, v in row.items() if isinstance(v, dict) and "p" in v})
    with open(os.path.join(OUT, f"fractal_{args.out}_agg.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def cmd_geom(args):
    out = {}
    rng = np.random.default_rng(0)
    for prefix in args.out.split(","):
        for N in [int(x) for x in args.Ns.split(",")]:
            recs = load_records(prefix, N)
            if len(recs) < 10:
                continue
            res = {}
            for meth in ("m1", "chain_LN"):
                if meth not in recs[0]:
                    continue
                diff = -np.log(np.maximum([r[meth]["p"] for r in recs], 0.005))
                for g in ("rent_p", "d_f", "cut_ratio", "ball_slope", "ball_growth"):
                    x = np.array([r["geo"][g] if np.isfinite(r["geo"][g]) else 50.0 for r in recs])
                    rho = spearman(x, diff)
                    perm = [abs(spearman(rng.permutation(x), diff)) for _ in range(1000)]
                    res[f"{meth}|{g}"] = dict(rho=rho, p_perm=float((np.array(perm) >= abs(rho)).mean()))
            out[f"{prefix}|N{N}"] = dict(inst=len(recs), **res)
            print(prefix, N, {k: (round(v["rho"], 2), round(v["p_perm"], 3)) for k, v in res.items()})
    with open(os.path.join(OUT, "fractal_geom.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def _fit_window(Ns, P, wts):
    """ln P = a - N/xi (weighted); ln P = c - g ln N. Returns xi, gamma, chi2 of each."""
    y = np.log(np.maximum(P, 0.5 / 6000))
    sw = np.sqrt(wts)
    A_e = np.stack([np.ones_like(Ns, dtype=float), -Ns.astype(float)], 1)
    A_p = np.stack([np.ones_like(Ns, dtype=float), -np.log(Ns)], 1)
    ce = np.linalg.lstsq(A_e * sw[:, None], y * sw, rcond=None)[0]
    cp = np.linalg.lstsq(A_p * sw[:, None], y * sw, rcond=None)[0]
    re_ = float((wts * (y - A_e @ ce) ** 2).sum())
    rp_ = float((wts * (y - A_p @ cp) ** 2).sum())
    return (1.0 / ce[1] if ce[1] > 0 else np.inf), float(cp[1]), re_, rp_


def cmd_fit(args):
    Ns = [int(x) for x in args.Ns.split(",")]
    data = {N: load_records(args.out, N) for N in Ns}
    methods = [k for k in data[Ns[0]][0] if k != "geo"]
    rng = np.random.default_rng(1)
    out = {}
    windows = [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]
    for meth in methods:
        out[meth] = {}
        for lo, hi in windows:
            sel = [N for N in Ns if lo <= N <= hi]
            if len(sel) < 3:
                continue
            def est(idx):
                P = np.array([np.mean([data[N][i][meth]["p"] for i in idx[N]]) for N in sel])
                wts = np.array([max(P[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), P, wts)
            full = {N: np.arange(len(data[N])) for N in sel}
            xi, g, re_, rp_ = est(full)
            boots = []
            for _ in range(300):
                idx = {N: rng.integers(0, len(data[N]), len(data[N])) for N in sel}
                boots.append(est(idx)[:2])
            boots = np.array(boots)
            out[meth][f"{lo}-{hi}"] = dict(xi=xi, xi_lo=float(np.nanpercentile(np.minimum(boots[:, 0], 1e3), 16)),
                                         xi_hi=float(np.nanpercentile(np.minimum(boots[:, 0], 1e3), 84)),
                                         gamma=g, g_lo=float(np.percentile(boots[:, 1], 16)),
                                         g_hi=float(np.percentile(boots[:, 1], 84)), chi2_exp=re_, chi2_pow=rp_)
        out[meth]["local"] = {}
        for a, b in zip(Ns[:-1], Ns[1:]):
            Pa = np.mean([r[meth]["p"] for r in data[a]])
            Pb = np.mean([r[meth]["p"] for r in data[b]])
            if Pa > 0 and Pb > 0 and Pa != Pb:
                out[meth]["local"][f"{a}-{b}"] = (b - a) / np.log(Pa / Pb)
        out[meth]["work_per_success"] = {
            N: float(np.mean([r[meth]["work"] for r in data[N]]) / max(np.mean([r[meth]["p"] for r in data[N]]), 1e-9))
            for N in Ns}
        out[meth]["P"] = {N: float(np.mean([r[meth]["p"] for r in data[N]])) for N in Ns}
        out[meth]["successes"] = {N: int(sum(round(r[meth]["p"] * 100) for r in data[N])) for N in Ns}
        out[meth]["work"] = {N: float(np.mean([r[meth]["work"] for r in data[N]])) for N in Ns}
        out[meth]["gnn_share"] = {N: float(np.mean([r[meth]["work_gnn"] for r in data[N]]) / np.mean([r[meth]["work"] for r in data[N]])) for N in Ns}
    with open(os.path.join(OUT, f"fractal_{args.out}_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for meth, d in out.items():
        print(meth)
        for k, v in d.items():
            if k in ("local", "work_per_success", "P", "successes", "work", "gnn_share"):
                print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
            else:
                print("  ", k, {kk: round(vv, 3) for kk, vv in v.items()})


def cmd_selftest(args):
    rng = np.random.default_rng(2)
    f = planted_formula(30, 4.26, rng, p=(0.25, 0.5, 0.25))
    inst = Inst(f)
    tree = Tree(inst)
    assert sorted(np.concatenate([tree.vars[c] for c in tree.children[0]]).tolist()) == list(range(30))
    for k in range(len(tree.vars)):
        if tree.children[k]:
            assert sorted(np.concatenate([tree.vars[c] for c in tree.children[k]]).tolist()) == tree.vars[k].tolist()
    # planted assignment satisfies every clause
    ctx = FractalCtx(inst, tree, 8)
    assert ctx.nu >= 2 and ctx.valid.sum(1).min() >= 4
    S = rng.choice([-1.0, 1.0], size=(30, inst.K))
    F = S @ inst.L
    run_m1(S, F, inst.L, rng, cmax=CMAX_MICRO)
    W = load_weights()
    for name in ("fractal_U3", "rand_U3", "ball_U3", "ncfrac_U3"):
        S2, F2 = S.copy(), F.copy()
        run_fractal(S2, F2, inst, ctx, rng, VARIANTS[name], [0.0], [0.0], [0.0], W)
        assert np.allclose(F2, S2 @ inst.L) and np.all((S2 * F2).sum(1) <= (S * F).sum(1) + 1e-9)
    g = geometry(inst, tree, rng)
    assert 0 < g["cut_ratio"] < 1.2
    # all clauses are satisfiable by construction: ground state is reachable
    sols = all_solutions(planted_formula(14, 4.26, rng)) if True else None
    assert len(sols) >= 1
    print("selftest OK", {k: round(v, 2) for k, v in g.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["calib", "run", "agg", "geom", "geomstats", "fit", "selftest"])
    ap.add_argument("--Ns", default="20,30,50,70,100")
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--inst", type=int, default=40)
    ap.add_argument("--it0", type=int, default=0)
    ap.add_argument("--it1", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--family", default="planted")
    ap.add_argument("--variants", default="chain_LN,fractal_U1,fractal_U3,fractal_U6,fractal_U3_nocut,rand_U3,ball_U3,ncfrac_U3")
    ap.add_argument("--seed", type=int, default=4000)
    ap.add_argument("--out", default="pl")
    ap.add_argument("--windows", default="20-100,30-100,50-100,20-50")
    args = ap.parse_args()
    dict(calib=cmd_calib, run=cmd_run, agg=cmd_agg, geom=cmd_geom, geomstats=cmd_geomstats, fit=cmd_fit, selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
