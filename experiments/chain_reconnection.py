#!/usr/bin/env python3
"""Chain (defect-braiding) and frustrated-Wolff vortex reconnection after M1 has stopped.

M1_Chain : flip a path of variable rings  v_0 - C_1 - v_1 - ... - v_k  (consecutive variables share a
           clause, k+1 <= L_max) with the ancilla rings re-optimised greedily after every step; the best
           prefix is applied if Delta Q < 0.  Seeds: variables of unsatisfied clauses ("defect") or all.
M1_Wolff : stochastic cluster grown on the clause graph, a neighbour ring k joins with probability
           min(1, exp(f_k / tau)), f_k = s_k (Lk s)_k its frustration; the whole cluster is flipped
           if Delta Q < 0.

Cost unit `work` = elementary candidate evaluations (one Delta Q of a candidate ring/variable/cluster
move): seeds + neighbour candidates per growth step for M1, candidates + touched ancillas per chain
step, neighbour probes + cluster-field updates for Wolff, and one K-scan per single-flip sweep.

Usage:
  python3 experiments/chain_reconnection.py run --Ns 12,16,20,24 --out chain_small
  python3 experiments/chain_reconnection.py fit --out chain_small+chain_30+chain_40+chain_50
  python3 experiments/chain_reconnection.py diag --Ns 18
  python3 experiments/chain_reconnection.py selftest
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reconnection_solver import (  # noqa: E402
    OUT,
    encode,
    fit_model,
    random_sat_formula,
    residual,
    run_m1,
)

CMAX_MICRO = 8


class Inst:
    """Static data of one formula: matrix, clause/ring maps, variable co-occurrence graph."""

    def __init__(self, f):
        self.n, self.m = f.n, f.m
        self.K = 1 + f.n + f.m
        self.L = encode(f).astype(float)
        self.var = np.array([[1 + v for v, _ in cl] for cl in f.clauses])
        self.sg = np.array([[sg for _, sg in cl] for cl in f.clauses], dtype=float)
        self.anc = 1 + f.n + np.arange(f.m)
        self.ground = -4.0 * f.m
        n = f.n
        self.Inc = np.zeros((f.m, n))
        self.VA = np.zeros((n, n), dtype=bool)
        for j, cl in enumerate(f.clauses):
            vs = [v for v, _ in cl]
            for v in vs:
                self.Inc[j, v] = 1.0
            for a, b in itertools.permutations(vs, 2):
                self.VA[a, b] = True
        self.deg = self.Inc.sum(0)
        self.Nbr = self.L != 0
        self.NbrNoRef = self.Nbr.copy()
        self.NbrNoRef[0, :] = False
        self.NbrNoRef[:, 0] = False
        self.rowdeg = self.NbrNoRef.sum(1)

    def clause_Q(self, S):
        """Per-clause contribution to Q = s^T L s (sum over clauses equals Q)."""
        sv = S[:, self.var] * self.sg[None]
        sa = S[:, self.anc]
        s0 = S[:, :1]
        pair = sv[..., 0] * sv[..., 1] + sv[..., 0] * sv[..., 2] + sv[..., 1] * sv[..., 2]
        tot = sv.sum(-1)
        return 2 * pair - 2 * sa * tot - 2 * s0 * tot + 2 * s0 * sa


# --------------------------------------------------------------------------
# M1_Chain
# --------------------------------------------------------------------------


def chain_search(S, F, inst, rows, Lmax, seed_mode, counter, seeds=None, valid=None, bias=None, seedcnt=None):
    """Greedy path search from every seed in parallel.

    seeds : (Ra, ns) variable indices (default: all variables); valid : (Ra, ns) bool mask of seeds in use.
    bias  : (Ra, n) amount subtracted from the candidate marginal when choosing the next variable
            (in Delta Q units); the reported Delta Q of a chain is always the exact one.
    """
    L, n, K = inst.L, inst.n, inst.K
    anc = inst.anc
    Ra = len(rows)
    Sa, Fa = S[rows], F[rows]
    if seeds is None:
        seeds = np.broadcast_to(np.arange(n)[None, :], (Ra, n))
        if seed_mode == "defect":
            defect = (inst.clause_Q(Sa) + 4) > 0.5
            valid = (defect.astype(float) @ inst.Inc) > 0
        else:
            valid = np.ones((Ra, n), dtype=bool)
    ns = seeds.shape[1]
    Sp = np.repeat(Sa[:, None, :], ns, axis=1)
    Hp = np.repeat(Fa[:, None, :], ns, axis=1)
    ar_s = np.arange(ns)

    def flipvar(u, act):
        ring = (u + 1)[..., None]
        cur = np.take_along_axis(Sp, ring, 2)[..., 0]
        h = np.take_along_axis(Hp, ring, 2)[..., 0]
        g = -4 * cur * h * act
        np.put_along_axis(Sp, ring, np.where(act, -cur, cur)[..., None], 2)
        Hp.__isub__(2 * (cur * act)[..., None] * L[ring[..., 0]])
        Ss, Hs = Sp[..., anc], Hp[..., anc]
        ga = -4 * Ss * Hs
        fm = (ga < 0) & act[..., None]
        Sp[..., anc] = np.where(fm, -Ss, Ss)
        Hp.__isub__(2 * ((Ss * fm) @ L[anc, :]))
        return g + (ga * fm).sum(-1)

    u0 = np.array(seeds, dtype=np.int64)
    act1 = np.ones((Ra, ns), dtype=bool)
    cum = flipvar(u0, act1)
    best = np.where(valid, cum, np.inf)
    best_len = np.ones((Ra, ns), dtype=np.int64)
    chain = -np.ones((Ra, ns, Lmax), dtype=np.int64)
    chain[:, :, 0] = u0
    inchain = np.zeros((Ra, ns, n), dtype=bool)
    np.put_along_axis(inchain, u0[..., None], True, 2)
    tip = u0.copy()
    if counter is not None:
        counter[0] += float((valid * inst.deg[u0]).sum() + valid.sum())
    if seedcnt is not None:
        seedcnt[0] += float(valid.sum())
    for step in range(2, Lmax + 1):
        cand = inst.VA[tip] & ~inchain
        gm = np.where(cand, -4 * Sp[:, :, 1 : 1 + n] * Hp[:, :, 1 : 1 + n], np.inf)
        sel = gm if bias is None else gm - bias[:, None, :]
        u = sel.argmin(axis=2)
        has = np.isfinite(np.take_along_axis(gm, u[..., None], 2)[..., 0])
        if not has.any():
            break
        if counter is not None:
            counter[0] += float(((cand.sum(-1) + inst.deg[u]) * valid * has).sum())
        cum = cum + flipvar(u, has)
        chain[:, :, step - 1] = np.where(has, u, -1)
        r_i, s_i = np.nonzero(has)
        inchain[r_i, s_i, u[r_i, s_i]] = True
        tip = np.where(has, u, tip)
        upd = valid & has & (cum < best)
        best = np.where(upd, cum, best)
        best_len = np.where(upd, step, best_len)
    seed = best.argmin(axis=1)
    ar = np.arange(Ra)
    return best[ar, seed], chain[ar, seed], best_len[ar, seed]


def apply_chain(s, inst, chain_vars):
    L, anc = inst.L, inst.anc
    s = s.copy()
    H = L @ s
    for u in chain_vars:
        ring = int(u) + 1
        cur = s[ring]
        H -= 2 * cur * L[ring]
        s[ring] = -cur
        ga = -4 * s[anc] * H[anc]
        fm = ga < 0
        Ss = s[anc].copy()
        H -= 2 * (Ss * fm) @ L[anc, :]
        s[anc] = np.where(fm, -Ss, Ss)
    return s


def run_chain(S, F, inst, rng, Lmax=10, seed_mode="defect", cnt=None, check=False):
    L = inst.L
    cnt = cnt if cnt is not None else [0.0]
    ops = np.zeros(len(S), dtype=np.int64)
    flips = np.zeros(len(S), dtype=np.int64)
    active = np.nonzero((S * F).sum(1) != inst.ground)[0]
    while len(active):
        bdq, chains, lens = chain_search(S, F, inst, active, Lmax, seed_mode, cnt)
        improved = []
        for r, dq, ch, ln in zip(active, bdq, chains, lens):
            if dq < 0:
                s_new = apply_chain(S[r], inst, ch[:ln])
                if check:
                    assert abs((s_new @ L @ s_new - S[r] @ L @ S[r]) - dq) < 1e-9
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


# --------------------------------------------------------------------------
# M1_Wolff
# --------------------------------------------------------------------------


def run_wolff(S, F, inst, rng, B, tau=2.0, cmax=20, depth=8, cnt=None):
    L = inst.L
    R, K = S.shape
    cnt = cnt if cnt is not None else [0.0]
    NbrF = inst.NbrNoRef.astype(float)
    ops = np.zeros(R, dtype=np.int64)
    flips = np.zeros(R, dtype=np.int64)
    Q = (S * F).sum(1)
    done = Q == inst.ground
    for _ in range(B):
        A = np.nonzero(~done)[0]
        if not len(A):
            break
        f = S[A] * F[A]
        logits = f / 1.0 + rng.gumbel(size=f.shape)
        logits[:, 0] = -np.inf
        seed = logits.argmax(axis=1)
        Ra = len(A)
        C = np.zeros((Ra, K), dtype=bool)
        C[np.arange(Ra), seed] = True
        frontier = C.copy()
        p = np.minimum(1.0, np.exp(np.minimum(f, 0.0) / tau))
        size = np.ones(Ra, dtype=np.int64)
        for _d in range(depth):
            cand = ((frontier.astype(float) @ NbrF) > 0) & ~C
            cnt[0] += float(cand.sum())
            acc = cand & (rng.random(cand.shape) < p)
            over = size + acc.sum(1) - cmax
            if (over > 0).any():
                keys = np.where(acc, rng.random(acc.shape), 2.0)
                order = keys.argsort(axis=1)
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.arange(K)[None, :].repeat(Ra, 0), 1)
                room = np.maximum(cmax - size, 0)
                acc &= rank < room[:, None]
            if not acc.any():
                break
            C |= acc
            frontier = acc
            size = C.sum(1)
        t = S[A] * C
        tL = t @ L
        dq = -4 * (t * F[A]).sum(1) + 4 * (tL * t).sum(1)
        cnt[0] += float((C * inst.rowdeg[None, :]).sum())
        good = dq < 0
        if good.any():
            Ag = A[good]
            S[Ag] = np.where(C[good], -S[Ag], S[Ag])
            F[Ag] = S[Ag] @ L
            ops[Ag] += 1
            flips[Ag] += size[good]
            Ss, Fs = S[Ag].copy(), F[Ag].copy()
            o, fl, _ = run_m1(Ss, Fs, L, rng, cmax=CMAX_MICRO, counter=cnt)
            S[Ag], F[Ag] = Ss, Fs
            flips[Ag] += fl
            Q[Ag] = (Ss * Fs).sum(1)
            done |= Q == inst.ground
    return ops, flips


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------

VARIANTS = {
    "chain": dict(kind="chain", Lmax=10, seed_mode="defect"),
    "chain_all": dict(kind="chain", Lmax=10, seed_mode="all"),
    "chain_L1": dict(kind="chain", Lmax=1, seed_mode="all"),
    "chain_L3": dict(kind="chain", Lmax=3, seed_mode="all"),
    "chain_L6": dict(kind="chain", Lmax=6, seed_mode="all"),
    "chain_L12": dict(kind="chain", Lmax=12, seed_mode="all"),
    "chain_L20": dict(kind="chain", Lmax=20, seed_mode="all"),
    "chain_LN": dict(kind="chain", Lmax="N", seed_mode="all"),
    "wolff4": dict(kind="wolff", B_per_n=4),
    "wolff16": dict(kind="wolff", B_per_n=16),
    "wolff16_hot": dict(kind="wolff", B_per_n=16, tau=8.0, cmax=40, depth=12),
    "m1_c24": dict(kind="m1big", cmax=24),
}


def benchmark(N, inst_n, R, variants, alpha, seed):
    acc = {}
    t0 = time.time()
    for it in range(inst_n):
        rng_alg = np.random.default_rng([seed, N, it, 1])
        rng_inst = np.random.default_rng([seed, N, it])
        f = random_sat_formula(N, alpha, rng_inst)
        inst = Inst(f)
        S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
        L, ground = inst.L, inst.ground
        S1, F1 = S0.copy(), S0 @ L
        cnt1 = [0.0]
        o1, f1, _ = run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO, counter=cnt1)
        Q1 = (S1 * F1).sum(1)
        p1 = float((Q1 == ground).mean())
        w1 = cnt1[0] / R
        rec = {"m1": dict(p=p1, flips=float(f1.mean()), ops=float(o1.mean()), resid=residual(Q1, ground), work=w1)}
        for vname in variants:
            cfg = VARIANTS[vname]
            S, F = S1.copy(), F1.copy()
            cnt = [0.0]
            if cfg["kind"] == "chain":
                ops, fl = run_chain(S, F, inst, rng_alg, N if cfg["Lmax"] == "N" else cfg["Lmax"], cfg["seed_mode"], cnt)
            elif cfg["kind"] == "m1big":
                ops, fl, _ = run_m1(S, F, L, rng_alg, cmax=cfg["cmax"], counter=cnt)
            else:
                ops, fl = run_wolff(S, F, inst, rng_alg, cfg["B_per_n"] * N, tau=cfg.get("tau", 2.0),
                                    cmax=cfg.get("cmax", 20), depth=cfg.get("depth", 8), cnt=cnt)
            Q = (S * F).sum(1)
            assert np.all(Q >= ground - 1e-9) and np.all(Q <= Q1 + 1e-9)
            p = float((Q == ground).mean())
            work = w1 + cnt[0] / R
            k = max(1.0, work / max(w1, 1e-9))
            rec[vname] = dict(p=p, flips=float((f1 + fl).mean()), ops=float(ops.mean()), resid=residual(Q, ground),
                              work=work, k_work=k, p_restart=1 - (1 - p1) ** k, p_m1_own=p1)
        for key, d in rec.items():
            a = acc.setdefault(key, {})
            for kk, vv in d.items():
                a.setdefault(kk, []).append(vv)
    out = dict(N=N, inst=inst_n, R=R, alpha=alpha, wall_s=time.time() - t0)
    for key, d in acc.items():
        out[key] = {kk: float(np.nanmean(v)) for kk, v in d.items()}
        out[key]["p_sem"] = float(np.std(d["p"]) / np.sqrt(len(d["p"])))
    return out


def cmd_run(args):
    Ns = [int(x) for x in args.Ns.split(",")]
    variants = args.variants.split(",")
    rows = []
    for N in Ns:
        row = benchmark(N, args.inst, args.R, variants, args.alpha, args.seed)
        rows.append(row)
        brief = {k: (round(v["p"], 4), round(v["resid"], 2), round(v["work"])) for k, v in row.items() if isinstance(v, dict)}
        brief["rs"] = {k: (round(v["p_restart"], 4), round(v["k_work"], 2)) for k, v in row.items() if isinstance(v, dict) and "k_work" in v}
        print(N, f"{row['wall_s']:.0f}s", brief, flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, args.out + ".json"), "w") as fh:
            json.dump(rows, fh, indent=1)


def cmd_fit(args):
    rows = []
    for name in args.out.split("+"):
        with open(os.path.join(OUT, name + ".json")) as fh:
            rows += json.load(fh)
    rows.sort(key=lambda r: r["N"])
    floor = 0.5 / (rows[0]["inst"] * rows[0]["R"])
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    series = {k: [(r["N"], r[k]["p"]) for r in rows] for k in keys}
    for k in keys:
        if "p_restart" in rows[0][k]:
            series[k + "_restart"] = [(r["N"], r[k]["p_restart"]) for r in rows]
    res = {}
    for k, pts in series.items():
        for lab, lo in (("12-50", 12), ("24-50", 24)):
            sel = [(n, p) for n, p in pts if n >= lo]
            if len(sel) >= 3:
                res[f"{k}|{lab}"] = fit_model([n for n, _ in sel], [p for _, p in sel], floor)
    print(json.dumps(res, indent=1))
    with open(os.path.join(OUT, args.out.replace("+", "_") + "_fit.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_diag(args):
    """Hamming distance (variables) to the nearest solution for replicas stuck after M1, before/after chain."""
    n = int(args.Ns.split(",")[0])
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    out = {}
    stuck = {k: [] for k in ["m1"] + args.variants.split(",")}
    paired = {k: [] for k in args.variants.split(",")}
    nsol = []
    for it in range(args.inst):
        rng_alg = np.random.default_rng([args.seed, n, it, 1])
        rng_inst = np.random.default_rng([args.seed, n, it])
        f = random_sat_formula(n, args.alpha, rng_inst)
        inst = Inst(f)
        L, m = inst.L, f.m
        S0 = rng_inst.choice([-1.0, 1.0], size=(args.R, inst.K))
        Qx = np.einsum("ai,ij,aj->a", X, L[1 : 1 + n, 1 : 1 + n], X) + 2 * X @ L[0, 1 : 1 + n]
        A = X @ L[1 + n :, 1 : 1 + n].T + L[1 + n :, 0][None, :]
        sol = X[np.isclose(Qx - 2 * np.abs(A).sum(1), -4 * m)]
        nsol.append(len(sol))

        def dist(S, r):
            return int(np.min((sol != S[r, 1 : 1 + n] * S[r, 0]).sum(1)))

        S1, F1 = S0.copy(), S0 @ L
        run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO)
        Q1 = (S1 * F1).sum(1)
        bad = np.nonzero(Q1 != -4 * m)[0]
        d0 = {r: dist(S1, r) for r in bad}
        stuck["m1"] += list(d0.values())
        for v in args.variants.split(","):
            cfg = VARIANTS[v]
            S, F = S1.copy(), F1.copy()
            if cfg["kind"] == "chain":
                run_chain(S, F, inst, rng_alg, n if cfg["Lmax"] == "N" else cfg["Lmax"], cfg["seed_mode"])
            elif cfg["kind"] == "m1big":
                run_m1(S, F, L, rng_alg, cmax=cfg["cmax"])
            else:
                run_wolff(S, F, inst, rng_alg, cfg["B_per_n"] * n, tau=cfg.get("tau", 2.0),
                          cmax=cfg.get("cmax", 20), depth=cfg.get("depth", 8))
            Q = (S * F).sum(1)
            for r in bad:
                d1 = 0 if Q[r] == -4 * m else dist(S, r)
                paired[v].append((d0[r], d1))
                if Q[r] != -4 * m:
                    stuck[v].append(d1)
    for v, pr in paired.items():
        a = np.array(pr)
        out[v] = dict(stuck_after_m1=len(a), mean_d_before=float(a[:, 0].mean()), mean_d_after_all=float(a[:, 1].mean()),
                      still_stuck=int((a[:, 1] > 0).sum()),
                      mean_d_after_still_stuck=float(a[a[:, 1] > 0, 1].mean()) if (a[:, 1] > 0).any() else 0.0,
                      mean_d_before_still_stuck=float(a[a[:, 1] > 0, 0].mean()) if (a[:, 1] > 0).any() else 0.0,
                      hist_after=np.bincount(a[:, 1].astype(int)).tolist())
    out["n"] = n
    out["mean_solutions"] = float(np.mean(nsol))
    print(json.dumps(out, indent=1))
    with open(os.path.join(OUT, f"chain_diag_n{n}.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def cmd_probe(args):
    """How often does a random frustration-weighted cluster have Delta Q < 0 at an M1 stop? (no size cap)"""
    n = int(args.Ns.split(",")[0])
    rng = np.random.default_rng(11)
    f = random_sat_formula(n, args.alpha, rng)
    inst = Inst(f)
    L = inst.L
    S = rng.choice([-1.0, 1.0], size=(2000, inst.K))
    F = S @ L
    run_m1(S, F, L, rng, cmax=CMAX_MICRO)
    st = np.nonzero((S * F).sum(1) != inst.ground)[0]
    Ss, Fs = S[st], F[st]
    NbrF = inst.NbrNoRef.astype(float)
    out = dict(n=n, stuck=len(st))
    for tau in (2.0, 8.0, 50.0):
        neg = tot = 0
        size = 0.0
        for _ in range(200):
            fr_ = Ss * Fs
            lg = fr_ + rng.gumbel(size=fr_.shape)
            lg[:, 0] = -np.inf
            seed = lg.argmax(1)
            Cm = np.zeros(fr_.shape, dtype=bool)
            Cm[np.arange(len(st)), seed] = True
            fr = Cm.copy()
            p = np.minimum(1.0, np.exp(np.minimum(fr_, 0.0) / tau))
            for _d in range(8):
                cand = ((fr.astype(float) @ NbrF) > 0) & ~Cm
                acc = cand & (rng.random(cand.shape) < p)
                if not acc.any():
                    break
                Cm |= acc
                fr = acc
            t = Ss * Cm
            dq = -4 * (t * Fs).sum(1) + 4 * ((t @ L) * t).sum(1)
            neg += int((dq < 0).sum())
            tot += len(dq)
            size = float(Cm.sum(1).mean())
        out[f"tau{tau}"] = dict(improving=neg, trials=tot, mean_size=size)
    print(json.dumps(out))
    with open(os.path.join(OUT, f"chain_probe_n{n}.json"), "w") as fh:
        json.dump(out, fh)


def cmd_selftest(args):
    rng = np.random.default_rng(3)
    f = random_sat_formula(8, 4.26, rng)
    inst = Inst(f)
    L = inst.L
    S = rng.choice([-1.0, 1.0], size=(30, inst.K))
    assert np.allclose(inst.clause_Q(S).sum(1), np.einsum("ri,ij,rj->r", S, L, S))
    F = S @ L
    run_m1(S, F, L, rng, cmax=CMAX_MICRO)
    for mode in ("defect", "all"):
        S2, F2 = S.copy(), F.copy()
        run_chain(S2, F2, inst, rng, 10, mode, check=True)
        assert np.allclose(F2, S2 @ L)
        assert np.all((S2 * F2).sum(1) <= (S * F).sum(1) + 1e-9)
    S3, F3 = S.copy(), F.copy()
    run_wolff(S3, F3, inst, rng, 20)
    assert np.allclose(F3, S3 @ L)
    assert np.all((S3 * F3).sum(1) <= (S * F).sum(1) + 1e-9)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "fit", "diag", "probe", "selftest"])
    ap.add_argument("--Ns", default="12,16,20,24,30,40,50")
    ap.add_argument("--inst", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--variants", default="chain,chain_all,wolff4,wolff16")
    ap.add_argument("--seed", type=int, default=4000)
    ap.add_argument("--out", default="chain")
    args = ap.parse_args()
    dict(run=cmd_run, fit=cmd_fit, diag=cmd_diag, probe=cmd_probe, selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
