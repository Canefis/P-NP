#!/usr/bin/env python3
"""Hierarchical (renormalization-group style) vortex reconnection, M1_RG.

Level 0: M1 cluster surgery (c_max = 8) on the rings.
Level 1: rings are merged into rigid blocks (heavy-edge matching on bonds Lk_ik s_i s_k < 0 of the
         current state); the frozen block orientation gives the coarse matrix
         Lk_eff[a,b] = sum_{i in B_a, k in B_b} s_i Lk_ik s_k.   (Lean: Proofs/VortexRG.lean)
Level 2: M1 surgery with c_max_super super-vortices on Lk_eff (optionally a second coarsening level).
Then the rings are unfrozen and level 0 is run again; V-cycles repeat until nothing improves.

Usage:
  python3 experiments/rg_reconnection.py run --Ns 12,16,20,24 --inst 60 --R 100 --out rg
  python3 experiments/rg_reconnection.py fit --out rg
  python3 experiments/rg_reconnection.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reconnection_solver import (  # noqa: E402
    OUT,
    descend,
    fit_model,
    m1_step,
    random_sat_formula,
    encode,
    residual,
    run_m1,
)

CMAX_MICRO = 8


# --------------------------------------------------------------------------
# coarsening
# --------------------------------------------------------------------------


def heavy_edge_blocks(Lc, sizes, gmax, rng, rounds=4):
    """Merge nodes of the (signed) coupling matrix Lc into blocks of total size <= gmax.

    A pair is merged only if its coupling is negative (aligned pair lowers Q), strongest first.
    Returns membership array blk (len K) with values 0..Kb-1.
    """
    K = Lc.shape[0]
    blk = np.arange(K)
    sz = sizes.astype(np.int64).copy()
    M = Lc.copy()
    np.fill_diagonal(M, 0.0)
    for _ in range(rounds):
        n = M.shape[0]
        matched = np.zeros(n, dtype=bool)
        partner = np.arange(n)
        merged = False
        for a in rng.permutation(n):
            if matched[a]:
                continue
            bond = -M[a].copy()
            bond[matched] = 0.0
            bond[a] = 0.0
            bond[sz + sz[a] > gmax] = 0.0
            b = int(bond.argmax())
            if bond[b] > 0:
                matched[a] = matched[b] = True
                partner[b] = a
                merged = True
        if not merged:
            break
        roots = np.unique(partner)
        newid = -np.ones(n, dtype=np.int64)
        newid[roots] = np.arange(len(roots))
        node_new = newid[partner]
        B = np.zeros((len(roots), n))
        B[node_new, np.arange(n)] = 1.0
        M = B @ M @ B.T
        sz = (B @ sz).astype(np.int64)
        blk = node_new[blk]
    return blk


def coarse_matrix(L, s, blk):
    """Lk_eff for rigid blocks with the frozen orientation s (diagonal = internal block energy)."""
    Kb = int(blk.max()) + 1
    B = np.zeros((Kb, len(s)))
    B[blk, np.arange(len(s))] = 1.0
    W = (s[:, None] * L) * s[None, :]
    return B @ W @ B.T


def coarse_descend(Lc, sizes, cmax):
    """M1 surgery on a coarse matrix; blocks start with sigma = +1. Returns (sigma, ops, rings_flipped, checks)."""
    Kc = Lc.shape[0]
    A = Lc.copy()
    np.fill_diagonal(A, 0.0)  # constant contribution; flips of a block are governed by off-diagonals
    Nbr = A != 0
    S = np.ones((1, Kc))
    F = S @ A
    ops = rings = checks = 0
    while True:
        bdq, cl, sz = m1_step(S, F, A, Nbr, min(cmax, Kc), np.array([0]))
        checks += 1
        if bdq[0] >= 0:
            break
        members = cl[0][: sz[0]]
        s_old = S[0, members].copy()
        S[0, members] = -s_old
        F[0] -= 2 * (s_old[:, None] * A[members]).sum(0)
        ops += 1
        rings += int(sizes[members].sum())
    return S[0], ops, rings, checks


# --------------------------------------------------------------------------
# one RG attempt on one replica
# --------------------------------------------------------------------------


def rg_attempt(s, L, rng, cfg, stats):
    """Try to find an improving coarse reconnection; returns the new spin vector or None."""
    K = len(s)
    L0 = (s[:, None] * L) * s[None, :]
    levels = cfg["levels"]  # list of (gmax_rings, cmax_super)
    # build hierarchy
    blks, mats, sizes = [], [], []
    blk_tot = np.arange(K)
    cur_L, cur_sz = L0, np.ones(K, dtype=np.int64)
    for g, _ in levels:
        blk = heavy_edge_blocks(cur_L, cur_sz, g, rng)
        Kb = int(blk.max()) + 1
        B = np.zeros((Kb, len(cur_sz)))
        B[blk, np.arange(len(cur_sz))] = 1.0
        cur_L = B @ cur_L @ B.T
        cur_sz = (B @ cur_sz).astype(np.int64)
        blk_tot = blk[blk_tot]
        blks.append(blk_tot.copy())
        mats.append(cur_L.copy())
        sizes.append(cur_sz.copy())
        stats["coarsen_work"] += float(K) * len(cur_sz) * 4
    for lev in range(len(levels) - 1, -1, -1):
        Lc, sz = mats[lev], sizes[lev]
        cm = levels[lev][1]
        sigma, ops, rings, checks = coarse_descend(Lc, sz, cm)
        Kc = Lc.shape[0]
        stats["work"] += checks * Kc * Kc * min(cm, Kc)
        stats["checks"] += checks
        if ops:
            s_new = sigma[blks[lev]] * s
            stats["coarse_ops"] += ops
            stats["coarse_rings"] += int(np.sum(s_new != s))
            stats["flips"] += rings
            return s_new
    return None


def run_rg(S, F, L, rng, cfg, cmax=CMAX_MICRO, max_cycles=30):
    """M1 then RG V-cycles. Returns dict of per-replica arrays."""
    R, K = S.shape
    ops1, fl1, ev1 = run_m1(S, F, L, rng, cmax=cmax)
    res = dict(m1_ops=ops1.copy(), m1_flips=fl1.copy(), m1_work=np.full(R, ev1 * 1.0 * K * cmax / R))
    res["m1_Q"] = (S * F).sum(1)
    work = np.zeros(R)
    flips = fl1.astype(float).copy()
    cops = np.zeros(R)
    crings = np.zeros(R)
    micro_ops = ops1.astype(float).copy()
    active = np.arange(R)
    work += res["m1_work"]
    cycles = 0
    while len(active) and cycles < max_cycles:
        cycles += 1
        improved = []
        for r in active:
            got = None
            for _ in range(cfg["tries"]):
                st = dict(work=0.0, checks=0, coarse_ops=0, coarse_rings=0, flips=0, coarsen_work=0.0)
                s_new = rg_attempt(S[r].copy(), L, rng, cfg, st)
                work[r] += st["work"] + st["coarsen_work"]
                if s_new is not None:
                    got = s_new
                    cops[r] += st["coarse_ops"]
                    crings[r] += st["coarse_rings"]
                    flips[r] += st["flips"]
                    break
            if got is not None:
                S[r] = got
                F[r] = got @ L
                improved.append(r)
        if not improved:
            break
        improved = np.array(improved)
        Ssub, Fsub = S[improved].copy(), F[improved].copy()
        o, f, e = run_m1(Ssub, Fsub, L, rng, cmax=cmax)
        S[improved], F[improved] = Ssub, Fsub
        micro_ops[improved] += o
        flips[improved] += f
        work[improved] += e * 1.0 * K * cmax / len(improved)
        active = improved
    res.update(work=work, flips=flips, coarse_ops=cops, coarse_rings=crings, micro_ops=micro_ops, cycles=cycles)
    return res


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------

VARIANTS = {
    "rg2": dict(levels=[(6, 8)], tries=3),
    "rg3": dict(levels=[(4, 6), (16, 6)], tries=3),
    "rg2_g4": dict(levels=[(4, 8)], tries=3),
    "rg2_g10": dict(levels=[(10, 6)], tries=3),
    "rg2_g6t10": dict(levels=[(6, 8)], tries=10),
    "rg3_b": dict(levels=[(3, 8), (9, 8)], tries=3),
    "rg3_c": dict(levels=[(5, 8), (25, 4)], tries=3),
}


def benchmark(N, inst, R, variants, alpha, seed):
    rng = np.random.default_rng(seed)
    acc = {}
    t0 = time.time()
    for it in range(inst):
        f = random_sat_formula(N, alpha, rng)
        L = encode(f).astype(float)
        K = L.shape[0]
        ground = -4.0 * f.m
        S0 = rng.choice([-1.0, 1.0], size=(R, K))
        rec = {}
        for vname in variants:
            S, F = S0.copy(), S0 @ L
            res = run_rg(S, F, L, rng, VARIANTS[vname])
            Q = (S * F).sum(1)
            assert np.all(Q >= ground - 1e-9) and np.all(Q <= res["m1_Q"] + 1e-9)
            Q1 = res["m1_Q"]
            p1 = float((Q1 == ground).mean())
            if "m1" not in rec:
                rec["m1"] = dict(p=p1, flips=float(res["m1_flips"].mean()), ops=float(res["m1_ops"].mean()),
                                 resid=residual(Q1, ground), work=float(res["m1_work"].mean()))
            p = float((Q == ground).mean())
            k_work = max(1.0, float(res["work"].mean() / max(res["m1_work"].mean(), 1e-9)))
            k_flip = max(1.0, float(res["flips"].mean() / max(res["m1_flips"].mean(), 1e-9)))
            rec[vname] = dict(
                p=p,
                flips=float(res["flips"].mean()),
                ops=float(res["micro_ops"].mean() + res["coarse_ops"].mean()),
                coarse_ops=float(res["coarse_ops"].mean()),
                coarse_rings_per_op=float(res["coarse_rings"].sum() / max(res["coarse_ops"].sum(), 1)),
                resid=residual(Q, ground),
                work=float(res["work"].mean()),
                cycles=float(res["cycles"]),
                p_m1_own=p1,
                k_work=k_work,
                p_restart_work=1 - (1 - p1) ** k_work,
                k_flips=k_flip,
                p_restart_flips=1 - (1 - p1) ** k_flip,
            )
        for key, d in rec.items():
            a = acc.setdefault(key, {})
            for kk, vv in d.items():
                a.setdefault(kk, []).append(vv)
    out = dict(N=N, inst=inst, R=R, alpha=alpha, wall_s=time.time() - t0)
    for key, d in acc.items():
        out[key] = {kk: float(np.nanmean(v)) for kk, v in d.items()}
        out[key]["p_sem"] = float(np.std(d["p"]) / np.sqrt(len(d["p"])))
    return out


def cmd_run(args):
    Ns = [int(x) for x in args.Ns.split(",")]
    variants = args.variants.split(",")
    rows = []
    for N in Ns:
        row = benchmark(N, args.inst, args.R, variants, args.alpha, args.seed + N)
        rows.append(row)
        brief = {k: (round(v["p"], 4), round(v["resid"], 2), round(v["flips"], 0)) for k, v in row.items() if isinstance(v, dict)}
        brief["rs"] = {k: (round(v["p_restart_work"], 4), round(v["k_work"], 2)) for k, v in row.items() if isinstance(v, dict) and "k_work" in v}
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
    res = {}
    keys = ["m1"] + [k for k in rows[0] if k.startswith("rg")]
    series = {k: [(r["N"], r[k]["p"]) for r in rows if k in r] for k in keys}
    for k in keys:
        if "p_restart_work" in rows[0].get(k, {}):
            series[k + "_restart_work"] = [(r["N"], r[k]["p_restart_work"]) for r in rows if k in r]
    for k, pts in series.items():
        for lab, lo in (("12-50", 12), ("24-50", 24)):
            sel = [(n, p) for n, p in pts if n >= lo]
            if len(sel) >= 3:
                res[f"{k}|{lab}"] = fit_model([n for n, _ in sel], [p for _, p in sel], floor)
    print(json.dumps(res, indent=1))
    with open(os.path.join(OUT, args.out.replace("+", "_") + "_fit.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_diag(args):
    """Distance of M1-stuck states to the nearest solution (brute force over variables; n <= ~20)."""
    import itertools

    n = int(args.Ns.split(",")[0])
    rng = np.random.default_rng(5)
    X = np.array(list(itertools.product([-1.0, 1.0], repeat=n)))
    dist, unsat, nsol = [], [], []
    for _ in range(args.inst):
        f = random_sat_formula(n, args.alpha, rng)
        L = encode(f).astype(float)
        m, K = f.m, L.shape[0]
        Qx = np.einsum("ai,ij,aj->a", X, L[1 : 1 + n, 1 : 1 + n], X) + 2 * X @ L[0, 1 : 1 + n]
        A = X @ L[1 + n :, 1 : 1 + n].T + L[1 + n :, 0][None, :]
        sol = X[np.isclose(Qx - 2 * np.abs(A).sum(1), -4 * m)]
        nsol.append(len(sol))
        S = rng.choice([-1.0, 1.0], size=(args.R, K))
        F = S @ L
        run_m1(S, F, L, rng, cmax=CMAX_MICRO)
        Q = (S * F).sum(1)
        for r in np.nonzero(Q != -4 * m)[0]:
            xv = S[r, 1 : 1 + n] * S[r, 0]
            dist.append(int(np.min((sol != xv).sum(1))))
            unsat.append((Q[r] + 4 * m) / 8)
    out = dict(n=n, stuck=len(dist), mean_solutions=float(np.mean(nsol)), mean_hamming=float(np.mean(dist)),
               hist=np.bincount(dist).tolist(), mean_unsat=float(np.mean(unsat)))
    print(json.dumps(out))
    with open(os.path.join(OUT, f"rg_diag_n{n}.json"), "w") as fh:
        json.dump(out, fh)


def cmd_selftest(args):
    from reconnection_solver import descend as _d  # noqa: F401

    rng = np.random.default_rng(1)
    f = random_sat_formula(6, 4.26, rng)
    L = encode(f).astype(float)
    K = L.shape[0]
    s = rng.choice([-1.0, 1.0], size=K)
    for g in (3, 5, 9):
        blk = heavy_edge_blocks((s[:, None] * L) * s[None, :], np.ones(K, dtype=np.int64), g, rng)
        Lc = coarse_matrix(L, s, blk)
        Kb = Lc.shape[0]
        assert np.allclose(Lc, Lc.T)
        assert np.bincount(blk).max() <= g
        for _ in range(50):
            sig = rng.choice([-1.0, 1.0], size=Kb)
            lift = sig[blk] * s
            assert abs(lift @ L @ lift - sig @ Lc @ sig) < 1e-9
            C = rng.random(Kb) < 0.4
            sig2 = np.where(C, -1.0, 1.0)
            dq_coarse = sig2 @ Lc @ sig2 - np.ones(Kb) @ Lc @ np.ones(Kb)
            lift2 = sig2[blk] * s
            assert abs(dq_coarse - (lift2 @ L @ lift2 - s @ L @ s)) < 1e-9
    S = rng.choice([-1.0, 1.0], size=(10, K))
    F = S @ L
    run_rg(S, F, L, rng, VARIANTS["rg3"])
    assert np.allclose(F, S @ L)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "fit", "diag", "selftest"])
    ap.add_argument("--Ns", default="12,16,20,24,30,40,50")
    ap.add_argument("--inst", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--variants", default="rg2,rg3")
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--out", default="rg")
    args = ap.parse_args()
    dict(run=cmd_run, fit=cmd_fit, diag=cmd_diag, selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
