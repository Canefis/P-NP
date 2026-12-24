#!/usr/bin/env python3
"""Self-consistent teleportation (Deutsch-Novikov fixed point) as a 3-SAT selection mechanism.

Paradox-protected teleport (discrete):   T(s) = s            if Q(s) = Q_gs = -4m   (no paradox: self-consistent),
                                         T(s) = s with >= 1 ring inverted   otherwise (paradox: forced shift),
so the fixed points of T are exactly the ground states, i.e. the solutions (Proofs/VortexCTC.lean).  Two searches:

* `CTC_Discrete`   s_{t+1} = T(s_t).  The shift is a *teleportation jump* whose length grows with the size of the paradox
  u = (Q - Q_gs)/8 (= number of violated clauses once the ancillas best-respond): d = 1 + floor(eta u) + c, where c is the
  cycle counter of the visited-state memory (Zobrist hash per start; a revisited state = a closed loop of the
  grandfather paradox escalates the jump).  The rings inverted are the "stressed" ones: variable rings of randomly chosen
  violated clauses, the ring with the lowest dQ = -4 s_i F_i (or a random one with prob. `noise`).  Ancillas best-respond.
  A start stops at its fixed point (Q = Q_gs).  Unsolved starts end with `M1 + chain_LN` (optional).
* `CTC_Continuous` Deutsch-Picard.  Spins -> amplitudes p in [-1, 1]^K (p_0 = 1).  Smooth paradox gate a(p) = tanh(pi(p)),
  pi = (Q(p) - Q_gs)/8 >= 0 (Q is multilinear, so pi = 0 exactly on product measures supported on ground states):
        T(p) = clip( p - a(p) (kappa p + 2 tau L p), -1, 1 ).
  Every ground state is an exact fixed point (a = 0).  A point with a > 0 is fixed only if kappa p_i = -2 tau (Lp)_i
  (or boundary KKT with margin |F_i| >= kappa / 2 tau): spurious fixed points are *possible* and are counted.  The fixed point
  of the damped map x <- (1 - theta) x + theta T(x) is found with Anderson acceleration (type II, memory 5, safeguarded);
  the limit is rounded to a vertex and passed through the discrete paradox filter (T(s) = s <=> Q(s) = Q_gs) and
  `M1 + chain_LN`.

Every accepted solution is re-checked (`Q == Q_gs` and `satisfies`), so no false state passes the filter.
`work` is per start in MAC (1 MAC = 1 unit) with sparse-update accounting (see `FLIP_COST`).

  python3 experiments/ctc_vortex.py selftest | tune | run | agg | fit | oscill
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_reconnection import Inst  # noqa: E402
from fractal_vortex import _fit_window, make_formula  # noqa: E402
from hybrid_vortex_solver import restart_p, run_pipeline, satisfies  # noqa: E402
from neural_chain import load_weights  # noqa: E402
from reconnection_solver import OUT  # noqa: E402

SEED = 4000
ALPHA = 4.26

DISC = dict(eta=0.1, noise=0.7, smax_per_n=100, polish=True)
CONT = dict(tau=0.3, kappa=0.6, theta=0.5, iters=300, mem=5, amp=0.3, tol=1e-7, anderson=True)


# --------------------------------------------------------------------------
# instance helpers
# --------------------------------------------------------------------------


def prep(inst):
    inst.nnz = float((inst.L != 0).sum())
    inst.Ls = sp.csr_matrix(inst.L)
    inst.varr = inst.var.astype(int)  # (m, 3) ring indices of the variables, 1-based = ring index
    inst.sgi = inst.sg.astype(float)
    occ = [[] for _ in range(inst.n)]
    for j in range(inst.m):
        for k in range(3):
            occ[inst.varr[j, k] - 1].append((j, inst.sgi[j, k]))
    mo = max(len(o) for o in occ)
    inst.occ_cl = -np.ones((inst.n, mo), dtype=int)
    inst.occ_sg = np.zeros((inst.n, mo))
    for v, o in enumerate(occ):
        for k, (j, s) in enumerate(o):
            inst.occ_cl[v, k] = j
            inst.occ_sg[v, k] = s
    inst.occ_n = np.array([len(o) for o in occ])
    rowdeg = (inst.L != 0).sum(1)
    inst.flip_cost = rowdeg[1 : 1 + inst.n] + 8.0 * inst.occ_n  # F update + clause counters + ancilla response
    return inst


def q_of(S, F):
    return (S * F).sum(1)


def teleport(S, F, inst, rng, noise=0.3, eta=0.0):
    """One application of the discrete paradox-protected operator (reference implementation, used for the selftest):
    unchanged if Q = Q_gs, otherwise >= 1 variable ring of a violated clause is inverted (ancillas best-respond)."""
    S = S.copy()
    for r in range(len(S)):
        x = S[r, 1 : 1 + inst.n]
        lit = inst.sgi * x[inst.varr - 1]
        unsat = np.nonzero(lit.max(1) < 0)[0]
        Q = float(S[r] @ (S[r] @ inst.L))
        if Q == inst.ground:
            continue
        if len(unsat) == 0:
            unsat = np.arange(inst.m)
        j = rng.choice(unsat)
        v = inst.varr[j, rng.integers(3)]
        S[r, v] = -S[r, v]
        h = S[r] @ inst.L[:, inst.anc]
        S[r, inst.anc] = np.where(h > 0, -1.0, 1.0)
    return S


# --------------------------------------------------------------------------
# CTC_Discrete
# --------------------------------------------------------------------------


def ctc_discrete(inst, S0, rng, eta=0.5, noise=0.3, smax=20000, memory=True):
    """Vectorised over the R starts.  Returns state S, F, per-start dict of diagnostics and per-start cost arrays."""
    R, K = S0.shape
    n, m = inst.n, inst.m
    S = S0.copy()
    ref = np.ones(R)
    # ancillas best respond to the random variable start (exactly as round_state)
    F = S @ inst.L
    S[:, inst.anc] = np.where(F[:, inst.anc] > 0, -1.0, 1.0)
    F = S @ inst.L
    Q = q_of(S, F)
    ground = inst.ground
    zob = rng.integers(1, 2**62, size=n, dtype=np.int64)
    X = S[:, 1 : 1 + n]
    lit = inst.sgi[None] * X[:, inst.varr - 1]  # (R, m, 3)
    nsat = (lit > 0).sum(2)
    h = np.zeros(R, dtype=np.int64)
    for v in range(n):
        h ^= np.where(X[:, v] < 0, zob[v], 0)
    visited = [set([int(h[r])]) for r in range(R)]
    cyc = np.zeros(R, dtype=int)
    cyc_total = np.zeros(R, dtype=int)
    best_u = ((nsat == 0).sum(1)).astype(int)
    cost = np.zeros(R)
    cost += inst.nnz  # initial F
    steps = np.zeros(R, dtype=int)
    solved = Q == ground
    w_sol = np.where(solved, 0.0, np.inf)
    t_sol = np.where(solved, 0, -1)
    revisit_steps = np.zeros(R, dtype=int)
    flips_tot = np.zeros(R, dtype=int)
    min_u_trace = []
    active = np.nonzero(~solved)[0]
    t = 0
    while len(active) and t < smax:
        t += 1
        a = active
        Ra = len(a)
        unsat = nsat[a] == 0  # (Ra, m)
        u = unsat.sum(1)
        d = 1 + np.floor(eta * u).astype(int) + (cyc[a] if memory else 0)
        d = np.minimum(d, m)
        dmax = int(d.max())
        chosen_vars = []
        chosen_rows = []
        keys = rng.random((Ra, m)) + 2.0 * unsat
        for k in range(dmax):
            sel = np.nonzero((d > k) & (keys.max(1) >= 0))[0]
            if not len(sel):
                break
            cj = keys[sel].argmax(1)
            keys[sel, cj] = -1.0
            rows = a[sel]
            vars3 = inst.varr[cj]  # (|sel|, 3) ring indices
            gain = S[rows[:, None], vars3] * F[rows[:, None], vars3]  # s_i F_i: larger = lower dQ
            greedy = gain.argmax(1)
            rnd = rng.integers(0, 3, size=len(sel))
            pick = np.where(rng.random(len(sel)) < noise, rnd, greedy)
            chosen_vars.append(vars3[np.arange(len(sel)), pick])
            chosen_rows.append(rows)
        if not chosen_vars:
            break
        cv = np.concatenate(chosen_vars)
        cr = np.concatenate(chosen_rows)
        # drop duplicate (row, ring) pairs
        key = np.unique(cr * K + cv)
        cr, cv = key // K, key % K
        old = S[cr, cv]
        dS = -2.0 * old  # s_new - s_old
        urows, ridx = np.unique(cr, return_inverse=True)
        U = len(urows)
        S[cr, cv] = -old
        DS = sp.csr_matrix((dS, (ridx, cv)), shape=(U, K))
        F[urows] += (DS @ inst.Ls).toarray()
        vi = cv - 1
        h_flip = zob[vi]
        np.bitwise_xor.at(h, cr, h_flip)
        cl = inst.occ_cl[vi]
        sgv = inst.occ_sg[vi]
        valid = cl >= 0
        new_lit_true = (sgv * (-old)[:, None]) > 0
        delta = np.where(new_lit_true, 1, -1)
        rr = np.broadcast_to(cr[:, None], cl.shape)[valid]
        np.add.at(nsat, (rr, cl[valid]), delta[valid])
        Fa = F[urows][:, inst.anc]
        newa = np.where(Fa > 0, -1.0, 1.0)
        olda = S[urows][:, inst.anc]
        chg = newa != olda
        if chg.any():
            ri, ci = np.nonzero(chg)
            ra, ca = urows[ri], inst.anc[ci]
            da = newa[ri, ci] - olda[ri, ci]
            S[ra, ca] = newa[ri, ci]
            DA = sp.csr_matrix((da, (ri, ca)), shape=(U, K))
            F[urows] += (DA @ inst.Ls).toarray()
        Q[urows] = q_of(S[urows], F[urows])
        cflip = inst.flip_cost[vi]
        np.add.at(cost, cr, cflip)
        np.add.at(flips_tot, cr, 1)
        cost[a] += 10.0 + 4.0 * d
        steps[a] += 1
        done = a[Q[a] == ground]
        if len(done):
            solved[done] = True
            w_sol[done] = cost[done]
            t_sol[done] = steps[done]
        # cycle detector / memory
        if memory:
            for r in a:
                if solved[r]:
                    continue
                hv = int(h[r])
                if hv in visited[r]:
                    cyc[r] += 1
                    cyc_total[r] += 1
                    revisit_steps[r] += 1
                else:
                    visited[r].add(hv)
            u_new = (nsat[a] == 0).sum(1)
            imp = u_new < best_u[a]
            best_u[a[imp]] = u_new[imp]
            cyc[a[imp]] = 0
        else:
            u_new = (nsat[a] == 0).sum(1)
            best_u[a] = np.minimum(best_u[a], u_new)
        active = np.nonzero(~solved)[0]
        if t % 50 == 0:
            min_u_trace.append((t, float((nsat == 0).sum(1)[~solved].mean()) if (~solved).any() else 0.0))
    info = dict(steps=steps, cost=cost, solved=solved, w_sol=w_sol, t_sol=t_sol, cyc_total=cyc_total,
                revisit=revisit_steps, flips=flips_tot, best_u=best_u, trace=min_u_trace,
                distinct=np.array([len(v) for v in visited]))
    return S, F, info


# --------------------------------------------------------------------------
# CTC_Continuous
# --------------------------------------------------------------------------


def paradox(P, F, ground):
    """pi = (Q(p) - Q_gs) / 8 for amplitudes p (F = p L)."""
    Q = (P * F).sum(1)
    return np.maximum(Q - ground, 0.0) / 8.0, Q


def ctc_continuous(inst, S0, rng, tau=0.15, kappa=0.3, theta=0.5, iters=300, mem=5, amp=0.5, tol=1e-7,
                   anderson=True):
    R, K = S0.shape
    ground = inst.ground
    L = inst.Ls
    cnt = [0.0]
    P = amp * S0.copy()
    P[:, 0] = 1.0

    def G(P):
        F = (L @ P.T).T
        cnt[0] += R * inst.nnz
        pi, Q = paradox(P, F, ground)
        a = np.tanh(pi)[:, None]
        T = np.clip(P - a * (kappa * P + 2.0 * tau * F), -1.0, 1.0)
        T[:, 0] = 1.0
        return T, pi

    DX = np.zeros((R, mem, K))
    DF = np.zeros((R, mem, K))
    ptr = np.zeros(R, dtype=int)
    cnt_hist = np.zeros(R, dtype=int)
    x = P
    g, pi = G(x)
    f = g - x
    res = np.abs(f).max(1)
    res_hist = [res.copy()]
    osc = np.zeros(R, dtype=int)
    conv_it = np.full(R, -1)
    fnorm = np.linalg.norm(f, axis=1)
    for it in range(iters):
        active = res > tol
        if not active.any():
            break
        beta = theta
        xn = x + beta * f
        if anderson and it > 0:
            c = np.minimum(cnt_hist, mem)
            # normal equations on the history (zero padded)
            A = np.einsum("rik,rjk->rij", DF, DF)
            b = np.einsum("rik,rk->ri", DF, f)
            lam = 1e-8 * (np.trace(A, axis1=1, axis2=2) + 1e-12)
            A = A + lam[:, None, None] * np.eye(mem)[None]
            gam = np.linalg.solve(A, b[..., None])[..., 0]
            gam = np.where((np.arange(mem)[None] < c[:, None]), gam, 0.0)
            xn = xn - np.einsum("ri,rik->rk", gam, DX + beta * DF)
            cnt[0] += R * (K * mem * mem + mem**3 + 2 * K * mem)
        xn = np.clip(xn, -1.0, 1.0)
        xn[:, 0] = 1.0
        xn = np.where(active[:, None], xn, x)
        gn, pin = G(xn)
        fn = gn - xn
        resn = np.abs(fn).max(1)
        fnn = np.linalg.norm(fn, axis=1)
        # safeguard: residual blow-up -> reset the history of that row and fall back to the damped step
        bad = (fnn > 2.0 * fnorm + 1e-12) & active
        if bad.any():
            cnt_hist[bad] = 0
            DX[bad] = 0.0
            DF[bad] = 0.0
            xs = np.clip(x + theta * f, -1.0, 1.0)
            xs[:, 0] = 1.0
            gs, _ = G(xs)
            fs = gs - xs
            xn[bad], fn[bad], resn[bad], fnn[bad] = xs[bad], fs[bad], np.abs(fs).max(1)[bad], np.linalg.norm(fs, axis=1)[bad]
        osc += ((fnn > fnorm) & active).astype(int)
        slot = ptr % mem
        DX[np.arange(R), slot] = np.where(active[:, None], xn - x, DX[np.arange(R), slot])
        DF[np.arange(R), slot] = np.where(active[:, None], fn - f, DF[np.arange(R), slot])
        ptr = np.where(active, ptr + 1, ptr)
        cnt_hist = np.where(active, np.minimum(cnt_hist + 1, mem), cnt_hist)
        newly = (resn <= tol) & (conv_it < 0)
        conv_it[newly] = it + 1
        x, f, res, fnorm = xn, fn, resn, fnn
        res_hist.append(res.copy())
    # rounding and the discrete paradox filter
    sv = np.where(x[:, 1:] >= 0, 1.0, -1.0)
    S = np.ones((R, K))
    S[:, 1:] = sv
    F = S @ inst.L
    S[:, inst.anc] = np.where(F[:, inst.anc] > 0, -1.0, 1.0)
    F = S @ inst.L
    cnt[0] += 2 * R * inst.nnz
    Qr = q_of(S, F)
    info = dict(res=res, conv_it=conv_it, osc=osc, cost=cnt[0], Qround=Qr, pi_final=pi, x=x,
                its=len(res_hist) - 1)
    return S, F, info


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------


def bench_instance(N, it, R, W, disc, cont, seed=SEED, memory_ablation=True):
    f, rng_inst = make_formula("uniform", seed, N, it, ALPHA)
    inst = prep(Inst(f))
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    ground = inst.ground
    rec = {}

    def polish(S, F, tag):
        S = S.copy()
        Q, c_stage, c_gnn = run_pipeline(S, inst, "chain_LN", W, np.random.default_rng([seed, N, it, 31]),
                                         np.random.default_rng([seed, N, it, 32]))
        ok = Q == ground
        for r in np.nonzero(ok)[0]:
            assert satisfies(S[r], inst)
        return ok, c_stage

    # ---- discrete ----
    variants = {"ctc_disc": dict(memory=True, eta=disc["eta"]), }
    if memory_ablation:
        variants["walk"] = dict(memory=False, eta=0.0)
    for name, kw in variants.items():
        t0 = time.time()
        rng = np.random.default_rng([seed, N, it, 21 if name == "ctc_disc" else 22])
        S, F, info = ctc_discrete(inst, S0, rng, eta=kw["eta"], noise=disc["noise"], smax=disc["smax_per_n"] * N,
                                  memory=kw["memory"])
        ok_dyn = info["solved"]
        Qd = q_of(S, F)
        assert np.all(Qd[ok_dyn] == ground) and all(satisfies(S[r], inst) for r in np.nonzero(ok_dyn)[0])
        assert np.all(Qd >= ground - 1e-9)
        if disc["polish"]:
            ok, c_pol = polish(S, F, name)
        else:
            ok, c_pol = ok_dyn, 0.0
        w_dyn = float(info["cost"].mean())
        rec[name] = dict(
            p=float(ok.mean()), p_dyn=float(ok_dyn.mean()), work=w_dyn + c_pol / R, w_dyn=w_dyn, w_polish=c_pol / R,
            w_sol=[None if not np.isfinite(w) else float(w) for w in info["w_sol"]], cost_end=[float(c) for c in info["cost"]],
            t_sol=[int(x) for x in info["t_sol"]], steps_mean=float(info["steps"].mean()),
            revisit_frac=float((info["revisit"] / np.maximum(info["steps"], 1)).mean()),
            cyc_total=float(info["cyc_total"].mean()), distinct_frac=float((info["distinct"] / np.maximum(info["steps"] + 1, 1)).mean()),
            flips_per_step=float((info["flips"] / np.maximum(info["steps"], 1)).mean()),
            best_u_mean=float(info["best_u"][~ok_dyn].mean()) if (~ok_dyn).any() else 0.0,
            t=time.time() - t0)
    # ---- continuous ----
    for name, an in ((("ctc_cont", True),) + ((("ctc_damped", False),) if N <= 30 else ()) if cont is not None else ()):
        t0 = time.time()
        kw = dict(cont)
        kw["anderson"] = an
        S, F, info = ctc_continuous(inst, S0, np.random.default_rng([seed, N, it, 23]), **kw)
        Qr = info["Qround"]
        ok_dyn = Qr == ground
        for r in np.nonzero(ok_dyn)[0]:
            assert satisfies(S[r], inst)
        conv = info["conv_it"] >= 0
        # discrete filter on the converged continuous points: T(s) = s  <=>  Q = Q_gs
        filt_pass = conv & ok_dyn
        ok, c_pol = polish(S, F, name)
        rec[name] = dict(
            p=float(ok.mean()), p_dyn=float(ok_dyn.mean()), work=(info["cost"] + c_pol) / R, w_dyn=info["cost"] / R,
            w_polish=c_pol / R, conv_frac=float(conv.mean()), conv_true=float(filt_pass.sum()), conv_false=float((conv & ~ok_dyn).sum()),
            false_fixed_frac=float((conv & ~ok_dyn).sum() / max(conv.sum(), 1)), its=int(info["its"]),
            osc_mean=float(info["osc"].mean()), conv_it_mean=float(info["conv_it"][conv].mean()) if conv.any() else 0.0,
            res_median=float(np.median(info["res"])), t=time.time() - t0)
    return rec


def cmd_run(args):
    W = load_weights()
    disc = dict(DISC)
    disc.update(eta=args.eta, noise=args.noise, smax_per_n=args.smax)
    cont = dict(CONT)
    cont.update(tau=args.tau, kappa=args.kappa, amp=args.amp, iters=args.iters)
    os.makedirs(OUT, exist_ok=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"ctc_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        if os.path.exists(path):
            with open(path) as fh:
                recs = json.load(fh)["recs"]
        t0 = time.time()
        for it in range(args.it0 + len(recs), args.it1):
            recs.append(bench_instance(N, it, args.R, W, disc, cont, seed=args.seed, memory_ablation=not args.no_ablation))
            with open(path, "w") as fh:
                json.dump(dict(N=N, R=args.R, it0=args.it0, disc=disc, cont=cont, recs=recs), fh)
            if it == args.it0 or (it + 1) % 5 == 0:
                print(N, it, f"{time.time() - t0:.0f}s", {k: (round(v["p"], 3), round(v["p_dyn"], 3)) for k, v in recs[-1].items()}, flush=True)


def cmd_tune(args):
    W = load_weights()
    res = []
    for N in [int(x) for x in args.Ns.split(",")]:
        for eta in [float(e) for e in args.etas.split(",")]:
            for noise in [float(e) for e in args.noises.split(",")]:
                disc = dict(DISC)
                disc.update(eta=eta, noise=noise, smax_per_n=args.smax)
                ps, ws = [], []
                for it in range(args.it0, args.it1):
                    r = bench_instance(N, it, args.R, W, dict(disc, polish=False), None, seed=7000, memory_ablation=False)
                    ps.append(r["ctc_disc"]["p_dyn"])
                    ws.append(r["ctc_disc"]["work"])
                res.append(dict(N=N, eta=eta, noise=noise, p=float(np.mean(ps)), work=float(np.mean(ws))))
                print(res[-1], flush=True)
    with open(os.path.join(OUT, "ctc_tune_disc.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_tune_cont(args):
    W = load_weights()
    res = []
    for N in [int(x) for x in args.Ns.split(",")]:
        for tau in [float(x) for x in args.taus.split(",")]:
            for kappa in [float(x) for x in args.kappas.split(",")]:
                for amp in [float(x) for x in args.amps.split(",")]:
                    cont = dict(CONT, tau=tau, kappa=kappa, amp=amp, iters=args.iters)
                    ps, pd, cv, ff, wk = [], [], [], [], []
                    for it in range(args.it0, args.it1):
                        f, rng_inst = make_formula("uniform", 7000, N, it, ALPHA)
                        inst = prep(Inst(f))
                        S0 = rng_inst.choice([-1.0, 1.0], size=(args.R, inst.K))
                        S, F, info = ctc_continuous(inst, S0, np.random.default_rng(5), **cont)
                        ok = info["Qround"] == inst.ground
                        conv = info["conv_it"] >= 0
                        pd.append(ok.mean())
                        cv.append(conv.mean())
                        ff.append((conv & ~ok).sum() / max(conv.sum(), 1))
                        wk.append(info["cost"] / args.R)
                    res.append(dict(N=N, tau=tau, kappa=kappa, amp=amp, p_dyn=float(np.mean(pd)), conv=float(np.mean(cv)),
                                    false_frac=float(np.mean(ff)), work=float(np.mean(wk))))
                    print(res[-1], flush=True)
    with open(os.path.join(OUT, "ctc_tune_cont.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def load_records(prefix, N):
    recs = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"ctc_{prefix}_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                recs += json.load(fh)["recs"]
    return recs


def load_hybrid(N):
    out = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"hybrid_hy_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                d = json.load(fh)
            for k, r in enumerate(d["recs"]):
                out[d["it0"] + k] = r
    return out


def curve_stats(recs, name):
    """Restart analysis of a discrete variant from the per-start cost to the fixed point: for every cutoff W the success
    fraction P(W) and mean cost min(w_sol, W); returns the best W* = argmin mean-cost / P."""
    ws = np.array([[np.inf if w is None else w for w in r[name]["w_sol"]] for r in recs])
    ce = np.array([r[name]["cost_end"] for r in recs])
    cands = np.unique(np.concatenate([ws[np.isfinite(ws)].ravel(), ce.ravel()]))
    cands = cands[cands > 0]
    if len(cands) > 400:
        cands = np.quantile(cands, np.linspace(0, 1, 400))
    best = (np.inf, None, None, None)
    for Wc in cands:
        P = (ws <= Wc).mean()
        if P <= 0:
            continue
        cost = np.minimum(ws, Wc).mean()
        if cost / P < best[0]:
            best = (cost / P, float(Wc), float(P), float(cost))
    return dict(wps_best=best[0], W_star=best[1], P_star=best[2], work_star=best[3])


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_records(args.out, N)
        if not recs:
            continue
        hy = load_hybrid(N)
        ids = list(range(len(recs)))
        row = dict(N=N, inst=len(recs))
        for k in recs[0]:
            P = np.array([r[k]["p"] for r in recs])
            Pd = np.array([r[k]["p_dyn"] for r in recs])
            Wk = np.array([r[k]["work"] for r in recs])
            d = dict(p=float(P.mean()), p_sem=float(P.std() / np.sqrt(len(recs))), p_dyn=float(Pd.mean()), work=float(Wk.mean()),
                     work_per_success=float(Wk.mean() / max(P.mean(), 1e-12)), frac_solved=float((P > 0).mean()),
                     work_dyn=float(np.mean([r[k]["w_dyn"] for r in recs])),
                     work_per_success_dyn=float(np.mean([r[k]["w_dyn"] for r in recs]) / max(Pd.mean(), 1e-12)))
            for key in recs[0][k]:
                if key in ("w_sol", "cost_end", "t_sol", "p", "p_dyn", "work", "w_dyn"):
                    continue
                d[key] = float(np.mean([r[k][key] for r in recs]))
            if all(i in hy for i in ids):
                for base in ("chain_LN", "spec_ncguided", "nc_guided"):
                    Pb = np.array([hy[i][base]["p"] for i in ids])
                    Wb = np.array([hy[i][base]["work"] for i in ids])
                    pr = restart_p(Pb, Wb, Wk)
                    diff = P - pr
                    dp = P - Pb
                    d[f"dP_vs_{base}"] = [float(dp.mean()), float(dp.std() / np.sqrt(len(ids)))]
                    d[f"gain_vs_{base}"] = [float(diff.mean()), float(diff.std() / np.sqrt(len(ids)))]
                    d[f"{base}_p"] = float(Pb.mean())
                    d[f"{base}_wps"] = float(Wb.mean() / max(Pb.mean(), 1e-12))
            if k in ("ctc_disc", "walk"):
                d["curve"] = curve_stats(recs, k)
            row[k] = d
        rows.append(row)
        print(N, len(recs), {k: (round(v["p"], 4), round(v["p_dyn"], 4), "%.2e" % v["work_per_success"]) for k, v in row.items() if isinstance(v, dict)})
    with open(os.path.join(OUT, f"ctc_{args.out}_agg.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def cmd_fit(args):
    src = dict((int(a), b) for a, b in (x.split(":") for x in args.src.split(",")))
    data = {N: load_records(pref, N) for N, pref in src.items()}
    Ns = sorted(data)
    rng = np.random.default_rng(1)
    out = {}
    for meth in [k for k in data[Ns[-1]][0]]:
        out[meth] = {}
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in Ns if lo <= N <= hi]
            if len(sel) < 3:
                continue

            def est(idx):
                Pm = np.array([np.mean([data[N][i][meth]["p"] for i in idx[N]]) for N in sel])
                if (Pm <= 0).any():
                    return np.nan, np.nan, 0, 0
                wts = np.array([max(Pm[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), Pm, wts)

            xi, g, _, _ = est({N: np.arange(len(data[N])) for N in sel})
            bs = np.array([est({N: rng.integers(0, len(data[N]), len(data[N])) for N in sel})[:2] for _ in range(300)])
            bx = np.minimum(bs[:, 0], 1e3)
            out[meth][f"{lo}-{hi}"] = dict(xi=float(xi), xi_lo=float(np.nanpercentile(bx, 16)), xi_hi=float(np.nanpercentile(bx, 84)),
                                         gamma=float(g))
        Pm = {N: float(np.mean([r[meth]["p"] for r in data[N]])) for N in Ns}
        Wm = {N: float(np.mean([r[meth]["work"] for r in data[N]])) for N in Ns}
        out[meth]["P"] = Pm
        out[meth]["work_per_success"] = {N: Wm[N] / max(Pm[N], 1e-12) for N in Ns}
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in Ns if lo <= N <= hi and Pm[N] > 0]
            if len(sel) >= 3:
                out[meth][f"cost_slope_{lo}-{hi}"] = float(np.polyfit(sel, [np.log(out[meth]["work_per_success"][N]) for N in sel], 1)[0])
    with open(os.path.join(OUT, f"ctc_{args.tag}_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for meth, d in out.items():
        print(meth)
        for k, v in d.items():
            print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)


def cmd_selftest(args):
    W = load_weights()
    f, rng_inst = make_formula("uniform", SEED, 20, 0, ALPHA)
    inst = prep(Inst(f))
    rng = np.random.default_rng(0)
    S0 = rng_inst.choice([-1.0, 1.0], size=(200, inst.K))
    F0 = S0 @ inst.L
    S1 = teleport(S0, F0, inst, rng)
    Q0 = q_of(S0, F0)
    # paradox: every state with Q > Q_gs moves
    assert np.all((Q0 > inst.ground) <= np.any(S1 != S0, axis=1))
    assert np.all(Q0 > inst.ground)
    # fixed point: a ground state is unchanged; build one by solving with the pipeline
    S = S0.copy()
    Q, _, _ = run_pipeline(S, inst, "chain_LN", W, np.random.default_rng(1), np.random.default_rng(2))
    g = S[Q == inst.ground]
    assert len(g) > 0
    Fg = g @ inst.L
    assert np.array_equal(teleport(g, Fg, inst, rng), g)
    # discrete / continuous solvers: every reported solution passes the filter
    rec = bench_instance(20, 0, 30, W, DISC, CONT)
    assert all(0.0 <= v["p"] <= 1.0 for v in rec.values())
    print("selftest OK", {k: (round(v["p"], 2), round(v["p_dyn"], 2)) for k, v in rec.items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--Ns", default="20,30")
    r.add_argument("--it0", type=int, default=0)
    r.add_argument("--it1", type=int, default=60)
    r.add_argument("--R", type=int, default=100)
    r.add_argument("--eta", type=float, default=DISC["eta"])
    r.add_argument("--noise", type=float, default=DISC["noise"])
    r.add_argument("--smax", type=int, default=DISC["smax_per_n"])
    r.add_argument("--tau", type=float, default=CONT["tau"])
    r.add_argument("--kappa", type=float, default=CONT["kappa"])
    r.add_argument("--amp", type=float, default=CONT["amp"])
    r.add_argument("--iters", type=int, default=CONT["iters"])
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--no-ablation", action="store_true", dest="no_ablation")
    r.add_argument("--out", default="ctc")
    r.set_defaults(fn=cmd_run)
    t = sub.add_parser("tune")
    t.add_argument("--Ns", default="30,50")
    t.add_argument("--it0", type=int, default=0)
    t.add_argument("--it1", type=int, default=6)
    t.add_argument("--R", type=int, default=50)
    t.add_argument("--etas", default="0,0.25,0.5,1.0")
    t.add_argument("--noises", default="0.1,0.3,0.5")
    t.add_argument("--smax", type=int, default=200)
    t.set_defaults(fn=cmd_tune)
    tc = sub.add_parser("tunec")
    tc.add_argument("--Ns", default="30")
    tc.add_argument("--it0", type=int, default=0)
    tc.add_argument("--it1", type=int, default=6)
    tc.add_argument("--R", type=int, default=50)
    tc.add_argument("--taus", default="0.05,0.15,0.3")
    tc.add_argument("--kappas", default="0.1,0.3,0.6")
    tc.add_argument("--amps", default="0.3,0.7")
    tc.add_argument("--iters", type=int, default=300)
    tc.set_defaults(fn=cmd_tune_cont)
    a = sub.add_parser("agg")
    a.add_argument("--Ns", default="20,30,50,70,100")
    a.add_argument("--out", default="ctc")
    a.set_defaults(fn=cmd_agg)
    f = sub.add_parser("fit")
    f.add_argument("--src", default="20:ctc,30:ctc,50:ctc,70:ctc,100:ctc")
    f.add_argument("--windows", default="30-100,50-100")
    f.add_argument("--tag", default="ctc")
    f.set_defaults(fn=cmd_fit)
    s = sub.add_parser("selftest")
    s.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
