#!/usr/bin/env python3
"""Ideal-fluid (Euler) reductions on the 3-SAT vortex-link problem.

Two finite-dimensional reductions of the Euler equations, integrated with RK4 and monitored for their
conserved quantities:

* Euler_Triad     Euler-Arnold system  x_i' = sum_{j,k} C_ijk x_j x_k  whose structure constants come from the
                  clauses: the three variables of every clause form a Waleffe helical triad
                      x_a' = (d_b - d_c) x_b x_c,  x_b' = (d_c - d_a) x_c x_a,  x_c' = (d_a - d_b) x_a x_b,
                  d_v = polarity of variable v (the "helicity sign"), so that both the energy E = sum x^2 and the
                  helicity H = sum d_v x_v^2 are first integrals.  Optional weak selector: the tangential (energy
                  preserving) gradient of the smooth unsatisfied-clause count U(x) = sum_t prod_i (1 - s_i x_i)/2.
* Euler_DoubleBracket   Brockett isospectral flow  H' = [H,[H,N]],  H = Theta^T L Theta,  Theta' = Theta [H,N]
                  (the Euler-Arnold flow on the linking matrix); the leading columns of Theta transport towards the
                  lowest eigenvectors of the link matrix, from which spin configurations are sampled.

Sub-commands: validate | tune | run | agg | fit | selftest.  Cost unit `work` as in chain_reconnection.py
(candidate evaluations; 1 MAC of the ODE integration or of the sampling = 1 unit, as for the network in §12).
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
from chain_reconnection import CMAX_MICRO, Inst  # noqa: E402
from fractal_vortex import _fit_window, make_formula  # noqa: E402
from neural_chain import load_weights, run_nchain  # noqa: E402
from reconnection_solver import OUT, run_m1  # noqa: E402

SEED = 4000

# --------------------------------------------------------------------------
# RK4
# --------------------------------------------------------------------------


def rk4(f, x, dt):
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


# --------------------------------------------------------------------------
# Euler_Triad
# --------------------------------------------------------------------------


class TriadNet:
    """Clause triads  (a,b,c) with weights alpha = (d_b-d_c, d_c-d_a, d_a-d_b)  (sum alpha = 0)."""

    def __init__(self, n, V, sg, jitter=0.2):
        """V: (m,3) variable indices 0..n-1;  sg: (m,3) literal signs."""
        self.n, self.m = n, len(V)
        pol = np.zeros(n)
        deg = np.zeros(n)
        np.add.at(pol, V.ravel(), sg.ravel())
        np.add.at(deg, V.ravel(), 1.0)
        d = pol / np.maximum(deg, 1.0) + jitter * ((np.arange(n) * 0.6180339887498949) % 1.0 - 0.5)
        self.d = d
        self.A, self.B, self.C = V[:, 0], V[:, 1], V[:, 2]
        a, b, c = d[V[:, 0]], d[V[:, 1]], d[V[:, 2]]
        self.al = np.stack([b - c, c - a, a - b], 1)  # (m,3)
        self.sg = sg
        m = self.m
        t = np.arange(m)
        rows = np.concatenate([self.A, self.B, self.C])
        cols = np.concatenate([t, m + t, 2 * m + t])
        self.P3 = sp.csr_matrix((np.ones(3 * m), (rows, cols)), shape=(n, 3 * m))
        self.macs_rhs = 6.0 * m
        self.macs_sel = 9.0 * m

    def triad_rhs(self, X):
        xa, xb, xc = X[:, self.A], X[:, self.B], X[:, self.C]
        Z = np.concatenate([self.al[:, 0] * xb * xc, self.al[:, 1] * xc * xa, self.al[:, 2] * xa * xb], axis=1)
        return (self.P3 @ Z.T).T

    def unsat(self, X):
        fa = 0.5 * (1 - self.sg[:, 0] * X[:, self.A])
        fb = 0.5 * (1 - self.sg[:, 1] * X[:, self.B])
        fc = 0.5 * (1 - self.sg[:, 2] * X[:, self.C])
        return (fa * fb * fc).sum(1)

    def grad_unsat(self, X):
        sa, sb, sc = self.sg[:, 0], self.sg[:, 1], self.sg[:, 2]
        fa = 0.5 * (1 - sa * X[:, self.A])
        fb = 0.5 * (1 - sb * X[:, self.B])
        fc = 0.5 * (1 - sc * X[:, self.C])
        Z = np.concatenate([-0.5 * sa * fb * fc, -0.5 * sb * fc * fa, -0.5 * sc * fa * fb], axis=1)
        return (self.P3 @ Z.T).T

    def rhs(self, X, eps=0.0, scale=1.0):
        out = scale * self.triad_rhs(X) if scale else np.zeros_like(X)
        if eps:
            g = self.grad_unsat(X)
            proj = (X * g).sum(1, keepdims=True) / np.maximum((X * X).sum(1, keepdims=True), 1e-300)
            out = out - eps * (g - proj * X)
        return out

    def energy(self, X):
        return (X * X).sum(1)

    def helicity(self, X):
        return (X * X * self.d[None]).sum(1)

    def integrate(self, X, T, dt, eps=0.0, scale=1.0, record=None):
        steps = int(round(T / dt))
        X = X.copy()
        for k in range(steps):
            X = rk4(lambda Y: self.rhs(Y, eps, scale), X, dt)
            if record is not None:
                record(k + 1, X)
        return X, steps

    def macs_step(self, eps=0.0, scale=1.0):
        per = (self.macs_rhs if scale else 0.0) + (self.macs_sel if eps else 0.0)
        return 4 * per + 10.0 * self.n


def net_from_inst(inst):
    return TriadNet(inst.n, inst.var - 1, inst.sg)


# --------------------------------------------------------------------------
# Euler_DoubleBracket (Brockett flow)
# --------------------------------------------------------------------------


def brockett_nu(K, q):
    return (np.arange(K) >= q).astype(float)


def brockett_flow(L, nu, T, dt, tol=0.0, q=None, check_every=25):
    """Integrate H' = [H,[H,N]], Theta' = Theta [H,N] (N = diag nu).  Returns Theta, H, steps."""
    K = len(L)
    scale = float(np.max(np.abs(np.linalg.eigvalsh(L))))
    H = L.astype(float) / scale
    Th = np.eye(K)
    dn = nu[None, :] - nu[:, None]

    def rhs(H, Th):
        Om = H * dn
        return H @ Om - Om @ H, Th @ Om

    steps = int(round(T / dt))
    done = 0
    for k in range(steps):
        a1, b1 = rhs(H, Th)
        a2, b2 = rhs(H + 0.5 * dt * a1, Th + 0.5 * dt * b1)
        a3, b3 = rhs(H + 0.5 * dt * a2, Th + 0.5 * dt * b2)
        a4, b4 = rhs(H + dt * a3, Th + dt * b3)
        H = H + dt * (a1 + 2 * a2 + 2 * a3 + a4) / 6.0
        Th = Th + dt * (b1 + 2 * b2 + 2 * b3 + b4) / 6.0
        done = k + 1
        if tol and q and done % check_every == 0:
            if np.linalg.norm(H[:q, q:]) < tol:
                break
    return Th, H * scale, done


def brockett_macs(K, steps):
    return steps * 12.0 * K**3


# --------------------------------------------------------------------------
# configurations <-> states
# --------------------------------------------------------------------------


def gauge_vars(S, inst):
    return S[:, 1 : 1 + inst.n] * S[:, :1]


def round_state(Xv, inst, ref_vars):
    """sign of the variable amplitudes (ties keep the reference value); ancillas best-respond (gauge s_0 = +1)."""
    R = len(Xv)
    sv = np.where(Xv > 0, 1.0, np.where(Xv < 0, -1.0, ref_vars))
    S = np.ones((R, inst.K))
    S[:, 1 : 1 + inst.n] = sv
    L = inst.L
    anc = inst.anc
    h = S @ L[:, anc]
    S[:, anc] = np.where(h > 0, -1.0, 1.0)
    return S


def q_of(S, F):
    return (S * F).sum(1)


# --------------------------------------------------------------------------
# kicks (protocol B)
# --------------------------------------------------------------------------

KICKS = {
    "kick_flip": dict(kind="flip", frac=0.10),
    "euler_triad": dict(kind="triad", eps=0.0, scale=1.0),
    "euler_sel": dict(kind="triad", eps=0.5, scale=1.0),
    "grad_only": dict(kind="triad", eps=0.5, scale=0.0),
}
DEF_TIMES = (0.3, 0.4, 0.5)
DEF_DT = 0.01
DEF_NOISE = 0.1


def make_snapshots(S, inst, net, cfg, rng, times, dt, noise):
    """Candidate configurations (R, ns, K), per-start MACs of the integration, mean Hamming fractions."""
    R, n = len(S), inst.n
    ref = gauge_vars(S, inst)
    ns = len(times)
    out = np.zeros((R, ns, inst.K))
    macs = 0.0
    ham = []
    if cfg["kind"] == "flip":
        for j in range(ns):
            Xv = ref.copy()
            k = max(1, int(round(cfg["frac"] * n)))
            idx = np.argsort(rng.random((R, n)), axis=1)[:, :k]
            Xv[np.arange(R)[:, None], idx] *= -1
            out[:, j] = round_state(Xv, inst, ref)
            ham.append(float(np.mean(Xv != ref)))
        return out, 0.0, ham, None
    X = ref + noise * rng.standard_normal(ref.shape)
    e0, h0 = net.energy(X), net.helicity(X)
    t_prev = 0.0
    for j, T in enumerate(times):
        X, steps = net.integrate(X, T - t_prev, dt, cfg["eps"], cfg["scale"])
        macs += steps * net.macs_step(cfg["eps"], cfg["scale"])
        t_prev = T
        out[:, j] = round_state(X, inst, ref)
        ham.append(float(np.mean(np.sign(X) != ref)))
    drift = dict(dE=float(np.max(abs(net.energy(X) - e0) / e0)), dH=float(np.max(abs(net.helicity(X) - h0) / np.maximum(abs(h0), 1.0))))
    return out, macs, ham, drift


def polish(S, inst, rng, W, cnt):
    """M1 followed by chain_LN on every row (in place); returns Q."""
    F = S @ inst.L
    cnt[0] += float(S.size and len(S) * inst.nnz)
    run_m1(S, F, inst.L, rng, cmax=CMAX_MICRO, counter=cnt)
    sc, gc = [0.0], [0.0]
    run_nchain(S, F, inst, rng, "chain_LN", W, cnt, sc, gc)
    return q_of(S, F)


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------

B_VARIANTS = ("kick_flip", "euler_triad", "euler_sel", "grad_only")
A_VARIANTS = ("brockett", "spectral", "spectral_br", "polarity", "polw", "ancconst")


def bench_instance(N, it, R, alpha, variants, W, hp):
    f, rng_inst = make_formula("uniform", SEED, N, it, alpha)
    inst = Inst(f)
    inst.nnz = float((inst.L != 0).sum())
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    rng_alg = np.random.default_rng([SEED, N, it, 1])
    L, ground = inst.L, inst.ground
    S1, F1 = S0.copy(), S0 @ L
    cnt1 = [0.0]
    t0 = time.time()
    run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO, counter=cnt1)
    w1 = cnt1[0] / R
    S2, F2 = S1.copy(), F1.copy()
    cnt2, sc, gc = [0.0], [0.0], [0.0]
    run_nchain(S2, F2, inst, np.random.default_rng([SEED, N, it, 2]), "chain_LN", W, cnt2, sc, gc)
    Q2 = q_of(S2, F2)
    Q1 = q_of(S1, F1)
    rec = dict(m1=dict(p=float((Q1 == ground).mean()), work=w1),
               chain_LN=dict(p=float((Q2 == ground).mean()), work=w1 + cnt2[0] / R, t=time.time() - t0))
    net = net_from_inst(inst)
    unsolved = np.nonzero(Q2 != ground)[0]
    times = tuple(hp.get("times", DEF_TIMES))
    dt = hp.get("dt", DEF_DT)
    for v in variants:
        t0 = time.time()
        if v in B_VARIANTS:
            cfg = dict(KICKS[v])
            for k in ("frac", "eps"):
                if k in hp.get(v, {}):
                    cfg[k] = hp[v][k]
            rng_e = np.random.default_rng([SEED, N, it, 5])
            solved = np.zeros(R, dtype=bool)
            solved[Q2 == ground] = True
            stage, stage_macs, ham, q_before, drift = 0.0, 0.0, [], [], None
            if len(unsolved):
                cand, macs, ham, drift = make_snapshots(S2[unsolved], inst, net, cfg, rng_e, times, dt, hp.get("noise", DEF_NOISE))
                Ru, ns = cand.shape[:2]
                Sb = cand.reshape(Ru * ns, inst.K).copy()
                cnt = [0.0]
                q_before = float(np.mean(q_of(Sb, Sb @ L) - ground))
                Qb = polish(Sb, inst, np.random.default_rng([SEED, N, it, 6]), W, cnt)
                hit = (Qb == ground).reshape(Ru, ns).any(1)
                solved[unsolved] |= hit
                stage = cnt[0] / Ru + macs
                stage_macs = macs
            rec[v] = dict(p=float(solved.mean()), work=rec["chain_LN"]["work"] + stage, stage=stage, stage_macs=stage_macs,
                          n_unsolved=int(len(unsolved)), ham=ham, drift=drift, q_before=q_before, t=time.time() - t0)
        elif v in A_VARIANTS:
            rng_e = np.random.default_rng([SEED, N, it, 7])
            q, tau, T, bdt = hp.get("q", 4), hp.get("tau", 1.0), hp.get("T", 12.0), hp.get("bdt", 0.05)
            if v == "polw":
                pol = np.zeros(inst.n)
                np.add.at(pol, (inst.var - 1).ravel(), inst.sg.ravel())
                beta = hp.get("beta", 1.0)
                u = rng_e.random((R, inst.n))
                noise = np.log(u / (1 - u)) / max(beta, 1e-9)
                Sa = round_state(pol[None, :] + noise, inst, np.ones((R, inst.n)))
                y = np.zeros(inst.K)
                y[0] = hp.get("y0", 20.0)
                y[1 : 1 + inst.n] = pol
                h = inst.L[inst.anc] @ y
                Sa[:, inst.anc] = np.where(h > 0, -1.0, 1.0)[None, :]
                cnt = [0.0]
                Qa = polish(Sa, inst, np.random.default_rng([SEED, N, it, 8]), W, cnt)
                rec[v] = dict(p=float((Qa == ground).mean()), work=(cnt[0] + R * inst.m * 3) / R, oneoff=0.0, steps=0, t=time.time() - t0)
                continue
            if v == "ancconst":
                Sa = round_state(rng_e.choice([-1.0, 1.0], size=(R, inst.n)), inst, np.ones((R, inst.n)))
                y = np.zeros(inst.K)
                y[0] = 1.0
                h = inst.L[inst.anc] @ y
                Sa[:, inst.anc] = np.where(h > 0, -1.0, 1.0)[None, :]
                cnt = [0.0]
                Qa = polish(Sa, inst, np.random.default_rng([SEED, N, it, 8]), W, cnt)
                rec[v] = dict(p=float((Qa == ground).mean()), work=(cnt[0] + R * inst.m) / R, oneoff=0.0, steps=0, t=time.time() - t0)
                continue
            if v == "polarity":
                pol = np.zeros(inst.n)
                np.add.at(pol, (inst.var - 1).ravel(), inst.sg.ravel())
                beta = hp.get("beta", 1.0)
                u = rng_e.random((R, inst.n))
                noise = np.log(u / (1 - u)) / max(beta, 1e-9)
                Sa = round_state(pol[None, :] + noise, inst, np.ones((R, inst.n)))
                cnt = [0.0]
                Qa = polish(Sa, inst, np.random.default_rng([SEED, N, it, 8]), W, cnt)
                inst_p = np.array([float((Qa == ground).mean())])
                rec[v] = dict(p=float(inst_p[0]), work=(cnt[0] + R * inst.m * 3) / R, oneoff=0.0, steps=0, t=time.time() - t0)
                continue
            if v == "brockett":
                nu = brockett_nu(inst.K, q)
                Th, H, steps = brockett_flow(L, nu, T, bdt, tol=hp.get("tol", 1e-3), q=q)
                oneoff = brockett_macs(inst.K, steps)
                lam = np.diag(H)[:q]
                Vq = Th[:, :q]
            else:  # spectral, spectral_br
                lam_all, U = np.linalg.eigh(L)
                oneoff = 9.0 * inst.K**3
                steps = 0
                lam, Vq = lam_all[:q], U[:, :q]
            wts = np.exp(-(lam - lam.min()) / max(tau, 1e-9))
            G = rng_e.standard_normal((R, q)) * wts[None]
            Vs = G @ Vq.T
            if v == "spectral_br":
                Sa = round_state(Vs[:, 1 : 1 + inst.n] * np.where(Vs[:, :1] >= 0, 1.0, -1.0), inst, np.ones((R, inst.n)))
            else:
                Sa = np.where(Vs >= 0, 1.0, -1.0)
            cnt = [0.0]
            Qa = polish(Sa, inst, np.random.default_rng([SEED, N, it, 8]), W, cnt)
            rec[v] = dict(p=float((Qa == ground).mean()), work=(cnt[0] + R * q * inst.K) / R, oneoff=oneoff, steps=steps,
                          t=time.time() - t0)
    return rec


def cmd_run(args):
    W = load_weights()
    hp = json.loads(args.hp) if args.hp else {}
    variants = [v for v in args.variants.split(",") if v and v != "none"]
    os.makedirs(OUT, exist_ok=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"euler_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        t0 = time.time()
        for it in range(args.it0, args.it1):
            recs.append(bench_instance(N, it, args.R, args.alpha, variants, W, hp))
            with open(path, "w") as fh:
                json.dump(dict(N=N, R=args.R, it0=args.it0, hp=hp, recs=recs), fh)
            if it == args.it0 or (it + 1) % 10 == 0:
                print(N, it, f"{time.time() - t0:.0f}s", {k: round(v["p"], 3) for k, v in recs[-1].items()}, flush=True)


def load_records(prefix, N):
    recs = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"euler_{prefix}_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                recs += json.load(fh)["recs"]
    return recs


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_records(args.out, N)
        if not recs:
            continue
        row = dict(N=N, inst=len(recs))
        for k in recs[0]:
            P = np.array([r[k]["p"] for r in recs])
            Wk = np.array([r[k]["work"] for r in recs])
            d = dict(p=float(P.mean()), p_sem=float(P.std() / np.sqrt(len(recs))), work=float(Wk.mean()),
                     work_per_success=float(Wk.mean() / max(P.mean(), 1e-9)))
            if k not in ("m1", "chain_LN"):
                Pl = np.array([r["chain_LN"]["p"] for r in recs])
                Wl = np.array([r["chain_LN"]["work"] for r in recs])
                kk = np.maximum(1.0, Wk / Wl)
                pr = 1 - (1 - Pl) ** kk
                diff = P - pr
                d.update(k_work=float(kk.mean()), p_restart_LN=float(pr.mean()), gain_vs_restart=float(diff.mean()),
                         gain_sem=float(diff.std() / np.sqrt(len(recs))),
                         gain_vs_LN=float((P - Pl).mean()), gain_vs_LN_sem=float((P - Pl).std() / np.sqrt(len(recs))))
                if "oneoff" in recs[0][k]:
                    d["oneoff"] = float(np.mean([r[k]["oneoff"] for r in recs]))
                if "stage" in recs[0][k]:
                    d["stage"] = float(np.mean([r[k]["stage"] for r in recs]))
                    d["stage_macs"] = float(np.mean([r[k]["stage_macs"] for r in recs]))
                    hams = [r[k]["ham"] for r in recs if r[k]["ham"]]
                    if hams:
                        d["ham"] = [float(x) for x in np.mean(hams, 0)]
            row[k] = d
        rows.append(row)
        print(N, len(recs), {k: (round(v["p"], 4), round(v["work"]), round(v.get("gain_vs_restart", 0), 4)) for k, v in row.items() if isinstance(v, dict)})
    with open(os.path.join(OUT, f"euler_{args.out}_agg.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


# --------------------------------------------------------------------------
# validation of conservation laws
# --------------------------------------------------------------------------


def cmd_validate(args):
    res = {}
    # (a) one rigid-body triad
    V = np.array([[0, 1, 2]])
    sgn = np.array([[1.0, -1.0, 1.0]])
    net = TriadNet(3, V, sgn, jitter=0.5)
    x0 = np.array([[0.7, -0.4, 0.55]])
    for dt in (1e-2, 5e-3, 2.5e-3, 1e-3):
        X, _ = net.integrate(x0, 20.0, dt)
        res[f"triad_dt{dt}"] = dict(dE=float(abs(net.energy(X) - net.energy(x0))[0] / net.energy(x0)[0]),
                                    dH=float(abs(net.helicity(X) - net.helicity(x0))[0] / abs(net.helicity(x0)[0])))
    print("single triad", {k: v for k, v in res.items()})
    # (b) clause network
    for N in [int(x) for x in args.Ns.split(",")]:
        f, rng = make_formula("uniform", SEED, N, 0, args.alpha)
        inst = Inst(f)
        net = net_from_inst(inst)
        X0 = rng.choice([-1.0, 1.0], size=(8, N)) + 0.1 * rng.standard_normal((8, N))
        row = {}
        for dt in (0.02, 0.01, 0.005, 0.0025, 0.00125):
            mx_e, mx_h = 0.0, 0.0

            def rec(k, X, mx=[0.0, 0.0]):
                nonlocal mx_e, mx_h
                mx_e = max(mx_e, float(np.max(abs(net.energy(X) - e0) / e0)))
                mx_h = max(mx_h, float(np.max(abs(net.helicity(X) - h0) / np.maximum(abs(h0), 1.0))))

            e0, h0 = net.energy(X0), net.helicity(X0)
            Xe, steps = net.integrate(X0, args.T, dt, record=rec)
            row[f"dt{dt}"] = dict(dE=mx_e, dH=mx_h, steps=steps)
        res[f"net_N{N}"] = row
        print("network N", N, {k: (f"{v['dE']:.1e}", f"{v['dH']:.1e}") for k, v in row.items()})
        # selector
        e0 = net.energy(X0)
        h0 = net.helicity(X0)
        u0 = net.unsat(X0)
        Xs, _ = net.integrate(X0, args.T, 0.005, eps=0.5)
        res[f"selector_N{N}"] = dict(dE=float(np.max(abs(net.energy(Xs) - e0) / e0)),
                                     dH=float(np.max(abs(net.helicity(Xs) - h0) / np.maximum(abs(h0), 1.0))),
                                     U0=float(u0.mean()), U1=float(net.unsat(Xs).mean()))
        print("  selector eps=0.5:", res[f"selector_N{N}"])
        # divergence of the pure triad field (finite differences of the diagonal of the Jacobian)
        x = X0[:1]
        h = 1e-6
        div = 0.0
        for i in range(min(N, 40)):
            xp, xm = x.copy(), x.copy()
            xp[0, i] += h
            xm[0, i] -= h
            div += (net.triad_rhs(xp)[0, i] - net.triad_rhs(xm)[0, i]) / (2 * h)
        res[f"divergence_N{N}"] = float(div)
        print("  divergence of the triad field (first 40 diagonal entries):", div)
    # (c) Brockett flow
    for N in [int(x) for x in args.bNs.split(",")]:
        f, _ = make_formula("uniform", SEED, N, 0, args.alpha)
        inst = Inst(f)
        L = inst.L
        q = 4
        nu = brockett_nu(inst.K, q)
        row = {}
        for dt in (0.1, 0.05, 0.025):
            Th, H, steps = brockett_flow(L, nu, args.bT, dt)
            ev0, ev1 = np.linalg.eigvalsh(L), np.linalg.eigvalsh(H)
            row[f"dt{dt}"] = dict(
                spectrum=float(np.max(abs(ev0 - ev1))), frob=float(abs((H * H).sum() - (L * L).sum()) / (L * L).sum()),
                trace=float(abs(np.trace(H) - np.trace(L))), orth=float(np.max(abs(Th.T @ Th - np.eye(len(L))))),
                conj=float(np.max(abs(Th.T @ L @ Th - H))), sym=float(np.max(abs(H - H.T))),
                coupling=float(np.linalg.norm(H[:q, q:])), steps=steps)
        # alignment with the eigenvectors
        w, U = np.linalg.eigh(L)
        Th, H, _ = brockett_flow(L, nu, args.bT, 0.05)
        sv = np.linalg.svd(Th[:, :q].T @ U[:, :q], compute_uv=False)
        row["subspace_overlap_min_sv"] = float(sv.min())
        row["lowest_ev"] = [float(x) for x in w[:q]]
        row["diag_H"] = [float(x) for x in np.diag(H)[:q]]
        res[f"brockett_N{N}"] = row
        print("Brockett N", N, {k: v for k, v in row.items()})
    with open(os.path.join(OUT, "euler_validate.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_tune(args):
    """Validation on separate instances (seed 7000): gain over equal-work restarts of chain_LN."""
    global SEED
    SEED = 7000
    W = load_weights()
    N = int(args.Ns)
    variants = [v for v in args.variants.split(",") if v]
    for hp in [json.loads(h) for h in args.hp.split(";")] if args.hp else [{}]:
        recs = [bench_instance(N, it, args.R, args.alpha, variants, W, hp) for it in range(args.it0, args.it1)]
        Pl = np.array([r["chain_LN"]["p"] for r in recs])
        Wl = np.array([r["chain_LN"]["work"] for r in recs])
        print("hp", hp, "chain_LN P", round(Pl.mean(), 4))
        for v in variants:
            P = np.array([r[v]["p"] for r in recs])
            Wk = np.array([r[v]["work"] for r in recs])
            pr = 1 - (1 - Pl) ** np.maximum(1.0, Wk / Wl)
            hams = [r[v].get("ham") for r in recs if r[v].get("ham")]
            print("  ", v, "P", round(P.mean(), 4), "work", round(Wk.mean()), "k", round((Wk / Wl).mean(), 2), "P_restart", round(pr.mean(), 4),
                  "gain", round((P - pr).mean(), 4), "+-", round((P - pr).std() / np.sqrt(len(P)), 4),
                  "ham", np.round(np.mean(hams, 0), 3).tolist() if hams else "-", flush=True)


def cmd_fit(args):
    """ln P = a - N/xi and ln P = c - gamma ln N; --src '20:eu,30:eu,50:euA,...'; bootstrap over instances."""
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
                P = np.array([np.mean([data[N][i][meth]["p"] for i in idx[N]]) for N in sel])
                wts = np.array([max(P[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), P, wts)

            xi, g, re_, rp_ = est({N: np.arange(len(data[N])) for N in sel})
            bs = np.array([est({N: rng.integers(0, len(data[N]), len(data[N])) for N in sel})[:2] for _ in range(300)])
            bx = np.minimum(bs[:, 0], 1e3)
            out[meth][f"{lo}-{hi}"] = dict(xi=float(xi), xi_lo=float(np.percentile(bx, 16)), xi_hi=float(np.percentile(bx, 84)),
                                         gamma=float(g), chi2_exp=re_, chi2_pow=rp_)
        out[meth]["P"] = {N: float(np.mean([r[meth]["p"] for r in data[N]])) for N in Ns}
        out[meth]["inst"] = {N: len(data[N]) for N in Ns}
        out[meth]["work"] = {N: float(np.mean([r[meth]["work"] for r in data[N]])) for N in Ns}
        out[meth]["work_per_success"] = {N: out[meth]["work"][N] / max(out[meth]["P"][N], 1e-9) for N in Ns}
        out[meth]["local"] = {f"{a}-{b}": (b - a) / np.log(out[meth]["P"][a] / out[meth]["P"][b])
                              for a, b in zip(Ns[:-1], Ns[1:]) if out[meth]["P"][a] > 0 and out[meth]["P"][b] > 0
                              and out[meth]["P"][a] != out[meth]["P"][b]}
    with open(os.path.join(OUT, "euler_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for meth, d in out.items():
        print(meth)
        for k, v in d.items():
            print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)


def cmd_lanczos(args):
    """Matvec/MAC cost of an ARPACK (Lanczos) solve for the q lowest eigenpairs of the link matrix."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    out = {}
    for N in [int(x) for x in args.Ns.split(",")]:
        row = {}
        for q in (1, 4):
            costs, errs = [], []
            for it in range(5):
                f, _ = make_formula("uniform", SEED, N, it, args.alpha)
                inst = Inst(f)
                Ls = sp.csr_matrix(inst.L)
                cnt = [0]

                def mv(v):
                    cnt[0] += 1
                    return Ls @ v

                op = LinearOperator(Ls.shape, matvec=mv, dtype=float)
                w, V = eigsh(op, k=q, which="SA", tol=1e-8)
                ncv = min(inst.K, max(2 * q + 1, 20))
                costs.append(cnt[0] * (Ls.nnz + ncv * inst.K))
                w0, U = np.linalg.eigh(inst.L)
                errs.append(float(np.linalg.svd(V.T @ U[:, :q], compute_uv=False).min()))
            row[f"q{q}"] = dict(macs=float(np.mean(costs)), overlap_min=float(np.min(errs)), matvecs=float(np.mean(costs) / (Ls.nnz + ncv * inst.K)))
        out[N] = row
        print(N, row)
    with open(os.path.join(OUT, "euler_lanczos.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def cmd_selftest(args):
    f, _ = make_formula("uniform", SEED, 20, 0, 4.26)
    inst = Inst(f)
    net = net_from_inst(inst)
    rng = np.random.default_rng(0)
    X = rng.choice([-1.0, 1.0], size=(4, 20))
    e0, h0 = net.energy(X), net.helicity(X)
    X1, _ = net.integrate(X, 1.0, 0.001)
    assert np.allclose(net.energy(X1), e0, rtol=1e-9) and np.allclose(net.helicity(X1), h0, atol=1e-8)
    nu = brockett_nu(inst.K, 3)
    Th, H, _ = brockett_flow(inst.L, nu, 1.0, 0.05)
    assert np.allclose(np.linalg.eigvalsh(H), np.linalg.eigvalsh(inst.L), atol=1e-7)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "tune", "run", "agg", "fit", "lanczos", "selftest"])
    ap.add_argument("--Ns", default="20,30,50")
    ap.add_argument("--bNs", default="20,50")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--bT", type=float, default=6.0)
    ap.add_argument("--it0", type=int, default=0)
    ap.add_argument("--it1", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--variants", default="kick_flip,euler_triad,euler_sel,grad_only,brockett,spectral")
    ap.add_argument("--out", default="eu")
    ap.add_argument("--hp", default="")
    ap.add_argument("--src", default="")
    ap.add_argument("--windows", default="30-100,50-100")
    args = ap.parse_args()
    dict(validate=cmd_validate, tune=cmd_tune, run=cmd_run, agg=cmd_agg, fit=cmd_fit, lanczos=cmd_lanczos, selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
