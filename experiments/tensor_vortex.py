#!/usr/bin/env python3
"""Tensor-network (MPS / SVD) and exact bucket-elimination solvers for the 3-SAT vortex-link problem.

The Boltzmann weight  exp(-beta Q(s)),  Q = s^T L s,  is a product over clauses.  With the gauge s_0 = +1 and every
ancilla ring summed out analytically (it touches one clause only),

    exp(-beta Q) -> prod_j f_j(x_a, x_b, x_c),   f_j = sum_{w = +-1} exp(-2 beta gadget(l_a, l_b, l_c, w)),   l = sg * x,

a factor graph on the n variables (Q = 2 sum_j gadget, see Proofs/VortexComplexity.lean `quad_encode`).

* `TN_Solver` (MPS): sites = variables in a linear order chosen to minimise the vertex separation (exact bond <= 2^w);
  each clause is applied as a (classical-bond) MPO on the span of its three sites, the span is right-canonicalised and
  swept left-to-right with truncated SVD (`chi_max`).  Truncation error (sum of discarded squared Schmidt weights) and the
  von Neumann entropy of every truncated spectrum are recorded.  Decoding: exact sequential sampling / greedy fixing from
  the truncated MPS (marginals via the all-ones environment), then ancilla best response and the usual `M1 + chain_LN`.
* `TN_Exact`: bucket (variable) elimination along a min-fill order; cost 2^(tw+1) per bucket, deterministic solution by
  back-substitution.  No truncation: this is the exact contraction of the same network.

Costs are MACs (1 MAC = 1 unit, as in sections 10-15): matrix products exact, QR = 2 m n min(m,n), SVD = 4 m n min(m,n).

  python3 experiments/tensor_vortex.py structure | validate | tune | run | chistar | agg | fit | selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import qr, svd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_reconnection import Inst  # noqa: E402
from euler_vortex import round_state  # noqa: E402
from fractal_vortex import _fit_window, make_formula  # noqa: E402
from hybrid_vortex_solver import run_pipeline, satisfies  # noqa: E402
from neural_chain import load_weights  # noqa: E402
from reconnection_solver import OUT  # noqa: E402

SEED = 4000
ALPHA = 4.26
BETA = 0.5


def safe_svd(M):
    try:
        return svd(M, full_matrices=False, lapack_driver="gesdd")
    except np.linalg.LinAlgError:
        return svd(M, full_matrices=False, lapack_driver="gesvd")


def macs_svd(m, n):
    return 4.0 * m * n * min(m, n)


def macs_qr(m, n):
    return 2.0 * m * n * min(m, n)


# --------------------------------------------------------------------------
# factor graph
# --------------------------------------------------------------------------


def gadget(a, b, c, w):
    return (a * b + a * c + b * c) - w * (a + b + c) - (a + b + c) + w


def clause_tensor(sg, beta):
    """f[ia, ib, ic] (index 0 <-> x = +1, 1 <-> x = -1), ancilla summed out; scaled so that f <= 2 exp(4 beta)."""
    f = np.zeros((2, 2, 2))
    xs = (1.0, -1.0)
    for ia in range(2):
        for ib in range(2):
            for ic in range(2):
                a, b, c = sg[0] * xs[ia], sg[1] * xs[ib], sg[2] * xs[ic]
                f[ia, ib, ic] = sum(np.exp(-2.0 * beta * gadget(a, b, c, w)) for w in (1.0, -1.0))
    return f


def clause_bool(sg):
    xs = (1.0, -1.0)
    f = np.zeros((2, 2, 2))
    for ia in range(2):
        for ib in range(2):
            for ic in range(2):
                f[ia, ib, ic] = float(max(sg[0] * xs[ia], sg[1] * xs[ib], sg[2] * xs[ic]) > 0)
    return f


def clause_data(inst):
    cl = [(tuple(int(v) - 1 for v in inst.var[j]), tuple(float(s) for s in inst.sg[j])) for j in range(inst.m)]
    for vs, _ in cl:
        assert len(set(vs)) == 3
    return cl


def var_graph(inst):
    adj = [set() for _ in range(inst.n)]
    for vs, _ in clause_data(inst):
        for a in vs:
            adj[a] |= set(vs) - {a}
    return adj


# --------------------------------------------------------------------------
# orderings: tree width (min-fill) and linear arrangement (vertex separation)
# --------------------------------------------------------------------------


def min_fill_order(adj):
    adj = [set(a) for a in adj]
    alive = set(range(len(adj)))
    order, width = [], 0
    while alive:
        best, bkey = None, None
        for v in alive:
            nb = list(adj[v])
            fill = sum(1 for i in range(len(nb)) for j in range(i + 1, len(nb)) if nb[j] not in adj[nb[i]])
            key = (fill, len(nb), v)
            if bkey is None or key < bkey:
                best, bkey = v, key
        v = best
        nb = list(adj[v])
        width = max(width, len(nb))
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                adj[nb[i]].add(nb[j])
                adj[nb[j]].add(nb[i])
        for u in nb:
            adj[u].discard(v)
        alive.discard(v)
        order.append(v)
    return order, width


def elimination_cost(inst, order):
    """MACs of bucket elimination along `order` (sum over buckets of k * 2^|scope|) and max scope size."""
    scopes = [frozenset(vs) for vs, _ in clause_data(inst)]
    cost, wmax = 0.0, 0
    for v in order:
        bucket = [s for s in scopes if v in s]
        scopes = [s for s in scopes if v not in s]
        U = frozenset().union(*bucket) if bucket else frozenset()
        cost += float(len(bucket)) * 2.0 ** len(U)
        wmax = max(wmax, len(U))
        rest = U - {v}
        if rest:
            scopes.append(rest)
    return cost, wmax


def separations(order, adj):
    """Left/right boundary sizes at every cut of the linear order; exact bond <= 2^min(left, right)."""
    n = len(order)
    pos = {v: i for i, v in enumerate(order)}
    left, right = [], []
    for k in range(1, n):
        L = sum(1 for v in order[:k] if any(pos[u] >= k for u in adj[v]))
        Rr = sum(1 for v in order[k:] if any(pos[u] < k for u in adj[v]))
        left.append(L)
        right.append(Rr)
    return np.array(left), np.array(right)


def greedy_frontier_order(adj, start):
    n = len(adj)
    inside, order = set(), []
    nbr_out = {}
    cur = start
    while True:
        inside.add(cur)
        order.append(cur)
        if len(order) == n:
            break
        best, bkey = None, None
        for v in range(n):
            if v in inside:
                continue
            new = inside | {v}
            fr = sum(1 for u in new if adj[u] - new)
            conn = len(adj[v] & inside)
            key = (fr, -conn, v)
            if bkey is None or key < bkey:
                best, bkey = v, key
        cur = best
    return order


def spectral_order(adj):
    n = len(adj)
    A = np.zeros((n, n))
    for v in range(n):
        for u in adj[v]:
            A[v, u] = 1.0
    Lp = np.diag(A.sum(1)) - A
    w, V = np.linalg.eigh(Lp)
    return list(np.argsort(V[:, 1]))


def best_site_order(inst):
    adj = var_graph(inst)
    me, tw = min_fill_order(adj)
    cands = {"minfill": me, "minfill_rev": me[::-1], "spectral": spectral_order(adj)}
    deg0 = int(np.argmin([len(a) for a in adj]))
    cands["frontier"] = greedy_frontier_order(adj, deg0)
    stats = {}
    for k, o in cands.items():
        L, Rr = separations(o, adj)
        w = np.minimum(L, Rr)
        stats[k] = (int(w.max()), float(w.mean()))
    name = min(stats, key=lambda k: stats[k])
    return cands[name], name, stats, tw


# --------------------------------------------------------------------------
# MPS
# --------------------------------------------------------------------------


class MPS:
    def __init__(self, n, chi, counter):
        self.n, self.chi = n, chi
        self.A = [np.ones((1, 2, 1)) for _ in range(n)]
        self.c = 0
        self.cnt = counter
        self.log_scale = 0.0
        self.err_total = 0.0
        self.err_events = []
        self.s_pre = []
        self.n_trunc = 0
        self.max_bond = 1

    def _qr_right(self, t):
        l, _, r = self.A[t].shape
        Q, R = qr(self.A[t].reshape(l * 2, r), mode="economic")
        self.cnt[0] += macs_qr(l * 2, r)
        k = Q.shape[1]
        self.A[t] = Q.reshape(l, 2, k)
        self.A[t + 1] = np.tensordot(R, self.A[t + 1], axes=(1, 0))
        self.cnt[0] += R.shape[0] * R.shape[1] * self.A[t + 1].shape[1] * self.A[t + 1].shape[2]

    def _qr_left(self, t):
        l, _, r = self.A[t].shape
        Q, R = qr(self.A[t].reshape(l, 2 * r).T, mode="economic")
        self.cnt[0] += macs_qr(2 * r, l)
        k = Q.shape[1]
        self.A[t] = Q.T.reshape(k, 2, r)
        self.A[t - 1] = np.tensordot(self.A[t - 1], R.T, axes=(2, 0))
        self.cnt[0] += self.A[t - 1].shape[0] * self.A[t - 1].shape[1] * R.shape[1] * R.shape[0]

    def move_center(self, c):
        while self.c < c:
            self._qr_right(self.c)
            self.c += 1
        while self.c > c:
            self._qr_left(self.c)
            self.c -= 1

    def apply_clause(self, pos, f):
        """pos = sorted site indices (pa < pb < pc); f[ia, ib, ic] over the values at those sites."""
        pa, pb, pc = pos
        self.move_center(pa)
        B = {}
        for t in range(pa, pc + 1):
            A = self.A[t]
            l, _, r = A.shape
            if t == pa:
                T = np.zeros((l, 2, r, 2))
                for s in range(2):
                    T[:, s, :, s] = A[:, s, :]
                B[t] = T.reshape(l, 2, r * 2)
            elif t < pb:
                B[t] = self._pass(A, 2)
            elif t == pb:
                T = np.zeros((l, 2, 2, r, 4))
                for al in range(2):
                    for s in range(2):
                        T[:, s, al, :, al * 2 + s] = A[:, s, :]
                B[t] = T.transpose(0, 2, 1, 3, 4).reshape(l * 2, 2, r * 4)
            elif t < pc:
                B[t] = self._pass(A, 4)
            else:
                T = np.zeros((l, 2, 4, r))
                for al in range(4):
                    for s in range(2):
                        T[:, s, al, :] = A[:, s, :] * f[al // 2, al % 2, s]
                B[t] = T.transpose(0, 2, 1, 3).reshape(l * 4, 2, r)
        for t in range(pa, pc + 1):
            self.A[t] = B[t]
        # right-canonicalise the span (no truncation), center ends at pa
        self.c = pc
        while self.c > pa:
            self._qr_left(self.c)
            self.c -= 1
        # truncating left-to-right sweep
        for t in range(pa, pc):
            l, _, r = self.A[t].shape
            M = self.A[t].reshape(l * 2, r)
            U, S, Vh = safe_svd(M)
            self.cnt[0] += macs_svd(l * 2, r)
            p = S**2
            tot = p.sum()
            keep = int(min(self.chi, max(1, np.sum(S > 1e-13 * S[0]))))
            if keep < len(S):
                self.n_trunc += 1
                pn = p / tot
                nz = pn[pn > 0]
                self.s_pre.append(float(-(nz * np.log(nz)).sum()))
                e = float(p[keep:].sum() / tot)
                self.err_total += e
                self.err_events.append(e)
                U, S, Vh = U[:, :keep], S[:keep], Vh[:keep]
            self.A[t] = U.reshape(l, 2, -1)
            SV = S[:, None] * Vh
            self.A[t + 1] = np.tensordot(SV, self.A[t + 1], axes=(1, 0))
            self.cnt[0] += SV.shape[0] * SV.shape[1] * self.A[t + 1].shape[1] * self.A[t + 1].shape[2]
            self.max_bond = max(self.max_bond, self.A[t].shape[2])
        self.c = pc
        nrm = np.linalg.norm(self.A[pc])
        self.A[pc] = self.A[pc] / nrm
        self.log_scale += float(np.log(nrm))

    @staticmethod
    def _pass(A, d):
        l, _, r = A.shape
        T = np.zeros((l, d, 2, r, d))
        for al in range(d):
            T[:, al, :, :, al] = A
        return T.reshape(l * d, 2, r * d)

    def envs_ones(self):
        R = [None] * (self.n + 1)
        R[self.n] = np.ones(1)
        for t in range(self.n - 1, -1, -1):
            R[t] = (self.A[t][:, 0, :] + self.A[t][:, 1, :]) @ R[t + 1]
            self.cnt[0] += 2 * self.A[t].shape[0] * self.A[t].shape[2]
        return R

    def log_z(self):
        R = self.envs_ones()
        z = float(R[0][0])
        return self.log_scale + float(np.log(abs(z))) if z != 0 else -np.inf, z

    def sample(self, R_samples, rng, greedy=False):
        """Exact sequential sampling (or argmax decimation) from the truncated amplitudes (negative parts clipped)."""
        envs = self.envs_ones()
        x = np.zeros((R_samples, self.n), dtype=int)
        left = np.ones((R_samples, 1))
        for t in range(self.n):
            A = self.A[t]
            Ls = [left @ A[:, s, :] for s in (0, 1)]
            v = np.stack([Ls[s] @ envs[t + 1] for s in (0, 1)], axis=1)
            self.cnt[0] += 2 * R_samples * A.shape[0] * A.shape[2] + 2 * R_samples * A.shape[2]
            v = np.maximum(v, 0.0)
            tot = v.sum(1)
            dead = tot <= 0
            p1 = np.where(dead, 0.5, v[:, 1] / np.where(dead, 1.0, tot))
            if greedy:
                s = (p1 > 0.5).astype(int)
            else:
                s = (rng.random(R_samples) < p1).astype(int)
            x[:, t] = s
            left = np.where(s[:, None] == 0, Ls[0], Ls[1])
            nrm = np.linalg.norm(left, axis=1, keepdims=True)
            left = left / np.where(nrm > 0, nrm, 1.0)
        return x

    def entropy_profile(self):
        """Von Neumann entropy of the Schmidt spectrum at every bond of the (truncated) state; MPS is not modified."""
        B = [a.copy() for a in self.A]
        n = self.n
        c = self.c
        cnt = [0.0]
        tmp = MPS.__new__(MPS)
        tmp.n, tmp.chi, tmp.A, tmp.c, tmp.cnt = n, self.chi, B, c, cnt
        tmp.move_center(0)
        S_prof = []
        for t in range(n - 1):
            l, _, r = tmp.A[t].shape
            U, S, Vh = safe_svd(tmp.A[t].reshape(l * 2, r))
            p = S**2
            p = p / p.sum()
            nz = p[p > 1e-300]
            S_prof.append(float(-(nz * np.log(nz)).sum()))
            tmp.A[t] = U.reshape(l, 2, -1)
            SV = S[:, None] * Vh
            tmp.A[t + 1] = np.tensordot(SV, tmp.A[t + 1], axes=(1, 0))
        return np.array(S_prof)

    def to_dense(self):
        T = self.A[0]
        for t in range(1, self.n):
            T = np.tensordot(T, self.A[t], axes=(T.ndim - 1, 0))
        return T.reshape([2] * self.n) * np.exp(self.log_scale)


def build_mps(inst, order, chi, beta, counter=None):
    cnt = counter if counter is not None else [0.0]
    pos = {v: i for i, v in enumerate(order)}
    mps = MPS(inst.n, chi, cnt)
    items = []
    for vs, sg in clause_data(inst):
        idx = sorted(range(3), key=lambda k: pos[vs[k]])
        f = clause_tensor(sg, beta)
        f = np.transpose(f, idx)
        items.append((tuple(pos[vs[k]] for k in idx), f))
    items.sort(key=lambda it: (it[0][0], it[0][2], it[0][1]))
    for ps, f in items:
        mps.apply_clause(ps, f)
    return mps, pos


# --------------------------------------------------------------------------
# exact bucket elimination (tensor-network contraction without truncation)
# --------------------------------------------------------------------------


def ve_exact(inst, mode="solve", beta=BETA, order=None, max_width=24):
    """mode 'solve': Boolean weights, returns (assignment x in +-1 or None, macs, width); 'logz': soft weights."""
    adj = var_graph(inst)
    if order is None:
        order, _ = min_fill_order(adj)
    cost, wmax = elimination_cost(inst, order)
    if wmax > max_width:
        return None, cost, wmax, None
    facs = []
    for vs, sg in clause_data(inst):
        f = clause_bool(sg) if mode == "solve" else clause_tensor(sg, beta)
        facs.append((tuple(vs), f))
    hist, logs = [], 0.0
    macs = 0.0
    for v in order:
        bucket = [fc for fc in facs if v in fc[0]]
        facs = [fc for fc in facs if v not in fc[0]]
        U = sorted(set().union(*[set(s) for s, _ in bucket])) if bucket else [v]
        axes = {u: i for i, u in enumerate(U)}
        prod = np.ones((2,) * len(U))
        for sc, T in bucket:
            perm = sorted(range(len(sc)), key=lambda i: axes[sc[i]])
            Tt = np.transpose(T, perm)
            shape = [1] * len(U)
            for i in perm:
                shape[axes[sc[i]]] = 2
            prod = prod * Tt.reshape(shape)
            macs += prod.size
        hist.append((v, tuple(U), prod))
        msg = prod.sum(axis=axes[v])
        rest = tuple(u for u in U if u != v)
        m = msg.max() if msg.size else 1.0
        if m > 0:
            msg = msg / m
            logs += np.log(m)
        else:
            logs = -np.inf
        facs.append((rest, msg))
    if mode == "logz":
        z = 1.0
        for _, T in facs:
            z *= float(T)
        return logs + float(np.log(z)) if z > 0 else -np.inf, macs, wmax, None
    x = np.zeros(inst.n, dtype=int)
    asg = {}
    for v, U, prod in reversed(hist):
        idx = tuple(slice(None) if u == v else asg[u] for u in U)
        vec = prod[idx]
        a = int(np.argmax(vec > 0))
        if vec[a] <= 0:
            return None, macs, wmax, None
        asg[v] = a
    for v in range(inst.n):
        x[v] = asg[v]
    return x, macs, wmax, order


def x_to_state(x, inst):
    xv = np.where(np.atleast_2d(x) == 0, 1.0, -1.0)
    return round_state(xv, inst, np.ones_like(xv))


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------


def tn_instance(N, it, R, chis, beta, W, seed=SEED, family="uniform", exact_width=24, with_exact=True):
    f, rng_inst = make_formula(family, seed, N, it, ALPHA)
    inst = Inst(f)
    inst.nnz = float((inst.L != 0).sum())
    ground = inst.ground
    adj = var_graph(inst)
    order, oname, ost, tw = best_site_order(inst)
    mf, tw_w = min_fill_order(adj)
    ve_cost, ve_w = elimination_cost(inst, mf)
    L_, R_ = separations(order, adj)
    wmin = np.minimum(L_, R_)
    rec = dict(structure=dict(tw=int(tw_w), ve_cost=ve_cost, order=oname, w_exact=int(wmin.max()), w_mean=float(wmin.mean()),
                              orders=ost))
    if with_exact:
        t0 = time.time()
        x, macs, wd, _ = ve_exact(inst, "solve", order=mf, max_width=exact_width)
        ok = None
        if x is not None:
            S = x_to_state(x, inst)
            ok = bool(satisfies(S[0], inst))
            assert ok
        rec["exact"] = dict(p=1.0 if x is not None else 0.0, feasible=x is not None, macs=ve_cost, width=int(ve_w), t=time.time() - t0)
    for chi in chis:
        t0 = time.time()
        cnt = [0.0]
        mps, pos = build_mps(inst, order, chi, beta, cnt)
        build_macs = cnt[0]
        rng = np.random.default_rng([SEED, N, it, 11, chi])
        cnt_s = [0.0]
        mps.cnt = cnt_s
        xs = mps.sample(R, rng, greedy=False)
        cnt_g = [0.0]
        mps.cnt = cnt_g
        xg = mps.sample(1, rng, greedy=True)
        mps.cnt = cnt_s
        sample_macs = cnt_s[0]
        # sites -> variables
        X = np.zeros((R, inst.n), dtype=int)
        Xg = np.zeros((1, inst.n), dtype=int)
        for v, p in pos.items():
            X[:, v] = xs[:, p]
            Xg[:, v] = xg[:, p]
        S = x_to_state(X, inst)
        raw = float((np.einsum("ij,ij->i", S, S @ inst.L) == ground).mean())
        Sg = x_to_state(Xg, inst)
        raw_g = float((Sg[0] @ inst.L @ Sg[0] == ground))
        Qs, c_stage, _ = run_pipeline(S, inst, "chain_LN", W, np.random.default_rng([SEED, N, it, 12]),
                                      np.random.default_rng([SEED, N, it, 2]))
        Qg, c_stage_g, _ = run_pipeline(Sg, inst, "chain_LN", W, np.random.default_rng([SEED, N, it, 12]),
                                        np.random.default_rng([SEED, N, it, 2]))
        ok = Qs == ground
        for r in np.nonzero(ok)[0]:
            assert satisfies(S[r], inst)
        prof = mps.entropy_profile()
        lz, _ = mps.log_z()
        work = (build_macs + sample_macs) / R + c_stage / R
        rec[f"chi{chi}"] = dict(
            p=float(ok.mean()), p_raw=raw, p_greedy=float(Qg[0] == ground), p_greedy_raw=raw_g, work=work,
            work_greedy=build_macs + c_stage_g + cnt_g[0],
            w_build=build_macs / R, w_sample=sample_macs / R, w_polish=c_stage / R,
            err_total=mps.err_total, n_trunc=mps.n_trunc, err_max=float(max(mps.err_events)) if mps.err_events else 0.0,
            s_pre_max=float(max(mps.s_pre)) if mps.s_pre else 0.0, s_pre_mean=float(np.mean(mps.s_pre)) if mps.s_pre else 0.0,
            s_final_max=float(prof.max()), s_final_mid=float(prof[len(prof) // 2]), max_bond=int(mps.max_bond),
            log_z=lz, t=time.time() - t0)
    return rec


def cmd_run(args):
    W = load_weights()
    chis = [int(c) for c in args.chis.split(",")]
    os.makedirs(OUT, exist_ok=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"tensor_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        if os.path.exists(path):
            with open(path) as fh:
                recs = json.load(fh)["recs"]
        t0 = time.time()
        for it in range(args.it0 + len(recs), args.it1):
            recs.append(tn_instance(N, it, args.R, chis, args.beta, W, exact_width=args.max_width, with_exact=not args.no_exact))
            with open(path, "w") as fh:
                json.dump(dict(N=N, R=args.R, it0=args.it0, beta=args.beta, chis=chis, recs=recs), fh)
            if it == args.it0 or (it + 1) % 5 == 0:
                r = recs[-1]
                print(N, it, f"{time.time() - t0:.0f}s", "tw", r["structure"]["tw"], "w", r["structure"]["w_exact"],
                      {k: (round(v["p"], 3), "%.1e" % v["err_total"]) for k, v in r.items() if k.startswith("chi")}, flush=True)


def load_records(prefix, N):
    recs = []
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"tensor_{prefix}_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                recs += json.load(fh)["recs"]
    return recs


def cmd_structure(args):
    """Tree width (min-fill), exact bucket-elimination cost and MPS vertex separation on the benchmark instances."""
    out = {}
    for N in [int(x) for x in args.Ns.split(",")]:
        rows = []
        for it in range(args.it0, args.it1):
            f, _ = make_formula("uniform", SEED, N, it, ALPHA)
            inst = Inst(f)
            adj = var_graph(inst)
            mf, tw = min_fill_order(adj)
            cost, wmax = elimination_cost(inst, mf)
            order, name, st, _ = best_site_order(inst)
            L_, R_ = separations(order, adj)
            rows.append(dict(tw=tw, cost=cost, w_exact=int(np.minimum(L_, R_).max()), order=name, st=st))
        out[N] = dict(
            inst=len(rows), tw_mean=float(np.mean([r["tw"] for r in rows])), tw_std=float(np.std([r["tw"] for r in rows])),
            tw_min=int(min(r["tw"] for r in rows)), tw_max=int(max(r["tw"] for r in rows)),
            log2_cost_mean=float(np.mean([np.log2(r["cost"]) for r in rows])), cost_gmean=float(2 ** np.mean([np.log2(r["cost"]) for r in rows])),
            w_mean=float(np.mean([r["w_exact"] for r in rows])), w_std=float(np.std([r["w_exact"] for r in rows])),
            w_max=int(max(r["w_exact"] for r in rows)), orders={k: sum(1 for r in rows if r["order"] == k) for k in set(r["order"] for r in rows)},
            w_by_order={k: float(np.mean([r["st"][k][0] for r in rows])) for k in rows[0]["st"]})
        print(N, out[N], flush=True)
    with open(os.path.join(OUT, "tensor_structure.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def cmd_validate(args):
    """Truncation error vs exact (N <= 22): exact amplitude vector, fidelity of the MPS, log Z error, entropy."""
    res = {}
    for N in [int(x) for x in args.Ns.split(",")]:
        rows = []
        for it in range(args.it0, args.it1):
            f, _ = make_formula("uniform", SEED, N, it, ALPHA)
            inst = Inst(f)
            order, name, _, _ = best_site_order(inst)
            pos = {v: i for i, v in enumerate(order)}
            # exact amplitudes in site order
            psi = np.ones([2] * N)
            lscale = 0.0
            for vs, sg in clause_data(inst):
                t = clause_tensor(sg, args.beta)
                srt = sorted(range(3), key=lambda k: pos[vs[k]])
                ps = [pos[vs[k]] for k in srt]
                psi = psi * np.transpose(t, srt).reshape([2 if i in ps else 1 for i in range(N)])
                m = psi.max()
                psi /= m
                lscale += float(np.log(m))
            logz_exact = lscale + float(np.log(psi.sum()))
            nrm = np.linalg.norm(psi)
            row = dict(logz_exact=logz_exact)
            for chi in [int(c) for c in args.chis.split(",")]:
                mps, _ = build_mps(inst, order, chi, args.beta)
                dense = mps.to_dense() / np.exp(mps.log_scale)
                fid = float((dense * psi).sum() ** 2 / ((dense**2).sum() * (psi**2).sum()))
                lz, _ = mps.log_z()
                row[chi] = dict(err_est=mps.err_total, infid=1 - fid, dlogz=abs(lz - logz_exact), s_max=float(mps.entropy_profile().max()))
            rows.append(row)
        res[N] = rows
        for chi in [int(c) for c in args.chis.split(",")]:
            print(N, chi, "err_est %.2e  infidelity %.2e  |dlogZ| %.2e  S_max %.2f" % tuple(
                np.mean([r[chi][k] for r in rows]) for k in ("err_est", "infid", "dlogz", "s_max")), flush=True)
    with open(os.path.join(OUT, "tensor_validate.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_tune(args):
    W = load_weights()
    chis = [int(c) for c in args.chis.split(",")]
    out = []
    for N in [int(x) for x in args.Ns.split(",")]:
        for beta in [float(b) for b in args.betas.split(",")]:
            P, Praw, Wk = {c: [] for c in chis}, {c: [] for c in chis}, {c: [] for c in chis}
            for it in range(args.it0, args.it1):
                r = tn_instance(N, it, args.R, chis, beta, W, seed=7000, with_exact=False)
                for c in chis:
                    P[c].append(r[f"chi{c}"]["p"])
                    Praw[c].append(r[f"chi{c}"]["p_raw"])
                    Wk[c].append(r[f"chi{c}"]["work"])
            for c in chis:
                out.append(dict(N=N, beta=beta, chi=c, p=float(np.mean(P[c])), p_raw=float(np.mean(Praw[c])), work=float(np.mean(Wk[c]))))
                print(out[-1], flush=True)
    with open(os.path.join(OUT, "tensor_tune.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_records(args.out, N)
        if not recs:
            continue
        row = dict(N=N, inst=len(recs))
        row["tw"] = float(np.mean([r["structure"]["tw"] for r in recs]))
        row["w_exact"] = float(np.mean([r["structure"]["w_exact"] for r in recs]))
        row["ve_cost_gmean"] = float(2 ** np.mean([np.log2(r["structure"]["ve_cost"]) for r in recs]))
        if "exact" in recs[0]:
            ex = [r["exact"] for r in recs]
            row["exact_feasible"] = float(np.mean([e["feasible"] for e in ex]))
        for k in [k for k in recs[0] if k.startswith("chi")]:
            P = np.array([r[k]["p"] for r in recs])
            Wk = np.array([r[k]["work"] for r in recs])
            d = dict(p=float(P.mean()), p_sem=float(P.std() / np.sqrt(len(recs))), work=float(Wk.mean()),
                     work_per_success=float(Wk.mean() / max(P.mean(), 1e-12)),
                     work_greedy=float(np.mean([r[k]["work_greedy"] for r in recs])), p_raw=float(np.mean([r[k]["p_raw"] for r in recs])),
                     p_greedy=float(np.mean([r[k]["p_greedy"] for r in recs])), p_greedy_raw=float(np.mean([r[k]["p_greedy_raw"] for r in recs])),
                     frac_solved=float((P > 0).mean()),
                     err_total=float(np.mean([r[k]["err_total"] for r in recs])), err_median=float(np.median([r[k]["err_total"] for r in recs])),
                     s_pre_max=float(np.mean([r[k]["s_pre_max"] for r in recs])), s_final_max=float(np.mean([r[k]["s_final_max"] for r in recs])),
                     w_build=float(np.mean([r[k]["w_build"] for r in recs])), w_polish=float(np.mean([r[k]["w_polish"] for r in recs])),
                     max_bond=float(np.mean([r[k]["max_bond"] for r in recs])), t=float(np.mean([r[k]["t"] for r in recs])))
            row[k] = d
        rows.append(row)
        print(N, len(recs), "tw %.1f w %.1f vecost %.2e" % (row["tw"], row["w_exact"], row["ve_cost_gmean"]),
              {k: (round(v["p"], 4), "%.1e" % v["work_per_success"], "%.1e" % v["err_total"]) for k, v in row.items() if k.startswith("chi")})
    with open(os.path.join(OUT, f"tensor_{args.out}_agg.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def load_by_N(prefixes):
    """{N: [ {chi: record, 'structure': ...} per instance ]} merged over prefixes (instances matched by index)."""
    out = {}
    for fn in sorted(os.listdir(OUT)):
        for pref in prefixes:
            if fn.startswith(f"tensor_{pref}_N") and fn.endswith(".json"):
                with open(os.path.join(OUT, fn)) as fh:
                    d = json.load(fh)
                for k, r in enumerate(d["recs"]):
                    inst = out.setdefault(d["N"], {}).setdefault(d["it0"] + k, {})
                    inst["structure"] = r["structure"]
                    for key, v in r.items():
                        if key.startswith("chi"):
                            inst[int(key[3:])] = v
    return out


def chi_star(chis, errs, eps):
    """Smallest chi with err <= eps by log-log interpolation; returns (chi*, extrapolated?)."""
    chis = np.array(chis, float)
    le = np.log(np.maximum(np.array(errs, float), 1e-300))
    if errs[0] <= eps:
        return float(chis[0]), False
    for i in range(1, len(chis)):
        if errs[i] <= eps:
            t = (np.log(eps) - le[i - 1]) / (le[i] - le[i - 1])
            return float(np.exp(np.log(chis[i - 1]) + t * (np.log(chis[i]) - np.log(chis[i - 1])))), False
    slope = (le[-1] - le[-2]) / (np.log(chis[-1]) - np.log(chis[-2]))
    if slope >= -1e-9:
        return float("inf"), True
    return float(np.exp(np.log(chis[-1]) + (np.log(eps) - le[-1]) / slope)), True


def cmd_chistar(args):
    data = load_by_N(args.prefixes.split(","))
    eps_list = [float(e) for e in args.eps.split(",")]
    res = {}
    for N in sorted(data):
        insts = list(data[N].values())
        chis = sorted(set.intersection(*[set(k for k in i if isinstance(k, int)) for i in insts]))
        errs = np.array([[i[c]["err_total"] for c in chis] for i in insts])
        row = dict(N=N, inst=len(insts), chis=chis, err_mean={c: float(errs[:, k].mean()) for k, c in enumerate(chis)},
                   err_median={c: float(np.median(errs[:, k])) for k, c in enumerate(chis)},
                   s_final_max=float(np.mean([i[chis[-1]]["s_final_max"] for i in insts])),
                   w_exact=float(np.mean([i["structure"]["w_exact"] for i in insts])), tw=float(np.mean([i["structure"]["tw"] for i in insts])))
        for eps in eps_list:
            st = [chi_star(chis, e, eps) for e in errs]
            vals = np.array([a for a, _ in st])
            row[f"chistar_{eps}"] = dict(median=float(np.median(vals)), p25=float(np.percentile(vals, 25)), p75=float(np.percentile(vals, 75)),
                                         extrapolated=float(np.mean([b for _, b in st])))
        res[N] = row
        print(N, len(insts), chis, "err_median", {c: "%.1e" % v for c, v in row["err_median"].items()},
              {f"eps{e}": ("%.0f" % row[f"chistar_{e}"]["median"], "extr %.1f" % row[f"chistar_{e}"]["extrapolated"]) for e in eps_list},
              "w_exact %.1f" % row["w_exact"], flush=True)
    Ns = np.array(sorted(res), float)
    fits = {}
    for eps in eps_list:
        y = np.log2([res[int(N)][f"chistar_{eps}"]["median"] for N in Ns])
        if np.isfinite(y).all() and len(Ns) >= 3:
            a, b = np.polyfit(Ns, y, 1)
            r2e = 1 - ((y - (a * Ns + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            c, d = np.polyfit(np.log(Ns), y, 1)
            r2p = 1 - ((y - (c * np.log(Ns) + d)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            fits[eps] = dict(slope_log2chi_per_N=float(a), r2_exp=float(r2e), power_exponent=float(c / np.log(2)), r2_power=float(r2p))
            print("eps", eps, fits[eps])
    with open(os.path.join(OUT, "tensor_chistar.json"), "w") as fh:
        json.dump(dict(res={str(k): v for k, v in res.items()}, fits={str(k): v for k, v in fits.items()}), fh, indent=1)


def load_hybrid(N):
    """Per-instance records of the section-15 benchmark (same instances), keyed by instance index."""
    out = {}
    for fn in sorted(os.listdir(OUT)):
        if fn.startswith(f"hybrid_hy_N{N}_") and fn.endswith(".json"):
            with open(os.path.join(OUT, fn)) as fh:
                d = json.load(fh)
            for k, r in enumerate(d["recs"]):
                out[d["it0"] + k] = r
    return out


def cmd_compare(args):
    """Paired comparison of TN_Solver(chi) with chain_LN and Spec + nc_guided on the same instances."""
    from hybrid_vortex_solver import restart_p
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        tn = load_by_N(["tn", "tn64"]).get(N, {})
        hy = load_hybrid(N)
        chis = sorted(set(k for i in tn.values() for k in i if isinstance(k, int)))
        for chi in chis:
            ids = [i for i in sorted(tn) if chi in tn[i] and i in hy]
            if not ids:
                continue
            P = np.array([tn[i][chi]["p"] for i in ids])
            Wk = np.array([tn[i][chi]["work"] for i in ids])
            Pg = np.array([tn[i][chi]["p_greedy"] for i in ids])
            Wg = np.array([tn[i][chi]["work_greedy"] for i in ids])
            Praw = np.array([tn[i][chi]["p_raw"] for i in ids])
            row = dict(N=N, chi=chi, inst=len(ids), p=float(P.mean()), p_sem=float(P.std() / np.sqrt(len(ids))), work=float(Wk.mean()),
                       work_per_success=float(Wk.mean() / max(P.mean(), 1e-12)), p_raw=float(Praw.mean()),
                       frac_raw_pos=float((Praw > 0).mean()), p_greedy=float(Pg.mean()),
                       work_greedy_per_success=float(Wg.mean() / max(Pg.mean(), 1e-12)),
                       err=float(np.mean([tn[i][chi]["err_total"] for i in ids])),
                       build_abs=float(np.mean([tn[i][chi]["w_build"] for i in ids]) * 100.0),
                       marg=float(np.mean([tn[i][chi]["w_sample"] + tn[i][chi]["w_polish"] for i in ids])))
            row["best_case_per_success"] = row["build_abs"] + row["marg"] / max(row["p"], 1e-12)
            for base in ("chain_LN", "spec_ncguided", "nc_guided", "spec_LN"):
                Pb = np.array([hy[i][base]["p"] for i in ids])
                Wb = np.array([hy[i][base]["work"] for i in ids])
                row[f"{base}_p"] = float(Pb.mean())
                row[f"{base}_wps"] = float(Wb.mean() / max(Pb.mean(), 1e-12))
                dP = P - Pb
                row[f"dP_vs_{base}"] = (float(dP.mean()), float(dP.std() / np.sqrt(len(ids))))
                gain = P - restart_p(Pb, Wb, Wk)
                row[f"gain_vs_{base}"] = (float(gain.mean()), float(gain.std() / np.sqrt(len(ids))))
            rows.append(row)
            print(N, chi, len(ids), "P %.3f+-%.3f  w/P %.2e  raw %.4f  greedy %.2f | chain_LN P %.3f w/P %.1e  spec_nc P %.3f w/P %.1e | dP(chain) %+.3f+-%.3f gain(chain) %+.3f+-%.3f  gain(spec_nc) %+.3f+-%.3f" % (
                row["p"], row["p_sem"], row["work_per_success"], row["p_raw"], row["p_greedy"], row["chain_LN_p"], row["chain_LN_wps"],
                row["spec_ncguided_p"], row["spec_ncguided_wps"], *row["dP_vs_chain_LN"], *row["gain_vs_chain_LN"], *row["gain_vs_spec_ncguided"]), flush=True)
    with open(os.path.join(OUT, "tensor_compare.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


def cmd_selftest(args):
    W = load_weights()
    f, _ = make_formula("uniform", SEED, 14, 0, ALPHA)
    inst = Inst(f)
    order, name, _, _ = best_site_order(inst)
    # exact VE vs brute force
    x, macs, wd, _ = ve_exact(inst, "solve")
    assert x is not None and satisfies(x_to_state(x, inst)[0], inst)
    lz, _, _, _ = ve_exact(inst, "logz", beta=0.5)
    n = inst.n
    X = ((np.arange(2**n)[:, None] >> np.arange(n)[None, :]) & 1)
    xs = np.where(X == 0, 1.0, -1.0)
    S = round_state(xs, inst, np.ones_like(xs))
    Q = np.einsum("ij,ij->i", S, S @ inst.L)
    # ancilla best response gives the min over w of each clause, not the sum: compare via explicit sum
    logw = np.zeros(2**n)
    for vs, sg in clause_data(inst):
        t = clause_tensor(sg, 0.5)
        logw += np.log(t[X[:, vs[0]], X[:, vs[1]], X[:, vs[2]]])
    assert abs(np.log(np.exp(logw).sum()) - lz) < 1e-8, (np.log(np.exp(logw).sum()), lz)
    mps, _ = build_mps(inst, order, 4096, 0.5)
    lz2, _ = mps.log_z()
    assert abs(lz2 - lz) < 1e-8 and mps.err_total < 1e-20, (lz2, lz, mps.err_total)
    print("selftest OK  tw", wd, "exact chi", mps.max_bond)


def cmd_fit(args):
    src = dict((int(a), b) for a, b in (x.split(":") for x in args.src.split(",")))
    data = {N: load_records(pref, N) for N, pref in src.items()}
    Ns = sorted(data)
    rng = np.random.default_rng(1)
    out = {}
    for k in [k for k in data[Ns[-1]][0] if k.startswith("chi")]:
        out[k] = {}
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in Ns if lo <= N <= hi]
            if len(sel) < 3:
                continue

            def est(idx):
                Pm = np.array([np.mean([data[N][i][k]["p"] for i in idx[N]]) for N in sel])
                if (Pm <= 0).any():
                    return np.nan, np.nan, 0, 0
                wts = np.array([max(Pm[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), Pm, wts)

            xi, g, _, _ = est({N: np.arange(len(data[N])) for N in sel})
            bs = np.array([est({N: rng.integers(0, len(data[N]), len(data[N])) for N in sel})[:2] for _ in range(300)])
            bx = np.minimum(bs[:, 0], 1e3)
            out[k][f"{lo}-{hi}"] = dict(xi=float(xi), xi_lo=float(np.nanpercentile(bx, 16)), xi_hi=float(np.nanpercentile(bx, 84)), gamma=float(g))
        Pm = {N: float(np.mean([r[k]["p"] for r in data[N]])) for N in Ns}
        Wm = {N: float(np.mean([r[k]["work"] for r in data[N]])) for N in Ns}
        out[k]["P"] = Pm
        out[k]["work_per_success"] = {N: Wm[N] / max(Pm[N], 1e-12) for N in Ns}
        out[k]["local"] = {f"{a}-{b}": (b - a) / np.log(Pm[a] / Pm[b]) for a, b in zip(Ns[:-1], Ns[1:])
                           if Pm[a] > 0 and Pm[b] > 0 and Pm[a] != Pm[b]}
    with open(os.path.join(OUT, f"tensor_{args.tag}_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for k, d in out.items():
        print(k)
        for kk, v in d.items():
            print("  ", kk, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else v)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("structure")
    s.add_argument("--Ns", default="20,30,50,70,100")
    s.add_argument("--it0", type=int, default=0)
    s.add_argument("--it1", type=int, default=30)
    s.set_defaults(fn=cmd_structure)
    v = sub.add_parser("validate")
    v.add_argument("--Ns", default="16,20")
    v.add_argument("--it0", type=int, default=0)
    v.add_argument("--it1", type=int, default=4)
    v.add_argument("--chis", default="4,8,16,32,64,128")
    v.add_argument("--beta", type=float, default=BETA)
    v.set_defaults(fn=cmd_validate)
    t = sub.add_parser("tune")
    t.add_argument("--Ns", default="20,30")
    t.add_argument("--it0", type=int, default=0)
    t.add_argument("--it1", type=int, default=12)
    t.add_argument("--R", type=int, default=100)
    t.add_argument("--chis", default="16,32")
    t.add_argument("--betas", default="0.1,0.2,0.35,0.5,0.8,1.2")
    t.set_defaults(fn=cmd_tune)
    r = sub.add_parser("run")
    r.add_argument("--Ns", default="20,30")
    r.add_argument("--it0", type=int, default=0)
    r.add_argument("--it1", type=int, default=60)
    r.add_argument("--R", type=int, default=100)
    r.add_argument("--chis", default="8,16,32,64")
    r.add_argument("--beta", type=float, default=BETA)
    r.add_argument("--max-width", type=int, default=24, dest="max_width")
    r.add_argument("--no-exact", action="store_true")
    r.add_argument("--out", default="tn")
    r.set_defaults(fn=cmd_run)
    a = sub.add_parser("agg")
    a.add_argument("--Ns", default="20,30,50,70,100")
    a.add_argument("--out", default="tn")
    a.set_defaults(fn=cmd_agg)
    f = sub.add_parser("fit")
    f.add_argument("--src", default="20:tn,30:tn,50:tn,70:tn,100:tn")
    f.add_argument("--windows", default="30-100,50-100")
    f.add_argument("--tag", default="tn")
    f.set_defaults(fn=cmd_fit)
    cp = sub.add_parser("compare")
    cp.add_argument("--Ns", default="20,30,50,70,100")
    cp.set_defaults(fn=cmd_compare)
    c = sub.add_parser("chistar")
    c.add_argument("--prefixes", default="ladder,ladder256,tn,tn64")
    c.add_argument("--eps", default="0.3,0.1,0.03")
    c.set_defaults(fn=cmd_chistar)
    st = sub.add_parser("selftest")
    st.set_defaults(fn=cmd_selftest)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
