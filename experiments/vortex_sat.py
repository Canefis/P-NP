#!/usr/bin/env python3
"""3-SAT -> linked vortex filaments: encoding, relaxation experiments, filament dynamics.

Sub-commands (see ``--help``):
  verify    machine check of the encoding (gadget, brute force over all spin states)
  relax     relaxation experiments on the helicity (Ising) landscape, N = 3..16
  link      build explicit polygonal link, verify Gauss linking matrix, ropelength
  dynamics  regularised Biot-Savart filament evolution (rings, Hopf link, encoded link)
  all       everything, writing experiments/results/*.json and *.png

Model (see VORTEX_MODEL.md):  component i carries circulation Gamma*s_i, s_i = +-1.
Helicity  H = sum_{i!=k} Gamma_i Gamma_k Lk_ik + const = 2 Gamma^2 sum_{i<k} Lk_ik s_i s_k + const.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

# --------------------------------------------------------------------------
# 3-SAT instances
# --------------------------------------------------------------------------


@dataclass
class Formula:
    n: int
    clauses: list  # each: ((var, sign), (var, sign), (var, sign)), sign = +1 / -1 ; var in 0..n-1

    @property
    def m(self):
        return len(self.clauses)


def random_formula(n, m, rng):
    cl = []
    for _ in range(m):
        vs = rng.choice(n, size=3, replace=False)
        cl.append(tuple((int(v), int(rng.choice([-1, 1]))) for v in vs))
    return Formula(n, cl)


def eval_formula(f, x):
    """x: array of +-1 (variable true = +1). Returns number of unsatisfied clauses."""
    u = 0
    for cl in f.clauses:
        if not any(sg * x[v] == 1 for v, sg in cl):
            u += 1
    return u


def dpll(f):
    """Return a satisfying +-1 assignment or None."""
    clauses = [[(v + 1) * sg for v, sg in cl] for cl in f.clauses]

    def solve(cls, asg):
        while True:
            unit = None
            new = []
            for c in cls:
                if any(asg.get(abs(l)) == (l > 0) for l in c):
                    continue
                c2 = [l for l in c if abs(l) not in asg]
                if not c2:
                    return None
                if len(c2) == 1:
                    unit = c2[0]
                new.append(c2)
            cls = new
            if unit is None:
                break
            asg = dict(asg)
            asg[abs(unit)] = unit > 0
        if not cls:
            return asg
        v = abs(cls[0][0])
        for val in (True, False):
            a = dict(asg)
            a[v] = val
            r = solve(cls, a)
            if r is not None:
                return r
        return None

    r = solve(clauses, {})
    if r is None:
        return None
    return np.array([1 if r.get(i + 1, True) else -1 for i in range(f.n)])


def random_sat_formula(n, alpha, rng, max_tries=100000):
    m = int(round(alpha * n))
    for _ in range(max_tries):
        f = random_formula(n, m, rng)
        if dpll(f) is not None:
            return f
    raise RuntimeError("no satisfiable instance found")


# --------------------------------------------------------------------------
# Encoding: formula -> integer linking matrix Lk (ring 0 = reference ring)
# --------------------------------------------------------------------------
# Clause gadget in "effective" spins (a, b, c literal spins, w ancilla spin; +1 = true):
#   G(a,b,c,w) = (ab+ac+bc) - w(a+b+c) - (a+b+c) + w
#   min_w G = -2 if clause satisfied, +2 if all three literals false.   (checked in `verify`)
# Effective spin of variable i is sigma_i = s_i * s_0 (s_0: reference ring), literal = sign*sigma.
# Rings: 0 = reference, 1..n = variables, n+1..n+m = clause ancillas.


def gadget(a, b, c, w):
    return (a * b + a * c + b * c) - w * (a + b + c) - (a + b + c) + w


def encode(f):
    n, m = f.n, f.m
    N = 1 + n + m
    L = np.zeros((N, N), dtype=int)

    def add(i, j, v):
        L[i, j] += v
        L[j, i] += v

    for j, cl in enumerate(f.clauses):
        anc = 1 + n + j
        vs = [(1 + v, sg) for v, sg in cl]
        for (p, sp), (q, sq) in itertools.combinations(vs, 2):
            add(p, q, sp * sq)
        for p, sp in vs:
            add(anc, p, -sp)  # -w * literal
            add(0, p, -sp)  # -literal (linear -> coupling with reference ring)
        add(0, anc, +1)  # +w
    return L


def helicity_energy(L, s):
    """H = sum_{i<k} Lk_ik s_i s_k  (= (helicity - self part) / (2 Gamma^2))."""
    s = np.asarray(s)
    return 0.5 * np.einsum("...i,ij,...j->...", s, L, s)


def ground_energy(f):
    return -2 * f.m


def assignment_to_spins(f, x):
    """Lift variable assignment (+-1) to a full ground-candidate spin vector (min over ancillas)."""
    s = np.ones(1 + f.n + f.m, dtype=int)
    s[1 : 1 + f.n] = x
    for j, cl in enumerate(f.clauses):
        a, b, c = (sg * x[v] for v, sg in cl)
        best = min((gadget(a, b, c, w), w) for w in (1, -1))
        s[1 + f.n + j] = best[1]
    return s


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------


def cmd_verify(args):
    rng = np.random.default_rng(args.seed)
    res = {}
    # gadget table
    tab = {}
    for a, b, c in itertools.product([1, -1], repeat=3):
        tab[f"{a},{b},{c}"] = min(gadget(a, b, c, w) for w in (1, -1))
    res["gadget_min_over_ancilla"] = tab
    assert all((v == -2) == (k != "-1,-1,-1") for k, v in tab.items())
    assert tab["-1,-1,-1"] == 2

    # energy of lifted assignment == -2m + 4 * #unsat, for random formulas
    bad = 0
    tot = 0
    for n in range(3, 8):
        for _ in range(args.count):
            m = int(rng.integers(1, 6 * n))
            f = random_formula(n, m, rng)
            L = encode(f)
            for _ in range(5):
                x = rng.choice([-1, 1], size=n)
                s = assignment_to_spins(f, x)
                e = helicity_energy(L, s)
                tot += 1
                if e != -2 * f.m + 4 * eval_formula(f, x):
                    bad += 1
                # global flip invariance (sign of all circulations)
                assert helicity_energy(L, -s) == e
    res["lifted_energy_formula_violations"] = [bad, tot]

    # exhaustive check over *all* spin states (including ancillas) for small instances
    ex_bad = 0
    ex_tot = 0
    for n in (3, 4):
        for _ in range(args.exhaustive):
            m = int(rng.integers(2, 4 * n + 1))
            m = min(m, 14 if n == 3 else 15)
            f = random_formula(n, m, rng)
            L = encode(f)
            nsp = n + m  # s_0 fixed to +1 by global Z2 symmetry
            states = ((np.arange(2**nsp)[:, None] >> np.arange(nsp)) & 1) * 2 - 1
            S = np.concatenate([np.ones((len(states), 1), dtype=int), states], axis=1)
            E = helicity_energy(L, S)
            sat = dpll(f) is not None
            ex_tot += 1
            if (E.min() == -2 * m) != sat:
                ex_bad += 1
            # also: minimum energy = -2m + 4 * MAXSAT-deficit
            best = min(eval_formula(f, np.array(x)) for x in itertools.product([-1, 1], repeat=n))
            if E.min() != -2 * m + 4 * best:
                ex_bad += 1
    res["exhaustive_violations"] = [ex_bad, ex_tot]

    # linking-number magnitude / size statistics (polynomial encoding size)
    stats = []
    for n in range(3, 17):
        f = random_formula(n, int(round(4.26 * n)), rng)
        L = encode(f)
        stats.append(
            dict(n=n, m=f.m, rings=int(L.shape[0]), total_clasps=int(np.abs(np.triu(L, 1)).sum()),
                 max_abs_lk=int(np.abs(L).max()))
        )
    res["size"] = stats
    print(json.dumps(res, indent=1))
    save("verify.json", res)
    return res


# --------------------------------------------------------------------------
# relax: three relaxation dynamics on the helicity landscape
# --------------------------------------------------------------------------


def quench(L, rng, R, max_flips=100000):
    """Zero-temperature asynchronous single-flip descent ("reconnection quench")."""
    n = L.shape[0]
    S = rng.choice([-1, 1], size=(R, n))
    flips = np.zeros(R, dtype=int)
    for _ in range(max_flips):
        F = S @ L  # local fields
        dH = -2 * S * F  # energy change of flipping i
        unstable = dH < 0
        act = unstable.any(axis=1)
        if not act.any():
            break
        r = rng.random((R, n)) * unstable
        i = r.argmax(axis=1)
        idx = np.nonzero(act)[0]
        S[idx, i[idx]] *= -1
        flips[idx] += 1
    return S, flips


def analog_flow(L, rng, R, init_amp, dt=0.02, tmax=400.0, tol=1e-5):
    """Gradient flow of H on the box [-1,1]^n (soft circulation amplitude sigma_i = Gamma_i/Gamma)."""
    n = L.shape[0]
    X = rng.uniform(-init_amp, init_amp, size=(R, n))
    t_conv = np.full(R, np.inf)
    active = np.ones(R, dtype=bool)
    # normalise by the largest row sum so that the time unit is comparable across N
    scale = np.abs(L).sum(axis=1).max()
    t = 0.0
    while t < tmax and active.any():
        G = X[active] @ L / scale
        Xn = np.clip(X[active] - dt * G * 4.0, -1, 1)
        move = np.abs(Xn - X[active]).max(axis=1) / dt
        X[active] = Xn
        t += dt
        done = move < tol
        ia = np.nonzero(active)[0]
        t_conv[ia[done]] = t
        active[ia[done]] = False
    return X, t_conv


def anneal(L, rng, R, sweeps, b0=0.05, b1=2.5):
    n = L.shape[0]
    scale = np.abs(L).sum(axis=1).mean()
    S = rng.choice([-1, 1], size=(R, n))
    betas = np.geomspace(b0, b1, sweeps) / scale * 6.0
    for beta in betas:
        for i in rng.permutation(n):
            dH = -2 * S[:, i] * (S @ L[:, i])
            acc = (dH <= 0) | (rng.random(R) < np.exp(-beta * np.clip(dH, 0, None)))
            S[acc, i] *= -1
    return S


def cmd_relax(args):
    rng = np.random.default_rng(args.seed)
    Ns = [3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24]
    rows = []
    for n in Ns:
        agg = dict(n=n, alpha=args.alpha, inst=args.inst, R=args.R)
        keys = ["p_quench", "flips", "p_flow_small", "t_flow_small", "p_flow_rand", "t_flow_rand",
                "p_sa", "kmax_stuck", "gap_stuck"]
        acc = {k: [] for k in keys}
        t0 = time.time()
        for _ in range(args.inst):
            f = random_sat_formula(n, args.alpha, rng)
            L = encode(f)
            eg = ground_energy(f)
            S, flips = quench(L, rng, args.R)
            E = helicity_energy(L, S)
            ok = E == eg
            acc["p_quench"].append(ok.mean())
            acc["flips"].append(flips.mean())
            if (~ok).any():
                acc["gap_stuck"].append(((E[~ok] - eg) / 4).mean())  # unsatisfied clauses at stuck minima
            for tag, amp in (("small", 0.01), ("rand", 1.0)):
                X, tc = analog_flow(L, rng, args.R, amp)
                Sg = np.where(X >= 0, 1, -1)
                Eg = helicity_energy(L, Sg)
                acc[f"p_flow_{tag}"].append((Eg == eg).mean())
                fin = np.isfinite(tc)
                acc[f"t_flow_{tag}"].append(np.median(tc[fin]) if fin.any() else np.nan)
            Ss = anneal(L, rng, args.R, args.sweeps)
            acc["p_sa"].append((helicity_energy(L, Ss) == eg).mean())
        for k in keys:
            if acc[k]:
                agg[k] = float(np.nanmean(acc[k]))
        agg["spins"] = 1 + n + int(round(args.alpha * n))
        agg["wall_s"] = time.time() - t0
        rows.append(agg)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()}, flush=True)
    save("relax.json", rows)
    return rows


# --------------------------------------------------------------------------
# Gauss linking integral for polygons (Klenin & Langowski 2000)
# --------------------------------------------------------------------------


def _unit(v):
    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(nrm, 1e-300)


def gauss_linking_pair(P, Q):
    """Linking number of two closed polygons P (a,3), Q (b,3). Exact for non-intersecting polygons."""
    P2 = np.roll(P, -1, axis=0)
    Q2 = np.roll(Q, -1, axis=0)
    tot = 0.0
    chunk = max(1, int(4e5 // len(Q)))
    for s in range(0, len(P), chunk):
        r1 = P[s : s + chunk, None, :]
        r2 = P2[s : s + chunk, None, :]
        r3 = Q[None, :, :]
        r4 = Q2[None, :, :]
        r13, r14, r23, r24 = r3 - r1, r4 - r1, r3 - r2, r4 - r2
        n1 = _unit(np.cross(r13, r14))
        n2 = _unit(np.cross(r14, r24))
        n3 = _unit(np.cross(r24, r23))
        n4 = _unit(np.cross(r23, r13))
        cl = lambda x: np.clip(x, -1, 1)
        om = (np.arcsin(cl((n1 * n2).sum(-1))) + np.arcsin(cl((n2 * n3).sum(-1)))
              + np.arcsin(cl((n3 * n4).sum(-1))) + np.arcsin(cl((n4 * n1).sum(-1))))
        sg = np.sign((np.cross(r4 - r3, r2 - r1) * r13).sum(-1))
        tot += (om * sg).sum()
    return tot / (4 * np.pi)


def gauss_linking_matrix(curves):
    k = len(curves)
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            M[i, j] = M[j, i] = gauss_linking_pair(curves[i], curves[j])
    return M


def min_distance_between(curves, samples=3):
    """Smallest distance between distinct components (segment midpoints/vertices, refined)."""
    best = np.inf
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            best = min(best, seg_distance_min(curves[i], curves[j], samples))
    return best


def seg_distance_min(P, Q, samples=3):
    """Approximate minimal distance between polygons by dense sampling of both."""
    def dense(C):
        C2 = np.roll(C, -1, axis=0)
        ts = np.linspace(0, 1, samples + 1)[:-1]
        return (C[:, None, :] * (1 - ts)[None, :, None] + C2[:, None, :] * ts[None, :, None]).reshape(-1, 3)
    A, B = dense(P), dense(Q)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(B).query(A)
    return float(d.min())


# --------------------------------------------------------------------------
# Explicit link realisation: flat circles + clasp "fingers"
# --------------------------------------------------------------------------


def circle_points(center, R, npts, phase=0.0):
    th = phase + 2 * np.pi * np.arange(npts) / npts
    return np.stack([center[0] + R * np.cos(th), center[1] + R * np.sin(th), np.zeros(npts)], axis=1)


class LinkBuilder:
    """Realise a symmetric integer linking matrix by unknotted components.

    Component i is a flat circle in the plane z=0.  Every unit of |Lk_ij| (i<j) is one *clasp*: a thin
    finger of component i leaves the rim, flies over the plane along an arch, dives through the disc of
    component j just inside its rim, passes under the rim and returns outside the rim along a second,
    slightly higher arch.  A clasp changes Lk(i,j) by +-1 and no other pairwise linking number.
    Arch heights are drawn at random; `build` retries until the Gauss integral reproduces Lk exactly
    and the components keep a minimal clearance.
    """

    sign_rule = 1

    def __init__(self, Lk, d=0.06, seg=0.5, seed=0):
        self.Lk = np.array(Lk, dtype=int)
        self.k = self.Lk.shape[0]
        self.d, self.seg = d, seg
        self.rng = np.random.default_rng(seed)
        att = np.abs(np.triu(self.Lk, 1)).sum(axis=0) + np.abs(np.triu(self.Lk, 1)).sum(axis=1)
        self.R = np.maximum(1.0, 0.13 * att)
        self.slot_off = np.zeros(self.k)
        self.gapf = 1.0
        self.centers = self.layout()

    def layout(self):
        """Ring centres on a circle, radius chosen so no chord between two rings passes near a third."""
        k = self.k
        if k == 1:
            return np.zeros((1, 2))
        rho = 2.0 * self.R.max() + 1.0
        while True:
            ang = 2 * np.pi * np.arange(k) / k
            C = rho * np.stack([np.cos(ang), np.sin(ang)], axis=1)
            ok = np.linalg.norm(C[0] - C[1]) > self.R[0] + self.R[1] + 0.8
            for a in range(k):
                for b in range(a + 1, k):
                    for c in range(k):
                        if c in (a, b):
                            continue
                        if self._pt_seg_dist(C[c], C[a], C[b]) < self.R[c] + 0.35:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                return C
            rho *= 1.12

    def clasp_list(self):
        out = []
        for i in range(self.k):
            for j in range(i + 1, self.k):
                c = int(self.Lk[i, j])
                out += [(i, j, 1 if c > 0 else -1)] * abs(c)
        return out

    def assign_slots(self, clasps):
        events = [[] for _ in range(self.k)]
        for e, (i, j, _) in enumerate(clasps):
            events[i].append((e, 0, j))
            events[j].append((e, 1, i))
        slot = {}
        for r in range(self.k):
            ev = events[r]
            if not ev:
                continue
            phi = [math.atan2(*(self.centers[p] - self.centers[r])[::-1]) % (2 * np.pi) for (_, _, p) in ev]
            order = sorted(range(len(ev)), key=lambda t: (phi[t], ev[t][0], ev[t][1]))
            gap = 0.55 * self.gapf / self.R[r]
            ang = {}
            prev = None
            for t in order:
                a = phi[t] + self.slot_off[r] * 0.0
                if prev is not None and a < prev + gap:
                    a = prev + gap
                ang[t] = a
                prev = a
            # recentre the fan on the partner directions to avoid drift
            shift = np.mean([ang[t] - phi[t] for t in order])
            for t in order:
                slot[(ev[t][0], ev[t][1])] = (ang[t] - shift + self.slot_off[r]) % (2 * np.pi)
        return slot

    @staticmethod
    def _pt_seg_dist(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        return np.linalg.norm(p - (a + t * ab))

    def geometry(self, clasps):
        """Planar skeleton of every clasp (risers and plateau segments), no heights yet."""
        d = self.d
        slot = self.assign_slots(clasps)
        geo = []
        for e, (i, j, sg) in enumerate(clasps):
            ai, aj = slot[(e, 0)], slot[(e, 1)]
            ci = np.array([*self.centers[i], 0.0])
            cj = np.array([*self.centers[j], 0.0])
            ei = np.array([math.cos(ai), math.sin(ai), 0.0])
            ti = np.array([-math.sin(ai), math.cos(ai), 0.0])
            ej = np.array([math.cos(aj), math.sin(aj), 0.0])
            q_minus = ci + self.R[i] * ei - 0.03 * ti
            q_plus = ci + self.R[i] * ei + 0.03 * ti
            inner = cj + (self.R[j] - d) * ej
            outer = cj + (self.R[j] + d) * ej
            if sg * self.sign_rule < 0:
                inner, outer = outer, inner
            geo.append(dict(i=i, ang=ai, q_minus=q_minus, q_plus=q_plus, inner=inner, outer=outer))
        return geo

    def levels(self, geo, clear=0.05):
        """Heights such that no plateau of a finger passes through a riser of a higher-reaching finger.

        Returns None if the 'passes over' relation is cyclic (caller re-randomises slots)."""
        E = len(geo)
        over = [set() for _ in range(E)]  # over[g] = fingers whose risers g's plateau crosses (g must be higher)
        for g in range(E):
            plat = [(geo[g]["q_minus"], geo[g]["inner"]), (geo[g]["outer"], geo[g]["q_plus"])]
            for f in range(E):
                if f == g:
                    continue
                for key in ("q_minus", "q_plus", "inner", "outer"):
                    p = geo[f][key]
                    if any(self._pt_seg_dist(p[:2], a[:2], b[:2]) < clear for a, b in plat):
                        over[g].add(f)
        indeg = {g: len(over[g]) for g in range(E)}
        order, ready = [], [g for g in range(E) if indeg[g] == 0]
        # g is above f  =>  f must be placed before g (lower): process fingers with no "must be above" deps
        remaining = set(range(E))
        lvl = {}
        while remaining:
            cand = [g for g in remaining if all(f in lvl for f in over[g])]
            if not cand:
                return None
            self.rng.shuffle(cand)
            for g in cand:
                lvl[g] = len(lvl)
                remaining.discard(g)
        return lvl

    def build_once(self, clasps, perm=None):
        geo = None
        for _ in range(2000):
            geo = self.geometry(clasps)
            lvl = self.levels(geo)
            if lvl is not None:
                break
            self.slot_off = self.rng.uniform(-0.02, 0.02, size=self.k)
            self.gapf = min(1.5, self.gapf * 1.02)
        else:
            raise RuntimeError("cyclic over-pass relation")
        fingers = [[] for _ in range(self.k)]
        for e, g in enumerate(geo):
            z1 = 0.55 + 0.32 * lvl[e]
            z2 = z1 + 0.12
            qm, qp, inn, out = g["q_minus"], g["q_plus"], g["inner"], g["outer"]
            pts = [qm, qm + [0, 0, z1], inn + [0, 0, z1], inn, inn + [0, 0, -0.35],
                   out + [0, 0, -0.35], out, out + [0, 0, z2], qp + [0, 0, z2], qp]
            fingers[g["i"]].append((g["ang"], [np.array(p, float) for p in pts]))
        curves = []
        for i in range(self.k):
            npts = max(24, int(2 * np.pi * self.R[i] / self.seg))
            base = circle_points(self.centers[i], self.R[i], npts)
            angs = 2 * np.pi * np.arange(npts) / npts
            fs = sorted(fingers[i], key=lambda t: t[0])
            poly, fi = [], 0
            for idx in range(npts):
                a_next = angs[idx + 1] if idx + 1 < npts else 2 * np.pi
                poly.append(base[idx])
                while fi < len(fs) and fs[fi][0] < a_next:
                    poly.extend(fs[fi][1])
                    fi += 1
            curves.append(densify(np.array(poly, float), self.seg))
        return curves

    def build(self, tries=40, clearance=0.012):
        clasps = self.clasp_list()
        best = None
        for t in range(tries):
            perm = self.rng.permutation(len(clasps))
            curves = self.build_once(clasps, perm)
            M = gauss_linking_matrix(curves)
            err = np.abs(M - self.Lk).max()
            dmin = min_distance_between(curves, 8)
            if best is None or err < best[0]:
                best = (err, dmin, curves, t + 1)
            if err < 1e-6 and dmin > clearance:
                return curves, dict(tries=t + 1, err=float(err), dmin=float(dmin))
        return best[2], dict(tries=best[3], err=float(best[0]), dmin=float(best[1]), failed=True)


def densify(P, h):
    """Subdivide closed polygon so no segment is longer than h."""
    P2 = np.roll(P, -1, axis=0)
    seglen = np.linalg.norm(P2 - P, axis=1)
    pts = []
    for a, b, l in zip(P, P2, seglen):
        m = max(1, int(math.ceil(l / h)))
        for t in range(m):
            pts.append(a + (b - a) * t / m)
    return np.array(pts)


def calibrate_sign():
    """One clasp between two circles must give |Lk| = 1; return the sign convention."""
    lb = LinkBuilder(np.array([[0, 1], [1, 0]]))
    lb.sign_rule = 1
    curves = lb.build_once(lb.clasp_list(), [0])
    v = gauss_linking_pair(curves[0], curves[1])
    assert abs(abs(v) - 1) < 1e-6, v
    return int(round(v))


def realize_link(Lk, **kw):
    sgn = calibrate_sign()
    lb = LinkBuilder(Lk, **{k: v for k, v in kw.items() if k in ("d", "seg", "seed")})
    lb.sign_rule = sgn
    curves, info = lb.build(**{k: v for k, v in kw.items() if k in ("tries", "clearance")})
    lb.info = info
    return curves, lb


def curve_length(C):
    return float(np.linalg.norm(np.roll(C, -1, axis=0) - C, axis=1).sum())


def max_curvature(C):
    """Discrete (turning angle / mean adjacent length) curvature at vertices."""
    a = C - np.roll(C, 1, axis=0)
    b = np.roll(C, -1, axis=0) - C
    la, lb_ = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cosang = np.clip((a * b).sum(1) / (la * lb_), -1, 1)
    return np.arccos(cosang) / (0.5 * (la + lb_))


def cmd_link(args):
    rng = np.random.default_rng(args.seed)
    rows = []
    sgn = calibrate_sign()
    print("sign calibration:", sgn)
    for n, alpha in [(3, 1.0), (3, 2.0), (3, 3.0), (4, 3.0), (4, 4.26)]:
        f = random_formula(n, max(2, int(round(alpha * n))), rng)
        L = encode(f)
        t0 = time.time()
        curves, lb = realize_link(L, seg=1.2)
        M = gauss_linking_matrix(curves)
        err = np.abs(M - L).max()
        dmin = min_distance_between(curves, 8)
        length = sum(curve_length(c) for c in curves)
        kmax = max(max_curvature(c).max() for c in curves)
        # helicity of the actual geometry for several spin states vs. the Ising energy
        Ssp = rng.choice([-1, 1], size=(20, L.shape[0]))
        Hgeom = np.array([0.5 * (s @ M @ s) for s in Ssp])
        Hising = helicity_energy(L, Ssp)
        row = dict(n=n, m=f.m, build=lb.info, rings=int(L.shape[0]), clasps=int(np.abs(np.triu(L, 1)).sum()),
                   nodes=int(sum(len(c) for c in curves)), max_lk_error=float(err),
                   max_helicity_error=float(np.abs(Hgeom - Hising).max()),
                   min_component_distance=float(dmin), total_length=float(length),
                   max_discrete_curvature=float(kmax),
                   ropelength_upper=float(length / (dmin / 2)), wall_s=time.time() - t0)
        rows.append(row)
        print(row, flush=True)
    save("link.json", rows)
    return rows


# --------------------------------------------------------------------------
# Biot-Savart filament dynamics with Rosenhead-Moore regularisation
# --------------------------------------------------------------------------


class Filaments:
    """Closed polylines with circulation Gamma_i (+- Gamma)."""

    def __init__(self, curves, gammas, core=0.05):
        self.curves = [np.array(c, float) for c in curves]
        self.gam = np.array(gammas, float)
        self.core = core
        self.sizes = [len(c) for c in self.curves]
        self.offs = np.concatenate([[0], np.cumsum(self.sizes)])
        self.owner = np.repeat(np.arange(len(curves)), self.sizes)

    def flat(self):
        return np.concatenate(self.curves)

    def unflat(self, X):
        return [X[self.offs[i] : self.offs[i + 1]] for i in range(len(self.curves))]

    def velocity(self, X):
        Xn = np.empty_like(X)
        for i in range(len(self.curves)):
            a, b = self.offs[i], self.offs[i + 1]
            Xn[a:b] = np.roll(X[a:b], -1, axis=0)
        seg = Xn - X
        mid = 0.5 * (X + Xn)
        gamma_seg = self.gam[self.owner]
        V = np.zeros_like(X)
        a2 = self.core**2
        for s in range(0, len(X), 400):
            r = X[s : s + 400, None, :] - mid[None, :, :]
            r2 = (r**2).sum(-1) + a2
            cr = np.cross(seg[None, :, :], r)
            V[s : s + 400] = (cr * (gamma_seg[None, :, None] / (4 * np.pi * r2**1.5)[:, :, None])).sum(1)
        return V

    def energy_helicity_proxy(self, X):
        return None


def ring(center, R, n, normal=(0, 0, 1), sense=+1):
    th = 2 * np.pi * np.arange(n) / n * sense
    nz = np.array(normal, float)
    nz /= np.linalg.norm(nz)
    t = np.cross(nz, [1, 0, 0]) if abs(nz[0]) < 0.9 else np.cross(nz, [0, 1, 0])
    t /= np.linalg.norm(t)
    u = np.cross(nz, t)
    return np.array(center) + R * (np.cos(th)[:, None] * t + np.sin(th)[:, None] * u)


def rk4(fil, X, dt):
    k1 = fil.velocity(X)
    k2 = fil.velocity(X + 0.5 * dt * k1)
    k3 = fil.velocity(X + 0.5 * dt * k2)
    k4 = fil.velocity(X + dt * k3)
    return X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def kinetic_energy(fil, X):
    """E = (1/2) sum_ij Gamma_i Gamma_j oint oint t_i.t_j / (4 pi |r-r'|)  (regularised)."""
    curves = fil.unflat(X)
    E = 0.0
    tang = [np.roll(c, -1, 0) - c for c in curves]
    mid = [0.5 * (c + np.roll(c, -1, 0)) for c in curves]
    for i in range(len(curves)):
        for j in range(len(curves)):
            r2 = ((mid[i][:, None, :] - mid[j][None, :, :]) ** 2).sum(-1) + fil.core**2
            E += 0.5 * fil.gam[i] * fil.gam[j] * ((tang[i] @ tang[j].T) / (4 * np.pi * np.sqrt(r2))).sum()
    return E


def diagnostics(fil, X):
    curves = fil.unflat(X)
    kmax = max(max_curvature(c).max() for c in curves)
    dmin = np.inf
    for i in range(len(curves)):
        for j in range(i + 1, len(curves)):
            dmin = min(dmin, seg_distance_min(curves[i], curves[j], samples=2))
    length = sum(curve_length(c) for c in curves)
    return dict(kmax=float(kmax), dmin=float(dmin), length=float(length), energy=float(kinetic_energy(fil, X)))


def run_dynamics(fil, dt, steps, every, lk_every=None):
    X = fil.flat()
    hist = []
    for it in range(steps + 1):
        if it % every == 0:
            d = diagnostics(fil, X)
            d["t"] = it * dt
            if lk_every:
                M = gauss_linking_matrix(fil.unflat(X)) if len(fil.curves) > 1 else None
                if M is not None:
                    d["lk_max_drift"] = float(np.abs(M - fil.lk0).max()) if hasattr(fil, "lk0") else 0.0
            hist.append(d)
        if it < steps:
            X = rk4(fil, X, dt)
    return hist, X


def cmd_dynamics(args):
    res = {}
    # 1. single ring: propagation speed vs Kelvin formula  U = Gamma/(4 pi R) (ln(8R/a) - 1/4)
    R0, n0, a = 1.0, 128, 0.05
    f1 = Filaments([ring([0, 0, 0], R0, n0)], [1.0], core=a)
    X = f1.flat()
    dt = 0.05
    z0 = X[:, 2].mean()
    for _ in range(20):
        X = rk4(f1, X, dt)
    U = (X[:, 2].mean() - z0) / (20 * dt)
    kelvin = 1.0 / (4 * np.pi * R0) * (np.log(8 * R0 / a) - 0.25)
    res["ring_speed"] = dict(numerical=float(U), kelvin=float(kelvin), rel_err=float(abs(U - kelvin) / kelvin),
                             note="Rosenhead-Moore core a is an effective (not exactly Kelvin) core: expect O(1) log differences")

    # 2. leapfrogging of two coaxial same-sign rings: energy and linking conservation
    f2 = Filaments([ring([0, 0, 0], 1.0, 96), ring([0, 0, 0.8], 1.0, 96)], [1.0, 1.0], core=0.08)
    h2, _ = run_dynamics(f2, 0.05, 160, 20)
    res["leapfrog"] = h2

    # 3. Hopf link (two rings linked once) with a resolution study: nodes/ring and time step are refined
    #    together; a trustworthy window is where energy is conserved to <1% and the answers agree.
    conv = []
    for npr, dt_ in [(96, 0.04), (192, 0.02), (384, 0.01)]:
        ha = ring([0, 0, 0], 1.0, npr, normal=(0, 0, 1))
        hb = ring([1.0, 0, 0], 1.0, npr, normal=(1, 0, 0))
        fh = Filaments([ha, hb], [1.0, 1.0], core=0.08)
        fh.lk0 = gauss_linking_matrix(fh.curves)
        tfin = 4.0
        hist, _ = run_dynamics(fh, dt_, int(round(tfin / dt_)), int(round(0.4 / dt_)), lk_every=True)
        e0 = hist[0]["energy"]
        for h in hist:
            h["energy_drift_rel"] = (h["energy"] - e0) / e0
        conv.append(dict(nodes_per_ring=npr, dt=dt_, history=hist))
        print("hopf", npr, dt_, [(round(h["t"], 2), round(h["kmax"], 2), round(h["dmin"], 3), round(h["energy_drift_rel"], 4)) for h in hist], flush=True)
    res["hopf_convergence"] = conv
    res["hopf_lk0"] = fh.lk0.tolist()

    # 4. encoded tiny 3-SAT instances (N variables)
    rng = np.random.default_rng(args.seed)
    enc = []
    for n, m in [(3, 1), (3, 2), (3, 3)]:
        f = random_formula(n, m, rng)
        L = encode(f)
        curves, lb = realize_link(L, seg=0.45)
        s = assignment_to_spins(f, np.ones(n, dtype=int))
        fil = Filaments(curves, s.astype(float), core=0.1)
        fil.lk0 = gauss_linking_matrix(curves)
        t0 = time.time()
        v0 = fil.velocity(fil.flat())
        hist, Xf = run_dynamics(fil, args.dt, args.steps, max(1, args.steps // 4), lk_every=True)
        row = dict(n=n, m=m, rings=len(curves), nodes=int(sum(len(c) for c in curves)),
                   v0max=float(np.linalg.norm(v0, axis=1).max()), history=hist, wall_s=time.time() - t0)
        enc.append(row)
        print({k: v for k, v in row.items() if k != "history"}, hist[0], hist[-1], flush=True)
    res["encoded"] = enc
    save("dynamics.json", res)
    return res


# --------------------------------------------------------------------------
# plots / driver
# --------------------------------------------------------------------------


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(OUT, "relax.json")) as fh:
        rows = json.load(fh)
    n = np.array([r["n"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, lab in [("p_quench", "reconnection quench"), ("p_flow_small", "analog flow (small init)"),
                   ("p_flow_rand", "analog flow (random init)"), ("p_sa", "annealing")]:
        ax[0].semilogy(n, [max(r[k], 1e-4) for r in rows], "o-", label=lab)
    ax[0].set_xlabel("N variables")
    ax[0].set_ylabel("P(ground state = SAT)")
    ax[0].legend()
    ax[1].semilogy(n, [r["t_flow_small"] for r in rows], "o-", label="small init")
    ax[1].semilogy(n, [r["t_flow_rand"] for r in rows], "s-", label="random init")
    ax[1].set_xlabel("N variables")
    ax[1].set_ylabel("median relaxation time (flow units)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "relax.png"), dpi=130)
    plt.close(fig)

    dp = os.path.join(OUT, "dynamics.json")
    if os.path.exists(dp):
        with open(dp) as fh:
            dyn = json.load(fh)
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        for c in dyn["hopf_convergence"]:
            t = [h["t"] for h in c["history"]]
            lab = f"{c['nodes_per_ring']} nodes, dt={c['dt']}"
            ax[0].semilogy(t, [h["kmax"] for h in c["history"]], "o-", label=lab)
            ax[1].semilogy(t, [h["dmin"] for h in c["history"]], "o-", label=lab)
            ax[2].semilogy(t, [max(abs(h["energy_drift_rel"]), 1e-5) for h in c["history"]], "o-", label=lab)
        ax[0].set_ylabel("max discrete curvature")
        ax[1].set_ylabel("min distance between components")
        ax[2].set_ylabel("|relative energy drift|")
        for a in ax:
            a.set_xlabel("t")
            a.legend()
        fig.suptitle("Hopf link, Biot-Savart (core 0.08): resolution study")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "hopf.png"), dpi=130)
        plt.close(fig)


def cmd_fit(args):
    with open(os.path.join(OUT, "relax.json")) as fh:
        rows = json.load(fh)
    n = np.array([r["n"] for r in rows], float)
    sel = n >= 6
    out = {}
    for k in ("p_quench", "p_flow_small", "p_flow_rand", "p_sa"):
        y = np.array([r[k] for r in rows])
        a, b = np.polyfit(n[sel], np.log(y[sel]), 1)
        res = np.log(y[sel]) - (a * n[sel] + b)
        # power-law alternative  ln p = c - g ln N
        a2, b2 = np.polyfit(np.log(n[sel]), np.log(y[sel]), 1)
        res2 = np.log(y[sel]) - (a2 * np.log(n[sel]) + b2)
        out[k] = dict(exp_rate_per_var=float(a), exp_rms=float(np.sqrt((res**2).mean())),
                      powerlaw_exponent=float(a2), power_rms=float(np.sqrt((res2**2).mean())),
                      e_fold_N=float(-1 / a))
    for k in ("flips", "t_flow_small", "t_flow_rand", "gap_stuck"):
        y = np.array([r[k] for r in rows])
        lin = np.polyfit(n[sel], y[sel], 1)
        pw = np.polyfit(np.log(n[sel]), np.log(y[sel]), 1)
        ex = np.polyfit(n[sel], np.log(y[sel]), 1)
        rl = y[sel] - np.polyval(lin, n[sel])
        out[k] = dict(linear_slope=float(lin[0]), linear_intercept=float(lin[1]),
                      linear_rms_rel=float(np.sqrt(((rl / y[sel]) ** 2).mean())),
                      loglog_exponent=float(pw[0]), semilog_rate=float(ex[0]))
    save("fits.json", out)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["verify", "relax", "link", "dynamics", "plot", "fit", "all"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--exhaustive", type=int, default=6)
    ap.add_argument("--inst", type=int, default=25)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--sweeps", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()
    cmds = dict(verify=cmd_verify, relax=cmd_relax, link=cmd_link, dynamics=cmd_dynamics, plot=cmd_plot, fit=cmd_fit)
    if args.cmd == "all":
        for c in ("verify", "relax", "link", "dynamics", "plot", "fit"):
            cmds[c](args)
    else:
        cmds[args.cmd](args)


if __name__ == "__main__":
    main()
