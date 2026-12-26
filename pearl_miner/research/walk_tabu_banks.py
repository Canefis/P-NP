#!/usr/bin/env python3
"""Walk_Tabu (experiments/evolve_walk.py: wm=1, noise=0.1, freebie, tabu=5) on the kernel-780 bank-conflict problem.

sat    one 128-column block as literal 3-SAT: x[column][group], one group per column, 8 columns per
       group, and at most T columns of one residue per (group, stream); solved with `run_walk`.
swap   the same walk rule on the swap neighbourhood (the two cardinality constraints hold by
       construction): take a random column of a fullest (group, stream, residue) cell, score every
       exchange by the weighted wavefront change, keep the last 5 moved columns tabu.
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "experiments"))
from bank_sim import W, block, cost, greedy, lower_bound, swap_search  # noqa: E402
from evolve_walk import run_walk  # noqa: E402

GENOME = dict(wm=1.0, noise=0.1, freebie=True, tabu=5, adapt=False, T_stall=0, ins="none", max_ins=0)


class Cnf:
    def __init__(self, n):
        self.n, self.cl = n, []

    def var(self):
        self.n += 1
        return self.n

    def add(self, *lits):
        if len(lits) == 3:
            self.cl.append(lits)
        else:
            z = self.var()
            self.add(*lits, z)
            self.add(*lits, -z)

    def at_most(self, lits, k):
        """Sequential counter."""
        if len(lits) <= k:
            return
        prev = []
        for i, x in enumerate(lits):
            cur = [self.var() for _ in range(min(i + 1, k))] if i + 1 < len(lits) else []
            if cur:
                self.add(-x, cur[0])
                for j in range(len(prev)):
                    self.add(-prev[j], cur[j])
                for j in range(1, len(cur)):
                    self.add(-x, -prev[j - 1], cur[j])
            if len(prev) == k:
                self.add(-x, -prev[k - 1])
            prev = cur

    def at_least(self, lits, k):
        self.at_most([-x for x in lits], len(lits) - k)

    def clause_chain(self, lits):
        """One long clause split into 3-literal clauses."""
        while len(lits) > 3:
            y = self.var()
            self.add(lits[0], lits[1], y)
            lits = [-y] + lits[2:]
        self.add(*lits)


def encode(col, bound):
    f = Cnf(128 * 16)
    x = [[c * 16 + g + 1 for g in range(16)] for c in range(128)]
    for c in range(128):
        f.clause_chain(list(x[c]))
        f.at_most(x[c], 1)
    for g in range(16):
        group = [x[c][g] for c in range(128)]
        f.at_most(group, 8)
        for s in range(4):
            for r in range(8):
                f.at_most([x[c][g] for c in range(128) if col[c, s] == r], bound[s])
    return f


def make_inst(f, rng):
    cl = np.array(f.cl)
    n, m = f.n, len(cl)
    V0, sg = np.abs(cl) - 1, np.sign(cl).astype(float)
    deg = np.bincount(V0.ravel(), minlength=n)
    occ_cl = -np.ones((n, deg.max()), dtype=np.int64)
    occ_sg = np.zeros((n, deg.max()))
    order = np.argsort(V0.ravel(), kind="stable")
    pos = np.arange(len(order)) - np.repeat(np.concatenate([[0], np.cumsum(deg)[:-1]]), deg)
    occ_cl[V0.ravel()[order], pos] = order // 3
    occ_sg[V0.ravel()[order], pos] = sg.ravel()[order]
    # Start: the natural column order, auxiliaries off.
    x0 = -np.ones((1, n), dtype=np.int8)
    for c in range(128):
        x0[0, c * 16 + c // 8] = 1
    return SimpleNamespace(n=n, m=m, V0=V0, sgi=sg, occ_cl=occ_cl, occ_sg=occ_sg, deg_n=deg.astype(float),
                           flip_cost=np.zeros(n), nnz=0.0, X0=x0, var=V0 + 1, sg=sg)


def walk_swaps(col, grp, rng, steps, noise=0.1, tabu=5):
    """Walk_Tabu rule over exchanges of two columns; returns the best assignment seen."""
    grp = grp.copy()
    onehot = np.zeros((128, 4, 8), dtype=np.int64)
    for s in range(4):
        onehot[np.arange(128), s, col[:, s]] = 1
    hist = np.zeros((16, 4, 8), dtype=np.int64)
    np.add.at(hist, grp, onehot)

    def gcost(h):
        return ((h.max(-1) - 1) * W).sum(-1)

    cur = gcost(hist).sum()
    best, best_grp, recent = cur, grp.copy(), []
    for _ in range(steps):
        full = hist == hist.max(-1, keepdims=True)
        cells = np.argwhere(full & (hist > 1))
        if not len(cells):
            break
        g, s, r = cells[rng.integers(len(cells))]
        cands = np.nonzero((grp == g) & (col[:, s] == r))[0]
        others = np.nonzero(grp != g)[0]
        gb = grp[others]
        ha = hist[g] - onehot[cands][:, None] + onehot[others][None]
        hb = (hist[gb] - onehot[others])[None] + onehot[cands][:, None]
        d = gcost(ha) + gcost(hb) - gcost(hist[g]) - gcost(hist[gb])[None]
        allowed = np.ones_like(d, dtype=bool)
        if recent:
            allowed[np.isin(cands, recent), :] = False
            allowed[:, np.isin(others, recent)] = False
            allowed |= cur + d < best
        if not allowed.any():
            continue
        score = np.where(allowed, d + 0.01 * rng.random(d.shape), np.inf)
        if rng.random() < noise and not (score <= 0).any():
            i = rng.integers(len(cands))
            j = int(np.argmin(score[i])) if np.isfinite(score[i]).any() else rng.integers(len(others))
        else:
            i, j = np.unravel_index(np.argmin(score), score.shape)
        a, b = cands[i], others[j]
        ga, gbb = grp[a], grp[b]
        hist[ga] += onehot[b] - onehot[a]
        hist[gbb] += onehot[a] - onehot[b]
        grp[a], grp[b] = gbb, ga
        cur += d[i, j]
        recent = (recent + [a, b])[-tabu:]
        if cur < best:
            best, best_grp = cur, grp.copy()
    return best_grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sat", "swap"])
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bound", type=int, default=3, help="sat: max columns of one residue per group and stream")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.mode == "sat":
        col = block(rng)
        f = encode(col, [a.bound] * 4)
        inst = make_inst(f, rng)
        start = int((((inst.sgi * inst.X0[0, inst.V0]) > 0).sum(1) == 0).sum())
        t = time.time()
        _, info = run_walk(inst, GENOME, rng, a.steps)
        print(f"bound T={a.bound}: {inst.n} variables, {inst.m} clauses; violated at start {start}")
        print(f"after {a.steps} flips ({time.time() - t:.0f} s): solved={bool(info['solved'][0])}, fewest violated clauses {int(info['best'][0])}")
        return
    rows = {k: [] for k in ("natural", "greedy", "greedy+strict swaps", "greedy+walk_tabu", "lower_bound")}
    secs = 0.0
    for _ in range(a.blocks):
        col = block(rng)
        g = greedy(col)
        t = time.time()
        wt = walk_swaps(col, swap_search(col, g), rng, a.steps)
        secs += time.time() - t
        for k, v in (("natural", cost(np.arange(128) // 8, col)), ("greedy", cost(g, col)),
                     ("greedy+strict swaps", cost(swap_search(col, g), col)), ("greedy+walk_tabu", cost(wt, col)),
                     ("lower_bound", lower_bound(col))):
            rows[k].append(v)
    base = np.mean(rows["natural"])
    for k, v in rows.items():
        print(f"{k:22s} removed vs natural {100 * (1 - np.mean(v) / base):5.1f} %")
    print(f"walk_tabu: {secs / a.blocks:.1f} s per block on one CPU core")


if __name__ == "__main__":
    main()
