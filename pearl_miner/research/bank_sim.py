#!/usr/bin/env python3
"""Offline model of the kernel-780 K-column order problem (shared-memory bank conflicts).

A 128-column K block is split into 16 groups of 8 columns (one ldmatrix phase each).  Each column
reads basis components (A+, A-, B+, B-); the bank group of a component is `comp mod 8`.  A phase
costs `max multiplicity` wavefronts per stream; streams are issued 10, 10, 16, 16 times per K step.
Compared: natural order, the on-GPU greedy of `reorder_pairs`, greedy + best-improvement swaps,
and the pigeonhole lower bound.
"""
import argparse

import numpy as np

W = np.array([10, 10, 16, 16], dtype=float)


def block(rng):
    return rng.integers(0, 128, size=(128, 4)) % 8


def cost(groups, col):
    """Extra wavefronts (weighted) of an assignment: groups[c] in 0..15."""
    h = np.zeros((16, 4, 8), dtype=np.int64)
    for s in range(4):
        np.add.at(h[:, s], (groups, col[:, s]), 1)
    return float(((h.max(-1) - 1) * W).sum())


def lower_bound(col):
    """Per stream: the fullest residue class needs n_r - 16 extra slots over 16 phases, and at most
    min_r n_r phases can hold all 8 residues once."""
    lb = 0.0
    for s in range(4):
        n = np.bincount(col[:, s], minlength=8)
        lb += W[s] * max(n.max() - 16, 16 - n.min(), 0)
    return lb


def greedy(col):
    hist = np.zeros((16, 4, 8), dtype=np.int64)
    size = np.zeros(16, dtype=np.int64)
    grp = np.zeros(128, dtype=np.int64)
    for c in range(128):
        cnt = hist[:, np.arange(4), col[c]]
        mx = np.maximum(hist.max(-1), 1)
        delta = ((cnt + 1 > mx) * W).sum(1)
        key = np.where(size < 8, delta * 256 + size * 16 + np.arange(16), np.inf)
        g = int(np.argmin(key))
        hist[g, np.arange(4), col[c]] += 1
        size[g] += 1
        grp[c] = g
    return grp


def swap_search(col, grp, sweeps=20):
    """Best-improvement pairwise swaps between groups; cost maintained per group."""
    grp = grp.copy()
    onehot = np.zeros((128, 4, 8), dtype=np.int64)
    for s in range(4):
        onehot[np.arange(128), s, col[:, s]] = 1
    hist = np.zeros((16, 4, 8), dtype=np.int64)
    np.add.at(hist, grp, onehot)

    def gcost(h):
        return ((h.max(-1) - 1) * W).sum(-1)

    for _ in range(sweeps):
        improved = False
        for a in range(128):
            ga = grp[a]
            others = np.nonzero(grp != ga)[0]
            ha = hist[ga] - onehot[a] + onehot[others]
            hb = hist[grp[others]] - onehot[others] + onehot[a]
            d = gcost(ha) + gcost(hb) - gcost(hist[ga]) - gcost(hist[grp[others]])
            j = int(np.argmin(d))
            if d[j] < 0:
                b = others[j]
                gb = grp[b]
                hist[ga] += onehot[b] - onehot[a]
                hist[gb] += onehot[a] - onehot[b]
                grp[a], grp[b] = gb, ga
                improved = True
        if not improved:
            break
    return grp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {k: [] for k in ("natural", "greedy", "greedy+swaps", "lower_bound")}
    for _ in range(a.blocks):
        col = block(rng)
        g = greedy(col)
        res["natural"].append(cost(np.arange(128) // 8, col))
        res["greedy"].append(cost(g, col))
        res["greedy+swaps"].append(cost(swap_search(col, g), col))
        res["lower_bound"].append(lower_bound(col))
    base = np.mean(res["natural"])
    for k, v in res.items():
        print(f"{k:14s} extra wavefronts/block {np.mean(v):8.1f}  removed vs natural {100 * (1 - np.mean(v) / base):5.1f} %")
    # Wavefronts per ldmatrix phase (1 is conflict-free): weighted share of the operand-load slots.
    for k in ("natural", "greedy", "greedy+swaps", "lower_bound"):
        print(f"{k:14s} avg wavefronts per phase {1 + np.mean(res[k]) / (16 * W.sum()):.3f}")


if __name__ == "__main__":
    main()
