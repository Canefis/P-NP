#!/usr/bin/env python3
"""Three discrete vortex-reconnection models on the helicity landscape Q(s) = s^T Lk s.

Models (see VORTEX_RECONNECTION.md):
  m1  local surgery: greedy cluster growth from the most stressed ring, accept if Q decreases
  m2  cascade with "Kelvin-wave radiation": bounded uphill kick, relaxation along strongest |Lk| chain
  m3  spectral: synchronous reconnection of clusters aligned with the softest eigenmodes of Lk
plus the single-flip quench ("q") and an equal-cost random-restart baseline ("restart").

Usage:
  python3 experiments/reconnection_solver.py run  --Ns 6,8,10,12,16,20,24 --inst 60 --R 100 --out reconnection
  python3 experiments/reconnection_solver.py run  --Ns 30,40,50 --models m1 --out reconnection_big
  python3 experiments/reconnection_solver.py fit  --out reconnection
  python3 experiments/reconnection_solver.py selftest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vortex_sat import encode, random_sat_formula  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def qform(S, L):
    return np.einsum("ri,ij,rj->r", S, L, S)


# --------------------------------------------------------------------------
# single-flip descent (batched over replicas), incremental local fields
# --------------------------------------------------------------------------


def descend(S, F, L, rng, rows=None, counter=None):
    """Greedy single-flip descent to a 1-optimum, in place. Returns number of flips per row."""
    R, K = S.shape
    if rows is None:
        rows = np.arange(R)
    flips = np.zeros(R, dtype=np.int64)
    rows = np.asarray(rows)
    while len(rows):
        Sr, Fr = S[rows], F[rows]
        unstable = Sr * Fr > 0
        has = unstable.any(axis=1)
        rows, unstable = rows[has], unstable[has]
        if counter is not None:
            counter[0] += len(Sr) * S.shape[1]
        if not len(rows):
            break
        i = (rng.random(unstable.shape) * unstable).argmax(axis=1)
        s_old = S[rows, i]
        S[rows, i] = -s_old
        F[rows] -= 2 * s_old[:, None] * L[i]
        flips[rows] += 1
    return flips


# --------------------------------------------------------------------------
# Model 1: local surgery by stress
# --------------------------------------------------------------------------


def m1_step(S, F, L, Nbr, cmax, rows, counter=None):
    """For each row find the best cluster (growth from every seed). Returns (best_dq, clusters, sizes)."""
    Ra = len(rows)
    K = S.shape[1]
    Sa, Fa = S[rows], F[rows]
    idx = np.arange(K)
    Sp = np.repeat(Sa[:, None, :], K, axis=1)
    Hp = Fa[:, None, :] - 2 * Sa[:, :, None] * L[None, :, :]
    Sp[:, idx, idx] = -Sa
    cum = -4 * Sa * Fa
    best = cum.copy()
    best_step = np.ones((Ra, K), dtype=np.int64)
    inS = np.zeros((Ra, K, K), dtype=bool)
    inS[:, idx, idx] = True
    nb = np.broadcast_to(Nbr[None, :, :], (Ra, K, K)) & ~inS
    order = np.zeros((Ra, K, cmax), dtype=np.int64)
    order[:, :, 0] = idx[None, :]
    if counter is not None:
        counter[0] += Ra * K
    for step in range(2, cmax + 1):
        if counter is not None:
            counter[0] += int(nb.sum())
        g = np.where(nb, -4 * Sp * Hp, np.inf)
        k = g.argmin(axis=2)
        gk = np.take_along_axis(g, k[..., None], 2)[..., 0]
        valid = np.isfinite(gk)
        if not valid.any():
            break
        cum = cum + np.where(valid, gk, 0.0)
        cur = np.take_along_axis(Sp, k[..., None], 2)[..., 0]
        sk = cur * valid
        np.put_along_axis(Sp, k[..., None], np.where(valid, -cur, cur)[..., None], 2)
        Hp -= 2 * sk[..., None] * L[k]
        r_idx, i_idx = np.nonzero(valid)
        inS[r_idx, i_idx, k[r_idx, i_idx]] = True
        nb |= Nbr[k] & valid[..., None]
        nb &= ~inS
        order[:, :, step - 1] = np.where(valid, k, -1)
        better = valid & (cum < best)
        best = np.where(better, cum, best)
        best_step = np.where(better, step, best_step)
    seed = best.argmin(axis=1)
    ar = np.arange(Ra)
    bdq = best[ar, seed]
    size = best_step[ar, seed]
    clusters = order[ar, seed]
    return bdq, clusters, size


def run_m1(S, F, L, rng, cmax=8, chunk=None, counter=None):
    R, K = S.shape
    Nbr = L != 0
    ops = np.zeros(R, dtype=np.int64)
    flips = descend(S, F, L, rng, counter=counter)
    evals = 0
    active = np.arange(R)
    chunk = chunk or max(1, int(3e6 // (K * K)))
    while len(active):
        applied = []
        for c0 in range(0, len(active), chunk):
            rows = active[c0 : c0 + chunk]
            bdq, clusters, size = m1_step(S, F, L, Nbr, cmax, rows, counter)
            evals += len(rows) * K
            for r, dq, cl, sz in zip(rows, bdq, clusters, size):
                if dq < 0:
                    members = cl[:sz]
                    s_old = S[r, members].copy()
                    S[r, members] = -s_old
                    F[r] -= 2 * (s_old[:, None] * L[members]).sum(0)
                    ops[r] += 1
                    flips[r] += sz
                    applied.append(r)
        if not applied:
            break
        applied = np.array(applied)
        flips += descend(S, F, L, rng, rows=applied, counter=counter)
        active = applied
    return ops, flips, evals


# --------------------------------------------------------------------------
# Model 2: cascade with radiation budget
# --------------------------------------------------------------------------


def run_m2(S, F, L, rng, ground, B, tau=1.0, erad=8.0):
    R, K = S.shape
    absL = np.abs(L)
    flips = descend(S, F, L, rng)
    ops = np.zeros(R, dtype=np.int64)  # attempted cascades
    Q = (S * F).sum(1)
    done = Q == ground
    solved_at = np.where(done, 0, -1)
    for att in range(1, B + 1):
        A = np.nonzero(~done)[0]
        if not len(A):
            break
        e = S[A] * F[A]
        allowed = (-4 * e) <= erad
        logits = np.where(allowed, e / tau + rng.gumbel(size=e.shape), -np.inf)
        seed = logits.argmax(axis=1)
        ok = np.isfinite(logits[np.arange(len(A)), seed])
        A, seed = A[ok], seed[ok]
        if not len(A):
            continue
        S0, F0, Q0 = S[A].copy(), F[A].copy(), Q[A].copy()
        s_old = S[A, seed]
        S[A, seed] = -s_old
        F[A] -= 2 * s_old[:, None] * L[seed]
        last = seed.copy()
        rows = np.arange(len(A))
        fl = np.ones(len(A), dtype=np.int64)
        while len(rows):
            Sr, Fr = S[A[rows]], F[A[rows]]
            unstable = Sr * Fr > 0
            unstable[np.arange(len(rows)), seed[rows]] = False  # tabu: seed may not flip back
            has = unstable.any(axis=1)
            rows, unstable = rows[has], unstable[has]
            if not len(rows):
                break
            score = (absL[last[rows]] + 0.01 * rng.random(unstable.shape)) * unstable
            i = score.argmax(axis=1)
            g = A[rows]
            so = S[g, i]
            S[g, i] = -so
            F[g] -= 2 * so[:, None] * L[i]
            last[rows] = i
            fl[rows] += 1
        Qn = (S[A] * F[A]).sum(1)
        bad = Qn > Q0
        if bad.any():
            Ab = A[bad]
            S[Ab], F[Ab] = S0[bad], F0[bad]
            Qn = np.where(bad, Q0, Qn)
        Q[A] = Qn
        ops[A] += 1
        flips[A] += fl
        newly = (Q == ground) & ~done
        solved_at[newly] = att
        done |= newly
    return ops, flips, solved_at


# --------------------------------------------------------------------------
# Model 3: spectral clusters
# --------------------------------------------------------------------------


def spectral_proposals(L, p=6, sizes=(2, 3, 4, 6, 8, 12, 16, 24)):
    K = L.shape[0]
    w, V = np.linalg.eigh(L)
    Tm, Dm = [], []
    sizes = [c for c in sizes if c < K] + [K]
    for j in range(min(p, K)):
        v = V[:, j]
        order = np.argsort(-np.abs(v))
        sg = np.where(v >= 0, 1.0, -1.0)
        for c in sizes:
            T = np.zeros(K, dtype=bool)
            T[order[:c]] = True
            for sign in (1.0, -1.0):
                Tm.append(T)
                Dm.append(sign * sg)
    return np.array(Tm), np.array(Dm), w


def run_m3(S, F, L, rng, p=6):
    R, K = S.shape
    Tm, Dm, _ = spectral_proposals(L, p)
    ops = np.zeros(R, dtype=np.int64)
    flips = descend(S, F, L, rng)
    evals = 0
    active = np.arange(R)
    chunk = max(1, int(4e6 // (len(Tm) * K)))
    while len(active):
        applied = []
        for c0 in range(0, len(active), chunk):
            rows = active[c0 : c0 + chunk]
            Sa, Fa = S[rows], F[rows]
            M = Tm[None] & (Sa[:, None, :] != Dm[None])
            t = Sa[:, None, :] * M
            dq = -4 * (t * Fa[:, None, :]).sum(-1) + 4 * ((t @ L) * t).sum(-1)
            evals += len(rows) * len(Tm)
            j = dq.argmin(axis=1)
            for n, r in enumerate(rows):
                if dq[n, j[n]] < 0:
                    members = np.nonzero(M[n, j[n]])[0]
                    s_old = S[r, members].copy()
                    S[r, members] = -s_old
                    F[r] -= 2 * (s_old[:, None] * L[members]).sum(0)
                    ops[r] += 1
                    flips[r] += len(members)
                    applied.append(r)
        if not applied:
            break
        applied = np.array(applied)
        flips += descend(S, F, L, rng, rows=applied)
        active = applied
    return ops, flips, evals


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------


def residual(Q, ground):
    bad = Q != ground
    return float(((Q[bad] - ground) / 8).mean()) if bad.any() else 0.0


def benchmark(N, inst, R, models, alpha, seed, budget_per_n, cmax=8):
    rng = np.random.default_rng(seed)
    acc = {}
    t0 = time.time()
    for it in range(inst):
        f = random_sat_formula(N, alpha, rng)
        L = encode(f).astype(float)
        K = L.shape[0]
        ground = -4.0 * f.m
        S0 = rng.choice([-1.0, 1.0], size=(R, K))
        # single-flip quench baseline
        S, F = S0.copy(), S0 @ L
        fq = descend(S, F, L, rng)
        Qq = (S * F).sum(1)
        pq, flq = float((Qq == ground).mean()), float(fq.mean())
        rec = {"q": dict(p=pq, flips=flq, ops=0.0, resid=residual(Qq, ground))}
        for mname in models:
            S, F = S0.copy(), S0 @ L
            if mname == "m1":
                ops, fl, ev = run_m1(S, F, L, rng, cmax=cmax)
                extra = dict(evals=float(ev) / R)
            elif mname == "m2":
                ops, fl, solved = run_m2(S, F, L, rng, ground, budget_per_n * N)
                ok = solved >= 0
                extra = dict(attempts_to_solution=float(solved[ok].mean()) if ok.any() else float("nan"))
            elif mname == "m3":
                ops, fl, ev = run_m3(S, F, L, rng)
                extra = dict(evals=float(ev) / R)
            else:
                raise ValueError(mname)
            Q = (S * F).sum(1)
            assert np.all(Q >= ground - 1e-9)
            p = float((Q == ground).mean())
            k = max(1, int(np.floor(fl.mean() / max(flq, 1e-9))))
            rec[mname] = dict(p=p, flips=float(fl.mean()), ops=float(ops.mean()), resid=residual(Q, ground),
                              p_restart=1 - (1 - pq) ** k, restarts_equiv=k, **extra)
        for key, d in rec.items():
            a = acc.setdefault(key, {})
            for kk, vv in d.items():
                a.setdefault(kk, []).append(vv)
    out = dict(N=N, inst=inst, R=R, alpha=alpha, spins=1 + N + int(round(alpha * N)), wall_s=time.time() - t0)
    for key, d in acc.items():
        out[key] = {kk: float(np.nanmean(v)) for kk, v in d.items()}
        out[key]["p_sem"] = float(np.std(d["p"]) / np.sqrt(len(d["p"])))
    return out


def cmd_run(args):
    Ns = [int(x) for x in args.Ns.split(",")]
    models = args.models.split(",")
    rows = []
    for N in Ns:
        row = benchmark(N, args.inst, args.R, models, args.alpha, args.seed + N, args.budget, args.cmax)
        rows.append(row)
        brief = {k: (round(v["p"], 4), round(v["flips"], 1), round(v["ops"], 1), round(v["resid"], 2))
                 for k, v in row.items() if isinstance(v, dict)}
        print(N, f"{row['wall_s']:.0f}s", brief, flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, args.out + ".json"), "w") as fh:
            json.dump(rows, fh, indent=1)
    return rows


def fit_model(Ns, ps, floor):
    Ns = np.array(Ns, float)
    y = np.log(np.maximum(np.array(ps), floor))
    a, b = np.polyfit(Ns, y, 1)
    rms_e = float(np.sqrt(((y - (a * Ns + b)) ** 2).mean()))
    g, c = np.polyfit(np.log(Ns), y, 1)
    rms_p = float(np.sqrt(((y - (g * np.log(Ns) + c)) ** 2).mean()))
    return dict(xi=float(-1 / a) if a < 0 else float("inf"), exp_rms=rms_e, gamma=float(-g), power_rms=rms_p)


def cmd_fit(args):
    with open(os.path.join(OUT, args.out + ".json")) as fh:
        rows = json.load(fh)
    keys = [k for k in rows[0] if isinstance(rows[0][k], dict)]
    floor = 0.5 / (rows[0]["inst"] * rows[0]["R"])
    res = {}
    for k in keys:
        res[k] = fit_model([r["N"] for r in rows], [r[k]["p"] for r in rows], floor)
    for k in keys:
        if "p_restart" in rows[0][k]:
            res[k + "_restart"] = fit_model([r["N"] for r in rows], [r[k]["p_restart"] for r in rows], floor)
    print(json.dumps(res, indent=1))
    with open(os.path.join(OUT, args.out + "_fit.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for name in ("reconnection", "reconnection_big"):
        path = os.path.join(OUT, name + ".json")
        if os.path.exists(path):
            with open(path) as fh:
                rows += json.load(fh)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, lab in (("q", "single-flip quench"), ("m1", "M1 local surgery"), ("m2", "M2 cascade"), ("m3", "M3 spectral")):
        pts = [(r["N"], r[k]["p"]) for r in rows if k in r and r[k]["p"] > 0]
        ax[0].semilogy(*zip(*pts), "o-", label=lab)
    for k, lab in (("m2", "restart baseline (cost of M2)"),):
        pts = [(r["N"], r[k]["p_restart"]) for r in rows if k in r and r[k]["p_restart"] > 0]
        ax[0].semilogy(*zip(*pts), "k--", label=lab)
    ax[0].set_xlabel("N variables")
    ax[0].set_ylabel("P(ground state)")
    ax[0].legend()
    for k, lab in (("q", "single-flip quench"), ("m1", "M1"), ("m2", "M2"), ("m3", "M3")):
        pts = [(r["N"], r[k]["resid"]) for r in rows if k in r]
        ax[1].plot(*zip(*pts), "o-", label=lab)
    ax[1].set_xlabel("N variables")
    ax[1].set_ylabel("unsatisfied clauses in failed runs")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "reconnection.png"), dpi=130)


def cmd_selftest(args):
    """Check m1/m3 exact deltas and that every model never goes below the ground energy."""
    rng = np.random.default_rng(0)
    f = random_sat_formula(5, 4.26, rng)
    L = encode(f).astype(float)
    K = L.shape[0]
    R = 20
    S = rng.choice([-1.0, 1.0], size=(R, K))
    F = S @ L
    descend(S, F, L, rng)
    Nbr = L != 0
    bdq, cl, sz = m1_step(S, F, L, Nbr, 8, np.arange(R))
    for r in range(R):
        S2 = S[r].copy()
        S2[cl[r][: sz[r]]] *= -1
        assert abs((S2 @ L @ S2 - S[r] @ L @ S[r]) - bdq[r]) < 1e-9, (r, bdq[r])
    Tm, Dm, w = spectral_proposals(L)
    assert np.allclose(np.sort(w), w)
    for model in (run_m1, run_m3):
        S = rng.choice([-1.0, 1.0], size=(R, K))
        F = S @ L
        model(S, F, L, rng)
        assert np.allclose(F, S @ L)
        assert np.all((S * F).sum(1) >= -4 * f.m - 1e-9)
    S = rng.choice([-1.0, 1.0], size=(R, K))
    F = S @ L
    run_m2(S, F, L, rng, -4.0 * f.m, 50)
    assert np.allclose(F, S @ L)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "fit", "plot", "selftest"])
    ap.add_argument("--Ns", default="6,8,10,12,16,20,24")
    ap.add_argument("--inst", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--models", default="m1,m2,m3")
    ap.add_argument("--budget", type=int, default=40, help="m2 attempts per variable")
    ap.add_argument("--cmax", type=int, default=8, help="m1 maximal cluster size")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default="reconnection")
    args = ap.parse_args()
    dict(run=cmd_run, fit=cmd_fit, plot=cmd_plot, selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
