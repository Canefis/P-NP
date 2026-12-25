#!/usr/bin/env python3
"""Evolutionary selection of walk-type heuristics (AlphaEvolve-style tournament) around the focused `walk` of section 17.

Engine (`run_walk`): incremental, clause-counter based, vectorised over R starts.  State per start: variable values x,
satisfied-literal counters nsat[j], violated count u.  Section 12 of the Lean file shows that after the ancilla rings best
respond Q = -4m + 8u, so `u` *is* the vortex helicity gap and the walk never needs the dense matrix L:

  step:  pick a random violated clause -> score its 3 variables (break = clauses whose only true literal it is, make =
         violated clauses it satisfies) -> flip one -> O(deg) counter updates.

Genome (the "rule"):
  wm      weight of `make` in score = break - wm * make   (0 = WalkSAT/SKC, 1 = exact Delta u)
  noise   probability of a random pick inside the clause (initial value when `adapt`)
  freebie WalkSAT rule: a zero-break variable is always taken
  tabu    k last flipped variables of the start are forbidden (aspiration: a move to a new record is allowed)
  adapt   Hoos adaptive noise
  T_stall steps without a new record of u after which an *insertion* is fired (0 = never)
  ins     'none' | 'chain' (short vortex chain descent, chain_LN of section 10) | 'gnn' (one guided GNN pass + chain,
          `nc_first` of section 12)
  max_ins at most that many insertions per start

Cost, two units.  `work17`: the section-17 unit (a flip costs nnz of the row of L + 8*occ because the dense field F is
maintained, step overhead 14, plus the make/break evaluation 3 x deg) -- continuous with sections 15-17.  `work_cl`: the
textbook clause-counter unit (4 + 3 candidates x deg + deg of the flipped variable per step).  Insertions are charged
with the MAC counters of `run_nchain` (the same in both units).  Everything is per start; success `P` is the fraction of
starts that reach u = 0 within the step budget (no polishing stage).

  python3 experiments/evolve_walk.py selftest | evolve | wtune | run | agg | fit | timing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_reconnection import Inst, apply_chain  # noqa: E402,F401
from ctc_vortex import prep  # noqa: E402
from fractal_vortex import _fit_window, make_formula  # noqa: E402
from hybrid_vortex_solver import satisfies  # noqa: E402
from neural_chain import load_weights, run_nchain  # noqa: E402
from reconnection_solver import OUT  # noqa: E402

SEED = 4000
VSEED = 7000
ALPHA = 4.26
INS_POLICY = {"chain": "chain_LN", "gnn": "nc_first"}

BASE_WALK = dict(wm=1.0, noise=0.7, freebie=False, tabu=0, adapt=False, T_stall=0, ins="none", max_ins=0)
BASE_WSAT = dict(wm=0.0, noise=0.55, freebie=True, tabu=0, adapt=False, T_stall=0, ins="none", max_ins=0)


def luby(i):
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if (1 << k) - 1 == i:
        return 1 << (k - 1)
    return luby(i - (1 << (k - 1)) + 1)


# --------------------------------------------------------------------------
# instance helpers
# --------------------------------------------------------------------------


def get_instance(seed, N, it, R, W=None):
    f, rng_inst = make_formula("uniform", seed, N, it, ALPHA)
    inst = prep(Inst(f))
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    inst.X0 = (S0[:, 1 : 1 + inst.n] * S0[:, :1]).astype(np.int8)
    inst.V0 = inst.varr - 1
    inst.deg_n = inst.occ_n.astype(float)
    return inst


def count_sat(x, inst):
    lit = inst.sgi[None] * x[:, inst.V0]
    return (lit > 0).sum(2).astype(np.int32)


def x_to_ring(x, inst):
    """Ring configuration with the ancillas at their best response (u -> helicity gap Q + 4m = 8u)."""
    R = len(x)
    S = np.ones((R, inst.K))
    S[:, 1 : 1 + inst.n] = x
    F = S @ inst.L
    S[:, inst.anc] = np.where(F[:, inst.anc] > 0, -1.0, 1.0)
    return S


# --------------------------------------------------------------------------
# insertion: short vortex chain / GNN pass on stalled starts
# --------------------------------------------------------------------------


def insertion(x_rows, inst, kind, W, rng, chunk=8):
    """Run chain_LN (kind 'chain') or nc_first (kind 'gnn') from the given variable configurations.
    Returns (new x, MAC cost per row)."""
    out = x_rows.copy()
    cost = np.zeros(len(x_rows))
    pol = INS_POLICY[kind]
    for a in range(0, len(x_rows), chunk):
        xs = x_rows[a : a + chunk]
        S = x_to_ring(xs, inst)
        F = S @ inst.L
        cnt = [float(2 * len(xs) * inst.nnz)]
        sc, gc = [0.0], [0.0]
        run_nchain(S, F, inst, rng, pol, W, cnt, sc, gc, lam=2.0 if "nc_" in pol else None)
        out[a : a + chunk] = (S[:, 1 : 1 + inst.n] * S[:, :1]).astype(np.int8)
        cost[a : a + chunk] = (cnt[0] + gc[0]) / len(xs)
    return out, cost


# --------------------------------------------------------------------------
# the walk engine
# --------------------------------------------------------------------------


def run_walk(inst, g, rng, smax, W=None, restart=None, x0=None):
    """Vectorised over the R starts of `inst.X0`.  `restart` = None | ('fixed', c) | ('luby', u) in steps."""
    n, m = inst.n, inst.m
    x = (inst.X0 if x0 is None else x0).astype(np.int8).copy()
    R = len(x)
    nsat = count_sat(x, inst)
    u = (nsat == 0).sum(1).astype(np.int64)
    best = u.copy()
    since = np.zeros(R, dtype=np.int64)
    ins_cnt = np.zeros(R, dtype=int)
    noise = np.full(R, float(g["noise"]))
    adj_at = np.zeros(R, dtype=np.int64)
    k = int(g["tabu"])
    tb = -np.ones((R, max(k, 1)), dtype=np.int64)
    tp = np.zeros(R, dtype=np.int64)
    cost17 = np.full(R, inst.nnz)
    costcl = np.full(R, 3.0 * m)
    steps = np.zeros(R, dtype=np.int64)
    try_steps = np.zeros(R, dtype=np.int64)
    luby_i = np.ones(R, dtype=np.int64)
    solved = u == 0
    w17 = np.where(solved, cost17, np.inf)
    wcl = np.where(solved, costcl, np.inf)
    t_sol = np.where(solved, 0, -1)
    n_ins = 0
    D = inst.occ_cl.shape[1]
    occ_cl, occ_sg, deg_n, flip_cost = inst.occ_cl, inst.occ_sg, inst.deg_n, inst.flip_cost
    wm, freebie, adapt, T_stall = float(g["wm"]), bool(g["freebie"]), bool(g["adapt"]), int(g["T_stall"])
    ins, max_ins = g["ins"], int(g["max_ins"])
    luby_u = None
    cutoff = None
    if restart is not None:
        if restart[0] == "fixed":
            cutoff = np.full(R, int(restart[1]), dtype=np.int64)
        else:
            luby_u = int(restart[1])
            cutoff = np.full(R, luby_u * luby(1), dtype=np.int64)
    active = np.nonzero(~solved)[0]
    t = 0
    while len(active) and t < smax:
        t += 1
        a = active
        Ra = len(a)
        unsat = nsat[a] == 0
        keys = rng.random((Ra, m)) * unsat
        cj = keys.argmax(1)
        vars3 = inst.V0[cj]
        xv = x[a[:, None], vars3]
        oc = occ_cl[vars3]
        valid = oc >= 0
        ocl = np.where(valid, oc, 0)
        ns = nsat[a[:, None, None], ocl]
        lt = occ_sg[vars3] * xv[..., None] > 0
        brk = (valid & lt & (ns == 1)).sum(-1)
        mk = (valid & ~lt & (ns == 0)).sum(-1)
        score = brk - wm * mk + 0.01 * rng.random((Ra, 3))
        rows3 = np.arange(Ra)
        if k:
            tabu = (vars3[:, :, None] == tb[a][:, None, :]).any(-1)
            asp = (u[a][:, None] + brk - mk) < best[a][:, None]
            tabu &= ~asp
            score = np.where(tabu, score + 1e6, score)
            alltabu = tabu.all(1)
        else:
            alltabu = np.zeros(Ra, dtype=bool)
        greedy = score.argmin(1)
        rnd = rng.integers(0, 3, size=Ra)
        use_rand = (rng.random(Ra) < noise[a]) | alltabu
        if freebie:
            zero = (brk == 0).any(1)
            use_rand &= ~zero
        pick = np.where(use_rand, rnd, greedy)
        v = vars3[rows3, pick]
        oldx = xv[rows3, pick]
        d_u = brk[rows3, pick] - mk[rows3, pick]
        # flip + counter update
        x[a, v] = -oldx
        ocv, osv, vv = occ_cl[v], occ_sg[v], valid[rows3, pick]
        newtrue = osv * (-oldx)[:, None] > 0
        delta = np.where(newtrue, 1, -1).astype(np.int32)
        rr = np.broadcast_to(a[:, None], ocv.shape)[vv]
        nsat[rr, ocv[vv]] += delta[vv]
        u[a] += d_u
        steps[a] += 1
        try_steps[a] += 1
        sdeg = deg_n[vars3].sum(1)
        cost17[a] += 14.0 + flip_cost[v] + sdeg
        costcl[a] += 4.0 + sdeg + deg_n[v]
        if k:
            tb[a, tp[a] % k] = v
            tp[a] += 1
        imp = u[a] < best[a]
        best[a[imp]] = u[a[imp]]
        since[a] = np.where(imp, 0, since[a] + 1)
        if adapt:
            ai = a[imp]
            noise[ai] -= noise[ai] * 0.1
            adj_at[ai] = steps[ai]
            st = a[(~imp) & (steps[a] - adj_at[a] >= max(1, m // 6))]
            noise[st] += (1 - noise[st]) * 0.2
            adj_at[st] = steps[st]
        done = a[u[a] == 0]
        if len(done):
            solved[done] = True
            w17[done], wcl[done], t_sol[done] = cost17[done], costcl[done], steps[done]
        # insertion on stalled starts
        if ins != "none" and T_stall > 0:
            st = a[(since[a] >= T_stall) & (ins_cnt[a] < max_ins) & ~solved[a]]
            if len(st):
                xn, c = insertion(x[st], inst, ins, W, rng)
                x[st] = xn
                nsat[st] = count_sat(xn, inst)
                u[st] = (nsat[st] == 0).sum(1)
                cost17[st] += c + 3.0 * m
                costcl[st] += c + 3.0 * m
                ins_cnt[st] += 1
                since[st] = 0
                n_ins += len(st)
                best[st] = np.minimum(best[st], u[st])
                dn = st[u[st] == 0]
                if len(dn):
                    solved[dn] = True
                    w17[dn], wcl[dn], t_sol[dn] = cost17[dn], costcl[dn], steps[dn]
        if restart is not None:
            rs = a[(try_steps[a] >= cutoff[a]) & ~solved[a]]
            if len(rs):
                xr = rng.choice(np.array([-1, 1], dtype=np.int8), size=(len(rs), n))
                x[rs] = xr
                nsat[rs] = count_sat(xr, inst)
                u[rs] = (nsat[rs] == 0).sum(1)
                best[rs] = u[rs]
                since[rs] = 0
                try_steps[rs] = 0
                noise[rs] = float(g["noise"])
                if k:
                    tb[rs] = -1
                cost17[rs] += 3.0 * m
                costcl[rs] += 3.0 * m
                if luby_u is not None:
                    luby_i[rs] += 1
                    cutoff[rs] = np.array([luby_u * luby(int(i)) for i in luby_i[rs]], dtype=np.int64)
                dn = rs[u[rs] == 0]
                if len(dn):
                    solved[dn] = True
                    w17[dn], wcl[dn], t_sol[dn] = cost17[dn], costcl[dn], steps[dn]
        active = np.nonzero(~solved)[0]
    for r in np.nonzero(solved)[0]:
        assert satisfies(np.concatenate([[1.0], x[r].astype(float)]), inst)
    info = dict(solved=solved, w17=w17, wcl=wcl, t_sol=t_sol, cost17=cost17, costcl=costcl, steps=steps, n_ins=n_ins,
                ins_cnt=ins_cnt, best=best)
    return x, info


def summarize(info, R):
    P = float(info["solved"].mean())
    return dict(p=P, work17=float(info["cost17"].mean()), work_cl=float(info["costcl"].mean()), steps=float(info["steps"].mean()),
                n_ins=float(info["n_ins"]) / R, best_u_mean=float(info["best"][~info["solved"]].mean()) if (~info["solved"]).any() else 0.0)


# --------------------------------------------------------------------------
# tournament
# --------------------------------------------------------------------------

VAL = {30: list(range(8)), 50: list(range(8))}
VAL_R = 50
GENES = dict(
    wm=[0.0, 0.5, 1.0, 2.0],
    freebie=[False, True],
    tabu=[0, 1, 2, 3, 5, 8, 12],
    adapt=[False, True],
    T_stall=[50, 100, 200, 400, 800],
    max_ins=[1, 2, 4],
)


def family(g):
    if g["ins"] == "chain":
        return "Walk_Chain"
    if g["ins"] == "gnn":
        return "Walk_GNN_Hybrid"
    return "Walk_Tabu"


def gkey(g):
    return json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(g.items())})


def evaluate(g, W, Ns=(30, 50), seed=VSEED, R=VAL_R, cache={}):
    key = (gkey(g), tuple(Ns), seed, R)
    if key in cache:
        return cache[key]
    per = {}
    t0 = time.time()
    for N in Ns:
        ps, w17, wcl, st = [], [], [], []
        for it in VAL[N]:
            inst = get_instance(seed, N, it, R)
            rng = np.random.default_rng([seed, N, it, 77])
            _, info = run_walk(inst, g, rng, 100 * N, W)
            s = summarize(info, R)
            ps.append(s["p"]), w17.append(s["work17"]), wcl.append(s["work_cl"]), st.append(s["steps"])
        P, w, wc = float(np.mean(ps)), float(np.mean(w17)), float(np.mean(wcl))
        per[N] = dict(p=P, work17=w, work_cl=wc, wps17=w / P if P > 0 else np.inf, wps_cl=wc / P if P > 0 else np.inf,
                      steps=float(np.mean(st)))
    fit = float(np.exp(np.mean([np.log(per[N]["wps17"]) for N in Ns]))) if all(np.isfinite(per[N]["wps17"]) for N in Ns) else np.inf
    fit_cl = float(np.exp(np.mean([np.log(per[N]["wps_cl"]) for N in Ns]))) if all(np.isfinite(per[N]["wps_cl"]) for N in Ns) else np.inf
    out = dict(g=g, fam=family(g), fit=fit, fit_cl=fit_cl, per=per, t=time.time() - t0)
    cache[key] = out
    return out


def seeds():
    S = []
    # tabu family
    for wm, noise, fb, tabu, ad in [(0.0, 0.5, True, 3, False), (1.0, 0.4, False, 5, False), (0.5, 0.3, True, 8, False), (0.0, 0.5, True, 2, True)]:
        S.append(dict(BASE_WALK, wm=wm, noise=noise, freebie=fb, tabu=tabu, adapt=ad))
    for fam, ins in (("c", "chain"), ("g", "gnn")):
        for wm, noise, fb, tabu, T, mi in [(0.0, 0.5, True, 0, 200, 2), (0.0, 0.5, True, 3, 100, 2), (1.0, 0.4, False, 0, 400, 1), (0.5, 0.5, True, 5, 200, 4)]:
            S.append(dict(BASE_WALK, wm=wm, noise=noise, freebie=fb, tabu=tabu, T_stall=T, ins=ins, max_ins=mi))
    return S


def mutate(g, rng, fam):
    h = dict(g)
    for _ in range(int(rng.integers(1, 4))):
        key = rng.choice(["noise", "wm", "freebie", "tabu", "adapt", "T_stall", "max_ins"])
        if key == "noise":
            h["noise"] = float(np.clip(h["noise"] + rng.choice([-0.15, -0.08, 0.08, 0.15]), 0.05, 0.95))
        elif key in ("T_stall", "max_ins") and h["ins"] == "none":
            continue
        else:
            h[key] = GENES[key][int(rng.integers(len(GENES[key])))]
    if fam == "Walk_Tabu":
        h["ins"], h["T_stall"], h["max_ins"] = "none", 0, 0
        if h["tabu"] == 0:
            h["tabu"] = int(rng.choice([2, 3, 5, 8]))
    return h


def crossover(a, b, rng):
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}


def cmd_evolve(args):
    W = load_weights()
    rng = np.random.default_rng(2024)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "evolve_walk_pop.json")
    hist = []
    evald = {}
    refs = {}
    for name, g in (("walk_cl", BASE_WALK), ("wsat_skc", BASE_WSAT)):
        refs[name] = evaluate(g, W)
        print("ref", name, "fit17=%.3g fit_cl=%.3g" % (refs[name]["fit"], refs[name]["fit_cl"]), {N: round(refs[name]["per"][N]["p"], 3) for N in (30, 50)}, flush=True)
    pop = seeds()
    for gen in range(args.gens):
        res = []
        for g in pop:
            r = evaluate(g, W)
            evald[gkey(g)] = r
            res.append(r)
            print("gen", gen, r["fam"], "fit17=%.3g fit_cl=%.3g" % (r["fit"], r["fit_cl"]), {N: round(r["per"][N]["p"], 3) for N in (30, 50)},
                  {k: v for k, v in g.items() if k in ("wm", "noise", "freebie", "tabu", "adapt", "T_stall", "ins", "max_ins")}, "%.0fs" % r["t"], flush=True)
        hist.append(res)
        # breeding: elites = best of each family so far; 3 children per family
        best = {}
        for r in evald.values():
            if r["fam"] not in best or r["fit"] < best[r["fam"]]["fit"]:
                best[r["fam"]] = r
        pop = []
        for fam in ("Walk_Tabu", "Walk_Chain", "Walk_GNN_Hybrid"):
            members = sorted([r for r in evald.values() if r["fam"] == fam], key=lambda r: r["fit"])
            pop.append(members[0]["g"])
            top = [r["g"] for r in members[: max(2, min(4, len(members)))]]
            seen = {gkey(r["g"]) for r in members}
            made = 0
            tries = 0
            while made < 3 and tries < 60:
                tries += 1
                if len(top) > 1 and rng.random() < 0.4:
                    i, j = rng.choice(len(top), 2, replace=False)
                    c = crossover(top[i], top[j], rng)
                    c = mutate(c, rng, fam) if rng.random() < 0.5 else c
                else:
                    c = mutate(top[int(rng.integers(len(top)))], rng, fam)
                if gkey(c) in seen:
                    continue
                seen.add(gkey(c))
                pop.append(c)
                made += 1
        with open(path, "w") as fh:
            json.dump(dict(refs=refs, hist=hist, best={k: v for k, v in best.items()}), fh, indent=1, default=float)
    best = {}
    for r in evald.values():
        if r["fam"] not in best or r["fit"] < best[r["fam"]]["fit"]:
            best[r["fam"]] = r
    ranking = sorted(evald.values(), key=lambda r: r["fit"])
    with open(path, "w") as fh:
        json.dump(dict(refs=refs, hist=hist, best=best, ranking=ranking[:12]), fh, indent=1, default=float)
    print("BEST per family")
    for f, r in best.items():
        print(f, "fit17=%.3g" % r["fit"], r["g"], {N: (round(r["per"][N]["p"], 3), "%.2e" % r["per"][N]["wps17"]) for N in (30, 50)})


# --------------------------------------------------------------------------
# restart tuning for classical WalkSAT
# --------------------------------------------------------------------------


def curve_cut(t_sol, solved, smax, cands):
    """Optimal fixed cutoff (steps) c minimising E[min(t, c)] / P(t <= c) from run-to-completion times."""
    t = np.where(solved, t_sol, np.inf).astype(float)
    best = (np.inf, None)
    for c in cands:
        P = (t <= c).mean()
        if P <= 0:
            continue
        e = np.minimum(t, c).mean() / P
        if e < best[0]:
            best = (e, c)
    return best[1]


def cmd_wtune(args):
    W = None
    out = {}
    path = os.path.join(OUT, "evolve_wtune.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    for N in [int(x) for x in args.Ns.split(",")]:
        its = list(range(args.nit))
        if args.luby_only:
            res = old[str(N)]
            for u in [int(N * f) for f in (10, 30)]:
                ps, ws = [], []
                for it in its:
                    inst = get_instance(VSEED, N, it, args.R)
                    _, info = run_walk(inst, BASE_WSAT, np.random.default_rng([VSEED, N, it, 6]), 100 * N, restart=("luby", u))
                    ps.append(info["solved"].mean())
                    ws.append(info["cost17"].mean())
                res[f"luby_{u}"] = dict(p=float(np.mean(ps)), work17=float(np.mean(ws)))
            best_l = min([k for k in res if k.startswith("luby_") and k != "luby_best"], key=lambda k: res[k]["work17"] / max(res[k]["p"], 1e-9))
            res["luby_best"] = int(best_l.split("_")[1])
            out[N] = res
            print(res, flush=True)
            continue
        T, S = [], []
        for it in its:
            inst = get_instance(VSEED, N, it, args.R)
            _, info = run_walk(inst, BASE_WSAT, np.random.default_rng([VSEED, N, it, 5]), 100 * N)
            T.append(info["t_sol"]), S.append(info["solved"])
        T, S = np.concatenate(T), np.concatenate(S)
        cands = sorted({int(N * f) for f in (1, 2, 3, 5, 8, 12, 20, 35, 60)})
        c = curve_cut(T, S, 100 * N, cands)
        res = dict(N=N, P_norestart=float(S.mean()), cutoff=c)
        # Luby unit by direct runs on the same instances
        for u in [int(N * f) for f in (0.5, 1, 3)]:
            ps, ws = [], []
            for it in its:
                inst = get_instance(VSEED, N, it, args.R)
                _, info = run_walk(inst, BASE_WSAT, np.random.default_rng([VSEED, N, it, 6]), 100 * N, restart=("luby", u))
                ps.append(info["solved"].mean())
                ws.append(info["cost17"].mean())
            res[f"luby_{u}"] = dict(p=float(np.mean(ps)), work17=float(np.mean(ws)))
        ps, ws = [], []
        for it in its:
            inst = get_instance(VSEED, N, it, args.R)
            _, info = run_walk(inst, BASE_WSAT, np.random.default_rng([VSEED, N, it, 7]), 100 * N, restart=("fixed", c))
            ps.append(info["solved"].mean())
            ws.append(info["cost17"].mean())
        res["fixed"] = dict(p=float(np.mean(ps)), work17=float(np.mean(ws)))
        best_l = min([k for k in res if k.startswith("luby_") and k != "luby_best"], key=lambda k: res[k]["work17"] / max(res[k]["p"], 1e-9))
        res["luby_best"] = int(best_l.split("_")[1])
        out[N] = res
        print(res, flush=True)
    old.update({str(k): v for k, v in out.items()})
    json.dump(old, open(path, "w"), indent=1)


# --------------------------------------------------------------------------
# benchmark
# --------------------------------------------------------------------------


def load_methods():
    pop = json.load(open(os.path.join(OUT, "evolve_walk_pop.json")))
    M = {"walk_cl": BASE_WALK, "wsat_skc": BASE_WSAT}
    for fam, r in pop["best"].items():
        M[fam] = r["g"]
    return M


def bench_instance(N, it, R, methods, W, tune, seed=SEED):
    inst = get_instance(seed, N, it, R)
    smax = 100 * N
    rec = {}
    for name, g in methods.items():
        t0 = time.time()
        rng = np.random.default_rng([seed, N, it, 91])
        restart = None
        gg = g
        if name == "wsat_fixed":
            restart, gg = ("fixed", tune[str(N)]["cutoff"]), BASE_WSAT
        elif name == "wsat_luby":
            restart, gg = ("luby", tune[str(N)]["luby_best"]), BASE_WSAT
        _, info = run_walk(inst, gg, rng, smax, W, restart=restart)
        d = summarize(info, R)
        d.update(w_sol17=[None if not np.isfinite(w) else float(w) for w in info["w17"]],
                 t_sol=[int(x) for x in info["t_sol"]], t=time.time() - t0)
        rec[name] = d
    return rec


def all_methods(args):
    M = load_methods()
    M = dict(M)
    M["wsat_fixed"] = BASE_WSAT
    M["wsat_luby"] = BASE_WSAT
    if args.methods:
        M = {k: v for k, v in M.items() if k in args.methods.split(",")}
    return M


def cmd_run(args):
    W = load_weights()
    tune = json.load(open(os.path.join(OUT, "evolve_wtune.json")))
    M = all_methods(args)
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = []
        path = os.path.join(OUT, f"evolve_{args.out}_N{N}_{args.it0}-{args.it1}.json")
        if os.path.exists(path):
            recs = json.load(open(path))["recs"]
        t0 = time.time()
        for it in range(args.it0 + len(recs), args.it1):
            recs.append(bench_instance(N, it, args.R, M, W, tune))
            json.dump(dict(N=N, R=args.R, it0=args.it0, methods={k: v for k, v in M.items()}, recs=recs), open(path, "w"))
            if it == args.it0 or (it + 1) % 5 == 0:
                print(N, it, f"{time.time() - t0:.0f}s", {k: (round(v["p"], 3), "%.1e" % v["work17"], round(v["t"], 1)) for k, v in recs[-1].items()}, flush=True)


def load_all(prefixes, N):
    """{instance index: merged record} over several result prefixes (hybrids are run on fewer instances)."""
    out = {}
    for prefix in prefixes.split(","):
        for fn in sorted(os.listdir(OUT)):
            if fn.startswith(f"evolve_{prefix}_N{N}_") and fn.endswith(".json"):
                d = json.load(open(os.path.join(OUT, fn)))
                for k, r in enumerate(d["recs"]):
                    out.setdefault(d["it0"] + k, {}).update(r)
    return out


def budget_p(rec, B):
    """Fraction of starts solved within B steps (valid for methods without restarts: the trajectory up to B is unchanged)."""
    t = np.array(rec["t_sol"])
    return float(((t >= 0) & (t <= B)).mean())


def cmd_agg(args):
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        recs = load_all(args.out, N)
        if not recs:
            continue
        row = dict(N=N)
        methods = sorted({k for r in recs.values() for k in r})
        for k in methods:
            its = sorted(i for i, r in recs.items() if k in r)
            rr = [recs[i][k] for i in its]
            P = np.array([r["p"] for r in rr])
            W17 = np.array([r["work17"] for r in rr])
            Wc = np.array([r["work_cl"] for r in rr])
            T = np.array([r["t"] for r in rr])
            d = dict(inst=len(its), p=float(P.mean()), p_sem=float(P.std() / np.sqrt(len(P))), work17=float(W17.mean()),
                     wps17=float(W17.mean() / max(P.mean(), 1e-12)), work_cl=float(Wc.mean()),
                     wps_cl=float(Wc.mean() / max(P.mean(), 1e-12)), steps=float(np.mean([r["steps"] for r in rr])),
                     cpu_per_start=float(np.median(T) / 100), n_ins=float(np.mean([r["n_ins"] for r in rr])),
                     best_u_mean=float(np.mean([r["best_u_mean"] for r in rr])))
            for kb in (10, 30):
                d[f"p_B{kb}N"] = float(np.mean([budget_p(r, kb * N) for r in rr])) if not k.startswith("wsat_f") and not k.startswith("wsat_l") else None
            if "walk_cl" in recs[its[0]] and all("walk_cl" in recs[i] for i in its):
                for base in ("walk_cl", "wsat_skc"):
                    Pb = np.array([recs[i][base]["p"] for i in its])
                    dp = P - Pb
                    d[f"dP_vs_{base}"] = [float(dp.mean()), float(dp.std() / np.sqrt(len(dp)))]
                    Wb = np.array([recs[i][base]["work17"] for i in its])
                    d[f"wps17_{base}_same_inst"] = float(Wb.mean() / max(Pb.mean(), 1e-12))
            row[k] = d
        rows.append(row)
        print(N, {k: (v["inst"], round(v["p"], 4), "%.2e" % v["wps17"], "%.2e" % v["wps_cl"]) for k, v in row.items() if isinstance(v, dict)})
    json.dump(rows, open(os.path.join(OUT, "evolve_agg.json"), "w"), indent=1)


def cmd_fit(args):
    Ns = [int(x) for x in args.Ns.split(",")]
    data = {N: load_all(args.out, N) for N in Ns}
    methods = sorted({k for N in Ns for r in data[N].values() for k in r})
    rng = np.random.default_rng(1)
    out = {}
    for meth in methods:
        out[meth] = {}
        have = {N: sorted(i for i, r in data[N].items() if meth in r) for N in Ns}
        use = [N for N in Ns if len(have[N]) >= 15]
        Pm = {N: float(np.mean([data[N][i][meth]["p"] for i in have[N]])) for N in use}
        Wm = {N: float(np.mean([data[N][i][meth]["work17"] for i in have[N]])) for N in use}
        Wc = {N: float(np.mean([data[N][i][meth]["work_cl"] for i in have[N]])) for N in use}
        out[meth]["inst"] = {N: len(have[N]) for N in Ns}
        out[meth]["P"] = Pm
        out[meth]["wps17"] = {N: Wm[N] / max(Pm[N], 1e-12) for N in use}
        out[meth]["wps_cl"] = {N: Wc[N] / max(Pm[N], 1e-12) for N in use}
        for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
            sel = [N for N in use if lo <= N <= hi]
            if len(sel) < 3:
                continue

            def est(idx):
                P_ = np.array([np.mean([data[N][have[N][i]][meth]["p"] for i in idx[N]]) for N in sel])
                if (P_ <= 0).any() or (P_ >= 1).any():
                    return np.nan, np.nan, 0, 0
                wts = np.array([max(P_[j] * len(idx[N]) * 100, 1.0) for j, N in enumerate(sel)])
                return _fit_window(np.array(sel), P_, wts)

            xi, g, ce, cp = est({N: np.arange(len(have[N])) for N in sel})
            bs = np.array([est({N: rng.integers(0, len(have[N]), len(have[N])) for N in sel})[:2] for _ in range(300)])
            bx = np.minimum(bs[:, 0], 1e3)
            out[meth][f"xi_{lo}-{hi}"] = dict(xi=float(xi), xi_lo=float(np.nanpercentile(bx, 16)), xi_hi=float(np.nanpercentile(bx, 84)), gamma=float(g),
                                              chi2_exp=float(ce), chi2_pow=float(cp))
            lw = np.array([np.log(out[meth]["wps17"][N]) for N in sel])
            sn = np.array(sel, dtype=float)
            cf_e = np.polyfit(sn, lw, 1)
            cf_p = np.polyfit(np.log(sn), lw, 1)
            out[meth][f"cost_fit_{lo}-{hi}"] = dict(exp_rate=float(cf_e[0]), exp_rss=float(((lw - np.polyval(cf_e, sn)) ** 2).sum()),
                                                    pow_exponent=float(cf_p[0]), pow_rss=float(((lw - np.polyval(cf_p, np.log(sn))) ** 2).sum()))
            out[meth][f"slope17_{lo}-{hi}"] = float(np.polyfit(sel, [np.log(out[meth]["wps17"][N]) for N in sel], 1)[0])
            out[meth][f"slope_cl_{lo}-{hi}"] = float(np.polyfit(sel, [np.log(out[meth]["wps_cl"][N]) for N in sel], 1)[0])
        # budget-limited curves P(B = kN): the decay rate at a fixed number of flips per variable
        if not meth.startswith("wsat_f") and not meth.startswith("wsat_l"):
            for kb in (10, 30):
                Pb = {N: float(np.mean([budget_p(data[N][i][meth], kb * N) for i in have[N]])) for N in use}
                out[meth][f"P_B{kb}N"] = Pb
                for lo, hi in [tuple(int(x) for x in w.split("-")) for w in args.windows.split(",")]:
                    sel = [N for N in use if lo <= N <= hi and 0 < Pb[N] < 1]
                    if len(sel) >= 3 and len(sel) == len([N for N in use if lo <= N <= hi]):
                        wts = np.array([max(Pb[N] * len(have[N]) * 100, 1.0) for N in sel])
                        xi, g, _, _ = _fit_window(np.array(sel), np.array([Pb[N] for N in sel]), wts)
                        out[meth][f"xi_B{kb}N_{lo}-{hi}"] = dict(xi=float(xi), gamma=float(g))
    json.dump(out, open(os.path.join(OUT, "evolve_fit.json"), "w"), indent=1, default=float)
    for meth, d in out.items():
        print(meth)
        for k, v in d.items():
            print("  ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v)


def cmd_selftest(args):
    W = load_weights()
    inst = get_instance(VSEED, 20, 0, 40)
    rng = np.random.default_rng(0)
    # nsat / u bookkeeping stays exact: Q = -4m + 8u after the ancilla best response
    for g in (BASE_WALK, BASE_WSAT, dict(BASE_WALK, tabu=3, adapt=True)):
        x, info = run_walk(inst, g, rng, 300, W)
        u = (count_sat(x, inst) == 0).sum(1)
        S = x_to_ring(x, inst)
        Q = (S * (S @ inst.L)).sum(1)
        assert np.all(Q + 4 * inst.m == 8 * u), (Q + 4 * inst.m)[:5]
        assert np.all(u[info["solved"]] == 0)
    for ins in ("chain", "gnn"):
        g = dict(BASE_WALK, wm=0.0, noise=0.5, freebie=True, T_stall=30, ins=ins, max_ins=2)
        x, info = run_walk(inst, g, rng, 300, W)
        u = (count_sat(x, inst) == 0).sum(1)
        S = x_to_ring(x, inst)
        Q = (S * (S @ inst.L)).sum(1)
        assert np.all(Q + 4 * inst.m == 8 * u)
        print(ins, "solved", info["solved"].mean(), "ins", info["n_ins"])
    x, info = run_walk(inst, BASE_WSAT, rng, 600, W, restart=("luby", 10))
    assert luby(1) == 1 and [luby(i) for i in range(1, 8)] == [1, 1, 2, 1, 1, 2, 4]
    print("selftest OK", info["solved"].mean())


def cmd_timing(args):
    """CPU time per start and flips per start: classical WalkSAT (clause-counter engine) vs the section-17 walk (field engine)."""
    from ctc_vortex import ctc_discrete

    out = {}
    for N in [int(x) for x in args.Ns.split(",")]:
        tw, tc, st_w, st_c, pw, pc = [], [], [], [], [], []
        for it in range(args.nit):
            inst = get_instance(SEED, N, it, args.R)
            t0 = time.process_time()
            _, info = run_walk(inst, BASE_WSAT, np.random.default_rng(1), 100 * N)
            tw.append(time.process_time() - t0)
            st_w.append(info["steps"].mean())
            pw.append(info["solved"].mean())
            S0 = np.ones((args.R, inst.K))
            S0[:, 1 : 1 + inst.n] = inst.X0
            t0 = time.process_time()
            S, F, inf2 = ctc_discrete(inst, S0, np.random.default_rng(1), eta=0.0, noise=0.7, smax=100 * N, memory=False)
            tc.append(time.process_time() - t0)
            st_c.append(inf2["steps"].mean())
            pc.append(inf2["solved"].mean())
        out[N] = dict(cpu_wsat_per_start=float(np.mean(tw) / args.R), cpu_walk17_per_start=float(np.mean(tc) / args.R),
                      steps_wsat=float(np.mean(st_w)), steps_walk17=float(np.mean(st_c)), p_wsat=float(np.mean(pw)), p_walk17=float(np.mean(pc)))
        print(N, out[N], flush=True)
    json.dump(out, open(os.path.join(OUT, "evolve_timing.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    e = sub.add_parser("evolve")
    e.add_argument("--gens", type=int, default=3)
    w = sub.add_parser("wtune")
    w.add_argument("--Ns", default="30,50,100,150,200")
    w.add_argument("--nit", type=int, default=4)
    w.add_argument("--R", type=int, default=100)
    w.add_argument("--luby-only", action="store_true", dest="luby_only")
    r = sub.add_parser("run")
    r.add_argument("--Ns", default="30,50")
    r.add_argument("--it0", type=int, default=0)
    r.add_argument("--it1", type=int, default=60)
    r.add_argument("--R", type=int, default=100)
    r.add_argument("--methods", default="")
    r.add_argument("--out", default="bench")
    a = sub.add_parser("agg")
    a.add_argument("--Ns", default="30,50,100,150,200")
    a.add_argument("--out", default="bench,hyb")
    f = sub.add_parser("fit")
    f.add_argument("--Ns", default="30,50,100,150,200")
    f.add_argument("--windows", default="30-100,50-100,50-200,100-200")
    f.add_argument("--out", default="bench,hyb")
    t = sub.add_parser("timing")
    t.add_argument("--Ns", default="50,100")
    t.add_argument("--nit", type=int, default=3)
    t.add_argument("--R", type=int, default=100)
    args = ap.parse_args()
    {"selftest": cmd_selftest, "evolve": cmd_evolve, "wtune": cmd_wtune, "run": cmd_run, "agg": cmd_agg, "fit": cmd_fit, "timing": cmd_timing}[args.cmd](args)


if __name__ == "__main__":
    main()
