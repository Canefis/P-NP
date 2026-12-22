#!/usr/bin/env python3
"""Learned navigator for chain reconnection: a small message-passing network on the variable-clause graph.

Pipeline (see RESULTS.md section 12):
  data      stuck-after-M1 states at N = 12, 16 with exact labels (flip mask to the nearest solution)
  train     message-passing GNN (PyTorch), weights exported to NumPy
  maskeval  ranking quality of the predicted mask vs. simple heuristics (N = 12, 16 held out, 20, 24)
  tune      choose batch size / bias strength on N = 20 validation instances (never on the test sizes)
  run       benchmark M1_NeuralChain variants vs greedy chain_LN and controls (equal-work accounting)
  fit       decay-length fits
  selftest

Cost unit `work` is the one of chain_reconnection.py (candidate evaluations); the network inference is
added in multiply-accumulates (1 MAC = 1 unit), reported separately as `work_gnn`.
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
from chain_reconnection import CMAX_MICRO, Inst, apply_chain, chain_search  # noqa: E402
from reconnection_solver import OUT, fit_model, random_sat_formula, residual, run_m1  # noqa: E402

TRAIN_SEED = 7000
BENCH_SEED = 4000
HID = 16
LAYERS = 3
FV = 6
FC = 6
WEIGHTS = os.path.join(OUT, "neural_chain_weights.npz")


# --------------------------------------------------------------------------
# exact labels
# --------------------------------------------------------------------------


def all_solutions(f, chunk=1 << 20):
    """All satisfying assignments (+-1 vectors) of a formula with n <= ~22 variables."""
    n = f.n
    var = np.array([[v for v, _ in cl] for cl in f.clauses])
    sg = np.array([[s for _, s in cl] for cl in f.clauses])
    sols = []
    for start in range(0, 1 << n, chunk):
        idx = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        sat = np.ones(len(idx), dtype=bool)
        for j in range(f.m):
            ok = np.zeros(len(idx), dtype=bool)
            for p in range(3):
                bit = ((idx >> int(var[j, p])) & 1).astype(np.int8) * 2 - 1
                ok |= bit * sg[j, p] == 1
            sat &= ok
            if not sat.any():
                break
        sel = idx[sat]
        if len(sel):
            sols.append(((sel[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8) * 2 - 1)
    return np.concatenate(sols) if sols else np.zeros((0, n), dtype=np.int8)


def nearest_masks(S, inst, sols):
    """Soft flip-mask target: variables differing from the nearest solution(s); ties averaged."""
    n = inst.n
    x = (S[:, 1 : 1 + n] * S[:, :1]).astype(np.int8)
    diff = x[:, None, :] != sols[None, :, :]
    d = diff.sum(-1)
    near = d == d.min(axis=1, keepdims=True)
    tgt = (diff * near[..., None]).sum(1) / near.sum(1, keepdims=True)
    return tgt.astype(np.float32), d.min(axis=1)


def make_instance(seed, N, it, alpha=4.26, R=100):
    rng_inst = np.random.default_rng([seed, N, it])
    f = random_sat_formula(N, alpha, rng_inst)
    inst = Inst(f)
    S0 = rng_inst.choice([-1.0, 1.0], size=(R, inst.K))
    return f, inst, S0, np.random.default_rng([seed, N, it, 1])


def stuck_states(seed, N, it, R=100):
    f, inst, S0, rng_alg = make_instance(seed, N, it, R=R)
    S, F = S0.copy(), S0 @ inst.L
    run_m1(S, F, inst.L, rng_alg, cmax=CMAX_MICRO)
    bad = np.nonzero((S * F).sum(1) != inst.ground)[0]
    return f, inst, S[bad], F[bad]


# --------------------------------------------------------------------------
# features and heuristics
# --------------------------------------------------------------------------


def dq1(S, F, inst):
    """Exact Delta Q of flipping one variable ring and re-optimising its clause ancillas."""
    n, anc, L = inst.n, inst.anc, inst.L
    ga = -4 * S[:, anc] * F[:, anc]
    Lia = L[1 : 1 + n][:, anc]
    sv = S[:, 1 : 1 + n]
    sa = S[:, anc]
    t = ga[:, None, :] + 8 * sa[:, None, :] * sv[:, :, None] * Lia[None]
    t = np.where(Lia[None] != 0, np.minimum(t, 0.0), 0.0)
    return -4 * sv * F[:, 1 : 1 + n] + t.sum(-1)


def features(S, F, inst):
    n, m = inst.n, inst.m
    R = len(S)
    x = S[:, 1 : 1 + n] * S[:, :1]
    lit = inst.sg[None] * x[:, inst.var - 1]
    true = lit > 0
    onehot = np.zeros((m, 3, n))
    for p in range(3):
        onehot[np.arange(m), p, inst.var[:, p] - 1] = 1.0
    Mpos = np.einsum("mpn,rmp->rmn", onehot, true.astype(float))
    Mneg = np.einsum("mpn,rmp->rmn", onehot, (~true).astype(float))
    stress = (inst.clause_Q(S) + 4) / 4
    ntrue = true.sum(-1)
    cf = np.concatenate(
        [stress[..., None], (S[:, inst.anc] * S[:, :1])[..., None], np.eye(4)[ntrue]], axis=-1
    )
    unsat_adj = (stress > 0.5).astype(float) @ inst.Inc
    vf = np.stack(
        [
            S[:, 1 : 1 + n] * F[:, 1 : 1 + n] / 4,
            dq1(S, F, inst) / 4,
            x,
            np.broadcast_to(inst.deg[None] / 13.0, (R, n)),
            unsat_adj / 4,
            (Mpos.sum(1) - Mneg.sum(1)) / 13.0,
        ],
        axis=-1,
    )
    return vf, cf, Mpos, Mneg


def gnn_macs(inst):
    n, m, H = inst.n, inst.m, HID
    per_layer = (n + m) * 3 * H * H + 12 * m * H
    return n * FV * H + m * FC * H + LAYERS * per_layer + n * (H * H + H)


def forward_np(W, vf, cf, Mpos, Mneg):
    hv = vf @ W["Wv_in"] + W["bv_in"]
    hc = cf @ W["Wc_in"] + W["bc_in"]
    hv, hc = np.maximum(hv, 0), np.maximum(hc, 0)
    for l in range(LAYERS):
        cat = np.concatenate([hc, Mpos @ hv / 4, Mneg @ hv / 4], axis=-1)
        hc = np.maximum(hc + cat @ W[f"Wc{l}"] + W[f"bc{l}"], 0)
        cat = np.concatenate([hv, np.swapaxes(Mpos, 1, 2) @ hc / 4, np.swapaxes(Mneg, 1, 2) @ hc / 4], axis=-1)
        hv = np.maximum(hv + cat @ W[f"Wv{l}"] + W[f"bv{l}"], 0)
    h = np.maximum(hv @ W["Wo1"] + W["bo1"], 0)
    return (h @ W["Wo2"] + W["bo2"])[..., 0]


def load_weights(path=WEIGHTS):
    z = np.load(path)
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------
# data / training / evaluation
# --------------------------------------------------------------------------


def cmd_data(args):
    os.makedirs(OUT, exist_ok=True)
    for N in (12, 16):
        recs = []
        for it in range(args.inst):
            f, inst, S, F = stuck_states(TRAIN_SEED, N, it)
            if not len(S):
                continue
            sols = all_solutions(f)
            tgt, dist = nearest_masks(S, inst, sols)
            recs.append((it, S.astype(np.int8), tgt, dist))
        np.savez_compressed(
            os.path.join(OUT, f"neural_dataset_n{N}.npz"),
            it=np.concatenate([[r[0]] * len(r[1]) for r in recs]),
            S=np.concatenate([r[1] for r in recs]),
            target=np.concatenate([r[2] for r in recs]),
            dist=np.concatenate([r[3] for r in recs]),
        )
        tot = sum(len(r[1]) for r in recs)
        print(f"N={N}: {tot} stuck states from {len(recs)} instances; mean flip-mask size "
              f"{np.mean(np.concatenate([r[3] for r in recs])):.2f}", flush=True)


def load_dataset(N):
    z = np.load(os.path.join(OUT, f"neural_dataset_n{N}.npz"))
    return z["it"], z["S"].astype(float), z["target"], z["dist"]


def build_torch_batches(N, its_sel):
    import torch

    it, S, tgt, _ = load_dataset(N)
    batches = []
    for i in its_sel:
        idx = np.nonzero(it == i)[0]
        if not len(idx):
            continue
        f, inst, _, _ = make_instance(TRAIN_SEED, N, int(i))
        Sb = S[idx]
        Fb = Sb @ inst.L
        vf, cf, Mp, Mn = features(Sb, Fb, inst)
        batches.append(tuple(torch.tensor(a, dtype=torch.float32) for a in (vf, cf, Mp, Mn, tgt[idx])))
    return batches


def make_torch_model():
    import torch
    import torch.nn as nn

    class Nav(nn.Module):
        def __init__(self):
            super().__init__()
            self.vin, self.cin = nn.Linear(FV, HID), nn.Linear(FC, HID)
            self.cl = nn.ModuleList(nn.Linear(3 * HID, HID) for _ in range(LAYERS))
            self.vl = nn.ModuleList(nn.Linear(3 * HID, HID) for _ in range(LAYERS))
            self.o1, self.o2 = nn.Linear(HID, HID), nn.Linear(HID, 1)

        def forward(self, vf, cf, Mp, Mn):
            hv, hc = torch.relu(self.vin(vf)), torch.relu(self.cin(cf))
            for cl, vl in zip(self.cl, self.vl):
                hc = torch.relu(hc + cl(torch.cat([hc, Mp @ hv / 4, Mn @ hv / 4], -1)))
                hv = torch.relu(hv + vl(torch.cat([hv, Mp.transpose(1, 2) @ hc / 4, Mn.transpose(1, 2) @ hc / 4], -1)))
            return self.o2(torch.relu(self.o1(hv)))[..., 0]

    return Nav()


def export_weights(model, path=WEIGHTS):
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    W = {"Wv_in": sd["vin.weight"].T, "bv_in": sd["vin.bias"], "Wc_in": sd["cin.weight"].T, "bc_in": sd["cin.bias"],
         "Wo1": sd["o1.weight"].T, "bo1": sd["o1.bias"], "Wo2": sd["o2.weight"].T, "bo2": sd["o2.bias"]}
    for l in range(LAYERS):
        W[f"Wc{l}"], W[f"bc{l}"] = sd[f"cl.{l}.weight"].T, sd[f"cl.{l}.bias"]
        W[f"Wv{l}"], W[f"bv{l}"] = sd[f"vl.{l}.weight"].T, sd[f"vl.{l}.bias"]
    np.savez(path, **W)
    return W


def auc(score, target):
    """Mean ROC-AUC of per-state node ranking, positives = target > 0.5."""
    out = []
    for sc, tg in zip(score, target):
        pos = tg > 0.5
        if pos.all() or not pos.any():
            continue
        ranks = sc.argsort().argsort() + 1.0
        out.append((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))
    return float(np.mean(out))


def topk_precision(score, target, k):
    idx = np.argsort(-score, axis=1)[:, :k]
    return float(np.take_along_axis((target > 0.5).astype(float), idx, 1).mean())


def cmd_train(args):
    import torch

    torch.manual_seed(0)
    np.random.seed(0)
    train_its = list(range(args.inst - args.holdout))
    train = build_torch_batches(12, train_its) + build_torch_batches(16, train_its)
    model = make_torch_model()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    lossf = torch.nn.BCEWithLogitsLoss()
    log = []
    for ep in range(args.epochs):
        perm = np.random.permutation(len(train))
        tot = 0.0
        for i in perm:
            vf, cf, Mp, Mn, tg = train[i]
            opt.zero_grad()
            loss = lossf(model(vf, cf, Mp, Mn), tg)
            loss.backward()
            opt.step()
            tot += float(loss)
        sched.step()
        log.append(tot / len(train))
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:3d} loss {log[-1]:.4f}", flush=True)
    W = export_weights(model)
    with open(os.path.join(OUT, "neural_chain_train_log.json"), "w") as fh:
        json.dump(dict(loss=log, params=int(sum(p.numel() for p in model.parameters())), epochs=args.epochs,
                       train_instances=len(train)), fh)
    vf, cf, Mp, Mn, tg = train[0]
    chk = forward_np(W, vf.numpy().astype(float), cf.numpy().astype(float), Mp.numpy().astype(float), Mn.numpy().astype(float))
    ref = model(vf, cf, Mp, Mn).detach().numpy()
    print("numpy/torch max diff", float(np.abs(chk - ref).max()))


def cmd_maskeval(args):
    W = load_weights()
    rng = np.random.default_rng(5)
    res = {}
    for N, seed, its in ((12, TRAIN_SEED, range(args.inst - args.holdout, args.inst)),
                         (16, TRAIN_SEED, range(args.inst - args.holdout, args.inst)),
                         (20, TRAIN_SEED, range(500, 500 + args.val)),
                         (24, TRAIN_SEED, range(600, 600 + args.val24))):
        rows = {"gnn": [], "dq1": [], "stress": [], "random": []}
        tgts, scs = [], {k: [] for k in rows}
        for it in its:
            f, inst, S, F = stuck_states(seed, N, it)
            if not len(S):
                continue
            sols = all_solutions(f)
            tgt, _ = nearest_masks(S, inst, sols)
            vf, cf, Mp, Mn = features(S, F, inst)
            scs["gnn"].append(forward_np(W, vf, cf, Mp, Mn))
            scs["dq1"].append(-vf[..., 1])
            scs["stress"].append(vf[..., 0])
            scs["random"].append(rng.random(tgt.shape))
            tgts.append(tgt)
        tg = np.concatenate(tgts)
        res[N] = dict(states=len(tg), mean_mask=float((tg > 0.5).sum(1).mean()))
        for k in scs:
            sc = np.concatenate(scs[k])
            res[N][k] = dict(auc=auc(sc, tg), top1=topk_precision(sc, tg, 1), top3=topk_precision(sc, tg, 3))
        print(N, json.dumps(res[N]), flush=True)
    with open(os.path.join(OUT, "neural_chain_maskeval.json"), "w") as fh:
        json.dump(res, fh, indent=1)


# --------------------------------------------------------------------------
# M1_NeuralChain
# --------------------------------------------------------------------------

POLICIES = {
    "chain_LN": dict(order=None, lam=0.0),
    "rand_rank": dict(order="rand", lam=0.0),
    "heur_rank": dict(order="heur", lam=0.0),
    "nc_rank": dict(order="gnn", lam=0.0),
    "nc_guided": dict(order=None, lam=1.0),
    "nc_both": dict(order="gnn", lam=1.0),
    "heur_guided": dict(order=None, lam=0.0, heurbias=1.0),
    "nc_first": dict(order=None, lam=1.0, first_only=True),
}


def run_nchain(S, F, inst, rng, policy, W, cnt, seedcnt, gcost, batch=4, lam=None, Lmax=None):
    L = inst.L
    n = inst.n
    cfg = POLICIES[policy]
    lam = cfg["lam"] if lam is None else lam
    Lmax = Lmax or n
    ops = np.zeros(len(S), dtype=np.int64)
    flips = np.zeros(len(S), dtype=np.int64)
    active = np.nonzero((S * F).sum(1) != inst.ground)[0]
    macs = gnn_macs(inst)
    seen = np.zeros(len(S), dtype=bool)
    while len(active):
        Sa, Fa = S[active], F[active]
        order, bias = None, None
        if cfg.get("first_only"):
            new = ~seen[active]
            seen[active] = True
            bias = np.zeros((len(active), n))
            if new.any():
                vf, cf, Mp, Mn = features(Sa[new], Fa[new], inst)
                bias[new] = 4 * lam * forward_np(W, vf, cf, Mp, Mn)
                gcost[0] += macs * int(new.sum())
        elif cfg["order"] == "gnn" or lam > 0 and "heurbias" not in cfg:
            vf, cf, Mp, Mn = features(Sa, Fa, inst)
            z = forward_np(W, vf, cf, Mp, Mn)
            gcost[0] += macs * len(active)
            if lam > 0:
                bias = 4 * lam * z
            if cfg["order"] == "gnn":
                order = np.argsort(-z, axis=1)
        elif cfg["order"] == "heur" or "heurbias" in cfg:
            d1 = dq1(Sa, Fa, inst)
            cnt[0] += float(len(active) * (inst.deg.sum() + n))
            if cfg["order"] == "heur":
                order = np.argsort(d1, axis=1)
            if "heurbias" in cfg:
                bias = -cfg["heurbias"] * d1
        elif cfg["order"] == "rand":
            order = np.argsort(rng.random((len(active), n)), axis=1)
        improved = []
        if order is None:
            bdq, chains, lens = chain_search(S, F, inst, active, Lmax, "all", cnt, bias=bias, seedcnt=seedcnt)
            picks = [(r, dq, ch, ln) for r, dq, ch, ln in zip(active, bdq, chains, lens) if dq < 0]
        else:
            picks = []
            pend = np.arange(len(active))
            for t0 in range(0, n, batch):
                if not len(pend):
                    break
                seeds = order[pend, t0 : t0 + batch]
                valid = np.ones(seeds.shape, dtype=bool)
                b = None if bias is None else bias[pend]
                bdq, chains, lens = chain_search(S, F, inst, active[pend], Lmax, "all", cnt, seeds=seeds, valid=valid,
                                                 bias=b, seedcnt=seedcnt)
                good = bdq < 0
                for q in np.nonzero(good)[0]:
                    picks.append((active[pend[q]], bdq[q], chains[q], lens[q]))
                pend = pend[~good]
        for r, dq, ch, ln in picks:
            s_new = apply_chain(S[r], inst, ch[:ln])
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


def benchmark(N, inst_n, R, variants, alpha, seed, W, params):
    acc = {}
    t0 = time.time()
    for it in range(inst_n):
        f, inst, S0, rng_alg = make_instance(seed, N, it, alpha, R)
        L, ground = inst.L, inst.ground
        S1, F1 = S0.copy(), S0 @ L
        cnt1 = [0.0]
        o1, f1, _ = run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO, counter=cnt1)
        Q1 = (S1 * F1).sum(1)
        p1 = float((Q1 == ground).mean())
        w1 = cnt1[0] / R
        rec = {"m1": dict(p=p1, resid=residual(Q1, ground), work=w1, work_gnn=0.0, seeds=0.0)}
        for v in variants:
            S, F = S1.copy(), F1.copy()
            cnt, seedcnt, gcost = [0.0], [0.0], [0.0]
            ops, fl = run_nchain(S, F, inst, np.random.default_rng([seed, N, it, 2]), v, W, cnt, seedcnt, gcost,
                                 batch=params.get("batch", 4), lam=params.get("lam", {}).get(v))
            Q = (S * F).sum(1)
            assert np.all(Q >= ground - 1e-9) and np.all(Q <= Q1 + 1e-9)
            p = float((Q == ground).mean())
            wg = gcost[0] / R
            work = w1 + cnt[0] / R + wg
            k = max(1.0, work / w1)
            rec[v] = dict(p=p, resid=residual(Q, ground), work=work, work_gnn=wg, k_work=k,
                          p_restart=1 - (1 - p1) ** k, seeds=seedcnt[0] / R, ops=float(ops.mean()))
        for key, d in rec.items():
            a = acc.setdefault(key, {})
            for kk, vv in d.items():
                a.setdefault(kk, []).append(vv)
        # restart(chain_LN) at the work of every variant
        if "chain_LN" in rec:
            pl, wl = rec["chain_LN"]["p"], rec["chain_LN"]["work"]
            for v in variants:
                kk = max(1.0, rec[v]["work"] / wl)
                acc[v].setdefault("p_restart_LN", []).append(1 - (1 - pl) ** kk)
    out = dict(N=N, inst=inst_n, R=R, alpha=alpha, wall_s=time.time() - t0, params=params)
    for key, d in acc.items():
        out[key] = {kk: float(np.nanmean(v)) for kk, v in d.items()}
        out[key]["p_sem"] = float(np.std(d["p"]) / np.sqrt(len(d["p"])))
    return out


def cmd_run(args):
    W = load_weights()
    params = dict(batch=args.batch, lam={})
    if args.lam is not None:
        params["lam"] = {v: args.lam for v in ("nc_guided", "nc_both", "nc_first")}
    Ns = [int(x) for x in args.Ns.split(",")]
    variants = args.variants.split(",")
    rows = []
    for N in Ns:
        row = benchmark(N, args.inst, args.R, variants, args.alpha, args.seed, W, params)
        rows.append(row)
        brief = {k: (round(v["p"], 4), round(v["work"]), round(v.get("work_gnn", 0)))
                 for k, v in row.items() if isinstance(v, dict) and "p" in v}
        print(N, f"{row['wall_s']:.0f}s", brief, flush=True)
        with open(os.path.join(OUT, args.out + ".json"), "w") as fh:
            json.dump(rows, fh, indent=1)


def cmd_tune(args):
    """Validation on N=20 instances (it 500..): batch size and bias strength."""
    W = load_weights()
    out = []
    grid = [("nc_rank", dict(batch=b)) for b in (2, 4, 8)] + [("nc_guided", dict(lam={"nc_guided": l})) for l in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)] \
        + [("nc_both", dict(batch=4, lam={"nc_both": l})) for l in (0.5, 1.0, 2.0, 4.0)]
    for v, prm in grid:
        prm = dict(prm)
        prm.setdefault("batch", 4)
        rows = benchmark_val(20, args.val, 100, ["chain_LN", v], 4.26, W, prm)
        out.append(dict(variant=v, params=prm, **rows))
        print(v, prm, {k: (round(x["p"], 4), round(x["work"])) for k, x in rows.items()}, flush=True)
    with open(os.path.join(OUT, "neural_chain_tune.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def benchmark_val(N, inst_n, R, variants, alpha, W, params):
    acc = {}
    for it in range(500, 500 + inst_n):
        f, inst, S0, rng_alg = make_instance(TRAIN_SEED, N, it, alpha, R)
        L, ground = inst.L, inst.ground
        S1, F1 = S0.copy(), S0 @ L
        cnt1 = [0.0]
        run_m1(S1, F1, L, rng_alg, cmax=CMAX_MICRO, counter=cnt1)
        for v in variants:
            S, F = S1.copy(), F1.copy()
            cnt, sc, gc = [0.0], [0.0], [0.0]
            run_nchain(S, F, inst, np.random.default_rng([TRAIN_SEED, N, it, 2]), v, W, cnt, sc, gc,
                       batch=params.get("batch", 4), lam=params.get("lam", {}).get(v))
            Q = (S * F).sum(1)
            a = acc.setdefault(v, dict(p=[], work=[]))
            a["p"].append(float((Q == ground).mean()))
            a["work"].append((cnt1[0] + cnt[0] + gc[0]) / R)
    return {v: dict(p=float(np.mean(a["p"])), work=float(np.mean(a["work"]))) for v, a in acc.items()}


def cmd_fit(args):
    rows = []
    for name in args.out.split("+"):
        with open(os.path.join(OUT, name + ".json")) as fh:
            rows += json.load(fh)
    rows.sort(key=lambda r: r["N"])
    floor = 0.5 / (rows[0]["inst"] * rows[0]["R"])
    series = {}
    for k, v in rows[0].items():
        if isinstance(v, dict) and "p" in v:
            series[k] = ("p", "p_sem")
            for extra in ("p_restart", "p_restart_LN"):
                if extra in v:
                    series[f"{k}@{extra}"] = (extra, None)
    res = {}
    rng = np.random.default_rng(0)
    for name, (key, sem) in series.items():
        base_key = name.split("@")[0]
        for lab, lo in (("16-50", 16), ("24-50", 24)):
            sel = [(r["N"], r[base_key][key], r[base_key][sem] if sem else 0.0) for r in rows if r["N"] >= lo]
            if len(sel) < 3:
                continue
            base = fit_model([a for a, _, _ in sel], [b for _, b, _ in sel], floor)
            if sem:
                xs = [fit_model([a for a, _, _ in sel], [max(floor, rng.normal(b, c)) for _, b, c in sel], floor)["xi"]
                      for _ in range(800)]
                base["xi_lo"], base["xi_hi"] = float(np.percentile(xs, 16)), float(np.percentile(xs, 84))
            res[f"{name}|{lab}"] = base
    for lab, lo in (("16-50", 16), ("24-50", 24)):
        for k in series:
            if "@" in k:
                continue
            sel = [r for r in rows if r["N"] >= lo]
            ps = [r[k]["p"] for r in sel]
            Ns = [r["N"] for r in sel]
            res[f"{k}|{lab}|local_xi"] = [float(-(Ns[i + 1] - Ns[i]) / np.log(ps[i + 1] / ps[i])) for i in range(len(Ns) - 1)]
    print(json.dumps(res, indent=1))
    with open(os.path.join(OUT, args.out.replace("+", "_") + "_fit.json"), "w") as fh:
        json.dump(res, fh, indent=1)


def cmd_selftest(args):
    from chain_reconnection import run_chain  # noqa: F401

    rng = np.random.default_rng(1)
    f = random_sat_formula(10, 4.26, rng)
    inst = Inst(f)
    sols = all_solutions(f)
    L = inst.L
    # solutions are ground states
    for x in sols[:5]:
        s = np.concatenate([[1.0], x.astype(float), np.ones(inst.m)])
        s[inst.anc] = 1.0
        H = L @ s
        s[inst.anc] = np.where(-4 * s[inst.anc] * H[inst.anc] < 0, -s[inst.anc], s[inst.anc])
        assert abs(s @ L @ s - inst.ground) < 1e-9
    S = rng.choice([-1.0, 1.0], size=(40, inst.K))
    F = S @ L
    run_m1(S, F, L, rng, cmax=CMAX_MICRO)
    d = dq1(S, F, inst)
    for r in range(5):
        for i in range(inst.n):
            s2 = apply_chain(S[r], inst, [i])
            assert abs((s2 @ L @ s2 - S[r] @ L @ S[r]) - d[r, i]) < 1e-9
    vf, cf, Mp, Mn = features(S, F, inst)
    assert vf.shape == (40, inst.n, FV) and cf.shape == (40, inst.m, FC)
    rng2 = np.random.default_rng(2)
    W = {"Wv_in": rng2.normal(size=(FV, HID)), "bv_in": np.zeros(HID), "Wc_in": rng2.normal(size=(FC, HID)),
         "bc_in": np.zeros(HID), "Wo1": rng2.normal(size=(HID, HID)), "bo1": np.zeros(HID),
         "Wo2": rng2.normal(size=(HID, 1)), "bo2": np.zeros(1)}
    for l in range(LAYERS):
        for nm in ("c", "v"):
            W[f"W{nm}{l}"] = 0.1 * rng2.normal(size=(3 * HID, HID))
            W[f"b{nm}{l}"] = np.zeros(HID)
    for pol in POLICIES:
        S2, F2 = S.copy(), F.copy()
        run_nchain(S2, F2, inst, rng, pol, W, [0.0], [0.0], [0.0], batch=3)
        assert np.allclose(F2, S2 @ L) and np.all((S2 * F2).sum(1) <= (S * F).sum(1) + 1e-9)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "train", "maskeval", "tune", "run", "fit", "selftest"])
    ap.add_argument("--Ns", default="16,24,30,40,50")
    ap.add_argument("--inst", type=int, default=60)
    ap.add_argument("--R", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=4.26)
    ap.add_argument("--variants", default="chain_LN,rand_rank,heur_rank,nc_rank,nc_guided,nc_both")
    ap.add_argument("--seed", type=int, default=BENCH_SEED)
    ap.add_argument("--out", default="neural")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--val24", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lam", type=float, default=None)
    args = ap.parse_args()
    if args.cmd in ("data", "train", "maskeval") and "--inst" not in sys.argv:
        args.inst = 140
    dict(data=cmd_data, train=cmd_train, maskeval=cmd_maskeval, tune=cmd_tune, run=cmd_run, fit=cmd_fit,
         selftest=cmd_selftest)[args.cmd](args)


if __name__ == "__main__":
    main()
