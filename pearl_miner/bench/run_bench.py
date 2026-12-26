#!/usr/bin/env python3
"""Run one miner against the local mock pool and sample GPU power/clock/temperature.

  run_bench.py --name X --seconds 120 -- ./miner args... (use {pool} for HOST:PORT)

Samples of the first --warmup seconds after the first share are dropped. Output: one JSON object
with poolside TH/s, mean power, clocks and TH/W; for bpm also its counted TMAC/s (deterministic).
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time

QUERY = "power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.limit"


def sample():
    out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True).stdout.strip()
    return [float(x) for x in out.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--warmup", type=float, default=30)
    ap.add_argument("--share-work", type=float, default=2e13)
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--port", type=int, default=3333)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    os.makedirs(a.outdir, exist_ok=True)
    base = os.path.join(a.outdir, a.name)
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (base + ".shares", base + ".pool.json"):
        if os.path.exists(p):
            os.remove(p)
    pool = subprocess.Popen([sys.executable, os.path.join(here, "mockpool.py"), "--port", str(a.port),
                             "--share-work", str(a.share_work), "--out", base + ".pool.json", "--dump", base + ".shares"],
                            stdout=open(base + ".pool.log", "w"), stderr=subprocess.STDOUT)
    time.sleep(1)
    cmd = [c.replace("{pool}", f"127.0.0.1:{a.port}") for c in cmd]
    miner = subprocess.Popen(cmd, stdout=open(base + ".miner.log", "w"), stderr=subprocess.STDOUT,
                             start_new_session=True)
    samples, t0, first_share = [], time.monotonic(), None
    try:
        while time.monotonic() - t0 < a.seconds + 90:
            time.sleep(1)
            now = time.monotonic()
            if first_share is None and os.path.getsize(base + ".shares") > 0:
                first_share = now
            if first_share is not None:
                if now - first_share >= a.warmup:
                    samples.append(sample())
                if now - first_share >= a.seconds:
                    break
            elif now - t0 > 90:
                break
            if miner.poll() is not None:
                break
    finally:
        if miner.poll() is None:
            os.killpg(miner.pid, signal.SIGINT)
            try:
                miner.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(miner.pid, signal.SIGKILL)
        time.sleep(6)
        pool.terminate()
    stats = json.load(open(base + ".pool.json")) if os.path.exists(base + ".pool.json") else {}
    res = {"name": a.name, "cmd": " ".join(cmd), **stats}
    if samples:
        cols = list(zip(*samples))
        mean = [sum(c) / len(c) for c in cols]
        res.update(power_W=round(mean[0], 1), sm_MHz=round(mean[1]), mem_MHz=round(mean[2]), temp_C=round(mean[3], 1),
                   util=round(mean[4]), power_limit_W=round(mean[5]), n_samples=len(samples))
        if res.get("poolside_THs"):
            res["poolside_TH_per_W"] = round(res["poolside_THs"] / mean[0], 4)
    log = open(base + ".miner.log", errors="replace").read()
    for line in reversed(log.splitlines()):
        if '"TMAC_wall_s"' in line:
            d = json.loads(line)
            res["miner_TMAC_s"] = round(d["TMAC_wall_s"], 2)
            res["rejected"] = d.get("rejected")
            break
    if "miner_TMAC_s" in res and samples:
        res["miner_TH_per_W"] = round(res["miner_TMAC_s"] / res["power_W"], 4)
    rates = re.findall(r"(\d{3}(?:\.\d+)?)\s*(?:TH/s|TMAC/s)", log)
    if rates:
        res["miner_reported_last"] = rates[-5:]
    with open(base + ".json", "w") as f:
        json.dump(res, f)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
