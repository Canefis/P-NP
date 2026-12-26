#!/usr/bin/env python3
"""Local PearlHash stratum pool for benchmarking: fixed cert-v3 job, counts submitted work.

Poolside hashrate = sum over shares of 2^256 / (target + 1) / elapsed. It is the only number
comparable across miners, but it is noisy: relative error ~ 1 / sqrt(shares).
Shares are NOT verified here; `--dump` stores the proofs for verification with zk-pow.
"""
import argparse
import json
import math
import os
import socketserver
import threading
import time


def notify(job_id, header_hex, target_hex, cert):
    params = {"job_id": job_id, "header": header_hex, "target": target_hex, "cert_version": cert}
    return {"id": None, "method": "mining.notify", "params": params}


class Stats:
    def __init__(self, work_per_share, out, dump):
        self.lock = threading.Lock()
        self.work = work_per_share
        self.shares = 0
        self.first = None
        self.last = None
        self.out = out
        self.dump = open(dump, "a") if dump else None

    def add(self, params):
        now = time.monotonic()
        with self.lock:
            if self.first is None:
                self.first = now
            self.last = now
            self.shares += 1
            if self.dump:
                self.dump.write(json.dumps(params) + "\n")
                self.dump.flush()

    def snapshot(self):
        with self.lock:
            span = (self.last - self.first) if self.shares > 1 else 0.0
            rate = (self.shares - 1) * self.work / span / 1e12 if span > 0 else 0.0
            err = 1.0 / math.sqrt(self.shares - 1) if self.shares > 1 else float("inf")
            return {"shares": self.shares, "seconds": round(span, 1), "poolside_THs": round(rate, 2),
                    "rel_err_1sigma": round(err, 4) if self.shares > 1 else None}


class Handler(socketserver.StreamRequestHandler):
    def send(self, obj):
        with self.wlock:
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

    def handle(self):
        srv = self.server
        self.wlock = threading.Lock()
        for raw in self.rfile:
            line = raw.decode(errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                print("non-JSON line:", line[:200], flush=True)
                continue
            method, mid = msg.get("method"), msg.get("id")
            if method == "mining.submit":
                srv.stats.add(msg.get("params"))
                self.send({"id": mid, "result": True, "error": None})
            elif method in ("mining.authorize", "mining.login", "login"):
                print("login:", line[:400], flush=True)
                self.send({"id": mid, "result": True, "error": None, "type": "v2"})
                self.send(notify("bench1", srv.header, srv.target_hex, srv.cert))
            elif method == "mining.subscribe":
                print("subscribe:", line[:400], flush=True)
                self.send({"id": mid, "result": True, "error": None})
            else:
                print("other:", line[:400], flush=True)
                if mid is not None:
                    self.send({"id": mid, "result": True, "error": None})


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3333)
    ap.add_argument("--share-work", type=float, default=2e13, help="expected MACs per share")
    ap.add_argument("--cert", type=int, default=3)
    ap.add_argument("--out", default="pool_stats.json")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    target = max(int(2**256 / a.share_work) - 1, 1)
    # version | prev | merkle | timestamp | nbits
    header = os.urandom(68) + int(time.time()).to_bytes(4, "little") + (0x1D00FFFF).to_bytes(4, "little")
    srv = Server(("127.0.0.1", a.port), Handler)
    srv.header = header.hex()
    srv.target_hex = f"{target:064x}"
    srv.cert = a.cert
    srv.stats = Stats(2**256 / (target + 1), a.out, a.dump)

    def report():
        while True:
            time.sleep(5)
            with open(a.out, "w") as f:
                json.dump(srv.stats.snapshot(), f)

    threading.Thread(target=report, daemon=True).start()
    print(f"mock pool on 127.0.0.1:{a.port}, share work {a.share_work:.3g}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
