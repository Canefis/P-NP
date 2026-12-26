#!/usr/bin/env python3
"""Local Pearl Gateway stand-in for V4 (FP8) runs.

Serves getMiningInfo, counts submitPlainProof calls and reports work/s from them
(2^256 / target per share). Proofs are not verified here; the miner verifies each one with zk-pow
before it submits, and `--dump` keeps them.
"""
import argparse
import base64
import hashlib
import json
import math
import os
import socketserver
import threading
import time


class State:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.work = a.share_work
        self.target = max(int(2**256 / a.share_work), 1)
        self.parent = os.urandom(108 - 4)
        self.parent = (0x20000000).to_bytes(4, "little") + self.parent
        self.parent = self.parent[:72] + (0x1D00FFFF).to_bytes(4, "little") + self.parent[76:]
        self.header_at = 0.0
        self.header = b""
        self.jobs = 0
        self.shares = 0
        self.stale = 0
        self.first = None
        self.last = None

    def job(self):
        with self.lock:
            now = time.monotonic()
            if not self.header or now - self.header_at >= self.a.header_seconds:
                prev = hashlib.sha256(hashlib.sha256(self.parent).digest()).digest()
                self.header = ((0x20000000).to_bytes(4, "little") + prev + os.urandom(32)
                               + int(time.time()).to_bytes(4, "little") + (0x1D00FFFF).to_bytes(4, "little"))
                self.header_at = now
                self.jobs += 1
            return {"cert_version": 4, "incomplete_header_bytes": base64.b64encode(self.header).decode(),
                    "target": self.target, "ancestor_headers": [base64.b64encode(self.parent).decode()]}

    def submit(self, params):
        with self.lock:
            sent = base64.b64decode(params["mining_job"]["incomplete_header_bytes"])
            if sent != self.header:
                self.stale += 1
                return
            now = time.monotonic()
            self.first = self.first or now
            self.last = now
            self.shares += 1
            if self.a.dump:
                with open(self.a.dump, "a") as f:
                    f.write(json.dumps(params) + "\n")

    def snapshot(self):
        with self.lock:
            span = (self.last - self.first) if self.shares > 1 else 0.0
            rate = (self.shares - 1) * self.work / span / 1e12 if span > 0 else 0.0
            err = 1.0 / math.sqrt(self.shares - 1) if self.shares > 1 else None
            return {"shares": self.shares, "stale": self.stale, "jobs": self.jobs, "seconds": round(span, 1),
                    "poolside_THs": round(rate, 2), "rel_err_1sigma": err and round(err, 4)}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        state = self.server.state
        for raw in self.rfile:
            # Pearl Gateway's miner RPC drops longer lines (READER_BUFFER_LIMIT).
            if len(raw) > 2**20:
                print(f"request of {len(raw)} bytes exceeds the gateway line limit", flush=True)
                return
            msg = json.loads(raw)
            if msg["method"] == "getMiningInfo":
                reply = {"jsonrpc": "2.0", "id": msg["id"], "result": state.job()}
            elif msg["method"] == "submitPlainProof":
                state.submit(msg["params"])
                reply = {"jsonrpc": "2.0", "id": msg["id"], "result": "submitted"}
            else:
                reply = {"jsonrpc": "2.0", "id": msg["id"], "error": "unknown method"}
            self.wfile.write((json.dumps(reply) + "\n").encode())
            self.wfile.flush()


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3334)
    ap.add_argument("--share-work", type=float, default=2e15, help="expected MACs per share")
    ap.add_argument("--header-seconds", type=float, default=60, help="new block template this often")
    ap.add_argument("--out", default="gateway_stats.json")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    srv = Server(("127.0.0.1", a.port), Handler)
    srv.state = State(a)

    def report():
        while True:
            time.sleep(5)
            with open(a.out, "w") as f:
                json.dump(srv.state.snapshot(), f)

    threading.Thread(target=report, daemon=True).start()
    print(f"mock gateway on 127.0.0.1:{a.port}, share work {a.share_work:.3g}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
