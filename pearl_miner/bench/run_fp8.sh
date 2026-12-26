#!/usr/bin/env bash
# run_fp8.sh BINARY SECONDS SHARE_WORK OUT_DIR
# Mines FP8 against bench/mockgateway.py and prints the rate, board power, clocks and accepted shares.
# The shape comes from BPM_FP8_SHAPE=M,N,K when set.
set -euo pipefail
bin=$1 secs=$2 work=$3 out=$4
here=$(dirname "$0")
mkdir -p "$out"

python3 "$here/mockgateway.py" --port 3334 --share-work "$work" --out "$out/pool.json" >"$out/gateway.log" 2>&1 &
gateway=$!
nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader,nounits -lms 1000 >"$out/smi.csv" &
smi=$!
trap 'kill $gateway $smi 2>/dev/null || true' EXIT
sleep 0.5

"$bin" --pool gateway://127.0.0.1:3334 --wallet bench --worker w --json --seconds "$secs" --log "$out/miner.jsonl" >"$out/miner.out" 2>"$out/miner.err"

python3 - "$out" <<'PY'
import json, sys
out = sys.argv[1]
done = [r for r in map(json.loads, open(f'{out}/miner.jsonl')) if r['event'] == 'complete'][0]
# The first 15 one-second samples cover startup.
smi = [[float(x) for x in line.split(',')] for line in open(f'{out}/smi.csv') if line.count(',') == 3][15:]
busy = [r for r in smi if r[0] > 100] or smi
avg = lambda i: sum(r[i] for r in busy) / len(busy) if busy else float('nan')
print(f"{done['TMAC_wall_s']:.2f} TH/s  {avg(0):.0f} W  SM {avg(1):.0f} MHz  mem {avg(2):.0f} MHz  {avg(3):.0f} C  accepted {done['accepted']}")
print(open(f'{out}/pool.json').read())
PY
