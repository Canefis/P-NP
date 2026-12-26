#!/usr/bin/env bash
# Compile every kernel-780 variant of kernels/variants.txt (plus kernel 448, f780 and v4prep) with
# ptxas -v and print the register/stack/spill figures. Needs CUDA_HOME (default /usr/local/cuda).
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
P=third_party/pearl/miner/pearl-gemm
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

compile() {
    local src=$1; shift
    "$CUDA_HOME/bin/nvcc" -std=c++20 --expt-relaxed-constexpr \
        -gencode=arch=compute_120a,code=sm_120a -diag-suppress 549 \
        -I"$P/csrc" -I"$P/third_party/cutlass/include" -I"$CUDA_HOME/include/cccl" \
        --ptxas-options=-v "$@" -c "$src" -o "$OUT/k.o" 2>&1
}

summary() {
    awk -v name="$1" '
        /Function properties for/ { fn = $0; sub(/.*for /, "", fn); gsub(/[\x27:]/, "", fn) }
        /stack frame/ { stack = $0; sub(/.*info *: */, "", stack) }
        /Used [0-9]+ registers/ { regs = $0; sub(/.*Used */, "", regs); sub(/ registers.*/, "", regs)
            if (fn ~ /kernel|lines/ && fn !~ /pairs|merkle|noise|pack|indices|mark/) printf "%-8s %-60s regs=%s | %s\n", name, substr(fn, 1, 60), regs, stack }'
}

while read -r name ptx rest; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    defs=()
    for kv in $rest; do defs+=("-DK780_${kv}"); done
    compile kernels/kernel780.cu -O3 -Xptxas "$ptx" "${defs[@]}" | summary "$name"
done < kernels/variants.txt
compile kernels/kernel448.cu -O3 | summary k448
compile kernels/f780.cu -O3 -Xptxas -O3 | summary f780
compile kernels/v4prep.cu -O3 -Xptxas -O3 | summary v4prep
