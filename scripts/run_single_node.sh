#!/bin/bash
# Full sweep on every GPU of one node, then the report. Usage: scripts/run_single_node.sh [extra bench args]
set -euo pipefail

NGPU=$(nvidia-smi -L | wc -l)
OUT="results/gpu_nccl_${NGPU}rank"

nvidia-smi topo -m > "${OUT}_topology.txt"  # record NVLink/PCIe layout alongside the numbers
torchrun --nproc-per-node "$NGPU" -m moe_a2a_bench.bench \
    --tokens 64 256 1024 4096 --hidden 4096 --experts 64 --top-k 8 --skew 0 0.5 1.0 1.5 \
    --check --out "${OUT}.csv" "$@"
python -m moe_a2a_bench.analyze "${OUT}.csv" --out "$OUT"
