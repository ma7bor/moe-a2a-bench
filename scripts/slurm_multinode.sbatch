#!/bin/bash
# Multi-node NCCL run on a Slurm cluster. Usage:
#   sbatch --nodes=2 --gpus-per-node=4 scripts/slurm_multinode.sbatch --tokens 256 1024 --skew 0 1.0
#SBATCH --job-name=moe-a2a
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm_%j.log
set -euo pipefail

GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-4}
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

srun torchrun \
    --nnodes "$SLURM_NNODES" --nproc-per-node "$GPUS_PER_NODE" \
    --rdzv-backend c10d --rdzv-endpoint "$HEAD_NODE:29500" --rdzv-id "$SLURM_JOB_ID" \
    -m moe_a2a_bench.bench --check --out "results/slurm_${SLURM_JOB_ID}.csv" "$@"
