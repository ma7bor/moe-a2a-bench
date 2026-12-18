# moe-a2a-bench

[![ci](https://github.com/ma7bor/moe-a2a-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ma7bor/moe-a2a-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Run on free GPUs in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/ma7bor/moe-a2a-bench/blob/main/notebooks/kaggle_gpu_benchmark.ipynb)

A small, reproducible benchmark of the **all-to-all communication behind expert-parallel
Mixture-of-Experts (MoE) inference**. It measures how dispatch/combine latency changes with batch
size and with how unevenly a router spreads tokens across experts.

![demo: make test, then make demo on 4 CPU ranks](docs/demo.gif)

<sub>Real output of <code>make test</code> and <code>make demo</code> on 4 CPU ranks, sped up (the demo takes ~45 s on 4 vCPUs).</sub>

## Capabilities

| | |
|---|---|
| **Realistic MoE exchange** | Full expert-parallel layer communication: top-k routing, split-size exchange, token permutation, `all_to_all_single` dispatch, gate-weighted combine |
| **Custom CUDA kernels** | `--kernels cuda`: 16-byte vectorized token gather, and an atomic-free combine where each token gathers its own top-k results (single pass, fp32 accumulation, deterministic). Compared against the PyTorch-ops baseline on the same run |
| **GPU-initiated communication** | `--comm nvshmem`: all-to-all through PyTorch symmetric memory on NVSHMEM (`all_to_all_vdev`). Split sizes never leave the GPU, removing the host synchronization that the NCCL path needs every step |
| **Built-in correctness check** | `--check` verifies `combine(dispatch(x)) == x` on every rank and configuration, so fast numbers are also correct ones |
| **Router skew modelling** | Zipf-distributed expert popularity (`--skew`) with the resulting load imbalance reported for each run |
| **Tail-latency metrics** | p50 / p99 for dispatch and combine, taken as the slowest rank per iteration, plus effective bandwidth |
| **Any backend, any scale** | NCCL or NVSHMEM on GPUs (bf16/fp16/fp32) and Gloo on CPUs; one process per device via `torchrun`; single node or multi-node |
| **Cluster-ready** | One-command single-node GPU sweep (records `nvidia-smi` topology) and a Slurm multi-node job script |
| **Analysis pipeline** | pandas summary table (Markdown + CSV) and Matplotlib plots: latency vs batch size, latency vs imbalance |
| **Reproducible** | Seeded routing and inputs, raw CSVs kept under `results/`, CI runs lint and a 4-rank end-to-end test on every push |

## Try it in one minute (no GPU needed)

```bash
git clone https://github.com/ma7bor/moe-a2a-bench && cd moe-a2a-bench
pip install torch --index-url https://download.pytorch.org/whl/cpu
make install test demo        # results, plots and summary land in results/demo/
```

## Why

In expert-parallel inference, every MoE layer sends each token to the GPUs that host its top-k experts,
then gathers the results back. That traffic is many-to-many and its shape changes every step with the
router's decisions. At small decode batches it often dominates layer latency. This repo isolates that
exchange so it can be measured on its own, across backends (NCCL on GPUs, Gloo on CPUs), sizes and
routing distributions.

## What one iteration does

```
dispatch   count (token, expert) pairs per destination rank → gather tokens into rank order
           → all-to-all (split sizes exchanged on host for NCCL, on device for NVSHMEM)
combine    all-to-all back → each token sums its top-k results weighted by their gates
```

Experts are the identity, so `combine(dispatch(x)) == x`. Running with `--check` asserts this on every configuration,
which makes the benchmark a correctness test as well.

Routing is synthetic: per token, top-k distinct experts are drawn from a Zipf distribution with exponent `skew`
(0 = uniform, larger values concentrate traffic on a few experts, as real routers often do). Experts are
sharded contiguously across ranks. The **load imbalance** (max/mean tokens received per rank) is reported with every result.

Reported per configuration: p50/p99 dispatch and combine latency (max across ranks per iteration, since a
collective is as slow as its slowest rank), effective dispatch bandwidth, imbalance, and round-trip error.

## Quick start

```bash
pip install -e '.[dev]'          # CPU-only: pip install torch --index-url https://download.pytorch.org/whl/cpu first

# 8 GPUs on one node (NCCL, bf16)
torchrun --nproc-per-node 8 -m moe_a2a_bench.bench \
    --tokens 64 256 1024 4096 --hidden 4096 --experts 64 --top-k 8 --skew 0 0.5 1.0 1.5 --check \
    --out results/gpu_nccl_8rank.csv

# Anywhere: 4 CPU ranks (Gloo, fp32)
torchrun --nproc-per-node 4 -m moe_a2a_bench.bench --hidden 1024 --experts 32 --top-k 4 --check \
    --out results/cpu_gloo_4rank.csv

# Summary table + plots
python -m moe_a2a_bench.analyze results/cpu_gloo_4rank.csv --out results/cpu_gloo_4rank
```

### Kernel and transport variants (GPU)

```bash
# PyTorch ops vs custom CUDA kernels over NCCL, then the GPU-initiated NVSHMEM transport
torchrun --nproc-per-node 8 -m moe_a2a_bench.bench --kernels torch cuda --check
torchrun --nproc-per-node 8 -m moe_a2a_bench.bench --kernels cuda --comm nvshmem --check
```

The CUDA extension (`src/moe_a2a_bench/csrc/moe_kernels.cu`) is compiled on first use with the local CUDA toolkit.
NVSHMEM needs GPUs with peer access (NVLink or PCIe P2P) or an NVSHMEM-capable network.

### No GPU? Use free Kaggle GPUs

[`notebooks/kaggle_gpu_benchmark.ipynb`](notebooks/kaggle_gpu_benchmark.ipynb) runs everything on Kaggle's free 2× T4:
kernel correctness tests, NCCL torch vs CUDA kernels, the NVSHMEM attempt, plots, an optional vLLM expert-parallel
serving run, and a `results.zip` to download. Click the *Open in Kaggle* badge, enable GPU T4 ×2, then **Run All**.

### On a GPU node or a cluster

```bash
scripts/run_single_node.sh                          # every GPU on this node: all variants + topology + report
sbatch --nodes=2 --gpus-per-node=4 scripts/slurm_multinode.sbatch --tokens 256 1024 --skew 0 1.0
```

A `Makefile` wraps the common tasks: `make install lint test bench-cpu report`.

## First results: CPU smoke run

4 Gloo ranks on a 4-vCPU cloud VM, hidden 1024, 32 experts, top-4, fp32, 20 iterations
([full table](results/cpu_gloo_4rank/summary.md)).

| tokens/rank | skew 0 (imbalance 1.0) | skew 1.5 (imbalance 3.1) | slowdown |
|---:|---:|---:|---:|
| 256  | 13.7 ms  | 19.5 ms  | 1.43× |
| 1024 | 45.5 ms  | 74.0 ms  | 1.62× |
| 4096 | 225.9 ms | 333.1 ms | 1.47× |

![latency vs imbalance](results/cpu_gloo_4rank/latency_vs_imbalance.png)

Even on CPU, the exchange slows down roughly in proportion to how overloaded the busiest rank is. The
absolute numbers say nothing about GPU interconnects; they validate the pipeline. **GPU (NCCL)
results are next.**

## Roadmap

- [x] Dispatch/combine benchmark with correctness check, skewed routing, p50/p99 reporting
- [x] CPU (Gloo) baseline and analysis pipeline
- [x] Custom CUDA dispatch/combine kernels (vectorized gather, atomic-free deterministic combine)
- [x] GPU-initiated all-to-all via NVSHMEM symmetric memory
- [x] One-click GPU run on Kaggle, including vLLM expert-parallel serving
- [ ] Published single-node multi-GPU results (NCCL vs NVSHMEM, torch vs CUDA kernels)
- [ ] Multi-node results: inter-node vs intra-node traffic split
- [ ] Hierarchical dispatch (intra-node gather before inter-node send) as a comparison point
- [ ] Fuse the gather into the NVSHMEM put (kernel-initiated, per-token remote writes, DeepEP-style)
- [ ] End-to-end vLLM expert-parallel serving: [experiment plan](experiments/vllm_expert_parallel.md)

## Layout

```
src/moe_a2a_bench/routing.py   synthetic routing, expert sharding, imbalance
src/moe_a2a_bench/bench.py     torchrun entry point: dispatch/combine timing
src/moe_a2a_bench/kernels.py   permutation/combine: PyTorch reference + CUDA extension loader
src/moe_a2a_bench/csrc/        CUDA kernels (moe_kernels.cu)
src/moe_a2a_bench/comm.py      transports: all_to_all_single (NCCL/Gloo), NVSHMEM symmetric memory
src/moe_a2a_bench/analyze.py   pandas summary + matplotlib plots
tests/                         unit, kernel (GPU-only, auto-skipped on CPU) and 4-rank end-to-end tests
scripts/                       single-node GPU sweep, Slurm multi-node job
notebooks/                     Kaggle notebook: full GPU run on free hardware
experiments/                   plans for end-to-end experiments (vLLM)
results/                       raw CSVs, summaries and plots per run
```

## Contributing and citing

Results from other hardware are especially welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
If this benchmark is useful in your work, please cite it ([CITATION.cff](CITATION.cff)).

## License

[MIT](LICENSE)
