# moe-a2a-bench

[![ci](https://github.com/ma7bor/moe-a2a-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ma7bor/moe-a2a-bench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A small, reproducible benchmark of the **all-to-all communication behind expert-parallel
Mixture-of-Experts (MoE) inference**. It measures how dispatch/combine latency changes with batch
size and with how unevenly a router spreads tokens across experts.

## Why

In expert-parallel inference, every MoE layer sends each token to the GPUs that host its top-k experts,
then gathers the results back. That traffic is many-to-many and its shape changes every step with the
router's decisions. At small decode batches it often dominates layer latency. This repo isolates that
exchange so it can be measured on its own, across backends (NCCL on GPUs, Gloo on CPUs), sizes and
routing distributions.

## What one iteration does

```
dispatch   route tokens → sort (token, expert) pairs by owning rank → exchange split sizes
           → permute tokens → all_to_all_single
combine    all_to_all_single back → scale by gate weights → index_add into token order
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

### On a GPU node or a cluster

```bash
scripts/run_single_node.sh                          # every GPU on this node: full sweep + topology + report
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
- [ ] Single-node multi-GPU NCCL results (NVLink/PCIe)
- [ ] Multi-node results: inter-node vs intra-node traffic split
- [ ] Hierarchical dispatch (intra-node gather before inter-node send) as a comparison point
- [ ] Compare with GPU-initiated libraries (NVSHMEM/DeepEP-style kernels)
- [ ] End-to-end vLLM expert-parallel serving: [experiment plan](experiments/vllm_expert_parallel.md)

## Layout

```
src/moe_a2a_bench/routing.py   synthetic routing, expert sharding, imbalance
src/moe_a2a_bench/bench.py     torchrun entry point: dispatch/combine timing
src/moe_a2a_bench/analyze.py   pandas summary + matplotlib plots
tests/                         unit tests + 4-rank Gloo end-to-end round-trip test
scripts/                       single-node GPU sweep, Slurm multi-node job
experiments/                   plans for end-to-end experiments (vLLM)
results/                       raw CSVs, summaries and plots per run
```

## Contributing and citing

Results from other hardware are especially welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
If this benchmark is useful in your work, please cite it ([CITATION.cff](CITATION.cff)).

## License

[MIT](LICENSE)
