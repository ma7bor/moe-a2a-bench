# Experiment plan: vLLM expert-parallel serving

**Status: runnable.** Section 5 of [`notebooks/kaggle_gpu_benchmark.ipynb`](../notebooks/kaggle_gpu_benchmark.ipynb) automates it on 2 GPUs (OLMoE-1B-7B: 64 experts, top-8). Larger models need ≥ 4 GPUs.

Goal: connect the microbenchmark in this repo to end-to-end serving. How much of a MoE model's
per-token latency comes from the expert-parallel all-to-all, and how does it change with batch size?

## Setup

- A mid-size open MoE model that fits on one node (for example a Qwen MoE or DeepSeek-V2-Lite variant).
- vLLM with expert parallelism enabled:

```bash
vllm serve allenai/OLMoE-1B-7B-0924 --tensor-parallel-size 2 --enable-expert-parallel --dtype half
```

Flag names change between vLLM releases (including the all-to-all backend selector);
check `vllm serve --help` for the installed version and record it in the results.

## Measurements

1. **Serving latency:** time to first token (TTFT), inter-token latency (ITL) and throughput,
   collected with `vllm bench serve` (random dataset; vary request rate and output length).
2. **Communication share:** a PyTorch profiler trace of a decode step, measuring the fraction of
   time spent in all-to-all kernels compared with expert GEMMs.
3. **Microbenchmark comparison:** run `moe_a2a_bench.bench` on the same node with the model's hidden size,
   expert count and top-k, and compare predicted vs observed all-to-all time.

## Expected outcome

A short report in `results/vllm_ep/` with the three measurements above and a discussion of
when the all-to-all is the bottleneck (small decode batches) and when expert compute is.
