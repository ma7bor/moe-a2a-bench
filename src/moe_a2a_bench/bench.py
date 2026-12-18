"""Benchmark expert-parallel MoE dispatch/combine (all-to-all) with torch.distributed.

Launch with torchrun, one process per GPU (NCCL) or per CPU worker (Gloo):

    torchrun --nproc-per-node 8 -m moe_a2a_bench.bench --tokens 256 1024 4096 --skew 0 1.0

Each iteration performs what an expert-parallel MoE layer does around the expert MLPs:
  dispatch: count pairs per destination rank, permute tokens into rank order, all-to-all
  combine:  all-to-all results back, gate-weighted sum of each token's top-k results
Experts are the identity, so combine(dispatch(x)) must reproduce x; --check verifies it.

--kernels torch|cuda      permutation/combine in PyTorch ops or custom CUDA kernels (csrc/)
--comm collective|nvshmem all_to_all_single (NCCL/Gloo) or GPU-initiated NVSHMEM all-to-all
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.distributed as dist

from moe_a2a_bench.comm import COMMS
from moe_a2a_bench.kernels import KERNELS, inverse_permutation
from moe_a2a_bench.routing import expert_to_rank, imbalance, route_tokens

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


@dataclass
class Config:
    tokens: int
    hidden: int
    experts: int
    top_k: int
    skew: float
    dtype: str
    kernels: str = "torch"
    comm: str = "collective"


@dataclass
class Result(Config):
    backend: str = ""
    device: str = ""
    world_size: int = 0
    imbalance: float = 0.0
    bytes_total: int = 0
    dispatch_us_p50: float = 0.0
    dispatch_us_p99: float = 0.0
    combine_us_p50: float = 0.0
    combine_us_p99: float = 0.0
    max_abs_err: float = 0.0


class MoEAllToAll:
    """Dispatch/combine for one rank with a fixed routing decision."""

    def __init__(self, cfg: Config, rank: int, world: int, device: torch.device, seed: int):
        gen = torch.Generator().manual_seed(seed + rank)
        expert_ids, gates = route_tokens(cfg.tokens, cfg.experts, cfg.top_k, cfg.skew, gen)
        dest = expert_to_rank(expert_ids, cfg.experts, world).flatten()
        order = torch.argsort(dest, stable=True)
        token_of_pair = torch.arange(cfg.tokens).repeat_interleave(cfg.top_k)
        self.src_token = token_of_pair[order].to(device)  # send-buffer row i holds this token
        self.inv = inverse_permutation(order).to(device)  # pair p sits at send-buffer row inv[p]
        self.gate = gates.flatten().contiguous().to(device)
        self.dest = dest.to(device)
        self.world, self.top_k = world, cfg.top_k
        self.gather, self.combine_fn = KERNELS[cfg.kernels]
        self.comm = COMMS[cfg.comm](cfg.tokens * cfg.top_k, cfg.hidden, DTYPES[cfg.dtype], device, world)

    def dispatch(self, x: torch.Tensor) -> torch.Tensor:
        send_counts = torch.bincount(self.dest, minlength=self.world)
        self.gather(x, self.src_token, self.comm.send)
        return self.comm.dispatch(send_counts)

    def combine(self, y: torch.Tensor) -> torch.Tensor:
        return self.combine_fn(self.comm.combine(y), self.inv, self.gate, self.top_k)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _percentile(t: torch.Tensor, q: float) -> float:
    return float(torch.quantile(t.double(), q))


def run_config(cfg: Config, warmup: int, iters: int, seed: int, device: torch.device) -> Result:
    rank, world = dist.get_rank(), dist.get_world_size()
    moe = MoEAllToAll(cfg, rank, world, device, seed)
    x = torch.randn(cfg.tokens, cfg.hidden, generator=torch.Generator().manual_seed(seed + rank))
    x = x.to(device=device, dtype=DTYPES[cfg.dtype])

    times = torch.zeros(iters, 2, dtype=torch.float64)
    for i in range(warmup + iters):
        dist.barrier()
        _sync(device)
        t0 = time.perf_counter()
        y = moe.dispatch(x)
        _sync(device)
        t1 = time.perf_counter()
        out = moe.combine(y)
        _sync(device)
        t2 = time.perf_counter()
        if i >= warmup:
            times[i - warmup] = torch.tensor([t1 - t0, t2 - t1])

    # A collective finishes when its slowest rank does: keep the per-iteration max over ranks.
    times = times.to(device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    times = times.cpu() * 1e6

    recv_per_rank = torch.bincount(moe.dest, minlength=world).to(torch.float64)
    dist.all_reduce(recv_per_rank)
    elem = torch.tensor([], dtype=DTYPES[cfg.dtype]).element_size()
    bytes_total = int(recv_per_rank.sum()) * cfg.hidden * elem

    err = (out.float() - x.float()).abs().max().reshape(1).to(torch.float64)
    dist.all_reduce(err, op=dist.ReduceOp.MAX)

    return Result(
        **asdict(cfg),
        backend=dist.get_backend(),
        device=device.type,
        world_size=world,
        imbalance=imbalance(recv_per_rank.cpu()),
        bytes_total=bytes_total,
        dispatch_us_p50=_percentile(times[:, 0], 0.5),
        dispatch_us_p99=_percentile(times[:, 0], 0.99),
        combine_us_p50=_percentile(times[:, 1], 0.5),
        combine_us_p99=_percentile(times[:, 1], 0.99),
        max_abs_err=float(err),
    )


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, nargs="+", default=[128, 512, 2048], help="tokens per rank")
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--skew", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5], help="Zipf exponent")
    p.add_argument(
        "--dtype", choices=[*DTYPES, "auto"], default="auto", help="auto: bf16 on GPU, fp32 on CPU"
    )
    p.add_argument("--kernels", choices=list(KERNELS), nargs="+", default=["torch"])
    p.add_argument("--comm", choices=list(COMMS), nargs="+", default=["collective"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/run.csv"))
    p.add_argument("--check", action="store_true", help="fail if combine(dispatch(x)) != x")
    return p.parse_args(argv)


def init_distributed() -> torch.device:
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        return torch.device("cuda", local_rank)
    dist.init_process_group("gloo")
    return torch.device("cpu")


def main(argv=None) -> list[Result]:
    args = parse_args(argv)
    device = init_distributed()
    if device.type != "cuda" and (args.kernels != ["torch"] or args.comm != ["collective"]):
        raise SystemExit("--kernels cuda and --comm nvshmem need CUDA GPUs")
    dtype = args.dtype if args.dtype != "auto" else ("bf16" if device.type == "cuda" else "fp32")
    results = []
    try:
        for comm in args.comm:
            for kernels in args.kernels:
                for tokens in args.tokens:
                    for skew in args.skew:
                        cfg = Config(
                            tokens, args.hidden, args.experts, args.top_k, skew, dtype, kernels, comm
                        )
                        res = run_config(cfg, args.warmup, args.iters, args.seed, device)
                        tol = 1e-4 if dtype == "fp32" else 5e-2
                        if args.check and res.max_abs_err > tol:
                            raise RuntimeError(f"round-trip error {res.max_abs_err:.3g} > {tol} for {cfg}")
                        results.append(res)
                        if dist.get_rank() == 0:
                            print(_line(res), flush=True)
        if dist.get_rank() == 0:
            write_csv(results, args.out)
    finally:
        dist.destroy_process_group()
    return results


def _line(r: Result) -> str:
    gbps = r.bytes_total / (r.dispatch_us_p50 * 1e3)
    impl = f"[{r.kernels}/{r.comm}] " if (r.kernels, r.comm) != ("torch", "collective") else ""
    return (
        f"{impl}tokens={r.tokens:6d} skew={r.skew:4.2f} imbalance={r.imbalance:5.2f} "
        f"dispatch p50={r.dispatch_us_p50:9.1f}us p99={r.dispatch_us_p99:9.1f}us "
        f"combine p50={r.combine_us_p50:9.1f}us  ~{gbps:6.2f} GB/s"
    )


def write_csv(results: list[Result], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(r) for r in results]
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
