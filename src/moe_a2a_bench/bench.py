"""Benchmark expert-parallel MoE dispatch/combine (all-to-all) with torch.distributed.

Launch with torchrun, one process per GPU (NCCL) or per CPU worker (Gloo):

    torchrun --nproc-per-node 8 -m moe_a2a_bench.bench --tokens 256 1024 4096 --skew 0 1.0

Each iteration performs what an expert-parallel MoE layer does around the expert MLPs:
  dispatch: sort (token, expert) pairs by owning rank, exchange split sizes, all-to-all tokens
  combine:  all-to-all results back, weight by gate value, scatter-add into token order
Experts are the identity, so combine(dispatch(x)) must reproduce x; --check verifies it.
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


@dataclass
class Result(Config):
    backend: str
    device: str
    world_size: int
    imbalance: float
    bytes_total: int
    dispatch_us_p50: float
    dispatch_us_p99: float
    combine_us_p50: float
    combine_us_p99: float
    max_abs_err: float


class MoEAllToAll:
    """Dispatch/combine for one rank with a fixed routing decision."""

    def __init__(self, cfg: Config, rank: int, world: int, device: torch.device, seed: int):
        gen = torch.Generator().manual_seed(seed + rank)
        expert_ids, gates = route_tokens(cfg.tokens, cfg.experts, cfg.top_k, cfg.skew, gen)
        dest = expert_to_rank(expert_ids, cfg.experts, world).flatten()
        self.order = torch.argsort(dest, stable=True).to(device)
        token_of_pair = torch.arange(cfg.tokens).repeat_interleave(cfg.top_k).to(device)
        self.src_token = token_of_pair[self.order]
        self.gate = gates.flatten().to(device)[self.order].unsqueeze(1)
        self.dest = dest.to(device)
        self.world = world

    def dispatch(self, x: torch.Tensor):
        send_counts = torch.bincount(self.dest, minlength=self.world)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)  # metadata exchange, as real MoE layers do
        send_split, recv_split = send_counts.tolist(), recv_counts.tolist()
        send_buf = x.index_select(0, self.src_token)
        recv_buf = x.new_empty(sum(recv_split), x.shape[1])
        dist.all_to_all_single(recv_buf, send_buf, recv_split, send_split)
        return recv_buf, send_split, recv_split

    def combine(self, y: torch.Tensor, send_split, recv_split, num_tokens: int) -> torch.Tensor:
        back = y.new_empty(sum(send_split), y.shape[1])
        dist.all_to_all_single(back, y, send_split, recv_split)
        out = y.new_zeros(num_tokens, y.shape[1])
        return out.index_add_(0, self.src_token, back * self.gate.to(back.dtype))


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
        y, send_split, recv_split = moe.dispatch(x)
        _sync(device)
        t1 = time.perf_counter()
        out = moe.combine(y, send_split, recv_split, cfg.tokens)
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
    dtype = args.dtype if args.dtype != "auto" else ("bf16" if device.type == "cuda" else "fp32")
    results = []
    try:
        for tokens in args.tokens:
            for skew in args.skew:
                cfg = Config(tokens, args.hidden, args.experts, args.top_k, skew, dtype)
                res = run_config(cfg, args.warmup, args.iters, args.seed, device)
                tol = 1e-4 if dtype == "fp32" else 5e-2
                if args.check and res.max_abs_err > tol:
                    raise RuntimeError(f"round-trip error {res.max_abs_err:.3g} > {tol} for {cfg}")
                results.append(res)
                if dist.get_rank() == 0:
                    gbps = res.bytes_total / (res.dispatch_us_p50 * 1e3)
                    print(
                        f"tokens={tokens:6d} skew={skew:4.2f} imbalance={res.imbalance:5.2f} "
                        f"dispatch p50={res.dispatch_us_p50:9.1f}us p99={res.dispatch_us_p99:9.1f}us "
                        f"combine p50={res.combine_us_p50:9.1f}us  ~{gbps:6.2f} GB/s",
                        flush=True,
                    )
        if dist.get_rank() == 0:
            write_csv(results, args.out)
    finally:
        dist.destroy_process_group()
    return results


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
