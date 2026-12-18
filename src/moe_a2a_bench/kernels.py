"""Token permutation (dispatch) and gate-weighted combine: PyTorch reference and custom CUDA kernels.

Both implementations share one contract, so the benchmark can swap them with --kernels:
    gather(x, idx, out)          -> out[i] = x[idx[i]]
    combine(back, inv, gate, k)  -> out[t] = sum_j gate[t*k + j] * back[inv[t*k + j]]
where `inv[p]` is the row of (token, expert) pair p in the rank-sorted send buffer.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import torch


def gather_torch(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return torch.index_select(x, 0, idx, out=out[: idx.numel()])


def combine_torch(back: torch.Tensor, inv: torch.Tensor, gate: torch.Tensor, top_k: int) -> torch.Tensor:
    tokens = inv.numel() // top_k
    picked = back.index_select(0, inv).view(tokens, top_k, -1).float()
    return (picked * gate.view(tokens, top_k, 1)).sum(1).to(back.dtype)


@cache
def _cuda_ext():
    from torch.utils.cpp_extension import load

    src = Path(__file__).with_name("csrc") / "moe_kernels.cu"
    return load(name="moe_a2a_kernels", sources=[str(src)], extra_cuda_cflags=["-O3"], verbose=False)


def gather_cuda(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return _cuda_ext().gather_rows(x, idx, out)[: idx.numel()]


def combine_cuda(back: torch.Tensor, inv: torch.Tensor, gate: torch.Tensor, top_k: int) -> torch.Tensor:
    return _cuda_ext().combine(back.contiguous(), inv, gate, top_k)


KERNELS = {"torch": (gather_torch, combine_torch), "cuda": (gather_cuda, combine_cuda)}


def inverse_permutation(order: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    return inv
