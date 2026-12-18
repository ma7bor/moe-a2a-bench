"""Synthetic token-to-expert routing for Mixture-of-Experts communication studies."""

from __future__ import annotations

import torch


def expert_probs(num_experts: int, skew: float) -> torch.Tensor:
    """Popularity of each expert: uniform at skew=0, Zipf-like (p_i ~ 1/(i+1)^skew) above."""
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
    weights = ranks.pow(-skew)
    return (weights / weights.sum()).float()


def route_tokens(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    skew: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick top_k distinct experts per token and their gate weights (each row sums to 1).

    Returns (expert_ids [num_tokens, top_k] int64, gate_weights [num_tokens, top_k] float32).
    """
    if not 1 <= top_k <= num_experts:
        raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
    probs = expert_probs(num_experts, skew).expand(num_tokens, -1)
    expert_ids = torch.multinomial(probs, top_k, replacement=False, generator=generator)
    logits = torch.rand(num_tokens, top_k, generator=generator)
    return expert_ids, torch.softmax(logits, dim=-1)


def expert_to_rank(expert_ids: torch.Tensor, num_experts: int, world_size: int) -> torch.Tensor:
    """Experts are sharded contiguously: rank r owns experts [r*E/W, (r+1)*E/W)."""
    if num_experts % world_size:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by world_size ({world_size})")
    return expert_ids // (num_experts // world_size)


def send_counts(dest_ranks: torch.Tensor, world_size: int) -> torch.Tensor:
    """Number of (token, expert) pairs this rank sends to every other rank."""
    return torch.bincount(dest_ranks.flatten(), minlength=world_size)


def imbalance(counts: torch.Tensor) -> float:
    """Load imbalance factor max/mean (1.0 = perfectly balanced)."""
    counts = counts.float()
    return float(counts.max() / counts.mean()) if counts.sum() > 0 else 1.0
