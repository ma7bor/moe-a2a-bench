import pytest
import torch

from moe_a2a_bench.routing import expert_probs, expert_to_rank, imbalance, route_tokens, send_counts


def test_uniform_and_skewed_probs():
    assert torch.allclose(expert_probs(8, 0.0), torch.full((8,), 1 / 8))
    p = expert_probs(8, 1.5)
    assert torch.isclose(p.sum(), torch.tensor(1.0))
    assert torch.all(p[:-1] > p[1:])  # most popular expert first


def test_route_tokens_shapes_and_distinct_experts():
    gen = torch.Generator().manual_seed(0)
    ids, gates = route_tokens(256, 16, 4, skew=1.0, generator=gen)
    assert ids.shape == gates.shape == (256, 4)
    assert all(len(set(row.tolist())) == 4 for row in ids)
    assert torch.allclose(gates.sum(-1), torch.ones(256))


def test_route_tokens_rejects_bad_top_k():
    with pytest.raises(ValueError):
        route_tokens(4, 8, 9)


def test_expert_to_rank_and_counts():
    ids = torch.tensor([[0, 7], [3, 4]])
    ranks = expert_to_rank(ids, num_experts=8, world_size=2)
    assert ranks.tolist() == [[0, 1], [0, 1]]
    assert send_counts(ranks, 2).tolist() == [2, 2]
    with pytest.raises(ValueError):
        expert_to_rank(ids, num_experts=8, world_size=3)


def test_skew_increases_imbalance():
    gen = torch.Generator().manual_seed(0)
    flat = imbalance(send_counts(expert_to_rank(route_tokens(4096, 64, 8, 0.0, gen)[0], 64, 8), 8))
    skewed = imbalance(send_counts(expert_to_rank(route_tokens(4096, 64, 8, 1.5, gen)[0], 64, 8), 8))
    assert flat < 1.1 < skewed
