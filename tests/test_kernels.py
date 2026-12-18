import pytest
import torch

from moe_a2a_bench.kernels import KERNELS, combine_torch, gather_torch, inverse_permutation
from moe_a2a_bench.routing import expert_to_rank, route_tokens


def _layout(tokens=32, experts=8, top_k=2, world=4, seed=0):
    ids, gates = route_tokens(tokens, experts, top_k, 1.0, torch.Generator().manual_seed(seed))
    order = torch.argsort(expert_to_rank(ids, experts, world).flatten(), stable=True)
    src_token = torch.arange(tokens).repeat_interleave(top_k)[order]
    return src_token, inverse_permutation(order), gates.flatten().contiguous(), top_k


def test_inverse_permutation():
    order = torch.tensor([2, 0, 3, 1])
    inv = inverse_permutation(order)
    assert torch.equal(order[inv], torch.arange(4))


def test_gather_then_combine_round_trips():
    src_token, inv, gate, k = _layout()
    x = torch.randn(32, 16)
    send = gather_torch(x, src_token, torch.empty(src_token.numel(), 16))
    assert torch.allclose(combine_torch(send, inv, gate, k), x, atol=1e-6)


def test_combine_matches_index_add_formulation():
    src_token, inv, gate, k = _layout()
    back = torch.randn(src_token.numel(), 16)
    ref = torch.zeros(32, 16).index_add_(0, src_token, back * gate[torch.argsort(inv)].unsqueeze(1))
    assert torch.allclose(combine_torch(back, inv, gate, k), ref, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden", [16, 4096, 1000])  # 1000 fp16 rows are not 16-byte multiples
def test_cuda_kernels_match_torch(dtype, hidden):
    src_token, inv, gate, k = (t.cuda() if isinstance(t, torch.Tensor) else t for t in _layout())
    x = torch.randn(32, hidden, device="cuda").to(dtype)
    g_cuda, c_cuda = KERNELS["cuda"]
    send = g_cuda(x, src_token, torch.empty(src_token.numel(), hidden, device="cuda", dtype=dtype))
    assert torch.equal(send, gather_torch(x, src_token, torch.empty_like(send)))
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(
        c_cuda(send, inv, gate, k), combine_torch(send, inv, gate, k), atol=tol, rtol=tol
    )
