"""Communication backends for the dispatch/combine all-to-all.

collective: torch.distributed.all_to_all_single (NCCL on GPUs, Gloo on CPUs). Split sizes are
            exchanged first and copied to the host, so every step has a GPU->CPU synchronization.
nvshmem:    PyTorch symmetric memory with the NVSHMEM backend (torch.ops.symm_mem.all_to_all_vdev).
            Split sizes stay on the GPU and the exchange is driven from device code, with no host
            round-trip: the GPU-initiated style of communication used by DeepEP-like libraries.
            Needs GPUs with peer access (NVLink or P2P over PCIe) or an NVSHMEM-capable network.

Both own their buffers, allocated once per configuration so no allocation happens inside the timed loop.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class CollectiveComm:
    def __init__(self, send_rows: int, hidden: int, dtype: torch.dtype, device: torch.device, world: int):
        self.send = torch.empty(send_rows, hidden, dtype=dtype, device=device)
        self.recv = torch.empty(send_rows * world, hidden, dtype=dtype, device=device)
        self.back = torch.empty(send_rows, hidden, dtype=dtype, device=device)

    def dispatch(self, send_counts: torch.Tensor) -> torch.Tensor:
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)  # metadata exchange, as real MoE layers do
        self._send_split, self._recv_split = send_counts.tolist(), recv_counts.tolist()  # host sync
        recv = self.recv[: sum(self._recv_split)]
        dist.all_to_all_single(recv, self.send, self._recv_split, self._send_split)
        return recv

    def combine(self, y: torch.Tensor) -> torch.Tensor:
        dist.all_to_all_single(self.back, y, self._send_split, self._recv_split)
        return self.back


class NvshmemComm:
    def __init__(self, send_rows: int, hidden: int, dtype: torch.dtype, device: torch.device, world: int):
        import torch.distributed._symmetric_memory as symm_mem

        if not symm_mem.is_nvshmem_available():
            raise RuntimeError("NVSHMEM is not available in this PyTorch build or on this system")
        symm_mem.set_backend("NVSHMEM")
        self.group = dist.group.WORLD.group_name

        def buf(*shape, dt=dtype):
            t = symm_mem.empty(*shape, dtype=dt, device=device)
            symm_mem.rendezvous(t, group=self.group)
            return t

        self.send = buf(send_rows, hidden)
        self.recv = buf(send_rows * world, hidden)  # worst case: every rank sends everything here
        self.back = buf(send_rows, hidden)
        self.in_splits = buf(world, dt=torch.int64)
        self.out_splits_offsets = buf(2, world, dt=torch.int64)
        self.back_splits = buf(world, dt=torch.int64)
        self.back_splits_offsets = buf(2, world, dt=torch.int64)

    def dispatch(self, send_counts: torch.Tensor) -> torch.Tensor:
        self.in_splits.copy_(send_counts)
        torch.ops.symm_mem.all_to_all_vdev(
            self.send, self.recv, self.in_splits, self.out_splits_offsets, self.group
        )
        # Received rows are packed by source rank; their count stays on the GPU (no host sync).
        return self.recv

    def combine(self, y: torch.Tensor) -> torch.Tensor:
        self.back_splits.copy_(self.out_splits_offsets[0])
        torch.ops.symm_mem.all_to_all_vdev(
            y, self.back, self.back_splits, self.back_splits_offsets, self.group
        )
        return self.back


COMMS = {"collective": CollectiveComm, "nvshmem": NvshmemComm}
