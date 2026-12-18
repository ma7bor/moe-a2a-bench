"""End-to-end check on CPU: 4 Gloo ranks, dispatch + combine must reproduce the input."""

import socket

import torch.multiprocessing as mp

from moe_a2a_bench import bench


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world: int, port: int, out: str) -> None:
    import os

    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(world),
        CUDA_VISIBLE_DEVICES="",
    )
    bench.main(
        [
            "--tokens",
            "64",
            "--hidden",
            "32",
            "--experts",
            "8",
            "--top-k",
            "2",
            "--skew",
            "0",
            "1.5",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--check",
            "--out",
            out,
        ]
    )


def test_round_trip_on_gloo(tmp_path):
    out = tmp_path / "run.csv"
    mp.spawn(_worker, args=(4, _free_port(), str(out)), nprocs=4, join=True)
    lines = out.read_text().splitlines()
    assert len(lines) == 3  # header + one row per skew
    assert "gloo" in lines[1]
