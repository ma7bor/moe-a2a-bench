# Contributing

Issues and pull requests are welcome, especially **results from hardware not covered yet**
(other GPUs, interconnects, multi-node fabrics).

## Development

```bash
make install   # editable install with pytest and ruff
make lint      # ruff check + format check
make test      # unit tests + 4-rank Gloo end-to-end test (CPU only, ~5 s)
```

## Submitting results

1. Run with `--check` so every configuration is verified for correctness.
2. Commit the raw CSV and the `analyze` output under `results/<backend>_<hardware>_<ranks>rank/`.
3. In the PR, state the hardware, interconnect (`nvidia-smi topo -m` output), driver, CUDA, NCCL and PyTorch versions.
