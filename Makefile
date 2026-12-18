.PHONY: install lint format test bench-cpu report

install:
	pip install -e '.[dev]'

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest -q

bench-cpu:
	torchrun --nproc-per-node 4 -m moe_a2a_bench.bench --hidden 1024 --experts 32 --top-k 4 \
	    --tokens 256 1024 4096 --skew 0 0.5 1.0 1.5 --iters 20 --check --out results/cpu_gloo_4rank.csv

report:
	python -m moe_a2a_bench.analyze results/cpu_gloo_4rank.csv --out results/cpu_gloo_4rank
