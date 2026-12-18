.PHONY: install lint format test demo bench-cpu report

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

demo:
	OMP_NUM_THREADS=1 torchrun --nproc-per-node 4 -m moe_a2a_bench.bench --hidden 1024 --experts 32 --top-k 4 \
	    --tokens 256 1024 --skew 0 1.5 --iters 10 --check --out results/demo/demo.csv
	python -m moe_a2a_bench.analyze results/demo/demo.csv --out results/demo

bench-cpu:
	torchrun --nproc-per-node 4 -m moe_a2a_bench.bench --hidden 1024 --experts 32 --top-k 4 \
	    --tokens 256 1024 4096 --skew 0 0.5 1.0 1.5 --iters 20 --check --out results/cpu_gloo_4rank.csv

report:
	python -m moe_a2a_bench.analyze results/cpu_gloo_4rank.csv --out results/cpu_gloo_4rank
