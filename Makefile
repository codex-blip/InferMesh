COMPOSE = docker compose -f deploy/docker-compose.yml
BENCH = docker compose -f deploy/docker-compose.bench.yml

.PHONY: dev mock test test-unit lint typecheck up down logs migrate seed dashboards \
	bench-up bench-down bench concurrency budget chaos blocking dataset answers labels train evaluate charts

dev:
	uv run uvicorn infermesh.main:app_factory --factory --reload --port 8080

mock:
	uv run uvicorn mockprovider.app:app --port 9090

test:
	uv run pytest

test-unit:
	uv run pytest tests/unit

lint:
	uv run ruff check . && uv run ruff format --check .

typecheck:
	uv run mypy src mockprovider tests loadgen bench router_training

up:
	$(COMPOSE) up -d --build

migrate:
	$(COMPOSE) run --rm migrate

seed:
	$(COMPOSE) exec gateway python -m infermesh.cli create-key --name demo --daily 1.00

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

dashboards:
	uv run python deploy/grafana/build_dashboards.py

# --- load and failure tests: a separate stack on port 8081, mock providers only ---

bench-up:
	$(BENCH) up -d --build --wait gateway mock-a mock-b

bench: # 1 vs 2 vs 4 workers at 1,000 streams
	$(BENCH) build
	bash bench/scripts/workers.sh

concurrency: # 50 to 2,000 streams against 4 workers
	MOCK_WORKERS=6 WORKERS=4 $(BENCH) up -d --build --wait gateway mock-a mock-b
	for n in 50 100 250 500 1000 2000; do $(BENCH) run --rm -T tools python -m loadgen.run \
		--admin-token bench-only --concurrency $$n --duration 25 --ramp 8 --warmup 11 --processes 6 \
		--label workers=4 --out bench/results/e2-concurrency.csv || exit 1; done

budget: # many more parallel requests than a budget can pay for
	$(BENCH) run --rm --build -T tools python -m bench.scripts.budget

chaos: # break a provider during a load test; S="outage slow" picks scenarios
	MOCK_WORKERS=1 WORKERS=2 $(BENCH) up -d --build --wait gateway mock-a mock-b
	$(BENCH) run --rm --build -T tools python -m bench.scripts.chaos $(S)

blocking: # gateway in asyncio debug mode; run some load against it, stop with Ctrl+C
	$(BENCH) stop gateway
	$(BENCH) run --rm --use-aliases -e WEB_CONCURRENCY=1 -v "$(CURDIR)/bench:/app/bench:ro" \
		gateway python bench/scripts/blocking_calls.py

bench-down:
	$(BENCH) --profile tools down

# --- learned router (Week 4) ---

dataset: # bench/datasets/prompts.jsonl; rebuilding it invalidates all labels
	uv run python -m bench.datasets.build

answers: # ask all three models every question (INFERMESH_KEY must be set); run again to continue
	uv run python -m router_training.collect

labels: # router_training/data/labels.jsonl from the collected answers
	uv run python -m router_training.labels

train: # src/infermesh/router/weights.json
	uv run python -m router_training.train

evaluate: # the test questions. Only once, when the training is final
	uv run python -m router_training.evaluate

charts: # docs/images, from bench/results
	uv run python -m bench.scripts.charts
