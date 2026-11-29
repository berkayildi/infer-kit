.PHONY: setup test lint format serve lock docker-build docker-run clean

VENV := .venv
BIN := $(VENV)/bin
IMAGE ?= infer-kit:dev
# Must match server.port in the config
PORT ?= 8000

setup:
	uv venv -p 3.12 --python-preference only-managed $(VENV)
	uv pip install -p $(VENV) -e ".[dev]"

test:
	$(BIN)/pytest -v

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

serve:
	$(BIN)/infer-kit --config configs/model.yaml

# Pins image deps; strips +cpu so the same pins work on amd64 and arm64
lock:
	uv pip compile pyproject.toml -o requirements.lock --python-version 3.12 \
		--python-platform x86_64-manylinux_2_28 --torch-backend cpu --no-header
	sed -i.bak 's/+cpu$$//' requirements.lock && rm requirements.lock.bak

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):$(PORT) $(IMAGE)

clean:
	rm -rf $(VENV) dist/ build/ .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
