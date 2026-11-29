.PHONY: setup test lint format serve train fetch-model lock docker-build docker-run clean

VENV := .venv
BIN := $(VENV)/bin
IMAGE ?= infer-kit:dev
MODEL := models/sidtd_resnet18
MODEL_TAG ?= model-sidtd-v1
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

# Writes to build/; copy both files to models/ only to publish a new release
train:
	$(BIN)/python scripts/train_sidtd.py --out build/sidtd_resnet18

# Downloads to build/fetch and moves the weights into models/ only after the sha256 check
fetch-model:
	mkdir -p build/fetch
	gh release download $(MODEL_TAG) --pattern sidtd_resnet18.pt --dir build/fetch --clobber
	python3 scripts/verify_model.py $(MODEL).json build/fetch/sidtd_resnet18.pt
	mv build/fetch/sidtd_resnet18.pt $(MODEL).pt

# Pins image deps; strips +cpu so the same pins work on amd64 and arm64
lock:
	uv pip compile pyproject.toml -o requirements.lock --python-version 3.12 \
		--python-platform x86_64-manylinux_2_28 --torch-backend cpu --no-header
	sed -i.bak 's/+cpu$$//' requirements.lock && rm requirements.lock.bak

docker-build:
	python3 scripts/verify_model.py $(MODEL).json $(MODEL).pt
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):$(PORT) $(IMAGE)

clean:
	rm -rf $(VENV) dist/ build/ .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
