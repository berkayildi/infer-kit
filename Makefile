.PHONY: setup test lint format serve train fetch-model lock docker-build docker-run up down cluster-up cluster-down images deploy ray-wait tf-check load-test perf-run perf-gate baseline clean

VENV := .venv
BIN := $(VENV)/bin
IMAGE ?= infer-kit:dev
RAY_IMAGE ?= infer-kit-ray:dev
MODEL := models/sidtd_resnet18
MODEL_TAG ?= model-sidtd-v1
MODEL_REPO ?= berkayildi/infer-kit
CLUSTER ?= infer-kit
KUBE_CONTEXT := kind-$(CLUSTER)
TF := deploy/terraform
# false skips KubeRay and the RayService, about 2.3 GiB less memory
RAY ?= true
# Shell checks and Terraform must read the same value
RAY_ENABLED := $(if $(filter true,$(RAY)),true,false)
# Content tag from layers and config; .Id changes on each build with the containerd image store
TAG_OF = docker image inspect --format '{{json .RootFS.Layers}} {{json .Config}}' $(1) | shasum -a 256 | cut -c1-12
# Must match server.port in the config
PORT ?= 8000
# Gate load: the baseline holds only for this load and the CI runner type
GATE_VUS ?= 4
GATE_DURATION ?= 60s
GATE_RUNS ?= 3
BASELINE ?= loadtest/baseline.json
PERF := build/perf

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
	gh release download $(MODEL_TAG) --repo $(MODEL_REPO) --pattern sidtd_resnet18.pt --dir build/fetch --clobber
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

# Full stack from a fresh clone: cluster, images, then everything in the cluster through Terraform
# The NodePort can lag the Ready condition by a few seconds, so up polls /health
up: deploy
	curl -sf -o /dev/null --retry 30 --retry-all-errors --retry-delay 2 localhost:8080/health
	if [ $(RAY_ENABLED) = true ]; then \
		curl -sf -o /dev/null --retry 30 --retry-all-errors --retry-delay 2 localhost:8081/health; fi

down: cluster-down

$(MODEL).pt:
	$(MAKE) fetch-model

# Idempotent; Terraform installs metrics-server and the rest
cluster-up:
	kind get clusters | grep -qx $(CLUSTER) \
		|| kind create cluster --name $(CLUSTER) --config deploy/kind/cluster.yaml
	@for port in 30080 30030 30081; do \
		docker port $(CLUSTER)-control-plane $$port >/dev/null 2>&1 \
		|| { echo "Cluster has no port $$port; run: make down up"; exit 1; }; \
	done

# The state holds only objects in the cluster, so it goes with the cluster
cluster-down:
	kind delete cluster --name $(CLUSTER)
	rm -f $(TF)/terraform.tfstate $(TF)/terraform.tfstate.backup

images: $(MODEL).pt
	python3 scripts/verify_model.py $(MODEL).json $(MODEL).pt
	docker build -t $(IMAGE) .
	if [ $(RAY_ENABLED) = true ]; then docker build -f Dockerfile.ray -t $(RAY_IMAGE) .; fi

# Tags each image by content, so only a changed image changes the manifests and rolls out
# A Ray rollout runs two Ray clusters (~2.3 GiB each) until the old one is deleted; wait between runs
# A cluster deployed without this state would make every create fail, so deploy stops first
deploy: cluster-up images
	set -e; \
	if [ ! -f $(TF)/terraform.tfstate ] \
		&& kubectl --context $(KUBE_CONTEXT) get namespace infer-kit >/dev/null 2>&1; then \
		echo "Cluster has objects but no Terraform state; run: make down up"; exit 1; \
	fi; \
	kubeconfig=$${KUBECONFIG:-$$HOME/.kube/config}; \
	api=infer-kit:$$($(call TAG_OF,$(IMAGE))); \
	docker tag $(IMAGE) $$api; \
	kind load docker-image $$api --name $(CLUSTER); \
	ray=$(RAY_IMAGE); \
	if [ $(RAY_ENABLED) = true ]; then \
		ray=infer-kit-ray:$$($(call TAG_OF,$(RAY_IMAGE))); \
		docker tag $(RAY_IMAGE) $$ray; \
		kind load docker-image $$ray --name $(CLUSTER); \
	fi; \
	terraform -chdir=$(TF) init -input=false; \
	terraform -chdir=$(TF) apply -input=false -auto-approve \
		-var kubeconfig=$${kubeconfig%%:*} -var kube_context=$(KUBE_CONTEXT) \
		-var image=$$api -var ray_image=$$ray -var ray_enabled=$(RAY_ENABLED); \
	scripts/prune-images.sh $(CLUSTER) $$api $$ray
	if [ $(RAY_ENABLED) = true ]; then $(MAKE) ray-wait; fi

# Helm does not wait for custom resources; Ready alone passes while the old Ray cluster still serves
# KubeRay can raise the generation itself on create, so the first wait is >= and not =
ray-wait:
	set -e; \
	gen=$$(kubectl --context $(KUBE_CONTEXT) -n infer-kit get rayservice/infer-kit-ray \
		-o jsonpath='{.metadata.generation}'); \
	for i in $$(seq 120); do \
		obs=$$(kubectl --context $(KUBE_CONTEXT) -n infer-kit get rayservice/infer-kit-ray \
			-o jsonpath='{.status.observedGeneration}'); \
		[ "$${obs:-0}" -ge "$$gen" ] && exit 0; sleep 5; \
	done; echo "RayService did not observe generation $$gen"; exit 1
	kubectl --context $(KUBE_CONTEXT) -n infer-kit wait rayservice/infer-kit-ray \
		--for=condition=UpgradeInProgress=false --timeout=600s
	kubectl --context $(KUBE_CONTEXT) -n infer-kit wait rayservice/infer-kit-ray \
		--for=condition=Ready --timeout=600s

load-test:
	k6 run loadtest/predict.js

# HPA scaling between runs changes throughput, so the gate pins 1 pod
# The restore value comes from hpa.yaml, so an interrupted run can not leave max 1 for good
# One short warm-up run, then GATE_RUNS runs; the gate takes the median
perf-run:
	rm -rf $(PERF) && mkdir -p $(PERF)
	set -e; k="kubectl --context $(KUBE_CONTEXT) -n infer-kit"; \
	max=$$(awk '/maxReplicas:/ {print $$2}' deploy/k8s/hpa.yaml); \
	restore="$$k patch hpa infer-kit -p '{\"spec\":{\"maxReplicas\":'$$max'}}' >/dev/null"; \
	trap "$$restore" EXIT; trap "$$restore; exit 130" INT TERM; \
	$$k patch hpa infer-kit -p '{"spec":{"maxReplicas":1}}' >/dev/null; \
	$$k wait deployment/infer-kit --for=jsonpath='{.status.replicas}'=1 --timeout=180s; \
	k6 run -q -e VUS=$(GATE_VUS) -e DURATION=15s loadtest/predict.js >/dev/null; \
	for i in $$(seq $(GATE_RUNS)); do \
		k6 run -q -e VUS=$(GATE_VUS) -e DURATION=$(GATE_DURATION) \
			--summary-export $(PERF)/run-$$i.json loadtest/predict.js; \
	done

GATE_ARGS = --baseline $(BASELINE) --vus $(GATE_VUS) --duration $(GATE_DURATION)

perf-gate: perf-run
	python3 scripts/perf_gate.py $(GATE_ARGS) \
		$(if $(GITHUB_STEP_SUMMARY),--markdown $(GITHUB_STEP_SUMMARY)) $(PERF)/run-*.json

# Run only on the CI runner type; numbers from another host make the gate wrong
baseline: perf-run
	python3 scripts/perf_gate.py $(GATE_ARGS) --write-baseline $(PERF)/run-*.json

tf-check:
	terraform -chdir=$(TF) fmt -check -recursive
	terraform -chdir=$(TF) init -input=false -backend=false
	terraform -chdir=$(TF) validate

clean:
	rm -rf $(VENV) dist/ build/ .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
