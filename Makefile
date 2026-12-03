.PHONY: setup test lint format serve train fetch-model lock docker-build docker-run cluster-up cluster-down k8s-deploy monitoring-up ray-up ray-deploy load-test clean

VENV := .venv
BIN := $(VENV)/bin
IMAGE ?= infer-kit:dev
RAY_IMAGE ?= infer-kit-ray:dev
MODEL := models/sidtd_resnet18
MODEL_TAG ?= model-sidtd-v1
CLUSTER ?= infer-kit
KUBE_CONTEXT := kind-$(CLUSTER)
METRICS_SERVER_CHART := 3.14.0
KPS_CHART := 94.2.2
KUBERAY_CHART := 1.8.0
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

# kind has no metrics API; the HPA needs metrics-server
cluster-up:
	kind create cluster --name $(CLUSTER) --config deploy/kind/cluster.yaml
	helm repo add metrics-server https://kubernetes-sigs.github.io/metrics-server/ --force-update
	helm upgrade --install metrics-server metrics-server/metrics-server --version $(METRICS_SERVER_CHART) \
		--kube-context $(KUBE_CONTEXT) --namespace kube-system \
		--set 'args={--kubelet-insecure-tls}' --wait

cluster-down:
	kind delete cluster --name $(CLUSTER)

# Pinned to the kind context, so a deploy never reaches another cluster
k8s-deploy: docker-build
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	kubectl --context $(KUBE_CONTEXT) kustomize deploy/k8s \
		| sed 's|image: infer-kit:dev|image: $(IMAGE)|' \
		| kubectl --context $(KUBE_CONTEXT) apply -f -
	kubectl --context $(KUBE_CONTEXT) -n infer-kit rollout restart deployment/infer-kit
	kubectl --context $(KUBE_CONTEXT) -n infer-kit rollout status deployment/infer-kit --timeout=180s

# Prometheus, Grafana (localhost:3000, admin / infer-kit), node exporter and the infer-kit dashboard
monitoring-up:
	@docker port $(CLUSTER)-control-plane 30030 >/dev/null 2>&1 \
		|| { echo "Cluster has no Grafana port; run: make cluster-down cluster-up"; exit 1; }
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
	helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --version $(KPS_CHART) \
		--kube-context $(KUBE_CONTEXT) --namespace monitoring --create-namespace \
		-f deploy/monitoring/values.yaml --wait --timeout 10m
	kubectl --context $(KUBE_CONTEXT) create namespace infer-kit --dry-run=client -o yaml \
		| kubectl --context $(KUBE_CONTEXT) apply -f -
	kubectl --context $(KUBE_CONTEXT) apply -k deploy/monitoring

# KubeRay operator; it owns the RayService CRD
ray-up:
	helm repo add kuberay https://ray-project.github.io/kuberay-helm/ --force-update
	helm upgrade --install kuberay-operator kuberay/kuberay-operator --version $(KUBERAY_CHART) \
		--kube-context $(KUBE_CONTEXT) --namespace kuberay --create-namespace --wait

# Ray Serve on localhost:8081; the plain Deployment stays on localhost:8080
# Tags the image by its ID, so each new build changes the RayService and KubeRay rolls it out
# A rollout runs two Ray clusters (~2.3 GiB each) until the old one is deleted; wait between runs
ray-deploy:
	@docker port $(CLUSTER)-control-plane 30081 >/dev/null 2>&1 \
		|| { echo "Cluster has no Ray Serve port; run: make cluster-down cluster-up"; exit 1; }
	python3 scripts/verify_model.py $(MODEL).json $(MODEL).pt
	docker build -f Dockerfile.ray -t $(RAY_IMAGE) .
	kubectl --context $(KUBE_CONTEXT) create namespace infer-kit --dry-run=client -o yaml \
		| kubectl --context $(KUBE_CONTEXT) apply -f -
	# One shell, so the tag comes from the image just built
	set -e; \
	tag=infer-kit-ray:$$(docker inspect --format '{{.Id}}' $(RAY_IMAGE) | cut -c8-19); \
	docker tag $(RAY_IMAGE) $$tag; \
	kind load docker-image $$tag --name $(CLUSTER); \
	sed "s|image: infer-kit-ray:dev|image: $$tag|" deploy/ray/rayservice.yaml \
		| kubectl --context $(KUBE_CONTEXT) apply -f -; \
	gen=$$(kubectl --context $(KUBE_CONTEXT) -n infer-kit get rayservice/infer-kit-ray \
		-o jsonpath='{.metadata.generation}'); \
	kubectl --context $(KUBE_CONTEXT) -n infer-kit wait rayservice/infer-kit-ray \
		--for=jsonpath='{.status.observedGeneration}'=$$gen --timeout=60s
	# Ready alone passes while the old cluster still serves, so wait for the upgrade too
	kubectl --context $(KUBE_CONTEXT) -n infer-kit wait rayservice/infer-kit-ray \
		--for=condition=UpgradeInProgress=false --timeout=600s
	kubectl --context $(KUBE_CONTEXT) -n infer-kit wait rayservice/infer-kit-ray \
		--for=condition=Ready --timeout=600s

load-test:
	k6 run loadtest/predict.js

clean:
	rm -rf $(VENV) dist/ build/ .pytest_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
