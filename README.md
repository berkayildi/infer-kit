# infer-kit

infer-kit is a reference platform that serves a forged ID detection model on Kubernetes. The model labels an ID document image as `genuine` or `forged`.

All components run on a local kind cluster. There is no cloud dependency.

- One command starts the full stack: the cluster, two paths that serve the model, Prometheus and Grafana.
- Each pull request runs a k6 load test and fails when latency or throughput gets worse.
- Benchmark results go to a web page: [berkayildi.github.io/infer-kit](https://berkayildi.github.io/infer-kit/).

![Grafana dashboard under load](docs/img/grafana.png)

`make load-test`: 8 virtual users for 3 minutes. The HPA scales from 1 to 3 pods. Result: 18.7 req/s, p95 911 ms, 0 errors in 3369 requests.

## Architecture

```mermaid
flowchart LR
    client["Client / k6"]

    subgraph kind["kind cluster (one node)"]
        subgraph app["namespace infer-kit"]
            svc["Service<br/>NodePort 30080"]
            api["Deployment<br/>FastAPI + ResNet18<br/>1-3 pods"]
            hpa["HPA<br/>CPU 60%"]
            ray["RayService<br/>Ray Serve, same app<br/>NodePort 30081"]
        end
        subgraph mon["namespace monitoring"]
            prom["Prometheus"]
            graf["Grafana<br/>NodePort 30030"]
            ne["node exporter"]
        end
        ms["metrics-server"]
        op["KubeRay operator"]
    end

    tf["Terraform<br/>helm + kubernetes providers"]

    client -->|":8080 /predict"| svc --> api
    client -->|":8081 /predict"| ray
    hpa -->|scale| api
    ms -->|CPU| hpa
    op -->|manage| ray
    prom -->|"scrape /metrics"| api
    prom -->|scrape| ne
    graf -->|query| prom
    tf -->|install| app
    tf -->|install| mon
```

| Part | What it does |
| ---- | ------------ |
| `src/infer_kit/` | FastAPI app with `/predict`, `/health` and `/metrics`. The Ray Serve replica runs the same app. |
| `deploy/k8s/` | Deployment, Service and HPA for the plain path. |
| `deploy/ray/` | RayService for the Ray Serve path. |
| `deploy/monitoring/` | Helm values, ServiceMonitor and the Grafana dashboard. |
| `deploy/terraform/` | Installs all objects in the cluster. `make up` calls it. |
| `.github/workflows/ci.yml` | Lint, tests, kind end-to-end test, performance gate and GHCR push. |
| `scripts/bench.py` | Benchmark matrix. `scripts/bench_page.py` writes `site/index.html`. |

## Quickstart

The quickstart takes about 10 minutes on a new machine. Most of the time is the image download and build.

### Requirements

- macOS or Linux, with 4 or more CPUs.
- Docker with 8 GiB of memory. Use `RAY=false` with 6 GiB.
- `kind`, `kubectl`, `terraform` 1.9 or later, `python3` and `curl`.
- `k6` for the load test. `uv` for the local tests.

On macOS:

```sh
brew install kind kubectl k6 uv hashicorp/tap/terraform
```

### Start the stack

1. Clone the repository.

   ```sh
   git clone https://github.com/berkayildi/infer-kit.git
   cd infer-kit
   ```

2. Start the stack. This downloads the model, creates the cluster, builds both images and runs Terraform.

   ```sh
   make up
   ```

   To start only the plain path, use `make up RAY=false`. This needs about 2.3 GiB less memory.

3. Send a forged sample to the plain path.

   ```sh
   curl -s -F file=@loadtest/samples/forged.jpg localhost:8080/predict
   ```

   The response labels the image `forged`:

   ```json
   {"label":"forged","score":0.99995,"top_k":[...],"inference_ms":135.5}
   ```

4. Send the same sample to the Ray Serve path.

   ```sh
   curl -s -F file=@loadtest/samples/forged.jpg localhost:8081/predict
   ```

5. Put load on the plain path for 3 minutes. The HPA scales from 1 to 3 pods.

   ```sh
   make load-test
   ```

6. Open the dashboard at <http://localhost:3000/d/infer-kit>. The user is `admin` and the password is `infer-kit`.

7. Delete the stack.

   ```sh
   make down
   ```

`make up` is idempotent. Run it again after a code change. Only a changed image rolls out.

### Ports

| Port | Service |
| ---- | ------- |
| 8080 | Plain Deployment |
| 8081 | Ray Serve |
| 3000 | Grafana |

All ports bind to `127.0.0.1`.

### Local development

```sh
make setup   # .venv with a uv-managed Python 3.12
make test    # pytest
make lint    # ruff
make serve   # the service on port 8000 on all interfaces, no cluster
```

## Benchmarks

`make bench` runs k6 on the plain path with 1 to 3 replicas and on Ray Serve with 1 and 2 replicas. Each replica count runs with batch sizes 1, 2, 4 and 8. Each cell is the median of 3 runs of 30 s at 16 virtual users. Each replica has 1 CPU. Plain pods get a 2Gi memory limit for the bench, not the deployed 512Mi.

| Path | Replicas | Batch | p50 (ms) | p95 (ms) | req/s |
| ---- | -------- | ----- | -------- | -------- | ----- |
| Plain | 1 | 1 | 1840 | 1866 | 8.7 |
| Plain | 2 | 1 | 937 | 1680 | 16.7 |
| Plain | 3 | 1 | 634 | 1618 | 22.0 |
| Plain | 3 | 8 | 677 | 1659 | 20.6 |
| Ray Serve | 1 | 1 | 1934 | 1959 | 8.2 |
| Ray Serve | 2 | 1 | 1010 | 1362 | 15.7 |
| Ray Serve | 2 | 8 | 1073 | 1626 | 14.7 |

Host: Apple M5 Pro, Docker with 15 CPUs and 7.7 GiB. The full table is on the [benchmark page](https://berkayildi.github.io/infer-kit/) and in `bench/results.json`.

- Throughput scales with replicas: 8.7, 16.7 and 22.0 req/s for 1, 2 and 3 pods.
- Ray Serve gives about 6% less throughput than the plain path at the same replica count.
- Batches give no gain on 1 CPU. A forward pass on 1 CPU is already compute-bound.

`make bench` needs macOS for `caffeinate` and `make setup` for the venv. It takes about 40 minutes.

## C++ operator

`src/infer_kit/csrc/normalize.cpp` is a custom op that `torch.utils.cpp_extension` compiles on first use. It changes a uint8 CHW or NCHW image to normalized float32 in one pass. The torchvision version in the service uses 4 tensor ops and 2 image-sized buffers.

`make bench-op` compares the two versions on 1 thread, like a 1-CPU pod. Each cell is the median of `torch.utils.benchmark` runs. Results go to `bench/op_results.json`.

| Input | torchvision (ms) | C++ (ms) | Speedup | Max abs diff |
| ----- | ---------------- | -------- | ------- | ------------ |
| 1x3x224x224 | 0.041 | 0.009 | 4.48x | 7.2e-07 |
| 1x3x384x384 | 0.101 | 0.026 | 3.86x | 7.2e-07 |
| 8x3x384x384 | 0.757 | 0.208 | 3.64x | 7.2e-07 |

Host: Apple M5 Pro, torch 2.15.0.

- The C++ op is about 4x faster than torchvision.
- The service does not use it. At 384x384, it saves 0.075 ms against a 25.4 ms forward pass on the same host.
- The images have no C++ compiler, and a build at pod start adds time and image size for a 0.3% gain.

## Performance gate

Each pull request runs `make perf-gate` in CI.

1. CI builds a base image from the target branch and a head image from the pull request.
2. CI runs k6 on each image 3 times, in the order base, head, head, base, base, head. Each run is 60 s at 4 virtual users.
3. The gate compares the median p95 latency and the median req/s of the two images.
4. The gate fails when the head image is outside the limits in `loadtest/gate.json` of the target branch.

A test pull request added 150 ms of sleep before the forward pass. The gate failed it: p95 978 ms against 364 ms, and 4.2 req/s against 11.8 req/s.

## Design choices

- **Base and head on the same runner.** GitHub runners have different CPUs. The same code gave 5.4 to 11.8 req/s on 4 CPU models. A stored baseline gave false failures, so the gate compares two images on one machine.
- **One inference thread per pod.** Each thread that runs the model keeps about 33 MiB of buffers. The uvicorn thread pool had up to 40 threads, and pods hit the OOM killer at 512 Mi. One thread cut the peak from 642 to 382 Mi. See [docs/linux.md](docs/linux.md).
- **Bounded queue.** `server.max_pending` limits the queue to 8 requests. Extra requests get `503` with `Retry-After`, so memory stays bounded under load.
- **One app for both paths.** Ray Serve runs the same FastAPI app. The body limit, the queue limit and `/metrics` work the same on both paths.
- **Terraform owns the cluster objects.** Make creates the kind cluster and builds the images. Terraform installs the Helm charts and the app. The YAML in `deploy/` stays the source.
- **Content tags for images.** Each image gets a tag from a hash of its layers and config. A second `make up` with no change does not restart a pod.
- **Batches are off by default.** `server.max_batch_size` and `server.batch_wait_ms` set the batch size and wait. Each extra image in a batch adds about 70 MiB, and it gives no gain on 1 CPU.

## Model

ResNet18 with ImageNet weights, fine-tuned on the SIDTD template images. Input is the full document, resized to 384x384.

| Split | Images | Accuracy | ROC AUC |
| ----- | ------ | -------- | ------- |
| Test  | 213    | 0.972    | 0.9998  |

- The split is 80/10/10 by source document, so a forged image and its genuine source are always in the same split.
- On the test split, 0 genuine images are labeled `forged`, and 6 of 113 forged images are labeled `genuine`.
- `make fetch-model` downloads the released weights and checks them against the sha256 in `models/sidtd_resnet18.json`.
- `make train` trains a new model into `build/`. The Apple GPU (MPS) does not give deterministic results, so metrics vary slightly between runs.

## Data and model license

The model is trained on [SIDTD](https://github.com/Oriolrt/SIDTD_Dataset) (Boned et al., "Synthetic dataset of ID and Travel Documents", Scientific Data 11, 2024, doi:10.1038/s41597-024-04160-9). SIDTD is built on MIDV-2020 and contains only synthetic documents. SIDTD is licensed under CC BY-SA 2.5. The trained weights are released under the same license.

## License

The code is MIT. The model weights are CC BY-SA 2.5. See "Data and model license".
