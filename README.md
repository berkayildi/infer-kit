# infer-kit

infer-kit is a reference platform that serves a forged ID detection model on Kubernetes. The model labels an ID document image as `genuine` or `forged`.

> Status: work in progress. All components run on a local cluster (kind). There is no cloud dependency.

## Scope

- Model service: FastAPI and Ray Serve with PyTorch ResNet18, fine-tuned on SIDTD.
- Platform: kind, Helm, Terraform.
- Observability: Prometheus, Grafana, node exporter.
- CI/CD: GitHub Actions with a k6 performance gate on each pull request.
- Benchmarks: published on GitHub Pages.

## Model

ResNet18 with ImageNet weights, fine-tuned on the SIDTD template images. Input is the full document, resized to 384x384.

| Split | Images | Accuracy | ROC AUC |
| ----- | ------ | -------- | ------- |
| Test  | 213    | 0.972    | 0.9998  |

- The split is 80/10/10 by source document, so a forged image and its genuine source are always in the same split.
- On the test split, 0 genuine images are labeled `forged`, and 6 of 113 forged images are labeled `genuine`.
- `make fetch-model` downloads the released weights and checks them against the sha256 in `models/sidtd_resnet18.json`.
- `make train` trains a new model into `build/`. Training on the Apple GPU (MPS) is not deterministic, so metrics vary slightly between runs.

## Data and model license

The model is trained on [SIDTD](https://github.com/Oriolrt/SIDTD_Dataset) (Boned et al., "Synthetic dataset of ID and Travel Documents", Scientific Data 11, 2024, doi:10.1038/s41597-024-04160-9). SIDTD is built on MIDV-2020 and contains only synthetic documents. SIDTD is licensed under CC BY-SA 2.5. The trained weights are released under the same license.

## License

The code is MIT. The model weights are CC BY-SA 2.5. See "Data and model license".
