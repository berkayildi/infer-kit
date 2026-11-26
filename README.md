# infer-kit

infer-kit is a reference platform that serves a PyTorch model on Kubernetes.

> Status: work in progress. All components run on a local cluster (kind). There is no cloud dependency.

## Scope

- Model service: FastAPI and Ray Serve with PyTorch ResNet18.
- Platform: kind, Helm, Terraform.
- Observability: Prometheus, Grafana, node exporter.
- CI/CD: GitHub Actions with a k6 performance gate on each pull request.
- Benchmarks: published on GitHub Pages.

## License

MIT
