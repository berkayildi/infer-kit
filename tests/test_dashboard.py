"""Checks for the Grafana dashboard and the ServiceMonitor."""

import json
import re
from pathlib import Path

import yaml

from infer_kit.metrics import Metrics

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = ROOT / "deploy/monitoring/dashboards/infer-kit.json"
SERVICE = ROOT / "deploy/k8s/service.yaml"
SERVICE_MONITOR = ROOT / "deploy/monitoring/servicemonitor.yaml"
KUSTOMIZATION = ROOT / "deploy/k8s/kustomization.yaml"


def _exprs() -> list[str]:
    panels = json.loads(DASHBOARD.read_text())["panels"]
    return [t["expr"] for p in panels for t in p["targets"]]


def test_dashboard_covers_required_panels():
    titles = {p["title"] for p in json.loads(DASHBOARD.read_text())["panels"]}
    assert {"Request rate", "Latency", "Error rate (5xx)", "Pod CPU", "Node memory"} <= titles


def test_dashboard_app_metrics_exist():
    metrics = Metrics()
    # Labeled metrics export no samples until first use
    metrics.requests.labels("/predict", "200").inc()
    metrics.latency.labels("/predict").observe(0.1)
    names = set()
    for metric in metrics.registry.collect():
        names.update(sample.name for sample in metric.samples)
    used = {m for e in _exprs() for m in re.findall(r"\b(infer_\w+)", e)}
    assert used
    assert used <= names


def test_service_monitor_targets_service_port():
    service = yaml.safe_load(SERVICE.read_text())
    monitor = yaml.safe_load(SERVICE_MONITOR.read_text())
    endpoint = monitor["spec"]["endpoints"][0]
    assert endpoint["port"] in {p["name"] for p in service["spec"]["ports"]}
    assert endpoint["path"] == "/metrics"
    # The app sets its own endpoint label; it must not become exported_endpoint
    assert endpoint["honorLabels"] is True


def test_service_monitor_selects_service():
    kustomization = yaml.safe_load(KUSTOMIZATION.read_text())
    labels = dict(yaml.safe_load(SERVICE.read_text())["metadata"].get("labels") or {})
    # kustomize adds these labels to every resource it renders
    for entry in kustomization.get("labels", []):
        labels.update(entry["pairs"])
    selector = yaml.safe_load(SERVICE_MONITOR.read_text())["spec"]["selector"]["matchLabels"]
    assert selector.items() <= labels.items()
