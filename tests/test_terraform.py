"""Checks for the manifests that Terraform reads."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAIN_TF = (ROOT / "deploy/terraform/main.tf").read_text()


def _placeholders() -> set[str]:
    return set(re.findall(r'"(image: [\w.:-]+)",', MAIN_TF))


def test_image_placeholders_exist():
    # Terraform swaps these strings; a missing one deploys the placeholder tag
    assert _placeholders() == {"image: infer-kit:dev", "image: infer-kit-ray:dev"}
    assert (ROOT / "deploy/k8s/deployment.yaml").read_text().count("image: infer-kit:dev") == 1
    assert (ROOT / "deploy/ray/rayservice.yaml").read_text().count("image: infer-kit-ray:dev") == 2


def test_app_manifests_set_namespace():
    namespace = yaml.safe_load((ROOT / "deploy/k8s/namespace.yaml").read_text())["metadata"]["name"]
    for path in (ROOT / "deploy/k8s").glob("*.yaml"):
        if path.name == "namespace.yaml":
            continue
        manifest = yaml.safe_load(path.read_text())
        assert manifest["metadata"]["namespace"] == namespace, path.name
        assert f'"{path.stem}"' in MAIN_TF, path.name


def test_deployment_selector_matches_service():
    deployment = yaml.safe_load((ROOT / "deploy/k8s/deployment.yaml").read_text())
    service = yaml.safe_load((ROOT / "deploy/k8s/service.yaml").read_text())
    selector = deployment["spec"]["selector"]["matchLabels"]
    assert selector == service["spec"]["selector"]
    assert selector.items() <= deployment["spec"]["template"]["metadata"]["labels"].items()
    # The HPA owns the replica count
    assert "replicas" not in deployment["spec"]
