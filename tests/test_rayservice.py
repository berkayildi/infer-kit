import importlib
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _rayservice() -> dict:
    return yaml.safe_load((ROOT / "deploy/ray/rayservice.yaml").read_text())


def test_ray_versions_match():
    pin = re.search(r"ray\[serve\]==([\d.]+)", (ROOT / "pyproject.toml").read_text()).group(1)
    image = re.search(r"rayproject/ray:([\d.]+)-", (ROOT / "Dockerfile.ray").read_text()).group(1)
    manifest = _rayservice()["spec"]["rayClusterConfig"]["rayVersion"]
    assert pin == image == manifest


def test_serve_config_points_to_builder():
    pytest.importorskip("ray")
    serve_config = yaml.safe_load(_rayservice()["spec"]["serveConfigV2"])
    app = serve_config["applications"][0]
    module, attr = app["import_path"].split(":")
    assert callable(getattr(importlib.import_module(module), attr))
    assert app["args"]["config"] == "/app/configs/model.yaml"


def test_serve_node_port_is_mapped_in_kind():
    node_port = _rayservice()["spec"]["serveService"]["spec"]["ports"][0]["nodePort"]
    cluster = yaml.safe_load((ROOT / "deploy/kind/cluster.yaml").read_text())
    mapped = {m["containerPort"] for m in cluster["nodes"][0]["extraPortMappings"]}
    assert node_port in mapped
