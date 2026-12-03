import socket

import httpx
import pytest

ray = pytest.importorskip("ray")
serve = pytest.importorskip("ray.serve")

from infer_kit.serve_app import build  # noqa: E402


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def serve_url(tmp_path_factory):
    path = tmp_path_factory.mktemp("serve") / "model.yaml"
    path.write_text(
        "model:\n  name: resnet18\n  weights: null\n  device: cpu\n  top_k: 3\n"
        "server:\n  max_upload_bytes: 1024\n"
    )
    port = _free_port()
    ray.init(num_cpus=2, include_dashboard=False)
    try:
        serve.start(http_options={"host": "127.0.0.1", "port": port})
        serve.run(build({"config": str(path)}), name="infer-kit", route_prefix="/")
        yield f"http://127.0.0.1:{port}"
    finally:
        serve.shutdown()
        ray.shutdown()


def test_serve_health(serve_url):
    response = httpx.get(f"{serve_url}/health", timeout=10)
    assert response.json() == {"status": "ok", "model": "resnet18"}


def test_serve_predict_returns_label(serve_url, image_bytes):
    files = {"file": ("cat.jpg", image_bytes, "image/jpeg")}
    response = httpx.post(f"{serve_url}/predict", files=files, timeout=30)
    assert response.status_code == 200
    body = response.json()
    assert len(body["top_k"]) == 3
    assert body["label"] == body["top_k"][0]["label"]


def test_serve_rejects_invalid_image(serve_url):
    files = {"file": ("bad.jpg", b"not an image", "image/jpeg")}
    response = httpx.post(f"{serve_url}/predict", files=files, timeout=30)
    assert response.status_code == 400


def test_serve_rejects_body_over_limit_before_parsing(serve_url):
    response = httpx.post(
        f"{serve_url}/predict",
        content=b"x" * (1024 * 1024),
        headers={"content-type": "multipart/form-data; boundary=x"},
        timeout=30,
    )
    assert response.status_code == 413


def test_serve_exposes_metrics(serve_url, image_bytes):
    files = {"file": ("cat.jpg", image_bytes, "image/jpeg")}
    httpx.post(f"{serve_url}/predict", files=files, timeout=30)
    body = httpx.get(f"{serve_url}/metrics", timeout=10).text
    assert 'infer_requests_total{endpoint="/predict",status="200"}' in body
