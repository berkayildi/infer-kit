def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "resnet18"}


def test_predict_returns_label(client, image_bytes):
    response = client.post("/predict", files={"file": ("cat.jpg", image_bytes, "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["label"], str)
    assert 0.0 <= body["score"] <= 1.0
    assert len(body["top_k"]) == 3
    assert body["inference_ms"] >= 0


def test_predict_rejects_invalid_image(client):
    response = client.post("/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 400


def test_predict_requires_file(client):
    response = client.post("/predict")
    assert response.status_code == 422


def test_metrics_exposes_request_counters(client, image_bytes):
    client.post("/predict", files={"file": ("cat.jpg", image_bytes, "image/jpeg")})
    client.post("/predict", files={"file": ("bad.jpg", b"x", "image/jpeg")})
    body = client.get("/metrics").text
    assert 'infer_requests_total{endpoint="/predict",status="200"}' in body
    assert 'infer_requests_total{endpoint="/predict",status="400"}' in body
    assert "infer_request_latency_seconds_bucket" in body
    assert "infer_model_inference_seconds_bucket" in body


def test_predict_rejects_oversized_upload(tmp_path, image_bytes):
    from fastapi.testclient import TestClient

    from infer_kit.app import create_app
    from infer_kit.config import load_config

    path = tmp_path / "small.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\nserver:\n  max_upload_bytes: 100\n")
    with TestClient(create_app(load_config(path))) as small_client:
        response = small_client.post(
            "/predict", files={"file": ("cat.jpg", image_bytes, "image/jpeg")}
        )
    assert response.status_code == 413


def test_metrics_exposes_runtime_collectors(client):
    assert "python_info" in client.get("/metrics").text
