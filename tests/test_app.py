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


def test_predict_accepts_upload_at_limit(tmp_path, image_bytes):
    from fastapi.testclient import TestClient

    from infer_kit.app import create_app
    from infer_kit.config import load_config

    path = tmp_path / "exact.yaml"
    path.write_text(
        "model:\n  name: resnet18\n  weights: null\n"
        f"server:\n  max_upload_bytes: {len(image_bytes)}\n"
    )
    with TestClient(create_app(load_config(path))) as exact_client:
        response = exact_client.post(
            "/predict", files={"file": ("cat.jpg", image_bytes, "image/jpeg")}
        )
    assert response.status_code == 200


def test_metrics_exposes_runtime_collectors(client):
    assert "python_info" in client.get("/metrics").text


def _run_asgi(app, headers, chunks):
    import asyncio

    messages = [{"type": "http.request", "body": c, "more_body": True} for c in chunks]
    messages.append({"type": "http.request", "body": b"", "more_body": False})
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/predict", "headers": headers}
    asyncio.run(app(scope, receive, send))
    return sent


def _reading_app():
    async def app(scope, receive, send):
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    return app


def test_body_limit_rejects_large_content_length_before_reading():
    from infer_kit.app import BodySizeLimit

    sent = _run_asgi(BodySizeLimit(_reading_app(), 100), [(b"content-length", b"101")], [])
    assert sent[0]["status"] == 413


def test_body_limit_rejects_streamed_body_over_limit():
    from infer_kit.app import BodySizeLimit

    sent = _run_asgi(BodySizeLimit(_reading_app(), 100), [], [b"x" * 60, b"x" * 60])
    assert sent[0]["status"] == 413


def test_body_limit_passes_small_body():
    from infer_kit.app import BodySizeLimit

    sent = _run_asgi(BodySizeLimit(_reading_app(), 100), [(b"content-length", b"50")], [b"x" * 50])
    assert sent[0]["status"] == 200


def test_body_limit_rejects_invalid_content_length():
    from infer_kit.app import BodySizeLimit

    sent = _run_asgi(BodySizeLimit(_reading_app(), 100), [(b"content-length", b"abc")], [])
    assert sent[0]["status"] == 400


def test_predict_returns_503_when_too_many_requests_wait(tmp_path, image_bytes):
    import threading

    from fastapi.testclient import TestClient

    from infer_kit.app import create_app
    from infer_kit.config import load_config

    path = tmp_path / "one.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\nserver:\n  max_pending: 1\n")
    with TestClient(create_app(load_config(path))) as one_client:
        predictor = one_client.app.state.predictor
        entered, release = threading.Event(), threading.Event()
        original = predictor.predict

        def slow(data):
            entered.set()
            release.wait(5)
            return original(data)

        predictor.predict = slow
        first = {}
        files = {"file": ("cat.jpg", image_bytes, "image/jpeg")}
        worker = threading.Thread(
            target=lambda: first.update(r=one_client.post("/predict", files=files))
        )
        worker.start()
        assert entered.wait(5)
        second = one_client.post("/predict", files=files)
        release.set()
        worker.join(5)
    assert second.status_code == 503
    assert second.headers["retry-after"] == "1"
    assert first["r"].status_code == 200


def test_predict_returns_503_after_predictor_closed(client, image_bytes):
    client.app.state.predictor.close()
    response = client.post("/predict", files={"file": ("cat.jpg", image_bytes, "image/jpeg")})
    assert response.status_code == 503


def test_batch_metrics_count_each_forward_pass_once(tmp_path, image_bytes):
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from infer_kit.app import create_app
    from infer_kit.config import load_config

    path = tmp_path / "batch.yaml"
    path.write_text(
        "model:\n  name: resnet18\n  weights: null\n  image_size: 32\n"
        "server:\n  max_batch_size: 4\n  batch_wait_ms: 300\n"
    )
    files = {"file": ("cat.jpg", image_bytes, "image/jpeg")}
    with TestClient(create_app(load_config(path))) as batch_client:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: batch_client.post("/predict", files=files), range(4)))
        body = batch_client.get("/metrics").text
    forward = float(body.split("infer_model_inference_seconds_count ")[1].split()[0])
    images = float(body.split("infer_batch_size_sum ")[1].split()[0])
    assert images == 4
    assert forward < 4
