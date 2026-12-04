import pytest

from infer_kit.config import ModelConfig
from infer_kit.model import InvalidImageError, Predictor


@pytest.fixture
def predictor():
    predictor = Predictor(ModelConfig(name="resnet18", weights=None, device="cpu", top_k=2))
    yield predictor
    predictor.close()


def test_predict_returns_sorted_top_k(predictor, image_bytes):
    result = predictor.predict(image_bytes).top_k
    scores = [item["score"] for item in result]
    assert len(result) == 2
    assert scores == sorted(scores, reverse=True)


def test_labels_fall_back_to_class_index(predictor, image_bytes):
    result = predictor.predict(image_bytes).top_k
    assert result[0]["label"].startswith("class_")


def test_predict_rejects_invalid_bytes(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict(b"not an image")


def _png(width, height):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (width, height)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_predict_rejects_image_above_pixel_limit(image_bytes):
    predictor = Predictor(
        ModelConfig(name="resnet18", weights=None, top_k=1, max_image_pixels=1000)
    )
    with pytest.raises(InvalidImageError):
        predictor.predict(image_bytes)
    predictor.close()


def test_predict_rejects_decompression_bomb(predictor, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    big = Predictor.__new__(Predictor)
    big.config = ModelConfig(name="resnet18", max_image_pixels=10**9)
    with pytest.raises(InvalidImageError):
        big._decode(_png(300, 300))


def test_predict_applies_exif_orientation(predictor):
    import io

    from PIL import Image

    buffer = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (40, 20)).save(buffer, format="JPEG", exif=exif.tobytes())
    assert predictor._decode(buffer.getvalue()).size == (20, 40)


def test_predict_reports_forward_pass_time(predictor, image_bytes):
    assert predictor.predict(image_bytes).inference_seconds > 0


def test_predict_uses_checkpoint_labels(checkpoint_path, image_bytes):
    predictor = Predictor(
        ModelConfig(
            name="resnet18",
            weights=None,
            checkpoint=str(checkpoint_path),
            labels=("genuine", "forged"),
            top_k=2,
        )
    )
    result = predictor.predict(image_bytes)
    predictor.close()
    assert {item["label"] for item in result.top_k} == {"genuine", "forged"}
    assert sum(item["score"] for item in result.top_k) == pytest.approx(1.0, abs=1e-5)


def test_build_transform_keeps_full_image_when_image_size_is_set():
    from PIL import Image

    from infer_kit.model import build_transform

    image = Image.new("RGB", (300, 150))
    assert build_transform(ModelConfig(name="resnet18", image_size=64))(image).shape == (3, 64, 64)
    assert build_transform(ModelConfig(name="resnet18"))(image).shape == (3, 224, 224)


def test_predictor_reports_label_count_mismatch(checkpoint_path):
    from infer_kit.model import ModelLoadError

    config = ModelConfig(
        name="resnet18", weights=None, checkpoint=str(checkpoint_path), labels=("a", "b", "c")
    )
    with pytest.raises(ModelLoadError):
        Predictor(config)


def test_predict_runs_one_forward_pass_at_a_time(predictor, image_bytes):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    active, peak, guard = 0, 0, threading.Lock()
    forward = predictor.model

    def tracked(batch):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        try:
            return forward(batch)
        finally:
            with guard:
                active -= 1

    predictor.model = tracked
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: predictor.predict(image_bytes), range(8)))
    assert peak == 1


def test_predict_preprocesses_one_image_at_a_time(predictor, image_bytes):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    active, peak, guard = 0, 0, threading.Lock()
    transform = predictor.transform

    def tracked(image):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        try:
            return transform(image)
        finally:
            with guard:
                active -= 1

    predictor.transform = tracked
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: predictor.predict(image_bytes), range(8)))
    assert peak == 1


def test_predict_runs_every_request_on_one_thread(predictor, image_bytes):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    seen = set()
    transform = predictor.transform

    def tracked(image):
        seen.add(threading.get_ident())
        return transform(image)

    predictor.transform = tracked
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: predictor.predict(image_bytes), range(8)))
    assert len(seen) == 1
    assert threading.get_ident() not in seen


def test_predict_raises_invalid_image_from_worker_thread(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict(b"not an image")


def _batching_predictor(max_batch_size, batch_wait_ms):
    return Predictor(
        ModelConfig(name="resnet18", weights=None, image_size=32, top_k=1),
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
    )


def test_batching_groups_queued_requests(image_bytes):
    from concurrent.futures import ThreadPoolExecutor

    predictor = _batching_predictor(4, 200)
    sizes = []
    forward = predictor.model

    def tracked(inputs):
        sizes.append(inputs.shape[0])
        return forward(inputs)

    predictor.model = tracked
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: predictor.predict(image_bytes), range(8)))
    predictor.close()
    assert max(sizes) == 4
    assert sum(sizes) == 8
    assert {r.batch_size for r in results} <= set(sizes)


def test_batching_matches_single_image_scores(image_bytes):
    from concurrent.futures import ThreadPoolExecutor

    single = _batching_predictor(1, 0)
    expected = single.predict(image_bytes).top_k[0]["score"]
    batched = _batching_predictor(4, 100)
    batched.model.load_state_dict(single.model.state_dict())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: batched.predict(image_bytes), range(4)))
    single.close()
    batched.close()
    assert max(r.batch_size for r in results) > 1
    for result in results:
        assert result.top_k[0]["score"] == pytest.approx(expected, abs=1e-4)


def test_batching_fails_only_the_invalid_image(image_bytes):
    from concurrent.futures import ThreadPoolExecutor

    predictor = _batching_predictor(4, 200)
    inputs = [image_bytes, b"not an image", image_bytes, image_bytes]

    def run(data):
        try:
            return predictor.predict(data).batch_size
        except InvalidImageError:
            return "invalid"

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, inputs))
    predictor.close()
    assert results.count("invalid") == 1
    assert all(r != "invalid" for i, r in enumerate(results) if i != 1)


def test_close_cancels_queued_requests(image_bytes):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from infer_kit.model import PredictorClosedError

    predictor = _batching_predictor(1, 0)
    started, release = threading.Event(), threading.Event()
    forward = predictor.model

    def blocked(inputs):
        started.set()
        release.wait(5)
        return forward(inputs)

    predictor.model = blocked

    def run(_):
        try:
            predictor.predict(image_bytes)
            return "ok"
        except PredictorClosedError:
            return "closed"

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run, i) for i in range(3)]
        started.wait(5)
        while predictor._queue.qsize() < 2:
            threading.Event().wait(0.01)
        predictor.close()
        release.set()
        results = sorted(f.result() for f in futures)
    assert results == ["closed", "closed", "ok"]
    with pytest.raises(PredictorClosedError):
        predictor.predict(image_bytes)


def test_inference_thread_survives_an_unexpected_error(image_bytes):
    predictor = _batching_predictor(1, 0)
    label = predictor._label
    predictor._label = lambda index: (_ for _ in ()).throw(IndexError("boom"))
    with pytest.raises(IndexError):
        predictor.predict(image_bytes)
    predictor._label = label
    assert predictor.predict(image_bytes).batch_size == 1
    predictor.close()
