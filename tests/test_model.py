import pytest

from infer_kit.config import ModelConfig
from infer_kit.model import InvalidImageError, Predictor


@pytest.fixture
def predictor():
    return Predictor(ModelConfig(name="resnet18", weights=None, device="cpu", top_k=2))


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
