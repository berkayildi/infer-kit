import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from infer_kit.app import create_app
from infer_kit.config import load_config


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\n  device: cpu\n  top_k: 3\n")
    return path


@pytest.fixture
def client(config_path):
    with TestClient(create_app(load_config(config_path))) as test_client:
        yield test_client


@pytest.fixture
def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color=(200, 30, 30)).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def checkpoint_path(tmp_path):
    import torch
    from torchvision import models

    path = tmp_path / "two_class.pt"
    torch.save(models.get_model("resnet18", weights=None, num_classes=2).state_dict(), path)
    return path
