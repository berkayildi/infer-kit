import pytest

from infer_kit.config import ConfigError, load_config


def test_load_config_reads_values(config_path):
    config = load_config(config_path)
    assert config.model.name == "resnet18"
    assert config.model.weights is None
    assert config.model.top_k == 3


def test_load_config_applies_server_defaults(config_path):
    config = load_config(config_path)
    assert config.server.host == "0.0.0.0"
    assert config.server.port == 8000


def test_load_config_rejects_unknown_model(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  name: not-a-model\n")
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")


def test_load_config_rejects_bad_top_k(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  name: resnet18\n  top_k: 0\n")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize(
    "body",
    [
        "model:\n  name: resnet18\n  top_k: 2000\n",
        "model:\n  name: resnet18\n  top_k: true\n",
        "model:\n  name: resnet18\n  weights: imagenet\n",
        "model:\n  name: resnet18\n  device: gpu\n",
        "model:\n  name: resnet18\nserver:\n  max_upload_bytes: 0\n",
        "- model\n",
        "model: [resnet18]\n",
        "model:\n\tname: resnet18\n",
        "model:\n  name: resnet18\n  colour: red\n",
    ],
)
def test_load_config_rejects_invalid_values(tmp_path, body):
    path = tmp_path / "bad.yaml"
    path.write_text(body)
    with pytest.raises(ConfigError):
        load_config(path)
