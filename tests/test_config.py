import pytest
import yaml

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
        "model:\n  name: resnet18\n  image_size: 0\n",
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


def test_load_config_reads_checkpoint_and_labels(tmp_path, checkpoint_path):
    path = tmp_path / "ok.yaml"
    path.write_text(
        f"model:\n  name: resnet18\n  weights: null\n  checkpoint: {checkpoint_path}\n"
        "  labels: [genuine, forged]\n  top_k: 2\n"
    )
    config = load_config(path)
    assert config.model.checkpoint == str(checkpoint_path)
    assert config.model.labels == ("genuine", "forged")


@pytest.mark.parametrize(
    "extra",
    [
        "  labels: [genuine, forged]\n",
        "  weights: IMAGENET1K_V1\n  labels: [genuine, forged]\n",
        "  weights: null\n",
        "  weights: null\n  labels: []\n",
        "  weights: null\n  labels: [genuine, 3]\n",
        "  weights: null\n  labels: genuine\n",
        "  weights: null\n  labels: [genuine, forged]\n  top_k: 3\n",
    ],
)
def test_load_config_rejects_invalid_checkpoint_settings(tmp_path, checkpoint_path, extra):
    path = tmp_path / "bad.yaml"
    path.write_text(f"model:\n  name: resnet18\n  checkpoint: {checkpoint_path}\n" + extra)
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_labels_without_checkpoint(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\n  labels: [genuine, forged]\n")
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_missing_checkpoint_file(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        f"model:\n  name: resnet18\n  weights: null\n  checkpoint: {tmp_path / 'none.pt'}\n"
        "  labels: [genuine, forged]\n"
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_resolves_checkpoint_relative_to_config(tmp_path, checkpoint_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "model.yaml"
    path.write_text(
        f"model:\n  name: resnet18\n  weights: null\n  checkpoint: ../{checkpoint_path.name}\n"
        "  labels: [genuine, forged]\n"
    )
    assert load_config(path).model.checkpoint == str(checkpoint_path)


def test_load_config_accepts_null_labels(tmp_path):
    path = tmp_path / "ok.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\n  labels: null\n")
    assert load_config(path).model.labels is None


def test_load_config_rejects_non_string_checkpoint(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "model:\n  name: resnet18\n  weights: null\n  checkpoint: 123\n  labels: [a, b]\n"
    )
    with pytest.raises(ConfigError):
        load_config(path)


def test_shipped_config_matches_model_metrics():
    import json
    from pathlib import Path

    root = Path(__file__).parents[1]
    metrics = json.loads((root / "models" / "sidtd_resnet18.json").read_text())
    raw = yaml.safe_load((root / "configs" / "model.yaml").read_text())["model"]
    assert raw["image_size"] == metrics["image_size"]
    assert raw["labels"] == metrics["labels"]


def test_load_config_rejects_bad_max_pending(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  name: resnet18\n  weights: null\nserver:\n  max_pending: 0\n")
    with pytest.raises(ConfigError):
        load_config(path)


BASE = "model:\n  name: resnet18\n  weights: null\n"


def test_load_config_batching_defaults_to_one_image(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(BASE)
    server = load_config(path).server
    assert (server.max_batch_size, server.batch_wait_ms) == (1, 0)


@pytest.mark.parametrize(
    "server",
    ["max_batch_size: 0", "max_batch_size: 2.5", "batch_wait_ms: -1", "batch_wait_ms: 5000"],
)
def test_load_config_rejects_bad_batching(tmp_path, server):
    path = tmp_path / "c.yaml"
    path.write_text(BASE + f"server:\n  {server}\n")
    with pytest.raises(ConfigError):
        load_config(path)


def test_env_overrides_server_batching(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text(BASE + "server:\n  max_pending: 4\n")
    monkeypatch.setenv("INFER_KIT_MAX_BATCH_SIZE", "8")
    monkeypatch.setenv("INFER_KIT_BATCH_WAIT_MS", "2.5")
    monkeypatch.setenv("INFER_KIT_MAX_PENDING", "16")
    server = load_config(path).server
    assert (server.max_batch_size, server.batch_wait_ms, server.max_pending) == (8, 2.5, 16)


@pytest.mark.parametrize("value", ["eight", "0"])
def test_env_override_is_validated(tmp_path, monkeypatch, value):
    path = tmp_path / "c.yaml"
    path.write_text(BASE)
    monkeypatch.setenv("INFER_KIT_MAX_BATCH_SIZE", value)
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_batch_above_max_pending(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(BASE + "server:\n  max_pending: 4\n  max_batch_size: 8\n")
    with pytest.raises(ConfigError):
        load_config(path)
