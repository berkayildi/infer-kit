from unittest import mock

import pytest

from infer_kit import healthcheck


@pytest.mark.parametrize(
    ("server", "url"),
    [
        ("", "http://127.0.0.1:8000/health"),
        ("server: null\n", "http://127.0.0.1:8000/health"),
        ("server:\n  port: 9000\n", "http://127.0.0.1:9000/health"),
        ("server:\n  host: '::'\n  port: 9000\n", "http://127.0.0.1:9000/health"),
        ("server:\n  host: 10.0.0.5\n", "http://10.0.0.5:8000/health"),
        ("server:\n  host: '::1'\n", "http://[::1]:8000/health"),
    ],
)
def test_health_url(tmp_path, server, url):
    path = tmp_path / "model.yaml"
    path.write_text("model:\n  name: resnet18\n" + server)
    assert healthcheck.health_url(path) == url


def test_main_returns_zero_on_200(config_path, monkeypatch):
    monkeypatch.setenv("INFER_KIT_CONFIG", str(config_path))
    resp = mock.MagicMock(status=200)
    resp.__enter__.return_value = resp
    with mock.patch("urllib.request.urlopen", return_value=resp):
        assert healthcheck.main() == 0


def test_main_returns_one_on_error(config_path, monkeypatch):
    monkeypatch.setenv("INFER_KIT_CONFIG", str(config_path))
    with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
        assert healthcheck.main() == 1


def test_main_returns_one_on_missing_config(tmp_path, monkeypatch):
    monkeypatch.setenv("INFER_KIT_CONFIG", str(tmp_path / "missing.yaml"))
    assert healthcheck.main() == 1
