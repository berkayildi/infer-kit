"""Load and validate the service config file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from torchvision import models

SUPPORTED_MODELS = {"resnet18": 1000}
# Env vars that override server keys, so one image runs with other batch settings
SERVER_ENV = {
    "max_pending": "INFER_KIT_MAX_PENDING",
    "max_batch_size": "INFER_KIT_MAX_BATCH_SIZE",
    "batch_wait_ms": "INFER_KIT_BATCH_WAIT_MS",
}


class ConfigError(ValueError):
    """Raised when the config file is missing or invalid."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    weights: str | None = "IMAGENET1K_V1"
    device: str = "cpu"
    top_k: int = 1
    max_image_pixels: int = 25_000_000
    checkpoint: str | None = None
    labels: tuple[str, ...] | None = None
    image_size: int | None = None


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_bytes: int = 10 * 1024 * 1024
    max_pending: int = 8
    # 1 runs one image per forward pass; more groups queued requests into one pass
    max_batch_size: int = 1
    batch_wait_ms: float = 0


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    server: ServerConfig = field(default_factory=ServerConfig)


def _section(raw: dict, key: str) -> dict:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"'{key}' must be a mapping")
    return value


def _positive_int(value, key: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{key} must be a positive integer")


def _validate_checkpoint(model: ModelConfig) -> None:
    if model.checkpoint is None:
        if model.labels is not None:
            raise ConfigError("model.labels needs model.checkpoint")
        return
    if model.weights is not None:
        raise ConfigError("set model.weights to null when model.checkpoint is set")
    if not isinstance(model.checkpoint, str) or not model.checkpoint:
        raise ConfigError("model.checkpoint must be a file path")
    if not Path(model.checkpoint).is_file():
        raise ConfigError(f"checkpoint file not found: {model.checkpoint}")
    labels = model.labels
    if not labels or not all(isinstance(label, str) and label for label in labels):
        raise ConfigError("model.labels must be a non-empty list of strings")


def _server_env(server_raw: dict) -> dict:
    server_raw = dict(server_raw)
    for key, name in SERVER_ENV.items():
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            server_raw[key] = float(value) if key == "batch_wait_ms" else int(value)
        except ValueError as exc:
            raise ConfigError(f"{name} must be a number") from exc
    return server_raw


def _validate_server(server: ServerConfig) -> None:
    _positive_int(server.max_upload_bytes, "server.max_upload_bytes")
    _positive_int(server.max_pending, "server.max_pending")
    _positive_int(server.max_batch_size, "server.max_batch_size")
    if server.max_batch_size > server.max_pending:
        raise ConfigError("server.max_batch_size must be <= server.max_pending")
    wait = server.batch_wait_ms
    if isinstance(wait, bool) or not isinstance(wait, int | float) or not 0 <= wait <= 1000:
        raise ConfigError("server.batch_wait_ms must be a number from 0 to 1000")


def _num_classes(model: ModelConfig) -> int:
    return len(model.labels) if model.labels else SUPPORTED_MODELS[model.name]


def _validate_model(model: ModelConfig) -> None:
    if model.name not in SUPPORTED_MODELS:
        raise ConfigError(f"unsupported model: {model.name}")
    _positive_int(model.top_k, "model.top_k")
    _positive_int(model.max_image_pixels, "model.max_image_pixels")
    if model.image_size is not None:
        _positive_int(model.image_size, "model.image_size")
    _validate_checkpoint(model)
    if model.top_k > _num_classes(model):
        raise ConfigError(f"model.top_k must be <= {_num_classes(model)}")
    if model.weights is not None:
        available = models.get_model_weights(model.name).__members__
        if model.weights not in available:
            raise ConfigError(f"model.weights must be one of {sorted(available)} or null")
    try:
        torch.device(model.device)
    except (RuntimeError, TypeError) as exc:
        raise ConfigError(f"invalid model.device: {model.device}") from exc


def load_config(path: str | Path) -> Config:
    """Read a YAML config file and return a validated Config."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    model_raw = _section(raw, "model")
    if model_raw.get("labels") is not None:
        if not isinstance(model_raw["labels"], list):
            raise ConfigError("model.labels must be a list")
        model_raw["labels"] = tuple(model_raw["labels"])
    checkpoint = model_raw.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint and not Path(checkpoint).is_absolute():
        # Relative to the config file, so the service runs from any working directory
        model_raw["checkpoint"] = os.path.normpath(path.parent / checkpoint)
    try:
        model = ModelConfig(**model_raw)
        server = ServerConfig(**_server_env(_section(raw, "server")))
    except TypeError as exc:
        raise ConfigError(f"invalid config keys: {exc}") from exc
    _validate_model(model)
    _validate_server(server)
    return Config(model=model, server=server)
