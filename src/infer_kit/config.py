"""Load and validate the service config file."""

from dataclasses import dataclass, field
from pathlib import Path

import torch
import yaml
from torchvision import models

SUPPORTED_MODELS = {"resnet18": 1000}


class ConfigError(ValueError):
    """Raised when the config file is missing or invalid."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    weights: str | None = "IMAGENET1K_V1"
    device: str = "cpu"
    top_k: int = 1
    max_image_pixels: int = 25_000_000


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_bytes: int = 10 * 1024 * 1024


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


def _validate_model(model: ModelConfig) -> None:
    if model.name not in SUPPORTED_MODELS:
        raise ConfigError(f"unsupported model: {model.name}")
    _positive_int(model.top_k, "model.top_k")
    _positive_int(model.max_image_pixels, "model.max_image_pixels")
    if model.top_k > SUPPORTED_MODELS[model.name]:
        raise ConfigError(f"model.top_k must be <= {SUPPORTED_MODELS[model.name]}")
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
    try:
        model = ModelConfig(**_section(raw, "model"))
        server = ServerConfig(**_section(raw, "server"))
    except TypeError as exc:
        raise ConfigError(f"invalid config keys: {exc}") from exc
    _validate_model(model)
    _positive_int(server.max_upload_bytes, "server.max_upload_bytes")
    return Config(model=model, server=server)
