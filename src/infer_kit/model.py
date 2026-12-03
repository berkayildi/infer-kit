"""Load the model and run image classification."""

import io
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models
from torchvision.transforms import v2

from infer_kit.config import ModelConfig


class InvalidImageError(ValueError):
    """Raised when the input bytes are not an acceptable image."""


@dataclass(frozen=True)
class Prediction:
    top_k: list[dict]
    inference_seconds: float

    def as_response(self) -> dict:
        """Return the JSON body that /predict sends."""
        return {
            "label": self.top_k[0]["label"],
            "score": self.top_k[0]["score"],
            "top_k": self.top_k,
            "inference_ms": round(self.inference_seconds * 1000, 3),
        }


class PredictorClosedError(RuntimeError):
    """Raised when a prediction arrives after close()."""


class ModelLoadError(RuntimeError):
    """Raised when a checkpoint does not load into the configured model."""


def resize_transform(config: ModelConfig) -> v2.Compose:
    """Return the uint8 resize step; image_size keeps the full image."""
    if config.image_size:
        resize = [v2.Resize((config.image_size, config.image_size), antialias=True)]
    else:
        resize = [v2.Resize(256, antialias=True), v2.CenterCrop(224)]
    return v2.Compose([v2.ToImage(), *resize])


NORMALIZE = v2.Compose(
    [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def build_transform(config: ModelConfig) -> v2.Compose:
    """Return the full preprocessing that the model expects."""
    return v2.Compose([resize_transform(config), NORMALIZE])


class Predictor:
    """Wrap a torchvision classifier with preprocessing and top-k output."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.transform = build_transform(config)
        if config.checkpoint:
            self.model = models.get_model(config.name, weights=None, num_classes=len(config.labels))
            try:
                state = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
                self.model.load_state_dict(state)
            except (RuntimeError, OSError, ValueError) as exc:
                raise ModelLoadError(
                    f"cannot load {config.checkpoint} with {len(config.labels)} labels: {exc}"
                ) from exc
            self.labels = list(config.labels)
        else:
            weights = None
            if config.weights:
                weights = models.get_model_weights(config.name)[config.weights]
            self.model = models.get_model(config.name, weights=weights)
            self.labels = weights.meta["categories"] if weights else None
        self.model = self.model.eval().to(self.device)
        # One inference thread: torch keeps ~33 MiB of buffers per thread that runs the model
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

    def _label(self, index: int) -> str:
        return self.labels[index] if self.labels else f"class_{index}"

    def _decode(self, data: bytes) -> Image.Image:
        try:
            image = Image.open(io.BytesIO(data))
            width, height = image.size
            if width * height > self.config.max_image_pixels:
                raise InvalidImageError(
                    f"image has more than {self.config.max_image_pixels} pixels"
                )
            return ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            raise InvalidImageError("input is not a valid image") from exc

    def predict(self, data: bytes) -> Prediction:
        """Return the top-k labels and the forward pass time for one encoded image."""
        try:
            return self._executor.submit(self._predict, data).result()
        except CancelledError as exc:
            raise PredictorClosedError("predictor is closed") from exc
        except RuntimeError as exc:
            if "after shutdown" in str(exc):
                raise PredictorClosedError("predictor is closed") from exc
            raise

    def close(self) -> None:
        """Stop the inference thread without waiting; queued predictions are cancelled."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _predict(self, data: bytes) -> Prediction:
        batch = self.transform(self._decode(data)).unsqueeze(0).to(self.device)
        # Gate test only: a slow release; this branch must not merge
        time.sleep(0.15)
        with torch.inference_mode():
            start = time.perf_counter()
            probs = torch.softmax(self.model(batch)[0], dim=0)
            elapsed = time.perf_counter() - start
        scores, indices = torch.topk(probs, min(self.config.top_k, probs.numel()))
        top_k = [
            {"label": self._label(int(i)), "score": float(s)}
            for s, i in zip(scores.tolist(), indices.tolist(), strict=True)
        ]
        return Prediction(top_k=top_k, inference_seconds=elapsed)
