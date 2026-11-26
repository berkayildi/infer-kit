"""Load the model and run image classification."""

import io
import time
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


_TRANSFORM = v2.Compose(
    [
        v2.ToImage(),
        v2.Resize(256, antialias=True),
        v2.CenterCrop(224),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class Predictor:
    """Wrap a torchvision classifier with preprocessing and top-k output."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.device = torch.device(config.device)
        weights = models.get_model_weights(config.name)[config.weights] if config.weights else None
        self.model = models.get_model(config.name, weights=weights).eval().to(self.device)
        self.labels = weights.meta["categories"] if weights else None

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
        batch = _TRANSFORM(self._decode(data)).unsqueeze(0).to(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            probs = torch.softmax(self.model(batch)[0], dim=0)
        elapsed = time.perf_counter() - start
        scores, indices = torch.topk(probs, min(self.config.top_k, probs.numel()))
        top_k = [
            {"label": self._label(int(i)), "score": float(s)}
            for s, i in zip(scores.tolist(), indices.tolist(), strict=True)
        ]
        return Prediction(top_k=top_k, inference_seconds=elapsed)
