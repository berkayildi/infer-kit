"""Load the model and run image classification."""

import io
import queue
import threading
import time
from concurrent.futures import CancelledError, Future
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
    batch_size: int = 1
    # 0 for the first request of a batch, so per-batch metrics count each forward pass once
    batch_index: int = 0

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


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

NORMALIZE = v2.Compose(
    [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def build_transform(config: ModelConfig) -> v2.Compose:
    """Return the full preprocessing that the model expects."""
    return v2.Compose([resize_transform(config), NORMALIZE])


class Predictor:
    """Wrap a torchvision classifier with preprocessing, dynamic batching and top-k output."""

    def __init__(self, config: ModelConfig, max_batch_size: int = 1, batch_wait_ms: float = 0):
        self.config = config
        self.max_batch_size = max_batch_size
        self.batch_wait = batch_wait_ms / 1000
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
        self._queue: queue.Queue[tuple[bytes, Future] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        # Not a daemon: torch aborts the process if a daemon thread is in it at exit
        self._thread = threading.Thread(target=self._run, name="inference")
        self._thread.start()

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
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise PredictorClosedError("predictor is closed")
            self._queue.put((data, future))
        try:
            return future.result()
        except CancelledError as exc:
            raise PredictorClosedError("predictor is closed") from exc

    def close(self) -> None:
        """Stop the inference thread without waiting; queued predictions are cancelled."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    item[1].cancel()
            self._queue.put(None)

    def _next_batch(self) -> tuple[list[tuple[bytes, Future]], bool]:
        """Block for one request, then take more until the batch is full or the wait ends."""
        while True:
            try:
                first = self._queue.get(timeout=0.5)
                break
            except queue.Empty:
                # Interpreter exit waits for this thread; a missing close() must not block it
                if not threading.main_thread().is_alive():
                    return [], True
        if first is None:
            return [], True
        batch = [first]
        deadline = time.monotonic() + self.batch_wait
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            try:
                item = (
                    self._queue.get(timeout=remaining)
                    if remaining > 0
                    else self._queue.get_nowait()
                )
            except queue.Empty:
                break
            if item is None:
                return batch, True
            batch.append(item)
        return batch, False

    def _run(self) -> None:
        stop = False
        while not stop:
            batch, stop = self._next_batch()
            batch = [item for item in batch if item[1].set_running_or_notify_cancel()]
            try:
                self._predict_batch(batch)
            except Exception as exc:
                # The thread must live on, or every later predict() waits forever
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)

    def _predict_batch(self, batch: list[tuple[bytes, Future]]) -> None:
        tensors, futures = [], []
        for data, future in batch:
            try:
                tensors.append(self.transform(self._decode(data)))
                futures.append(future)
            except Exception as exc:
                future.set_exception(exc)
        if not tensors:
            return
        try:
            inputs = torch.stack(tensors).to(self.device)
            with torch.inference_mode():
                start = time.perf_counter()
                probs = torch.softmax(self.model(inputs), dim=1)
                elapsed = time.perf_counter() - start
            scores, indices = torch.topk(probs, min(self.config.top_k, probs.shape[1]), dim=1)
        except Exception as exc:
            for future in futures:
                future.set_exception(exc)
            return
        for index, (future, row_scores, row_indices) in enumerate(
            zip(futures, scores.tolist(), indices.tolist(), strict=True)
        ):
            top_k = [
                {"label": self._label(i), "score": s}
                for s, i in zip(row_scores, row_indices, strict=True)
            ]
            future.set_result(
                Prediction(
                    top_k=top_k,
                    inference_seconds=elapsed,
                    batch_size=len(futures),
                    batch_index=index,
                )
            )
