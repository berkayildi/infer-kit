"""FastAPI application with predict, health and metrics endpoints."""

import json
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from infer_kit.config import Config
from infer_kit.metrics import Metrics
from infer_kit.model import InvalidImageError, Predictor, PredictorClosedError

logger = logging.getLogger("infer_kit")

TRACKED_ENDPOINTS = {"/predict", "/health"}
# Room for multipart boundaries and part headers on top of the file limit
MULTIPART_OVERHEAD = 64 * 1024


class _BodyTooLarge(Exception):
    pass


class BodySizeLimit:
    """Reject request bodies over a byte limit before form parsing spools them to disk."""

    def __init__(self, app, limit: int):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None:
            try:
                too_large = int(length) > self.limit
            except ValueError:
                await self._reject(send, 400, "invalid content-length")
                return
            if too_large:
                await self._reject(send, 413, f"body exceeds {self.limit} bytes")
                return

        received, started = 0, False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    raise _BodyTooLarge
            return message

        async def tracked_send(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except _BodyTooLarge:
            if not started:
                await self._reject(send, 413, f"body exceeds {self.limit} bytes")

    @staticmethod
    async def _reject(send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def create_app(config: Config) -> FastAPI:
    """Build the FastAPI app for one config."""
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = Predictor(
            config.model,
            max_batch_size=config.server.max_batch_size,
            batch_wait_ms=config.server.batch_wait_ms,
        )
        logger.info(
            "model loaded: %s weights=%s checkpoint=%s labels=%s",
            config.model.name,
            config.model.weights,
            config.model.checkpoint,
            config.model.labels,
        )
        logger.info(
            "batching: max_batch_size=%d batch_wait_ms=%s max_pending=%d",
            config.server.max_batch_size,
            config.server.batch_wait_ms,
            config.server.max_pending,
        )
        yield
        app.state.predictor.close()

    app = FastAPI(title="infer-kit", lifespan=lifespan)
    pending = {"count": 0}
    # Added first so it sits inside the metrics middleware and its 413s are counted
    app.add_middleware(BodySizeLimit, limit=config.server.max_upload_bytes + MULTIPART_OVERHEAD)

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        path = request.url.path
        if path not in TRACKED_ENDPOINTS:
            return await call_next(request)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.latency.labels(path).observe(time.perf_counter() - start)
            metrics.requests.labels(path, str(status)).inc()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "model": config.model.name}

    @app.post("/predict")
    async def predict(file: UploadFile, request: Request) -> dict:
        # Each waiting request holds its upload in memory, so cap how many wait
        if pending["count"] >= config.server.max_pending:
            raise HTTPException(status_code=503, detail="busy", headers={"Retry-After": "1"})
        pending["count"] += 1
        try:
            return await _predict(file, request)
        finally:
            pending["count"] -= 1

    async def _predict(file: UploadFile, request: Request) -> dict:
        limit = config.server.max_upload_bytes
        too_large = HTTPException(status_code=413, detail=f"upload exceeds {limit} bytes")
        # Content-Length counts the whole multipart body, not only the file
        if int(request.headers.get("content-length") or 0) > limit + MULTIPART_OVERHEAD:
            raise too_large
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise too_large
        try:
            result = await run_in_threadpool(request.app.state.predictor.predict, data)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PredictorClosedError as exc:
            raise HTTPException(status_code=503, detail="shutting down") from exc
        if result.batch_index == 0:
            metrics.inference.observe(result.inference_seconds)
            metrics.batch_size.observe(result.batch_size)
        return result.as_response()

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
