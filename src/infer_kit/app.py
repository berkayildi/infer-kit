"""FastAPI application with predict, health and metrics endpoints."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from infer_kit.config import Config
from infer_kit.metrics import Metrics
from infer_kit.model import InvalidImageError, Predictor

logger = logging.getLogger("infer_kit")

TRACKED_ENDPOINTS = {"/predict", "/health"}


def create_app(config: Config) -> FastAPI:
    """Build the FastAPI app for one config."""
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = Predictor(config.model)
        logger.info(
            "model loaded: %s weights=%s checkpoint=%s labels=%s",
            config.model.name,
            config.model.weights,
            config.model.checkpoint,
            config.model.labels,
        )
        yield

    app = FastAPI(title="infer-kit", lifespan=lifespan)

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
        limit = config.server.max_upload_bytes
        too_large = HTTPException(status_code=413, detail=f"upload exceeds {limit} bytes")
        if int(request.headers.get("content-length") or 0) > limit:
            raise too_large
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise too_large
        try:
            result = await run_in_threadpool(request.app.state.predictor.predict, data)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        metrics.inference.observe(result.inference_seconds)
        return {
            "label": result.top_k[0]["label"],
            "score": result.top_k[0]["score"],
            "top_k": result.top_k,
            "inference_ms": round(result.inference_seconds * 1000, 3),
        }

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
