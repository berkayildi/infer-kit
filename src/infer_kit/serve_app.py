"""Ray Serve deployment that runs the same FastAPI app as the plain service."""

import logging
import os

from fastapi import FastAPI
from ray import serve
from ray.serve import Application

from infer_kit.app import create_app
from infer_kit.config import load_config


@serve.deployment
@serve.ingress()
class InferKit:
    """One Serve replica holds one app, one Predictor and one inference thread."""

    def __init__(self, config_path: str):
        # Replicas do not run main.py, so set up the infer_kit log lines here
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        self.config = load_config(config_path)

    def __serve_build_asgi_app__(self) -> FastAPI:
        return create_app(self.config)


def build(args: dict) -> Application:
    """Return the Serve app; the config path comes from args or INFER_KIT_CONFIG."""
    config_path = args.get("config") or os.environ.get("INFER_KIT_CONFIG", "configs/model.yaml")
    return InferKit.bind(config_path)
