"""Run the service with uvicorn."""

import argparse
import logging
import os

import uvicorn

from infer_kit.app import create_app
from infer_kit.config import load_config


def main() -> None:
    """Parse CLI arguments and start the server."""
    parser = argparse.ArgumentParser(prog="infer-kit")
    parser.add_argument(
        "--config", default=os.environ.get("INFER_KIT_CONFIG", "configs/model.yaml")
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config(args.config)
    uvicorn.run(create_app(config), host=config.server.host, port=config.server.port)


if __name__ == "__main__":
    main()
