"""Exit 0 when /health answers on the host and port that the config sets."""

import os
import sys
import urllib.request

import yaml

WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


def health_url(path: str) -> str:
    """Return the /health URL for the server section of the config file."""
    with open(path) as f:
        server = (yaml.safe_load(f) or {}).get("server") or {}
    host = str(server.get("host", "0.0.0.0"))
    host = "127.0.0.1" if host in WILDCARD_HOSTS else host
    host = f"[{host}]" if ":" in host else host
    return f"http://{host}:{server.get('port', 8000)}/health"


def main() -> int:
    """Call /health and return the process exit code."""
    try:
        url = health_url(os.environ.get("INFER_KIT_CONFIG", "configs/model.yaml"))
        with urllib.request.urlopen(url, timeout=3) as resp:
            return 0 if resp.status == 200 else 1
    except Exception:
        return 1


if __name__ == "__main__":
    sys.exit(main())
