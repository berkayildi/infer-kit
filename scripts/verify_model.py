"""Check that a checkpoint matches the sha256 in its metrics file."""

import hashlib
import json
import sys
from pathlib import Path


def main(metrics: str, checkpoint: str) -> int:
    """Return 0 when the checkpoint hash matches the metrics file."""
    expected = json.loads(Path(metrics).read_text())["sha256"]
    path = Path(checkpoint)
    if not path.is_file():
        print(f"{checkpoint} not found; run make fetch-model")
        return 1
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        print(f"sha256 mismatch for {checkpoint}: {actual} != {expected}")
        return 1
    print(f"{checkpoint} sha256 OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
