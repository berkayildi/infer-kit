"""Show the RSS cost when the model runs on many live threads, with and without the fix."""

import sys
import threading

import torch

from infer_kit.config import load_config
from infer_kit.model import Predictor


def rss_mib() -> int:
    """Return the resident set size of this process in MiB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("VmRSS not found")


def run_on_live_threads(call, data: bytes, threads: int) -> int:
    """Run one call on each of N threads, keep them alive, and return the RSS growth."""
    base = rss_mib()
    release = threading.Event()
    workers = []
    for _ in range(threads):
        done = threading.Event()

        def work(done=done):
            call(data)
            done.set()
            release.wait()

        worker = threading.Thread(target=work)
        worker.start()
        done.wait()
        workers.append(worker)
    grown = rss_mib() - base
    release.set()
    for worker in workers:
        worker.join()
    return grown


def forward(predictor: Predictor, data: bytes) -> None:
    """Run decode, transform and the model on the calling thread."""
    inputs = predictor.transform(predictor._decode(data)).unsqueeze(0)
    with torch.inference_mode():
        predictor.model(inputs)


def main() -> None:
    """Print the RSS growth for the raw model call and for Predictor.predict."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else "/app/configs/model.yaml"
    sample = sys.argv[2] if len(sys.argv) > 2 else "/samples/forged.jpg"
    predictor = Predictor(load_config(config_path).model)
    with open(sample, "rb") as f:
        data = f.read()
    predictor.predict(data)
    print(f"loaded: {rss_mib()} MiB")
    # Fixed path first, so the raw run's freed memory does not hide its cost
    fixed = run_on_live_threads(predictor.predict, data, 8)
    print(f"Predictor.predict from 8 live threads: {fixed:+} MiB")
    raw = run_on_live_threads(lambda d: forward(predictor, d), data, 8)
    print(f"model on 8 live threads: {raw:+} MiB ({raw / 8:+.0f} MiB per thread)")
    predictor.close()


if __name__ == "__main__":
    main()
