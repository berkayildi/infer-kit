"""Compare the C++ fused normalize op with the torchvision version on one thread."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch
from torch.utils import benchmark
from torchvision import models

from infer_kit.fused_normalize import normalize_cpp, normalize_python

# (batch, side): 384 is the served size, 224 the ImageNet size, batch 8 the largest bench batch
SHAPES = [(1, 224), (1, 384), (8, 384)]


def median_ms(fn, arg, min_run_time: float) -> float:
    """Return the median call time in ms."""
    timer = benchmark.Timer(stmt="fn(x)", globals={"fn": fn, "x": arg}, num_threads=1)
    return timer.blocked_autorange(min_run_time=min_run_time).median * 1000


def forward_ms(side: int, min_run_time: float) -> float:
    """Return the median ResNet18 forward pass time for one image, for scale."""
    model = models.resnet18(num_classes=2).eval()
    x = torch.randn(1, 3, side, side)
    with torch.inference_mode():
        return median_ms(model, x, min_run_time)


def cpu_name() -> str:
    """Return the CPU model name on macOS or Linux."""
    if platform.system() == "Darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    cpuinfo = Path("/proc/cpuinfo")
    for line in cpuinfo.read_text().splitlines() if cpuinfo.exists() else []:
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.machine()


def run(min_run_time: float) -> dict:
    torch.manual_seed(0)
    rows = []
    for batch, side in SHAPES:
        x = torch.randint(0, 256, (batch, 3, side, side), dtype=torch.uint8)
        max_diff = (normalize_python(x) - normalize_cpp(x)).abs().max().item()
        py = median_ms(normalize_python, x, min_run_time)
        cpp = median_ms(normalize_cpp, x, min_run_time)
        rows.append(
            {
                "batch": batch,
                "side": side,
                "python_ms": round(py, 3),
                "cpp_ms": round(cpp, 3),
                "speedup": round(py / cpp, 2),
                "max_abs_diff": max_diff,
            }
        )
    return {
        "cpu": cpu_name(),
        "torch": torch.__version__,
        "threads": 1,
        "forward_ms_384": round(forward_ms(384, min_run_time), 1),
        "rows": rows,
    }


def table(result: dict) -> str:
    """Return the README markdown table."""
    lines = [
        "| Input | torchvision (ms) | C++ (ms) | Speedup | Max abs diff |",
        "| ----- | ---------------- | -------- | ------- | ------------ |",
    ]
    for r in result["rows"]:
        lines.append(
            f"| {r['batch']}x3x{r['side']}x{r['side']} | {r['python_ms']:.3f} | "
            f"{r['cpp_ms']:.3f} | {r['speedup']:.2f}x | {r['max_abs_diff']:.1e} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("bench/op_results.json"))
    parser.add_argument("--min-run-time", type=float, default=2.0)
    args = parser.parse_args()
    result = run(args.min_run_time)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(table(result))
    print(f"ResNet18 forward, 1x3x384x384, 1 thread: {result['forward_ms_384']} ms")


if __name__ == "__main__":
    main()
