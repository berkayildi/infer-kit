"""Compares k6 runs of a head image with runs of a base image on the same host."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

REQUIRED = (
    "vus",
    "duration",
    "max_p95_increase",
    "max_rps_decrease",
    "max_error_rate",
    "max_p95_ms",
    "min_rps",
)


def summarize(path: Path) -> dict:
    """Reads p95, throughput, errors and wrong labels from a k6 --summary-export file."""
    data = json.loads(Path(path).read_text())
    metrics = data["metrics"]
    return {
        "p95_ms": float(metrics["http_req_duration"]["p(95)"]),
        "rps": float(metrics["http_reqs"]["rate"]),
        "error_rate": float(metrics["http_req_failed"]["value"]),
        "label_fails": int(data["root_group"]["checks"]["label is forged"]["fails"]),
    }


def median(runs: list[dict]) -> dict:
    """Takes the median p95 and throughput; errors and wrong labels take the worst run."""
    return {
        "p95_ms": statistics.median(run["p95_ms"] for run in runs),
        "rps": statistics.median(run["rps"] for run in runs),
        "error_rate": max(run["error_rate"] for run in runs),
        "label_fails": max(run["label_fails"] for run in runs),
    }


def limits(base: dict, config: dict) -> tuple[float, float]:
    """Returns the highest allowed p95 and the lowest allowed throughput."""
    return (
        base["p95_ms"] * (1 + config["max_p95_increase"]),
        base["rps"] * (1 - config["max_rps_decrease"]),
    )


def compare(head: dict, base: dict, config: dict) -> list[str]:
    """Returns one message per failed limit; the fixed floor stops small slowdowns that add up."""
    max_p95, min_rps = limits(base, config)
    failures = []
    if head["p95_ms"] > max_p95:
        failures.append(f"p95_ms {head['p95_ms']:.0f} > limit {max_p95:.0f}")
    if head["rps"] < min_rps:
        failures.append(f"rps {head['rps']:.2f} < limit {min_rps:.2f}")
    if head["p95_ms"] > config["max_p95_ms"]:
        failures.append(f"p95_ms {head['p95_ms']:.0f} > floor {config['max_p95_ms']}")
    if head["rps"] < config["min_rps"]:
        failures.append(f"rps {head['rps']:.2f} < floor {config['min_rps']}")
    if head["error_rate"] > config["max_error_rate"]:
        failures.append(f"error_rate {head['error_rate']:.4f} > limit {config['max_error_rate']}")
    if head["label_fails"] > 0:
        failures.append(f"label_fails {head['label_fails']} > 0")
    return failures


def report(results: dict[str, list[dict]], config: dict, failures: list[str]) -> str:
    """Formats the runs, the medians and the limits as a markdown table."""
    lines = ["| Run | p95 ms | req/s | errors |", "| --- | ---: | ---: | ---: |"]
    for name, runs in results.items():
        rows = [(f"{name} run {i}", run) for i, run in enumerate(runs, 1)]
        for label, row in [*rows, (f"{name} median", median(runs))]:
            lines.append(
                f"| {label} | {row['p95_ms']:.0f} | {row['rps']:.2f} | {row['error_rate']:.4f} |"
            )
    max_p95, min_rps = limits(median(results["base"]), config)
    max_errors = config["max_error_rate"]
    lines.append(f"| head limit | <= {max_p95:.0f} | >= {min_rps:.2f} | <= {max_errors} |")
    lines.append(f"| head floor | <= {config['max_p95_ms']} | >= {config['min_rps']} | |")
    verdict = "FAIL: " + "; ".join(failures) if failures else "PASS"
    return "\n".join(lines) + f"\n\n**{verdict}**\n"


def load_config(path: Path, vus: int, duration: str) -> tuple[dict | None, str | None]:
    """Reads the gate limits; returns an error when keys are missing or the load differs."""
    if not path.is_file():
        return None, f"no gate config at {path}"
    config = json.loads(path.read_text())
    missing = [key for key in REQUIRED if key not in config]
    if missing:
        return None, f"gate config {path} has no {', '.join(missing)}"
    if (config["vus"], config["duration"]) != (vus, duration):
        return None, (
            f"load {vus} VUs {duration} differs from {path}: "
            f"{config['vus']} VUs {config['duration']}"
        )
    return config, None


def run_number(path: Path) -> int:
    """Sorts run-10.json after run-9.json."""
    match = re.search(r"(\d+)\D*$", Path(path).name)
    return int(match.group(1)) if match else 0


def read_runs(paths: list[Path]) -> list[dict]:
    """Reads the k6 summaries in run order."""
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        sys.exit(f"No k6 summary at {', '.join(missing)}")
    return [summarize(path) for path in sorted(paths, key=run_number)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Load and limits")
    parser.add_argument("--vus", type=int, required=True, help="k6 VUs of the runs")
    parser.add_argument("--duration", required=True, help="k6 duration of each run")
    parser.add_argument("--markdown", type=Path, help="Appends the report to this file")
    parser.add_argument("--base", nargs="+", type=Path, required=True, help="Base image runs")
    parser.add_argument("--head", nargs="+", type=Path, required=True, help="Head image runs")
    args = parser.parse_args(argv)

    results = {"base": read_runs(args.base), "head": read_runs(args.head)}
    config, error = load_config(args.config, args.vus, args.duration)
    if error:
        text = f"**FAIL: {error}**\n"
    else:
        failures = compare(median(results["head"]), median(results["base"]), config)
        text = report(results, config, failures)
    print(text)
    if args.markdown:
        with args.markdown.open("a") as out:
            out.write("## Performance gate\n\n" + text)
    return 1 if "**FAIL" in text else 0


if __name__ == "__main__":
    sys.exit(main())
