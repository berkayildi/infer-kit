"""Compares the median of k6 runs with a stored baseline and fails on a regression."""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

DEFAULT_LIMITS = {"max_p95_increase": 0.2, "max_rps_decrease": 0.15, "max_error_rate": 0.01}
REQUIRED = ("vus", "duration", "p95_ms", "rps", *DEFAULT_LIMITS)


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


def limits(baseline: dict) -> tuple[float, float]:
    """Returns the highest allowed p95 and the lowest allowed throughput."""
    return (
        baseline["p95_ms"] * (1 + baseline["max_p95_increase"]),
        baseline["rps"] * (1 - baseline["max_rps_decrease"]),
    )


def compare(result: dict, baseline: dict) -> list[str]:
    """Returns one message per failed limit."""
    max_p95, min_rps = limits(baseline)
    failures = []
    if result["p95_ms"] > max_p95:
        failures.append(f"p95_ms {result['p95_ms']:.0f} > limit {max_p95:.0f}")
    if result["rps"] < min_rps:
        failures.append(f"rps {result['rps']:.2f} < limit {min_rps:.2f}")
    if result["error_rate"] > baseline["max_error_rate"]:
        failures.append(
            f"error_rate {result['error_rate']:.4f} > limit {baseline['max_error_rate']}"
        )
    if result["label_fails"] > 0:
        failures.append(f"label_fails {result['label_fails']} > 0")
    return failures


def report(runs: list[dict], result: dict, baseline: dict | None, failures: list[str]) -> str:
    """Formats the runs, the median and the limits as a markdown table."""
    lines = ["| Run | p95 ms | req/s | errors |", "| --- | ---: | ---: | ---: |"]
    rows = [(f"run {i}", run) for i, run in enumerate(runs, 1)] + [("median", result)]
    for name, row in rows:
        lines.append(
            f"| {name} | {row['p95_ms']:.0f} | {row['rps']:.2f} | {row['error_rate']:.4f} |"
        )
    if baseline:
        max_p95, min_rps = limits(baseline)
        max_errors = baseline["max_error_rate"]
        lines.append(f"| baseline | {baseline['p95_ms']:.0f} | {baseline['rps']:.2f} | |")
        lines.append(f"| limit | <= {max_p95:.0f} | >= {min_rps:.2f} | <= {max_errors} |")
    verdict = "FAIL: " + "; ".join(failures) if failures else "PASS"
    return "\n".join(lines) + f"\n\n**{verdict}**\n"


def load_baseline(path: Path) -> tuple[dict | None, str | None]:
    """Reads the baseline; returns an error message when it is missing or incomplete."""
    if not path.exists():
        return None, f"no baseline at {path}; run make baseline on the CI runner type"
    baseline = json.loads(path.read_text())
    missing = [key for key in REQUIRED if key not in baseline]
    if missing:
        return None, f"baseline {path} has no {', '.join(missing)}"
    return baseline, None


def run_number(path: Path) -> int:
    """Sorts run-10.json after run-9.json."""
    match = re.search(r"(\d+)\D*$", path.name)
    return int(match.group(1)) if match else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--vus", type=int, required=True, help="k6 VUs of the runs")
    parser.add_argument("--duration", required=True, help="k6 duration of each run")
    parser.add_argument("--markdown", type=Path, help="Appends the report to this file")
    parser.add_argument(
        "--write-baseline", action="store_true", help="Stores the median as the new baseline"
    )
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args(argv)

    missing = [str(path) for path in args.summaries if not path.is_file()]
    if missing:
        sys.exit(f"No k6 summary at {', '.join(missing)}")
    runs = [summarize(path) for path in sorted(args.summaries, key=run_number)]
    result = median(runs)

    if args.write_baseline:
        old = json.loads(args.baseline.read_text()) if args.baseline.exists() else {}
        baseline = {**DEFAULT_LIMITS, **old, "vus": args.vus, "duration": args.duration}
        baseline.update(p95_ms=round(result["p95_ms"], 1), rps=round(result["rps"], 2))
        args.baseline.write_text(json.dumps(baseline, indent=2) + "\n")
        print(f"Wrote {args.baseline}: p95 {baseline['p95_ms']} ms, {baseline['rps']} req/s")
        return 0

    baseline, error = load_baseline(args.baseline)
    if baseline and (baseline["vus"], baseline["duration"]) != (args.vus, args.duration):
        error = (
            f"load {args.vus} VUs {args.duration} differs from baseline "
            f"{baseline['vus']} VUs {baseline['duration']}"
        )
        baseline = None
    failures = [error] if error else compare(result, baseline)
    text = report(runs, result, baseline, failures)
    print(text)
    if args.markdown:
        with args.markdown.open("a") as out:
            out.write("## Performance gate\n\n" + text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
