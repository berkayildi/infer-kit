import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load("bench")
bench_page = _load("bench_page")


def _summary(tmp_path, med, p95, rate, failed):
    path = tmp_path / f"run-{med}.json"
    metrics = {
        "http_req_duration": {"med": med, "p(95)": p95},
        "http_reqs": {"rate": rate},
        "http_req_failed": {"value": failed},
    }
    path.write_text(json.dumps({"metrics": metrics}))
    return path


def test_summarize_reads_p50_p95_rps_errors(tmp_path):
    run = bench.summarize(_summary(tmp_path, 100, 200, 9.5, 0.01))
    assert run == {"p50_ms": 100, "p95_ms": 200, "rps": 9.5, "error_rate": 0.01}


def test_median_takes_middle_values_and_worst_errors(tmp_path):
    runs = [bench.summarize(_summary(tmp_path, m, m * 2, m / 10, e)) for m, e in
            [(100, 0), (300, 0.02), (200, 0)]]  # fmt: skip
    assert bench.median(runs) == {"p50_ms": 200, "p95_ms": 400, "rps": 20, "error_rate": 0.02}


def _cell(target, replicas, batch, rps):
    median = {"p50_ms": 100, "p95_ms": 200, "rps": rps, "error_rate": 0}
    return {"target": target, "replicas": replicas, "batch": batch, "median": median,
            "peak_memory_mib": 400}  # fmt: skip


def test_page_has_one_table_per_target_and_marks_best_row():
    results = {
        "host": {
            "date": "2026-12-03",
            "commit": "abc1234",
            "host": "cpu",
            "docker_cpus": 4,
            "docker_memory_gib": 8,
            "k6": "v2",
        },  # fmt: skip
        "load": {
            "vus": 16,
            "duration": "30s",
            "runs": 3,
            "batch_wait_ms": 5,
            "plain_memory_limit": "1Gi",
        },  # fmt: skip
        "cells": [_cell("plain", 1, 1, 8), _cell("plain", 2, 1, 15), _cell("ray", 1, 4, 7)],
    }
    page = bench_page.render(results)
    assert page.startswith("<!DOCTYPE html>")
    assert page.count("<table>") == 2
    assert page.count("class=best") == 2
    assert "<td>15.00</td>" in page
