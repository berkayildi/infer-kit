import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "perf_gate", Path(__file__).parents[1] / "scripts" / "perf_gate.py"
)
perf_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf_gate)

BASELINE = {
    "vus": 4,
    "duration": "60s",
    "p95_ms": 500.0,
    "rps": 10.0,
    "max_p95_increase": 0.2,
    "max_rps_decrease": 0.15,
    "max_error_rate": 0.01,
}
LOAD = ["--vus", "4", "--duration", "60s"]
OK = {"p95_ms": 500.0, "rps": 10.0, "error_rate": 0.0, "label_fails": 0}


def _summary(tmp_path, name, p95, rps, failed=0.0, label_fails=0):
    path = tmp_path / f"{name}.json"
    checks = {
        "status is 200": {"name": "status is 200", "passes": 100, "fails": 0},
        "label is forged": {"name": "label is forged", "passes": 100, "fails": label_fails},
    }
    path.write_text(
        json.dumps(
            {
                "root_group": {"checks": checks},
                "metrics": {
                    "http_req_duration": {"p(95)": p95, "med": p95 / 2},
                    "http_reqs": {"count": int(rps * 60), "rate": rps},
                    "http_req_failed": {"value": failed},
                },
            }
        )
    )
    return path


def _baseline(tmp_path, **changes):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({**BASELINE, **changes}))
    return str(path)


def test_summarize_reads_k6_summary_export(tmp_path):
    result = perf_gate.summarize(_summary(tmp_path, "a", 480.0, 9.5, failed=0.01, label_fails=2))
    assert result == {"p95_ms": 480.0, "rps": 9.5, "error_rate": 0.01, "label_fails": 2}


def test_median_of_speed_and_worst_run_of_errors():
    runs = [
        {"p95_ms": 900.0, "rps": 10.0, "error_rate": 0.0, "label_fails": 0},
        {"p95_ms": 500.0, "rps": 4.0, "error_rate": 0.01, "label_fails": 0},
        {"p95_ms": 510.0, "rps": 9.0, "error_rate": 0.0, "label_fails": 2},
    ]
    assert perf_gate.median(runs) == {
        "p95_ms": 510.0,
        "rps": 9.0,
        "error_rate": 0.01,
        "label_fails": 2,
    }


def test_compare_passes_inside_tolerance():
    result = {"p95_ms": 599.0, "rps": 8.6, "error_rate": 0.01, "label_fails": 0}
    assert perf_gate.compare(result, BASELINE) == []


@pytest.mark.parametrize(
    ("change", "metric"),
    [
        ({"p95_ms": 601.0}, "p95_ms"),
        ({"rps": 8.4}, "rps"),
        ({"error_rate": 0.011}, "error_rate"),
        ({"label_fails": 1}, "label_fails"),
    ],
)
def test_compare_fails_each_regression(change, metric):
    failures = perf_gate.compare({**OK, **change}, BASELINE)
    assert len(failures) == 1
    assert failures[0].startswith(metric)


def test_main_fails_on_slow_runs(tmp_path, capsys):
    runs = [str(_summary(tmp_path, f"r{i}", 800.0, 6.0)) for i in range(3)]
    assert perf_gate.main(["--baseline", _baseline(tmp_path), *LOAD, *runs]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_passes_on_runs_like_the_baseline(tmp_path, capsys):
    runs = [str(_summary(tmp_path, f"r{i}", 505.0 + i, 9.9)) for i in range(3)]
    assert perf_gate.main(["--baseline", _baseline(tmp_path), *LOAD, *runs]) == 0
    assert "PASS" in capsys.readouterr().out


def test_main_fails_without_baseline(tmp_path, capsys):
    runs = [str(_summary(tmp_path, "r1", 500.0, 10.0))]
    assert perf_gate.main(["--baseline", str(tmp_path / "none.json"), *LOAD, *runs]) == 1
    assert "no baseline" in capsys.readouterr().out


def test_main_fails_on_incomplete_baseline(tmp_path, capsys):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"max_p95_increase": 0.2}))
    runs = [str(_summary(tmp_path, "r1", 500.0, 10.0))]
    assert perf_gate.main(["--baseline", str(path), *LOAD, *runs]) == 1
    assert "has no vus" in capsys.readouterr().out


def test_main_fails_when_load_differs_from_baseline(tmp_path, capsys):
    runs = [str(_summary(tmp_path, "r1", 100.0, 20.0))]
    load = ["--vus", "1", "--duration", "60s"]
    assert perf_gate.main(["--baseline", _baseline(tmp_path), *load, *runs]) == 1
    assert "differs from baseline" in capsys.readouterr().out


def test_main_exits_on_missing_summary(tmp_path):
    with pytest.raises(SystemExit, match="No k6 summary"):
        perf_gate.main(["--baseline", _baseline(tmp_path), *LOAD, str(tmp_path / "run-*.json")])


def test_write_baseline_creates_file_with_default_limits(tmp_path):
    path = tmp_path / "baseline.json"
    runs = [str(_summary(tmp_path, f"r{i}", 700.0, 7.0)) for i in range(3)]
    assert perf_gate.main(["--baseline", str(path), "--write-baseline", *LOAD, *runs]) == 0
    written = json.loads(path.read_text())
    assert written == {**perf_gate.DEFAULT_LIMITS, "vus": 4, "duration": "60s"} | {
        "p95_ms": 700.0,
        "rps": 7.0,
    }


def test_write_baseline_keeps_custom_limits(tmp_path):
    path = _baseline(tmp_path, max_p95_increase=0.3)
    runs = [str(_summary(tmp_path, "r1", 700.0, 7.0))]
    perf_gate.main(["--baseline", path, "--write-baseline", *LOAD, *runs])
    assert json.loads(Path(path).read_text())["max_p95_increase"] == 0.3


def test_runs_sort_by_number(tmp_path):
    runs = [str(_summary(tmp_path, f"run-{i}", 100.0 * i, 10.0)) for i in (10, 2, 1)]
    text = perf_gate.report(
        [perf_gate.summarize(p) for p in sorted(map(Path, runs), key=perf_gate.run_number)],
        OK,
        None,
        [],
    )
    assert text.index("| run 1 | 100 |") < text.index("| run 3 | 1000 |")


def test_main_writes_markdown_summary(tmp_path):
    report = tmp_path / "summary.md"
    runs = [str(_summary(tmp_path, f"r{i}", 500.0, 10.0)) for i in range(3)]
    perf_gate.main(["--baseline", _baseline(tmp_path), "--markdown", str(report), *LOAD, *runs])
    text = report.read_text()
    assert "| p95 ms |" in text
    assert "run 3" in text
