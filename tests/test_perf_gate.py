import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "perf_gate", Path(__file__).parents[1] / "scripts" / "perf_gate.py"
)
perf_gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf_gate)

CONFIG = {
    "vus": 4,
    "duration": "60s",
    "max_p95_increase": 0.2,
    "max_rps_decrease": 0.15,
    "max_error_rate": 0.01,
    "max_p95_ms": 1000.0,
    "min_rps": 5.0,
}
LOAD = ["--vus", "4", "--duration", "60s"]
BASE = {"p95_ms": 500.0, "rps": 10.0, "error_rate": 0.0, "label_fails": 0}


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
    return str(path)


def _config(tmp_path, **changes):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({**CONFIG, **changes}))
    return str(path)


def _runs(tmp_path, prefix, p95, rps, count=3):
    return [_summary(tmp_path, f"{prefix}-run-{i}", p95, rps) for i in range(1, count + 1)]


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
    head = {"p95_ms": 599.0, "rps": 8.6, "error_rate": 0.01, "label_fails": 0}
    assert perf_gate.compare(head, BASE, CONFIG) == []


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
    failures = perf_gate.compare({**BASE, **change}, BASE, CONFIG)
    assert len(failures) == 1
    assert failures[0].startswith(metric)


def test_compare_fails_below_the_fixed_floor():
    base = {**BASE, "p95_ms": 950.0, "rps": 5.5}
    head = {**BASE, "p95_ms": 1010.0, "rps": 4.9}
    assert [f.split()[0] for f in perf_gate.compare(head, base, CONFIG)] == ["p95_ms", "rps"]
    assert all("floor" in f for f in perf_gate.compare(head, base, CONFIG))


def test_main_fails_on_slow_head(tmp_path, capsys):
    base = _runs(tmp_path, "base", 500.0, 10.0)
    head = _runs(tmp_path, "head", 800.0, 6.0)
    argv = ["--config", _config(tmp_path), *LOAD, "--base", *base, "--head", *head]
    assert perf_gate.main(argv) == 1
    assert "FAIL" in capsys.readouterr().out


def test_main_passes_on_head_like_base(tmp_path, capsys):
    base = _runs(tmp_path, "base", 500.0, 10.0)
    head = _runs(tmp_path, "head", 520.0, 9.8)
    argv = ["--config", _config(tmp_path), *LOAD, "--base", *base, "--head", *head]
    assert perf_gate.main(argv) == 0
    assert "PASS" in capsys.readouterr().out


def test_main_compares_with_base_measured_on_the_same_host(tmp_path):
    # A slow host slows both images; the ratio stays inside the limits
    base = _runs(tmp_path, "base", 800.0, 7.0)
    head = _runs(tmp_path, "head", 810.0, 7.0)
    argv = ["--config", _config(tmp_path), *LOAD, "--base", *base, "--head", *head]
    assert perf_gate.main(argv) == 0


def test_main_fails_on_incomplete_config(tmp_path, capsys):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"max_p95_increase": 0.2}))
    runs = _runs(tmp_path, "r", 500.0, 10.0, count=1)
    assert perf_gate.main(["--config", str(path), *LOAD, "--base", *runs, "--head", *runs]) == 1
    assert "has no vus" in capsys.readouterr().out


def test_main_fails_when_load_differs_from_config(tmp_path, capsys):
    runs = _runs(tmp_path, "r", 100.0, 20.0, count=1)
    load = ["--vus", "1", "--duration", "60s"]
    argv = ["--config", _config(tmp_path), *load, "--base", *runs, "--head", *runs]
    assert perf_gate.main(argv) == 1
    assert "differs from" in capsys.readouterr().out


def test_main_fails_on_missing_config_in_summary(tmp_path):
    report = tmp_path / "summary.md"
    runs = _runs(tmp_path, "r", 500.0, 10.0, count=1)
    argv = ["--config", str(tmp_path / "none.json"), *LOAD, "--markdown", str(report)]
    assert perf_gate.main([*argv, "--base", *runs, "--head", *runs]) == 1
    assert "no gate config" in report.read_text()


def test_main_exits_on_missing_summary(tmp_path):
    runs = _runs(tmp_path, "r", 500.0, 10.0, count=1)
    missing = str(tmp_path / "run-*.json")
    with pytest.raises(SystemExit, match="No k6 summary"):
        perf_gate.main(["--config", _config(tmp_path), *LOAD, "--base", *runs, "--head", missing])


def test_runs_sort_by_number(tmp_path):
    paths = [Path(_summary(tmp_path, f"run-{i}", 100.0 * i, 10.0)) for i in (10, 2, 1)]
    ordered = sorted(paths, key=perf_gate.run_number)
    assert [p.name for p in ordered] == ["run-1.json", "run-2.json", "run-10.json"]


def test_main_writes_markdown_summary(tmp_path):
    report = tmp_path / "summary.md"
    base = _runs(tmp_path, "base", 500.0, 10.0)
    head = _runs(tmp_path, "head", 500.0, 10.0)
    argv = ["--config", _config(tmp_path), *LOAD, "--markdown", str(report)]
    perf_gate.main([*argv, "--base", *base, "--head", *head])
    text = report.read_text()
    assert "| p95 ms |" in text
    assert "| head run 3 |" in text
    assert "| base median |" in text
