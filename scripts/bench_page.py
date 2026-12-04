"""Renders bench/results.json as the static benchmark page in site/index.html."""

import argparse
import html
import json
from pathlib import Path

TARGETS = {"plain": "Plain Deployment (FastAPI, HPA)", "ray": "Ray Serve (KubeRay)"}

STYLE = """
:root { color-scheme: light dark; --fg: #1f2328; --muted: #59636e; --line: #d1d9e0;
  --head: #f6f8fa; --best: #dafbe1; }
@media (prefers-color-scheme: dark) { :root { --fg: #e6edf3; --muted: #9198a1; --line: #3d444d;
  --head: #151b23; --best: #12361f; } }
body { font: 15px/1.5 system-ui, sans-serif; color: var(--fg); max-width: 860px;
  margin: 2rem auto; padding: 0 1rem; }
h1 { font-size: 1.6rem; margin-bottom: 0.2rem; } h2 { font-size: 1.2rem; margin-top: 2rem; }
p, li { color: var(--muted); }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--line); padding: 0.35rem 0.6rem; text-align: right; }
th { background: var(--head); } th:first-child, td:first-child { text-align: left; }
tr.best td { background: var(--best); }
code { font-size: 0.9em; }
"""


def table(cells: list[dict]) -> str:
    """Returns one HTML table; the row with the highest throughput is marked."""
    best = max(cells, key=lambda c: c["median"]["rps"])
    rows = []
    for cell in sorted(cells, key=lambda c: (c["replicas"], c["batch"])):
        m = cell["median"]
        memory = cell.get("peak_memory_mib")
        rows.append(
            f"<tr{' class=best' if cell is best else ''}><td>{cell['replicas']}</td>"
            f"<td>{cell['batch']}</td><td>{m['p50_ms']:.0f}</td><td>{m['p95_ms']:.0f}</td>"
            f"<td>{m['rps']:.2f}</td><td>{m['error_rate'] * 100:.2f}%</td>"
            f"<td>{f'{memory:.0f}' if memory else 'n/a'}</td>"
            f"<td>{cell.get('restarts', 0)}</td></tr>"
        )
    head = (
        "<tr><th>Replicas</th><th>Max batch</th><th>p50 ms</th><th>p95 ms</th>"
        "<th>req/s</th><th>Errors</th><th>Peak MiB</th><th>Restarts</th></tr>"
    )
    return f"<table>{head}{''.join(rows)}</table>"


def render(results: dict) -> str:
    """Returns the full HTML page."""
    host, load = results["host"], results["load"]
    sections = []
    for target, title in TARGETS.items():
        cells = [c for c in results["cells"] if c["target"] == target]
        if cells:
            sections.append(f"<h2>{html.escape(title)}</h2>{table(cells)}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>infer-kit benchmarks</title>
<style>{STYLE}</style>
</head>
<body>
<h1>infer-kit benchmarks</h1>
<p>ResNet18 forged ID detection (384x384, CPU) on a local kind cluster.
Run on {html.escape(host["date"])} at commit <code>{html.escape(host["commit"])}</code>.</p>
{"".join(sections)}
<h2>Method</h2>
<ul>
<li>Load: k6, {load["vus"]} virtual users, one new connection per request,
{html.escape(load["duration"])} per run. Each row is the median of {load["runs"]} runs
after a warm-up run.</li>
<li>Each replica has 1 CPU and 1 torch thread. Plain pods have a
{html.escape(load["plain_memory_limit"])} memory limit. Ray workers have 2Gi.</li>
<li>Max batch is <code>server.max_batch_size</code>: the inference thread puts up to this many
queued requests in one forward pass. It waits up to {load["batch_wait_ms"]:g} ms to fill a
batch.</li>
<li>Peak MiB is the highest container working set of one replica, from Prometheus.</li>
<li>Host: {html.escape(host["host"])}. Docker VM: {host["docker_cpus"]} CPUs,
{host["docker_memory_gib"]} GiB. k6 {html.escape(str(host["k6"]))}.</li>
<li>Restarts counts container restarts during the runs, such as OOM kills.</li>
<li>Green row: highest req/s for that target.</li>
</ul>
<p>Source: <code>scripts/bench.py</code>, raw data: <code>bench/results.json</code>.
Reproduce with <code>make bench</code>.</p>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("bench/results.json"))
    parser.add_argument("--out", type=Path, default=Path("site/index.html"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(json.loads(args.results.read_text())))


if __name__ == "__main__":
    main()
