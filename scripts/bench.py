"""Runs k6 on the plain Deployment and Ray Serve for each replica count and batch size."""

import argparse
import json
import platform
import signal
import statistics
import subprocess
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import yaml

NS = "infer-kit"
PROM = (
    "/api/v1/namespaces/monitoring/services/http:monitoring-kube-prometheus-prometheus:9090/proxy"
)
API_LABEL = "app.kubernetes.io/component=api"
RAY = "rayservice/infer-kit-ray"
# Each image in a batch adds about 70 MiB; plain pods get the Ray worker limit in every cell
BENCH_MEMORY = "2Gi"
ENV_KEYS = ("INFER_KIT_MAX_BATCH_SIZE", "INFER_KIT_BATCH_WAIT_MS", "INFER_KIT_MAX_PENDING")


def sh(*args: str, check: bool = True) -> str:
    """Runs a command and returns its stdout."""
    result = subprocess.run(args, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


class Cluster:
    """Holds the kubectl context and the Prometheus query."""

    def __init__(self, context: str):
        self.context = context

    def k(self, *args: str, check: bool = True) -> str:
        return sh("kubectl", "--context", self.context, "-n", NS, *args, check=check)

    def json(self, *args: str) -> dict:
        return json.loads(self.k("get", *args, "-o", "json"))

    def peak_memory_mib(self, container: str, pods: list[str], seconds: int) -> float | None:
        """Returns the highest working set of one container in these pods over the last seconds."""
        query = (
            f'max(max_over_time(container_memory_working_set_bytes{{namespace="{NS}",'
            f'container="{container}",pod=~"{"|".join(pods)}"}}[{seconds}s]))'
        )
        raw = sh(
            "kubectl", "--context", self.context, "get", "--raw",
            f"{PROM}/api/v1/query?query={urllib.parse.quote(query)}",
            check=False,
        )  # fmt: skip
        try:
            return float(json.loads(raw)["data"]["result"][0]["value"][1]) / 2**20
        except (ValueError, KeyError, IndexError):
            return None


def summarize(path: Path) -> dict:
    """Reads p50, p95, throughput and errors from a k6 --summary-export file."""
    metrics = json.loads(path.read_text())["metrics"]
    duration = metrics["http_req_duration"]
    return {
        "p50_ms": float(duration["med"]),
        "p95_ms": float(duration["p(95)"]),
        "rps": float(metrics["http_reqs"]["rate"]),
        "error_rate": float(metrics["http_req_failed"]["value"]),
    }


def median(runs: list[dict]) -> dict:
    """Takes the median of each value; errors take the worst run."""
    out = {key: statistics.median(run[key] for run in runs) for key in ("p50_ms", "p95_ms", "rps")}
    out["error_rate"] = max(run["error_rate"] for run in runs)
    return out


def k6(url: str, vus: int, duration: str, out: Path | None) -> None:
    args = ["k6", "run", "-q", "-e", f"BASE_URL={url}", "-e", f"VUS={vus}"]
    args += ["-e", f"DURATION={duration}"]
    if out:
        args += ["--summary-export", str(out)]
    sh(*args, "loadtest/predict.js")


def host_ready(url: str, times: int = 5) -> bool:
    """Checks /health from the host; the host port fails for a short time after a rollout."""
    for _ in range(times):
        if '"ok"' not in sh("curl", "-s", "-m", "5", f"{url}/health", check=False):
            return False
        time.sleep(0.5)
    return True


def wait_for(check, what: str, timeout: int = 600) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(3)
    raise RuntimeError(f"timed out: {what}")


class Plain:
    """Sets replicas through the HPA and batching through env vars on the Deployment."""

    name, url, container = "plain", "http://localhost:8080", "api"

    def __init__(self, cluster: Cluster):
        self.c = cluster
        self.hpa = cluster.json("hpa", "infer-kit")["spec"]
        api = cluster.json("deployment", "infer-kit")["spec"]["template"]["spec"]["containers"][0]
        self.memory = api["resources"]["limits"]["memory"]

    def set_batch(self, batch: int, wait_ms: float, pending: int) -> None:
        env = [f"{ENV_KEYS[0]}={batch}", f"{ENV_KEYS[1]}={wait_ms}", f"{ENV_KEYS[2]}={pending}"]
        self.c.k("set", "env", "deployment/infer-kit", *env)
        self.c.k("set", "resources", "deployment/infer-kit", f"--limits=memory={BENCH_MEMORY}")
        self.c.k("rollout", "status", "deployment/infer-kit", "--timeout=300s")

    def set_replicas(self, replicas: int) -> None:
        patch = {"spec": {"minReplicas": replicas, "maxReplicas": replicas}}
        self.c.k("patch", "hpa", "infer-kit", "-p", json.dumps(patch))
        wait_for(
            lambda: self._pods() == (replicas, replicas) and host_ready(self.url),
            f"{replicas} ready api pods",
        )

    def pods(self) -> list[dict]:
        return self.c.json("pods", "-l", API_LABEL)["items"]

    def _pods(self) -> tuple[int, int]:
        # Terminating pods still get traffic, so they count until they are gone
        items = self.pods()
        live = [p for p in items if p["status"]["phase"] not in ("Failed", "Succeeded")]
        ready = [
            p
            for p in live
            if not p["metadata"].get("deletionTimestamp")
            and all(s["ready"] for s in p["status"].get("containerStatuses", [{"ready": False}]))
        ]
        return len(live), len(ready)

    def restore(self) -> None:
        self.c.k("set", "env", "deployment/infer-kit", *(f"{key}-" for key in ENV_KEYS))
        self.c.k("set", "resources", "deployment/infer-kit", f"--limits=memory={self.memory}")
        patch = {"spec": {k: self.hpa[k] for k in ("minReplicas", "maxReplicas")}}
        self.c.k("patch", "hpa", "infer-kit", "-p", json.dumps(patch))


class Ray:
    """Sets Serve replicas and batching env vars on the RayService, workers on its RayCluster."""

    name, url, container = "ray", "http://localhost:8081", "ray-worker"

    def __init__(self, cluster: Cluster):
        self.c = cluster
        service = cluster.json(RAY)
        self.serve_config = service["spec"]["serveConfigV2"]
        # KubeRay does not copy worker counts from the RayService to the live RayCluster
        self.raycluster = f"raycluster/{service['status']['activeServiceStatus']['rayClusterName']}"
        self.workers = cluster.json(self.raycluster)["spec"]["workerGroupSpecs"][0]["replicas"]
        self.current = self.workers
        self.batch = (1, 0, 8)
        self.env: dict | None = None

    def set_batch(self, batch: int, wait_ms: float, pending: int) -> None:
        self.batch = (batch, wait_ms, pending)

    def set_replicas(self, replicas: int) -> None:
        config = yaml.safe_load(self.serve_config)
        deployment = config["applications"][0]["deployments"][0]
        deployment["num_replicas"] = replicas
        # Above max_pending, so the app and not Ray decides when a replica is full
        deployment["max_ongoing_requests"] = self.batch[2] * 2
        env = dict(zip(ENV_KEYS, map(str, self.batch), strict=True))
        deployment["ray_actor_options"]["runtime_env"] = {"env_vars": env}
        # New env vars replace every replica; until then old replicas serve the old batch size
        old = self._replica_ids() if env != self.env else set()
        self._apply(yaml.safe_dump(config, sort_keys=False), replicas)
        self.env = env
        wait_for(lambda: self._running(replicas, old), f"{replicas} Ray Serve replicas")

    def _apply(self, serve_config: str, workers: int) -> None:
        # Add workers before replicas, and remove replicas before workers
        steps = [self._set_serve_config, self._set_workers]
        if workers > self.current:
            steps.reverse()
        for step in steps:
            step(serve_config, workers)
        self.current = workers

    def _set_serve_config(self, serve_config: str, _workers: int) -> None:
        ops = [{"op": "replace", "path": "/spec/serveConfigV2", "value": serve_config}]
        self.c.k("patch", RAY, "--type=json", "-p", json.dumps(ops))

    def _set_workers(self, _serve_config: str, workers: int) -> None:
        ops = [
            {"op": "replace", "path": f"/spec/workerGroupSpecs/0/{key}", "value": workers}
            for key in ("replicas", "minReplicas", "maxReplicas")
        ]
        self.c.k("patch", self.raycluster, "--type=json", "-p", json.dumps(ops))

    def pods(self) -> list[dict]:
        return self.c.json("pods", "-l", "ray.io/node-type=worker")["items"]

    def _running(self, replicas: int, old: set[str]) -> bool:
        status = self.c.json(RAY).get("status", {})
        app = status.get("activeServiceStatus", {}).get("applicationStatuses", {}).get(NS, {})
        if app.get("status") != "RUNNING" or status.get("pendingServiceStatus", {}).get(
            "rayClusterName"
        ):
            return False
        workers = self.pods()
        ready = [
            p for p in workers if all(s["ready"] for s in p["status"].get("containerStatuses", []))
        ]
        if len(workers) != replicas or len(ready) != replicas:
            return False
        ids = self._replica_ids()
        return len(ids) == replicas and not ids & old and host_ready(self.url)

    def _replica_ids(self) -> set[str]:
        # Counts live replica actors from the Ray state API on the head
        head = self.c.k("get", "pods", "-l", "ray.io/node-type=head", "-o", "name").split()[0]
        out = self.c.k(
            "exec", head, "--", "ray", "list", "actors", "--filter", "state=ALIVE",
            "--filter", "class_name=ServeReplica:infer-kit:InferKit", "--format", "json",
            check=False,
        )  # fmt: skip
        try:
            return {actor["actor_id"] for actor in json.loads(out)}
        except (ValueError, KeyError, TypeError):
            return {"unknown"}

    def restore(self) -> None:
        self._apply(self.serve_config, self.workers)


def restarts(pods: list[dict]) -> int:
    return sum(s["restartCount"] for p in pods for s in p["status"].get("containerStatuses", []))


def run_cell(target, args, replicas: int, batch: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    k6(target.url, args.vus, args.warmup, None)
    pods = target.pods()
    start = time.monotonic()
    runs = []
    for i in range(1, args.runs + 1):
        path = out / f"run-{i}.json"
        k6(target.url, args.vus, args.duration, path)
        runs.append(summarize(path))
    # The window starts after the warm-up, so the previous cell's peak does not count
    seconds = int(time.monotonic() - start)
    after = {p["metadata"]["name"]: p for p in target.pods()}
    names = [p["metadata"]["name"] for p in pods]
    restarted = restarts([after[n] for n in names if n in after]) - restarts(pods)
    return {
        "target": target.name,
        "replicas": replicas,
        "batch": batch,
        "runs": runs,
        "median": median(runs),
        "peak_memory_mib": target.c.peak_memory_mib(target.container, names, seconds),
        # An OOM kill restarts a container; such a row measures the limit, not the batch
        "restarts": restarted + len([n for n in names if n not in after]),
    }


def host_info(context: str) -> dict:
    cpu = sh("sysctl", "-n", "machdep.cpu.brand_string", check=False).strip()
    docker = sh("docker", "info", "--format", "{{.NCPU}} {{.MemTotal}}", check=False).split()
    return {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        # -dirty marks a run on code that differs from the commit
        "commit": sh("git", "rev-parse", "--short", "HEAD").strip()
        + ("-dirty" if sh("git", "status", "--porcelain", "--untracked-files=no").strip() else ""),
        "host": f"{cpu or platform.processor()} ({platform.machine()})",
        "docker_cpus": int(docker[0]) if docker else None,
        "docker_memory_gib": round(int(docker[1]) / 2**30, 1) if len(docker) > 1 else None,
        "k6": (sh("k6", "version", check=False).split() or [None, None])[1],
        "context": context,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="kind-infer-kit")
    parser.add_argument("--targets", default="plain,ray")
    parser.add_argument("--plain-replicas", default="1,2,3")
    parser.add_argument("--ray-replicas", default="1,2")
    parser.add_argument("--batches", default="1,2,4,8")
    parser.add_argument("--batch-wait-ms", type=float, default=5)
    parser.add_argument("--vus", type=int, default=16)
    parser.add_argument("--duration", default="30s")
    parser.add_argument("--warmup", default="10s")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("build/bench"))
    parser.add_argument("--results", type=Path, default=Path("bench/results.json"))
    args = parser.parse_args()

    # SIGTERM runs the finally blocks, so an interrupted run restores the cluster
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    ints = lambda text: [int(x) for x in text.split(",")]  # noqa: E731
    cluster = Cluster(args.context)
    results = {
        "host": host_info(args.context),
        "load": {
            "vus": args.vus,
            "duration": args.duration,
            "runs": args.runs,
            "batch_wait_ms": args.batch_wait_ms,
            "plain_memory_limit": BENCH_MEMORY,
        },
        "cells": [],
    }
    targets = args.targets.split(",")
    if args.results.is_file():
        # A partial rerun keeps the cells of the other targets
        old = json.loads(args.results.read_text())["cells"]
        results["cells"] = [c for c in old if c["target"] not in targets]
    replicas_of = {"plain": ints(args.plain_replicas), "ray": ints(args.ray_replicas)}
    for name in targets:
        target = {"plain": Plain, "ray": Ray}[name](cluster)
        try:
            for batch in ints(args.batches):
                # max_pending equals the VUs, so a full queue never returns 503
                target.set_batch(batch, args.batch_wait_ms, args.vus)
                for replicas in replicas_of[name]:
                    target.set_replicas(replicas)
                    print(f"{name} replicas={replicas} batch={batch}", flush=True)
                    cell = run_cell(
                        target, args, replicas, batch, args.out / f"{name}-r{replicas}-b{batch}"
                    )
                    m = cell["median"]
                    print(
                        f"  p50 {m['p50_ms']:.0f} ms  p95 {m['p95_ms']:.0f} ms  "
                        f"{m['rps']:.2f} req/s  errors {m['error_rate']:.4f}  "
                        f"peak {cell['peak_memory_mib'] or 0:.0f} MiB  "
                        f"restarts {cell['restarts']}",
                        flush=True,
                    )
                    results["cells"].append(cell)
                    args.results.parent.mkdir(parents=True, exist_ok=True)
                    args.results.write_text(json.dumps(results, indent=2) + "\n")
        finally:
            target.restore()
    return 0


if __name__ == "__main__":
    sys.exit(main())
