# Linux debug case: OOM kill under load

The API pod was OOM-killed under load at a 512 Mi memory limit. Each server thread that ran the model kept about 33 MiB of buffers. The fix runs every prediction on one inference thread. Peak memory under load fell from 642 Mi to 382 Mi.

## Result

| Build | Limit | Load | Peak memory | OOM kills | Throughput |
| ----- | ----- | ---- | ----------- | --------- | ---------- |
| Before fix | 1 Gi | 8 users, 60 s | 642 Mi | 0 | 8.9 req/s |
| Before fix | 512 Mi | 8 users, 60 s | 512 Mi (limit) | 4 | crash loop |
| After fix | 512 Mi | 8 users, 120 s | 382 Mi | 0 | 8.8 req/s |
| After fix, HPA 1 to 3 | 512 Mi | 8 users, 180 s | 384 Mi per pod | 0 | 19.9 req/s (3 pods) |

Throughput is per pod. One pod has 1 CPU and does about 9 predictions per second.

## Setup

- kind cluster from `make cluster-up`, one node: `infer-kit-control-plane`.
- Node kernel uses cgroup v2 (`stat -fc %T /sys/fs/cgroup` returns `cgroup2fs`).
- Load: `VUS=8 DURATION=60s k6 run loadtest/predict.js`.
- To test one pod, set the HPA to one replica:

```sh
k() { kubectl --context kind-infer-kit -n infer-kit "$@"; }
k patch hpa infer-kit --type merge -p '{"spec":{"maxReplicas":1}}'
```

## 1. Measure memory before the limit

`scripts/pod-cgroup.sh` prints the cgroup directory of the running `api` container on the node.

```sh
N=infer-kit-control-plane
CG=$(scripts/pod-cgroup.sh)
docker exec $N sh -c "cd $CG; cat memory.max memory.current memory.peak; grep -E '^(anon|file) ' memory.stat"
```

| Point | `memory.current` | `anon` | `memory.peak` |
| ----- | ---------------- | ------ | ------------- |
| Idle | 350 Mi | 340 Mi | 352 Mi |
| After 60 s of load | 514 Mi | 482 Mi | 642 Mi |

Memory grew by 290 Mi under load and did not go back down.

## 2. Cause the OOM kill

```sh
k patch deployment infer-kit --type json \
  -p '[{"op":"replace","path":"/spec/template/spec/containers/0/resources/limits/memory","value":"512Mi"}]'
VUS=8 DURATION=60s k6 run loadtest/predict.js
```

k6 result: 99.7% of checks failed. The pod went into `CrashLoopBackOff`.

```sh
k get pod <pod> -o jsonpath='{.status.containerStatuses[0].lastState.terminated}'
```

```json
{"exitCode":137,"reason":"OOMKilled", ...}
```

Exit code 137 is 128 + 9: the process received `SIGKILL`.

## 3. Find the kill in the kernel log

```sh
docker exec $N dmesg -T | grep -E "oom-kill|Memory cgroup out of memory"
```

```text
oom-kill:constraint=CONSTRAINT_MEMCG, ... task=infer-kit,pid=9369,uid=10001
Memory cgroup out of memory: Killed process 9369 (infer-kit) total-vm:2575616kB,
  anon-rss:521424kB, file-rss:111956kB, shmem-rss:0kB, UID:10001 oom_score_adj:935
```

- `CONSTRAINT_MEMCG`: the cgroup limit caused the kill, not node memory.
- `anon-rss:521424kB`: about 509 Mi of anonymous memory, at the 512 Mi limit.
- `oom_score_adj:935`: the kubelet value for a Burstable pod.

## 4. Read the cgroup counters

```sh
POD=/sys/fs/cgroup/kubelet.slice/kubelet-kubepods.slice/kubelet-kubepods-burstable.slice/kubelet-kubepods-burstable-pod<uid>.slice
docker exec $N cat $POD/memory.events
```

```text
max 290
oom 4
oom_kill 8
oom_group_kill 4
```

- `max 290`: memory use hit `memory.max` 290 times.
- `oom 4`, `oom_group_kill 4`: 4 OOM events. The kubelet sets `memory.oom.group`, so the kernel kills all processes in the container.

## 5. Trace memory syscalls with strace

Raise the limit to 1 Gi so the process lives. Install `strace` on the node and attach to the container process.

```sh
docker exec $N sh -c "apt-get update -qq && apt-get install -y -qq strace"
CID=$(docker exec $N crictl ps --name api --state running -q | head -1)
PID=$(docker exec $N crictl inspect $CID | python3 -c "import json,sys; print(json.load(sys.stdin)['info']['pid'])")
docker exec -d $N sh -c "timeout 40 strace -f -tt -p $PID -e trace=mmap,munmap,brk,mprotect -o /tmp/mem.trace"
VUS=8 DURATION=30s k6 run loadtest/predict.js
docker exec $N grep Threads /proc/$PID/status
```

- Threads went from 5 to 13. RSS went from 457 MB to 676 MB.
- Each new thread made one `mmap(NULL, 134217728, PROT_NONE, ...)`. This is a new glibc malloc arena.

## 6. Test the causes

Each test changes one thing. The direct tests run in the image with `docker run`.

| Hypothesis | Test | Result | Verdict |
| ---------- | ---- | ------ | ------- |
| glibc arenas keep freed memory | `MALLOC_ARENA_MAX=2` in the pod, 1 Gi, 120 s load | Peak 645 Mi, before 620 Mi | Rejected |
| glibc mmap threshold | `MALLOC_ARENA_MAX=1`, `MALLOC_MMAP_THRESHOLD_=131072` | Peak 657 to 658 Mi, before 683 Mi | Rejected |
| Parallel preprocessing | Decode and resize under the same lock as the model | Peak 681 Mi at 8 threads | Rejected |
| Memory per live thread that ran the model | `scripts/thread_memory.py` | +33 MiB per live thread, freed at thread exit | Confirmed |

The server runs each request in the uvicorn threadpool. The pool keeps up to 40 threads alive. Each thread that runs the model keeps about 33 MiB. The memory goes back only when the thread exits. With oneDNN disabled, each thread keeps +41 MiB, so oneDNN is not the source.

```sh
docker run --rm -e OMP_NUM_THREADS=1 -v $PWD/scripts:/scripts:ro \
  -v $PWD/loadtest/samples:/samples:ro infer-kit:dev python /scripts/thread_memory.py
```

```text
loaded: 436 MiB
Predictor.predict from 8 live threads: -10 MiB
model on 8 live threads: +265 MiB (+33 MiB per thread)
```

## 7. Fix

`Predictor` runs every prediction on one dedicated inference thread. Server threads put each request on a queue and wait for the result. The 33 MiB of buffers exist once, not once per server thread.

Decode, resize and the forward pass all run on this thread, one request at a time. On this deployment (1 CPU, `OMP_NUM_THREADS=1`) parallel work gives no extra throughput, and one request at a time bounds decode memory. A GPU or multi-CPU deployment must measure again, because there decode could overlap the forward pass.

Two limits keep the worst case inside 512 Mi:

- `model.max_image_pixels: 8000000` in `configs/model.yaml`. A 25 MP image needs about 75 MB per RGB copy. 8 concurrent 25 MP requests pushed `memory.peak` to 512 Mi; 8 concurrent 8 MP requests peaked at 501 Mi with `max 0` in `memory.events`.
- `server.max_pending: 8`. Each waiting request holds its upload of up to 10 MB. Above 8 requests in flight, the pod returns `503` with `Retry-After: 1`.

The memory limit in `deploy/k8s/deployment.yaml` is now 512 Mi.

`server.max_batch_size` stays at 1 for this limit. Each extra image in a batch adds about 70 MiB at 384x384.

## Notes

- `memory.current` includes page cache (`file`). The OOM killer acts on memory that it cannot reclaim, so check `anon`.
- A manual `kubectl set image` stays until the image content changes. `make up` with an unchanged image does not reset it. Check the image with `k get deploy infer-kit -o jsonpath='{..image}'` before a test.
