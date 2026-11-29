#!/usr/bin/env bash
# Print the cgroup v2 directory of the api container in the newest infer-kit pod
set -euo pipefail

NODE="${NODE:-infer-kit-control-plane}"
cid=$(docker exec "$NODE" crictl ps --name api --state running -q | head -1)
if [ -z "$cid" ]; then
  echo "no running api container on $NODE" >&2
  exit 1
fi
docker exec "$NODE" find /sys/fs/cgroup/kubelet.slice -type d -name "cri-containerd-${cid}.scope"
