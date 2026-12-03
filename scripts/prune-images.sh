#!/usr/bin/env bash
# Deletes old infer-kit content tags on the host and the kind node; keeps the given tags
set -euo pipefail

cluster=$1
shift
keep=" $* infer-kit:dev infer-kit-ray:dev "

for ref in $(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^infer-kit(-ray)?:[0-9a-f]{12}$' || true); do
  [[ $keep == *" $ref "* ]] || docker rmi "$ref" >/dev/null
done

# Images of running pods fail to delete; that is expected
node=$cluster-control-plane
for ref in $(docker exec "$node" crictl images -o json \
  | python3 -c 'import json,sys;[print(t) for i in json.load(sys.stdin)["images"] for t in i["repoTags"]]' \
  | sed 's|^docker.io/library/||' | grep -E '^infer-kit(-ray)?:[0-9a-f]{12}$' || true); do
  [[ $keep == *" $ref "* ]] || docker exec "$node" crictl rmi "docker.io/library/$ref" >/dev/null 2>&1 || true
done
