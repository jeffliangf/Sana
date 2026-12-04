#!/usr/bin/env bash
# Daily H3 worker disk cleanup (README.md). h3-disk-cleanup.timer runs "run.sh apply" on the gateway VM at 03:30 UTC.
# For each node it runs cleanup.py there through Slurm: inside our running job on that node when there is one
# (srun --overlap), otherwise as a short CPU-only job. Nodes run in parallel; each writes runs/<UTC>-<mode>/<host>.txt
# and a manifest, and adds one line to actions.log.
# Usage: run.sh [dryrun|apply] [node ...]     (default: apply on every node in NODES)
set -u
C=$(cd "$(dirname "$0")" && pwd)
GATEWAY_HOST=VM-187-Konsttech
# The H200 nodes our workers use. Update it with the fleet (DEPLOYMENT.md); a node without our output root is a no-op.
NODES=(002 003 005 006 023 048)
mode=${1:-apply}
[ $# -gt 0 ] && shift
case $mode in dryrun) flag= ;; apply) flag=--apply ;; *) echo "usage: $0 [dryrun|apply] [node ...]" >&2; exit 2 ;; esac
[ $# -gt 0 ] && NODES=("$@")
# ~/.config/systemd/user is on the shared /home: other hosts' user managers see the timer too.
[ "$(hostname -s)" = "$GATEWAY_HOST" ] || { echo "run.sh runs on $GATEWAY_HOST only" >&2; exit 2; }
exec 9>"/run/user/$(id -u)/h3-disk-cleanup.lock"  # host-local lock
flock -n 9 || { echo "another cleanup run holds the lock" >&2; exit 1; }
stamp=$(date -u +%Y%m%dT%H%M%SZ)
dir=$C/runs/$stamp-$mode
mkdir -p "$dir"

run_node() {
  local host=dc02-gpu-$1 log job via code
  local fqdn=$host.internal.bigbeargpu.cloud
  local -a route
  log=$dir/$host.txt
  job=$(squeue -h -u "$(id -un)" -t R -w "$fqdn" -o %i 2>/dev/null | head -1)
  if [ -n "$job" ]; then
    route=(--jobid="$job" --overlap) via="in job $job"
  else  # no allocation of ours on the node (e.g. Slurm lost it while the workers kept serving)
    route=(-w "$fqdn" -J h3-disk-cleanup -t 30 --immediate=300) via="own job"
  fi
  srun "${route[@]}" -N1 -n1 -c8 --mem=8G python3 "$C/cleanup.py" $flag --manifest "$dir/$host-manifest.jsonl.gz" \
    > "$log" 2>&1 < /dev/null
  code=$?
  echo "exit=$code" >> "$log"
  echo "$(date -u +%FT%TZ) $mode $host ($via): $(grep -E ' (APPLY|DRY RUN) ' "$log" | tail -1)" \
    "| $(grep -E '^spot check' "$log" | cut -d';' -f1 | tail -1) | exit=$code" >> "$C/actions.log"
  return $code
}

pids=()
for node in "${NODES[@]}"; do run_node "$node" & pids+=($!); sleep 2; done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=$((failed + 1)); done
echo "$(date -u +%FT%TZ) run $stamp-$mode finished: ${#NODES[@]} nodes, $failed failed" >> "$C/actions.log"
[ "$failed" -eq 0 ]
