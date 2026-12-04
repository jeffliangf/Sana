#!/usr/bin/env bash
# Move the six idle Ref2VA-pool nodes (res512 jobs 150-155) to the T2V 4-step study workers. Run on h200-login.
# Each node: exclude its Ref2VA workers from the production pool and the private 512 pool (res512 kit ops.py),
# confirm both workers idle and both gateways empty, scancel the exact job after checking its node/user/launcher,
# then sbatch launch.sh. Node 048 runs one smd-e-8step worker on 18083 for the parity check (never routed).
set -euo pipefail
K=/home/jeff/sol-h3-h200/deployment/t2va-smd4-20261204
OPS=/home/jeff/sol-h3-h200/deployment/editing-lowres512-20261204/ops.py
REL=/home/jeff/sol-h3-h200/releases/20261204-t2va-smd4-0ac1ca7c546e/Sol-H3
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$K/actions.log"; }
declare -A JOB=([002]=150 [003]=151 [005]=152 [006]=153 [023]=154 [048]=155)
for n in 002 003 005 006 023 048; do
  ( cd "$(dirname "$OPS")" && python3 "$OPS" exclude-production --node "$n" && python3 "$OPS" exclude-private --node "$n" ) >> "$K/ops-exclude.log" 2>&1
done
log "excluded the 12 Ref2VA workers (18090/18091 on 002 003 005 006 023 048) from the production pool and the private 512 pool"
for i in 1 2 3; do
  python3 - <<'PY'
import json, urllib.request
tok = open("/home/jeff/sol-h3-h200/deployment/token").read().strip()
def get(url):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=10))
    except urllib.error.HTTPError as e:
        return json.loads(e.read())
for n in ("002", "003", "005", "006", "023", "048"):
    for p in (18090, 18091):
        h = get(f"http://10.2.201.{int(n)}:{p}/healthz")
        assert h.get("active_job") is None and h.get("queued") == 0, (n, p, h.get("active_job"), h.get("queued"))
for g in ("http://10.2.201.187:18080", "http://10.2.201.187:18081"):
    h = get(g + "/healthz")
    assert h.get("jobs_pending") == 0 and (h.get("storage") or {}).get("pending_writes", 0) == 0, (g, h.get("jobs_pending"), h.get("storage"))
print("idle")
PY
  sleep 3
done
log "drain confirmed: all 12 Ref2VA workers idle, both Ref2VA gateways jobs_pending 0 and pending_writes 0 for 3 polls"
for n in 002 003 005 006 023 048; do
  host=dc02-gpu-$n.internal.bigbeargpu.cloud; job=${JOB[$n]}
  detail=$(scontrol show job "$job" -o)
  [[ "$detail" == *"NodeList=$host "* && "$detail" == *"UserId=jeff("* && "$detail" == *"JobName=h3-edit512-new-$n "* ]] \
    || { log "STOP: job $job is not h3-edit512-new-$n on $host"; exit 1; }
  echo "$detail" > "$K/cancelled-$job-detail.txt"
  scancel "$job"; log "scancel $job (h3-edit512-new-$n, res512 Ref2VA workers)"
done
for n in 002 003 005 006 023 048; do
  host=dc02-gpu-$n.internal.bigbeargpu.cloud
  for t in $(seq 1 60); do [[ -z "$(squeue -h -w "$host" -o %i)" ]] && break; sleep 5; done
  [[ -z "$(squeue -h -w "$host" -o %i)" ]] || { log "STOP: $host still allocated"; exit 1; }
  profiles=smd-t2va-4step
  [[ $n == 048 ]] && profiles=smd-t2va-4step,smd-t2va-4step,smd-t2va-4step,smd-e-8step
  new=$(sbatch --parsable --partition=all --nodes=1 --ntasks=1 --cpus-per-task=160 --mem=1600G \
        --gres=gpu:nvidia_h200:8 --constraint=h200 --time=0 --requeue --chdir="$REL" \
        --output="$K/node-$n-%j.log" --job-name="h3-t2va4-$n" --nodelist="$host" "$K/launch.sh" "$REL" "$profiles")
  log "sbatch h3-t2va4-$n -> job ${new%%;*} (profiles $profiles, release $REL)"
done
