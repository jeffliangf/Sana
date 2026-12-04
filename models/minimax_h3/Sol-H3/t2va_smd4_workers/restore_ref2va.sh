#!/usr/bin/env bash
# Put the six H200 nodes back on the Ref2VA res512 workers after the T2V/I2V study (run on h200-login).
# 1. the private T2V gateway must be idle; 2. cancel the six T2V jobs (188-193, checked by name and user);
# 3. wait until no worker process and no GPU memory remain; 4. delete the T2V transformer restored today
#    (62 GB; the nodes had ~90 GB free before, ~29-40 GB with it; the staging copy remains);
# 5. ops.py submit-new / wait-new per node (res512 release, ports 18090/18091, still excluded from production);
# 6. fresh smoke render on all 12 workers at 512 and 768; 7. only if all pass: admit-production per node with the
#    release's validation evidence. The private 512 gateway stays stopped and is not re-admitted.
set -euo pipefail
K=/home/jeff/sol-h3-h200/deployment/t2va-smd4-20261204
OPS=/home/jeff/sol-h3-h200/deployment/editing-lowres512-20261204
NODES=(002 003 005 006 023 048)
declare -A JOB=([002]=188 [003]=189 [005]=190 [006]=191 [023]=192 [048]=193)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$K/actions.log"; }
TOKEN=$(cat /home/jeff/sol-h3-h200/t2va-smd4-20261204/deployment/token)
h=$(curl -s --noproxy '*' -m 10 -H "Authorization: Bearer $TOKEN" http://10.2.201.187:18082/healthz)
python3 -c "import json,sys; h=json.loads(sys.argv[1]); assert h['jobs_pending']==0 and h['storage']['pending_writes']==0, h" "$h"
log "restore: T2V gateway idle (jobs_pending 0, pending_writes 0)"
for n in "${NODES[@]}"; do
  j=${JOB[$n]}; d=$(scontrol show job "$j" -o)
  [[ "$d" == *"JobName=h3-t2va4-$n "* && "$d" == *"UserId=jeff("* ]] || { log "job $j is not h3-t2va4-$n of jeff; stop"; exit 1; }
  scancel "$j"; log "scancel $j (h3-t2va4-$n)"
done
for n in "${NODES[@]}"; do
  for i in $(seq 1 40); do
    squeue -h -w "dc02-gpu-$n.internal.bigbeargpu.cloud" -o %i | grep -q . || break; sleep 6
  done
  out=$(srun -w "dc02-gpu-$n.internal.bigbeargpu.cloud" -N1 -n1 -c1 -t 5 -J h3-restore-check bash -c '
    echo procs $(pgrep -u jeff -fc "[s]erve_node|[t]orchrun"); T=/var/tmp/jeff-sol-h3/sol-h3-checkpoints/MiniMax-H3/transformer
    if [ -f "$T/config.json" ] && [ "$(pgrep -u jeff -fc "[s]erve_node|[t]orchrun")" = 0 ]; then rm -rf "$T"; echo removed; fi
    df -h /var/tmp | tail -1' 2>&1 | tail -3)
  log "node $n: $(echo $out | tr '\n' ' ')"
  [[ "$out" == *"procs 0"* ]] || { log "node $n still has worker processes; stop"; exit 1; }
done
for n in "${NODES[@]}"; do python3 "$OPS/ops.py" submit-new --node "$n" | tee -a "$K/actions.log"; done
for n in "${NODES[@]}"; do python3 "$OPS/ops.py" wait-new --node "$n" --timeout 2400 | tee -a "$K/actions.log"; done
python3 "$K/smoke_ref2va.py" "$K/ref2va-restore-smoke.json" "${NODES[@]}" | tee -a "$K/actions.log" | tail -1 | grep -q ALL_PASSED \
  || { log "fresh smoke failed; nodes stay excluded from production"; exit 1; }
for n in "${NODES[@]}"; do
  e="$OPS/state/smoke-512/node-$n-validation.json"; [[ -f "$e" ]] || e="$OPS/state/node$n-validation.json"
  python3 "$OPS/ops.py" admit-production --node "$n" --mode new --evidence "$e" | tee -a "$K/actions.log"
done
log "restore complete: 12 Ref2VA res512 workers re-admitted to production (fresh smoke $K/ref2va-restore-smoke.json)"
