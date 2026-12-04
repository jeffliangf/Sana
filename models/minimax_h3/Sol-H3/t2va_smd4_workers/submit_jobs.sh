#!/usr/bin/env bash
# Submit the six T2V 4-step jobs (launch.sh now restores the T2V transformer first).
set -euo pipefail
K=/home/jeff/sol-h3-h200/deployment/t2va-smd4-20261204
REL=/home/jeff/sol-h3-h200/releases/20261204-t2va-smd4-0ac1ca7c546e/Sol-H3
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$K/actions.log"; }
for n in 002 003 005 006 023 048; do
  host=dc02-gpu-$n.internal.bigbeargpu.cloud
  for t in $(seq 1 60); do [[ -z "$(squeue -h -w "$host" -o %i)" ]] && break; sleep 5; done
  [[ -z "$(squeue -h -w "$host" -o %i)" ]] || { log "STOP: $host still allocated"; exit 1; }
  profiles=smd-t2va-4step
  [[ $n == 048 ]] && profiles=smd-t2va-4step,smd-t2va-4step,smd-t2va-4step,smd-e-8step
  new=$(sbatch --parsable --partition=all --nodes=1 --ntasks=1 --cpus-per-task=160 --mem=1600G \
        --gres=gpu:nvidia_h200:8 --constraint=h200 --time=0 --requeue --chdir="$REL" \
        --output="$K/node-$n-%j.log" --job-name="h3-t2va4-$n" --nodelist="$host" "$K/launch.sh" "$REL" "$profiles")
  log "sbatch h3-t2va4-$n -> job ${new%%;*} (profiles $profiles)"
done
