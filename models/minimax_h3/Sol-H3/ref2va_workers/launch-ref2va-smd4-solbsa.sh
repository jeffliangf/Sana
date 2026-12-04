#!/usr/bin/env bash
# SMD-MiniMax-H3-Ref2VA-4step on an H200 node with SOL/BSA sparse attention (2026-12-04), for the user's eval-200
# comparison of the 4-step and 8-step SMD Ref2VA students with sol_bsa: ref2va-solbsa-20261203's
# launch-ref2va-solbsa.sh with two functional changes, H3_ADAPTER_PROFILE=smd-ref2va-4step (was smd-ref2va-8step)
# and release 20261204-ref2va-smd4-8689e2b37868 (= 20261124-ref2va-av-0ecc04708fcc plus that profile). Same GPUs per
# worker, weight sharding, sol_bsa, H3_GATE_FAILURE=off (no dense fallback), ports 18090+ and registry
# deployment/<host>-p<port>. The node's Ref2VA root must hold the 4-step LoRA (stage_smd4_lora.py); the preflight
# checks it.
# Usage (sbatch arguments): launch-ref2va-smd4-solbsa.sh <base port 18090+> <GPUs per worker 2|4> <weight sharding 0|1>
set -euo pipefail
umask 077
port=${1:-}; group=${2:-}; sharding=${3:-}
[[ "$port" =~ ^18[0-9]{3}$ && "$port" -ge 18090 && "$group" == [24] && "$sharding" == [01] ]] || {
    echo 'usage: launch-ref2va.sh <base port 18090+> <GPUs per worker 2|4> <weight sharding 0|1>' >&2; exit 1; }
here=/home/jeff/sol-h3-h200/deployment/ref2va-smd4-solbsa-20261204
export H3_DEPLOY_ROOT=/home/jeff/sol-h3-h200
export H3_LOCAL_ROOT=/var/tmp/jeff-sol-h3
export H3_VENV="$H3_LOCAL_ROOT/sol-h3-venv"
export H3_CHECKPOINT_ROOT="$H3_LOCAL_ROOT/sol-h3-checkpoints-ref2va"
export H3_CODE_DIR=/home/jeff/sol-h3-h200/releases/20261204-ref2va-smd4-8689e2b37868/Sol-H3
export H3_GPU_TYPE=H200 H3_GPUS_PER_WORKER=$group H3_BASE_PORT=$port H3_WEIGHT_SHARDING=$sharding
export H3_ASYNC_PUBLICATION=1 H3_ADAPTER_PROFILE=smd-ref2va-4step H3_ATTENTION_BACKEND=sol_bsa H3_GATE_FAILURE=off
H3_BIND_HOST=$(getent hosts "$(hostname -s)" | awk '{print $1; exit}')
[[ "$H3_BIND_HOST" == 10.2.201.* ]] || { echo "Unexpected address for $(hostname -s): '$H3_BIND_HOST'" >&2; exit 1; }
export H3_BIND_HOST
echo "$(date -u +%FT%TZ) node $(hostname) job $SLURM_JOB_ID ports from $port, $group GPUs/worker, sharding $sharding, profile $H3_ADAPTER_PROFILE, attention $H3_ATTENTION_BACKEND, code $H3_CODE_DIR"
python3 "$here/preflight-ref2va.py"
exec bash "$H3_CODE_DIR/deploy_node.sh"
