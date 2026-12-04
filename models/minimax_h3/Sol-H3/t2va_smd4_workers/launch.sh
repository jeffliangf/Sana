#!/usr/bin/env bash
# SMD-MiniMax-H3-T2VA-4step for the T2V/I2V renderer rank-consistency study (2026-12-04): four two-GPU workers on one
# H200 node with the SMD-E training fleet's settings (deployment/smd-e-20261121/launch.sh: Sol attention, gate off,
# async publication, ports 18080-18083, /var/tmp/jeff-sol-h3, production registry root), adapter profile
# smd-t2va-4step (or one profile per worker from argument 2), and opt-in 512 rendering
# (H3_EXPERIMENTAL_SHORT_EDGES=512,768; a request without target.short_edge stays 768).
# Ports 18080-18083 are in the production pool's excluded_workers: only the private gateway 10.2.201.187:18082
# (pool t2va-smd4-20261204/gateway/pool.json) routes to these workers.
# Usage (sbatch): launch.sh <release Sol-H3 directory> [profile or comma-separated profiles, one per worker]
set -euo pipefail
umask 077
release=${1:?usage: launch.sh <release Sol-H3 directory> [profiles]}
profiles=${2:-smd-t2va-4step}
KIT=/home/jeff/sol-h3-h200/deployment/t2va-smd4-20261204
export H3_DEPLOY_ROOT=/home/jeff/sol-h3-h200
export H3_LOCAL_ROOT=/var/tmp/jeff-sol-h3
export H3_GPU_TYPE=H200 H3_GPUS_PER_WORKER=2 H3_BASE_PORT=18080
export H3_VENV="$H3_LOCAL_ROOT/sol-h3-venv"
export H3_CODE_DIR="$release"
export H3_ASYNC_PUBLICATION=1
export H3_ADAPTER_PROFILE="$profiles" H3_GATE_FAILURE=off
export H3_EXPERIMENTAL_SHORT_EDGES=512,768
H3_BIND_HOST=$(getent hosts "$(hostname -s)" | awk '{print $1; exit}')
[[ "$H3_BIND_HOST" == 10.2.201.* ]] || { echo "Unexpected address for $(hostname -s): '$H3_BIND_HOST'" >&2; exit 1; }
export H3_BIND_HOST
[[ -x "$H3_VENV/bin/python" ]] || { echo "No prepared environment at $H3_VENV" >&2; exit 1; }
python3 "$KIT/preflight.py"
# The 11-28 Ref2VA rollout deleted the unused T2V transformer from this root: restore it from staging, verified.
python3 "$KIT/restore_transformer.py" "$H3_LOCAL_ROOT/sol-h3-checkpoints" "$H3_DEPLOY_ROOT/deployment/staging" "$SLURM_JOB_ID"
# The node's T2V checkpoint root predates this adapter: put the LoRA next to MiniMax-H3, where the profile's 'file'
# points. serve.py checks its size and SHA-256 (adapter_profiles.json) before it loads any weights.
src=$H3_DEPLOY_ROOT/deployment/staging/sol-h3-checkpoints/SMD-MiniMax-H3-T2VA-4step/smd_lora.safetensors
dst=$H3_LOCAL_ROOT/sol-h3-checkpoints/SMD-MiniMax-H3-T2VA-4step/smd_lora.safetensors
if [[ ! -f "$dst" || "$(stat -c %s "$dst")" != 1383677792 ]]; then
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst.partial-$SLURM_JOB_ID"
    mv "$dst.partial-$SLURM_JOB_ID" "$dst"
fi
exec bash "$H3_CODE_DIR/deploy_node.sh"
