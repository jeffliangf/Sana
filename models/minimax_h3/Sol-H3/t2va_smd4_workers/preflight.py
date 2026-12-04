"""Record the allocation and refuse to start unless the node is ready for four two-GPU workers.

The 2026-11-07 fleet runs on all eight rebuilt H200 nodes, dc02-gpu-002/003/005/006/023/035/048/067. The rebuild
wiped /raid, so deploy_node.sh stages the environment and weights after this check.

The checks are the same as in rollout-api-v2-20261105/preflight.py:
- the hostname allowlist;
- eight idle H200s with no uncorrected volatile ECC errors and no pending or failed row remaps;
- free ports;
- a writable shared deployment directory;
- the local job records.

One check is new. On these nodes the full hostname resolves to a USB link-local address (169.254.X.1). So the workers
bind the address that launch.sh puts in H3_BIND_HOST. It must be this node's 10.2.201.X and be configured here.

The local root comes from H3_LOCAL_ROOT (/var/tmp/jeff-sol-h3), because /raid is root-owned after the rebuild.
"""
import collections
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

NODES = ("002", "003", "005", "006", "023", "048")  # the six Ref2VA-pool nodes; 035 and 067 run songyang's service
root = Path("/home/jeff/sol-h3-h200")
out = root / "deployment/t2va-smd4-20261204"
local = Path(os.environ["H3_LOCAL_ROOT"])
assert local.is_dir() and local.stat().st_uid == os.getuid(), local
job = os.environ["SLURM_JOB_ID"]
hostname = socket.gethostname()
hosts = {f"dc02-gpu-{n}.internal.bigbeargpu.cloud": n for n in NODES}
assert hostname in hosts, hostname
node = hosts[hostname]
address = os.environ["H3_BIND_HOST"]
assert address == f"10.2.201.{int(node)}", (hostname, address)
interfaces = subprocess.check_output(["ip", "-4", "-o", "addr"], text=True)
assert f" {address}/" in interfaces, f"{address} is not configured on {hostname}:\n{interfaces}"
try:
    hostname_resolves_to = socket.gethostbyname(hostname)
except OSError as error:
    hostname_resolves_to = repr(error)
devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(devices) == 8, devices
ports = list(range(int(os.environ["H3_BASE_PORT"]), int(os.environ["H3_BASE_PORT"]) + len(devices) // 2))
inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total",
                                     "--format=csv,noheader,nounits"], text=True)
assert len(inventory.splitlines()) == len(devices)
assert all("H200" in line for line in inventory.splitlines())
# Same query and pattern as watchdog/run-worker.sh: index, volatile uncorrected ECC, remap pending, remap failure.
gpu_health = subprocess.check_output(["nvidia-smi", "--query-gpu=index,ecc.errors.uncorrected.volatile.total,"
                                      "remapped_rows.pending,remapped_rows.failure", "--format=csv,noheader"], text=True)
unhealthy = [line for line in gpu_health.splitlines() if not re.fullmatch(r"[0-9]+, 0, No, No", line.strip())]
assert len(gpu_health.splitlines()) == len(devices) and not unhealthy, f"unhealthy GPUs: {unhealthy or gpu_health}"
ecc_aggregate = subprocess.check_output(["nvidia-smi", "--query-gpu=index,ecc.errors.uncorrected.aggregate.total",
                                         "--format=csv,noheader"], text=True)
processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name",
                                     "--format=csv,noheader"], text=True)
assert not processes.strip(), "An allocated GPU already has a compute process"
for port in ports:
    with socket.socket() as probe:
        probe.bind((address, port))
probe = out / f".node-write-probe-{job}"
with probe.open("w") as output:
    output.write("node write probe\n")
    output.flush()
    os.fsync(output.fileno())
probe.unlink()
outputs = {}
for port in ports:
    counts = collections.Counter()
    unfinished, size_mismatches = [], []
    for path in (local / f"sol-h3-service/{port}").glob("*.json"):
        record = json.loads(path.read_text())
        counts[record.get("status", "other")] += 1
        if record.get("status") in {"queued", "running"}:
            unfinished.append(record["id"])
        elif record.get("status") == "succeeded":
            video = path.with_suffix(".mp4")
            if not video.exists() or video.stat().st_size != record["bytes"]:
                size_mismatches.append(record["id"])
    outputs[str(port)] = {"counts": counts, "unfinished": unfinished, "size_mismatches": size_mismatches}
prepared = {"venv": (local / "sol-h3-venv/bin/python").exists(),
            "checkpoints": (local / "sol-h3-checkpoints/MiniMax-H3/model_index.json").exists()}
report = {"checked_at": time.time(), "hostname": hostname, "node": node, "address": address,
          "hostname_resolves_to": hostname_resolves_to, "interfaces": interfaces, "job_id": job,
          "devices": devices, "ports": ports, "inventory": inventory, "gpu_health": gpu_health,
          "ecc_uncorrected_aggregate": ecc_aggregate, "compute_processes": processes,
          "prepared": prepared, "listeners": subprocess.check_output(["ss", "-lnt"], text=True),
          "disk": subprocess.check_output(["df", "-h", str(root), str(local)], text=True), "outputs": outputs}
(out / f"preflight-{hostname}-{job}.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"job_id": job, "node": hostname, "address": address, "hostname_resolves_to": hostname_resolves_to,
                  "ports": ports, "prepared": prepared, "gpus_healthy": len(devices) - len(unhealthy),
                  "preserved_succeeded": sum(v["counts"].get("succeeded", 0) for v in outputs.values()),
                  "unfinished": sum(len(v["unfinished"]) for v in outputs.values()),
                  "size_mismatches": sum(len(v["size_mismatches"]) for v in outputs.values())}), flush=True)
