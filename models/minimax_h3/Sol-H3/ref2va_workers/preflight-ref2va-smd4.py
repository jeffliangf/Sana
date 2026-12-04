"""Record the allocation and refuse to start an SMD Ref2VA allocation unless the node is ready (2026-11-28; copied
2026-12-04 for the 4-step workers, with the SMD Ref2VA 4-step LoRA as the adapter that must be prepared).

Same checks as smd-e-20261121/preflight.py (hostname allowlist, bond0 address, healthy idle GPUs with no volatile
ECC errors or pending/failed remaps, free ports, writable record directory, local job records), except:
- the allocation may be part of a node: 4 or 8 GPUs, split into H3_GPUS_PER_WORKER groups (2 or 4);
- the ports follow H3_BASE_PORT (18090+), so the registry is deployment/<host>-p<port>, apart from the T2V one;
- prepared means the Ref2VA checkpoint root (transformer_ref and the SMD Ref2VA LoRA), not the T2V root.
"""

import collections
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

NODES = ("002", "003", "005", "006", "023", "048")
root = Path("/home/jeff/sol-h3-h200")
out = Path(__file__).resolve().parent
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
group = int(os.environ["H3_GPUS_PER_WORKER"])
assert group in (2, 4) and len(devices) in (4, 8) and len(devices) % group == 0, (devices, group)
base_port = int(os.environ["H3_BASE_PORT"])
assert base_port >= 18090, base_port  # never the T2V registry deployment/<host>
ports = list(range(base_port, base_port + len(devices) // group))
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
        # A just-stopped allocation leaves TIME_WAIT sockets (job 109 failed on them); a live listener still fails.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
ref2va = Path(os.environ["H3_CHECKPOINT_ROOT"])
prepared = {"venv": (local / "sol-h3-venv/bin/python").exists(),
            "transformer_ref": (ref2va / "MiniMax-H3/transformer_ref/config.json").exists(),
            "lora": (ref2va / "SMD-MiniMax-H3-Ref2VA-4step/smd_lora.safetensors").exists(),
            "model_index": (ref2va / "MiniMax-H3/model_index.json").exists()}
assert all(prepared.values()), prepared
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
