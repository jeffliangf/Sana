"""Ask every worker of the private T2V pool (and the parity worker 048:18083) for /healthz and print one JSON
document: profile, forwards, attention, short edges, release, status. Run on h200-login (workers are on 10.2.201.*).
    python3 check_workers.py <pool.json>
"""
import json
import sys
import urllib.request

pool = json.load(open(sys.argv[1]))["workers"] + ["http://10.2.201.48:18083"]
rows = []
for endpoint in pool:
    try:
        with urllib.request.urlopen(endpoint + "/healthz", timeout=10) as response:
            h = json.load(response)
        rows.append({"endpoint": endpoint, "status": h.get("status"),
                     "profile": (h.get("adapter") or {}).get("profile"), "forwards": h.get("transformer_forwards"),
                     "attention": h.get("attention"), "gate_failure_policy": h.get("gate_failure_policy"),
                     "short_edges": (h.get("api") or {}).get("short_edges"),
                     "tasks": (h.get("api") or {}).get("tasks"),
                     "release": (h.get("release") or {}).get("code_dir"), "slurm_job": h.get("slurm_job_id"),
                     "completed_since_start": h.get("completed_since_start"), "gpu": h.get("gpu")})
    except Exception as error:
        rows.append({"endpoint": endpoint, "error": repr(error)[:200]})
print(json.dumps(rows, indent=1))
