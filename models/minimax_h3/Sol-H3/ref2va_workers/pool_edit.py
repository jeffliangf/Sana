#!/usr/bin/env python3
"""Exclude or admit worker origins in the gateway pool, keeping every other field (as pool_prepare.py and admit.py).

Usage: python3 pool_edit.py exclude|admit URL...
"""
import json
import os
from pathlib import Path
import sys
import time

path = Path("/home/jeff/sol-h3-h200/gateway/pool.json")
HERE = Path(__file__).resolve().parent
action, urls = sys.argv[1], set(sys.argv[2:])
assert action in ("exclude", "admit") and urls and all(url.startswith("http://10.2.201.") for url in urls), sys.argv
pool = json.loads(path.read_text())
assert "workers" not in pool, f"An explicit allowlist exists: {pool}"
(HERE / f"pool-before-{action}-{int(time.time())}.json").write_text(json.dumps(pool, indent=2) + "\n")
current = set(pool.get("excluded_workers", []))
pool["excluded_workers"] = sorted(current | urls if action == "exclude" else current - urls)
temporary = path.with_name(".pool.json.tmp")
temporary.write_text(json.dumps(pool, indent=2) + "\n")
os.replace(temporary, path)
print(json.dumps({"action": action, "urls": sorted(urls), "excluded_workers": pool["excluded_workers"]}))
