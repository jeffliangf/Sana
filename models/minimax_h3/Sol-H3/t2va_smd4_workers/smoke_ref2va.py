"""Fresh smoke render on each restored Ref2VA worker (direct, fresh Idempotency-Key): the res512 kit's
smoke-request.json (Ref2VA, explicit 512) and the same request at the default 768 (target.short_edge removed).
Checks status, output short edge, 4 forwards. Prints one JSON line per job and writes <out>. Run on h200-login.
    python3 smoke_ref2va.py <out.json> 002 003 005 006 023 048
"""
import concurrent.futures
import copy
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

KIT = Path.home() / "sol-h3-h200/deployment/editing-lowres512-20261204"
TOKEN = (Path.home() / "sol-h3-h200/deployment/token").read_text().strip()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(method, url, body=None, key=None, timeout=60):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    if key:
        headers["Idempotency-Key"] = key
    try:
        with OPENER.open(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as error:
        return error.code, {"error": error.read()[:300].decode("utf-8", "replace")}


def smoke(url, body, edge):
    key = str(uuid.uuid4())
    status, reply = call("POST", url + "/v1/videos", body, key, timeout=120)
    if status not in (200, 202):
        return {"url": url, "edge": edge, "status": f"http {status}", "reply": reply}
    deadline = time.time() + 1200
    while time.time() < deadline:
        time.sleep(10)
        status, record = call("GET", f"{url}/v1/jobs/{key}")
        if status == 200 and record.get("status") in ("succeeded", "failed"):
            return {"url": url, "edge": edge, "status": record["status"], "key": key,
                    "output_short_edge": record.get("output_short_edge"), "forwards": record.get("transformer_forwards"),
                    "output": record.get("output"), "pipeline_s": record.get("pipeline_s"),
                    "passed": record["status"] == "succeeded" and record.get("output_short_edge") == edge
                    and record.get("transformer_forwards") == 4}
    return {"url": url, "edge": edge, "status": "timeout", "key": key, "passed": False}


def main():
    out, nodes = Path(sys.argv[1]), sys.argv[2:]
    body512 = json.loads((KIT / "smoke-request.json").read_text())
    body768 = copy.deepcopy(body512)
    body768["target"].pop("short_edge", None)
    jobs = [(f"http://10.2.201.{int(n)}:{p}", body, edge) for n in nodes for p in (18090, 18091)
            for body, edge in ((body512, 512), (body768, 768))]
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(lambda j: smoke(*j), jobs))
    for row in rows:
        print(json.dumps(row), flush=True)
    out.write_text(json.dumps({"at": time.time(), "rows": rows, "passed": all(r.get("passed") for r in rows)}, indent=1))
    print("ALL_PASSED" if all(r.get("passed") for r in rows) else "SOME_FAILED")


if __name__ == "__main__":
    main()
