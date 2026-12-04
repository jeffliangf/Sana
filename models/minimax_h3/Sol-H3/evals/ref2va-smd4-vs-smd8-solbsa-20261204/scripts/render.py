"""Render the eval-200's exact seed-42 requests (requests/s42.jsonl, copied from the 12-03 sol_bsa vs dense study) on
the H200 gateway, whose 12 Ref2VA workers run SMD Ref2VA 4-step (profile smd-ref2va-4step) with sol_bsa since 12-04
(record h200-login:~/sol-h3-h200/deployment/ref2va-smd4-solbsa-20261204).
The body is the original render.py body_for (common.body): same prompt, seed 42, target, references in order.

Each job's Idempotency-Key is saved before its POST and a rerun repeats it, so nothing is rendered twice; a failed job
is retried once under a new key. At most --in-flight jobs on the gateway; 429 honours Retry-After, 503 retries.
Work alternates editing and PAI rows so partial coverage stays balanced. The full job record (attention per rank,
pipeline_s, memory, conditions) is kept in renders/<id>.json.
    python render.py [--in-flight 24] [--limit N] [--requests s42]
"""
import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import common as C

PORTAL = "http://127.0.0.1:28193"
TOKEN = Path("/home/jeff/sol-h3-h100/deployment/token").read_text().strip()  # same token as the H200 gateway's
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MAX_JOBS, JOB_TIMEOUT_S = 2, 3 * 3600


def call(method, path, body=None, key=None, timeout=300):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if key:
        headers["Idempotency-Key"] = key
    request = urllib.request.Request(PORTAL + path, data=data, headers=headers, method=method)
    try:
        with OPENER.open(request, timeout=timeout) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, error.read(), dict(error.headers or {})


def digest(request):
    return C.sha_text(json.dumps({"prompt_sha256": request["prompt_sha256"], "seed": request["seed"],
                                  "target": request["target_sent"],
                                  "conditions": [(c["type"], c["role"], c["sha256"]) for c in request["conditions"]]},
                                 sort_keys=True))


def render(item, arm, log):
    request = item["request"]
    path, video = C.RENDERS / arm / f"{item['id']}.json", C.VIDEOS / arm / f"{item['id']}.mp4"
    state = C.load_json(path) or {"id": item["id"], "half": item["half"], "arm": arm, "jobs": []}
    if state.get("status") == "succeeded":
        return state
    request_digest = digest(request)
    if state.get("request_digest") not in (None, request_digest):
        raise RuntimeError(f"{item['id']}: the request changed since its saved render")
    state["request_digest"] = request_digest
    body = C.body(request)
    while True:
        jobs = state["jobs"]
        if not jobs or jobs[-1].get("status") == "failed":
            if len(jobs) >= MAX_JOBS:
                state["status"] = "failed"
                C.save_json(path, state)
                return state
            jobs.append({"key": str(uuid.uuid4()), "created_at": time.time()})
            C.save_json(path, state)  # the key is on disk before the POST
        job = jobs[-1]
        started = time.time()
        while True:
            try:
                status, raw, headers = call("POST", "/v1/videos", body, job["key"], timeout=900)
            except Exception as error:
                job["last_error"] = repr(error)[:300]
                time.sleep(20)
                continue
            if status in (200, 202):
                break
            job["last_error"] = f"http {status}: {raw[:400].decode('utf-8', 'replace')}"
            if status in (400, 409, 413, 422):
                job.update(status="failed", error=job["last_error"])
                state["status"] = "failed"
                C.save_json(path, state)
                return state
            wait = 20
            if status == 429:
                try:
                    wait = max(5.0, float(headers.get("Retry-After") or headers.get("retry-after") or 5))
                except ValueError:
                    wait = 5
            time.sleep(wait)
        job["submitted_at"] = job.get("submitted_at") or time.time()
        C.save_json(path, state)
        while True:
            time.sleep(8)
            try:
                status, raw, _ = call("GET", f"/v1/jobs/{job['key']}", timeout=60)
            except Exception as error:
                job["last_error"] = repr(error)[:300]
                continue
            if status != 200:
                job["last_error"] = f"http {status}"
                continue
            record = json.loads(raw)
            if record["status"] in ("succeeded", "failed"):
                break
            if time.time() - started > JOB_TIMEOUT_S:
                record = {**record, "status": "failed", "error": "client timeout"}
                break
        job.update(status=record["status"], finished_at=time.time(), wall_s=round(time.time() - started, 1),
                   record={k: v for k, v in record.items() if k != "prompt"})
        if record["status"] == "succeeded":
            status, data = None, b""
            for _ in range(30):
                try:
                    status, data, _ = call("GET", f"/v1/jobs/{job['key']}/video", timeout=600)
                except Exception as error:  # tunnel restart: the video stays on the gateway, try again
                    job["last_error"] = f"download: {error!r}"[:300]
                    status = None
                if status == 200:
                    break
                time.sleep(10)
            if status != 200:
                job.update(status="failed", error=f"download http {status}")
                C.save_json(path, state)
                continue
            C.write_atomic(video, data)
            state.update(status="succeeded", key=job["key"],
                         video={"path": str(video), "bytes": len(data), "sha256": C.sha_bytes(data)})
            C.save_json(path, state)
            log(state)
            return state
        job["error"] = record.get("error")
        C.save_json(path, state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", default="s42")
    parser.add_argument("--in-flight", type=int, default=24)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    assert args.requests == "s42", "the 4-step arm renders the s42 requests only"
    arm = C.ARM
    items = [json.loads(line) for line in open(C.REQUESTS / f"{args.requests}.jsonl", encoding="utf-8")]
    edit = [x for x in items if x["half"] == "edit"]
    pai = [x for x in items if x["half"] == "pai"]
    order = [x for pair in zip(edit, pai) for x in pair]
    assert len(order) == len(items)
    if args.limit:
        order = order[:args.limit]
    queue, lock, started = list(order), threading.Lock(), time.time()
    counts = {"succeeded": 0, "failed": 0}

    def log(state):
        job = state["jobs"][-1]["record"]
        print(json.dumps({"t_min": round((time.time() - started) / 60, 1), "id": state["id"], "half": state["half"],
                          "status": state["status"], "pipeline_s": job.get("pipeline_s"),
                          "worker": job.get("worker"), "frames": (job.get("output") or {}).get("num_frames")}),
              flush=True)

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                item = queue.pop(0)
            try:
                state = render(item, arm, log)
            except Exception as error:  # keep the other threads going; a rerun resumes this row
                print(json.dumps({"id": item["id"], "exception": repr(error)[:400]}), flush=True)
                continue
            with lock:
                counts[state.get("status", "failed")] = counts.get(state.get("status", "failed"), 0) + 1

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.in_flight)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(json.dumps({"done": counts, "minutes": round((time.time() - started) / 60, 1)}), flush=True)
    return 0 if counts.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
