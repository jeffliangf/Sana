#!/usr/bin/env python3
"""Direct check of the H200 SMD Ref2VA 4-step sol_bsa workers before admission (2026-12-04): the 12-03 sol_bsa script
plus the deployment checks for this change. Each worker's /healthz must report profile smd-ref2va-4step, 4 transformer
forwards, sol_bsa, gate policy off and the 4-step release; each job must report 4 forwards and, on every rank, sparse
calls and no dense call or gate fallback. Run on the gateway host.

Every worker gets one image-reference request (a generated 640x384 PNG, 5 s, 16:9); the first two also get a
video_audio + image request whose video is a 5 s SMD-E render downloaded from the gateway (sound included).
Each must succeed with a 1344x768, 124-frame MP4 whose download has the size the worker reports.
Usage: python3 validate_smd4_workers.py <out.json> <video job id> <release code dir> <origin>...
"""
import base64, hashlib, json, struct, sys, time, urllib.error, urllib.request, uuid, zlib
from concurrent.futures import ThreadPoolExecutor

TOKEN = open("/home/jeff/sol-h3-h200/deployment/token").read().strip()
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
GATEWAY = "http://10.2.201.187:18080"


def call(origin, method, path, body=None, key=None, timeout=300):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = "application/json"
    if key:
        headers["Idempotency-Key"] = key
    try:
        with OPENER.open(urllib.request.Request(origin + path, data=data, headers=headers, method=method),
                         timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def png(width=640, height=384):
    rows = b"".join(b"\0" + b"".join(bytes([(x * 255) // width, (y * 255) // height, 96]) for x in range(width))
                    for y in range(height))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def run(origin, name, body):
    key, started = str(uuid.uuid4()), time.time()
    status, raw = call(origin, "POST", "/v1/videos", body, key)
    if status != 202:
        return {"origin": origin, "case": name, "status": f"http {status}", "detail": raw[:500].decode(errors="replace")}
    job = json.loads(raw)
    while job["status"] not in ("succeeded", "failed"):
        time.sleep(3)
        job = json.loads(call(origin, "GET", f"/v1/jobs/{key}")[1])
    result = {"origin": origin, "case": name, "status": job["status"], "error": job.get("error"),
              "pipeline_s": job.get("pipeline_s"), "output": job.get("output"), "wall_s": round(time.time() - started, 1),
              "peak_allocated_gib": max((m.get("peak_allocated_gib", 0) for m in job.get("memory") or []), default=None),
              "attention": job.get("attention"), "used_gate_fallback": job.get("used_gate_fallback"),
              "transformer_forwards": job.get("transformer_forwards")}
    if job["status"] == "succeeded":
        status, video = call(origin, "GET", f"/v1/jobs/{key}/video")
        # A worker reports the MP4's size (the gateway adds video_sha256 when it archives).
        result["download_ok"] = status == 200 and len(video) == job.get("bytes")
        result.update(bytes=len(video), sha256=hashlib.sha256(video).hexdigest())
    return result


PROFILE, FORWARDS = "smd-ref2va-4step", 4


def healthz(origin, code_dir):
    status, raw = call(origin, "GET", "/healthz", timeout=30)
    h = json.loads(raw) if status == 200 else {}
    seen = {"origin": origin, "status": h.get("status"), "profile": (h.get("adapter") or {}).get("profile"),
            "transformer_forwards": h.get("transformer_forwards"), "attention": h.get("attention"),
            "gate_failure_policy": h.get("gate_failure_policy"), "code_dir": (h.get("release") or {}).get("code_dir"),
            "source_sha256": (h.get("release") or {}).get("source_sha256"), "slurm_job_id": h.get("slurm_job_id")}
    seen["ok"] = (seen["status"] == "ready" and seen["profile"] == PROFILE and seen["transformer_forwards"] == FORWARDS
                  and seen["attention"] == "sol_bsa" and seen["gate_failure_policy"] == "off"
                  and seen["code_dir"] == code_dir)
    return seen


def main(out, video_job, code_dir, *origins):
    health = [healthz(o, code_dir) for o in origins]
    for h in health:
        print(json.dumps(h), flush=True)
    if not all(h["ok"] for h in health):
        open(out, "w").write(json.dumps({"passed": False, "healthz": health}, indent=2) + "\n")
        print("FAILED (healthz)")
        return
    status, video = call(GATEWAY, "GET", f"/v1/jobs/{video_job}/video")
    assert status == 200 and video[4:8] == b"ftyp", status
    image = "data:image/png;base64," + base64.b64encode(png()).decode()
    clip = "data:video/mp4;base64," + base64.b64encode(video).decode()
    target = {"aspect_ratio": "16:9", "duration_seconds": 5}
    prompt = ("subject_definitions:\n<Subject 1> is the colour gradient in <Picture 1>.\n\nsummary:\nThe gradient "
              "slowly ripples like silk in a breeze while soft wind plays.")
    image_body = {"task": "ref2va", "prompt": prompt, "seed": 42, "target": target,
                  "conditions": [{"type": "image", "role": "reference", "uri": image}]}
    video_body = {"task": "ref2va", "seed": 42, "target": target,
                  "prompt": ("subject_definitions:\n<Subject 1> is the scene in <Video 1>, with its sound <Audio 1>.\n"
                             "<Subject 2> is the colour gradient in <Picture 1>.\n\nsummary:\n<Subject 1> continues, "
                             "tinted by the colours of <Subject 2>, keeping the sound of <Audio 1>."),
                  "conditions": [{"type": "image", "role": "reference", "uri": image},
                                 {"type": "video_audio", "role": "reference", "uri": clip}]}
    work = [(o, "image-5s", image_body) for o in origins] + [(o, "video-audio-5s", video_body) for o in origins[:2]]
    with ThreadPoolExecutor(len(origins)) as pool:
        results = list(pool.map(lambda item: run(*item), work))
    for r in results:
        print(json.dumps({k: r.get(k) for k in ("origin", "case", "status", "pipeline_s", "peak_allocated_gib",
                                                 "download_ok", "error", "detail", "used_gate_fallback")}), flush=True)
        print("  attention rank0:", json.dumps((r.get("attention") or [None])[0])[:600], flush=True)
    ok = all(r["status"] == "succeeded" and r.get("download_ok") and r["output"]["num_frames"] == 124
             and (r["output"]["width"], r["output"]["height"]) == (1344, 768)
             and r.get("attention") and all(a is not None for a in r["attention"]) and not r.get("used_gate_fallback")
             and r.get("transformer_forwards") == FORWARDS
             and all(a.get("sparse_calls", 0) > 0 and a.get("dense_calls") == 0 and not a.get("gate_fallback_calls")
                     for a in r["attention"])
             for r in results)
    open(out, "w").write(json.dumps({"passed": ok, "healthz": health, "results": results}, indent=2) + "\n")
    print("PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main(*sys.argv[1:])
