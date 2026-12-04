"""Recover the exact requests behind the eval-200 dense SMD Ref2VA renders (seed 42, and the R1.1 best-of-4 pick) from
the GMI H100 gateway's job records, and check each against the eval row: prompt == h3_context_ir (bo4: its own
Context-IR sample), seed, target, and every condition's type/role/bytes/sha256 in order == the row's reference files.
Also checks that the local dense MP4 is the job's output (video_sha256).
    python build_requests.py  ->  requests/s42.jsonl, requests/bo4_pick.jsonl (R1.1 picks, _r11 file), requests/check.json
"""
import json
import sys
from pathlib import Path

import common as C


def job_request(row, job_id, prompt, seed, video_path, video_sha):
    record = json.loads((C.DENSE_JOBS / f"{job_id}.json").read_text())
    job = record["job"]
    problems = []
    if job["task"] != "ref2va" or job["status"] != "succeeded":
        problems.append(f"task/status {job['task']}/{job['status']}")
    if job["seed"] != seed:
        problems.append(f"seed {job['seed']} != {seed}")
    if job["prompt"] != prompt:
        problems.append("prompt differs")
    target = job["target"]
    if (target.get("short_edge") != 768 or target["aspect_ratio"] != row["target"]["aspect_ratio"]
            or float(target["duration_seconds"]) != float(row["target"]["duration_seconds"])):
        problems.append(f"target {target} vs row {row['target']}")
    conds = job["conditions"]
    if len(conds) != len(row["references"]):
        problems.append("condition count")
    out_conds = []
    for cond, ref in zip(conds, row["references"]):
        data_sha = C.sha_file(ref["path"])
        size = Path(ref["path"]).stat().st_size
        if not (cond["type"] == ref["kind"] and cond["role"] == "reference" and cond["sha256"] == data_sha == ref["sha256"]
                and cond["bytes"] == size):
            problems.append(f"condition {cond['type']} {cond['sha256'][:12]} vs {ref['kind']} {data_sha[:12]}")
        out_conds.append({**cond, "path": ref["path"]})
    if record.get("video_sha256") != video_sha or C.sha_file(video_path) != video_sha:
        problems.append("video sha")
    if job.get("used_gate_fallback") or any(a is not None for a in job.get("attention") or []):
        problems.append(f"attention {job.get('attention')} fallback {job.get('used_gate_fallback')}")
    request = {"task": "ref2va", "prompt": job["prompt"], "prompt_sha256": C.sha_text(job["prompt"]),
               "prompt_chars": len(job["prompt"]), "seed": job["seed"], "target": target,
               "target_sent": {"aspect_ratio": target["aspect_ratio"], "duration_seconds": target["duration_seconds"]},
               "conditions": out_conds}
    dense = {"job_id": job_id, "video": video_path, "video_sha256": video_sha, "worker": record.get("worker"),
             "pipeline_s": job.get("pipeline_s"), "processing_s": job.get("processing_s"),
             "gpu_slot_s": job.get("gpu_slot_s"), "output": job.get("output"),
             "condition_sizes": job.get("condition_sizes"),
             "peak_allocated_gib": max(m["peak_allocated_gib"] for m in job.get("memory") or [{"peak_allocated_gib": 0}])}
    return request, dense, problems


def main():
    s42, bo4, check = [], [], {"rows": 0, "s42_problems": {}, "bo4_problems": {}}
    r11 = {row["id"]: row for row in C.rows(C.BO4_ROWS_PATH)}
    for row in C.rows():
        prov = row["h3_smd_ref2va_provenance"]
        assert prov["cir"]["path"] == row["h3_context_ir_h3_smd_ref2va_video"]
        request, dense, problems = job_request(row, prov["cir"]["job_id"], row["h3_context_ir"], C.SEED,
                                               prov["cir"]["path"], prov["cir"]["sha256"])
        if problems:
            check["s42_problems"][row["id"]] = problems
        s42.append({"id": row["id"], "source": row["source"], "half": C.half(row), "request": request, "dense": dense})
        # The R1.1 best-of-4 (all 200 rows) is the _r11 file's: the in-run eval's anchor. The _cir file keeps the R1
        # picks for the 100 PAI rows (32 differ).
        r11_row = r11[row["id"]]
        assert r11_row["h3_context_ir_h3_smd_ref2va_video"] == row["h3_context_ir_h3_smd_ref2va_video"]
        best = r11_row["h3_smd_ref2va_provenance"]["best_of_4"]
        assert best["rubric"] == "R1.1"
        pick = next(c for c in best["candidates"] if c["seed"] == best["seed"])
        assert pick["video"] == best["path"] == r11_row["best_of_4_h3_context_ir_h3_smd_ref2va_video"]
        prompt = Path(pick["h3_context_ir_path"]).read_text(encoding="utf-8")
        assert C.sha_text(prompt) == pick["h3_context_ir_sha256"]
        request, dense, problems = job_request(row, pick["job_id"], prompt, pick["seed"], pick["video"], pick["sha256"])
        if problems:
            check["bo4_problems"][row["id"]] = problems
        bo4.append({"id": row["id"], "source": row["source"], "half": C.half(row), "request": request, "dense": dense,
                    "bo4": {k: best[k] for k in ("seed", "wins", "tied_with", "tie_break", "judge", "rubric")}})
        check["rows"] += 1
    for name, items in (("s42", s42), ("bo4_pick", bo4)):
        with open(C.REQUESTS / f"{name}.jsonl", "w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    check["s42_prompt_equals_h3_context_ir"] = sum(1 for x in s42 if x["id"] not in check["s42_problems"])
    check["halves"] = {h: sum(1 for x in s42 if x["half"] == h) for h in ("edit", "pai")}
    C.save_json(C.REQUESTS / "check.json", check)
    print(json.dumps({k: (v if not isinstance(v, dict) or len(v) < 6 else f"{len(v)} entries") for k, v in check.items()}))
    return 0 if not check["s42_problems"] and not check["bo4_problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
