"""Judge each 4-step sol_bsa render (SMD Ref2VA 4-step, 12-04) against the 8-step sol_bsa render of the same request
and seed (the 12-03 study) with two Gemini models on Vertex: rubric R1.1, both orders, thinking HIGH, seed 0,
media_resolution HIGH, exactly as the 12-03 sol_bsa vs dense judging. The model ids come from SOL_H3_JUDGE_MODELS
(comma-separated) or --models.

Calls are cached by id in judge/<model>/<row>__<AB|BA>.json (AB = the 4-step render shown first), so reruns never pay twice.
One pool serves both judges, with at most --workers calls in flight (Vertex shared quota: <= 24). Credentials come from
GOOGLE_APPLICATION_CREDENTIALS; judge_lib falls back to its own default key.
    SOL_H3_JUDGE_MODELS=<model 1>,<model 2> python judge.py [--workers 24] [--watch]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import common as C

WORKTREE = "/home/jeff/verl-ref2va-joint-20261128"
JUDGE_SCRIPTS = "/home/jeff/rl-benchmarks/ref2va-judge-study-20261125/scripts"
for path in (WORKTREE, JUDGE_SCRIPTS):
    if path not in sys.path:
        sys.path.insert(0, path)
from examples.video_agents import ref2va_inputs as R  # noqa: E402
import media  # noqa: E402
import judge_lib  # noqa: E402

media.CACHE = C.STUDY / "judge_media"
RUBRIC_DIR = f"{WORKTREE}/examples/video_agents/ref2va_judge"
INSTRUCTIONS = open(f"{RUBRIC_DIR}/instructions_r1_1.txt", encoding="utf-8").read().rstrip("\n")
assert hashlib.sha256(INSTRUCTIONS.encode()).hexdigest() == \
    "32ddace1fa0d2860326de54564061e38b8f96ec166e8640fbceee72a00b4d450", "R1.1 text changed"
SCHEMA = json.load(open(f"{RUBRIC_DIR}/judgment_schema.json"))
ARM = C.ARM


def refs(row):
    entries = R.reference_labels(row["references"])
    return [{"label": entry["tag"], "kind": ref["kind"], "path": ref["path"]}
            for ref, entry in zip(row["references"], entries, strict=True)]


def calls_for(models, rows):
    out = []
    for row in rows:
        state, base = C.load_json(C.RENDERS / ARM / f"{row['id']}.json") or {}, C.base_state(row["id"])
        if state.get("status") != "succeeded" or base.get("status") != "succeeded":
            continue
        cand, base_video = state["video"]["path"], base["video"]["path"]
        for order, videos in (("AB", [cand, base_video]), ("BA", [base_video, cand])):
            for model in models:
                out.append({"id": f"{row['id']}__{order}", "model": model, "prompt": row["prompt"], "refs": refs(row),
                            "videos": videos, "instructions": INSTRUCTIONS, "schema": SCHEMA, "thinking": "high",
                            "seed": 0, "video_resolution": "high",
                            "meta": {"row": row["id"], "half": C.half(row), "order": order, "model": model,
                                     "candidate_sha256": state["video"]["sha256"], "baseline_path": base_video,
                                      "baseline_sha256": base["video"]["sha256"]}})
    # Interleave the judges so both progress together.
    out.sort(key=lambda call: (call["meta"]["row"], call["meta"]["order"], call["model"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=os.environ.get("SOL_H3_JUDGE_MODELS"),
                        help="comma-separated Vertex model ids (default: $SOL_H3_JUDGE_MODELS)")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--watch", action="store_true", help="keep scanning renders/ for new videos")
    args = parser.parse_args()
    if not args.models:
        parser.error("give --models or set SOL_H3_JUDGE_MODELS")
    models = args.models.split(",")
    rows = C.rows()
    seen, attempts, started = set(), {}, time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {}
        while True:
            for call in calls_for(models, rows):
                out_dir = C.STUDY / "judge" / call["model"]
                key = (call["model"], call["id"])
                if key in seen:
                    continue
                seen.add(key)
                done = out_dir / f"{call['id']}.json"
                if done.exists() and json.loads(done.read_text()).get("status") == "completed":
                    continue
                futures[pool.submit(judge_lib.run_call, call, out_dir)] = key
            for future in [f for f in futures if f.done()]:
                key = futures.pop(future)
                try:
                    row = future.result()
                    attempts[key] = attempts.get(key, 0) + 1
                    if row.get("status") != "completed" and attempts[key] < 3:
                        seen.discard(key)  # judge_lib already retried 6 times; resubmit on a later scan
                    print(json.dumps({"t_min": round((time.time() - started) / 60, 1), "model": key[0], "id": key[1],
                                      "status": row.get("status"),
                                      "pick": (row.get("judgment") or {}).get("preferred_video"),
                                      "served": row.get("served_model"), "latency_s": row.get("latency_s"),
                                      "error": row.get("error")}), flush=True)
                except Exception as error:
                    print(json.dumps({"id": key, "exception": repr(error)[:400]}), flush=True)
                    seen.discard(key)
            if not args.watch and not futures:
                break
            if args.watch and not futures and all(
                    (C.load_json(C.RENDERS / ARM / f"{r['id']}.json") or {}).get("status") in ("succeeded", "failed")
                    for r in rows) and len(seen) >= 2 * len(models) * sum(
                    1 for r in rows if (C.load_json(C.RENDERS / ARM / f"{r['id']}.json") or {}).get("status")
                    == "succeeded"):
                break
            time.sleep(20)
    return 0


if __name__ == "__main__":
    sys.exit(main())
