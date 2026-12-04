"""Summarise the 12-04 study, SMD Ref2VA 4-step vs 8-step (both sol_bsa, same 12 H200 workers, same exact requests):
- identity: each 4-step job got the 8-step job's request (task, seed 42, target, every reference), 4 forwards, no
  dense call or gate fallback on any rank;
- speed: pipeline_s and gpu_slot_s against the 8-step job records (same hardware, attention and nodes);
- each judge's R1.1 win rate for the 4-step render: both orders, 1 / 0.5 / 0 per row, bootstrap 95% CI over rows,
  sign-flip p vs 0.5;
- same-seed PSNR against the 8-step render.

The judges are SOL_H3_JUDGE_MODELS, or else every directory under judge/. --labels renames them in the output, and
--rows also writes a per-row table: ids, job ids, hashes, timings, picks and PSNR, with no prompt or reference.
    python analyze.py [--labels judge_1,judge_2] [--out results/summary.json] [--rows results/rows.json]
"""
import argparse
import json
import math
import os
import random
import statistics as st

import common as C

ARM = C.ARM


def judge_models():
    if os.environ.get("SOL_H3_JUDGE_MODELS"):
        return tuple(os.environ["SOL_H3_JUDGE_MODELS"].split(","))
    return tuple(sorted(p.name for p in (C.STUDY / "judge").iterdir() if p.is_dir()))


def boot_ci(values, n=10000, seed=0):
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n) - 1], 4)]


def sign_flip_p(values, n=20000, seed=0):
    rng = random.Random(seed)
    centered = [v - 0.5 for v in values]
    observed = abs(sum(centered))
    hits = sum(1 for _ in range(n) if abs(sum(c if rng.random() < 0.5 else -c for c in centered)) >= observed - 1e-12)
    return round((hits + 1) / (n + 1), 4)


def summary(values):
    if not values:
        return None
    return {"n": len(values), "mean": round(st.mean(values), 4), "ci95": boot_ci(values), "p_vs_0.5": sign_flip_p(values)}


def gmean(xs):
    return math.exp(st.mean(math.log(x) for x in xs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", help="comma-separated names for the judges in the output, in judge order")
    parser.add_argument("--out", default=str(C.STUDY / "results" / "summary.json"))
    parser.add_argument("--rows", help="also write a per-row table here")
    args = parser.parse_args()
    MODELS = judge_models()
    labels = dict(zip(MODELS, args.labels.split(","))) if args.labels else {m: m for m in MODELS}
    assert len(labels) == len(MODELS), (MODELS, args.labels)
    rows = {r["id"]: r for r in C.rows()}
    requests = {x["id"]: x for x in (json.loads(l) for l in open(C.REQUESTS / "s42.jsonl", encoding="utf-8"))}
    out = {"renders": {}, "identity": {}, "speed": {}, "judges": {}, "psnr": {}}
    states = {i: C.load_json(C.RENDERS / ARM / f"{i}.json") or {} for i in rows}
    ok = {i: s for i, s in states.items() if s.get("status") == "succeeded"}
    out["renders"] = {"succeeded": len(ok), "failed": sum(s.get("status") == "failed" for s in states.values()),
                      "missing": sum(not s for s in states.values()),
                      "retried": sum(len(s.get("jobs", [])) > 1 for s in ok.values())}
    # Identity: the 4-step job got the same request as the 8-step job (and the dense job before it).
    base_recs = {i: (C.base_state(i).get("jobs") or [{}])[-1].get("record") or {} for i in rows}
    problems = {}
    for i, s in ok.items():
        rec, req, base_rec = s["jobs"][-1]["record"], requests[i]["request"], base_recs[i]
        p = []
        if rec.get("task") != "ref2va" or rec.get("seed") != 42:
            p.append("task/seed")
        if rec.get("target") != req["target"]:
            p.append(f"target {rec.get('target')}")
        conds = [(c["type"], c["role"], c.get("format"), c.get("bytes"), c.get("sha256")) for c in rec.get("conditions") or []]
        if conds != [(c["type"], c["role"], c["format"], c["bytes"], c["sha256"]) for c in req["conditions"]]:
            p.append("conditions")
        if (rec.get("output") or {}).get("num_frames") != (base_rec.get("output") or {}).get("num_frames"):
            p.append("frames")
        if rec.get("transformer_forwards") != C.FORWARDS or rec.get("used_gate_fallback"):
            p.append("forwards/fallback")
        if not rec.get("attention") or any(a is None or a.get("dense_calls") for a in rec["attention"]):
            p.append("attention record missing or dense calls")
        if p:
            problems[i] = p
    out["identity"] = {"checked": len(ok), "problems": problems}
    # Speed.
    def speed(ids):
        ids = [i for i in ids if base_recs[i].get("pipeline_s")]
        ratios = [ok[i]["jobs"][-1]["record"]["pipeline_s"] / base_recs[i]["pipeline_s"] for i in ids]
        slot = [ok[i]["jobs"][-1]["record"]["gpu_slot_s"] / base_recs[i]["gpu_slot_s"] for i in ids
                if ok[i]["jobs"][-1]["record"].get("gpu_slot_s") and base_recs[i].get("gpu_slot_s")]
        return {"n": len(ids), "pipeline_ratio_gmean": round(gmean(ratios), 3),
                "pipeline_ratio_median": round(st.median(ratios), 3),
                "gpu_slot_ratio_gmean": round(gmean(slot), 3) if slot else None,
                "smd8_pipeline_s_median": round(st.median(base_recs[i]["pipeline_s"] for i in ids), 1),
                "smd4_pipeline_s_median": round(st.median(ok[i]["jobs"][-1]["record"]["pipeline_s"] for i in ids), 1)}
    has_video = lambda i: any(c["type"] in ("video", "video_audio") for c in requests[i]["request"]["conditions"])
    groups = {"all": list(ok), "edit": [i for i in ok if requests[i]["half"] == "edit"],
              "pai": [i for i in ok if requests[i]["half"] == "pai"],
              "with_video_ref": [i for i in ok if has_video(i)], "images_only": [i for i in ok if not has_video(i)]}
    out["speed"] = {name: speed(ids) for name, ids in groups.items() if ids}
    # Judges.
    per_model_scores = {}
    for model in MODELS:
        scores, first, consistent, n_calls, served = {}, 0, 0, 0, {}
        for i in ok:
            picks = {}
            for order in ("AB", "BA"):
                rec = C.load_json(C.STUDY / "judge" / model / f"{i}__{order}.json") or {}
                if rec.get("status") == "completed":
                    picks[order] = rec["judgment"]["preferred_video"]
                    served[rec.get("served_model")] = served.get(rec.get("served_model"), 0) + 1
            if len(picks) < 2:
                continue
            win = [picks["AB"] == "A", picks["BA"] == "B"]
            scores[i] = sum(win) / 2
            first += (picks["AB"] == "A") + (picks["BA"] == "A")
            n_calls += 2
            consistent += win[0] == win[1]
        per_model_scores[model] = scores
        vals = list(scores.values())
        out["judges"][labels[model]] = {
            "smd4_win": summary(vals),
            "edit": summary([v for i, v in scores.items() if requests[i]["half"] == "edit"]),
            "pai": summary([v for i, v in scores.items() if requests[i]["half"] == "pai"]),
            "order_consistent_rows": round(consistent / len(scores), 3) if scores else None,
            "first_shown_pick_rate": round(first / n_calls, 3) if n_calls else None,
            "served_as_requested": served.get(model, 0), "served_other": sum(v for k, v in served.items() if k != model)}
    both = [i for i in ok if all(i in per_model_scores[m] for m in MODELS)]
    pooled = {i: st.mean(per_model_scores[m][i] for m in MODELS) for i in both}
    out["judges"]["pooled"] = {
        "smd4_win": summary(list(pooled.values())),
        "edit": summary([v for i, v in pooled.items() if requests[i]["half"] == "edit"]),
        "pai": summary([v for i, v in pooled.items() if requests[i]["half"] == "pai"]),
        "judge_row_agreement": round(st.mean(
            per_model_scores[MODELS[0]][i] == per_model_scores[MODELS[1]][i] for i in both), 3) if both else None}
    # PSNR.
    try:
        psnr = [json.loads(l) for l in open(C.STUDY / "results" / "psnr.jsonl")]
    except FileNotFoundError:
        psnr = []
    good = [p for p in psnr if p["ok"]]
    if good:
        def q(xs):
            xs = sorted(xs)
            return {"min": round(xs[0], 2), "p10": round(xs[len(xs) // 10], 2), "median": round(st.median(xs), 2),
                    "p90": round(xs[(9 * len(xs)) // 10], 2), "max": round(xs[-1], 2)}
        out["psnr"] = {"n": len(good), "average_db": q([p["average"] for p in good]),
                       "min_frame_db": q([p["min"] for p in good]),
                       "edit_average_median": round(st.median(p["average"] for p in good if p["half"] == "edit"), 2),
                       "pai_average_median": round(st.median(p["average"] for p in good if p["half"] == "pai"), 2)}
        if pooled:
            by = {p["id"]: p["average"] for p in good}
            ids = [i for i in pooled if i in by]
            med = st.median(by[i] for i in ids)
            out["psnr"]["pooled_win_low_psnr_half"] = round(st.mean(pooled[i] for i in ids if by[i] <= med), 3)
            out["psnr"]["pooled_win_high_psnr_half"] = round(st.mean(pooled[i] for i in ids if by[i] > med), 3)
    out["judges_order"] = [labels[m] for m in MODELS]
    C.save_json(args.out, out)
    if args.rows:
        psnr_by = {p["id"]: p for p in psnr}
        table = []
        for i in rows:
            req, s = requests[i], states.get(i) or {}
            rec = (s.get("jobs") or [{}])[-1].get("record") or {}
            entry = {"id": i, "half": req["half"],
                     "request": {"seed": req["request"]["seed"], "target": req["request"]["target"],
                                 "prompt_sha256": req["request"]["prompt_sha256"],
                                 "prompt_chars": req["request"]["prompt_chars"],
                                 "conditions": [{k: c[k] for k in ("type", "role", "format", "bytes", "sha256")}
                                                for c in req["request"]["conditions"]]},
                     "smd8": {"job_id": C.base_state(i).get("key"),
                              "video_sha256": (C.base_state(i).get("video") or {}).get("sha256"),
                              "pipeline_s": base_recs[i].get("pipeline_s"), "gpu_slot_s": base_recs[i].get("gpu_slot_s")},
                     "smd8_frames": (base_recs[i].get("output") or {}).get("num_frames"),
                     "smd4": {"job_id": s.get("key"), "video_sha256": (s.get("video") or {}).get("sha256"),
                                 "pipeline_s": rec.get("pipeline_s"), "gpu_slot_s": rec.get("gpu_slot_s"),
                                 "sparse_calls_per_rank": [a.get("sparse_calls") for a in rec.get("attention") or []
                                                           if a]},
                     "psnr_db": {k: psnr_by[i][k] for k in ("average", "min")} if i in psnr_by and psnr_by[i]["ok"]
                     else None,
                     "picks": {}}
            for model in MODELS:
                picks = {}
                for order in ("AB", "BA"):
                    j = C.load_json(C.STUDY / "judge" / model / f"{i}__{order}.json") or {}
                    if j.get("status") == "completed":
                        picks[order] = j["judgment"]["preferred_video"]
                entry["picks"][labels[model]] = picks
            table.append(entry)
        C.save_json(args.rows, {"note": "AB = the 4-step render shown first (A); picks name the preferred video. No prompt text "
                                        "or reference media: requests are identified by hashes and job ids.",
                                "rows": table})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
