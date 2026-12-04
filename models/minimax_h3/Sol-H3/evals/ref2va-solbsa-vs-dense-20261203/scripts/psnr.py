"""Frame PSNR between each sol_bsa render and its dense seed-42 render (same request, same seed): ffmpeg's psnr filter,
summary line (y/u/v/average over frames, min and max frame). For scale, H200 vs H100 dense renders of the same Ref2VA
request were identical or 36-62 dB (min frame) in the 11-28 parity check (ref2va-h200-test-20261128/parity-vs-h100.json).
    python psnr.py [--workers 4]  ->  results/psnr.jsonl
"""
import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import common as C

FFMPEG = ("/home/jeff/.venvs/video-agents-h100-f169e786/lib/python3.12/site-packages/imageio_ffmpeg/binaries/"
          "ffmpeg-linux-x86_64-v7.0.2")
LINE = re.compile(r"PSNR y:(\S+) u:(\S+) v:(\S+) average:(\S+) min:(\S+) max:(\S+)")


def one(row):
    state = C.load_json(C.RENDERS / "sol_bsa_s42" / f"{row['id']}.json") or {}
    if state.get("status") != "succeeded":
        return None
    sol, dense = state["video"]["path"], row["h3_context_ir_h3_smd_ref2va_video"]
    proc = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", sol, "-i", dense, "-lavfi", "[0:v][1:v]psnr",
                           "-f", "null", "-"], capture_output=True, text=True)
    match = LINE.search(proc.stderr)
    out = {"id": row["id"], "half": C.half(row), "ok": bool(match)}
    if match:
        out.update(dict(zip(("y", "u", "v", "average", "min", "max"),
                            (float(x) if x != "inf" else float("inf") for x in match.groups()))))
    else:
        out["stderr_tail"] = proc.stderr[-400:]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        results = [r for r in pool.map(one, C.rows()) if r]
    (C.STUDY / "results").mkdir(exist_ok=True)
    with open(C.STUDY / "results" / "psnr.jsonl", "w") as handle:
        for r in results:
            handle.write(json.dumps(r) + "\n")
    print(json.dumps({"rows": len(results), "ok": sum(r["ok"] for r in results)}))


if __name__ == "__main__":
    main()
