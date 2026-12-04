"""Frame PSNR between each 4-step sol_bsa render and the 8-step sol_bsa render of the same request and seed (12-03):
ffmpeg's psnr filter, summary line (y/u/v/average over frames, min and max frame). For scale, 8-step sol_bsa vs dense
gave a median 19.2 dB average (12-03 study), and H200 vs H100 dense was identical or >= 36 dB (11-28).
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
    state, base = C.load_json(C.RENDERS / C.ARM / f"{row['id']}.json") or {}, C.base_state(row["id"])
    if state.get("status") != "succeeded" or base.get("status") != "succeeded":
        return None
    sol, dense = state["video"]["path"], base["video"]["path"]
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
